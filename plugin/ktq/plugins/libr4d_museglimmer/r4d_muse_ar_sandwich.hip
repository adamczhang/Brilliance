// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_muse_ar_sandwich.hip -- chained TP2 and TP4 collective all-reduce + Gemma-2 sandwich-norm
 * fusions for Muse Glimmer 1.0 / 1.5 (gfx1201):
 *   - muse_ar_post_norm_add:     branch = AR(branch);
 *                                x = bf16(x + bf16(rmsnorm(branch, w_post, wadd, post_eps)))
 *   - muse_ar_sandwich_norm:     branch = AR(branch);
 *                                x = bf16(x + bf16(rmsnorm(branch, w_post, wadd, post_eps)));
 *                                h_out = bf16(rmsnorm(x, w_pre, wadd, pre_eps))
 *   - muse_ar_sandwich_norm_rot: muse_ar_sandwich_norm + multi-plane suh FWHT128 -> aq_f16 (and optional h_out)
 *
 * Eliminates all 104 unchained TP2/TP4 all-reduce chain breaks per decode/verify step (M <= 128):
 *   - TP2 (world_size=2): exact BF16 wire (WIRE=0) or rotated 6-bit WHT6 wire (WIRE=6),
 *     register-staged 128-bit single-read path for n <= 8192 with RTT x-prefetch.
 *   - TP4 (world_size=4): exact BF16 wire with ascending-rank FP32 fold -> single BF16 RNE
 *     rounding (bit-identical across all 4 ranks):
 *       * M <= 4: one-shot (1 PCIe RTT, 3x wire) with RTT x-prefetch.
 *       * M >= 5: per-row two-shot (2 PCIe RTTs, 1.5x wire, zero cross-block sync, zero LDS),
 *         halving PCIe traffic at DFlash-2 verify (M=16) and c=8 (M=128).
 *   - Persistent grid capped at kArMaxBlocks=32 (256 waves <= chain_room()) by default, or
 *     kArMaxBlocksUnbound=128 (1024 waves, 1 block/row) when RADIANCE_CHAIN_UNBOUNDED=1.
 *   - Supports both fine-grained P2P BAR VRAM (RAD_FACT_P2P=1, releasing link_gate early with
 *     RAD_LINK_ENDED) and coherent pinned host-mailbox fallback (RAD_FACT_P2P=0 _host twins).
 * Must compile with -ffp-contract=off so all ranks produce bit-identical sums.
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
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "r4d_ar_seq.h"
#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"
#include "../../common/r4d/r4d_ppc_section.h"  /* Brilliance: the meeting under one process per card */

namespace {

constexpr int      kArMaxM             = 128;
constexpr int      kArMaxBlocks2Rank   = 48;   /* 48 * 8 = 384 waves <= v2.13.0 chain_room() */
constexpr int      kArMaxBlocks4Rank   = 32;   /* 32 * 8 = 256 waves (keeps 2-GPU 4-rank loopback <= 64 WGs) */
constexpr int      kArMaxBlocksUnbound = 128;  /* 128 * 8 = 1024 waves (= kArMaxM, 1 block/row) */
constexpr int      kMaxArPeers     = 3;
constexpr int      kAr4TwoShotMinM = 5;   /* TP4: one-shot M<=4, two-shot 1.5x wire M>=5 */
constexpr uint32_t kHop1PfCapBytes = 256u * 1024u; /* hop-1 warm cap (align16 down, << 64 MiB Infinity Cache) */
/* Wave15 proposal check -- NO chunk-split of one row across blocks at M<=4:
 * grid_blks already gives one 256-thread block per row (grid_blks=min(Mx,
 * max_blocks)), and every sandwich variant fuses RMSNorm over the WHOLE row
 * in that block: muse_ar_vec8_sandwich_tail() sums squares over all
 * wpr=n>>3 uint4s of the row (tid + k*kArThr, q<wpr), wave-reduces and
 * LDS-reduces across all kArWaves waves (lds_barrier / s_lds) before
 * computing inv1 (post norm) and again ss2/inv2 (pre norm). Splitting one
 * 6656-elem row across 4 blocks would need a global (cross-block) partial
 * sum-of-squares reduction + barrier between the AR fold and each norm,
 * plus a second pass to apply the norm -- strictly more latency than the
 * single one-shot PCIe RTT it would save. Keep 1 block/row; kAr4TwoShotMinM
 * untouched. (The non-sandwich DFlash2 ARs are separate; repl_layers, wave15,
 * removes them on TP>1 instead.) */
constexpr int64_t     kWakeBytes      = 64;
constexpr uint32_t kArThr          = 256u;
constexpr uint32_t kArWaves        = kArThr / 32u;
constexpr uint32_t kArMaxVec       = 4u;  /* up to 256 * 4 * 8 = 8192 elems register-staged */

/* WHT6 wire geometry (matches stock r4d_ar_ln_had_quant_i8.hip: 64-elem groups, 8 groups/chunk). */
constexpr int kW6Group  = 64;
constexpr int kW6Bits   = 6;
constexpr int kW6Epl    = 8;
constexpr int kW6Lpg    = kW6Group / kW6Epl;                      /* 8 lanes/group */
constexpr int kW6Wave   = 32;
constexpr int kW6Gpw    = (kW6Wave * kW6Epl) / kW6Group;          /* 4 groups/wave/iter */
constexpr int kW6Cg     = 8;                                      /* 8 groups = 512 elems/chunk */
constexpr int kW6Ce     = kW6Cg * kW6Group;                       /* 512 elems */
constexpr int kW6Iters  = kW6Ce / (kW6Wave * kW6Epl);             /* 2 iters/chunk */
constexpr int kW6Nword  = (kW6Iters * kW6Epl * kW6Bits) / 32;     /* 3 dwords/lane/chunk */
constexpr int kW6Cbytes = (kW6Ce * kW6Bits) / 8;                  /* 384 wire bytes/chunk */
constexpr int kW6Qmax   = (1 << (kW6Bits - 1)) - 1;               /* 31 */
constexpr int kW6Qmin   = -(1 << (kW6Bits - 1));                  /* -32 */
constexpr unsigned int kW6Mask = (1u << kW6Bits) - 1u;

inline int64_t align16(int64_t v) { return (v + 15L) & ~15L; }
inline int64_t seq_words(int64_t nbw) { return 2L * nbw + 32L; }

#define MUSE_HIPOK(e) do { hipError_t _e = (e); if (_e != hipSuccess) \
    throw std::runtime_error(std::string("hip: ") + hipGetErrorString(_e)); } while (0)

int64_t muse_ipc_alloc(int64_t size, int finegrained) {
    void* p = nullptr;
    if (finegrained) MUSE_HIPOK(hipExtMallocWithFlags(&p, size, hipDeviceMallocFinegrained));
    else             MUSE_HIPOK(hipMalloc(&p, size));
    MUSE_HIPOK(hipMemset(p, 0, size));
    MUSE_HIPOK(hipStreamSynchronize(nullptr));
    return (int64_t)(uintptr_t)p;
}
void muse_ipc_free(int64_t p) { if (p) (void)hipFree((void*)(uintptr_t)p); }

int64_t muse_host_alloc(int64_t size) {
    void* p = nullptr;
    MUSE_HIPOK(hipHostMalloc(&p, size, hipHostMallocCoherent | hipHostMallocMapped |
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
void muse_host_free(int64_t p) { if (p) (void)hipHostFree((void*)(uintptr_t)p); }

int muse_enable_peer(int peer) {
    int self = 0, can = 0;
    if (hipGetDevice(&self) != hipSuccess) return RAD_E_DEVICE;
    if (self == peer) return RAD_OK;
    if (hipDeviceCanAccessPeer(&can, self, peer) != hipSuccess || !can) return RAD_E_UNSUPPORTED;
    const hipError_t e = hipDeviceEnablePeerAccess(peer, 0);
    if (e == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); return RAD_OK; }
    if (e != hipSuccess) { (void)hipGetLastError(); return RAD_E_DEVICE; }
    return RAD_OK;
}

struct MuseArPeers4 {
    int4*         scratch[3];
    unsigned int* flags[3];
    int           rank[3];
};

struct MuseArInst {
    long long group        = 0;
    int       rank         = 0;
    int       world        = 2;
    int       host         = 0;
    int64_t      max_numel    = 0;
    int64_t      slot_bytes   = 0;
    int64_t      slot16       = 0;
    int       max_blocks   = kArMaxBlocks2Rank;
    int64_t      my_scratch   = 0;
    int64_t      my_flags     = 0;
    int64_t      my_seq       = 0;
    int64_t      gate_ctr     = 0;
    int64_t      my_stage     = 0;
#if defined(KTQ_PPC_SECTIONS)
    ktq_ppc::Meeting* sec     = nullptr;   /* owns my_scratch and my_flags when set */
#endif
    int64_t      peer_scratch[kMaxArPeers] = { 0, 0, 0 };
    int64_t      peer_flags[kMaxArPeers]   = { 0, 0, 0 };
    int       peer_rank[kMaxArPeers]    = { 0, 0, 0 };
};

struct Rendezvous {
    std::mutex              m;
    std::condition_variable cv;
    int      world        = 2;
    uint32_t arrived_mask = 0;
    int      epoch        = 0;
    int      failed       = 0;
    int      failed_epoch = -1;
    int64_t     scratch[4]   = { 0, 0, 0, 0 };
    int64_t     flags[4]     = { 0, 0, 0, 0 };
    int      dev[4]       = { 0, 0, 0, 0 };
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

std::mutex                                   g_rv_mu;
std::map<RvKey, std::unique_ptr<Rendezvous>> g_rvs;

Rendezvous& rv_for(const RvKey& key) {
    std::lock_guard<std::mutex> lk(g_rv_mu);
    auto& r = g_rvs[key];
    if (!r) {
        r.reset(new Rendezvous());
        r->world = key.world;
    }
    return *r;
}

int rv_barrier(Rendezvous& rv, int rank) {
    const uint32_t bit = 1u << (unsigned)rank;
    const uint32_t all = (1u << (unsigned)rv.world) - 1u;
    std::unique_lock<std::mutex> lk(rv.m);
    const int e = rv.epoch;
    rv.arrived_mask |= bit;
    if (rv.arrived_mask == all) {
        const bool bad = rv.failed != 0;
        if (bad) rv.failed_epoch = e;
        rv.arrived_mask = 0;
        rv.failed = 0;
        rv.epoch++;
        rv.cv.notify_all();
        return bad ? RAD_E_STATE : RAD_OK;
    }
    const bool ok = rv.cv.wait_for(lk, std::chrono::seconds(60),
                                   [&] { return rv.epoch != e; });
    if (!ok) {
        rv.arrived_mask &= ~bit;
        return RAD_E_STATE;
    }
    return rv.failed_epoch == e ? RAD_E_STATE : RAD_OK;
}

void rv_fail(Rendezvous& rv, int rank) {
    const uint32_t bit = 1u << (unsigned)rank;
    const uint32_t all = (1u << (unsigned)rv.world) - 1u;
    std::lock_guard<std::mutex> lk(rv.m);
    rv.failed = 1;
    rv.arrived_mask |= bit;
    if (rv.arrived_mask == all) {
        rv.failed_epoch = rv.epoch;
        rv.arrived_mask = 0;
        rv.failed = 0;
        rv.epoch++;
        rv.cv.notify_all();
    }
}

struct MuseRvGuard {
    Rendezvous* rv;
    int         rank;
    MuseRvGuard(Rendezvous& r, int rk) : rv(&r), rank(rk) {}
    void disarm() { rv = nullptr; }
    ~MuseRvGuard() { if (rv) rv_fail(*rv, rank); }
};

void free_inst(MuseArInst* in) {
    if (!in) return;
#if defined(KTQ_PPC_SECTIONS)
    if (in->sec) {
        ktq_ppc::leave(in->sec);
        in->sec = nullptr;
        in->my_scratch = in->my_flags = 0;
    }
#endif
    if (in->host) {
        muse_host_free(in->my_scratch);
        muse_host_free(in->my_flags);
    } else {
        muse_ipc_free(in->my_scratch);
        muse_ipc_free(in->my_flags);
    }
    muse_ipc_free(in->my_seq);
    muse_ipc_free(in->my_stage);
    in->my_scratch = in->my_flags = in->my_seq = in->gate_ctr = in->my_stage = 0;
}

int build_inst(MuseArInst* in, long long group, int world, int rank,
               long long max_numel, int host) {
    if ((world != 2 && world != 4) || rank < 0 || rank >= world || max_numel <= 0)
        return RAD_E_INVAL;
    in->group      = group;
    in->rank       = rank;
    in->world      = world;
    in->host       = host;
    in->max_numel  = (int64_t)max_numel;
    in->slot_bytes = align16((int64_t)max_numel * 2L);
    in->slot16     = in->slot_bytes / 16L;
    in->max_blocks = r4d_chain_unbounded()
                         ? kArMaxBlocksUnbound
                         : (world == 2 ? kArMaxBlocks2Rank : kArMaxBlocks4Rank);

#if defined(KTQ_PPC_SECTIONS)
    /* Brilliance: one process per card. The peers are other processes, so the ranks meet in a named
     * section (r4d_ppc_section.h) in place of the table of pointers below. */
    if (ktq_ppc::on()) {
        if (!host) {
            std::fprintf(stderr, "[libr4d_museglimmer] process-per-card: a muse all-reduce collective over peer access cannot hold "
                         "between processes; set p2p: off or auto\n");
            return RAD_E_UNSUPPORTED;
        }
        const int64_t sc = (world == 2 ? 2L : 2L * (int64_t)world) * in->slot_bytes;
        const int64_t fl = (int64_t)((world == 2 ? 3 : world) * in->max_blocks) * 4L + kWakeBytes;
        try {
            if (world == 2) in->my_stage = muse_ipc_alloc(sc, 0);
            in->my_seq   = muse_ipc_alloc(seq_words(in->max_blocks) * 4L, 0);
            in->gate_ctr = in->my_seq + 2L * (int64_t)in->max_blocks * 4L;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[libr4d_museglimmer] ar_sandwich init failed: %s\n", e.what());
            return RAD_E_DEVICE;
        }
        const int jrc = ktq_ppc::join(&in->sec, "libr4d_museglimmer", "muse", group, world, rank, max_numel,
                                      sc, fl, in->max_blocks, ktq_ppc::hip_registrar());
        if (jrc != RAD_OK) return jrc;
        in->my_scratch = in->sec->scratch(rank);
        in->my_flags   = in->sec->flags(rank);
        for (int r = 0, p = 0; r < world; ++r) {
            if (r == rank) continue;
            in->peer_scratch[p] = in->sec->scratch(r);
            in->peer_flags[p]   = in->sec->flags(r);
            in->peer_rank[p++]  = r;
        }
        return RAD_OK;
    }
#endif

    Rendezvous& rv = rv_for(RvKey{ group, world, max_numel, host });
    MuseRvGuard guard(rv, rank);

    int dev = 0;
    try {
        if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
        const int64_t scratch_bytes = (world == 2)
            ? (2L * in->slot_bytes)
            : (2L * (int64_t)world * in->slot_bytes);
        const int64_t flag_bytes = (world == 2)
            ? ((int64_t)(3 * in->max_blocks) * 4L + kWakeBytes)
            : ((int64_t)(world * in->max_blocks) * 4L + kWakeBytes);
        if (host) {
            in->my_scratch = muse_host_alloc(scratch_bytes);
            in->my_flags   = muse_host_alloc(flag_bytes);
            if (world == 2) in->my_stage = muse_ipc_alloc(scratch_bytes, 0);
        } else {
            in->my_scratch = muse_ipc_alloc(scratch_bytes, 1);
            in->my_flags   = muse_ipc_alloc(flag_bytes, 1);
        }
        in->my_seq   = muse_ipc_alloc(seq_words(in->max_blocks) * 4L, 0);
        in->gate_ctr = in->my_seq + 2L * (int64_t)in->max_blocks * 4L;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[libr4d_museglimmer] ar_sandwich init failed: %s\n", e.what());
        return RAD_E_DEVICE;
    }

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
    int rc = rv_barrier(rv, rank);
    if (rc != RAD_OK) { guard.disarm(); clear_rv(); return rc; }

    int pi = 0;
    for (int r = 0; r < world; ++r) {
        if (r == rank) continue;
        if (!rv.scratch[r] || !rv.flags[r]) { clear_rv(); return RAD_E_STATE; }
        in->peer_scratch[pi] = rv.scratch[r];
        in->peer_flags[pi]   = rv.flags[r];
        in->peer_rank[pi]    = r;
        ++pi;
        if (!host && rv.dev[r] != dev) {
            const int prc = muse_enable_peer(rv.dev[r]);
            if (prc != RAD_OK) {
                std::fprintf(stderr, "[libr4d_museglimmer] enable_peer(%d -> %d) failed (%d)\n",
                             dev, rv.dev[r], prc);
                clear_rv();
                return prc;
            }
        }
    }
    rc = rv_barrier(rv, rank);
    guard.disarm();
    if (rc != RAD_OK) clear_rv();
    return rc;
}

struct CacheKey {
    long long group;
    int       world;
    int       rank;
    long long numel;
    int       host;
    bool operator==(const CacheKey& o) const {
        return group == o.group && world == o.world && rank == o.rank &&
               numel == o.numel && host == o.host;
    }
};
struct CacheSlot {
    CacheKey    key;
    MuseArInst* in = nullptr;
    int         refs = 0;
};
std::mutex             g_cache_mu;
std::vector<CacheSlot> g_cache;

int acquire_inst(const CacheKey& k, MuseArInst** out) {
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (CacheSlot& s : g_cache) {
            if (s.key == k && s.in) { ++s.refs; *out = s.in; return RAD_OK; }
        }
    }
    MuseArInst* in = new (std::nothrow) MuseArInst();
    if (!in) return RAD_E_NOMEM;
    const int rc = build_inst(in, k.group, k.world, k.rank, k.numel, k.host);
    if (rc != RAD_OK) { free_inst(in); delete in; return rc; }
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        g_cache.push_back(CacheSlot{ k, in, 1 });
    }
    *out = in;
    return RAD_OK;
}

void release_inst(MuseArInst* in) {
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

/* ---- device WHT6, 4-rank, and norm helpers -------------------------------------------------- */

__device__ __forceinline__ uint4 muse_i4_to_u4(int4 v) {
    return make_uint4((uint32_t)v.x, (uint32_t)v.y, (uint32_t)v.z, (uint32_t)v.w);
}

__device__ __forceinline__ int4 muse_u4_to_i4(uint4 v) {
    return make_int4((int)v.x, (int)v.y, (int)v.z, (int)v.w);
}

__device__ __forceinline__ float muse_ar_gain_at(const void* w, uint32_t i, int wf32) {
    return wf32 ? reinterpret_cast<const float*>(w)[i]
                : bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[i]);
}

__device__ __forceinline__ void muse_ar_load_gain8(const void* __restrict__ w, uint32_t q, int wf32,
                                                   float (&g)[8]) {
    if (wf32) {
        const float4* const w4 = reinterpret_cast<const float4*>(w);
        const float4 lo = w4[2u * q];
        const float4 hi = w4[2u * q + 1u];
        g[0] = lo.x; g[1] = lo.y; g[2] = lo.z; g[3] = lo.w;
        g[4] = hi.x; g[5] = hi.y; g[6] = hi.z; g[7] = hi.w;
    } else {
        const uint4 v = reinterpret_cast<const uint4*>(w)[q];
        g[0] = bf16w_lo(v.x); g[1] = bf16w_hi(v.x);
        g[2] = bf16w_lo(v.y); g[3] = bf16w_hi(v.y);
        g[4] = bf16w_lo(v.z); g[5] = bf16w_hi(v.z);
        g[6] = bf16w_lo(v.w); g[7] = bf16w_hi(v.w);
    }
}

__device__ __forceinline__ float muse_ar_sumsq_u4(uint4 v) {
    const float f0 = bf16w_lo(v.x), f1 = bf16w_hi(v.x);
    const float f2 = bf16w_lo(v.y), f3 = bf16w_hi(v.y);
    const float f4 = bf16w_lo(v.z), f5 = bf16w_hi(v.z);
    const float f6 = bf16w_lo(v.w), f7 = bf16w_hi(v.w);
    return ((f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3)) +
           ((f4 * f4 + f5 * f5) + (f6 * f6 + f7 * f7));
}

__device__ __forceinline__ uint4 muse_ar_add_bf16x8(uint4 a, uint4 b) {
    return make_uint4(
        bf16x2_rne_nan(bf16w_lo(a.x) + bf16w_lo(b.x), bf16w_hi(a.x) + bf16w_hi(b.x)),
        bf16x2_rne_nan(bf16w_lo(a.y) + bf16w_lo(b.y), bf16w_hi(a.y) + bf16w_hi(b.y)),
        bf16x2_rne_nan(bf16w_lo(a.z) + bf16w_lo(b.z), bf16w_hi(a.z) + bf16w_hi(b.z)),
        bf16x2_rne_nan(bf16w_lo(a.w) + bf16w_lo(b.w), bf16w_hi(a.w) + bf16w_hi(b.w)));
}

/* Ascending-rank (0, 1, 2, 3) FP32 accumulation -> single BF16 RNE rounding (bit-identical). */
__device__ __forceinline__ uint4 muse_ar4_fold_u4(uint4 self_v, const int4* my_slot_row,
                                                  int slot_stride16, int my_rank, uint32_t q) {
    float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint4 v = (r == my_rank)
            ? self_v
            : muse_i4_to_u4(my_slot_row[(size_t)r * (size_t)slot_stride16 + (size_t)q]);
        acc[0] += bf16w_lo(v.x); acc[1] += bf16w_hi(v.x);
        acc[2] += bf16w_lo(v.y); acc[3] += bf16w_hi(v.y);
        acc[4] += bf16w_lo(v.z); acc[5] += bf16w_hi(v.z);
        acc[6] += bf16w_lo(v.w); acc[7] += bf16w_hi(v.w);
    }
    return make_uint4(bf16x2_rne_nan(acc[0], acc[1]),
                      bf16x2_rne_nan(acc[2], acc[3]),
                      bf16x2_rne_nan(acc[4], acc[5]),
                      bf16x2_rne_nan(acc[6], acc[7]));
}

template <typename PRE, typename PEERS>
__device__ __forceinline__ void muse_ar4_handshake(const PEERS& peers,
                                                   unsigned int* my_flags, unsigned int b,
                                                   int my_rank, unsigned int sq,
                                                   const PRE& prefetch) {
    __threadfence_system();
    lds_barrier();
    const unsigned int tid = threadIdx.x;
    if (tid == 0u) {
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            __hip_atomic_store(&peers.flags[p][(size_t)b * 4u + (size_t)my_rank], sq,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
    /* Overlap local HBM prefetch with the 4-rank PCIe / mailbox round-trip. */
    prefetch();
    if (tid < 3u) {
        const unsigned int* const f = &my_flags[(size_t)b * 4u + (size_t)peers.rank[tid]];
        unsigned long long z = 0ull, t0 = 0ull;
        while (ktq_ar::waiting(__hip_atomic_load(f, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM),
                               sq, my_flags + my_rank)) {
            __builtin_amdgcn_s_sleep(2);
            if (++z > R4D_AR_SPIN_MAX || r4d_ar_spin_late(z, t0)) ktq_ar::deadline();
        }
    }
    lds_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

struct MuseArRotArgs {
    const uint16_t* suh[4];
    uint16_t*       aq_out;
    uint32_t        aq_ld;
    int             planes;
};

/* Stash post-handshake scalar args in LDS once (tid == 0 before r4d_ar_seq_take's barrier) and
 * reload lazily via AS(3) ds_load + readfirstlane after the P2P handshake barriers so peak SGPR
 * usage stays below RDNA 4's 106-SGPR ceiling without flat_load VGPR bloat (0 SGPR spills). */
struct MuseArTailCfg {
    uintptr_t x;
    uintptr_t w_post;
    uintptr_t w_pre;
    uintptr_t h_out;
    uintptr_t suh[4];
    uintptr_t aq_out;
    uintptr_t gate;
    uintptr_t gate_ctr;
    uint32_t  x_ld;
    uint32_t  h_ld;
    uint32_t  aq_ld;
    int       planes;
    uint32_t  post_eps_bits;
    uint32_t  pre_eps_bits;
    uint32_t  wadd_bits;
    int       wp_f32;
    int       wg_f32;
    uintptr_t pf_w;       /* optional next-GEMM weight warmed during TP4 hop-1 handshake */
    uint32_t  pf_bytes;   /* host-clamped, 16B-aligned-down, <= kHop1PfCapBytes */
    int       hop1_pf;    /* RADIANCE_MUSE_AR_HOP1_PF gate */
};

using MuseArTailLds = MuseArTailCfg;

#define MUSE_TAIL_U32(t, f)    ((uint32_t)const_cast<const volatile MuseArTailLds*>(t)->f)
#define MUSE_TAIL_I32(t, f)    ((int)__builtin_amdgcn_readfirstlane((uint32_t)const_cast<const volatile MuseArTailLds*>(t)->f))
#define MUSE_TAIL_F32(t, f)    (__uint_as_float((uint32_t)const_cast<const volatile MuseArTailLds*>(t)->f))
#define MUSE_TAIL_PTR(T, t, f) (reinterpret_cast<T>((uintptr_t)const_cast<const volatile MuseArTailLds*>(t)->f))

template <bool WITH_PRE, bool ROT>
__device__ __forceinline__ void muse_ar_store_tail(
    MuseArTailLds* s_tail, uint32_t tid,
    uint16_t* x, uint32_t x_ld, const void* w_post, const void* w_pre,
    uint16_t* h_out, uint32_t h_ld, const MuseArRotArgs& rot,
    float post_eps, float pre_eps, float wadd, int wp_f32, int wg_f32,
    long long* gate, unsigned int* gate_ctr,
    const void* pf_w = nullptr, uint32_t pf_bytes = 0u, int hop1_pf = 0) {
    if (tid != 0u) return;
    s_tail->x             = reinterpret_cast<uintptr_t>(x);
    s_tail->x_ld          = x_ld;
    s_tail->w_post        = reinterpret_cast<uintptr_t>(w_post);
    s_tail->post_eps_bits = __float_as_uint(post_eps);
    s_tail->wadd_bits     = __float_as_uint(wadd);
    s_tail->wp_f32        = wp_f32;
    s_tail->gate          = reinterpret_cast<uintptr_t>(gate);
    s_tail->gate_ctr      = reinterpret_cast<uintptr_t>(gate_ctr);
    s_tail->pf_w          = reinterpret_cast<uintptr_t>(pf_w);
    s_tail->pf_bytes      = pf_bytes;
    s_tail->hop1_pf       = hop1_pf;
    s_tail->w_pre         = 0;  /* WITH_PRE-only below; hop1 warm must see a null guard */
    s_tail->h_out         = 0;
    if constexpr (WITH_PRE) {
        s_tail->w_pre        = reinterpret_cast<uintptr_t>(w_pre);
        s_tail->h_out        = reinterpret_cast<uintptr_t>(h_out);
        s_tail->h_ld         = h_ld;
        s_tail->pre_eps_bits = __float_as_uint(pre_eps);
        s_tail->wg_f32       = wg_f32;
    }
    if constexpr (ROT) {
        s_tail->suh[0] = reinterpret_cast<uintptr_t>(rot.suh[0]);
        s_tail->suh[1] = reinterpret_cast<uintptr_t>(rot.suh[1]);
        s_tail->suh[2] = reinterpret_cast<uintptr_t>(rot.suh[2]);
        s_tail->suh[3] = reinterpret_cast<uintptr_t>(rot.suh[3]);
        s_tail->aq_out = reinterpret_cast<uintptr_t>(rot.aq_out);
        s_tail->aq_ld  = rot.aq_ld;
        s_tail->planes = rot.planes;
    }
}

/* Wave 17: warm (read-only, discarded) the next GEMM's leading weight bytes plus this
 * sandwich's own w_post/w_pre gains during the TP4 hop-1 PCIe handshake, when the block
 * would otherwise idle. Pure L2/TLB warming: no LDS, flags, seq or arithmetic change,
 * so every rank still folds the same wire values (lossless). All accesses are 16B-aligned
 * uint4 loads strided by kArThr; host clamps pf_bytes to the actual weight bytes and
 * 16B-aligns it down, and gain byte counts are n * elem_size aligned down to 16. */
__device__ __forceinline__ void muse_ar_hop1_warm(const MuseArTailLds* s_tail, uint32_t tid,
                                                  uint32_t n) {
    if (!MUSE_TAIL_I32(s_tail, hop1_pf)) return;
    auto warm16 = [&](const void* p, uint32_t bytes) {
        if (!p || bytes < 16u || ((uintptr_t)p & 15u) != 0u) return;
        const uint32_t nvec = bytes >> 4;
        const uint4* v = reinterpret_cast<const uint4*>(p);
        for (uint32_t q = tid; q < nvec; q += kArThr) {
            uint4 t = v[q];
            asm volatile("" : : "r"(t.x), "r"(t.y), "r"(t.z), "r"(t.w) : "memory");
        }
    };
    const uint32_t pfb = MUSE_TAIL_U32(s_tail, pf_bytes);
    if (pfb) warm16(MUSE_TAIL_PTR(const void*, s_tail, pf_w), pfb);
    warm16(MUSE_TAIL_PTR(const void*, s_tail, w_post),
           (uint32_t)(n * (uint32_t)(MUSE_TAIL_I32(s_tail, wp_f32) ? 4u : 2u)) & ~15u);
    const void* const wpre = MUSE_TAIL_PTR(const void*, s_tail, w_pre);
    if (wpre) warm16(wpre, (uint32_t)(n * (uint32_t)(MUSE_TAIL_I32(s_tail, wg_f32) ? 4u : 2u)) & ~15u);
}

/* Contiguous 128-element per-wave pre-RMSNorm + multi-plane suh + FWHT128 -> aq_f16 epilogue.
 * Reads updated BF16 residual xn_src (from LDS when n <= 16384, avoiding HBM re-reads), writes
 * optional BF16 h_out (when hr != nullptr), and writes planes in [1..4] of rotated FP16 output
 * with wave-ballot SSUH dedup so identical suh planes skip redundant FWHT128 math. */
template <bool VEC8>
__device__ __forceinline__ void muse_ar_rot_epilogue(
    const uint16_t* __restrict__ xn_src, const MuseArTailLds* s_tail,
    uint32_t row, uint32_t n, float inv2, uint32_t lane, uint32_t wave) {
    const void*     const w_pre  = MUSE_TAIL_PTR(const void*, s_tail, w_pre);
    const int             wg_f32 = MUSE_TAIL_I32(s_tail, wg_f32);
    const float           wadd   = MUSE_TAIL_F32(s_tail, wadd_bits);
    uint16_t*       const h_out  = MUSE_TAIL_PTR(uint16_t*, s_tail, h_out);
    uint16_t*       const hr     = h_out ? (h_out + (size_t)row * MUSE_TAIL_U32(s_tail, h_ld)) : nullptr;
    uint16_t*       const aqr    = MUSE_TAIL_PTR(uint16_t*, s_tail, aq_out) +
                                   (size_t)row * MUSE_TAIL_U32(s_tail, aq_ld);
    const int             planes = MUSE_TAIL_I32(s_tail, planes);
    const uint16_t* const suh0   = MUSE_TAIL_PTR(const uint16_t*, s_tail, suh[0]);
    const uint32_t        n_blks = n >> 7;
    for (uint32_t blk = wave; blk < n_blks; blk += kArWaves) {
        const uint32_t off = (blk << 7) + (lane << 2);
        const uint2 vx = *reinterpret_cast<const uint2*>(xn_src + off);
        float gg[4];
        if (wg_f32) {
            if constexpr (VEC8) {
                const float4 g4 = *reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(w_pre) + off);
                gg[0] = g4.x; gg[1] = g4.y; gg[2] = g4.z; gg[3] = g4.w;
            } else {
                const float* const gp = reinterpret_cast<const float*>(w_pre) + off;
                gg[0] = gp[0]; gg[1] = gp[1]; gg[2] = gp[2]; gg[3] = gp[3];
            }
        } else {
            const uint2 g2 = *reinterpret_cast<const uint2*>(
                reinterpret_cast<const uint16_t*>(w_pre) + off);
            gg[0] = bf16w_lo(g2.x); gg[1] = bf16w_hi(g2.x);
            gg[2] = bf16w_lo(g2.y); gg[3] = bf16w_hi(g2.y);
        }
        const uint2 h2 = make_uint2(
            bf16x2_rne_nan((bf16w_lo(vx.x) * inv2) * (gg[0] + wadd),
                           (bf16w_hi(vx.x) * inv2) * (gg[1] + wadd)),
            bf16x2_rne_nan((bf16w_lo(vx.y) * inv2) * (gg[2] + wadd),
                           (bf16w_hi(vx.y) * inv2) * (gg[3] + wadd)));
        if (hr) *reinterpret_cast<uint2*>(hr + off) = h2;

        const uint2 s0 = *reinterpret_cast<const uint2*>(suh0 + off);
        const uint2 r0 = r4d_rotate128_bf16_x4(h2, s0, (int)lane);
        *reinterpret_cast<uint2*>(aqr + off) = r0;
        uint2 s_prev = s0, r_prev = r0;
#pragma unroll
        for (int p = 1; p < 4; ++p) {
            if (p < planes) {
                const uint16_t* const suhp = MUSE_TAIL_PTR(const uint16_t*, s_tail, suh[p]);
                const uint2 sp = *reinterpret_cast<const uint2*>(suhp + off);
                uint2 rp;
                if (__builtin_amdgcn_ballot_w32((sp.x != s0.x) || (sp.y != s0.y)) == 0u) {
                    rp = r0;
                } else if (__builtin_amdgcn_ballot_w32((sp.x != s_prev.x) || (sp.y != s_prev.y)) == 0u) {
                    rp = r_prev;
                } else {
                    rp = r4d_rotate128_bf16_x4(h2, sp, (int)lane);
                }
                s_prev = sp;
                r_prev = rp;
                *reinterpret_cast<uint2*>(aqr + (size_t)p * n + off) = rp;
            }
        }
    }
}

/* Shared register-staged Pass 1 / Pass 2 / Pass 3 sandwich norm over v_br[k] and v_x[k]. */
template <bool WITH_PRE, bool ROT = false>
__device__ __forceinline__ void muse_ar_vec8_sandwich_tail(
    uint4 (&v_br)[kArMaxVec], uint4 (&v_x)[kArMaxVec],
    uint16_t* __restrict__ s_xn, const MuseArTailLds* s_tail, uint32_t row,
    uint32_t n, uint32_t wpr, uint32_t tid, uint32_t lane, uint32_t wave,
    float (&s_lds)[kArWaves]) {
    float ss1 = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < kArMaxVec; ++k) {
        const uint32_t q = tid + k * kArThr;
        if (q < wpr) ss1 += muse_ar_sumsq_u4(v_br[k]);
    }
    ss1 = r4d_wave_sum(ss1);
    if (lane == 0u) s_lds[wave] = ss1;
    lds_barrier();
    float tot1 = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kArWaves; ++w) tot1 += s_lds[w];
    const float inv1 = rsqrtf(tot1 / (float)n + MUSE_TAIL_F32(s_tail, post_eps_bits));

    uint4* const x4     = reinterpret_cast<uint4*>(
        MUSE_TAIL_PTR(uint16_t*, s_tail, x) + (size_t)row * MUSE_TAIL_U32(s_tail, x_ld));
    const void* const w_post = MUSE_TAIL_PTR(const void*, s_tail, w_post);
    const int         wp_f32 = MUSE_TAIL_I32(s_tail, wp_f32);
    const float       wadd   = MUSE_TAIL_F32(s_tail, wadd_bits);
    uint4* const s_xn4 = ROT ? reinterpret_cast<uint4*>(s_xn) : nullptr;
    float ss2 = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < kArMaxVec; ++k) {
        const uint32_t q = tid + k * kArThr;
        if (q < wpr) {
            float gp[8];
            muse_ar_load_gain8(w_post, q, wp_f32, gp);
            const uint4 vb = v_br[k];
            const uint4 vx = v_x[k];
            const uint32_t db[4] = { vb.x, vb.y, vb.z, vb.w };
            const uint32_t dx[4] = { vx.x, vx.y, vx.z, vx.w };
            uint32_t dn[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p0 = bf16_to_f32(f32_to_bf16((bf16w_lo(db[j]) * inv1) * (gp[2 * j] + wadd)));
                const float p1 = bf16_to_f32(f32_to_bf16((bf16w_hi(db[j]) * inv1) * (gp[2 * j + 1] + wadd)));
                dn[j] = bf16x2_rne_nan(bf16w_lo(dx[j]) + p0, bf16w_hi(dx[j]) + p1);
            }
            const uint4 vxn = make_uint4(dn[0], dn[1], dn[2], dn[3]);
            x4[q] = vxn;
            if constexpr (WITH_PRE) {
                if constexpr (ROT) s_xn4[q] = vxn;
                else               v_x[k] = vxn;
                ss2 += muse_ar_sumsq_u4(vxn);
            }
        }
    }

    if constexpr (WITH_PRE) {
        ss2 = r4d_wave_sum(ss2);
        lds_barrier();
        if (lane == 0u) s_lds[wave] = ss2;
        lds_barrier();
        float tot2 = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kArWaves; ++w) tot2 += s_lds[w];
        const float inv2 = rsqrtf(tot2 / (float)n + MUSE_TAIL_F32(s_tail, pre_eps_bits));

        if constexpr (ROT) {
            muse_ar_rot_epilogue<true>(s_xn, s_tail, row, n, inv2, lane, wave);
        } else {
            const void* const w_pre  = MUSE_TAIL_PTR(const void*, s_tail, w_pre);
            const int         wg_f32 = MUSE_TAIL_I32(s_tail, wg_f32);
            uint4*      const h4     = reinterpret_cast<uint4*>(
                MUSE_TAIL_PTR(uint16_t*, s_tail, h_out) + (size_t)row * MUSE_TAIL_U32(s_tail, h_ld));
#pragma unroll
            for (uint32_t k = 0; k < kArMaxVec; ++k) {
                const uint32_t q = tid + k * kArThr;
                if (q < wpr) {
                    float gg[8];
                    muse_ar_load_gain8(w_pre, q, wg_f32, gg);
                    const uint4 vx = v_x[k];
                    const uint32_t dx[4] = { vx.x, vx.y, vx.z, vx.w };
                    uint32_t dh[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        dh[j] = bf16x2_rne_nan((bf16w_lo(dx[j]) * inv2) * (gg[2 * j] + wadd),
                                               (bf16w_hi(dx[j]) * inv2) * (gg[2 * j + 1] + wadd));
                    }
                    h4[q] = make_uint4(dh[0], dh[1], dh[2], dh[3]);
                }
            }
        }
    }
}

__device__ __forceinline__ float w6_bf16_round(float v) {
    unsigned int u = __float_as_uint(v);
    const unsigned int lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return __uint_as_float(u & 0xffff0000u);
}

template <int M>
__device__ __forceinline__ void w6_xstage(float* v, int lig) {
    const unsigned int sm = (lig & M) ? 0x80000000u : 0u;
#pragma unroll
    for (int i = 0; i < kW6Epl; ++i) {
        const float o = r4d_xor_lane<M>(v[i]);
        v[i] = __int_as_float(__float_as_int(v[i]) ^ sm) + o;
    }
}

__device__ __forceinline__ void w6_wht(float* v, int lig) {
#pragma unroll
    for (int h = 1; h < kW6Epl; h <<= 1)
#pragma unroll
        for (int i = 0; i < kW6Epl; ++i)
            if ((i & h) == 0) {
                const float x = v[i], y = v[i ^ h];
                v[i] = x + y;
                v[i ^ h] = x - y;
            }
    w6_xstage<1>(v, lig);
    w6_xstage<2>(v, lig);
    w6_xstage<4>(v, lig);
    const float nrm = rsqrtf((float)kW6Group);
#pragma unroll
    for (int i = 0; i < kW6Epl; ++i) v[i] *= nrm;
}

/* ---- TP2 Exact BF16 wire (WIRE=0): zero dynamic LDS when !ROT, persistent for M <= 128 ---- */

template <bool WITH_PRE, bool VEC8, bool ROT = false>
__device__ __forceinline__ void muse_ar_sandwich_exact_body(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ br,
    const void* __restrict__ w_post, const void* __restrict__ w_pre,
    uint16_t* __restrict__ h_out, MuseArRotArgs rot,
    uint32_t M, uint32_t n, uint32_t x_ld, uint32_t br_ld, uint32_t h_ld,
    float post_eps, float pre_eps, float wadd, int wp_f32, int wg_f32,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, int64_t stage,
    long long* gate, unsigned int* gate_ctr) {
    extern __shared__ unsigned char s_dyn[];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long    s_gate_word;
    __shared__ float        s_lds[kArWaves];
    __shared__ MuseArTailCfg s_tail;

    uint16_t* const s_xn = (ROT && n <= 16384u) ? reinterpret_cast<uint16_t*>(s_dyn) : nullptr;
    const uint32_t b       = blockIdx.x;
    const uint32_t nb      = gridDim.x;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wave    = tid >> 5;
    const uint32_t wpr     = n >> 3;
    const uint32_t my_rows = (M - 1u - b) / nb + 1u;
    const long long link_w = r4d_ar_link_word(gate, tid);
    if (tid == 0u) s_gate_word = link_w;
    muse_ar_store_tail<WITH_PRE, ROT>(
        &s_tail, tid, x, x_ld, w_post, w_pre, h_out, h_ld, rot,
        post_eps, pre_eps, wadd, wp_f32, wg_f32, gate, gate_ctr);

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot, my_rows);

    for (uint32_t it = 0u; it < my_rows; ++it) {
        const uint32_t     row = b + it * nb;
        const unsigned int sq  = s_seq + it;
        const uint16_t* const brr = br + (size_t)row * br_ld;
        const int4* const br4     = reinterpret_cast<const int4*>(brr);

        int4*       const ps = peer_base + (size_t)s_slot * slot_stride16 + (size_t)row * wpr;
        const int4* const ms = my_base   + (size_t)s_slot * slot_stride16 + (size_t)row * wpr;
        const unsigned int e0 = 4u * row * wpr;

        if constexpr (VEC8) {
            uint4 v_br[kArMaxVec];
            uint4 v_x[kArMaxVec];
            uint4 v_peer[kArMaxVec];

            r4d_ar_word_handshake_prefetch(
                peer_flags, my_flags, nbw, sq & 1u, b, sq,
                [&](unsigned int& hh) {
#pragma unroll
                    for (uint32_t k = 0; k < kArMaxVec; ++k) {
                        const uint32_t q = tid + k * kArThr;
                        if (q < wpr) {
                            const int4 v = br4[q];
                            v_br[k] = muse_i4_to_u4(v);
                            ps[q] = v;
                            hh += r4d_archk_u4(v, e0 + 4u * q);
                        }
                    }
                },
                [&]() {
                    const uint4* const x4 = reinterpret_cast<const uint4*>(
                        MUSE_TAIL_PTR(uint16_t*, &s_tail, x) + (size_t)row * MUSE_TAIL_U32(&s_tail, x_ld));
#pragma unroll
                    for (uint32_t k = 0; k < kArMaxVec; ++k) {
                        const uint32_t q = tid + k * kArThr;
                        if (q < wpr) v_x[k] = x4[q];
                    }
                },
                [&](unsigned int& hh) {
#pragma unroll
                    for (uint32_t k = 0; k < kArMaxVec; ++k) {
                        const uint32_t q = tid + k * kArThr;
                        if (q < wpr) {
                            const int4 v = ms[q];
                            v_peer[k] = muse_i4_to_u4(v);
                            hh += r4d_archk_u4(v, e0 + 4u * q);
                        }
                    }
                });

            if (it + 1u == my_rows) {
                r4d_ar_link_landed(MUSE_TAIL_PTR(long long*, &s_tail, gate), (tid == 0u) ? s_gate_word : 0LL,
                                   MUSE_TAIL_PTR(unsigned int*, &s_tail, gate_ctr), nb, tid);
            }

#pragma unroll
            for (uint32_t k = 0; k < kArMaxVec; ++k) {
                const uint32_t q = tid + k * kArThr;
                if (q < wpr) v_br[k] = muse_ar_add_bf16x8(v_br[k], v_peer[k]);
            }
            muse_ar_vec8_sandwich_tail<WITH_PRE, ROT>(
                v_br, v_x, s_xn, &s_tail, row, n, wpr, tid, lane, wave, s_lds);
        } else {
            const int64_t md = r4d_archk_md(stage, my_base);
            r4d_ar_word_handshake(
                peer_flags, my_flags, nbw, sq & 1u, b, sq,
                [&](unsigned int& hh) {
                    for (uint32_t q = tid; q < wpr; q += kArThr) {
                        const int4 v = br4[q];
                        ps[q] = v;
                        hh += r4d_archk_u4(v, e0 + 4u * q);
                    }
                },
                [&](unsigned int& hh) {
                    for (uint32_t q = tid; q < wpr; q += kArThr) {
                        const int4 v = r4d_archk_keep(&ms[q], md);
                        hh += r4d_archk_u4(v, e0 + 4u * q);
                    }
                });

            if (md) {
                __threadfence_block();
                __syncthreads();
            }
            if (it + 1u == my_rows) {
                r4d_ar_link_landed(MUSE_TAIL_PTR(long long*, &s_tail, gate), (tid == 0u) ? s_gate_word : 0LL,
                                   MUSE_TAIL_PTR(unsigned int*, &s_tail, gate_ctr), nb, tid);
            }
            const uint16_t* const prr = reinterpret_cast<const uint16_t*>(r4d_archk_moved(ms, md));

            float ss1 = 0.0f;
            for (uint32_t i = tid; i < n; i += kArThr) {
                const uint16_t bv = f32_to_bf16(bf16_to_f32(brr[i]) + bf16_to_f32(prr[i]));
                const float    vf = bf16_to_f32(bv);
                ss1 += vf * vf;
            }
            ss1 = r4d_wave_sum(ss1);
            if (lane == 0u) s_lds[wave] = ss1;
            lds_barrier();
            float tot1 = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < kArWaves; ++w) tot1 += s_lds[w];
            const float inv1 = rsqrtf(tot1 / (float)n + MUSE_TAIL_F32(&s_tail, post_eps_bits));

            uint16_t* const xr        = MUSE_TAIL_PTR(uint16_t*, &s_tail, x) +
                                        (size_t)row * MUSE_TAIL_U32(&s_tail, x_ld);
            const void* const wp_ptr  = MUSE_TAIL_PTR(const void*, &s_tail, w_post);
            const int         wp_f    = MUSE_TAIL_I32(&s_tail, wp_f32);
            const float       wadd_t  = MUSE_TAIL_F32(&s_tail, wadd_bits);
            float ss2 = 0.0f;
            for (uint32_t i = tid; i < n; i += kArThr) {
                const uint16_t bv     = f32_to_bf16(bf16_to_f32(brr[i]) + bf16_to_f32(prr[i]));
                const float    gp     = muse_ar_gain_at(wp_ptr, i, wp_f) + wadd_t;
                const uint16_t post_h = f32_to_bf16((bf16_to_f32(bv) * inv1) * gp);
                const uint16_t xn_h   = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(post_h));
                xr[i] = xn_h;
                if constexpr (WITH_PRE) {
                    if constexpr (ROT) {
                        if (s_xn) s_xn[i] = xn_h;
                    }
                    const float vf = bf16_to_f32(xn_h);
                    ss2 += vf * vf;
                }
            }

            if constexpr (WITH_PRE) {
                ss2 = r4d_wave_sum(ss2);
                if constexpr (ROT) {
                    if (!s_xn) __threadfence_block();
                }
                lds_barrier();
                if (lane == 0u) s_lds[wave] = ss2;
                lds_barrier();
                float tot2 = 0.0f;
#pragma unroll
                for (uint32_t w = 0; w < kArWaves; ++w) tot2 += s_lds[w];
                const float inv2 = rsqrtf(tot2 / (float)n + MUSE_TAIL_F32(&s_tail, pre_eps_bits));

                if constexpr (ROT) {
                    muse_ar_rot_epilogue<false>(s_xn ? s_xn : xr, &s_tail, row, n, inv2, lane, wave);
                } else {
                    const void* const wg_ptr = MUSE_TAIL_PTR(const void*, &s_tail, w_pre);
                    const int         wg_f   = MUSE_TAIL_I32(&s_tail, wg_f32);
                    uint16_t*   const hr     = MUSE_TAIL_PTR(uint16_t*, &s_tail, h_out) +
                                               (size_t)row * MUSE_TAIL_U32(&s_tail, h_ld);
                    for (uint32_t i = tid; i < n; i += kArThr) {
                        const float gg = muse_ar_gain_at(wg_ptr, i, wg_f) + wadd_t;
                        hr[i] = f32_to_bf16((bf16_to_f32(xr[i]) * inv2) * gg);
                    }
                }
            }
        }
        if (it + 1u < my_rows) lds_barrier();
    }
}

template <bool WITH_PRE, bool VEC8, bool ROT, class CH>
__global__ __launch_bounds__(kArThr) void muse_ar_sandwich_exact_kernel(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ br,
    const void* __restrict__ w_post, const void* __restrict__ w_pre,
    uint16_t* __restrict__ h_out, MuseArRotArgs rot,
    uint32_t M, uint32_t n, uint32_t x_ld, uint32_t br_ld, uint32_t h_ld,
    float post_eps, float pre_eps, float wadd, int wp_f32, int wg_f32,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, int64_t stage,
    long long* gate, unsigned int* gate_ctr) {
#if defined(__GFX12__) && !defined(R4D_CHAIN_SURVEY_NO_SCALAR)
    if constexpr (CH::on) {
        r4d_chain_flush_scalar();
        unsigned r4d_z_ = 0u;
        asm volatile("" : "+s"(r4d_z_));
        if (__builtin_expect(r4d_z_ != 0u, 0)) return;
    }
#endif
    if (!stage && threadIdx.x == 0u)
        __hip_atomic_store(&peer_flags[3u * nbw], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if constexpr (CH::on) r4d_chain_wait();
    muse_ar_sandwich_exact_body<WITH_PRE, VEC8, ROT>(
        x, br, w_post, w_pre, h_out, rot, M, n, x_ld, br_ld, h_ld,
        post_eps, pre_eps, wadd, wp_f32, wg_f32,
        peer_base, my_base, peer_flags, my_flags, seq_ctrs, slot_stride16, nbw, stage,
        gate, gate_ctr);
    if constexpr (CH::on) r4d_chain_done();
}

/* ---- TP2 Rotated 6-bit WHT6 wire (WIRE=6, n % 512 == 0, n <= 16384): 2.6x less PCIe I/O ---- */

template <bool WITH_PRE, bool VEC8, bool ROT = false>
__device__ __forceinline__ void muse_ar_sandwich_wht6_body(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ br,
    const void* __restrict__ w_post, const void* __restrict__ w_pre,
    uint16_t* __restrict__ h_out, MuseArRotArgs rot,
    uint32_t M, uint32_t n, uint32_t x_ld, uint32_t br_ld, uint32_t h_ld,
    float post_eps, float pre_eps, float wadd, int wp_f32, int wg_f32,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, int64_t stage,
    long long* gate, unsigned int* gate_ctr) {
    extern __shared__ unsigned char s_dyn[];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long    s_gate_word;
    __shared__ float        s_lds[kArWaves];
    __shared__ MuseArTailCfg s_tail;

    const uint32_t b       = blockIdx.x;
    const uint32_t nb      = gridDim.x;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wave    = tid >> 5;
    const uint32_t wpr     = n >> 3;
    const uint32_t my_rows = (M - 1u - b) / nb + 1u;
    const long long link_w = r4d_ar_link_word(gate, tid);
    if (tid == 0u) s_gate_word = link_w;
    muse_ar_store_tail<WITH_PRE, ROT>(
        &s_tail, tid, x, x_ld, w_post, w_pre, h_out, h_ld, rot,
        post_eps, pre_eps, wadd, wp_f32, wg_f32, gate, gate_ctr);
    const int lig = (int)(lane & (kW6Lpg - 1));
    const int gw  = (int)(lane / kW6Lpg);
    const int cpr = (int)(n / kW6Ce);

    uint16_t*     const s_br = reinterpret_cast<uint16_t*>(s_dyn);
    unsigned int* const l_pk = reinterpret_cast<unsigned int*>(s_dyn + (size_t)n * 2u);
    float*        const l_sc = reinterpret_cast<float*>(l_pk + (size_t)cpr * kW6Wave * kW6Nword);

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot, my_rows);
    int4*       const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* const ms = my_base   + (size_t)s_slot * slot_stride16;
    const int64_t        md = r4d_archk_md(stage, my_base);

    char*           const p_pay = reinterpret_cast<char*>(ps);
    const char*     const m_pay = reinterpret_cast<const char*>(ms);
    unsigned short* const p_sc  = reinterpret_cast<unsigned short*>(
        reinterpret_cast<char*>(ps) + (size_t)(slot_stride16 >> 1) * 16u);
    const unsigned short* const m_sc = reinterpret_cast<const unsigned short*>(
        reinterpret_cast<const char*>(ms) + (size_t)(slot_stride16 >> 1) * 16u);

    for (uint32_t it = 0u; it < my_rows; ++it) {
        const uint32_t     row = b + it * nb;
        const unsigned int sq  = s_seq + it;
        const int          c0  = (int)row * cpr;

        const uint16_t* const brr = br + (size_t)row * br_ld;
        uint4 v_x[VEC8 ? kArMaxVec : 1];

        r4d_ar_word_handshake_prefetch(
            peer_flags, my_flags, nbw, sq & 1u, b, sq,
            [&](unsigned int& hh) {
                for (int ci = (int)wave; ci < cpr; ci += (int)kArWaves) {
                    const int c = c0 + ci;
                    unsigned int acc[kW6Nword];
#pragma unroll
                    for (int w = 0; w < kW6Nword; ++w) acc[w] = 0u;
#pragma unroll
                    for (int t = 0; t < kW6Iters; ++t) {
                        const int gl  = t * kW6Gpw + gw;
                        const int off = (ci * kW6Cg + gl) * kW6Group + lig * kW6Epl;
                        const uint4 bv4 = *reinterpret_cast<const uint4*>(brr + off);
                        float v[kW6Epl] = {
                            bf16w_lo(bv4.x), bf16w_hi(bv4.x), bf16w_lo(bv4.y), bf16w_hi(bv4.y),
                            bf16w_lo(bv4.z), bf16w_hi(bv4.z), bf16w_lo(bv4.w), bf16w_hi(bv4.w),
                        };
                        w6_wht(v, lig);
                        float am = 0.0f;
#pragma unroll
                        for (int i = 0; i < kW6Epl; ++i) am = fmaxf(am, fabsf(v[i]));
                        am = fmaxf(am, r4d_xor_lane<1>(am));
                        am = fmaxf(am, r4d_xor_lane<2>(am));
                        am = fmaxf(am, r4d_xor_lane<4>(am));
                        float scl = (am > 0.0f) ? w6_bf16_round(am * (1.0f / (float)kW6Qmax)) : 1.0f;
                        if (!(scl > 0.0f)) scl = 1.0f;
                        if (lig == 0) {
                            const unsigned short sc16 = (unsigned short)(__float_as_uint(scl) >> 16);
                            p_sc[c * kW6Cg + gl] = sc16;
                            l_sc[(size_t)ci * kW6Cg + gl] = scl;
                            hh += r4d_archk_mix(sc16, R4D_ARCHK_U16 + (unsigned int)(c * kW6Cg + gl));
                        }
                        const float inv = 1.0f / scl;
#pragma unroll
                        for (int i = 0; i < kW6Epl; ++i) {
                            const unsigned int sym =
                                (unsigned int)(min(max((int)rintf(v[i] * inv), kW6Qmin), kW6Qmax) - kW6Qmin);
                            const int bit = (t * kW6Epl + i) * kW6Bits;
                            const int wi = bit >> 5, bo = bit & 31;
                            acc[wi] |= sym << bo;
                            if (bo + kW6Bits > 32) acc[wi + 1] |= sym >> (32 - bo);
                        }
                    }
                    char* const pb = p_pay + (size_t)c * kW6Cbytes;
                    const unsigned int cd = (unsigned int)c * (unsigned int)(kW6Cbytes / 4);
                    *reinterpret_cast<uint2*>(pb + lane * 8u) = make_uint2(acc[0], acc[1]);
                    *reinterpret_cast<unsigned int*>(pb + 2u * 4u * kW6Wave + lane * 4u) = acc[2];
                    hh += r4d_archk_mix(acc[0], cd + 2u * lane) +
                          r4d_archk_mix(acc[1], cd + 2u * lane + 1u) +
                          r4d_archk_mix(acc[2], cd + 2u * kW6Wave + lane);
#pragma unroll
                    for (int w = 0; w < kW6Nword; ++w)
                        l_pk[((size_t)ci * kW6Nword + w) * kW6Wave + lane] = acc[w];
                }
            },
            [&]() {
                if constexpr (VEC8) {
                    const uint4* const x4 = reinterpret_cast<const uint4*>(
                        MUSE_TAIL_PTR(uint16_t*, &s_tail, x) + (size_t)row * MUSE_TAIL_U32(&s_tail, x_ld));
#pragma unroll
                    for (uint32_t k = 0; k < kArMaxVec; ++k) {
                        const uint32_t q = tid + k * kArThr;
                        if (q < wpr) v_x[k] = x4[q];
                    }
                }
            },
            [&](unsigned int& hh) {
                for (int ci = (int)wave; ci < cpr; ci += (int)kArWaves) {
                    const int c = c0 + ci;
                    const char* const pb = m_pay + (size_t)c * kW6Cbytes;
                    const unsigned int cd = (unsigned int)c * (unsigned int)(kW6Cbytes / 4);
                    const uint2 u01 = r4d_archk_keep(reinterpret_cast<const uint2*>(pb + lane * 8u), md);
                    const unsigned int u2 = r4d_archk_keep(
                        reinterpret_cast<const unsigned int*>(pb + 2u * 4u * kW6Wave + lane * 4u), md);
                    hh += r4d_archk_mix(u01.x, cd + 2u * lane) +
                          r4d_archk_mix(u01.y, cd + 2u * lane + 1u) +
                          r4d_archk_mix(u2, cd + 2u * kW6Wave + lane);
#pragma unroll
                    for (int t = 0; t < kW6Iters; ++t) {
                        const int gl = t * kW6Gpw + gw;
                        if (lig == 0) {
                            const unsigned short sc16 = r4d_archk_keep(&m_sc[c * kW6Cg + gl], md);
                            hh += r4d_archk_mix(sc16, R4D_ARCHK_U16 + (unsigned int)(c * kW6Cg + gl));
                        }
                    }
                }
            });

        if (md) {
            __threadfence_block();
            __syncthreads();
        }
        if (it + 1u == my_rows) {
            r4d_ar_link_landed(MUSE_TAIL_PTR(long long*, &s_tail, gate), (tid == 0u) ? s_gate_word : 0LL,
                               MUSE_TAIL_PTR(unsigned int*, &s_tail, gate_ctr), nb, tid);
        }
        const char* const mp_v = r4d_archk_moved(m_pay, md);
        const unsigned short* const ms_v = r4d_archk_moved(m_sc, md);

        for (int ci = (int)wave; ci < cpr; ci += (int)kArWaves) {
            const int c = c0 + ci;
            const char* const pb = mp_v + (size_t)c * kW6Cbytes;
            const uint2 pu01 = *reinterpret_cast<const uint2*>(pb + lane * 8u);
            const unsigned int pac[kW6Nword] = {
                pu01.x,
                pu01.y,
                *reinterpret_cast<const unsigned int*>(pb + 2u * 4u * kW6Wave + lane * 4u)
            };
            unsigned int lac[kW6Nword];
#pragma unroll
            for (int w = 0; w < kW6Nword; ++w)
                lac[w] = l_pk[((size_t)ci * kW6Nword + w) * kW6Wave + lane];
#pragma unroll
            for (int t = 0; t < kW6Iters; ++t) {
                const int gl  = t * kW6Gpw + gw;
                const int off = (ci * kW6Cg + gl) * kW6Group + lig * kW6Epl;
                const float lsc = l_sc[(size_t)ci * kW6Cg + gl];
                const float psc = bf16_to_f32(ms_v[c * kW6Cg + gl]);
                float v[kW6Epl];
#pragma unroll
                for (int i = 0; i < kW6Epl; ++i) {
                    const int bit = (t * kW6Epl + i) * kW6Bits;
                    const int wi = bit >> 5, bo = bit & 31;
                    unsigned int ls = (lac[wi] >> bo);
                    unsigned int ps_s = (pac[wi] >> bo);
                    if (bo + kW6Bits > 32) {
                        ls   |= lac[wi + 1] << (32 - bo);
                        ps_s |= pac[wi + 1] << (32 - bo);
                    }
                    const int ql = (int)(ls & kW6Mask) + kW6Qmin;
                    const int qp = (int)(ps_s & kW6Mask) + kW6Qmin;
                    v[i] = (float)ql * lsc + (float)qp * psc;
                }
                w6_wht(v, lig);
                *reinterpret_cast<uint4*>(s_br + off) = make_uint4(
                    bf16x2_rne_nan(v[0], v[1]), bf16x2_rne_nan(v[2], v[3]),
                    bf16x2_rne_nan(v[4], v[5]), bf16x2_rne_nan(v[6], v[7]));
            }
        }
        lds_barrier();

        if constexpr (VEC8) {
            uint4* const s_br4 = reinterpret_cast<uint4*>(s_br);

            float ss1 = 0.0f;
#pragma unroll
            for (uint32_t k = 0; k < kArMaxVec; ++k) {
                const uint32_t q = tid + k * kArThr;
                if (q < wpr) ss1 += muse_ar_sumsq_u4(s_br4[q]);
            }
            ss1 = r4d_wave_sum(ss1);
            if (lane == 0u) s_lds[wave] = ss1;
            lds_barrier();
            float tot1 = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < kArWaves; ++w) tot1 += s_lds[w];
            const float inv1 = rsqrtf(tot1 / (float)n + MUSE_TAIL_F32(&s_tail, post_eps_bits));

            uint4* const x4         = reinterpret_cast<uint4*>(
                MUSE_TAIL_PTR(uint16_t*, &s_tail, x) + (size_t)row * MUSE_TAIL_U32(&s_tail, x_ld));
            const void* const wp_p  = MUSE_TAIL_PTR(const void*, &s_tail, w_post);
            const int         wp_f  = MUSE_TAIL_I32(&s_tail, wp_f32);
            const float       wadd_t = MUSE_TAIL_F32(&s_tail, wadd_bits);
            float ss2 = 0.0f;
#pragma unroll
            for (uint32_t k = 0; k < kArMaxVec; ++k) {
                const uint32_t q = tid + k * kArThr;
                if (q < wpr) {
                    float gp[8];
                    muse_ar_load_gain8(wp_p, q, wp_f, gp);
                    const uint4 vb = s_br4[q];
                    const uint4 vx = v_x[k];
                    const uint32_t db[4] = { vb.x, vb.y, vb.z, vb.w };
                    const uint32_t dx[4] = { vx.x, vx.y, vx.z, vx.w };
                    uint32_t dn[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float p0 = bf16_to_f32(f32_to_bf16((bf16w_lo(db[j]) * inv1) * (gp[2 * j] + wadd_t)));
                        const float p1 = bf16_to_f32(f32_to_bf16((bf16w_hi(db[j]) * inv1) * (gp[2 * j + 1] + wadd_t)));
                        dn[j] = bf16x2_rne_nan(bf16w_lo(dx[j]) + p0, bf16w_hi(dx[j]) + p1);
                    }
                    const uint4 vxn = make_uint4(dn[0], dn[1], dn[2], dn[3]);
                    x4[q] = vxn;
                    if constexpr (WITH_PRE) {
                        if constexpr (ROT) s_br4[q] = vxn;
                        else               v_x[k] = vxn;
                        ss2 += muse_ar_sumsq_u4(vxn);
                    }
                }
            }

            if constexpr (WITH_PRE) {
                ss2 = r4d_wave_sum(ss2);
                lds_barrier();
                if (lane == 0u) s_lds[wave] = ss2;
                lds_barrier();
                float tot2 = 0.0f;
#pragma unroll
                for (uint32_t w = 0; w < kArWaves; ++w) tot2 += s_lds[w];
                const float inv2 = rsqrtf(tot2 / (float)n + MUSE_TAIL_F32(&s_tail, pre_eps_bits));

                if constexpr (ROT) {
                    muse_ar_rot_epilogue<true>(s_br, &s_tail, row, n, inv2, lane, wave);
                } else {
                    const void* const wg_p = MUSE_TAIL_PTR(const void*, &s_tail, w_pre);
                    const int         wg_f = MUSE_TAIL_I32(&s_tail, wg_f32);
                    uint4*      const h4   = reinterpret_cast<uint4*>(
                        MUSE_TAIL_PTR(uint16_t*, &s_tail, h_out) + (size_t)row * MUSE_TAIL_U32(&s_tail, h_ld));
#pragma unroll
                    for (uint32_t k = 0; k < kArMaxVec; ++k) {
                        const uint32_t q = tid + k * kArThr;
                        if (q < wpr) {
                            float gg[8];
                            muse_ar_load_gain8(wg_p, q, wg_f, gg);
                            const uint4 vx = v_x[k];
                            const uint32_t dx[4] = { vx.x, vx.y, vx.z, vx.w };
                            uint32_t dh[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                dh[j] = bf16x2_rne_nan((bf16w_lo(dx[j]) * inv2) * (gg[2 * j] + wadd_t),
                                                       (bf16w_hi(dx[j]) * inv2) * (gg[2 * j + 1] + wadd_t));
                            }
                            h4[q] = make_uint4(dh[0], dh[1], dh[2], dh[3]);
                        }
                    }
                }
            }
        } else {
            float ss1 = 0.0f;
            for (uint32_t i = tid; i < n; i += kArThr) {
                const float vf = bf16_to_f32(s_br[i]);
                ss1 += vf * vf;
            }
            ss1 = r4d_wave_sum(ss1);
            if (lane == 0u) s_lds[wave] = ss1;
            lds_barrier();
            float tot1 = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < kArWaves; ++w) tot1 += s_lds[w];
            const float inv1 = rsqrtf(tot1 / (float)n + MUSE_TAIL_F32(&s_tail, post_eps_bits));

            uint16_t* const xr       = MUSE_TAIL_PTR(uint16_t*, &s_tail, x) +
                                       (size_t)row * MUSE_TAIL_U32(&s_tail, x_ld);
            const void* const wp_p   = MUSE_TAIL_PTR(const void*, &s_tail, w_post);
            const int         wp_f   = MUSE_TAIL_I32(&s_tail, wp_f32);
            const float       wadd_t = MUSE_TAIL_F32(&s_tail, wadd_bits);
            float ss2 = 0.0f;
            for (uint32_t i = tid; i < n; i += kArThr) {
                const float gp        = muse_ar_gain_at(wp_p, i, wp_f) + wadd_t;
                const uint16_t post_h = f32_to_bf16((bf16_to_f32(s_br[i]) * inv1) * gp);
                const uint16_t xn_h   = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(post_h));
                xr[i] = xn_h;
                if constexpr (WITH_PRE) {
                    s_br[i] = xn_h;
                    const float vf = bf16_to_f32(xn_h);
                    ss2 += vf * vf;
                }
            }

            if constexpr (WITH_PRE) {
                ss2 = r4d_wave_sum(ss2);
                lds_barrier();
                if (lane == 0u) s_lds[wave] = ss2;
                lds_barrier();
                float tot2 = 0.0f;
#pragma unroll
                for (uint32_t w = 0; w < kArWaves; ++w) tot2 += s_lds[w];
                const float inv2 = rsqrtf(tot2 / (float)n + MUSE_TAIL_F32(&s_tail, pre_eps_bits));

                if constexpr (ROT) {
                    muse_ar_rot_epilogue<false>(s_br, &s_tail, row, n, inv2, lane, wave);
                } else {
                    const void* const wg_p = MUSE_TAIL_PTR(const void*, &s_tail, w_pre);
                    const int         wg_f = MUSE_TAIL_I32(&s_tail, wg_f32);
                    uint16_t*   const hr   = MUSE_TAIL_PTR(uint16_t*, &s_tail, h_out) +
                                             (size_t)row * MUSE_TAIL_U32(&s_tail, h_ld);
                    for (uint32_t i = tid; i < n; i += kArThr) {
                        const float gg = muse_ar_gain_at(wg_p, i, wg_f) + wadd_t;
                        hr[i] = f32_to_bf16((bf16_to_f32(s_br[i]) * inv2) * gg);
                    }
                }
            }
        }
        if (it + 1u < my_rows) lds_barrier();
    }
}

template <bool WITH_PRE, bool VEC8, bool ROT, class CH>
__global__ __launch_bounds__(kArThr) void muse_ar_sandwich_wht6_kernel(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ br,
    const void* __restrict__ w_post, const void* __restrict__ w_pre,
    uint16_t* __restrict__ h_out, MuseArRotArgs rot,
    uint32_t M, uint32_t n, uint32_t x_ld, uint32_t br_ld, uint32_t h_ld,
    float post_eps, float pre_eps, float wadd, int wp_f32, int wg_f32,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, int64_t stage,
    long long* gate, unsigned int* gate_ctr) {
#if defined(__GFX12__) && !defined(R4D_CHAIN_SURVEY_NO_SCALAR)
    if constexpr (CH::on) {
        r4d_chain_flush_scalar();
        unsigned r4d_z_ = 0u;
        asm volatile("" : "+s"(r4d_z_));
        if (__builtin_expect(r4d_z_ != 0u, 0)) return;
    }
#endif
    if (!stage && threadIdx.x == 0u)
        __hip_atomic_store(&peer_flags[3u * nbw], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if constexpr (CH::on) r4d_chain_wait();
    muse_ar_sandwich_wht6_body<WITH_PRE, VEC8, ROT>(
        x, br, w_post, w_pre, h_out, rot, M, n, x_ld, br_ld, h_ld,
        post_eps, pre_eps, wadd, wp_f32, wg_f32,
        peer_base, my_base, peer_flags, my_flags, seq_ctrs, slot_stride16, nbw, stage,
        gate, gate_ctr);
    if constexpr (CH::on) r4d_chain_done();
}

/* ---- TP4 Exact BF16 wire: one-shot (M <= 4) / per-row two-shot 1.5x wire (M >= 5) ---- */

template <bool WITH_PRE, bool VEC8, bool TWO_SHOT, bool ROT = false>
__device__ __forceinline__ void muse_ar_sandwich_4rank_body(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ br,
    const void* __restrict__ w_post, const void* __restrict__ w_pre,
    uint16_t* __restrict__ h_out, MuseArRotArgs rot,
    uint32_t M, uint32_t n, uint32_t x_ld, uint32_t br_ld, uint32_t h_ld,
    float post_eps, float pre_eps, float wadd, int wp_f32, int wg_f32,
    MuseArPeers4 peers, int4* my_base, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, int my_rank, int is_host,
    long long* gate, unsigned int* gate_ctr,
    const void* pf_w = nullptr, uint32_t pf_bytes = 0u, int hop1_pf = 0) {
    extern __shared__ unsigned char s_dyn[];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long    s_gate_word;
    __shared__ float        s_lds[kArWaves];
    __shared__ MuseArTailCfg s_tail;
    struct Peers4Lds {
        int4*           scratch[3];
        unsigned int*   flags[3];
        int             rank[3];
        const uint16_t* br;
        int4*           my_base;
        unsigned int*   my_flags;
        uint32_t        br_ld;
    };
    __shared__ Peers4Lds s_p4;

    uint16_t* const s_xn = (ROT && n <= 16384u) ? reinterpret_cast<uint16_t*>(s_dyn) : nullptr;
    const uint32_t b       = blockIdx.x;
    const uint32_t nb      = gridDim.x;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wave    = tid >> 5;
    const uint32_t wpr     = n >> 3;
    const uint32_t slice_w = wpr >> 2;  /* n % 64 == 0 => wpr % 8 == 0 => exact 4-way split */
    const uint32_t my_rows = (M - 1u - b) / nb + 1u;
    const long long link_w = r4d_ar_link_word(gate, tid);
    if (tid == 0u) {
        s_gate_word = link_w;
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            s_p4.scratch[p] = peers.scratch[p];
            s_p4.flags[p]   = peers.flags[p];
            s_p4.rank[p]    = peers.rank[p];
        }
        s_p4.br       = br;
        s_p4.my_base  = my_base;
        s_p4.my_flags = my_flags;
        s_p4.br_ld    = br_ld;
    }
    muse_ar_store_tail<WITH_PRE, ROT>(
        &s_tail, tid, x, x_ld, w_post, w_pre, h_out, h_ld, rot,
        post_eps, pre_eps, wadd, wp_f32, wg_f32, gate, gate_ctr, pf_w, pf_bytes, hop1_pf);

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot, TWO_SHOT ? (2u * my_rows) : my_rows);

    const size_t slot_base = (size_t)s_slot * 4u * (size_t)slot_stride16;

    for (uint32_t it = 0u; it < my_rows; ++it) {
        const volatile Peers4Lds& lp = *const_cast<const volatile Peers4Lds*>(&s_p4);
        unsigned int* const l_my_flags = lp.my_flags;
        const uint32_t row = b + it * nb;
        const uint16_t* const brr = lp.br + (size_t)row * (uint32_t)lp.br_ld;
        const int4* const br4     = reinterpret_cast<const int4*>(brr);

        const size_t peer_row_off = slot_base + (size_t)my_rank * (size_t)slot_stride16 +
                                    (size_t)row * (size_t)wpr;
        int4* const my_slot_row   = lp.my_base + slot_base + (size_t)row * (size_t)wpr;

        if constexpr (VEC8) {
            uint4 v_br[kArMaxVec];
            uint4 v_x[kArMaxVec];

            if constexpr (!TWO_SHOT) {
                /* One-shot (M <= 4): 1 PCIe RTT, push full row to all 3 peers, prefetch x during RTT. */
                const unsigned int sq = s_seq + it;
#pragma unroll
                for (uint32_t k = 0; k < kArMaxVec; ++k) {
                    const uint32_t q = tid + k * kArThr;
                    if (q < wpr) {
                        const int4 v = br4[q];
                        v_br[k] = muse_i4_to_u4(v);
#pragma unroll
                        for (int p = 0; p < 3; ++p) lp.scratch[p][peer_row_off + q] = v;
                    }
                }
                muse_ar4_handshake(lp, l_my_flags, b, my_rank, sq, [&]() {
                    if (it == 0u) muse_ar_hop1_warm(&s_tail, tid, n);  /* first row only */
                    const uint4* const x4 = reinterpret_cast<const uint4*>(
                        MUSE_TAIL_PTR(uint16_t*, &s_tail, x) + (size_t)row * MUSE_TAIL_U32(&s_tail, x_ld));
#pragma unroll
                    for (uint32_t k = 0; k < kArMaxVec; ++k) {
                        const uint32_t q = tid + k * kArThr;
                        if (q < wpr) v_x[k] = x4[q];
                    }
                });
                if (it + 1u == my_rows) {
                    r4d_ar_link_landed(MUSE_TAIL_PTR(long long*, &s_tail, gate), (tid == 0u) ? s_gate_word : 0LL,
                                       MUSE_TAIL_PTR(unsigned int*, &s_tail, gate_ctr), nb, tid);
                }

#pragma unroll
                for (uint32_t k = 0; k < kArMaxVec; ++k) {
                    const uint32_t q = tid + k * kArThr;
                    if (q < wpr) {
                        v_br[k] = muse_ar4_fold_u4(v_br[k], my_slot_row, slot_stride16,
                                                   my_rank, q);
                    }
                }
            } else {
                /* Per-row two-shot (M >= 5): Hop 1 reduces each rank's 1/4 slice (3/4 row pushed),
                 * Hop 2 all-gathers folded 1/4 slices (3/4 row pushed) -> 1.5x total wire, 0 LDS. */
                const unsigned int sq1 = s_seq + 2u * it;
                const unsigned int sq2 = sq1 + 1u;

#pragma unroll
                for (uint32_t k = 0; k < kArMaxVec; ++k) {
                    const uint32_t q = tid + k * kArThr;
                    if (q < wpr) {
                        const int4 v = br4[q];
                        v_br[k] = muse_i4_to_u4(v);
                        const uint32_t owner = (q >= 2u * slice_w)
                            ? ((q >= 3u * slice_w) ? 3u : 2u)
                            : ((q >= slice_w) ? 1u : 0u);
                        if (owner != (uint32_t)my_rank) {
                            const uint32_t p = (owner > (uint32_t)my_rank) ? (owner - 1u) : owner;
                            lp.scratch[p][peer_row_off + q] = v;
                        }
                    }
                }
                muse_ar4_handshake(lp, l_my_flags, b, my_rank, sq1,
                                   [&]() { if (it == 0u) muse_ar_hop1_warm(&s_tail, tid, n); });

#pragma unroll
                for (uint32_t k = 0; k < kArMaxVec; ++k) {
                    const uint32_t q = tid + k * kArThr;
                    if (q < wpr) {
                        const uint32_t owner = (q >= 2u * slice_w)
                            ? ((q >= 3u * slice_w) ? 3u : 2u)
                            : ((q >= slice_w) ? 1u : 0u);
                        if (owner == (uint32_t)my_rank) {
                            const uint4 folded = muse_ar4_fold_u4(
                                v_br[k], my_slot_row, slot_stride16, my_rank, q);
                            v_br[k] = folded;
                            const int4 fv = muse_u4_to_i4(folded);
#pragma unroll
                            for (int p = 0; p < 3; ++p) lp.scratch[p][peer_row_off + q] = fv;
                        }
                    }
                }
                muse_ar4_handshake(lp, l_my_flags, b, my_rank, sq2, [&]() {
                    const uint4* const x4 = reinterpret_cast<const uint4*>(
                        MUSE_TAIL_PTR(uint16_t*, &s_tail, x) + (size_t)row * MUSE_TAIL_U32(&s_tail, x_ld));
#pragma unroll
                    for (uint32_t k = 0; k < kArMaxVec; ++k) {
                        const uint32_t q = tid + k * kArThr;
                        if (q < wpr) v_x[k] = x4[q];
                    }
                });
                if (it + 1u == my_rows) {
                    r4d_ar_link_landed(MUSE_TAIL_PTR(long long*, &s_tail, gate), (tid == 0u) ? s_gate_word : 0LL,
                                       MUSE_TAIL_PTR(unsigned int*, &s_tail, gate_ctr), nb, tid);
                }

#pragma unroll
                for (uint32_t k = 0; k < kArMaxVec; ++k) {
                    const uint32_t q = tid + k * kArThr;
                    if (q < wpr) {
                        const uint32_t owner = (q >= 2u * slice_w)
                            ? ((q >= 3u * slice_w) ? 3u : 2u)
                            : ((q >= slice_w) ? 1u : 0u);
                        if (owner != (uint32_t)my_rank) {
                            v_br[k] = muse_i4_to_u4(
                                my_slot_row[(size_t)owner * (size_t)slot_stride16 + q]);
                        }
                    }
                }
            }

            muse_ar_vec8_sandwich_tail<WITH_PRE, ROT>(
                v_br, v_x, s_xn, &s_tail, row, n, wpr, tid, lane, wave, s_lds);
        } else {
            /* Scalar fallback for n > 8192 or unaligned x / h_out / gain pointers. */
            if constexpr (!TWO_SHOT) {
                const unsigned int sq = s_seq + it;
                for (uint32_t q = tid; q < wpr; q += kArThr) {
                    const int4 v = br4[q];
#pragma unroll
                    for (int p = 0; p < 3; ++p) lp.scratch[p][peer_row_off + q] = v;
                }
                muse_ar4_handshake(lp, l_my_flags, b, my_rank, sq,
                                   [&]() { if (it == 0u) muse_ar_hop1_warm(&s_tail, tid, n); });
                if (it + 1u == my_rows) {
                    r4d_ar_link_landed(MUSE_TAIL_PTR(long long*, &s_tail, gate), (tid == 0u) ? s_gate_word : 0LL,
                                       MUSE_TAIL_PTR(unsigned int*, &s_tail, gate_ctr), nb, tid);
                }

                auto reduced_at = [&](uint32_t i) -> uint16_t {
                    float acc = 0.0f;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const uint16_t h = (r == my_rank)
                            ? brr[i]
                            : reinterpret_cast<const uint16_t*>(
                                  my_slot_row + (size_t)r * (size_t)slot_stride16)[i];
                        acc += bf16_to_f32(h);
                    }
                    return f32_to_bf16(acc);
                };

                float ss1 = 0.0f;
                for (uint32_t i = tid; i < n; i += kArThr) {
                    const float vf = bf16_to_f32(reduced_at(i));
                    ss1 += vf * vf;
                }
                ss1 = r4d_wave_sum(ss1);
                if (lane == 0u) s_lds[wave] = ss1;
                lds_barrier();
                float tot1 = 0.0f;
#pragma unroll
                for (uint32_t w = 0; w < kArWaves; ++w) tot1 += s_lds[w];
                const float inv1 = rsqrtf(tot1 / (float)n + MUSE_TAIL_F32(&s_tail, post_eps_bits));

                uint16_t* const xr       = MUSE_TAIL_PTR(uint16_t*, &s_tail, x) +
                                           (size_t)row * MUSE_TAIL_U32(&s_tail, x_ld);
                const void* const wp_p   = MUSE_TAIL_PTR(const void*, &s_tail, w_post);
                const int         wp_f   = MUSE_TAIL_I32(&s_tail, wp_f32);
                const float       wadd_t = MUSE_TAIL_F32(&s_tail, wadd_bits);
                float ss2 = 0.0f;
                for (uint32_t i = tid; i < n; i += kArThr) {
                    const uint16_t bv     = reduced_at(i);
                    const float    gp     = muse_ar_gain_at(wp_p, i, wp_f) + wadd_t;
                    const uint16_t post_h = f32_to_bf16((bf16_to_f32(bv) * inv1) * gp);
                    const uint16_t xn_h   = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(post_h));
                    xr[i] = xn_h;
                    if constexpr (WITH_PRE) {
                        if constexpr (ROT) {
                            if (s_xn) s_xn[i] = xn_h;
                        }
                        const float vf = bf16_to_f32(xn_h);
                        ss2 += vf * vf;
                    }
                }
                if constexpr (WITH_PRE) {
                    ss2 = r4d_wave_sum(ss2);
                    if constexpr (ROT) {
                        if (!s_xn) __threadfence_block();
                    }
                    lds_barrier();
                    if (lane == 0u) s_lds[wave] = ss2;
                    lds_barrier();
                    float tot2 = 0.0f;
#pragma unroll
                    for (uint32_t w = 0; w < kArWaves; ++w) tot2 += s_lds[w];
                    const float inv2 = rsqrtf(tot2 / (float)n + MUSE_TAIL_F32(&s_tail, pre_eps_bits));
                    if constexpr (ROT) {
                        muse_ar_rot_epilogue<false>(s_xn ? s_xn : xr, &s_tail, row, n, inv2, lane, wave);
                    } else {
                        const void* const wg_p = MUSE_TAIL_PTR(const void*, &s_tail, w_pre);
                        const int         wg_f = MUSE_TAIL_I32(&s_tail, wg_f32);
                        uint16_t*   const hr   = MUSE_TAIL_PTR(uint16_t*, &s_tail, h_out) +
                                                 (size_t)row * MUSE_TAIL_U32(&s_tail, h_ld);
                        for (uint32_t i = tid; i < n; i += kArThr) {
                            const float gg = muse_ar_gain_at(wg_p, i, wg_f) + wadd_t;
                            hr[i] = f32_to_bf16((bf16_to_f32(xr[i]) * inv2) * gg);
                        }
                    }
                }
            } else {
                const unsigned int sq1 = s_seq + 2u * it;
                const unsigned int sq2 = sq1 + 1u;
                for (uint32_t q = tid; q < wpr; q += kArThr) {
                    const uint32_t owner = (q >= 2u * slice_w)
                        ? ((q >= 3u * slice_w) ? 3u : 2u)
                        : ((q >= slice_w) ? 1u : 0u);
                    if (owner != (uint32_t)my_rank) {
                        const uint32_t p = (owner > (uint32_t)my_rank) ? (owner - 1u) : owner;
                        lp.scratch[p][peer_row_off + q] = br4[q];
                    }
                }
                muse_ar4_handshake(lp, l_my_flags, b, my_rank, sq1,
                                   [&]() { if (it == 0u) muse_ar_hop1_warm(&s_tail, tid, n); });

                const uint32_t my_q0 = (uint32_t)my_rank * slice_w;
                const uint32_t my_q1 = my_q0 + slice_w;
                for (uint32_t q = my_q0 + tid; q < my_q1; q += kArThr) {
                    const uint4 folded = muse_ar4_fold_u4(
                        muse_i4_to_u4(br4[q]), my_slot_row, slot_stride16, my_rank, q);
                    const int4 fv = muse_u4_to_i4(folded);
                    my_slot_row[(size_t)my_rank * (size_t)slot_stride16 + q] = fv;
#pragma unroll
                    for (int p = 0; p < 3; ++p) lp.scratch[p][peer_row_off + q] = fv;
                }
                muse_ar4_handshake(lp, l_my_flags, b, my_rank, sq2, []() {});
                if (it + 1u == my_rows) {
                    r4d_ar_link_landed(MUSE_TAIL_PTR(long long*, &s_tail, gate), (tid == 0u) ? s_gate_word : 0LL,
                                       MUSE_TAIL_PTR(unsigned int*, &s_tail, gate_ctr), nb, tid);
                }

                auto gathered_at = [&](uint32_t i) -> uint16_t {
                    const uint32_t q = i >> 3;
                    const uint32_t owner = (q >= 2u * slice_w)
                        ? ((q >= 3u * slice_w) ? 3u : 2u)
                        : ((q >= slice_w) ? 1u : 0u);
                    return reinterpret_cast<const uint16_t*>(
                        my_slot_row + (size_t)owner * (size_t)slot_stride16)[i];
                };

                float ss1 = 0.0f;
                for (uint32_t i = tid; i < n; i += kArThr) {
                    const float vf = bf16_to_f32(gathered_at(i));
                    ss1 += vf * vf;
                }
                ss1 = r4d_wave_sum(ss1);
                if (lane == 0u) s_lds[wave] = ss1;
                lds_barrier();
                float tot1 = 0.0f;
#pragma unroll
                for (uint32_t w = 0; w < kArWaves; ++w) tot1 += s_lds[w];
                const float inv1 = rsqrtf(tot1 / (float)n + MUSE_TAIL_F32(&s_tail, post_eps_bits));

                uint16_t* const xr       = MUSE_TAIL_PTR(uint16_t*, &s_tail, x) +
                                           (size_t)row * MUSE_TAIL_U32(&s_tail, x_ld);
                const void* const wp_p   = MUSE_TAIL_PTR(const void*, &s_tail, w_post);
                const int         wp_f   = MUSE_TAIL_I32(&s_tail, wp_f32);
                const float       wadd_t = MUSE_TAIL_F32(&s_tail, wadd_bits);
                float ss2 = 0.0f;
                for (uint32_t i = tid; i < n; i += kArThr) {
                    const uint16_t bv     = gathered_at(i);
                    const float    gp     = muse_ar_gain_at(wp_p, i, wp_f) + wadd_t;
                    const uint16_t post_h = f32_to_bf16((bf16_to_f32(bv) * inv1) * gp);
                    const uint16_t xn_h   = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(post_h));
                    xr[i] = xn_h;
                    if constexpr (WITH_PRE) {
                        if constexpr (ROT) {
                            if (s_xn) s_xn[i] = xn_h;
                        }
                        const float vf = bf16_to_f32(xn_h);
                        ss2 += vf * vf;
                    }
                }
                if constexpr (WITH_PRE) {
                    ss2 = r4d_wave_sum(ss2);
                    if constexpr (ROT) {
                        if (!s_xn) __threadfence_block();
                    }
                    lds_barrier();
                    if (lane == 0u) s_lds[wave] = ss2;
                    lds_barrier();
                    float tot2 = 0.0f;
#pragma unroll
                    for (uint32_t w = 0; w < kArWaves; ++w) tot2 += s_lds[w];
                    const float inv2 = rsqrtf(tot2 / (float)n + MUSE_TAIL_F32(&s_tail, pre_eps_bits));
                    if constexpr (ROT) {
                        muse_ar_rot_epilogue<false>(s_xn ? s_xn : xr, &s_tail, row, n, inv2, lane, wave);
                    } else {
                        const void* const wg_p = MUSE_TAIL_PTR(const void*, &s_tail, w_pre);
                        const int         wg_f = MUSE_TAIL_I32(&s_tail, wg_f32);
                        uint16_t*   const hr   = MUSE_TAIL_PTR(uint16_t*, &s_tail, h_out) +
                                                 (size_t)row * MUSE_TAIL_U32(&s_tail, h_ld);
                        for (uint32_t i = tid; i < n; i += kArThr) {
                            const float gg = muse_ar_gain_at(wg_p, i, wg_f) + wadd_t;
                            hr[i] = f32_to_bf16((bf16_to_f32(xr[i]) * inv2) * gg);
                        }
                    }
                }
            }
        }
        if (it + 1u < my_rows) lds_barrier();
    }
}

template <bool WITH_PRE, bool VEC8, bool TWO_SHOT, bool ROT, class CH>
__global__ __launch_bounds__(kArThr) void muse_ar_sandwich_4rank_kernel(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ br,
    const void* __restrict__ w_post, const void* __restrict__ w_pre,
    uint16_t* __restrict__ h_out, MuseArRotArgs rot,
    uint32_t M, uint32_t n, uint32_t x_ld, uint32_t br_ld, uint32_t h_ld,
    float post_eps, float pre_eps, float wadd, int wp_f32, int wg_f32,
    MuseArPeers4 peers, int4* my_base, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, int my_rank, int is_host,
    long long* gate, unsigned int* gate_ctr,
    const void* pf_w, uint32_t pf_bytes, int hop1_pf) {
#if defined(__GFX12__) && !defined(R4D_CHAIN_SURVEY_NO_SCALAR)
    if constexpr (CH::on) {
        r4d_chain_flush_scalar();
        unsigned r4d_z_ = 0u;
        asm volatile("" : "+s"(r4d_z_));
        if (__builtin_expect(r4d_z_ != 0u, 0)) return;
    }
#endif
    if (!is_host && threadIdx.x == 0u) {
#pragma unroll
        for (int p = 0; p < 3; ++p)
            __hip_atomic_store(&peers.flags[p][4u * nbw], 1u, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if constexpr (CH::on) r4d_chain_wait();
    muse_ar_sandwich_4rank_body<WITH_PRE, VEC8, TWO_SHOT, ROT>(
        x, br, w_post, w_pre, h_out, rot, M, n, x_ld, br_ld, h_ld,
        post_eps, pre_eps, wadd, wp_f32, wg_f32,
        peers, my_base, my_flags, seq_ctrs, slot_stride16, nbw, my_rank, is_host,
        gate, gate_ctr, pf_w, pf_bytes, hop1_pf);
    if constexpr (CH::on) r4d_chain_done();
}

int launch_ar_sandwich(const RadArgs* a, RadStream stream, bool with_pre, bool with_rot) {
    MuseArInst* in = static_cast<MuseArInst*>(a->instance);
    if (!in || !in->my_scratch || !in->peer_scratch[0]) return R4D_NO(RAD_E_STATE);
    const int min_t = with_rot ? 9 : (with_pre ? 5 : 3);
    if (a->n_t < min_t) return R4D_NO(RAD_E_INVAL);

    const RadTensor* tx  = r4d_opt(a, 0);
    const RadTensor* tbr = r4d_opt(a, 1);
    const RadTensor* twp = r4d_opt(a, 2);
    const RadTensor* twg = with_pre ? r4d_opt(a, 3) : nullptr;
    const RadTensor* taq = with_rot ? r4d_opt(a, 8) : nullptr;
    const RadTensor* th  = with_rot ? ((a->n_t > 9) ? r4d_opt(a, 9) : nullptr)
                                    : (with_pre ? r4d_opt(a, 4) : nullptr);
    if (!tx || !tbr || !twp || !tx->data || !tbr->data || !twp->data) return R4D_NO(RAD_E_INVAL);
    if (with_pre && (!twg || !twg->data)) return R4D_NO(RAD_E_INVAL);
    if (with_pre && !with_rot && (!th || !th->data)) return R4D_NO(RAD_E_INVAL);
    if (with_rot && (!taq || !taq->data)) return R4D_NO(RAD_E_INVAL);
    if (tx->dtype != RAD_BF16 || tbr->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (twp->dtype != RAD_F32 && twp->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (with_pre && (twg->dtype != RAD_F32 && twg->dtype != RAD_BF16)) return R4D_NO(RAD_E_DTYPE);
    if (th && th->data && th->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (with_rot && taq->dtype != RAD_F16) return R4D_NO(RAD_E_DTYPE);

    const long long n = r4d_geti_or(a, "n", 0);
    if (n < (with_rot ? 128 : 64) || (n & (with_rot ? 127 : 63)) != 0 ||
        r4d_numel(twp) != n || (with_pre && r4d_numel(twg) != n))
        return R4D_NO(RAD_E_SHAPE);

    long long Mx = 0, Mb = 0, Mh = 0;
    const long long x_ld  = r4d_rows_pitch(tx, n, &Mx);
    const long long br_ld = r4d_rows_pitch(tbr, n, &Mb);
    const bool has_h = (th && th->data != nullptr);
    const long long h_ld  = has_h ? r4d_rows_pitch(th, n, &Mh) : 0;
    if (x_ld < 0 || br_ld < 0 || (has_h && h_ld < 0)) return R4D_NO(RAD_E_STRIDE);
    if (Mx < 1 || Mx > kArMaxM || Mb != Mx || (has_h && Mh != Mx) ||
        Mx * n > in->max_numel)
        return R4D_NO(RAD_E_SHAPE);
    if ((((uintptr_t)tbr->data & 15u) != 0u) || ((br_ld & 7) != 0))
        return R4D_NO(RAD_E_UNSUPPORTED);

    MuseArRotArgs rot{};
    if (with_rot) {
        const long long planes = r4d_geti_or(a, "planes", 1);
        if (planes < 1 || planes > 4) return R4D_NO(RAD_E_SHAPE);
        rot.planes = (int)planes;
        for (int p = 0; p < rot.planes; ++p) {
            const RadTensor* ts = r4d_opt(a, 4 + p);
            if (!ts || !ts->data) return R4D_NO(RAD_E_INVAL);
            if (ts->dtype != RAD_F16 || !r4d_contig(ts)) return R4D_NO(RAD_E_DTYPE);
            if (r4d_numel(ts) != n) return R4D_NO(RAD_E_SHAPE);
            if (!rad_ptr_aligned(ts->data, 8)) return R4D_NO(RAD_E_ALIGN);
            rot.suh[p] = (const uint16_t*)ts->data;
        }
        for (int p = rot.planes; p < 4; ++p) rot.suh[p] = rot.suh[0];
        if (taq->rank != 2 || taq->stride[1] != 1 || taq->shape[0] < Mx ||
            taq->shape[1] < planes * n || taq->stride[0] < planes * n)
            return R4D_NO(RAD_E_SHAPE);
        if (!rad_ptr_aligned(taq->data, 16) || (taq->stride[0] & 7) != 0)
            return R4D_NO(RAD_E_ALIGN);
        if (!rad_ptr_aligned(tx->data, 8) || (x_ld & 3) != 0 || !rad_ptr_aligned(twg->data, 8))
            return R4D_NO(RAD_E_ALIGN);
        if (has_h && (!rad_ptr_aligned(th->data, 8) || (h_ld & 3) != 0))
            return R4D_NO(RAD_E_ALIGN);
        rot.aq_out = (uint16_t*)taq->data;
        rot.aq_ld  = (uint32_t)taq->stride[0];
    }

    const float post_eps = (float)r4d_getf(a, "post_eps", 1e-8);
    const float pre_eps  = (float)r4d_getf(a, "pre_eps", 1e-5);
    const float wadd     = (float)r4d_getf(a, "wadd", 1.0);
    if (!(post_eps > 0.0f) || (with_pre && !(pre_eps > 0.0f))) return R4D_NO(RAD_E_INVAL);

    const int  wp_f32    = twp->dtype == RAD_F32 ? 1 : 0;
    const int  wg_f32    = (with_pre && twg->dtype == RAD_F32) ? 1 : 0;
    const bool chain     = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t cap_nbw = (uint32_t)in->max_blocks;
    const uint32_t grid_blks = (uint32_t)(Mx < (long long)in->max_blocks ? Mx : (long long)in->max_blocks);

    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    long long g_raw = 0;
    const int64_t gate_addr = rad_args_geti(a, "link_gate", &g_raw) ? (int64_t)g_raw : 0L;
    const int64_t early = in->host ? 0L : gate_addr;
    long long*    const gate_p = reinterpret_cast<long long*>(early);
    unsigned int* const gctr_p = early ? reinterpret_cast<unsigned int*>(in->gate_ctr) : nullptr;

    const bool vec8 = (n <= (long long)(kArThr * kArMaxVec * 8u)) &&
                      ((x_ld & 7) == 0) &&
                      (((uintptr_t)tx->data & 15u) == 0u) &&
                      (((uintptr_t)twp->data & 15u) == 0u) &&
                      (!with_pre || (((uintptr_t)twg->data & 15u) == 0u &&
                                     (with_rot || (((h_ld & 7) == 0) &&
                                                   (((uintptr_t)th->data & 15u) == 0u)))));
    const uint32_t rot_lds = (with_rot && n <= 16384LL) ? (uint32_t)(n * 2LL) : 0u;
    uint16_t* const h_ptr = has_h ? (uint16_t*)th->data : nullptr;

    /* Wave 17 hop-1 prefetch: optional trailing pf_w (index 5 non-rot / 10 rot, absent in
     * every pre-Wave-17 caller). Env kill-switch default ON; clamp to actual weight bytes
     * and 16B-align down, capped at kHop1PfCapBytes. Never an error: absent/unusable pf_w
     * -> pf_bytes 0. Byte bound: (numel*bits)/8 when rad_dtype_bits>0 (handles sub-byte
     * 4/6-bit), else numel/8 -- a provable 1-bit/elem lower bound for plugin-private
     * dtypes (KTQI_DT_TILES(_R16), rad_dtype_bits==0), so it can never over-read any
     * quant format (KTQ tiles are u32 words: numel/8 is far below the true size). */
    static const int hop1_pf = []() {
        const char* env = std::getenv("RADIANCE_MUSE_AR_HOP1_PF");
        return !(env && (*env == '0' || std::strcmp(env, "off") == 0));
    }();
    const void* pf_ptr = nullptr;
    uint32_t pf_bytes = 0u;
    if (hop1_pf && with_pre) {
        const int pf_idx = with_rot ? 10 : 5;
        const RadTensor* tpf = (a->n_t > pf_idx) ? r4d_opt(a, pf_idx) : nullptr;
        if (tpf && tpf->data && ((uintptr_t)tpf->data & 15u) == 0u) {
            const int bits = (int)rad_dtype_bits(tpf->dtype);
            const long long numel = r4d_numel(tpf);
            const long long wb = (bits > 0) ? (numel * (long long)bits) / 8LL : numel / 8LL;
            if (wb >= 16) {
                pf_ptr = tpf->data;
                pf_bytes = (uint32_t)(wb < (long long)kHop1PfCapBytes
                                          ? wb : (long long)kHop1PfCapBytes) & ~15u;
            }
        }
    }

    if (in->world == 4) {
        if (!in->peer_scratch[1] || !in->peer_scratch[2]) return R4D_NO(RAD_E_STATE);
        MuseArPeers4 peers{};
        for (int p = 0; p < 3; ++p) {
            peers.scratch[p] = reinterpret_cast<int4*>(in->peer_scratch[p]);
            peers.flags[p]   = reinterpret_cast<unsigned int*>(in->peer_flags[p]);
            peers.rank[p]    = in->peer_rank[p];
        }
        int4* const mb = reinterpret_cast<int4*>(in->my_scratch);
        const bool two_shot = (Mx >= kAr4TwoShotMinM);
        int rc = RAD_OK;

#define EMIT_4R(P_, V_, TS_, R_, CH_)                                                          \
    R4D_EMIT(stream, (muse_ar_sandwich_4rank_kernel<P_, V_, TS_, R_, CH_>), dim3(grid_blks),   \
             dim3(kArThr), (R_) ? rot_lds : 0u,                                                \
             (uint16_t*)tx->data, (const uint16_t*)tbr->data, twp->data,                       \
             with_pre ? twg->data : nullptr, h_ptr, rot,                                       \
             (uint32_t)Mx, (uint32_t)n, (uint32_t)x_ld, (uint32_t)br_ld, (uint32_t)h_ld,       \
             post_eps, pre_eps, wadd, wp_f32, wg_f32,                                          \
             peers, mb, mfl, sq, (int)in->slot16, cap_nbw, in->rank, in->host, gate_p, gctr_p, \
             pf_ptr, pf_bytes, hop1_pf)
#define DISPATCH_4R(P_, V_, R_)                                                                \
    do {                                                                                       \
        if (two_shot) rc = chain ? EMIT_4R(P_, V_, true, R_, r4dchain)  : EMIT_4R(P_, V_, true, R_, R4dUnchained);  \
        else          rc = chain ? EMIT_4R(P_, V_, false, R_, r4dchain) : EMIT_4R(P_, V_, false, R_, R4dUnchained); \
    } while (0)

        if (with_rot) {
            if (vec8) DISPATCH_4R(true, true, true);
            else      DISPATCH_4R(true, false, true);
        } else if (with_pre) {
            if (vec8) DISPATCH_4R(true, true, false);
            else      DISPATCH_4R(true, false, false);
        } else {
            if (vec8) DISPATCH_4R(false, true, false);
            else      DISPATCH_4R(false, false, false);
        }
#undef DISPATCH_4R
#undef EMIT_4R
        return (rc == RAD_OK) ? (early ? RAD_LINK_ENDED : RAD_OK) : rc;
    }

    /* TP2 path (world == 2). */
    const long long ex   = r4d_geti_or(a, "exact", 1);
    const long long minb = r4d_geti_or(a, "min_bytes", 128LL * 1024LL);
    const long long msgb = Mx * n * 2LL;
    const bool use_wht6  = (ex == 0) && ((n % kW6Ce) == 0) && (n <= 16384) && (msgb >= minb);

    int4*         const pb = reinterpret_cast<int4*>(in->peer_scratch[0]);
    const int4*   const mb = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const pf = reinterpret_cast<unsigned int*>(in->peer_flags[0]);

    int rc = RAD_OK;
    if (use_wht6) {
        const uint32_t cpr = (uint32_t)(n / kW6Ce);
        const uint32_t lds = (uint32_t)(n * 2LL + (long long)cpr * kW6Wave * kW6Nword * 4LL +
                                        (long long)cpr * kW6Cg * 4LL);
#define EMIT_W6(P_, V_, R_, CH_)                                                               \
    R4D_EMIT(stream, (muse_ar_sandwich_wht6_kernel<P_, V_, R_, CH_>), dim3(grid_blks),         \
             dim3(kArThr), lds,                                                                \
             (uint16_t*)tx->data, (const uint16_t*)tbr->data, twp->data,                       \
             with_pre ? twg->data : nullptr, h_ptr, rot,                                       \
             (uint32_t)Mx, (uint32_t)n, (uint32_t)x_ld, (uint32_t)br_ld, (uint32_t)h_ld,       \
             post_eps, pre_eps, wadd, wp_f32, wg_f32,                                          \
             pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, in->my_stage, gate_p, gctr_p)
        if (with_rot) {
            if (vec8) rc = chain ? EMIT_W6(true, true, true, r4dchain)  : EMIT_W6(true, true, true, R4dUnchained);
            else      rc = chain ? EMIT_W6(true, false, true, r4dchain) : EMIT_W6(true, false, true, R4dUnchained);
        } else if (with_pre) {
            if (vec8) rc = chain ? EMIT_W6(true, true, false, r4dchain)  : EMIT_W6(true, true, false, R4dUnchained);
            else      rc = chain ? EMIT_W6(true, false, false, r4dchain) : EMIT_W6(true, false, false, R4dUnchained);
        } else {
            if (vec8) rc = chain ? EMIT_W6(false, true, false, r4dchain)  : EMIT_W6(false, true, false, R4dUnchained);
            else      rc = chain ? EMIT_W6(false, false, false, r4dchain) : EMIT_W6(false, false, false, R4dUnchained);
        }
#undef EMIT_W6
        return (rc == RAD_OK) ? (early ? RAD_LINK_ENDED : RAD_OK) : rc;
    }

#define EMIT_EX(P_, V_, R_, CH_)                                                               \
    R4D_EMIT(stream, (muse_ar_sandwich_exact_kernel<P_, V_, R_, CH_>), dim3(grid_blks),        \
             dim3(kArThr), (R_) ? rot_lds : 0u,                                                \
             (uint16_t*)tx->data, (const uint16_t*)tbr->data, twp->data,                       \
             with_pre ? twg->data : nullptr, h_ptr, rot,                                       \
             (uint32_t)Mx, (uint32_t)n, (uint32_t)x_ld, (uint32_t)br_ld, (uint32_t)h_ld,       \
             post_eps, pre_eps, wadd, wp_f32, wg_f32,                                          \
             pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, in->my_stage, gate_p, gctr_p)
    if (with_rot) {
        if (vec8) rc = chain ? EMIT_EX(true, true, true, r4dchain)  : EMIT_EX(true, true, true, R4dUnchained);
        else      rc = chain ? EMIT_EX(true, false, true, r4dchain) : EMIT_EX(true, false, true, R4dUnchained);
    } else if (with_pre) {
        if (vec8) rc = chain ? EMIT_EX(true, true, false, r4dchain)  : EMIT_EX(true, true, false, R4dUnchained);
        else      rc = chain ? EMIT_EX(true, false, false, r4dchain) : EMIT_EX(true, false, false, R4dUnchained);
    } else {
        if (vec8) rc = chain ? EMIT_EX(false, true, false, r4dchain)  : EMIT_EX(false, true, false, R4dUnchained);
        else      rc = chain ? EMIT_EX(false, false, false, r4dchain) : EMIT_EX(false, false, false, R4dUnchained);
    }
#undef EMIT_EX
    return (rc == RAD_OK) ? (early ? RAD_LINK_ENDED : RAD_OK) : rc;
}

int init_muse_ar(const RadParam* p, int n_p, int rank, int world_size,
                 void** out_inst, int host) {
    if (!out_inst) return RAD_E_INVAL;
    const long long world = pgeti_hi(p, n_p, "world_size", world_size);
    const long long max_m = pgeti_hi(p, n_p, "M", 0);
    const long long n     = pgeti_hi(p, n_p, "n", 0);
    const long long group = pgeti_hi(p, n_p, "tp_group", 0);
    if ((world != 2 && world != 4) || world_size != world || rank < 0 || rank >= world ||
        max_m <= 0 || max_m > kArMaxM || n < 64 || (n & 63) != 0)
        return RAD_E_UNSUPPORTED;

    const long long max_numel = max_m * n;
    MuseArInst* in = nullptr;
    const int rc = acquire_inst(CacheKey{ group, (int)world, rank, max_numel, host }, &in);
    if (rc != RAD_OK) return rc;
    *out_inst = in;
    return RAD_OK;
}

}  /* namespace */

#if defined(KTQ_PPC_SECTIONS)
/* Brilliance: the job's abort ends this library's waits (win/device/transport.cpp). */
extern "C" int rad_ppc_open_gates(void) { return ktq_ppc::open_gates(); }
#endif

extern "C" int r4d_rad_muse_ar_init(const RadParam* p, int n_p,
                                    int rank, int world_size, void** out_inst) {
    const int host = (pgeti_hi(p, n_p, "p2p", 1) == 0) ? 1 : 0;
    return init_muse_ar(p, n_p, rank, world_size, out_inst, host);
}

extern "C" int r4d_rad_muse_ar_host_init(const RadParam* p, int n_p,
                                         int rank, int world_size, void** out_inst) {
    return init_muse_ar(p, n_p, rank, world_size, out_inst, 1);
}

extern "C" void r4d_rad_muse_ar_fini(void* inst) {
    release_inst(static_cast<MuseArInst*>(inst));
}

extern "C" int r4d_rad_muse_ar_post_norm_add(const RadArgs* a, RadStream stream) {
    return launch_ar_sandwich(a, stream, false, false);
}

extern "C" int r4d_rad_muse_ar_sandwich_norm(const RadArgs* a, RadStream stream) {
    return launch_ar_sandwich(a, stream, true, false);
}

extern "C" int r4d_rad_muse_ar_sandwich_norm_rot(const RadArgs* a, RadStream stream) {
    return launch_ar_sandwich(a, stream, true, true);
}
