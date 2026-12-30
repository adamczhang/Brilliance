// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance kernelcommon/rad_gpu_ar_wide.h and libr4d_nemochonk/r4d_ar_wres_write.hip, modified for Flash-422B TP4/TP8.
// Modified for Brilliance on Windows (LLP64: `long` is int64_t; no __HIP__ guard: gpu_kernel_audit).
/* r4d_ar_wres_nrank.hip: Chained TP4 and TP8 P2P + host-mailbox exact BF16 collectives
 * for NemoChonk Nano (n = 3072, n_lat = 768) and Flash-422B (n = 5632, n_lat = 1536),
 * streams = 3, world_size in {4, 8}.
 *
 * Uses a device-resident peer table (NemoArNrankPeerTab, 2 SGPRs) and system-scope
 * release/acquire fences (__threadfence_system() + SCOPE_SYSTEM atomic release/acquire)
 * for deadlock-free, topology-safe coherence across 4-card and 8-card PCIe/XGMI/host-twin runs.
 * All reductions fold ranks 0..WS-1 in ascending rank order in FP32 with one BF16 rounding,
 * guaranteeing bit-identical outputs across all ranks.
 */

#include <hip/hip_runtime.h>
#include <algorithm>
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
#include <tuple>
#include <vector>

#include "r4d_args.h"
#include "../../common/r4d/r4d_ar_abort.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_q8.h"
#include "r4d_flash_nrank_decl.h"
#include "../../common/r4d/r4d_ppc_section.h"  /* Brilliance: the meeting under one process per card */

/* Entry scalar D-cache flush for pre-wait peer-table and coefficient preload under GFX12
 * kernarg-ring reuse. Splits the entry basic block on an opaque uniform SGPR predicate so LLVM
 * sinks all kernarg s_loads from s[0:1] behind s_dcache_inv + s_wait_kmcnt 0x0 (Rule 1). */
#if !defined(R4D_CHAIN_SURVEY_NO_SCALAR)
#if defined(__GFX12__)
#define ARN_CHAIN_PREWAIT_FLUSH()                                              \
    do {                                                                       \
        r4d_chain_flush_scalar();                                              \
        unsigned r4d_z_ = 0u;                                                  \
        asm volatile("" : "+s"(r4d_z_));                                       \
        if (__builtin_expect(r4d_z_ != 0u, 0)) return;                         \
    } while (0)
#else
#define ARN_CHAIN_PREWAIT_FLUSH() do { r4d_chain_flush_scalar(); } while (0)
#endif
#else
#define ARN_CHAIN_PREWAIT_FLUSH() do {} while (0)
#endif

namespace {

constexpr int      kMaxStreams      = 8;
constexpr int      kMaxPeers        = 7;
constexpr int      kArMaxBlocks     = 64;
constexpr int64_t     kWakeBytes       = 64;
constexpr long long kSlotCapBytes   = 10LL << 20; /* 10 MiB/slot default -> 1-chunk 4K WHT6 on TP4 (4760 rows) */
constexpr int64_t     kMinWht6Slot        = 17600L; /* 2 * (8448 + 352) bytes (1 pair/rank, n=5632) */
constexpr int64_t     kMinWht6NanoSlot    = 9600L;  /* 2 * (4608 + 192) bytes (1 pair/rank, n=3072) */
constexpr int64_t     kMinWht6LatSlot     = 4800L;  /* 2 * (2304 + 96)  bytes (1 pair/rank, n=1536) */
constexpr int64_t     kMinWht6NanoLatSlot = 2400L;  /* 2 * (1152 + 48)  bytes (1 pair/rank, n=768) */

constexpr uint32_t kFlashN          = 5632u;     /* 11 * 512 = 22 * 256 = 44 * 128 = 704 * 8 */
constexpr uint32_t kNanoN           = 3072u;     /* 12 * 256 = 24 * 128 = 384 * 8 */
constexpr uint32_t kLatN            = 1536u;     /* 6 * 256 = 12 * 128 = 192 * 8 */
constexpr uint32_t kNanoLatN        = 768u;      /* 3 * 256 = 6 * 128 = 96 * 8 */
constexpr uint32_t kLatMaxTopK      = 32u;

constexpr uint32_t kLoopThr         = 256u;      /* 8 waves */
constexpr uint32_t kLoopMaxBlks     = 48u;       /* 48 * 8 = 384 <= 384 waves */

constexpr int      arn_sub_per_wave(int n_dim) { return (n_dim == 3072) ? 1 : 2; }
constexpr int      arn_trunk_waves(int n_dim)  { return (n_dim == 3072) ? 12 : 11; }
constexpr uint32_t arn_trunk_thr(int n_dim)    { return (uint32_t)(arn_trunk_waves(n_dim) * 32); }
constexpr uint32_t arn_trunk_wpr(int n_dim)    { return (uint32_t)(n_dim >> 3); }
constexpr uint32_t arn_trunk_max_blks(int n_dim) { return 384u / (uint32_t)arn_trunk_waves(n_dim); }

constexpr int      arn_pack_tot_waves(int n_dim) { return arn_trunk_waves(n_dim) + 3; }
constexpr uint32_t arn_pack_thr(int n_dim)       { return (uint32_t)(arn_pack_tot_waves(n_dim) * 32); }
constexpr uint32_t arn_pack_max_blks(int n_dim)  { return (n_dim == 3072) ? 25u : 24u; }

constexpr unsigned long long kArnSpinMax      = 4000000000ULL;
constexpr unsigned long long kArnFlagDeadline = 3000000000ULL;

inline int64_t align16(int64_t v) { return (v + 15L) & ~15L; }
inline int64_t seq_words(int64_t nbw) { return 2L * nbw + 32L; }

inline bool arn_chain_unbounded() {
    static const bool on = []() {
        const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

inline long long arn_slot_cap_bytes() {
    static const long long cap = []() {
        if (const char* e = std::getenv("RADIANCE_NEMO_AR_SLOT_MIB")) {
            const long long mb = std::atoll(e);
            if (mb >= 1 && mb <= 64) return mb << 20;
        }
        return kSlotCapBytes;
    }();
    return cap;
}

inline int arn_max_blocks_cfg() {
    static const int cap = []() {
        if (const char* e = std::getenv("R4D_AR_MAX_BLOCKS")) {
            const int v = std::atoi(e);
            if (v > 0 && v < kArMaxBlocks) return v;
        }
        return kArMaxBlocks;
    }();
    return cap;
}

inline void nrank_row_slice(int64_t M, int world, int r, int64_t* r0, int64_t* rn) {
    const int64_t base = M / world;
    const int64_t rem  = M % world;
    *r0 = (int64_t)r * base + (r < rem ? r : rem);
    *rn = base + (r < rem ? 1 : 0);
}

#define ARN_HIPOK(e) do { hipError_t _e = (e); if (_e != hipSuccess) \
    throw std::runtime_error(std::string("hip: ") + hipGetErrorString(_e)); } while (0)

struct NemoArNrankPeerTab {
    int4*         scratch[kMaxPeers];
    unsigned int* flags[kMaxPeers];
    int           rank[kMaxPeers];
};

int64_t arn_ipc_alloc(int64_t size, int finegrained) {
    void* p = nullptr;
    if (finegrained) ARN_HIPOK(hipExtMallocWithFlags(&p, size, hipDeviceMallocFinegrained));
    else             ARN_HIPOK(hipMalloc(&p, size));
    ARN_HIPOK(hipMemset(p, 0, size));
    ARN_HIPOK(hipStreamSynchronize(nullptr));
    return (int64_t)(uintptr_t)p;
}
void arn_ipc_free(int64_t p) { if (p) (void)hipFree((void*)(uintptr_t)p); }

int64_t arn_host_alloc(int64_t size) {
    void* p = nullptr;
    ARN_HIPOK(hipHostMalloc(&p, size,
                            hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
    std::memset(p, 0, (size_t)size);
    void* d = nullptr;
    const hipError_t e = hipHostGetDevicePointer(&d, p, 0);
    if (e != hipSuccess || d != p) {
        (void)hipHostFree(p);
        throw std::runtime_error("host mailbox: device pointer mismatch");
    }
    return (int64_t)(uintptr_t)p;
}
void arn_host_free(int64_t p) { if (p) (void)hipHostFree((void*)(uintptr_t)p); }

bool arn_p2p_disabled_env() {
    static const bool off = []() {
        const char* e = std::getenv("RAD_P2P_OFF");
        if (e && *e && *e != '0') return true;
        const char* p = std::getenv("RADIANCE_P2P");
        if (p && (!std::strcmp(p, "off") || !std::strcmp(p, "0"))) return true;
        return false;
    }();
    return off;
}

int arn_enable_peer(int peer) {
    int can = 0, self = 0;
    if (hipGetDevice(&self) != hipSuccess) return RAD_E_DEVICE;
    if (self == peer) return RAD_OK;
    if (hipDeviceCanAccessPeer(&can, self, peer) != hipSuccess || !can) return RAD_E_UNSUPPORTED;
    const hipError_t e = hipDeviceEnablePeerAccess(peer, 0);
    if (e == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); return RAD_OK; }
    if (e != hipSuccess) { (void)hipGetLastError(); return RAD_E_UNSUPPORTED; }
    return RAD_OK;
}

/* ---------------------------------------------------------------------- rendezvous & cache */

struct NemoArNrankInst {
    long long  group          = 0;
    int        rank           = 0;
    int        world          = 4;
    int        host           = 0;
    int64_t       max_numel      = 0;
    int64_t       slot_bytes     = 0;
    int64_t       slot16         = 0;
    int        max_blocks     = kArMaxBlocks;
    int64_t       my_scratch     = 0;
    int64_t       my_flags       = 0;
    int64_t       my_seq         = 0;
    int64_t       peer_tab       = 0;
#if defined(KTQ_PPC_SECTIONS)
    ktq_ppc::Meeting* sec        = nullptr;   /* owns my_scratch and my_flags when set */
#endif
    int64_t       wht6_loc       = 0;
    int64_t       wht6_loc_slot  = 0;
    std::mutex wht6_mu;
};

struct ArnRendezvous {
    std::mutex              m;
    std::condition_variable cv;
    int      world        = 4;
    uint32_t arrived_mask = 0;
    int      epoch        = 0;
    int      failed       = 0;
    int      failed_epoch = -1;
    int64_t     scratch[8]   = { 0 };
    int64_t     flags[8]     = { 0 };
    int      dev[8]       = { 0 };
};

using ArnRvKey = std::tuple<long long, int, int>;
std::mutex                                          g_rv_mu;
std::map<ArnRvKey, std::unique_ptr<ArnRendezvous>>  g_rvs;

ArnRendezvous& arn_rv_for(long long group, int world, int host) {
    std::lock_guard<std::mutex> lk(g_rv_mu);
    auto& r = g_rvs[ArnRvKey(group, world, host)];
    if (!r) {
        r.reset(new ArnRendezvous());
        r->world = world;
    }
    return *r;
}

int arn_rv_barrier(ArnRendezvous& rv, int rank) {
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

void arn_rv_fail(ArnRendezvous& rv, int rank) {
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

struct ArnRvGuard {
    ArnRendezvous* rv;
    int            rank;
    ArnRvGuard(ArnRendezvous& r, int rk) : rv(&r), rank(rk) {}
    void disarm() { rv = nullptr; }
    ~ArnRvGuard() { if (rv) arn_rv_fail(*rv, rank); }
};

void arn_free_inst(NemoArNrankInst* in) {
    if (!in) return;
#if defined(KTQ_PPC_SECTIONS)
    if (in->sec) {
        ktq_ppc::leave(in->sec);
        in->sec = nullptr;
        in->my_scratch = in->my_flags = 0;
    }
#endif
    if (in->host) {
        arn_host_free(in->my_scratch);
        arn_host_free(in->my_flags);
    } else {
        arn_ipc_free(in->my_scratch);
        arn_ipc_free(in->my_flags);
    }
    arn_ipc_free(in->my_seq);
    arn_ipc_free(in->peer_tab);
    arn_ipc_free(in->wht6_loc);
    in->my_scratch = in->my_flags = in->my_seq = in->peer_tab = in->wht6_loc = 0;
    in->wht6_loc_slot = 0;
}

int arn_build_inst(NemoArNrankInst* in, long long group, int world, int rank,
                   long long max_numel, int64_t slot_bytes, int host) {
    if ((world != 4 && world != 8) || rank < 0 || rank >= world || slot_bytes < 16)
        return RAD_E_INVAL;
    if (!host && arn_p2p_disabled_env()) return RAD_E_UNSUPPORTED;

    in->group      = group;
    in->rank       = rank;
    in->world      = world;
    in->host       = host;
    in->max_numel  = (int64_t)max_numel;
    in->slot_bytes = align16(slot_bytes);
    in->slot16     = in->slot_bytes / 16L;
    in->max_blocks = kArMaxBlocks;

#if defined(KTQ_PPC_SECTIONS)
    /* Brilliance: one process per card. The peers are other processes, so the ranks meet in a named
     * section (r4d_ppc_section.h) in place of the table of pointers below. */
    if (ktq_ppc::on()) {
        if (!host) {
            std::fprintf(stderr, "[libr4d_nemochonk] process-per-card: a n-rank collective over peer access cannot hold "
                         "between processes; set p2p: off or auto\n");
            return RAD_E_UNSUPPORTED;
        }
        const int64_t fl = (int64_t)in->max_blocks * (int64_t)world * 4L + kWakeBytes;
        const int jrc = ktq_ppc::join(&in->sec, "libr4d_nemochonk", "nrank", group, world, rank,
                                      in->slot_bytes, 2L * (int64_t)world * in->slot_bytes, fl,
                                      in->max_blocks, ktq_ppc::hip_registrar());
        if (jrc != RAD_OK) return jrc;
        in->my_scratch = in->sec->scratch(rank);
        in->my_flags   = in->sec->flags(rank);
        NemoArNrankPeerTab htab{};
        for (int r = 0, p = 0; r < world; ++r) {
            if (r == rank) continue;
            htab.scratch[p] = reinterpret_cast<int4*>((uintptr_t)in->sec->scratch(r));
            htab.flags[p]   = reinterpret_cast<unsigned int*>((uintptr_t)in->sec->flags(r));
            htab.rank[p++]  = r;
        }
        try {
            in->my_seq   = arn_ipc_alloc(seq_words(in->max_blocks) * 4L, 0);
            in->peer_tab = arn_ipc_alloc((int64_t)sizeof(NemoArNrankPeerTab), 0);
            ARN_HIPOK(hipMemcpy((void*)(uintptr_t)in->peer_tab, &htab, sizeof(htab), hipMemcpyHostToDevice));
            ARN_HIPOK(hipStreamSynchronize(nullptr));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[libr4d_nemochonk] ar_nrank init failed (w=%d r=%d): %s\n", world, rank,
                         e.what());
            return RAD_E_DEVICE;
        }
        return RAD_OK;
    }
#endif

    ArnRendezvous& rv = arn_rv_for(group, world, host);
    ArnRvGuard guard(rv, rank);

    int dev = 0;
    try {
        if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
        const int64_t total_scratch = 2L * (int64_t)world * in->slot_bytes;
        const int64_t flag_bytes    = (int64_t)in->max_blocks * (int64_t)world * 4L + kWakeBytes;
        if (host) {
            in->my_scratch = arn_host_alloc(total_scratch);
            in->my_flags   = arn_host_alloc(flag_bytes);
        } else {
            in->my_scratch = arn_ipc_alloc(total_scratch, 1);
            in->my_flags   = arn_ipc_alloc(flag_bytes, 1);
        }
        in->my_seq = arn_ipc_alloc(seq_words(in->max_blocks) * 4L, 0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[libr4d_nemochonk] ar_nrank init failed (w=%d r=%d host=%d): %s\n",
                     world, rank, host, e.what());
        return RAD_E_DEVICE;
    }

    {
        std::lock_guard<std::mutex> lk(rv.m);
        rv.scratch[rank] = in->my_scratch;
        rv.flags[rank]   = in->my_flags;
        rv.dev[rank]     = dev;
    }
    int rc = arn_rv_barrier(rv, rank);
    if (rc != RAD_OK) { guard.disarm(); return rc; }

    NemoArNrankPeerTab htab{};
    int pi = 0;
    for (int r = 0; r < world; ++r) {
        if (r == rank) continue;
        if (!rv.scratch[r] || !rv.flags[r]) return RAD_E_STATE;
        if (!host && rv.dev[r] != dev) {
            const int prc = arn_enable_peer(rv.dev[r]);
            if (prc != RAD_OK) return prc;
        }
        htab.scratch[pi] = reinterpret_cast<int4*>((uintptr_t)rv.scratch[r]);
        htab.flags[pi]   = reinterpret_cast<unsigned int*>((uintptr_t)rv.flags[r]);
        htab.rank[pi]    = r;
        ++pi;
    }

    try {
        in->peer_tab = arn_ipc_alloc((int64_t)sizeof(NemoArNrankPeerTab), 0);
        ARN_HIPOK(hipMemcpy((void*)(uintptr_t)in->peer_tab, &htab, sizeof(htab),
                            hipMemcpyHostToDevice));
        ARN_HIPOK(hipStreamSynchronize(nullptr));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[libr4d_nemochonk] ar_nrank peer_tab upload failed (r=%d): %s\n",
                     rank, e.what());
        return RAD_E_DEVICE;
    }

    rc = arn_rv_barrier(rv, rank);
    guard.disarm();
    return rc;
}

struct ArnKey {
    long long group;
    int       world;
    int       rank;
    int       host;
    bool operator==(const ArnKey& o) const {
        return group == o.group && world == o.world && rank == o.rank && host == o.host;
    }
};
struct ArnSlot {
    ArnKey           key;
    NemoArNrankInst* in = nullptr;
    int              refs = 0;
};
std::mutex           g_cache_mu;
std::vector<ArnSlot> g_cache;

int arn_acquire_inst(const ArnKey& k, long long max_numel, int64_t slot_bytes, NemoArNrankInst** out) {
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (ArnSlot& s : g_cache) {
            if (s.key == k && s.in) {
                ++s.refs;
                if (max_numel > s.in->max_numel) s.in->max_numel = (int64_t)max_numel;
                *out = s.in;
                return RAD_OK;
            }
        }
    }
    NemoArNrankInst* in = new (std::nothrow) NemoArNrankInst();
    if (!in) return RAD_E_NOMEM;
    const int rc = arn_build_inst(in, k.group, k.world, k.rank, max_numel, slot_bytes, k.host);
    if (rc != RAD_OK) { arn_free_inst(in); delete in; return rc; }
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        g_cache.push_back(ArnSlot{ k, in, 1 });
    }
    *out = in;
    return RAD_OK;
}

void arn_release_inst(NemoArNrankInst* in) {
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
    arn_free_inst(in);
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

inline const NemoArNrankPeerTab* arn_ptab(const NemoArNrankInst* in) {
    return reinterpret_cast<const NemoArNrankPeerTab*>((uintptr_t)in->peer_tab);
}

#ifndef RAD_LINK_ENDED
#define RAD_LINK_ENDED 1
#endif

static int64_t arn_link_gate(const RadArgs* a) {
    long long g = 0;
    return rad_args_geti(a, "link_gate", &g) ? (int64_t)g : 0L;
}

/* ---------------------------------------------------------------------- device helpers */

__device__ __forceinline__ uint16_t arn_rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}
__device__ __forceinline__ float arn_bf_f32(uint16_t h) {
    return bf16_to_f32(h);
}
__device__ __forceinline__ float arn_rnd_bf16(float f) {
    return arn_bf_f32(arn_rne_bf16(f));
}
__device__ __forceinline__ float arn_sigm_f32(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f) && __has_builtin(__builtin_amdgcn_rcpf)
    return __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-x * 1.4426950408889634074f));
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}
__device__ __forceinline__ float arn_coef_f32(const void* p, int is_bf16, int64_t st, int k) {
    return is_bf16 ? arn_bf_f32(((const uint16_t*)p)[(int64_t)k * st])
                   : ((const float*)p)[(int64_t)k * st];
}
__device__ __forceinline__ int4 arn_fold2_bf16(const int4 a, const int4 b) {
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
__device__ __forceinline__ long long arn_link_word(const long long* gate, unsigned int tid) {
    return (gate && tid == 0u)
        ? __hip_atomic_load(gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
        : 0LL;
}
__device__ __forceinline__ void arn_link_landed(long long* gate, long long word,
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

__device__ __forceinline__ bool arn_spin_late(unsigned long long z, unsigned long long& t0) {
    if ((z & 0xffffull) != 0ull) return false;
    const unsigned long long now = wall_clock64();
    if (t0 == 0ull) { t0 = now; return false; }
    return (now - t0) > kArnFlagDeadline;
}

__device__ __forceinline__ void arn_seq_take_bn(unsigned int* __restrict__ ctrs,
                                                unsigned int nbw,
                                                unsigned int b, unsigned int nb,
                                                unsigned int& s_seq, unsigned int& s_slot) {
    const unsigned int tid = threadIdx.x, nt = blockDim.x;
    unsigned int* const par = ctrs + nbw;
    const unsigned int pt = (nt > 32u) ? 32u : 0u;
    if (tid == 0u) s_seq = atomicAdd(&ctrs[b], 1u) + 1u;
    if (tid == pt) s_slot = (atomicAdd(&par[b], 1u) + 1u) & 1u;
    for (unsigned int j = b + (tid + 1u) * nb; j < nbw; j += nt * nb) atomicAdd(&par[j], 1u);
    lds_barrier();
}

__device__ __forceinline__ void arn_seq_take(unsigned int* __restrict__ ctrs,
                                             unsigned int nbw,
                                             unsigned int& s_seq, unsigned int& s_slot) {
    arn_seq_take_bn(ctrs, nbw, blockIdx.x, gridDim.x, s_seq, s_slot);
}

template <int WS>
__device__ __forceinline__ void arn_ptab_preload(const NemoArNrankPeerTab* __restrict__ src,
                                                 NemoArNrankPeerTab& dst, uint32_t tid) {
    if (tid < (uint32_t)(WS - 1)) {
        dst.scratch[tid] = src->scratch[tid];
        dst.flags[tid]   = src->flags[tid];
        dst.rank[tid]    = src->rank[tid];
    }
}

/* Pre-wait link wake reading the immutable device peer table directly (runs before chain wait,
 * behind ARN_CHAIN_PREWAIT_FLUSH(), overlapping idle-link wakeup with queue wait). */
template <int WS>
__device__ __forceinline__ void arn_link_wake_ptr(const NemoArNrankPeerTab* __restrict__ ptab) {
    if (threadIdx.x != 0u) return;
    if constexpr (WS == 4) {
#pragma unroll
        for (int p = 0; p < 3; ++p)
            __hip_atomic_store(&ptab->flags[p][(size_t)WS * (size_t)kArMaxBlocks], blockIdx.x,
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    } else {
#pragma unroll 1
        for (int p = 0; p < WS - 1; ++p)
            __hip_atomic_store(&ptab->flags[p][(size_t)WS * (size_t)kArMaxBlocks], blockIdx.x,
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

/* Constant wake payload variant: avoids a divergent blockIdx.x PHI across tid == 0 in LLVM. */
template <int WS>
__device__ __forceinline__ void arn_link_wake_const_ptr(const NemoArNrankPeerTab* __restrict__ ptab) {
    if (threadIdx.x != 0u) return;
    if constexpr (WS == 4) {
#pragma unroll
        for (int p = 0; p < 3; ++p)
            __hip_atomic_store(&ptab->flags[p][(size_t)WS * (size_t)kArMaxBlocks], 1u,
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    } else {
#pragma unroll 1
        for (int p = 0; p < WS - 1; ++p)
            __hip_atomic_store(&ptab->flags[p][(size_t)WS * (size_t)kArMaxBlocks], 1u,
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

template <int WS>
__device__ __forceinline__ void arn_push_peers1(const NemoArNrankPeerTab& ptab, size_t peer_off,
                                                size_t ki, const int4 v) {
    if constexpr (WS == 4) {
#pragma unroll
        for (int p = 0; p < 3; ++p) (ptab.scratch[p] + peer_off)[ki] = v;
    } else {
#pragma unroll 1
        for (int p = 0; p < WS - 1; ++p) (ptab.scratch[p] + peer_off)[ki] = v;
    }
}

template <int WS, int KSUB>
__device__ __forceinline__ void arn_push_peers2(const NemoArNrankPeerTab& ptab, size_t peer_off,
                                                uint32_t ki0, uint32_t ki1,
                                                const int4 v0, const int4 v1) {
    if constexpr (WS == 4) {
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            int4* const dst = ptab.scratch[p] + peer_off;
            dst[ki0] = v0;
            if constexpr (KSUB == 2) dst[ki1] = v1;
        }
    } else {
#pragma unroll 1
        for (int p = 0; p < WS - 1; ++p) {
            int4* const dst = ptab.scratch[p] + peer_off;
            dst[ki0] = v0;
            if constexpr (KSUB == 2) dst[ki1] = v1;
        }
    }
}

/* Lightweight GFX12 system-scope release/acquire N-rank barrier: each wave drains its own stores
 * (s_wait_storecnt 0), meets on an LDS-only barrier, then lane 0 publishes one system-scope release
 * flag followed by relaxed system-scope peer flags (safe across PCIe, XGMI, and coherent host). */
template <int WS>
__device__ __forceinline__ void arn_handshake(const NemoArNrankPeerTab& ptab,
                                              unsigned int* __restrict__ my_flags,
                                              unsigned int b, int rank, unsigned int val) {
#if defined(__GFX12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
    __threadfence_system();
#endif
    lds_barrier();
    const unsigned int tid = threadIdx.x;
    if (tid == 0u) {
        __hip_atomic_store(&ptab.flags[0][(size_t)b * (size_t)WS + (size_t)rank],
                           val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#pragma unroll
        for (int p = 1; p < WS - 1; ++p) {
            __hip_atomic_store(&ptab.flags[p][(size_t)b * (size_t)WS + (size_t)rank],
                               val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
    if (tid < (unsigned int)(WS - 1)) {
        const unsigned int* const f =
            &my_flags[(size_t)b * (size_t)WS + (size_t)ptab.rank[tid]];
        unsigned long long z = 0ull, t0 = 0ull;
        while (ktq_ar::waiting(__hip_atomic_load(f, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM),
                               val, my_flags + rank)) {
            __builtin_amdgcn_s_sleep(2);
            if (++z > kArnSpinMax || arn_spin_late(z, t0)) ktq_ar::deadline();
        }
    }
    lds_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

__device__ __forceinline__ void arn_vsum_acc_add(const int4 v, float (&acc)[8]) {
    const uint32_t w0 = (uint32_t)v.x, w1 = (uint32_t)v.y;
    const uint32_t w2 = (uint32_t)v.z, w3 = (uint32_t)v.w;
    acc[0] += arn_bf_f32((uint16_t)w0);       acc[1] += arn_bf_f32((uint16_t)(w0 >> 16));
    acc[2] += arn_bf_f32((uint16_t)w1);       acc[3] += arn_bf_f32((uint16_t)(w1 >> 16));
    acc[4] += arn_bf_f32((uint16_t)w2);       acc[5] += arn_bf_f32((uint16_t)(w2 >> 16));
    acc[6] += arn_bf_f32((uint16_t)w3);       acc[7] += arn_bf_f32((uint16_t)(w3 >> 16));
}

template <int WS>
__device__ __forceinline__ int4 arn_vsum_bf16_8(const int4* __restrict__ my_slot,
                                                size_t slot_stride16,
                                                const int4 self_v, int rank, size_t k) {
    float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    if constexpr (WS == 4) {
        /* Explicit if/else avoids Clang 24 int4 ternary lowering to a 32-byte private alloca. */
        int4 wv0, wv1, wv2, wv3;
        if (rank == 0) wv0 = self_v; else wv0 = my_slot[k];
        if (rank == 1) wv1 = self_v; else wv1 = my_slot[slot_stride16 + k];
        if (rank == 2) wv2 = self_v; else wv2 = my_slot[(size_t)2 * slot_stride16 + k];
        if (rank == 3) wv3 = self_v; else wv3 = my_slot[(size_t)3 * slot_stride16 + k];
        arn_vsum_acc_add(wv0, acc);
        arn_vsum_acc_add(wv1, acc);
        arn_vsum_acc_add(wv2, acc);
        arn_vsum_acc_add(wv3, acc);
    } else {
#pragma unroll 1
        for (int r = 0; r < WS; ++r) {
            int4 v;
            if (r == rank) v = self_v;
            else           v = my_slot[(size_t)r * slot_stride16 + k];
            arn_vsum_acc_add(v, acc);
        }
    }
    return make_int4(
        (int)((uint32_t)arn_rne_bf16(acc[0]) | ((uint32_t)arn_rne_bf16(acc[1]) << 16)),
        (int)((uint32_t)arn_rne_bf16(acc[2]) | ((uint32_t)arn_rne_bf16(acc[3]) << 16)),
        (int)((uint32_t)arn_rne_bf16(acc[4]) | ((uint32_t)arn_rne_bf16(acc[5]) << 16)),
        (int)((uint32_t)arn_rne_bf16(acc[6]) | ((uint32_t)arn_rne_bf16(acc[7]) << 16)));
}

__device__ __forceinline__ float arn_wave_sum_f(float v) {
    v = r4d_dpp_xor_add<0x161>(v);
    v = r4d_dpp_xor_add<0x162>(v);
    v = r4d_dpp_xor_add<0x164>(v);
    v = r4d_dpp_xor_add<0x168>(v);
    v += swap16(v);
    return v;
}

__device__ __forceinline__ void arn_fwht128_8(float (&v)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i]     = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    r4d_fwht_xstage<8, 1>(v, lane);
    r4d_fwht_xstage<8, 2>(v, lane);
    r4d_fwht_xstage<8, 4>(v, lane);
    r4d_fwht_xstage<8, 8>(v, lane);
}

/* Emit one 256-element sub-block (32 lanes x 8 elems/lane) with RMSNorm gain + FWHT128 + i8g. */
template <int SUB>
__device__ __forceinline__ void arn_emit_sub256_i8g(
    const float (&rd)[8], float rs, const float* __restrict__ gain,
    int8_t* __restrict__ q8, float* __restrict__ s8, uint16_t* __restrict__ xo,
    uint32_t row, uint32_t c0, uint32_t grp256_idx, int lane,
    uint32_t q_col_off, uint32_t sc_grp_off, int64_t q_ld, int64_t sc_ld, int64_t x_ld) {
    const float4 g0 = *(const float4*)(gain + c0);
    const float4 g1 = *(const float4*)(gain + c0 + 4u);
    const float gw[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };

    float v[8];
    uint16_t ob[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint16_t hb = arn_rne_bf16((rd[j] * rs) * gw[j]);
        ob[j] = hb;
        v[j]  = arn_bf_f32(hb);
    }
    if (xo) {
        *(uint4*)(xo + (int64_t)row * x_ld + c0) = make_uint4(
            (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
            (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
            (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
            (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
    }
    arn_fwht128_8(v, lane);
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[j]));
    mx = (SUB == 2) ? r4d_wave_max(mx) : r4d_xor_max<16>(mx);
    const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
    const float inv = 1.0f / sc;
    if constexpr (SUB == 2) {
        if (lane == 0) s8[(int64_t)row * sc_ld + sc_grp_off + grp256_idx] = sc;
    } else {
        if ((lane & 15) == 0)
            s8[(int64_t)row * sc_ld + sc_grp_off + grp256_idx * 2u + (uint32_t)(lane >> 4)] = sc;
    }
    const uint32_t pk0 = q8_pack4<true>(v[0], v[1], v[2], v[3], inv);
    const uint32_t pk1 = q8_pack4<true>(v[4], v[5], v[6], v[7], inv);
    *(uint2*)(q8 + (int64_t)row * q_ld + q_col_off + c0) = make_uint2(pk0, pk1);
}

__device__ __forceinline__ void arn_unpack_u4_bf16(int4 u, float (&uv)[8]) {
    const uint32_t wa[4] = { (uint32_t)u.x, (uint32_t)u.y, (uint32_t)u.z, (uint32_t)u.w };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uv[2 * q]     = arn_bf_f32((uint16_t)wa[q]);
        uv[2 * q + 1] = arn_bf_f32((uint16_t)(wa[q] >> 16));
    }
}

__device__ __forceinline__ void arn_add_u2_bf16(float (&uv)[8], uint4 u2v) {
    const uint32_t wb[4] = { u2v.x, u2v.y, u2v.z, u2v.w };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uv[2 * q]     = arn_rnd_bf16(uv[2 * q]     + arn_bf_f32((uint16_t)wb[q]));
        uv[2 * q + 1] = arn_rnd_bf16(uv[2 * q + 1] + arn_bf_f32((uint16_t)(wb[q] >> 16)));
    }
}

/* ================================================================== 1. ar_nrank_wres_write */

template <int WS, class CH>
__global__ __launch_bounds__(kLoopThr)
void ar_nrank_wres_write_kernel(
    uint16_t* __restrict__ u,
    const uint16_t* __restrict__ u2,
    const void* __restrict__ wl,
    const void* __restrict__ rl,
    uint16_t* __restrict__ S,
    uint32_t M, uint32_t n, int ns,
    int64_t u2_ld, int64_t s_ld,
    int w_bf16, int64_t w_st, int r_bf16, int64_t r_st, float mf, int reduce_u2,
    const NemoArNrankPeerTab* __restrict__ ptab,
    const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs,
    size_t slot_stride16, unsigned int nbw, int rank) {
    if constexpr (CH::on) ARN_CHAIN_PREWAIT_FLUSH();

    __shared__ NemoArNrankPeerTab s_ptab;
    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_beta[kMaxStreams], s_gamma[kMaxStreams];

    const uint32_t bk  = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wpr = n >> 3;
    const uint32_t total_words = M * wpr;

    arn_link_wake_ptr<WS>(ptab);
    arn_ptab_preload<WS>(ptab, s_ptab, tid);
    if (tid < (uint32_t)ns) {
        s_beta[tid]  = arn_rnd_bf16(2.0f * arn_sigm_f32(arn_coef_f32(wl, w_bf16, w_st, (int)tid)));
        const float fg = mf * arn_sigm_f32(-arn_coef_f32(rl, r_bf16, r_st, (int)tid));
        s_gamma[tid] = arn_rnd_bf16(1.0f - fg);
    }
    if constexpr (CH::on) r4d_chain_wait_vec();
    lds_barrier();

    arn_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    const size_t parity   = (size_t)s_slot;
    const size_t peer_off = (parity * (size_t)WS + (size_t)rank) * slot_stride16;
    const int4* const my_slot = my_base + parity * (size_t)WS * slot_stride16;

    const uint32_t k0 = (uint32_t)(((uint64_t)bk * total_words) / gridDim.x);
    const uint32_t k1 = (uint32_t)(((uint64_t)(bk + 1u) * total_words) / gridDim.x);
    const int4* const u4 = reinterpret_cast<const int4*>(u);

    for (uint32_t k = k0 + tid; k < k1; k += kLoopThr) {
        int4 v = u4[k];
        if (u2 && reduce_u2) {
            const uint32_t row = k / wpr;
            const uint32_t qq  = k - row * wpr;
            const uint4 u2p = *(const uint4*)(u2 + (int64_t)row * u2_ld + 8u * qq);
            v = arn_fold2_bf16(v, make_int4((int)u2p.x, (int)u2p.y, (int)u2p.z, (int)u2p.w));
        }
        arn_push_peers1<WS>(s_ptab, peer_off, (size_t)k, v);
    }

    arn_handshake<WS>(s_ptab, my_flags, bk, rank, sq);

    for (uint32_t k = k0 + tid; k < k1; k += kLoopThr) {
        const uint32_t row = k / wpr;
        const uint32_t qq  = k - row * wpr;
        uint16_t* const srow = S + (int64_t)row * s_ld;
        int4 v = u4[k];
        const uint4 u2p = u2 ? *(const uint4*)(u2 + (int64_t)row * u2_ld + 8u * qq)
                             : make_uint4(0u, 0u, 0u, 0u);
        if (u2 && reduce_u2)
            v = arn_fold2_bf16(v, make_int4((int)u2p.x, (int)u2p.y, (int)u2p.z, (int)u2p.w));
        const int4 u_sum = arn_vsum_bf16_8<WS>(my_slot, slot_stride16, v, rank, (size_t)k);
        float uv[8];
        arn_unpack_u4_bf16(u_sum, uv);
        if (u2 && !reduce_u2) arn_add_u2_bf16(uv, u2p);
        for (int s = 0; s < ns; ++s) {
            uint16_t* const sp = srow + (int64_t)s * n + 8u * qq;
            const uint4 in = *(const uint4*)sp;
            const uint32_t sw[4] = { in.x, in.y, in.z, in.w };
            const float gm = s_gamma[s], bt = s_beta[s];
            uint32_t o[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float k0f = arn_rnd_bf16(arn_bf_f32((uint16_t)sw[q]) * gm);
                const float k1f = arn_rnd_bf16(arn_bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                o[q] = (uint32_t)arn_rne_bf16(k0f + uv[2 * q] * bt)
                     | ((uint32_t)arn_rne_bf16(k1f + uv[2 * q + 1] * bt) << 16);
            }
            *(uint4*)sp = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* =================================================== 2 & 3. ar_nrank_wres_write_read(2)_i8g */

template <class T>
__device__ __forceinline__ const T* arn_karg_reload() {
    const auto* p4 = __builtin_amdgcn_kernarg_segment_ptr();
    asm volatile("" : "+s"(p4));
    return (const T*)p4;
}

struct ArnWrRdKargs {
    const uint16_t* u;
    const uint16_t* u2;
    const void*     wl;
    const void*     rl;
    uint16_t*       S;
    const void*     r1_l;
    const float*    w1_g;
    const void*     r2_l;
    const float*    w2_g;
    int8_t*         q8_1;
    float*          s8_1;
    uint16_t*       x_1;
    int8_t*         q8_2;
    float*          s8_2;
    uint16_t*       x_2;
    const NemoArNrankPeerTab* ptab;
    const int4*     my_base;
    unsigned int*   my_flags;
    unsigned int*   seq_ctrs;
    long long*      link_gate;
    unsigned int*   gate_ctr;
    uint32_t        M;
    int             ns;
    uint32_t        u_ld, u2_ld, s_ld;
    uint32_t        q1_ld, sc1_ld, x1_ld;
    uint32_t        q2_ld, sc2_ld, x2_ld;
    int             w_bf16, r_bf16, r1_bf16, r2_bf16;
    uint32_t        w_st, r_st, r1_st, r2_st;
    float           mf, eps;
    int             reduce_u2;
    uint32_t        slot_stride16;
    unsigned int    nbw;
    int             rank;
    uint32_t        _pad;
};
static_assert(sizeof(ArnWrRdKargs) == 272 && (sizeof(ArnWrRdKargs) % 8) == 0,
              "ArnWrRdKargs tail padding must be explicit");
static_assert(sizeof(ArnWrRdKargs) < 992, "ArnWrRdKargs exceeds RAD_CHAIN_KARG_OFF");

template <int N_DIM, int WS, int PORTS, int SUB, int FIXED_NS, class CH>
__global__ __launch_bounds__(arn_trunk_thr(N_DIM))
void ar_nrank_wres_write_read_i8g_kernel(ArnWrRdKargs a0) {
    static_assert(N_DIM == 3072 || N_DIM == 5632, "N_DIM must be 3072 or 5632");
    constexpr int      kSub   = arn_sub_per_wave(N_DIM);
    constexpr int      kWaves = arn_trunk_waves(N_DIM);
    constexpr uint32_t kWpr   = arn_trunk_wpr(N_DIM);

    if constexpr (CH::on) ARN_CHAIN_PREWAIT_FLUSH();

    __shared__ NemoArNrankPeerTab s_ptab;
    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_beta[kMaxStreams], s_gamma[kMaxStreams];
    __shared__ float s_f1[kMaxStreams], s_f2[kMaxStreams];
    __shared__ float s_ss1[kWaves], s_ss2[kWaves];

    const uint32_t bk   = blockIdx.x;
    const uint32_t nb   = gridDim.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);

    arn_link_wake_ptr<WS>(a0.ptab);
    arn_ptab_preload<WS>(a0.ptab, s_ptab, tid);
    if (tid < (uint32_t)a0.ns) {
        s_beta[tid]  = arn_rnd_bf16(2.0f * arn_sigm_f32(arn_coef_f32(a0.wl, a0.w_bf16, (int64_t)a0.w_st, (int)tid)));
        const float fg = a0.mf * arn_sigm_f32(-arn_coef_f32(a0.rl, a0.r_bf16, (int64_t)a0.r_st, (int)tid));
        s_gamma[tid] = arn_rnd_bf16(1.0f - fg);
        s_f1[tid]    = arn_rnd_bf16(arn_sigm_f32(arn_coef_f32(a0.r1_l, a0.r1_bf16, (int64_t)a0.r1_st, (int)tid)));
        if constexpr (PORTS == 2)
            s_f2[tid] = arn_rnd_bf16(arn_sigm_f32(arn_coef_f32(a0.r2_l, a0.r2_bf16, (int64_t)a0.r2_st, (int)tid)));
    }
    if constexpr (CH::on) r4d_chain_wait_vec();
    lds_barrier();
    const long long gword = arn_link_word(a0.link_gate, tid);

    const uint32_t n_iters = (a0.M + nb - 1u) / nb;
    const uint32_t c_sub0  = (uint32_t)wave * (uint32_t)(256 * kSub) + (uint32_t)lane * 8u;
    const uint32_t c_sub1  = c_sub0 + 256u;
    const uint32_t ki0     = bk * kWpr + (uint32_t)wave * (uint32_t)(32 * kSub) + (uint32_t)lane;
    const uint32_t ki1     = ki0 + 32u;

    for (uint32_t it = 0u; it < n_iters; ++it) {
        const ArnWrRdKargs* const kp0 = arn_karg_reload<ArnWrRdKargs>();
        const uint32_t row  = bk + it * nb;
        const bool     live = (row < kp0->M);
        uint16_t* const srow0 = kp0->S + (int64_t)row * (int64_t)kp0->s_ld;

        int4 v0 = make_int4(0, 0, 0, 0), v1 = make_int4(0, 0, 0, 0);
        uint4 u2_0 = make_uint4(0u, 0u, 0u, 0u), u2_1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 s_pre0[FIXED_NS > 0 ? FIXED_NS : 1];
        uint4 s_pre1[(FIXED_NS > 0 && kSub == 2) ? FIXED_NS : 1];
        if constexpr (FIXED_NS > 0) {
#pragma unroll
            for (int s = 0; s < FIXED_NS; ++s) {
                s_pre0[s] = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (kSub == 2) s_pre1[s] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        if (live) {
            const uint4 uv0 = *(const uint4*)(kp0->u + (int64_t)row * (int64_t)kp0->u_ld + c_sub0);
            v0 = make_int4((int)uv0.x, (int)uv0.y, (int)uv0.z, (int)uv0.w);
            if constexpr (kSub == 2) {
                const uint4 uv1 = *(const uint4*)(kp0->u + (int64_t)row * (int64_t)kp0->u_ld + c_sub1);
                v1 = make_int4((int)uv1.x, (int)uv1.y, (int)uv1.z, (int)uv1.w);
            }
            if (kp0->u2) {
                u2_0 = *(const uint4*)(kp0->u2 + (int64_t)row * (int64_t)kp0->u2_ld + c_sub0);
                if constexpr (kSub == 2)
                    u2_1 = *(const uint4*)(kp0->u2 + (int64_t)row * (int64_t)kp0->u2_ld + c_sub1);
                if (kp0->reduce_u2) {
                    v0 = arn_fold2_bf16(v0, make_int4((int)u2_0.x, (int)u2_0.y, (int)u2_0.z, (int)u2_0.w));
                    if constexpr (kSub == 2)
                        v1 = arn_fold2_bf16(v1, make_int4((int)u2_1.x, (int)u2_1.y, (int)u2_1.z, (int)u2_1.w));
                }
            }
            if constexpr (FIXED_NS > 0) {
#pragma unroll
                for (int s = 0; s < FIXED_NS; ++s) {
                    s_pre0[s] = *(const uint4*)(srow0 + (int64_t)s * N_DIM + c_sub0);
                    if constexpr (kSub == 2)
                        s_pre1[s] = *(const uint4*)(srow0 + (int64_t)s * N_DIM + c_sub1);
                }
            }
        }

        arn_seq_take(kp0->seq_ctrs, kp0->nbw, s_seq, s_slot);
        const unsigned int sq = s_seq;
        const size_t parity   = (size_t)s_slot;
        const size_t stride16 = (size_t)kp0->slot_stride16;
        const size_t peer_off = (parity * (size_t)WS + (size_t)kp0->rank) * stride16;

        if (live) arn_push_peers2<WS, kSub>(s_ptab, peer_off, ki0, ki1, v0, v1);

        arn_handshake<WS>(s_ptab, kp0->my_flags, bk, kp0->rank, sq);
        if (it + 1u == n_iters) arn_link_landed(kp0->link_gate, gword, kp0->gate_ctr, nb, tid);

        const ArnWrRdKargs* const kp1 = arn_karg_reload<ArnWrRdKargs>();
        const size_t stride16_1 = (size_t)kp1->slot_stride16;
        const int4* const my_slot = kp1->my_base + parity * (size_t)WS * stride16_1;
        uint16_t* const srow = kp1->S + (int64_t)row * (int64_t)kp1->s_ld;

        float rd1[kSub][8], rd2[kSub][8];
        float ss1 = 0.0f, ss2 = 0.0f;
        if (live) {
#pragma unroll
            for (int sub = 0; sub < kSub; ++sub) {
                const uint32_t c0 = (sub == 0) ? c_sub0 : c_sub1;
                const uint32_t ki = (sub == 0) ? ki0 : ki1;
                const int4 vself  = (sub == 0) ? v0 : v1;
                const uint4 u2p   = (sub == 0) ? u2_0 : u2_1;
                const int4 u_sum  = arn_vsum_bf16_8<WS>(my_slot, stride16_1, vself, kp1->rank, (size_t)ki);
                float uv[8];
                arn_unpack_u4_bf16(u_sum, uv);
                if (kp1->u2 && !kp1->reduce_u2) arn_add_u2_bf16(uv, u2p);

                float a1[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
                float a2[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
                if constexpr (FIXED_NS > 0) {
#pragma unroll
                    for (int s = 0; s < FIXED_NS; ++s) {
                        uint16_t* const sp = srow + (int64_t)s * N_DIM + c0;
                        uint4 in;
                        if constexpr (kSub == 2) in = (sub == 0) ? s_pre0[s] : s_pre1[s];
                        else                     in = s_pre0[s];
                        const uint32_t sw[4] = { in.x, in.y, in.z, in.w };
                        const float gm = s_gamma[s], bt = s_beta[s], f1 = s_f1[s];
                        const float f2 = (PORTS == 2) ? s_f2[s] : 0.0f;
                        uint32_t o[4];
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float k0f = arn_rnd_bf16(arn_bf_f32((uint16_t)sw[q]) * gm);
                            const float k1f = arn_rnd_bf16(arn_bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                            const uint16_t h0 = arn_rne_bf16(k0f + uv[2 * q] * bt);
                            const uint16_t h1 = arn_rne_bf16(k1f + uv[2 * q + 1] * bt);
                            o[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                            const float sv0 = arn_bf_f32(h0), sv1 = arn_bf_f32(h1);
                            a1[2 * q]     += f1 * sv0;
                            a1[2 * q + 1] += f1 * sv1;
                            if constexpr (PORTS == 2) {
                                a2[2 * q]     += f2 * sv0;
                                a2[2 * q + 1] += f2 * sv1;
                            }
                        }
                        *(uint4*)sp = make_uint4(o[0], o[1], o[2], o[3]);
                    }
                } else {
                    for (int s = 0; s < kp1->ns; ++s) {
                        uint16_t* const sp = srow + (int64_t)s * N_DIM + c0;
                        const uint4 in = *(const uint4*)sp;
                        const uint32_t sw[4] = { in.x, in.y, in.z, in.w };
                        const float gm = s_gamma[s], bt = s_beta[s], f1 = s_f1[s];
                        const float f2 = (PORTS == 2) ? s_f2[s] : 0.0f;
                        uint32_t o[4];
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float k0f = arn_rnd_bf16(arn_bf_f32((uint16_t)sw[q]) * gm);
                            const float k1f = arn_rnd_bf16(arn_bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                            const uint16_t h0 = arn_rne_bf16(k0f + uv[2 * q] * bt);
                            const uint16_t h1 = arn_rne_bf16(k1f + uv[2 * q + 1] * bt);
                            o[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                            const float sv0 = arn_bf_f32(h0), sv1 = arn_bf_f32(h1);
                            a1[2 * q]     += f1 * sv0;
                            a1[2 * q + 1] += f1 * sv1;
                            if constexpr (PORTS == 2) {
                                a2[2 * q]     += f2 * sv0;
                                a2[2 * q + 1] += f2 * sv1;
                            }
                        }
                        *(uint4*)sp = make_uint4(o[0], o[1], o[2], o[3]);
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float rv1 = arn_rnd_bf16(a1[j]);
                    rd1[sub][j] = rv1;
                    ss1 = fmaf(rv1, rv1, ss1);
                    if constexpr (PORTS == 2) {
                        const float rv2 = arn_rnd_bf16(a2[j]);
                        rd2[sub][j] = rv2;
                        ss2 = fmaf(rv2, rv2, ss2);
                    }
                }
            }
        }

        ss1 = arn_wave_sum_f(ss1);
        if constexpr (PORTS == 2) ss2 = arn_wave_sum_f(ss2);
        if (lane == 0) {
            s_ss1[wave] = ss1;
            if constexpr (PORTS == 2) s_ss2[wave] = ss2;
        }
        lds_barrier();

        if (live) {
            const ArnWrRdKargs* const kp2 = arn_karg_reload<ArnWrRdKargs>();
            float t1 = 0.0f, t2 = 0.0f;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) {
                t1 += s_ss1[w];
                if constexpr (PORTS == 2) t2 += s_ss2[w];
            }
            const float rs1 = rsqrtf(t1 * (1.0f / (float)N_DIM) + kp2->eps);
            arn_emit_sub256_i8g<SUB>(rd1[0], rs1, kp2->w1_g, kp2->q8_1, kp2->s8_1, kp2->x_1, row, c_sub0,
                                     (uint32_t)(wave * kSub), lane, 0u, 0u,
                                     (int64_t)kp2->q1_ld, (int64_t)kp2->sc1_ld, (int64_t)kp2->x1_ld);
            if constexpr (kSub == 2) {
                arn_emit_sub256_i8g<SUB>(rd1[1], rs1, kp2->w1_g, kp2->q8_1, kp2->s8_1, kp2->x_1, row, c_sub1,
                                         (uint32_t)(wave * kSub + 1), lane, 0u, 0u,
                                         (int64_t)kp2->q1_ld, (int64_t)kp2->sc1_ld, (int64_t)kp2->x1_ld);
            }
            if constexpr (PORTS == 2) {
                const float rs2 = rsqrtf(t2 * (1.0f / (float)N_DIM) + kp2->eps);
                arn_emit_sub256_i8g<SUB>(rd2[0], rs2, kp2->w2_g, kp2->q8_2, kp2->s8_2, kp2->x_2, row, c_sub0,
                                         (uint32_t)(wave * kSub), lane, 0u, 0u,
                                         (int64_t)kp2->q2_ld, (int64_t)kp2->sc2_ld, (int64_t)kp2->x2_ld);
                if constexpr (kSub == 2) {
                    arn_emit_sub256_i8g<SUB>(rd2[1], rs2, kp2->w2_g, kp2->q8_2, kp2->s8_2, kp2->x_2, row, c_sub1,
                                             (uint32_t)(wave * kSub + 1), lane, 0u, 0u,
                                             (int64_t)kp2->q2_ld, (int64_t)kp2->sc2_ld, (int64_t)kp2->x2_ld);
                }
            }
        }
        if (it + 1u < n_iters) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================== 4. ar_nrank_wres_write_readout_rmsnorm */

template <int N_DIM, int WS, int FIXED_NS, class CH>
__global__ __launch_bounds__(arn_trunk_thr(N_DIM))
void ar_nrank_wres_write_readout_rmsnorm_kernel(
    const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ u2,
    const void* __restrict__ wl,
    const void* __restrict__ rl,
    uint16_t* __restrict__ S,
    const void* __restrict__ ro_l,
    const float* __restrict__ wo_g,
    uint16_t* __restrict__ y,
    uint32_t M, int ns, int64_t u_ld, int64_t u2_ld, int64_t s_ld, int64_t y_ld,
    int w_bf16, int64_t w_st, int r_bf16, int64_t r_st, float mf,
    int ro_bf16, int64_t ro_st, float eps, int reduce_u2,
    const NemoArNrankPeerTab* __restrict__ ptab,
    const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs,
    size_t slot_stride16, unsigned int nbw, int rank,
    long long* link_gate, unsigned int* gate_ctr) {
    static_assert(N_DIM == 3072 || N_DIM == 5632, "N_DIM must be 3072 or 5632");
    constexpr int      kSub   = arn_sub_per_wave(N_DIM);
    constexpr int      kWaves = arn_trunk_waves(N_DIM);
    constexpr uint32_t kWpr   = arn_trunk_wpr(N_DIM);

    if constexpr (CH::on) ARN_CHAIN_PREWAIT_FLUSH();

    __shared__ NemoArNrankPeerTab s_ptab;
    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_beta[kMaxStreams], s_gamma[kMaxStreams], s_fo[kMaxStreams];
    __shared__ float s_ss[kWaves];

    const uint32_t bk   = blockIdx.x;
    const uint32_t nb   = gridDim.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);

    arn_link_wake_ptr<WS>(ptab);
    arn_ptab_preload<WS>(ptab, s_ptab, tid);
    if (tid < (uint32_t)ns) {
        s_beta[tid]  = arn_rnd_bf16(2.0f * arn_sigm_f32(arn_coef_f32(wl, w_bf16, w_st, (int)tid)));
        const float fg = mf * arn_sigm_f32(-arn_coef_f32(rl, r_bf16, r_st, (int)tid));
        s_gamma[tid] = arn_rnd_bf16(1.0f - fg);
        s_fo[tid]    = arn_rnd_bf16(arn_sigm_f32(arn_coef_f32(ro_l, ro_bf16, ro_st, (int)tid)));
    }
    if constexpr (CH::on) r4d_chain_wait_vec();
    lds_barrier();
    const long long gword = arn_link_word(link_gate, tid);

    const uint32_t n_iters = (M + nb - 1u) / nb;
    const uint32_t c_sub0  = (uint32_t)wave * (uint32_t)(256 * kSub) + (uint32_t)lane * 8u;
    const uint32_t c_sub1  = c_sub0 + 256u;
    const uint32_t ki0     = bk * kWpr + (uint32_t)wave * (uint32_t)(32 * kSub) + (uint32_t)lane;
    const uint32_t ki1     = ki0 + 32u;

    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t row  = bk + it * nb;
        const bool     live = (row < M);
        uint16_t* const srow = S + (int64_t)row * s_ld;

        int4 v0 = make_int4(0, 0, 0, 0), v1 = make_int4(0, 0, 0, 0);
        uint4 u2_0 = make_uint4(0u, 0u, 0u, 0u), u2_1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 s_pre0[FIXED_NS > 0 ? FIXED_NS : 3];
        uint4 s_pre1[(FIXED_NS > 0 && kSub == 2) ? FIXED_NS : 1];
#pragma unroll
        for (int s = 0; s < (FIXED_NS > 0 ? FIXED_NS : 3); ++s)
            s_pre0[s] = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (FIXED_NS > 0 && kSub == 2) {
#pragma unroll
            for (int s = 0; s < FIXED_NS; ++s) s_pre1[s] = make_uint4(0u, 0u, 0u, 0u);
        }

        if (live) {
            const uint4 uv0 = *(const uint4*)(u + (int64_t)row * u_ld + c_sub0);
            v0 = make_int4((int)uv0.x, (int)uv0.y, (int)uv0.z, (int)uv0.w);
            if constexpr (kSub == 2) {
                const uint4 uv1 = *(const uint4*)(u + (int64_t)row * u_ld + c_sub1);
                v1 = make_int4((int)uv1.x, (int)uv1.y, (int)uv1.z, (int)uv1.w);
            }
            if (u2) {
                u2_0 = *(const uint4*)(u2 + (int64_t)row * u2_ld + c_sub0);
                if constexpr (kSub == 2)
                    u2_1 = *(const uint4*)(u2 + (int64_t)row * u2_ld + c_sub1);
                if (reduce_u2) {
                    v0 = arn_fold2_bf16(v0, make_int4((int)u2_0.x, (int)u2_0.y, (int)u2_0.z, (int)u2_0.w));
                    if constexpr (kSub == 2)
                        v1 = arn_fold2_bf16(v1, make_int4((int)u2_1.x, (int)u2_1.y, (int)u2_1.z, (int)u2_1.w));
                }
            }
#pragma unroll
            for (int s = 0; s < (FIXED_NS > 0 ? FIXED_NS : 3); ++s) {
                if (FIXED_NS > 0 || s < ns)
                    s_pre0[s] = *(const uint4*)(srow + (int64_t)s * N_DIM + c_sub0);
            }
            if constexpr (FIXED_NS > 0 && kSub == 2) {
#pragma unroll
                for (int s = 0; s < FIXED_NS; ++s)
                    s_pre1[s] = *(const uint4*)(srow + (int64_t)s * N_DIM + c_sub1);
            }
        }

        arn_seq_take(seq_ctrs, nbw, s_seq, s_slot);
        const unsigned int sq = s_seq;
        const size_t parity   = (size_t)s_slot;
        const size_t peer_off = (parity * (size_t)WS + (size_t)rank) * slot_stride16;
        const int4* const my_slot = my_base + parity * (size_t)WS * slot_stride16;

        if (live) arn_push_peers2<WS, kSub>(s_ptab, peer_off, ki0, ki1, v0, v1);

        arn_handshake<WS>(s_ptab, my_flags, bk, rank, sq);
        if (it + 1u == n_iters) arn_link_landed(link_gate, gword, gate_ctr, nb, tid);

        float rd[kSub][8];
        float ss = 0.0f;
        if (live) {
#pragma unroll
            for (int sub = 0; sub < kSub; ++sub) {
                const uint32_t c0 = (sub == 0) ? c_sub0 : c_sub1;
                const uint32_t ki = (sub == 0) ? ki0 : ki1;
                const int4 vself  = (sub == 0) ? v0 : v1;
                const uint4 u2p   = (sub == 0) ? u2_0 : u2_1;
                const int4 u_sum  = arn_vsum_bf16_8<WS>(my_slot, slot_stride16, vself, rank, (size_t)ki);
                float uv[8];
                arn_unpack_u4_bf16(u_sum, uv);
                if (u2 && !reduce_u2) arn_add_u2_bf16(uv, u2p);

                float a1[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
                if constexpr (FIXED_NS > 0) {
#pragma unroll
                    for (int s = 0; s < FIXED_NS; ++s) {
                        uint16_t* const sp = srow + (int64_t)s * N_DIM + c0;
                        uint4 in;
                        if constexpr (kSub == 2) in = (sub == 0) ? s_pre0[s] : s_pre1[s];
                        else                     in = s_pre0[s];
                        const uint32_t sw[4] = { in.x, in.y, in.z, in.w };
                        const float gm = s_gamma[s], bt = s_beta[s], fo = s_fo[s];
                        uint32_t o[4];
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float k0f = arn_rnd_bf16(arn_bf_f32((uint16_t)sw[q]) * gm);
                            const float k1f = arn_rnd_bf16(arn_bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                            const uint16_t h0 = arn_rne_bf16(k0f + uv[2 * q] * bt);
                            const uint16_t h1 = arn_rne_bf16(k1f + uv[2 * q + 1] * bt);
                            o[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                            a1[2 * q]     += fo * arn_bf_f32(h0);
                            a1[2 * q + 1] += fo * arn_bf_f32(h1);
                        }
                        *(uint4*)sp = make_uint4(o[0], o[1], o[2], o[3]);
                    }
                } else {
                    for (int s = 0; s < ns; ++s) {
                        uint16_t* const sp = srow + (int64_t)s * N_DIM + c0;
                        const uint4 in = (sub == 0 && s < 3) ? s_pre0[s] : *(const uint4*)sp;
                        const uint32_t sw[4] = { in.x, in.y, in.z, in.w };
                        const float gm = s_gamma[s], bt = s_beta[s], fo = s_fo[s];
                        uint32_t o[4];
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float k0f = arn_rnd_bf16(arn_bf_f32((uint16_t)sw[q]) * gm);
                            const float k1f = arn_rnd_bf16(arn_bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                            const uint16_t h0 = arn_rne_bf16(k0f + uv[2 * q] * bt);
                            const uint16_t h1 = arn_rne_bf16(k1f + uv[2 * q + 1] * bt);
                            o[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                            a1[2 * q]     += fo * arn_bf_f32(h0);
                            a1[2 * q + 1] += fo * arn_bf_f32(h1);
                        }
                        *(uint4*)sp = make_uint4(o[0], o[1], o[2], o[3]);
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float rv = arn_rnd_bf16(a1[j]);
                    rd[sub][j] = rv;
                    ss = fmaf(rv, rv, ss);
                }
            }
        }

        ss = arn_wave_sum_f(ss);
        if (lane == 0) s_ss[wave] = ss;
        lds_barrier();

        if (live) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) tot += s_ss[w];
            const float rs = rsqrtf(tot * (1.0f / (float)N_DIM) + eps);
#pragma unroll
            for (int sub = 0; sub < kSub; ++sub) {
                const uint32_t c0 = (sub == 0) ? c_sub0 : c_sub1;
                const float4 g0 = *(const float4*)(wo_g + c0);
                const float4 g1 = *(const float4*)(wo_g + c0 + 4u);
                const float gw[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
                uint16_t ob[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) ob[j] = arn_rne_bf16((rd[sub][j] * rs) * gw[j]);
                *(uint4*)(y + (int64_t)row * y_ld + c0) = make_uint4(
                    (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                    (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
                    (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
                    (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
            }
        }
        if (it + 1u < n_iters) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* ========================================== 5. ar_nrank_moe_gather_rmsnorm_had_quant_i8g */

template <int N_LAT, int WS, uint32_t RPB, int SUB, class CH>
__global__ __launch_bounds__(RPB * (uint32_t)(N_LAT >> 3))
void ar_nrank_moe_gather_rmsnorm_had_quant_i8g_kernel(
    const uint16_t* __restrict__ edn,
    const float*    __restrict__ ew,
    const int32_t*  __restrict__ sorted,
    const float*    __restrict__ gain,
    int8_t*         __restrict__ q8,
    float*          __restrict__ s8,
    uint16_t*       __restrict__ xo,
    uint32_t M, uint32_t top_k, float eps,
    int64_t edn_ld, int64_t ew_ld, int64_t q_ld, int64_t sc_ld, int64_t xo_ld,
    const NemoArNrankPeerTab* __restrict__ ptab,
    const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs,
    long long* __restrict__ link_gate,
    unsigned int* __restrict__ gate_ctr,
    size_t slot_stride16, unsigned int nbw, int rank) {
    static_assert(N_LAT == 768 || N_LAT == 1536, "N_LAT must be 768 or 1536");
    constexpr uint32_t kLWpr     = (uint32_t)(N_LAT >> 3); /* 96 or 192 */
    constexpr int      kSubWaves = N_LAT / 256;            /* 3 or 6 */

    if constexpr (CH::on) ARN_CHAIN_PREWAIT_FLUSH();

    constexpr uint32_t NT = RPB * kLWpr;
    __shared__ NemoArNrankPeerTab s_ptab;
    __shared__ unsigned int s_seq, s_slot_p2p;
    __shared__ long long s_gword;
    __shared__ int32_t s_slot[RPB][kLatMaxTopK];
    __shared__ float   s_wt[RPB][kLatMaxTopK];
    __shared__ float   s_ss[RPB][kSubWaves];

    const uint32_t bk   = blockIdx.x;
    const uint32_t nb   = gridDim.x;
    const uint32_t tid  = threadIdx.x;
    arn_link_wake_const_ptr<WS>(ptab);
    arn_ptab_preload<WS>(ptab, s_ptab, tid);
    if constexpr (CH::on) r4d_chain_wait_vec();
    lds_barrier();
    if (tid == 0u) s_gword = arn_link_word(link_gate, 0u);
    const uint32_t row0 = bk * RPB;
    const uint32_t nrow = (row0 < M) ? ((M - row0 < RPB) ? (M - row0) : RPB) : 0u;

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

    const uint32_t lr      = tid / kLWpr;
    const uint32_t q       = tid - lr * kLWpr;
    const uint32_t subwave = q >> 5;
    const int      lane    = (int)(tid & 31u);
    const bool     live    = (lr < nrow);
    const uint32_t row     = row0 + (live ? lr : 0u);
    const uint32_t qq      = live ? q : 0u;

    int4 v = make_int4(0, 0, 0, 0);
    if (live) {
        float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t sl = s_slot[lr][k];
            if (sl >= 0) {
                const float wt = s_wt[lr][k];
                const uint4 ev = *(const uint4*)(edn + (int64_t)sl * edn_ld + 8u * qq);
                acc[0] = fmaf(arn_bf_f32((uint16_t)ev.x),         wt, acc[0]);
                acc[1] = fmaf(arn_bf_f32((uint16_t)(ev.x >> 16)), wt, acc[1]);
                acc[2] = fmaf(arn_bf_f32((uint16_t)ev.y),         wt, acc[2]);
                acc[3] = fmaf(arn_bf_f32((uint16_t)(ev.y >> 16)), wt, acc[3]);
                acc[4] = fmaf(arn_bf_f32((uint16_t)ev.z),         wt, acc[4]);
                acc[5] = fmaf(arn_bf_f32((uint16_t)(ev.z >> 16)), wt, acc[5]);
                acc[6] = fmaf(arn_bf_f32((uint16_t)ev.w),         wt, acc[6]);
                acc[7] = fmaf(arn_bf_f32((uint16_t)(ev.w >> 16)), wt, acc[7]);
            }
        }
        v = make_int4(
            (int)((uint32_t)arn_rne_bf16(acc[0]) | ((uint32_t)arn_rne_bf16(acc[1]) << 16)),
            (int)((uint32_t)arn_rne_bf16(acc[2]) | ((uint32_t)arn_rne_bf16(acc[3]) << 16)),
            (int)((uint32_t)arn_rne_bf16(acc[4]) | ((uint32_t)arn_rne_bf16(acc[5]) << 16)),
            (int)((uint32_t)arn_rne_bf16(acc[6]) | ((uint32_t)arn_rne_bf16(acc[7]) << 16)));
    }

    arn_seq_take(seq_ctrs, nbw, s_seq, s_slot_p2p);
    const unsigned int sq = s_seq;
    const size_t parity   = (size_t)s_slot_p2p;
    const size_t peer_off = (parity * (size_t)WS + (size_t)rank) * slot_stride16;
    const int4* const my_slot = my_base + parity * (size_t)WS * slot_stride16;
    const size_t ki       = (size_t)row * (size_t)kLWpr + (size_t)qq;

    if (live) arn_push_peers1<WS>(s_ptab, peer_off, ki, v);

    arn_handshake<WS>(s_ptab, my_flags, bk, rank, sq);
    arn_link_landed(link_gate, (tid == 0u) ? s_gword : 0LL, gate_ctr, nb, tid);

    float rd[8];
    float ss = 0.0f;
    if (live) {
        const int4 u_sum = arn_vsum_bf16_8<WS>(my_slot, slot_stride16, v, rank, ki);
        arn_unpack_u4_bf16(u_sum, rd);
#pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(rd[j], rd[j], ss);
    }
    ss = arn_wave_sum_f(ss);
    if (live && lane == 0) s_ss[lr][subwave] = ss;
    lds_barrier();

    if (live) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < kSubWaves; ++w) tot += s_ss[lr][w];
        const float rs = rsqrtf(tot * (1.0f / (float)N_LAT) + eps);
        arn_emit_sub256_i8g<SUB>(rd, rs, gain, q8, s8, xo, row, 8u * qq, subwave, lane,
                                 0u, 0u, q_ld, sc_ld, xo_ld);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* =============================== 6. ar_nrank_wres_write_read_moe_gather_i8g (3840|7168 elems) */

struct ArnPackKargs {
    const uint16_t* u;
    const void*     wl;
    const void*     rl;
    uint16_t*       S;
    const void*     r1_l;
    const float*    w1_g;
    int8_t*         q8_1;
    float*          s8_1;
    uint16_t*       x_1;
    const uint16_t* edn;
    const float*    ew;
    const int32_t*  sorted;
    const float*    w_lnorm;
    int8_t*         ln_q8;
    float*          ln_s8;
    const NemoArNrankPeerTab* ptab;
    const int4*     my_base;
    unsigned int*   my_flags;
    unsigned int*   seq_ctrs;
    long long*      link_gate;
    unsigned int*   gate_ctr;
    uint32_t        M, top_k;
    int             ns;
    uint32_t        u_ld, s_ld, q1_ld, sc1_ld, x1_ld;
    uint32_t        edn_ld, ew_ld, lnq_ld, lns_ld;
    int             w_bf16, r_bf16, r1_bf16;
    uint32_t        w_st, r_st, r1_st;
    float           mf, eps, lat_eps;
    uint32_t        slot_stride16;
    unsigned int    nbw;
    int             rank;
};
static_assert(sizeof(ArnPackKargs) == 264 && (sizeof(ArnPackKargs) % 8) == 0,
              "ArnPackKargs tail padding must be explicit");
static_assert(sizeof(ArnPackKargs) < 992, "ArnPackKargs exceeds RAD_CHAIN_KARG_OFF");

template <int N_DIM, int N_LAT, int WS, int SUB1, int SUB_LAT, int FIXED_NS, class CH>
__global__ __launch_bounds__(arn_pack_thr(N_DIM))
void ar_nrank_wres_write_read_moe_gather_i8g_kernel(ArnPackKargs a0) {
    static_assert((N_DIM == 3072 && N_LAT == 768) || (N_DIM == 5632 && N_LAT == 1536),
                  "Supported pack pairs: (3072,768) or (5632,1536)");
    constexpr int      kSub     = arn_sub_per_wave(N_DIM);
    constexpr int      kTrWaves = arn_trunk_waves(N_DIM);  /* 12 or 11 */
    constexpr uint32_t kPThr    = arn_pack_thr(N_DIM);     /* 480 or 448 */
    constexpr uint32_t kWprTot  = (uint32_t)((N_DIM + N_LAT) >> 3); /* 480 or 896 */

    if constexpr (CH::on) ARN_CHAIN_PREWAIT_FLUSH();

    __shared__ NemoArNrankPeerTab s_ptab;
    __shared__ unsigned int s_seq, s_slot_p2p;
    __shared__ float   s_beta[kMaxStreams], s_gamma[kMaxStreams], s_f1[kMaxStreams];
    __shared__ int32_t s_slot[kLatMaxTopK];
    __shared__ float   s_wt[kLatMaxTopK];
    __shared__ float   s_ss1[kTrWaves];
    __shared__ float   s_ss_lat[3];

    const uint32_t bk      = blockIdx.x;
    const uint32_t nb      = gridDim.x;
    const uint32_t tid     = threadIdx.x;
    const int      wave    = (int)(tid >> 5);
    const int      lane    = (int)(tid & 31u);
    const bool     is_tr   = (wave < kTrWaves);
    const int      lw      = is_tr ? wave : (wave - kTrWaves);
    const uint32_t c_sub0  = (uint32_t)lw * (uint32_t)(256 * kSub) + (uint32_t)lane * 8u;
    const uint32_t c_sub1  = c_sub0 + 256u;
    const uint32_t ki0     = bk * kWprTot + (uint32_t)wave * (uint32_t)(32 * kSub) + (uint32_t)lane;
    const uint32_t ki1     = ki0 + 32u;

    arn_link_wake_ptr<WS>(a0.ptab);
    arn_ptab_preload<WS>(a0.ptab, s_ptab, tid);
    if (tid < (uint32_t)a0.ns) {
        s_beta[tid]  = arn_rnd_bf16(2.0f * arn_sigm_f32(arn_coef_f32(a0.wl, a0.w_bf16, (int64_t)a0.w_st, (int)tid)));
        const float fg = a0.mf * arn_sigm_f32(-arn_coef_f32(a0.rl, a0.r_bf16, (int64_t)a0.r_st, (int)tid));
        s_gamma[tid] = arn_rnd_bf16(1.0f - fg);
        s_f1[tid]    = arn_rnd_bf16(arn_sigm_f32(arn_coef_f32(a0.r1_l, a0.r1_bf16, (int64_t)a0.r1_st, (int)tid)));
    }
    if constexpr (CH::on) r4d_chain_wait_vec();
    lds_barrier();
    const long long gword  = arn_link_word(a0.link_gate, tid);

    const uint32_t n_iters = (a0.M + nb - 1u) / nb;

    for (uint32_t it = 0u; it < n_iters; ++it) {
        const ArnPackKargs* const kp0 = arn_karg_reload<ArnPackKargs>();
        const uint32_t row  = bk + it * nb;
        const bool     live = (row < kp0->M);
        const uint32_t top_k = kp0->top_k;
        const uint32_t total_slots = kp0->M * top_k;
        uint16_t* const srow0 = kp0->S + (int64_t)row * (int64_t)kp0->s_ld;

        if (tid < top_k) {
            s_slot[tid] = -1;
            s_wt[tid]   = 0.0f;
        }
        uint4 s_pre0[FIXED_NS > 0 ? FIXED_NS : 1];
        uint4 s_pre1[(FIXED_NS > 0 && kSub == 2) ? FIXED_NS : 1];
        if constexpr (FIXED_NS > 0) {
#pragma unroll
            for (int s = 0; s < FIXED_NS; ++s) {
                s_pre0[s] = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (kSub == 2) s_pre1[s] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        int4 v0 = make_int4(0, 0, 0, 0), v1 = make_int4(0, 0, 0, 0);

        if (live && is_tr) {
            const uint4 uv0 = *(const uint4*)(kp0->u + (int64_t)row * (int64_t)kp0->u_ld + c_sub0);
            v0 = make_int4((int)uv0.x, (int)uv0.y, (int)uv0.z, (int)uv0.w);
            if constexpr (kSub == 2) {
                const uint4 uv1 = *(const uint4*)(kp0->u + (int64_t)row * (int64_t)kp0->u_ld + c_sub1);
                v1 = make_int4((int)uv1.x, (int)uv1.y, (int)uv1.z, (int)uv1.w);
            }
            if constexpr (FIXED_NS > 0) {
#pragma unroll
                for (int s = 0; s < FIXED_NS; ++s) {
                    s_pre0[s] = *(const uint4*)(srow0 + (int64_t)s * N_DIM + c_sub0);
                    if constexpr (kSub == 2)
                        s_pre1[s] = *(const uint4*)(srow0 + (int64_t)s * N_DIM + c_sub1);
                }
            }
        }
        /* Reserve seq/slot early (also synchronizes s_slot/s_wt init) so trunk waves push u[5632]
         * in parallel while latent waves gather edn[1536] before arn_handshake. */
        arn_seq_take(kp0->seq_ctrs, kp0->nbw, s_seq, s_slot_p2p);
        const unsigned int sq = s_seq;
        const size_t parity   = (size_t)s_slot_p2p;
        const size_t stride16 = (size_t)kp0->slot_stride16;
        const size_t peer_off = (parity * (size_t)WS + (size_t)kp0->rank) * stride16;

        if (live) {
            const uint32_t tk_lo = row * top_k;
            const uint32_t tk_hi = tk_lo + top_k;
            for (uint32_t s = tid; s < total_slots; s += kPThr) {
                const int32_t tk = kp0->sorted[s];
                if (tk >= (int32_t)tk_lo && tk < (int32_t)tk_hi) {
                    const uint32_t k = (uint32_t)tk - tk_lo;
                    s_slot[k] = (int32_t)s;
                    s_wt[k]   = kp0->ew[(int64_t)row * (int64_t)kp0->ew_ld + (int64_t)k];
                }
            }
        }
        lds_barrier();

        if (live) {
            if (is_tr) {
                arn_push_peers2<WS, kSub>(s_ptab, peer_off, ki0, ki1, v0, v1);
            } else {
#pragma unroll
                for (int sub = 0; sub < kSub; ++sub) {
                    const uint32_t c0 = (sub == 0) ? c_sub0 : c_sub1;
                    float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
                    for (uint32_t k = 0u; k < top_k; ++k) {
                        const int32_t sl = s_slot[k];
                        if (sl >= 0) {
                            const float wt = s_wt[k];
                            const uint4 ev = *(const uint4*)(kp0->edn + (int64_t)sl * (int64_t)kp0->edn_ld + c0);
                            acc[0] = fmaf(arn_bf_f32((uint16_t)ev.x),         wt, acc[0]);
                            acc[1] = fmaf(arn_bf_f32((uint16_t)(ev.x >> 16)), wt, acc[1]);
                            acc[2] = fmaf(arn_bf_f32((uint16_t)ev.y),         wt, acc[2]);
                            acc[3] = fmaf(arn_bf_f32((uint16_t)(ev.y >> 16)), wt, acc[3]);
                            acc[4] = fmaf(arn_bf_f32((uint16_t)ev.z),         wt, acc[4]);
                            acc[5] = fmaf(arn_bf_f32((uint16_t)(ev.z >> 16)), wt, acc[5]);
                            acc[6] = fmaf(arn_bf_f32((uint16_t)ev.w),         wt, acc[6]);
                            acc[7] = fmaf(arn_bf_f32((uint16_t)(ev.w >> 16)), wt, acc[7]);
                        }
                    }
                    const int4 pk = make_int4(
                        (int)((uint32_t)arn_rne_bf16(acc[0]) | ((uint32_t)arn_rne_bf16(acc[1]) << 16)),
                        (int)((uint32_t)arn_rne_bf16(acc[2]) | ((uint32_t)arn_rne_bf16(acc[3]) << 16)),
                        (int)((uint32_t)arn_rne_bf16(acc[4]) | ((uint32_t)arn_rne_bf16(acc[5]) << 16)),
                        (int)((uint32_t)arn_rne_bf16(acc[6]) | ((uint32_t)arn_rne_bf16(acc[7]) << 16)));
                    if (sub == 0) v0 = pk;
                    else          v1 = pk;
                }
                arn_push_peers2<WS, kSub>(s_ptab, peer_off, ki0, ki1, v0, v1);
            }
        }

        const ArnPackKargs* const kp1 = arn_karg_reload<ArnPackKargs>();
        arn_handshake<WS>(s_ptab, kp1->my_flags, bk, kp1->rank, sq);
        if (it + 1u == n_iters) arn_link_landed(kp1->link_gate, gword, kp1->gate_ctr, nb, tid);

        const ArnPackKargs* const kp2 = arn_karg_reload<ArnPackKargs>();
        const size_t stride16_2 = (size_t)kp2->slot_stride16;
        const int4* const my_slot = kp2->my_base + parity * (size_t)WS * stride16_2;
        uint16_t* const srow = kp2->S + (int64_t)row * (int64_t)kp2->s_ld;

        float rd[kSub][8];
        float ss = 0.0f;
        if (live) {
#pragma unroll
            for (int sub = 0; sub < kSub; ++sub) {
                const uint32_t c0 = (sub == 0) ? c_sub0 : c_sub1;
                const uint32_t ki = (sub == 0) ? ki0 : ki1;
                const int4 vself  = (sub == 0) ? v0 : v1;
                const int4 sum    = arn_vsum_bf16_8<WS>(my_slot, stride16_2, vself, kp2->rank, (size_t)ki);
                float uv[8];
                arn_unpack_u4_bf16(sum, uv);
                if (is_tr) {
                    float a1[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
                    if constexpr (FIXED_NS > 0) {
#pragma unroll
                        for (int s = 0; s < FIXED_NS; ++s) {
                            uint16_t* const sp = srow + (int64_t)s * N_DIM + c0;
                            uint4 in;
                            if constexpr (kSub == 2) in = (sub == 0) ? s_pre0[s] : s_pre1[s];
                            else                     in = s_pre0[s];
                            const uint32_t sw[4] = { in.x, in.y, in.z, in.w };
                            const float gm = s_gamma[s], bt = s_beta[s], f1 = s_f1[s];
                            uint32_t o[4];
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float k0f = arn_rnd_bf16(arn_bf_f32((uint16_t)sw[q]) * gm);
                                const float k1f = arn_rnd_bf16(arn_bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                                const uint16_t h0 = arn_rne_bf16(k0f + uv[2 * q] * bt);
                                const uint16_t h1 = arn_rne_bf16(k1f + uv[2 * q + 1] * bt);
                                o[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                                a1[2 * q]     += f1 * arn_bf_f32(h0);
                                a1[2 * q + 1] += f1 * arn_bf_f32(h1);
                            }
                            *(uint4*)sp = make_uint4(o[0], o[1], o[2], o[3]);
                        }
                    } else {
                        for (int s = 0; s < kp2->ns; ++s) {
                            uint16_t* const sp = srow + (int64_t)s * N_DIM + c0;
                            const uint4 in = *(const uint4*)sp;
                            const uint32_t sw[4] = { in.x, in.y, in.z, in.w };
                            const float gm = s_gamma[s], bt = s_beta[s], f1 = s_f1[s];
                            uint32_t o[4];
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float k0f = arn_rnd_bf16(arn_bf_f32((uint16_t)sw[q]) * gm);
                                const float k1f = arn_rnd_bf16(arn_bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                                const uint16_t h0 = arn_rne_bf16(k0f + uv[2 * q] * bt);
                                const uint16_t h1 = arn_rne_bf16(k1f + uv[2 * q + 1] * bt);
                                o[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                                a1[2 * q]     += f1 * arn_bf_f32(h0);
                                a1[2 * q + 1] += f1 * arn_bf_f32(h1);
                            }
                            *(uint4*)sp = make_uint4(o[0], o[1], o[2], o[3]);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float rv = arn_rnd_bf16(a1[j]);
                        rd[sub][j] = rv;
                        ss = fmaf(rv, rv, ss);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        rd[sub][j] = uv[j];
                        ss = fmaf(uv[j], uv[j], ss);
                    }
                }
            }
        }
        ss = arn_wave_sum_f(ss);
        if (lane == 0) {
            if (is_tr) s_ss1[lw]    = ss;
            else       s_ss_lat[lw] = ss;
        }
        lds_barrier();

        if (live) {
            const ArnPackKargs* const kp3 = arn_karg_reload<ArnPackKargs>();
            if (is_tr) {
                float t1 = 0.0f;
#pragma unroll
                for (int w = 0; w < kTrWaves; ++w) t1 += s_ss1[w];
                const float rs1 = rsqrtf(t1 * (1.0f / (float)N_DIM) + kp3->eps);
                arn_emit_sub256_i8g<SUB1>(rd[0], rs1, kp3->w1_g, kp3->q8_1, kp3->s8_1, kp3->x_1, row, c_sub0,
                                          (uint32_t)(lw * kSub), lane, 0u, 0u,
                                          (int64_t)kp3->q1_ld, (int64_t)kp3->sc1_ld, (int64_t)kp3->x1_ld);
                if constexpr (kSub == 2) {
                    arn_emit_sub256_i8g<SUB1>(rd[1], rs1, kp3->w1_g, kp3->q8_1, kp3->s8_1, kp3->x_1, row, c_sub1,
                                              (uint32_t)(lw * kSub + 1), lane, 0u, 0u,
                                              (int64_t)kp3->q1_ld, (int64_t)kp3->sc1_ld, (int64_t)kp3->x1_ld);
                }
            } else {
                const float tl = s_ss_lat[0] + s_ss_lat[1] + s_ss_lat[2];
                const float rsl = rsqrtf(tl * (1.0f / (float)N_LAT) + kp3->lat_eps);
                arn_emit_sub256_i8g<SUB_LAT>(rd[0], rsl, kp3->w_lnorm, kp3->ln_q8, kp3->ln_s8, nullptr, row, c_sub0,
                                             (uint32_t)(lw * kSub), lane, 0u, 0u,
                                             (int64_t)kp3->lnq_ld, (int64_t)kp3->lns_ld, 0);
                if constexpr (kSub == 2) {
                    arn_emit_sub256_i8g<SUB_LAT>(rd[1], rsl, kp3->w_lnorm, kp3->ln_q8, kp3->ln_s8, nullptr, row, c_sub1,
                                                 (uint32_t)(lw * kSub + 1), lane, 0u, 0u,
                                                 (int64_t)kp3->lnq_ld, (int64_t)kp3->lns_ld, 0);
                }
            }
        }
        if (it + 1u < n_iters) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* ============================================ 7 & 8. SDSA TP4/TP8 row-transpose exchanges */

__device__ __forceinline__ void arn_row_slice_dev(uint32_t M, int world, int r,
                                                  uint32_t& r0, uint32_t& rn) {
    const uint32_t base = M / (uint32_t)world;
    const uint32_t rem  = M - base * (uint32_t)world;
    r0 = (uint32_t)r * base + ((uint32_t)r < rem ? (uint32_t)r : rem);
    rn = base + ((uint32_t)r < rem ? 1u : 0u);
}

template <int WS, class CH>
__global__ __launch_bounds__(kLoopThr)
void sdsa_tp_nrank_q_exchange_kernel(
    const uint16_t* __restrict__ q_in,
    uint16_t*       __restrict__ q_sh,
    uint32_t M, uint32_t local_q, uint32_t max_rn_chunk,
    int64_t qin_ld, int64_t qsh_ld,
    const NemoArNrankPeerTab* __restrict__ ptab,
    const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs,
    size_t slot_stride16, unsigned int nbw, int rank) {
    if constexpr (CH::on) ARN_CHAIN_PREWAIT_FLUSH();

    __shared__ NemoArNrankPeerTab s_ptab;
    __shared__ unsigned int s_seq, s_slot;
    const uint32_t bk  = blockIdx.x;
    const uint32_t nb  = gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wpr = local_q >> 3;

    arn_link_wake_ptr<WS>(ptab);
    arn_ptab_preload<WS>(ptab, s_ptab, tid);
    if constexpr (CH::on) r4d_chain_wait_vec();
    lds_barrier();

    uint32_t my_r0 = 0u, my_rn = 0u;
    arn_row_slice_dev(M, WS, rank, my_r0, my_rn);
    const uint32_t max_rn = (M + (uint32_t)WS - 1u) / (uint32_t)WS;
    const uint32_t n_chunks = (max_rn + max_rn_chunk - 1u) / max_rn_chunk;

    const int64_t my_col_off = (int64_t)rank * (int64_t)local_q;
    const uint32_t loc_beg = (uint32_t)(((uint64_t)bk * my_rn) / nb);
    const uint32_t loc_end = (uint32_t)(((uint64_t)(bk + 1u) * my_rn) / nb);
    for (uint32_t r = loc_beg; r < loc_end; ++r) {
        const int4* const src = (const int4*)(q_in + (int64_t)(my_r0 + r) * qin_ld);
        int4*       const dst = (int4*)(q_sh + (int64_t)r * qsh_ld + my_col_off);
        for (uint32_t w = tid; w < wpr; w += kLoopThr) dst[w] = src[w];
    }

    for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
        const uint32_t c_off = ci * max_rn_chunk;
        arn_seq_take(seq_ctrs, nbw, s_seq, s_slot);
        const unsigned int sq = s_seq;
        const size_t parity   = (size_t)s_slot;
        const size_t peer_off = (parity * (size_t)WS + (size_t)rank) * slot_stride16;
        const int4* const my_slot = my_base + parity * (size_t)WS * slot_stride16;

#pragma unroll 1
        for (int p = 0; p < WS - 1; ++p) {
            const int dst_r = s_ptab.rank[p];
            uint32_t d_r0 = 0u, d_rn = 0u;
            arn_row_slice_dev(M, WS, dst_r, d_r0, d_rn);
            const uint32_t crn = (c_off < d_rn) ? min(max_rn_chunk, d_rn - c_off) : 0u;
            const uint32_t rb  = (uint32_t)(((uint64_t)bk * crn) / nb);
            const uint32_t re  = (uint32_t)(((uint64_t)(bk + 1u) * crn) / nb);
            int4* const dst_buf = s_ptab.scratch[p] + peer_off;
            for (uint32_t r = rb; r < re; ++r) {
                const int4* const src = (const int4*)(q_in + (int64_t)(d_r0 + c_off + r) * qin_ld);
                int4*       const dst = dst_buf + (size_t)r * (size_t)wpr;
                for (uint32_t w = tid; w < wpr; w += kLoopThr) dst[w] = src[w];
            }
        }

        arn_handshake<WS>(s_ptab, my_flags, bk, rank, sq);

        const uint32_t my_crn = (c_off < my_rn) ? min(max_rn_chunk, my_rn - c_off) : 0u;
        const uint32_t rrb    = (uint32_t)(((uint64_t)bk * my_crn) / nb);
        const uint32_t rre    = (uint32_t)(((uint64_t)(bk + 1u) * my_crn) / nb);
#pragma unroll 1
        for (int p = 0; p < WS - 1; ++p) {
            const int src_r = s_ptab.rank[p];
            const int64_t src_col_off = (int64_t)src_r * (int64_t)local_q;
            const int4* const src_buf = my_slot + (size_t)src_r * slot_stride16;
            for (uint32_t r = rrb; r < rre; ++r) {
                const int4* const src = src_buf + (size_t)r * (size_t)wpr;
                int4*       const dst = (int4*)(q_sh + (int64_t)(c_off + r) * qsh_ld + src_col_off);
                for (uint32_t w = tid; w < wpr; w += kLoopThr) dst[w] = src[w];
            }
        }
        if (ci + 1u < n_chunks) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

template <int WS, class CH>
__global__ __launch_bounds__(kLoopThr)
void sdsa_tp_nrank_o_exchange_i8g_kernel(
    const int8_t* __restrict__ o_sh_q8,
    const float*  __restrict__ o_sh_s8,
    int8_t*       __restrict__ attn_q8,
    float*        __restrict__ attn_s8,
    uint32_t M, uint32_t local_q, uint32_t ng, uint32_t max_rn_chunk,
    int64_t oq_ld, int64_t os_ld, int64_t aq_ld, int64_t as_ld,
    const NemoArNrankPeerTab* __restrict__ ptab,
    const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs,
    size_t slot_stride16, unsigned int nbw, int rank) {
    if constexpr (CH::on) ARN_CHAIN_PREWAIT_FLUSH();

    __shared__ NemoArNrankPeerTab s_ptab;
    __shared__ unsigned int s_seq, s_slot;
    const uint32_t bk     = blockIdx.x;
    const uint32_t nb     = gridDim.x;
    const uint32_t tid    = threadIdx.x;
    const uint32_t qwpr   = local_q >> 4;
    const uint32_t swpr   = ng >> 2;
    const uint32_t rwords = qwpr + swpr;

    arn_link_wake_ptr<WS>(ptab);
    arn_ptab_preload<WS>(ptab, s_ptab, tid);
    if constexpr (CH::on) r4d_chain_wait_vec();
    lds_barrier();

    uint32_t my_r0 = 0u, my_rn = 0u;
    arn_row_slice_dev(M, WS, rank, my_r0, my_rn);
    const uint32_t max_rn = (M + (uint32_t)WS - 1u) / (uint32_t)WS;
    const uint32_t n_chunks = (max_rn + max_rn_chunk - 1u) / max_rn_chunk;

    const int64_t my_qoff = (int64_t)rank * (int64_t)local_q;
    const int64_t my_soff = (int64_t)rank * (int64_t)ng;
    const uint32_t loc_beg = (uint32_t)(((uint64_t)bk * my_rn) / nb);
    const uint32_t loc_end = (uint32_t)(((uint64_t)(bk + 1u) * my_rn) / nb);
    for (uint32_t r = loc_beg; r < loc_end; ++r) {
        const int4* const sq = (const int4*)(o_sh_q8 + (int64_t)r * oq_ld + my_qoff);
        int4*       const dq = (int4*)(attn_q8 + (int64_t)(my_r0 + r) * aq_ld);
        for (uint32_t w = tid; w < qwpr; w += kLoopThr) dq[w] = sq[w];
        const int4* const ss = (const int4*)(o_sh_s8 + (int64_t)r * os_ld + my_soff);
        int4*       const ds = (int4*)(attn_s8 + (int64_t)(my_r0 + r) * as_ld);
        for (uint32_t w = tid; w < swpr; w += kLoopThr) ds[w] = ss[w];
    }

    for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
        const uint32_t c_off = ci * max_rn_chunk;
        arn_seq_take(seq_ctrs, nbw, s_seq, s_slot);
        const unsigned int sq = s_seq;
        const size_t parity   = (size_t)s_slot;
        const size_t peer_off = (parity * (size_t)WS + (size_t)rank) * slot_stride16;
        const int4* const my_slot = my_base + parity * (size_t)WS * slot_stride16;

        const uint32_t my_crn = (c_off < my_rn) ? min(max_rn_chunk, my_rn - c_off) : 0u;
        const uint32_t sb     = (uint32_t)(((uint64_t)bk * my_crn) / nb);
        const uint32_t se     = (uint32_t)(((uint64_t)(bk + 1u) * my_crn) / nb);
#pragma unroll 1
        for (int p = 0; p < WS - 1; ++p) {
            const int dst_r = s_ptab.rank[p];
            const int64_t dst_qoff = (int64_t)dst_r * (int64_t)local_q;
            const int64_t dst_soff = (int64_t)dst_r * (int64_t)ng;
            int4* const dst_buf = s_ptab.scratch[p] + peer_off;
            for (uint32_t r = sb; r < se; ++r) {
                const uint32_t rr = c_off + r;
                int4* const db = dst_buf + (size_t)r * (size_t)rwords;
                const int4* const sqp = (const int4*)(o_sh_q8 + (int64_t)rr * oq_ld + dst_qoff);
                const int4* const ssp = (const int4*)(o_sh_s8 + (int64_t)rr * os_ld + dst_soff);
                for (uint32_t w = tid; w < rwords; w += kLoopThr)
                    db[w] = (w < qwpr) ? sqp[w] : ssp[w - qwpr];
            }
        }

        arn_handshake<WS>(s_ptab, my_flags, bk, rank, sq);

#pragma unroll 1
        for (int p = 0; p < WS - 1; ++p) {
            const int src_r = s_ptab.rank[p];
            uint32_t s_r0 = 0u, s_rn = 0u;
            arn_row_slice_dev(M, WS, src_r, s_r0, s_rn);
            const uint32_t crn = (c_off < s_rn) ? min(max_rn_chunk, s_rn - c_off) : 0u;
            const uint32_t rb  = (uint32_t)(((uint64_t)bk * crn) / nb);
            const uint32_t re  = (uint32_t)(((uint64_t)(bk + 1u) * crn) / nb);
            const int4* const src_buf = my_slot + (size_t)src_r * slot_stride16;
            for (uint32_t r = rb; r < re; ++r) {
                const uint32_t rr = s_r0 + c_off + r;
                const int4* const sb_p = src_buf + (size_t)r * (size_t)rwords;
                int4* const dqp = (int4*)(attn_q8 + (int64_t)rr * aq_ld);
                int4* const dsp = (int4*)(attn_s8 + (int64_t)rr * as_ld);
                for (uint32_t w = tid; w < rwords; w += kLoopThr) {
                    const int4 m = sb_p[w];
                    if (w < qwpr) dqp[w]        = m;
                    else          dsp[w - qwpr] = m;
                }
            }
        }
        if (ci + 1u < n_chunks) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* =================================================== 9-11. Sequential MTP N-rank AR junctions */

template <int N_DIM, int WS, int SUB, class CH>
__global__ __launch_bounds__(arn_trunk_thr(N_DIM))
void mtp_ar_nrank_enorm_hnorm_had_quant_i8g_kernel(
    const uint16_t* __restrict__ emb,
    const uint16_t* __restrict__ hid,
    const float*    __restrict__ en,
    const float*    __restrict__ hn,
    int8_t*         __restrict__ q8,
    float*          __restrict__ s8,
    uint32_t M, int64_t emb_ld, int64_t hid_ld, int64_t q_ld, int64_t sc_ld,
    float eps, int fixed_half,
    const NemoArNrankPeerTab* __restrict__ ptab,
    const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs,
    size_t slot_stride16, unsigned int nbw, int rank) {
    static_assert(N_DIM == 3072 || N_DIM == 5632, "N_DIM must be 3072 or 5632");
    constexpr int      kSub   = arn_sub_per_wave(N_DIM);
    constexpr int      kWaves = arn_trunk_waves(N_DIM);
    constexpr uint32_t kWpr   = arn_trunk_wpr(N_DIM);

    if constexpr (CH::on) ARN_CHAIN_PREWAIT_FLUSH();

    __shared__ NemoArNrankPeerTab s_ptab;
    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_ss[kWaves];

    const uint32_t lin     = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t bk      = (fixed_half >= 0) ? lin : (lin >> 1u);
    const uint32_t nb      = (fixed_half >= 0) ? gridDim.x : (gridDim.x >> 1u);
    const uint32_t half    = (fixed_half >= 0) ? (uint32_t)(fixed_half >= WS / 2 ? 1 : 0)
                                               : (lin & 1u);
    const uint32_t tid     = threadIdx.x;
    const int      wave    = (int)(tid >> 5);
    const int      lane    = (int)(tid & 31u);
    const uint32_t c_sub0  = (uint32_t)wave * (uint32_t)(256 * kSub) + (uint32_t)lane * 8u;
    const uint32_t c_sub1  = c_sub0 + 256u;
    const uint32_t ki0     = bk * kWpr + (uint32_t)wave * (uint32_t)(32 * kSub) + (uint32_t)lane;
    const uint32_t ki1     = ki0 + 32u;
    const uint32_t n_iters = (M + nb - 1u) / nb;
    const float* const gain = half ? hn : en;
    const uint32_t col_off  = half ? (uint32_t)N_DIM : 0u;
    const uint32_t grp_off  = half ? (SUB == 2 ? (uint32_t)(N_DIM / 256)
                                               : (uint32_t)(N_DIM / 128)) : 0u;
    const bool do_ar = (half == 0u || fixed_half >= 0);

    if (do_ar) {
        arn_link_wake_ptr<WS>(ptab);
        arn_ptab_preload<WS>(ptab, s_ptab, tid);
    }
    if constexpr (CH::on) r4d_chain_wait_vec();
    if (do_ar) lds_barrier();

    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t row  = bk + it * nb;
        const bool     live = (row < M);
        uint32_t w0[4] = { 0u, 0u, 0u, 0u }, w1[4] = { 0u, 0u, 0u, 0u };

        if (do_ar) {
            int4 v0 = make_int4(0, 0, 0, 0), v1 = make_int4(0, 0, 0, 0);
            uint4 hv0 = make_uint4(0u, 0u, 0u, 0u), hv1 = make_uint4(0u, 0u, 0u, 0u);
            if (live) {
                const uint4 ev0 = *(const uint4*)(emb + (int64_t)row * emb_ld + c_sub0);
                v0 = make_int4((int)ev0.x, (int)ev0.y, (int)ev0.z, (int)ev0.w);
                if constexpr (kSub == 2) {
                    const uint4 ev1 = *(const uint4*)(emb + (int64_t)row * emb_ld + c_sub1);
                    v1 = make_int4((int)ev1.x, (int)ev1.y, (int)ev1.z, (int)ev1.w);
                }
                if (half != 0u) {
                    hv0 = *(const uint4*)(hid + (int64_t)row * hid_ld + c_sub0);
                    if constexpr (kSub == 2)
                        hv1 = *(const uint4*)(hid + (int64_t)row * hid_ld + c_sub1);
                }
            }
            arn_seq_take_bn(seq_ctrs, nbw, bk, nb, s_seq, s_slot);
            const unsigned int sq = s_seq;
            const size_t parity   = (size_t)s_slot;
            const size_t peer_off = (parity * (size_t)WS + (size_t)rank) * slot_stride16;
            const int4* const my_slot = my_base + parity * (size_t)WS * slot_stride16;
            if (live) arn_push_peers2<WS, kSub>(s_ptab, peer_off, ki0, ki1, v0, v1);
            arn_handshake<WS>(s_ptab, my_flags, bk, rank, sq);
            if (live) {
                if (half == 0u) {
                    const int4 s0 = arn_vsum_bf16_8<WS>(my_slot, slot_stride16, v0, rank, (size_t)ki0);
                    w0[0] = (uint32_t)s0.x; w0[1] = (uint32_t)s0.y; w0[2] = (uint32_t)s0.z; w0[3] = (uint32_t)s0.w;
                    if constexpr (kSub == 2) {
                        const int4 s1 = arn_vsum_bf16_8<WS>(my_slot, slot_stride16, v1, rank, (size_t)ki1);
                        w1[0] = (uint32_t)s1.x; w1[1] = (uint32_t)s1.y; w1[2] = (uint32_t)s1.z; w1[3] = (uint32_t)s1.w;
                    }
                } else {
                    w0[0] = hv0.x; w0[1] = hv0.y; w0[2] = hv0.z; w0[3] = hv0.w;
                    if constexpr (kSub == 2) {
                        w1[0] = hv1.x; w1[1] = hv1.y; w1[2] = hv1.z; w1[3] = hv1.w;
                    }
                }
            }
        } else if (live) {
            const uint4 hv0 = *(const uint4*)(hid + (int64_t)row * hid_ld + c_sub0);
            w0[0] = hv0.x; w0[1] = hv0.y; w0[2] = hv0.z; w0[3] = hv0.w;
            if constexpr (kSub == 2) {
                const uint4 hv1 = *(const uint4*)(hid + (int64_t)row * hid_ld + c_sub1);
                w1[0] = hv1.x; w1[1] = hv1.y; w1[2] = hv1.z; w1[3] = hv1.w;
            }
        }

        float x[kSub][8];
        float ss = 0.0f;
        if (live) {
#pragma unroll
            for (int sub = 0; sub < kSub; ++sub) {
                const uint32_t* const ws_p = (sub == 0) ? w0 : w1;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float a = arn_bf_f32((uint16_t)ws_p[i]);
                    const float b = arn_bf_f32((uint16_t)(ws_p[i] >> 16));
                    x[sub][2 * i]     = a;
                    x[sub][2 * i + 1] = b;
                    ss = fmaf(a, a, ss);
                    ss = fmaf(b, b, ss);
                }
            }
        }
        ss = arn_wave_sum_f(ss);
        if (lane == 0) s_ss[wave] = ss;
        lds_barrier();
        if (live) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) tot += s_ss[w];
            const float rs = rsqrtf(tot * (1.0f / (float)N_DIM) + eps);
            arn_emit_sub256_i8g<SUB>(x[0], rs, gain, q8, s8, nullptr, row, c_sub0,
                                     (uint32_t)(wave * kSub), lane, col_off, grp_off, q_ld, sc_ld, 0);
            if constexpr (kSub == 2) {
                arn_emit_sub256_i8g<SUB>(x[1], rs, gain, q8, s8, nullptr, row, c_sub1,
                                         (uint32_t)(wave * kSub + 1), lane, col_off, grp_off, q_ld, sc_ld, 0);
            }
        }
        if (it + 1u < n_iters) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* Sequential MTP single-port (DUAL=false) or dual-port shortcut-MoE (DUAL=true) join:
 *   bsum = AR_nrank(br[src]); r1[row] = rnd_bf16(x0[src] + bsum);
 *   emit RMSNorm(r1[row]; fn, eps) -> optional fx, FWHT128 -> (fq8, fs8);
 *   if DUAL: also emit RMSNorm(x0[src]; sn, eps) -> optional rx, FWHT128 -> (rq8, rs8). */
template <int N_DIM, int WS, int SUB, bool DUAL, class CH>
__global__ __launch_bounds__(arn_trunk_thr(N_DIM))
void mtp_ar_nrank_join_norm_had_quant_i8g_kernel(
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
    uint32_t M, int64_t x0_ld, int64_t br_ld, int64_t r1_ld,
    int64_t fq_ld, int64_t fs_ld, int64_t fx_ld,
    int64_t rq_ld, int64_t rs_ld, int64_t rx_ld, float eps,
    const NemoArNrankPeerTab* __restrict__ ptab,
    const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs,
    size_t slot_stride16, unsigned int nbw, int rank) {
    static_assert(N_DIM == 3072 || N_DIM == 5632, "N_DIM must be 3072 or 5632");
    constexpr int      kSub   = arn_sub_per_wave(N_DIM);
    constexpr int      kWaves = arn_trunk_waves(N_DIM);
    constexpr uint32_t kWpr   = arn_trunk_wpr(N_DIM);

    if constexpr (CH::on) ARN_CHAIN_PREWAIT_FLUSH();

    __shared__ NemoArNrankPeerTab s_ptab;
    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_ss_r[kWaves];
    __shared__ float s_ss_x[kWaves];

    const uint32_t bk      = blockIdx.x;
    const uint32_t nb      = gridDim.x;
    const uint32_t tid     = threadIdx.x;
    const int      wave    = (int)(tid >> 5);
    const int      lane    = (int)(tid & 31u);
    const uint32_t c_sub0  = (uint32_t)wave * (uint32_t)(256 * kSub) + (uint32_t)lane * 8u;
    const uint32_t c_sub1  = c_sub0 + 256u;
    const uint32_t ki0     = bk * kWpr + (uint32_t)wave * (uint32_t)(32 * kSub) + (uint32_t)lane;
    const uint32_t ki1     = ki0 + 32u;
    const uint32_t n_iters = (M + nb - 1u) / nb;

    arn_link_wake_ptr<WS>(ptab);
    arn_ptab_preload<WS>(ptab, s_ptab, tid);
    if constexpr (CH::on) r4d_chain_wait_vec();
    lds_barrier();

    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t row  = bk + it * nb;
        const bool     live = (row < M);
        uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
        int4  v0  = make_int4(0, 0, 0, 0),      v1  = make_int4(0, 0, 0, 0);

        if (live) {
            const int32_t raw_src = ids ? __hip_atomic_load(&ids[row], __ATOMIC_RELAXED,
                                                            __HIP_MEMORY_SCOPE_AGENT)
                                        : (int32_t)row;
            const uint32_t src = (raw_src >= 0) ? (uint32_t)raw_src : 0u;
            xv0 = *(const uint4*)(x0 + (int64_t)src * x0_ld + c_sub0);
            const uint4 bv0 = *(const uint4*)(br + (int64_t)src * br_ld + c_sub0);
            v0 = make_int4((int)bv0.x, (int)bv0.y, (int)bv0.z, (int)bv0.w);
            if constexpr (kSub == 2) {
                xv1 = *(const uint4*)(x0 + (int64_t)src * x0_ld + c_sub1);
                const uint4 bv1 = *(const uint4*)(br + (int64_t)src * br_ld + c_sub1);
                v1 = make_int4((int)bv1.x, (int)bv1.y, (int)bv1.z, (int)bv1.w);
            }
        }

        arn_seq_take(seq_ctrs, nbw, s_seq, s_slot);
        const unsigned int sq = s_seq;
        const size_t parity   = (size_t)s_slot;
        const size_t peer_off = (parity * (size_t)WS + (size_t)rank) * slot_stride16;
        const int4* const my_slot = my_base + parity * (size_t)WS * slot_stride16;
        if (live) arn_push_peers2<WS, kSub>(s_ptab, peer_off, ki0, ki1, v0, v1);
        arn_handshake<WS>(s_ptab, my_flags, bk, rank, sq);

        float rf[kSub][8];
        float xf[DUAL ? kSub : 1][8];
        float ssr = 0.0f, ssx = 0.0f;
        if (live) {
#pragma unroll
            for (int sub = 0; sub < kSub; ++sub) {
                const uint32_t c0 = (sub == 0) ? c_sub0 : c_sub1;
                const uint32_t ki = (sub == 0) ? ki0 : ki1;
                const uint4 xv    = (sub == 0) ? xv0 : xv1;
                const int4 vself  = (sub == 0) ? v0 : v1;
                const int4 bsum   = arn_vsum_bf16_8<WS>(my_slot, slot_stride16, vself, rank, (size_t)ki);
                const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
                const uint32_t bw[4] = { (uint32_t)bsum.x, (uint32_t)bsum.y,
                                         (uint32_t)bsum.z, (uint32_t)bsum.w };
                uint32_t ro[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float x_lo = arn_bf_f32((uint16_t)xw[i]);
                    const float x_hi = arn_bf_f32((uint16_t)(xw[i] >> 16));
                    const uint16_t r_lo = arn_rne_bf16(x_lo + arn_bf_f32((uint16_t)bw[i]));
                    const uint16_t r_hi = arn_rne_bf16(x_hi + arn_bf_f32((uint16_t)(bw[i] >> 16)));
                    ro[i] = (uint32_t)r_lo | ((uint32_t)r_hi << 16);
                    const float rv0 = arn_bf_f32(r_lo), rv1 = arn_bf_f32(r_hi);
                    rf[sub][2 * i]     = rv0;
                    rf[sub][2 * i + 1] = rv1;
                    ssr = fmaf(rv0, rv0, ssr);
                    ssr = fmaf(rv1, rv1, ssr);
                    if constexpr (DUAL) {
                        xf[sub][2 * i]     = x_lo;
                        xf[sub][2 * i + 1] = x_hi;
                        ssx = fmaf(x_lo, x_lo, ssx);
                        ssx = fmaf(x_hi, x_hi, ssx);
                    }
                }
                *(uint4*)(r1 + (int64_t)row * r1_ld + c0) = make_uint4(ro[0], ro[1], ro[2], ro[3]);
            }
        }
        ssr = arn_wave_sum_f(ssr);
        if constexpr (DUAL) ssx = arn_wave_sum_f(ssx);
        if (lane == 0) {
            s_ss_r[wave] = ssr;
            if constexpr (DUAL) s_ss_x[wave] = ssx;
        }
        lds_barrier();

        if (live) {
            float tr = 0.0f, tx = 0.0f;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) {
                tr += s_ss_r[w];
                if constexpr (DUAL) tx += s_ss_x[w];
            }
            const float inv_r = rsqrtf(tr * (1.0f / (float)N_DIM) + eps);
            arn_emit_sub256_i8g<SUB>(rf[0], inv_r, fn, fq8, fs8, fx, row, c_sub0,
                                     (uint32_t)(wave * kSub), lane, 0u, 0u, fq_ld, fs_ld, fx_ld);
            if constexpr (kSub == 2) {
                arn_emit_sub256_i8g<SUB>(rf[1], inv_r, fn, fq8, fs8, fx, row, c_sub1,
                                         (uint32_t)(wave * kSub + 1), lane, 0u, 0u, fq_ld, fs_ld, fx_ld);
            }
            if constexpr (DUAL) {
                const float inv_x = rsqrtf(tx * (1.0f / (float)N_DIM) + eps);
                arn_emit_sub256_i8g<SUB>(xf[0], inv_x, sn, rq8, rs8, rx, row, c_sub0,
                                         (uint32_t)(wave * kSub), lane, 0u, 0u, rq_ld, rs_ld, rx_ld);
                if constexpr (kSub == 2) {
                    arn_emit_sub256_i8g<SUB>(xf[1], inv_x, sn, rq8, rs8, rx, row, c_sub1,
                                             (uint32_t)(wave * kSub + 1), lane, 0u, 0u, rq_ld, rs_ld, rx_ld);
                }
            }
        }
        if (it + 1u < n_iters) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

template <int N_DIM, int WS, class CH>
__global__ __launch_bounds__(arn_trunk_thr(N_DIM))
void mtp_ar_nrank_add2_rmsnorm_quant_i8_kernel(
    const uint16_t* __restrict__ sout,
    const uint16_t* __restrict__ rout,
    const uint16_t* __restrict__ r1,
    const float*    __restrict__ norm,
    uint16_t*       __restrict__ hid,
    int8_t*         __restrict__ dq,
    float*          __restrict__ ds,
    float*          __restrict__ dsum,
    uint32_t M, int64_t sout_ld, int64_t rout_ld, int64_t r1_ld,
    int64_t hid_ld, int64_t dq_ld, int64_t ds_ld, int64_t dsum_ld, float eps, int reduce_u2,
    const NemoArNrankPeerTab* __restrict__ ptab,
    const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs,
    size_t slot_stride16, unsigned int nbw, int rank) {
    static_assert(N_DIM == 3072 || N_DIM == 5632, "N_DIM must be 3072 or 5632");
    constexpr int      kSub   = arn_sub_per_wave(N_DIM);
    constexpr int      kWaves = arn_trunk_waves(N_DIM);
    constexpr uint32_t kWpr   = arn_trunk_wpr(N_DIM);

    if constexpr (CH::on) ARN_CHAIN_PREWAIT_FLUSH();

    __shared__ NemoArNrankPeerTab s_ptab;
    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_ss[kWaves];
    __shared__ float s_mx[kWaves];

    const uint32_t bk      = blockIdx.x;
    const uint32_t nb      = gridDim.x;
    const uint32_t tid     = threadIdx.x;
    const int      wave    = (int)(tid >> 5);
    const int      lane    = (int)(tid & 31u);
    const uint32_t c_sub0  = (uint32_t)wave * (uint32_t)(256 * kSub) + (uint32_t)lane * 8u;
    const uint32_t c_sub1  = c_sub0 + 256u;
    const uint32_t ki0     = bk * kWpr + (uint32_t)wave * (uint32_t)(32 * kSub) + (uint32_t)lane;
    const uint32_t ki1     = ki0 + 32u;
    const uint32_t n_iters = (M + nb - 1u) / nb;

    arn_link_wake_ptr<WS>(ptab);
    arn_ptab_preload<WS>(ptab, s_ptab, tid);
    if constexpr (CH::on) r4d_chain_wait_vec();
    lds_barrier();

    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t row  = bk + it * nb;
        const bool     live = (row < M);
        uint4 uv0 = make_uint4(0u, 0u, 0u, 0u), uv1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rv0 = make_uint4(0u, 0u, 0u, 0u), rv1 = make_uint4(0u, 0u, 0u, 0u);
        int4  v0  = make_int4(0, 0, 0, 0),      v1  = make_int4(0, 0, 0, 0);

        if (live) {
            const uint4 sv0 = *(const uint4*)(sout + (int64_t)row * sout_ld + c_sub0);
            uv0 = *(const uint4*)(rout + (int64_t)row * rout_ld + c_sub0);
            rv0 = *(const uint4*)(r1   + (int64_t)row * r1_ld   + c_sub0);
            v0 = make_int4((int)sv0.x, (int)sv0.y, (int)sv0.z, (int)sv0.w);
            if constexpr (kSub == 2) {
                const uint4 sv1 = *(const uint4*)(sout + (int64_t)row * sout_ld + c_sub1);
                uv1 = *(const uint4*)(rout + (int64_t)row * rout_ld + c_sub1);
                rv1 = *(const uint4*)(r1   + (int64_t)row * r1_ld   + c_sub1);
                v1 = make_int4((int)sv1.x, (int)sv1.y, (int)sv1.z, (int)sv1.w);
            }
            if (reduce_u2) {
                v0 = arn_fold2_bf16(v0, make_int4((int)uv0.x, (int)uv0.y, (int)uv0.z, (int)uv0.w));
                if constexpr (kSub == 2)
                    v1 = arn_fold2_bf16(v1, make_int4((int)uv1.x, (int)uv1.y, (int)uv1.z, (int)uv1.w));
            }
        }

        arn_seq_take(seq_ctrs, nbw, s_seq, s_slot);
        const unsigned int sq = s_seq;
        const size_t parity   = (size_t)s_slot;
        const size_t peer_off = (parity * (size_t)WS + (size_t)rank) * slot_stride16;
        const int4* const my_slot = my_base + parity * (size_t)WS * slot_stride16;
        if (live) arn_push_peers2<WS, kSub>(s_ptab, peer_off, ki0, ki1, v0, v1);
        arn_handshake<WS>(s_ptab, my_flags, bk, rank, sq);

        float x[kSub][8];
        float ss = 0.0f;
        if (live) {
#pragma unroll
            for (int sub = 0; sub < kSub; ++sub) {
                const uint32_t ki = (sub == 0) ? ki0 : ki1;
                const int4 vself  = (sub == 0) ? v0 : v1;
                const uint4 uv    = (sub == 0) ? uv0 : uv1;
                const uint4 rv    = (sub == 0) ? rv0 : rv1;
                const int4 sh     = arn_vsum_bf16_8<WS>(my_slot, slot_stride16, vself, rank, (size_t)ki);
                const uint32_t sw[4] = { (uint32_t)sh.x, (uint32_t)sh.y, (uint32_t)sh.z, (uint32_t)sh.w };
                const uint32_t uw[4] = { uv.x, uv.y, uv.z, uv.w };
                const uint32_t rw[4] = { rv.x, rv.y, rv.z, rv.w };
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float br0 = reduce_u2 ? arn_bf_f32((uint16_t)sw[i])
                                                : arn_rnd_bf16(arn_bf_f32((uint16_t)uw[i]) + arn_bf_f32((uint16_t)sw[i]));
                    const float br1 = reduce_u2 ? arn_bf_f32((uint16_t)(sw[i] >> 16))
                                                : arn_rnd_bf16(arn_bf_f32((uint16_t)(uw[i] >> 16)) + arn_bf_f32((uint16_t)(sw[i] >> 16)));
                    const float h0  = arn_rnd_bf16(arn_bf_f32((uint16_t)rw[i]) + br0);
                    const float h1  = arn_rnd_bf16(arn_bf_f32((uint16_t)(rw[i] >> 16)) + br1);
                    x[sub][2 * i]     = h0;
                    x[sub][2 * i + 1] = h1;
                    ss = fmaf(h0, h0, ss);
                    ss = fmaf(h1, h1, ss);
                }
            }
        }
        ss = arn_wave_sum_f(ss);
        if (lane == 0) s_ss[wave] = ss;
        lds_barrier();

        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < kWaves; ++w) tot += s_ss[w];
        const float rs = rsqrtf(tot * (1.0f / (float)N_DIM) + eps);

        float hv[kSub][8];
        float mx = 0.0f;
        if (live) {
#pragma unroll
            for (int sub = 0; sub < kSub; ++sub) {
                const uint32_t c0 = (sub == 0) ? c_sub0 : c_sub1;
                const float4 g0 = *(const float4*)(norm + c0);
                const float4 g1 = *(const float4*)(norm + c0 + 4u);
                const float gw[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
                uint16_t ob[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint16_t hb = arn_rne_bf16((x[sub][j] * rs) * gw[j]);
                    ob[j] = hb;
                    const float f = arn_bf_f32(hb);
                    hv[sub][j] = f;
                    mx = fmaxf(mx, fabsf(f));
                }
                *(uint4*)(hid + (int64_t)row * hid_ld + c0) = make_uint4(
                    (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                    (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
                    (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
                    (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
            }
        }
        mx = r4d_wave_max(mx);
        if (lane == 0) s_mx[wave] = mx;
        lds_barrier();

        if (live) {
            float rmx = 0.0f;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) rmx = fmaxf(rmx, s_mx[w]);
            const float sc  = fmaxf(rmx, 1e-8f) * (1.0f / 127.0f);
            const float inv = 1.0f / sc;
            if (tid == 0u) ds[(int64_t)row * ds_ld] = sc;

            const uint32_t odd = tid & 1u;
#pragma unroll
            for (int sub = 0; sub < kSub; ++sub) {
                const uint32_t c0  = (sub == 0) ? c_sub0 : c_sub1;
                const uint32_t pk0 = q8_pack4<true>(hv[sub][0], hv[sub][1], hv[sub][2], hv[sub][3], inv);
                const uint32_t pk1 = q8_pack4<true>(hv[sub][4], hv[sub][5], hv[sub][6], hv[sub][7], inv);
                const uint32_t peer_word = r4d_xor_lane_u32<1>(odd ? pk0 : pk1);
                const uint32_t out0 = odd ? peer_word : pk0;
                const uint32_t out1 = odd ? pk1 : peer_word;
                *(uint2*)(dq + (int64_t)row * dq_ld + c0) = make_uint2(out0, out1);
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
                        const uint32_t grp_idx = (uint32_t)(wave * (kSub * 2) + sub * 2 + (lane >> 4));
                        dsum[(int64_t)grp_idx * dsum_ld + (int64_t)row] = (float)s8;
                    }
                }
            }
        }
        if (it + 1u < n_iters) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

int arn_coef_ok(const RadTensor* t, int ns, int* is_bf16, int64_t* st) {
    if (!t || !t->data) return RAD_E_INVAL;
    if (t->dtype != RAD_F32 && t->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (r4d_numel(t) < ns) return RAD_E_SHAPE;
    *is_bf16 = (t->dtype == RAD_BF16);
    *st = (t->rank >= 1 && t->stride[t->rank - 1] > 0) ? (int64_t)t->stride[t->rank - 1] : 1L;
    return RAD_OK;
}

int init_ar_nrank(const RadParam* p, int n_p, int rank, int world_size,
                  void** out_inst, int host) {
    if (!out_inst) return RAD_E_INVAL;
    const long long world   = pgeti_hi(p, n_p, "world_size", world_size);
    const long long max_m   = pgeti_hi(p, n_p, "M", 0);
    const long long n       = pgeti_hi(p, n_p, "n", 0);
    const long long n_lat   = pgeti_hi(p, n_p, "n_lat", 0);
    const long long local_q = pgeti_hi(p, n_p, "local_q", 0);
    const long long group   = pgeti_hi(p, n_p, "tp_group", 0);
    if ((world != 4 && world != 8) || world_size != (int)world ||
        rank < 0 || rank >= (int)world || max_m <= 0)
        return RAD_E_UNSUPPORTED;

    long long max_numel = 0;
    if (n > 0) {
        max_numel = max_m * (n + (n_lat > 0 ? n_lat : 0));
    } else if (local_q > 0) {
        max_numel = ((max_m + world - 1) / world) * local_q;
    }
    if (max_numel <= 0) return RAD_E_UNSUPPORTED;

    /* Pool one shared buffer set per (group, world, rank, host) sized at arn_slot_cap_bytes(). */
    const int64_t slot_bytes = std::max<int64_t>(align16((int64_t)arn_slot_cap_bytes()), kMinWht6Slot);

    NemoArNrankInst* in = nullptr;
    const int rc = arn_acquire_inst(ArnKey{ group, (int)world, rank, host },
                                    max_numel, slot_bytes, &in);
    if (rc != RAD_OK) return rc;
    *out_inst = in;
    return RAD_OK;
}

}  /* namespace */

extern "C" int r4d_rad_nemo_ar_nrank_init(const RadParam* p, int n_p,
                                          int rank, int world_size, void** out_inst) {
    const int host = (pgeti_hi(p, n_p, "p2p", 1) == 0) ? 1 : 0;
    return init_ar_nrank(p, n_p, rank, world_size, out_inst, host);
}

extern "C" int r4d_rad_nemo_ar_nrank_host_init(const RadParam* p, int n_p,
                                               int rank, int world_size, void** out_inst) {
    return init_ar_nrank(p, n_p, rank, world_size, out_inst, 1);
}

extern "C" void r4d_rad_nemo_ar_nrank_fini(void* inst) {
    arn_release_inst(static_cast<NemoArNrankInst*>(inst));
}

extern "C" int r4d_nemo_ar_nrank_wht6_access(void* inst, struct NemoArNrankWht6Handles* out) {
    NemoArNrankInst* in = static_cast<NemoArNrankInst*>(inst);
    if (!in || !out || !in->peer_tab || !in->my_scratch || !in->my_flags || !in->my_seq)
        return R4D_NO(RAD_E_STATE);
    if ((in->world != 4 && in->world != 8) || in->slot_bytes < kMinWht6NanoLatSlot)
        return R4D_NO(RAD_E_STATE);
    const int64_t loc_slot = align16(in->slot_bytes / 2L);
    {
        std::lock_guard<std::mutex> lk(in->wht6_mu);
        if (!in->wht6_loc) {
            try {
                in->wht6_loc = arn_ipc_alloc(2L * loc_slot, 0);
                in->wht6_loc_slot = loc_slot;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[libr4d_nemochonk] wht6 nrank loc_pack alloc failed: %s\n", e.what());
                return R4D_NO(RAD_E_NOMEM);
            }
        }
    }
    out->peer_tab       = reinterpret_cast<const void*>(in->peer_tab);
    out->my_scratch     = reinterpret_cast<void*>(in->my_scratch);
    out->loc_pack       = reinterpret_cast<void*>(in->wht6_loc);
    out->my_flags       = reinterpret_cast<unsigned int*>(in->my_flags);
    out->seq_ctrs       = reinterpret_cast<unsigned int*>(in->my_seq);
    out->rank           = in->rank;
    out->world          = in->world;
    out->max_numel      = in->max_numel;
    out->slot_bytes     = in->slot_bytes;
    out->loc_slot_bytes = in->wht6_loc_slot;
    out->max_blocks     = std::min<int>(in->max_blocks, arn_max_blocks_cfg());
    out->host           = in->host;
    return RAD_OK;
}

extern "C" int r4d_rad_nemo_ar_nrank_wres_write(const RadArgs* a, RadStream s) {
    NemoArNrankInst* in = static_cast<NemoArNrankInst*>(a->instance);
    if (!in || !in->peer_tab || !in->my_scratch) return R4D_NO(RAD_E_STATE);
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
    const int red_u2 = (tu2 && tu2->data) ? 1 : 0;

    if (M < 1 || n < 8 || (n & 7) != 0 || ns < 1 || ns > kMaxStreams) return R4D_NO(RAD_E_SHAPE);
    if (M * (n >> 3) > in->slot16) return R4D_NO(RAD_E_SHAPE);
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
    if (arn_coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        arn_coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);

    const uint32_t total_w = (uint32_t)(M * (n >> 3));
    const uint32_t cap_nbw = (uint32_t)in->max_blocks;
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t lim_nb  = (ch && !arn_chain_unbounded()) ? kLoopMaxBlks : cap_nbw;
    const uint32_t max_nb  = std::min<uint32_t>(lim_nb, (uint32_t)arn_max_blocks_cfg());
    uint32_t nb = std::min<uint32_t>(max_nb, std::max<uint32_t>(1u, (total_w + kLoopThr - 1u) / kLoopThr));
    if (nb > cap_nbw) nb = cap_nbw;

    const hipStream_t st = (hipStream_t)s;
    const NemoArNrankPeerTab* const pt = arn_ptab(in);
    const int4* const mb = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);

#define ARN_WW_EMIT(WS_, CH_) \
    R4D_EMIT(st, (ar_nrank_wres_write_kernel<WS_, CH_>), dim3(nb), dim3(kLoopThr), 0, \
             (uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data, \
             (uint32_t)M, (uint32_t)n, ns, u2_ld, (int64_t)ts->stride[0], \
             w_bf16, w_st, r_bf16, r_st, mf, red_u2, \
             pt, mb, mfl, sq, (size_t)in->slot16, cap_nbw, in->rank)
    if (in->world == 4) return ch ? ARN_WW_EMIT(4, r4dchain) : ARN_WW_EMIT(4, R4dUnchained);
    return ch ? ARN_WW_EMIT(8, r4dchain) : ARN_WW_EMIT(8, R4dUnchained);
#undef ARN_WW_EMIT
}

static int ar_nrank_wres_write_read_impl(const RadArgs* a, RadStream s, int ports) {
    NemoArNrankInst* in = static_cast<NemoArNrankInst*>(a->instance);
    if (!in || !in->peer_tab || !in->my_scratch) return R4D_NO(RAD_E_STATE);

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

    if (M < 1 || M > 64 || (n != (int64_t)kNanoN && n != (int64_t)kFlashN) || ns < 1 ||
        ns > kMaxStreams || (grp != 128 && grp != 256))
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t wpr = arn_trunk_wpr((int)n);
    const uint32_t cap_nbw = (uint32_t)in->max_blocks;
    const uint32_t chain_cap = (ch && !arn_chain_unbounded()) ? arn_trunk_max_blks((int)n) : cap_nbw;
    uint32_t max_nb = std::min<uint32_t>(chain_cap,
                                         std::min<uint32_t>(cap_nbw, (uint32_t)arn_max_blocks_cfg()));
    if (in->slot16 < (int64_t)wpr) return R4D_NO(RAD_E_SHAPE);
    max_nb = std::min<uint32_t>(max_nb, (uint32_t)(in->slot16 / (int64_t)wpr));
    const uint32_t nblk = std::min<uint32_t>((uint32_t)M, std::max<uint32_t>(1u, max_nb));

    if (tu->rank != 2 || tu->stride[1] != 1 || (int64_t)tu->shape[1] < n ||
        ((uintptr_t)tu->data & 15u) || (tu->stride[0] & 7))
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
    if (arn_coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        arn_coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK ||
        arn_coef_ok(tr1, ns, &r1_bf16, &r1_st) != RAD_OK ||
        (ports == 2 && arn_coef_ok(tr2, ns, &r2_bf16, &r2_st) != RAD_OK))
        return R4D_NO(RAD_E_SHAPE);

    const hipStream_t st = (hipStream_t)s;
    const NemoArNrankPeerTab* const pt = arn_ptab(in);
    const int4* const mb = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const int64_t gate  = arn_link_gate(a);
    const int64_t early = in->host ? 0L : gate;
    long long* const lg_ptr    = early ? reinterpret_cast<long long*>(early) : nullptr;
    unsigned int* const gc_ptr = early ? (sq + 2u * cap_nbw) : nullptr;

    ArnWrRdKargs ka{};
    std::memset(&ka, 0, sizeof(ka));
    ka.u = (const uint16_t*)tu->data; ka.u2 = u2ptr; ka.wl = twl->data; ka.rl = trl->data;
    ka.S = (uint16_t*)ts->data; ka.r1_l = tr1->data; ka.w1_g = (const float*)tw1->data;
    ka.r2_l = (ports == 2) ? tr2->data : nullptr;
    ka.w2_g = (ports == 2) ? (const float*)tw2->data : nullptr;
    ka.q8_1 = (int8_t*)tq1->data; ka.s8_1 = (float*)tc1->data; ka.x_1 = x1ptr;
    ka.q8_2 = (ports == 2) ? (int8_t*)tq2->data : nullptr;
    ka.s8_2 = (ports == 2) ? (float*)tc2->data : nullptr; ka.x_2 = x2ptr;
    ka.ptab = pt; ka.my_base = mb; ka.my_flags = mfl; ka.seq_ctrs = sq;
    ka.link_gate = lg_ptr; ka.gate_ctr = gc_ptr;
    ka.M = (uint32_t)M; ka.ns = ns;
    ka.u_ld = (uint32_t)tu->stride[0]; ka.u2_ld = (uint32_t)u2_ld; ka.s_ld = (uint32_t)ts->stride[0];
    ka.q1_ld = (uint32_t)tq1->stride[0]; ka.sc1_ld = (uint32_t)tc1->stride[0]; ka.x1_ld = (uint32_t)x1_ld;
    ka.q2_ld = (ports == 2) ? (uint32_t)tq2->stride[0] : 0u;
    ka.sc2_ld = (ports == 2) ? (uint32_t)tc2->stride[0] : 0u; ka.x2_ld = (uint32_t)x2_ld;
    ka.w_bf16 = w_bf16; ka.r_bf16 = r_bf16; ka.r1_bf16 = r1_bf16; ka.r2_bf16 = r2_bf16;
    ka.w_st = (uint32_t)w_st; ka.r_st = (uint32_t)r_st; ka.r1_st = (uint32_t)r1_st; ka.r2_st = (uint32_t)r2_st;
    ka.mf = mf; ka.eps = eps; ka.reduce_u2 = red_u2;
    ka.slot_stride16 = (uint32_t)in->slot16; ka.nbw = cap_nbw; ka.rank = in->rank; ka._pad = 0u;

#define ARN_JUNC_EMIT(ND_, WS_, P_, SUB_, FNS_, CH_) \
    R4D_EMIT(st, (ar_nrank_wres_write_read_i8g_kernel<ND_, WS_, P_, SUB_, FNS_, CH_>), \
             dim3(nblk), dim3(arn_trunk_thr(ND_)), 0, ka)

#define ARN_JUNC_DISPATCH(ND_, WS_) do { \
    if (ns == 3) { \
        if (ports == 2) { \
            if (grp == 256) rc = ch ? ARN_JUNC_EMIT(ND_, WS_, 2, 2, 3, r4dchain) : ARN_JUNC_EMIT(ND_, WS_, 2, 2, 3, R4dUnchained); \
            else            rc = ch ? ARN_JUNC_EMIT(ND_, WS_, 2, 1, 3, r4dchain) : ARN_JUNC_EMIT(ND_, WS_, 2, 1, 3, R4dUnchained); \
        } else { \
            if (grp == 256) rc = ch ? ARN_JUNC_EMIT(ND_, WS_, 1, 2, 3, r4dchain) : ARN_JUNC_EMIT(ND_, WS_, 1, 2, 3, R4dUnchained); \
            else            rc = ch ? ARN_JUNC_EMIT(ND_, WS_, 1, 1, 3, r4dchain) : ARN_JUNC_EMIT(ND_, WS_, 1, 1, 3, R4dUnchained); \
        } \
    } else if (ports == 2) { \
        if (grp == 256) rc = ch ? ARN_JUNC_EMIT(ND_, WS_, 2, 2, 0, r4dchain) : ARN_JUNC_EMIT(ND_, WS_, 2, 2, 0, R4dUnchained); \
        else            rc = ch ? ARN_JUNC_EMIT(ND_, WS_, 2, 1, 0, r4dchain) : ARN_JUNC_EMIT(ND_, WS_, 2, 1, 0, R4dUnchained); \
    } else { \
        if (grp == 256) rc = ch ? ARN_JUNC_EMIT(ND_, WS_, 1, 2, 0, r4dchain) : ARN_JUNC_EMIT(ND_, WS_, 1, 2, 0, R4dUnchained); \
        else            rc = ch ? ARN_JUNC_EMIT(ND_, WS_, 1, 1, 0, r4dchain) : ARN_JUNC_EMIT(ND_, WS_, 1, 1, 0, R4dUnchained); \
    } \
} while (0)

    int rc = RAD_OK;
    if (n == (int64_t)kNanoN) {
        if (in->world == 4) ARN_JUNC_DISPATCH(3072, 4);
        else                ARN_JUNC_DISPATCH(3072, 8);
    } else {
        if (in->world == 4) ARN_JUNC_DISPATCH(5632, 4);
        else                ARN_JUNC_DISPATCH(5632, 8);
    }
#undef ARN_JUNC_DISPATCH
#undef ARN_JUNC_EMIT
    if (rc != RAD_OK) return rc;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_nemo_ar_nrank_wres_write_read_i8g(const RadArgs* a, RadStream s) {
    return ar_nrank_wres_write_read_impl(a, s, 1);
}

extern "C" int r4d_rad_nemo_ar_nrank_wres_write_read2_i8g(const RadArgs* a, RadStream s) {
    return ar_nrank_wres_write_read_impl(a, s, 2);
}

extern "C" int r4d_rad_nemo_ar_nrank_wres_write_readout_rmsnorm(const RadArgs* a, RadStream s) {
    NemoArNrankInst* in = static_cast<NemoArNrankInst*>(a->instance);
    if (!in || !in->peer_tab || !in->my_scratch) return R4D_NO(RAD_E_STATE);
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
    if (M < 1 || M > 64 || (n != (int64_t)kNanoN && n != (int64_t)kFlashN) || ns < 1 || ns > kMaxStreams)
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t wpr = arn_trunk_wpr((int)n);
    const uint32_t cap_nbw = (uint32_t)in->max_blocks;
    const uint32_t chain_cap = (ch && !arn_chain_unbounded()) ? arn_trunk_max_blks((int)n) : cap_nbw;
    uint32_t max_nb = std::min<uint32_t>(chain_cap,
                                         std::min<uint32_t>(cap_nbw, (uint32_t)arn_max_blocks_cfg()));
    if (in->slot16 < (int64_t)wpr) return R4D_NO(RAD_E_SHAPE);
    max_nb = std::min<uint32_t>(max_nb, (uint32_t)(in->slot16 / (int64_t)wpr));
    const uint32_t nblk = std::min<uint32_t>((uint32_t)M, std::max<uint32_t>(1u, max_nb));

    if (tu->rank != 2 || tu->stride[1] != 1 || (int64_t)tu->shape[1] < n ||
        ((uintptr_t)tu->data & 15u) || (tu->stride[0] & 7))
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
    if (arn_coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        arn_coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK ||
        arn_coef_ok(tro, ns, &ro_bf16, &ro_st) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);

    const hipStream_t st = (hipStream_t)s;
    const NemoArNrankPeerTab* const pt = arn_ptab(in);
    const int4* const mb = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const int64_t gate  = arn_link_gate(a);
    const int64_t early = in->host ? 0L : gate;
    long long* const lg_ptr    = early ? reinterpret_cast<long long*>(early) : nullptr;
    unsigned int* const gc_ptr = early ? (sq + 2u * cap_nbw) : nullptr;

#define ARN_RO_EMIT(ND_, WS_, FNS_, CH_) \
    R4D_EMIT(st, (ar_nrank_wres_write_readout_rmsnorm_kernel<ND_, WS_, FNS_, CH_>), \
             dim3(nblk), dim3(arn_trunk_thr(ND_)), 0, \
             (const uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data, \
             tro->data, (const float*)two->data, (uint16_t*)ty->data, \
             (uint32_t)M, ns, (int64_t)tu->stride[0], u2_ld, (int64_t)ts->stride[0], (int64_t)ty->stride[0], \
             w_bf16, w_st, r_bf16, r_st, mf, ro_bf16, ro_st, eps, red_u2, \
             pt, mb, mfl, sq, (size_t)in->slot16, cap_nbw, in->rank, lg_ptr, gc_ptr)
#define ARN_RO_DISPATCH(ND_) do { \
    if (in->world == 4) { \
        rc = (ns == 3) ? (ch ? ARN_RO_EMIT(ND_, 4, 3, r4dchain) : ARN_RO_EMIT(ND_, 4, 3, R4dUnchained)) \
                       : (ch ? ARN_RO_EMIT(ND_, 4, 0, r4dchain) : ARN_RO_EMIT(ND_, 4, 0, R4dUnchained)); \
    } else { \
        rc = (ns == 3) ? (ch ? ARN_RO_EMIT(ND_, 8, 3, r4dchain) : ARN_RO_EMIT(ND_, 8, 3, R4dUnchained)) \
                       : (ch ? ARN_RO_EMIT(ND_, 8, 0, r4dchain) : ARN_RO_EMIT(ND_, 8, 0, R4dUnchained)); \
    } \
} while (0)
    int rc = RAD_OK;
    if (n == (int64_t)kNanoN) ARN_RO_DISPATCH(3072);
    else                   ARN_RO_DISPATCH(5632);
#undef ARN_RO_DISPATCH
#undef ARN_RO_EMIT
    if (rc != RAD_OK) return rc;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_nemo_ar_nrank_moe_gather_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    NemoArNrankInst* in = static_cast<NemoArNrankInst*>(a->instance);
    if (!in || !in->peer_tab || !in->my_scratch) return R4D_NO(RAD_E_STATE);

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

    const int64_t n     = (int64_t)r4d_geti_or(a, "n", (int64_t)tedn->shape[1]);
    const int64_t top_k = (int64_t)r4d_geti_or(a, "top_k", 10);
    const int64_t grp   = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps  = (float)r4d_getf(a, "eps", 1e-5);
    if ((n != (int64_t)kNanoLatN && n != (int64_t)kLatN) || top_k < 1 || top_k > (int64_t)kLatMaxTopK ||
        (grp != 128 && grp != 256))
        return R4D_NO(RAD_E_SHAPE);
    if (tew->rank != 2 || tew->stride[1] != 1 || (int64_t)tew->shape[1] < top_k)
        return R4D_NO(RAD_E_SHAPE);
    const int64_t M_ew = (int64_t)tew->shape[0];
    const int64_t M    = std::min<int64_t>(M_ew, (int64_t)r4d_geti_or(a, "M", M_ew));
    const uint32_t lat_wpr = (uint32_t)(n >> 3);
    if (M < 1 || M > 64 || M * (int64_t)lat_wpr > in->slot16) return R4D_NO(RAD_E_SHAPE);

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

    const bool use_rpb8 = (n == (int64_t)kNanoLatN && M >= 5);
    const uint32_t rpb  = use_rpb8 ? 8u : 4u;
    const uint32_t cap_nbw = (uint32_t)in->max_blocks;
    const uint32_t nblk = (uint32_t)((M + (int64_t)rpb - 1L) / (int64_t)rpb);
    if (nblk < 1u || nblk > cap_nbw) return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;
    const NemoArNrankPeerTab* const pt = arn_ptab(in);
    const int4* const mb = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const int64_t gate  = arn_link_gate(a);
    const int64_t early = in->host ? 0L : gate;
    long long* const lg_ptr    = early ? reinterpret_cast<long long*>(early) : nullptr;
    unsigned int* const gc_ptr = early ? (sq + 2u * cap_nbw) : nullptr;

    int rc = RAD_OK;
#define ARN_LAT_EMIT(NL_, WS_, RPB_, SUB_, CH_) \
    rc = R4D_EMIT(st, (ar_nrank_moe_gather_rmsnorm_had_quant_i8g_kernel<NL_, WS_, RPB_, SUB_, CH_>), \
                  dim3(nblk), dim3((RPB_) * (uint32_t)((NL_) >> 3)), 0, \
                  (const uint16_t*)tedn->data, (const float*)tew->data, \
                  (const int32_t*)tsor->data, (const float*)tw->data, \
                  (int8_t*)tq->data, (float*)ts8->data, xoptr, \
                  (uint32_t)M, (uint32_t)top_k, eps, \
                  (int64_t)tedn->stride[0], (int64_t)tew->stride[0], \
                  (int64_t)tq->stride[0], (int64_t)ts8->stride[0], xo_ld, \
                  pt, mb, mfl, sq, lg_ptr, gc_ptr, (size_t)in->slot16, cap_nbw, in->rank)
#define ARN_LAT_DISPATCH(NL_, RPB_) do { \
    if (in->world == 4) { \
        if (grp == 256) { if (ch) ARN_LAT_EMIT(NL_, 4, RPB_, 2, r4dchain); else ARN_LAT_EMIT(NL_, 4, RPB_, 2, R4dUnchained); } \
        else            { if (ch) ARN_LAT_EMIT(NL_, 4, RPB_, 1, r4dchain); else ARN_LAT_EMIT(NL_, 4, RPB_, 1, R4dUnchained); } \
    } else { \
        if (grp == 256) { if (ch) ARN_LAT_EMIT(NL_, 8, RPB_, 2, r4dchain); else ARN_LAT_EMIT(NL_, 8, RPB_, 2, R4dUnchained); } \
        else            { if (ch) ARN_LAT_EMIT(NL_, 8, RPB_, 1, r4dchain); else ARN_LAT_EMIT(NL_, 8, RPB_, 1, R4dUnchained); } \
    } \
} while (0)
    if (n == (int64_t)kNanoLatN) {
        if (use_rpb8) ARN_LAT_DISPATCH(768, 8);
        else          ARN_LAT_DISPATCH(768, 4);
    } else {
        ARN_LAT_DISPATCH(1536, 4);
    }
#undef ARN_LAT_DISPATCH
#undef ARN_LAT_EMIT
    if (rc != RAD_OK) return rc;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_nemo_ar_nrank_wres_write_read_moe_gather_i8g(const RadArgs* a, RadStream s) {
    NemoArNrankInst* in = static_cast<NemoArNrankInst*>(a->instance);
    if (!in || !in->peer_tab || !in->my_scratch) return R4D_NO(RAD_E_STATE);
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
    const int64_t n       = (int64_t)r4d_geti_or(a, "n", (int64_t)tu->shape[1]);
    const int64_t n_lat   = (int64_t)r4d_geti_or(a, "n_lat", (int64_t)tedn->shape[1]);
    const int64_t top_k   = (int64_t)r4d_geti_or(a, "top_k", 10);
    const int  ns      = (int)r4d_geti_or(a, "streams", 3);
    const int64_t grp     = (int64_t)r4d_geti_or(a, "group", 256);
    const int64_t lat_grp = (int64_t)r4d_geti_or(a, "lat_group", 256);
    const float mf     = (float)r4d_getf(a, "max_forget", 0.1);
    const float eps    = (float)r4d_getf(a, "eps", 1e-5);
    const float leps   = (float)r4d_getf(a, "lat_eps", 1e-5);

    const bool shape_ok = (n == (int64_t)kNanoN && n_lat == (int64_t)kNanoLatN) ||
                          (n == (int64_t)kFlashN && n_lat == (int64_t)kLatN);
    if (M < 1 || M > 64 || !shape_ok ||
        top_k < 1 || top_k > (int64_t)kLatMaxTopK || ns < 1 || ns > kMaxStreams ||
        (grp != 128 && grp != 256) || (lat_grp != 128 && lat_grp != 256))
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t wpr_tot = (uint32_t)((n + n_lat) >> 3);
    const uint32_t cap_nbw = (uint32_t)in->max_blocks;
    const uint32_t chain_cap = (ch && !arn_chain_unbounded()) ? arn_pack_max_blks((int)n) : cap_nbw;
    uint32_t max_nb = std::min<uint32_t>(chain_cap,
                                         std::min<uint32_t>(cap_nbw, (uint32_t)arn_max_blocks_cfg()));
    if (in->slot16 < (int64_t)wpr_tot) return R4D_NO(RAD_E_SHAPE);
    max_nb = std::min<uint32_t>(max_nb, (uint32_t)(in->slot16 / (int64_t)wpr_tot));
    const uint32_t nblk = std::min<uint32_t>((uint32_t)M, std::max<uint32_t>(1u, max_nb));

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
    if (arn_coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        arn_coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK ||
        arn_coef_ok(tr1, ns, &r1_bf16, &r1_st) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);

    const hipStream_t st = (hipStream_t)s;
    const NemoArNrankPeerTab* const pt = arn_ptab(in);
    const int4* const mb = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const int64_t gate  = arn_link_gate(a);
    const int64_t early = in->host ? 0L : gate;
    long long* const lg_ptr    = early ? reinterpret_cast<long long*>(early) : nullptr;
    unsigned int* const gc_ptr = early ? (sq + 2u * cap_nbw) : nullptr;

    ArnPackKargs ka{};
    std::memset(&ka, 0, sizeof(ka));
    ka.u = (const uint16_t*)tu->data; ka.wl = twl->data; ka.rl = trl->data;
    ka.S = (uint16_t*)ts->data; ka.r1_l = tr1->data; ka.w1_g = (const float*)tw1->data;
    ka.q8_1 = (int8_t*)tq1->data; ka.s8_1 = (float*)tc1->data; ka.x_1 = x1ptr;
    ka.edn = (const uint16_t*)tedn->data; ka.ew = (const float*)tew->data;
    ka.sorted = (const int32_t*)tsor->data; ka.w_lnorm = (const float*)twln->data;
    ka.ln_q8 = (int8_t*)tlnq->data; ka.ln_s8 = (float*)tlns->data;
    ka.ptab = pt; ka.my_base = mb; ka.my_flags = mfl; ka.seq_ctrs = sq;
    ka.link_gate = lg_ptr; ka.gate_ctr = gc_ptr;
    ka.M = (uint32_t)M; ka.top_k = (uint32_t)top_k; ka.ns = ns;
    ka.u_ld = (uint32_t)tu->stride[0]; ka.s_ld = (uint32_t)ts->stride[0];
    ka.q1_ld = (uint32_t)tq1->stride[0]; ka.sc1_ld = (uint32_t)tc1->stride[0]; ka.x1_ld = (uint32_t)x1_ld;
    ka.edn_ld = (uint32_t)tedn->stride[0]; ka.ew_ld = (uint32_t)tew->stride[0];
    ka.lnq_ld = (uint32_t)tlnq->stride[0]; ka.lns_ld = (uint32_t)tlns->stride[0];
    ka.w_bf16 = w_bf16; ka.r_bf16 = r_bf16; ka.r1_bf16 = r1_bf16;
    ka.w_st = (uint32_t)w_st; ka.r_st = (uint32_t)r_st; ka.r1_st = (uint32_t)r1_st;
    ka.mf = mf; ka.eps = eps; ka.lat_eps = leps;
    ka.slot_stride16 = (uint32_t)in->slot16; ka.nbw = cap_nbw; ka.rank = in->rank;

#define ARN_PACK_EMIT(ND_, NL_, WS_, S1_, SL_, FNS_, CH_) \
    R4D_EMIT(st, (ar_nrank_wres_write_read_moe_gather_i8g_kernel<ND_, NL_, WS_, S1_, SL_, FNS_, CH_>), \
             dim3(nblk), dim3(arn_pack_thr(ND_)), 0, ka)
#define ARN_PACK_FNS(ND_, NL_, WS_, S1_, SL_, FNS_) \
    (ch ? ARN_PACK_EMIT(ND_, NL_, WS_, S1_, SL_, FNS_, r4dchain) : ARN_PACK_EMIT(ND_, NL_, WS_, S1_, SL_, FNS_, R4dUnchained))
#define ARN_PACK_SL(ND_, NL_, WS_, S1_, SL_) \
    ((ns == 3) ? ARN_PACK_FNS(ND_, NL_, WS_, S1_, SL_, 3) : ARN_PACK_FNS(ND_, NL_, WS_, S1_, SL_, 0))
#define ARN_PACK_G(ND_, NL_, WS_) \
    ((grp == 256) ? ((lat_grp == 256) ? ARN_PACK_SL(ND_, NL_, WS_, 2, 2) : ARN_PACK_SL(ND_, NL_, WS_, 2, 1)) \
                  : ((lat_grp == 256) ? ARN_PACK_SL(ND_, NL_, WS_, 1, 2) : ARN_PACK_SL(ND_, NL_, WS_, 1, 1)))

    const int rc = (n == (int64_t)kNanoN)
        ? ((in->world == 4) ? ARN_PACK_G(3072, 768, 4) : ARN_PACK_G(3072, 768, 8))
        : ((in->world == 4) ? ARN_PACK_G(5632, 1536, 4) : ARN_PACK_G(5632, 1536, 8));
#undef ARN_PACK_G
#undef ARN_PACK_SL
#undef ARN_PACK_FNS
#undef ARN_PACK_EMIT
    if (rc != RAD_OK) return rc;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_nemo_sdsa_tp_q_exchange(const RadArgs* a, RadStream s) {
    NemoArNrankInst* in = static_cast<NemoArNrankInst*>(a->instance);
    if (!in || !in->peer_tab || !in->my_scratch) return R4D_NO(RAD_E_STATE);
    if (a->n_t < 2) return R4D_NO(RAD_E_INVAL);

    const RadTensor* tqin = r4d_opt(a, 0);
    const RadTensor* tqsh = r4d_opt(a, 1);
    if (!tqin || !tqsh || !tqin->data || !tqsh->data) return R4D_NO(RAD_E_INVAL);
    if (tqin->dtype != RAD_BF16 || tqsh->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t = (int64_t)tqin->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t lq  = (int64_t)r4d_geti_or(a, "local_q", (in->world == 8) ? 1024 : 2048);
    if (M < 2 || lq < 256 || (lq % 256) != 0) return R4D_NO(RAD_E_SHAPE);

    int64_t my_r0 = 0, my_rn = 0;
    nrank_row_slice(M, in->world, in->rank, &my_r0, &my_rn);
    const int64_t wpr = lq >> 3;
    const int64_t max_rn_chunk = in->slot16 / wpr;
    if (max_rn_chunk < 1L) return R4D_NO(RAD_E_SHAPE);

    if (tqin->rank != 2 || tqin->stride[1] != 1 || (int64_t)tqin->shape[0] < M ||
        (int64_t)tqin->shape[1] < lq || ((uintptr_t)tqin->data & 15u) || (tqin->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (tqsh->rank != 2 || tqsh->stride[1] != 1 || (int64_t)tqsh->shape[0] < my_rn ||
        (int64_t)tqsh->shape[1] < (int64_t)in->world * lq ||
        ((uintptr_t)tqsh->data & 15u) || (tqsh->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const int64_t max_rn = (M + in->world - 1) / in->world;
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t cap_nbw = (uint32_t)in->max_blocks;
    const uint32_t lim_nb  = (ch && !arn_chain_unbounded()) ? kLoopMaxBlks : cap_nbw;
    const uint32_t max_nb  = std::min<uint32_t>(lim_nb,
                                                std::min<uint32_t>(cap_nbw, (uint32_t)arn_max_blocks_cfg()));
    const uint32_t nb = std::min<uint32_t>(max_nb, std::max<uint32_t>(1u, (uint32_t)max_rn));
    const hipStream_t st = (hipStream_t)s;
    const NemoArNrankPeerTab* const pt = arn_ptab(in);
    const int4* const mb = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);

#define ARN_QEX_EMIT(WS_, CH_) \
    R4D_EMIT(st, (sdsa_tp_nrank_q_exchange_kernel<WS_, CH_>), dim3(nb), dim3(kLoopThr), 0, \
             (const uint16_t*)tqin->data, (uint16_t*)tqsh->data, \
             (uint32_t)M, (uint32_t)lq, (uint32_t)max_rn_chunk, \
             (int64_t)tqin->stride[0], (int64_t)tqsh->stride[0], \
             pt, mb, mfl, sq, (size_t)in->slot16, cap_nbw, in->rank)
    if (in->world == 4) return ch ? ARN_QEX_EMIT(4, r4dchain) : ARN_QEX_EMIT(4, R4dUnchained);
    return ch ? ARN_QEX_EMIT(8, r4dchain) : ARN_QEX_EMIT(8, R4dUnchained);
#undef ARN_QEX_EMIT
}

extern "C" int r4d_rad_nemo_sdsa_tp_o_exchange_i8g(const RadArgs* a, RadStream s) {
    NemoArNrankInst* in = static_cast<NemoArNrankInst*>(a->instance);
    if (!in || !in->peer_tab || !in->my_scratch) return R4D_NO(RAD_E_STATE);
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
    const int64_t lq  = (int64_t)r4d_geti_or(a, "local_q", (in->world == 8) ? 1024 : 2048);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    if (M < 2 || lq < 256 || (lq % 256) != 0 || (grp != 128 && grp != 256))
        return R4D_NO(RAD_E_SHAPE);

    const int64_t ng     = lq / grp;
    const int64_t rwords = (lq >> 4) + (ng >> 2);
    if ((ng & 3) != 0) return R4D_NO(RAD_E_SHAPE);
    const int64_t max_rn_chunk = in->slot16 / rwords;
    if (max_rn_chunk < 1L) return R4D_NO(RAD_E_SHAPE);

    int64_t my_r0 = 0, my_rn = 0;
    nrank_row_slice(M, in->world, in->rank, &my_r0, &my_rn);
    if (toq->rank != 2 || tos->rank != 2 || taq->rank != 2 || tas->rank != 2 ||
        toq->stride[1] != 1 || tos->stride[1] != 1 || taq->stride[1] != 1 || tas->stride[1] != 1 ||
        (int64_t)toq->shape[0] < my_rn || (int64_t)toq->shape[1] < (int64_t)in->world * lq ||
        (int64_t)tos->shape[0] < my_rn || (int64_t)tos->shape[1] < (int64_t)in->world * ng ||
        (int64_t)taq->shape[0] < M || (int64_t)taq->shape[1] < lq ||
        (int64_t)tas->shape[0] < M || (int64_t)tas->shape[1] < ng ||
        ((uintptr_t)toq->data & 15u) || ((uintptr_t)tos->data & 15u) ||
        ((uintptr_t)taq->data & 15u) || ((uintptr_t)tas->data & 15u) ||
        (toq->stride[0] & 15) || (tos->stride[0] & 3) ||
        (taq->stride[0] & 15) || (tas->stride[0] & 3))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const int64_t max_rn = (M + in->world - 1) / in->world;
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t cap_nbw = (uint32_t)in->max_blocks;
    const uint32_t lim_nb  = (ch && !arn_chain_unbounded()) ? kLoopMaxBlks : cap_nbw;
    const uint32_t max_nb  = std::min<uint32_t>(lim_nb,
                                                std::min<uint32_t>(cap_nbw, (uint32_t)arn_max_blocks_cfg()));
    const uint32_t nb = std::min<uint32_t>(max_nb, std::max<uint32_t>(1u, (uint32_t)max_rn));
    const hipStream_t st = (hipStream_t)s;
    const NemoArNrankPeerTab* const pt = arn_ptab(in);
    const int4* const mb = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);

#define ARN_OEX_EMIT(WS_, CH_) \
    R4D_EMIT(st, (sdsa_tp_nrank_o_exchange_i8g_kernel<WS_, CH_>), dim3(nb), dim3(kLoopThr), 0, \
             (const int8_t*)toq->data, (const float*)tos->data, \
             (int8_t*)taq->data, (float*)tas->data, \
             (uint32_t)M, (uint32_t)lq, (uint32_t)ng, (uint32_t)max_rn_chunk, \
             (int64_t)toq->stride[0], (int64_t)tos->stride[0], \
             (int64_t)taq->stride[0], (int64_t)tas->stride[0], \
             pt, mb, mfl, sq, (size_t)in->slot16, cap_nbw, in->rank)
    if (in->world == 4) return ch ? ARN_OEX_EMIT(4, r4dchain) : ARN_OEX_EMIT(4, R4dUnchained);
    return ch ? ARN_OEX_EMIT(8, r4dchain) : ARN_OEX_EMIT(8, R4dUnchained);
#undef ARN_OEX_EMIT
}

extern "C" int r4d_rad_nemo_mtp_ar_nrank_enorm_hnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    NemoArNrankInst* in = static_cast<NemoArNrankInst*>(a->instance);
    if (!in || !in->peer_tab || !in->my_scratch) return R4D_NO(RAD_E_STATE);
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

    const int64_t n   = (int64_t)r4d_geti_or(a, "n", (int64_t)temb->shape[1]);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const int shard_rank = (int)r4d_geti_or(a, "shard_rank", -1);
    const int64_t M   = std::min<int64_t>((int64_t)temb->shape[0], (int64_t)r4d_geti_or(a, "M", (int64_t)temb->shape[0]));
    if ((n != (int64_t)kNanoN && n != (int64_t)kFlashN) || (grp != 128 && grp != 256) ||
        shard_rank < -1 || shard_rank >= in->world || M < 1 || M > 64)
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t wpr = arn_trunk_wpr((int)n);
    const uint32_t cap_nbw = (uint32_t)in->max_blocks;
    const uint32_t gy = (shard_rank >= 0) ? 1u : 2u;
    const uint32_t chain_cap = (ch && !arn_chain_unbounded())
        ? (arn_trunk_max_blks((int)n) / gy) : cap_nbw;
    uint32_t max_nb = std::min<uint32_t>(chain_cap,
                                         std::min<uint32_t>(cap_nbw, (uint32_t)arn_max_blocks_cfg()));
    if (in->slot16 < (int64_t)wpr) return R4D_NO(RAD_E_SHAPE);
    max_nb = std::min<uint32_t>(max_nb, (uint32_t)(in->slot16 / (int64_t)wpr));
    const uint32_t nblk = std::min<uint32_t>((uint32_t)M, std::max<uint32_t>(1u, max_nb));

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

    const hipStream_t st = (hipStream_t)s;
    const NemoArNrankPeerTab* const pt = arn_ptab(in);
    const int4* const mb = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);

#define ARN_EH_EMIT(ND_, WS_, SUB_, CH_) \
    R4D_EMIT(st, (mtp_ar_nrank_enorm_hnorm_had_quant_i8g_kernel<ND_, WS_, SUB_, CH_>), \
             dim3(nblk * gy), dim3(arn_trunk_thr(ND_)), 0, \
             (const uint16_t*)temb->data, (const uint16_t*)thid->data, \
             (const float*)ten->data, (const float*)thn->data, \
             (int8_t*)tq->data, (float*)ts->data, (uint32_t)M, \
             (int64_t)temb->stride[0], (int64_t)thid->stride[0], (int64_t)tq->stride[0], (int64_t)ts->stride[0], \
             eps, shard_rank, pt, mb, mfl, sq, (size_t)in->slot16, cap_nbw, in->rank)
#define ARN_EH_DISPATCH(ND_) do { \
    if (in->world == 4) { \
        if (grp == 256) return ch ? ARN_EH_EMIT(ND_, 4, 2, r4dchain) : ARN_EH_EMIT(ND_, 4, 2, R4dUnchained); \
        return ch ? ARN_EH_EMIT(ND_, 4, 1, r4dchain) : ARN_EH_EMIT(ND_, 4, 1, R4dUnchained); \
    } \
    if (grp == 256) return ch ? ARN_EH_EMIT(ND_, 8, 2, r4dchain) : ARN_EH_EMIT(ND_, 8, 2, R4dUnchained); \
    return ch ? ARN_EH_EMIT(ND_, 8, 1, r4dchain) : ARN_EH_EMIT(ND_, 8, 1, R4dUnchained); \
} while (0)
    if (n == (int64_t)kNanoN) ARN_EH_DISPATCH(3072);
    ARN_EH_DISPATCH(5632);
#undef ARN_EH_DISPATCH
#undef ARN_EH_EMIT
}

extern "C" int r4d_rad_nemo_mtp_ar_nrank_join_norm_had_quant_i8g(const RadArgs* a, RadStream s) {
    NemoArNrankInst* in = static_cast<NemoArNrankInst*>(a->instance);
    if (!in || !in->peer_tab || !in->my_scratch) return R4D_NO(RAD_E_STATE);
    if (a->n_t < 7) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tx0  = r4d_opt(a, 0);
    const RadTensor* tbr  = r4d_opt(a, 1);
    const RadTensor* tids = r4d_opt(a, 2);
    const RadTensor* tfn  = r4d_opt(a, 3);
    const RadTensor* tr1  = r4d_opt(a, 4);
    const RadTensor* tfq  = r4d_opt(a, 5);
    const RadTensor* tfs  = r4d_opt(a, 6);
    const RadTensor* tfx  = (a->n_t > 7) ? r4d_opt(a, 7) : nullptr;
    if (!tx0 || !tbr || !tfn || !tr1 || !tfq || !tfs ||
        !tx0->data || !tbr->data || !tfn->data || !tr1->data || !tfq->data || !tfs->data)
        return R4D_NO(RAD_E_INVAL);
    if (tx0->dtype != RAD_BF16 || tbr->dtype != RAD_BF16 || tr1->dtype != RAD_BF16 ||
        tfn->dtype != RAD_F32 || tfq->dtype != RAD_I8 || tfs->dtype != RAD_F32 ||
        (tids && tids->data && tids->dtype != RAD_I32) ||
        (tfx && tfx->data && tfx->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t n    = (int64_t)r4d_geti_or(a, "n", (int64_t)tr1->shape[1]);
    const int64_t grp  = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const int64_t M_r1 = (int64_t)tr1->shape[0];
    const int64_t M    = std::min<int64_t>(M_r1, (int64_t)r4d_geti_or(a, "M", M_r1));
    if ((n != (int64_t)kNanoN && n != (int64_t)kFlashN) || (grp != 128 && grp != 256) || M < 1 || M > 64)
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t wpr = arn_trunk_wpr((int)n);
    const uint32_t cap_nbw = (uint32_t)in->max_blocks;
    const uint32_t chain_cap = (ch && !arn_chain_unbounded()) ? arn_trunk_max_blks((int)n) : cap_nbw;
    uint32_t max_nb = std::min<uint32_t>(chain_cap,
                                         std::min<uint32_t>(cap_nbw, (uint32_t)arn_max_blocks_cfg()));
    if (in->slot16 < (int64_t)wpr) return R4D_NO(RAD_E_SHAPE);
    max_nb = std::min<uint32_t>(max_nb, (uint32_t)(in->slot16 / (int64_t)wpr));
    const uint32_t nblk = std::min<uint32_t>((uint32_t)M, std::max<uint32_t>(1u, max_nb));

    if (tx0->rank != 2 || tbr->rank != 2 || tr1->rank != 2 || tfq->rank != 2 || tfs->rank != 2 ||
        tx0->stride[1] != 1 || tbr->stride[1] != 1 || tr1->stride[1] != 1 ||
        tfq->stride[1] != 1 || tfs->stride[1] != 1 ||
        (int64_t)tx0->shape[1] < n || (int64_t)tbr->shape[1] < n || (int64_t)tr1->shape[1] < n ||
        (int64_t)tfq->shape[1] < n || (int64_t)tfs->shape[1] < n / grp ||
        r4d_numel(tfn) < n ||
        ((uintptr_t)tx0->data & 15u) || ((uintptr_t)tbr->data & 15u) || ((uintptr_t)tr1->data & 15u) ||
        ((uintptr_t)tfn->data & 15u) || ((uintptr_t)tfq->data & 7u) ||
        (tx0->stride[0] & 7) || (tbr->stride[0] & 7) || (tr1->stride[0] & 7) ||
        (tfq->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);

    uint16_t* fx_p = (tfx && tfx->data) ? (uint16_t*)tfx->data : nullptr;
    int64_t fx_ld = 0;
    if (fx_p) {
        if (tfx->rank != 2 || tfx->stride[1] != 1 || (int64_t)tfx->shape[1] < n ||
            ((uintptr_t)fx_p & 15u) || (tfx->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        fx_ld = (int64_t)tfx->stride[0];
    }
    const int32_t* ids_p = (tids && tids->data) ? (const int32_t*)tids->data : nullptr;
    if (ids_p && (r4d_numel(tids) < M || !r4d_contig(tids))) return R4D_NO(RAD_E_SHAPE);

    const hipStream_t st = (hipStream_t)s;
    const NemoArNrankPeerTab* const pt = arn_ptab(in);
    const int4* const mb = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);

#define ARN_JN_EMIT(ND_, WS_, SUB_, CH_) \
    R4D_EMIT(st, (mtp_ar_nrank_join_norm_had_quant_i8g_kernel<ND_, WS_, SUB_, false, CH_>), \
             dim3(nblk), dim3(arn_trunk_thr(ND_)), 0, \
             (const uint16_t*)tx0->data, (const uint16_t*)tbr->data, ids_p, \
             (const float*)tfn->data, (const float*)nullptr, \
             (uint16_t*)tr1->data, \
             (int8_t*)tfq->data, (float*)tfs->data, fx_p, \
             (int8_t*)nullptr, (float*)nullptr, (uint16_t*)nullptr, \
             (uint32_t)M, \
             (int64_t)tx0->stride[0], (int64_t)tbr->stride[0], (int64_t)tr1->stride[0], \
             (int64_t)tfq->stride[0], (int64_t)tfs->stride[0], fx_ld, \
             0L, 0L, 0L, eps, \
             pt, mb, mfl, sq, (size_t)in->slot16, cap_nbw, in->rank)
#define ARN_JN_DISPATCH(ND_) do { \
    if (in->world == 4) { \
        if (grp == 256) return ch ? ARN_JN_EMIT(ND_, 4, 2, r4dchain) : ARN_JN_EMIT(ND_, 4, 2, R4dUnchained); \
        return ch ? ARN_JN_EMIT(ND_, 4, 1, r4dchain) : ARN_JN_EMIT(ND_, 4, 1, R4dUnchained); \
    } \
    if (grp == 256) return ch ? ARN_JN_EMIT(ND_, 8, 2, r4dchain) : ARN_JN_EMIT(ND_, 8, 2, R4dUnchained); \
    return ch ? ARN_JN_EMIT(ND_, 8, 1, r4dchain) : ARN_JN_EMIT(ND_, 8, 1, R4dUnchained); \
} while (0)
    if (n == (int64_t)kNanoN) ARN_JN_DISPATCH(3072);
    ARN_JN_DISPATCH(5632);
#undef ARN_JN_DISPATCH
#undef ARN_JN_EMIT
}

extern "C" int r4d_rad_nemo_mtp_ar_nrank_join_dual_norm_had_quant_i8g(const RadArgs* a, RadStream s) {
    NemoArNrankInst* in = static_cast<NemoArNrankInst*>(a->instance);
    if (!in || !in->peer_tab || !in->my_scratch) return R4D_NO(RAD_E_STATE);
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

    const int64_t n    = (int64_t)r4d_geti_or(a, "n", (int64_t)tr1->shape[1]);
    const int64_t grp  = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const int64_t M_r1 = (int64_t)tr1->shape[0];
    const int64_t M    = std::min<int64_t>(M_r1, (int64_t)r4d_geti_or(a, "M", M_r1));
    if ((n != (int64_t)kNanoN && n != (int64_t)kFlashN) || (grp != 128 && grp != 256) || M < 1 || M > 64)
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t wpr = arn_trunk_wpr((int)n);
    const uint32_t cap_nbw = (uint32_t)in->max_blocks;
    const uint32_t chain_cap = (ch && !arn_chain_unbounded()) ? arn_trunk_max_blks((int)n) : cap_nbw;
    uint32_t max_nb = std::min<uint32_t>(chain_cap,
                                         std::min<uint32_t>(cap_nbw, (uint32_t)arn_max_blocks_cfg()));
    if (in->slot16 < (int64_t)wpr) return R4D_NO(RAD_E_SHAPE);
    max_nb = std::min<uint32_t>(max_nb, (uint32_t)(in->slot16 / (int64_t)wpr));
    const uint32_t nblk = std::min<uint32_t>((uint32_t)M, std::max<uint32_t>(1u, max_nb));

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

    const hipStream_t st = (hipStream_t)s;
    const NemoArNrankPeerTab* const pt = arn_ptab(in);
    const int4* const mb = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);

#define ARN_JND_EMIT(ND_, WS_, SUB_, CH_) \
    R4D_EMIT(st, (mtp_ar_nrank_join_norm_had_quant_i8g_kernel<ND_, WS_, SUB_, true, CH_>), \
             dim3(nblk), dim3(arn_trunk_thr(ND_)), 0, \
             (const uint16_t*)tx0->data, (const uint16_t*)tbr->data, ids_p, \
             (const float*)tfn->data, (const float*)tsn->data, \
             (uint16_t*)tr1->data, \
             (int8_t*)tfq->data, (float*)tfs->data, fx_p, \
             (int8_t*)trq->data, (float*)trs->data, rx_p, \
             (uint32_t)M, \
             (int64_t)tx0->stride[0], (int64_t)tbr->stride[0], (int64_t)tr1->stride[0], \
             (int64_t)tfq->stride[0], (int64_t)tfs->stride[0], fx_ld, \
             (int64_t)trq->stride[0], (int64_t)trs->stride[0], rx_ld, eps, \
             pt, mb, mfl, sq, (size_t)in->slot16, cap_nbw, in->rank)
#define ARN_JND_DISPATCH(ND_) do { \
    if (in->world == 4) { \
        if (grp == 256) return ch ? ARN_JND_EMIT(ND_, 4, 2, r4dchain) : ARN_JND_EMIT(ND_, 4, 2, R4dUnchained); \
        return ch ? ARN_JND_EMIT(ND_, 4, 1, r4dchain) : ARN_JND_EMIT(ND_, 4, 1, R4dUnchained); \
    } \
    if (grp == 256) return ch ? ARN_JND_EMIT(ND_, 8, 2, r4dchain) : ARN_JND_EMIT(ND_, 8, 2, R4dUnchained); \
    return ch ? ARN_JND_EMIT(ND_, 8, 1, r4dchain) : ARN_JND_EMIT(ND_, 8, 1, R4dUnchained); \
} while (0)
    if (n == (int64_t)kNanoN) ARN_JND_DISPATCH(3072);
    ARN_JND_DISPATCH(5632);
#undef ARN_JND_DISPATCH
#undef ARN_JND_EMIT
}

extern "C" int r4d_rad_nemo_mtp_ar_nrank_add2_rmsnorm_quant_i8(const RadArgs* a, RadStream s) {
    NemoArNrankInst* in = static_cast<NemoArNrankInst*>(a->instance);
    if (!in || !in->peer_tab || !in->my_scratch) return R4D_NO(RAD_E_STATE);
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

    const int64_t n   = (int64_t)r4d_geti_or(a, "n", (int64_t)tsout->shape[1]);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 128);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const int red_u2 = (int)(r4d_geti_or(a, "reduce_u2", 0) != 0);
    const int64_t M_s = (int64_t)tsout->shape[0];
    const int64_t M   = std::min<int64_t>(M_s, (int64_t)r4d_geti_or(a, "M", M_s));
    if ((n != (int64_t)kNanoN && n != (int64_t)kFlashN) || grp != 128 || M < 1 || M > 64)
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t wpr = arn_trunk_wpr((int)n);
    const uint32_t cap_nbw = (uint32_t)in->max_blocks;
    const uint32_t chain_cap = (ch && !arn_chain_unbounded()) ? arn_trunk_max_blks((int)n) : cap_nbw;
    uint32_t max_nb = std::min<uint32_t>(chain_cap,
                                         std::min<uint32_t>(cap_nbw, (uint32_t)arn_max_blocks_cfg()));
    if (in->slot16 < (int64_t)wpr) return R4D_NO(RAD_E_SHAPE);
    max_nb = std::min<uint32_t>(max_nb, (uint32_t)(in->slot16 / (int64_t)wpr));
    const uint32_t nblk = std::min<uint32_t>((uint32_t)M, std::max<uint32_t>(1u, max_nb));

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
    const hipStream_t st = (hipStream_t)s;
    const NemoArNrankPeerTab* const pt = arn_ptab(in);
    const int4* const mb = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);

#define ARN_HD_EMIT(ND_, WS_, CH_) \
    R4D_EMIT(st, (mtp_ar_nrank_add2_rmsnorm_quant_i8_kernel<ND_, WS_, CH_>), \
             dim3(nblk), dim3(arn_trunk_thr(ND_)), 0, \
             (const uint16_t*)tsout->data, (const uint16_t*)trout->data, \
             (const uint16_t*)tr1->data, (const float*)tnorm->data, \
             (uint16_t*)thid->data, (int8_t*)tdq->data, (float*)tds->data, dsum_p, \
             (uint32_t)M, (int64_t)tsout->stride[0], (int64_t)trout->stride[0], (int64_t)tr1->stride[0], \
             (int64_t)thid->stride[0], (int64_t)tdq->stride[0], ds_ld, dsum_ld, eps, red_u2, \
             pt, mb, mfl, sq, (size_t)in->slot16, cap_nbw, in->rank)
    if (n == (int64_t)kNanoN) {
        if (in->world == 4) return ch ? ARN_HD_EMIT(3072, 4, r4dchain) : ARN_HD_EMIT(3072, 4, R4dUnchained);
        return ch ? ARN_HD_EMIT(3072, 8, r4dchain) : ARN_HD_EMIT(3072, 8, R4dUnchained);
    }
    if (in->world == 4) return ch ? ARN_HD_EMIT(5632, 4, r4dchain) : ARN_HD_EMIT(5632, 4, R4dUnchained);
    return ch ? ARN_HD_EMIT(5632, 8, r4dchain) : ARN_HD_EMIT(5632, 8, R4dUnchained);
#undef ARN_HD_EMIT
}

/* =========================== 12. ar_rmsnorm_had_quant_i8g (wire=0, TP4/TP8, n in {768, 1536}) */

namespace {

struct ArnRmsHqKargs {
    uint16_t*                 x;
    uint16_t*                 res;
    const void*               w;
    int8_t*                   q8;
    float*                    s8;
    uint16_t*                 ob;
    const NemoArNrankPeerTab* ptab;
    const int4*               my_base;
    unsigned int*             my_flags;
    unsigned int*             seq_ctrs;
    long long*                link_gate;
    unsigned int*             gate_ctr;
    uint32_t                  M;
    uint32_t                  max_chunk_rows;
    uint32_t                  x_ld, res_ld, q_ld, sc_ld, ob_ld;
    float                     eps, wadd;
    uint32_t                  slot_stride16;
    unsigned int              nbw;
    int                       rank;
};
static_assert(sizeof(ArnRmsHqKargs) == 144 && (sizeof(ArnRmsHqKargs) % 8) == 0,
              "ArnRmsHqKargs tail padding must be explicit");
static_assert(sizeof(ArnRmsHqKargs) < 992, "ArnRmsHqKargs exceeds RAD_CHAIN_KARG_OFF");

/* Exact-wire N-rank AR + optional residual add + RMSNorm + FWHT128 + per-group int8 quant
 * at n in {768, 1536} (3 or 6 waves x 32 lanes x 8 elems). Overwrites x in-place with the exact
 * ascending-rank BF16 sum, updates optional residual, writes optional out_bf16, and releases
 * link_gate immediately after the final handshake. */
template <int N_LAT, int WS, bool WF32, int SUB, class CH>
__global__ __launch_bounds__((uint32_t)(N_LAT >> 3))
void ar_nrank_rmsnorm_had_quant_i8g_kernel(ArnRmsHqKargs a0) {
    static_assert(N_LAT == 768 || N_LAT == 1536, "N_LAT must be 768 or 1536");
    constexpr uint32_t kLWpr     = (uint32_t)(N_LAT >> 3); /* 96 or 192 */
    constexpr int      kLatWaves = N_LAT / 256;            /* 3 or 6 */

    if constexpr (CH::on) ARN_CHAIN_PREWAIT_FLUSH();

    __shared__ NemoArNrankPeerTab s_ptab;
    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long    s_gword;
    __shared__ float        s_ss[kLatWaves];

    const uint32_t bk   = blockIdx.x;
    const uint32_t nb   = gridDim.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    const uint32_t c0   = tid * 8u;

    arn_link_wake_ptr<WS>(a0.ptab);
    arn_ptab_preload<WS>(a0.ptab, s_ptab, tid);
    if constexpr (CH::on) r4d_chain_wait_vec();
    lds_barrier();
    if (tid == 0u) s_gword = arn_link_word(a0.link_gate, 0u);

    const uint32_t M_tot      = a0.M;
    const uint32_t chunk_step = a0.max_chunk_rows;

    for (uint32_t c_base = 0u; c_base < M_tot; c_base += chunk_step) {
        const ArnRmsHqKargs* const kp0 = arn_karg_reload<ArnRmsHqKargs>();
        const uint32_t C  = min(chunk_step, M_tot - c_base);
        const uint32_t r0 = (uint32_t)(((uint64_t)bk * C) / nb);
        const uint32_t r1 = (uint32_t)(((uint64_t)(bk + 1u) * C) / nb);
        const bool single = (r1 - r0 == 1u);

        arn_seq_take(kp0->seq_ctrs, kp0->nbw, s_seq, s_slot);
        const unsigned int sq = s_seq;
        const size_t parity   = (size_t)s_slot;
        const size_t ss16     = (size_t)kp0->slot_stride16;
        const size_t peer_off = (parity * (size_t)WS + (size_t)kp0->rank) * ss16;

        int4 self_one = make_int4(0, 0, 0, 0);
        for (uint32_t lr = r0; lr < r1; ++lr) {
            const uint32_t row = c_base + lr;
            const int4 v = *(const int4*)(kp0->x + (size_t)row * (size_t)kp0->x_ld + c0);
            if (single) self_one = v;
            const size_t ki = (size_t)lr * (size_t)kLWpr + (size_t)tid;
            arn_push_peers1<WS>(s_ptab, peer_off, ki, v);
        }

        arn_handshake<WS>(s_ptab, kp0->my_flags, bk, kp0->rank, sq);
        if (c_base + chunk_step >= M_tot)
            arn_link_landed(kp0->link_gate, (tid == 0u) ? s_gword : 0LL, kp0->gate_ctr, nb, tid);

        const ArnRmsHqKargs* const kp1 = arn_karg_reload<ArnRmsHqKargs>();
        const size_t ss16_1 = (size_t)kp1->slot_stride16;
        const int4* const my_slot = kp1->my_base + parity * (size_t)WS * ss16_1;

        for (uint32_t lr = r0; lr < r1; ++lr) {
            const uint32_t row = c_base + lr;
            const size_t ki    = (size_t)lr * (size_t)kLWpr + (size_t)tid;
            int4 self_v;
            if (single) self_v = self_one;
            else        self_v = *(const int4*)(kp1->x + (size_t)row * (size_t)kp1->x_ld + c0);
            const int4 u_sum = arn_vsum_bf16_8<WS>(my_slot, ss16_1, self_v, kp1->rank, ki);
            *(int4*)(kp1->x + (size_t)row * (size_t)kp1->x_ld + c0) = u_sum;

            float rd[8];
            arn_unpack_u4_bf16(u_sum, rd);
            if (kp1->res) {
                uint16_t* const rr = kp1->res + (size_t)row * (size_t)kp1->res_ld + c0;
                const uint4 rv = *(const uint4*)rr;
                const uint32_t rw[4] = { rv.x, rv.y, rv.z, rv.w };
                uint32_t ro[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint16_t h0 = arn_rne_bf16(arn_bf_f32((uint16_t)rw[q]) + rd[2 * q]);
                    const uint16_t h1 = arn_rne_bf16(arn_bf_f32((uint16_t)(rw[q] >> 16)) + rd[2 * q + 1]);
                    ro[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                    rd[2 * q]     = arn_bf_f32(h0);
                    rd[2 * q + 1] = arn_bf_f32(h1);
                }
                *(uint4*)rr = make_uint4(ro[0], ro[1], ro[2], ro[3]);
            }

            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) ss = fmaf(rd[j], rd[j], ss);
            ss = arn_wave_sum_f(ss);
            if (lane == 0) s_ss[wave] = ss;
            lds_barrier();
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < kLatWaves; ++w) tot += s_ss[w];
            const float rs = rsqrtf(tot * (1.0f / (float)N_LAT) + kp1->eps);

            float gw[8];
            const float wadd = kp1->wadd;
            if constexpr (WF32) {
                const float4 g0 = *(const float4*)((const float*)kp1->w + c0);
                const float4 g1 = *(const float4*)((const float*)kp1->w + c0 + 4u);
                gw[0] = g0.x + wadd; gw[1] = g0.y + wadd;
                gw[2] = g0.z + wadd; gw[3] = g0.w + wadd;
                gw[4] = g1.x + wadd; gw[5] = g1.y + wadd;
                gw[6] = g1.z + wadd; gw[7] = g1.w + wadd;
            } else {
                const uint4 gv = *(const uint4*)((const uint16_t*)kp1->w + c0);
                const uint32_t gww[4] = { gv.x, gv.y, gv.z, gv.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    gw[2 * q]     = arn_bf_f32((uint16_t)gww[q]) + wadd;
                    gw[2 * q + 1] = arn_bf_f32((uint16_t)(gww[q] >> 16)) + wadd;
                }
            }

            float v[8];
            uint16_t ob_v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint16_t hb = arn_rne_bf16((rd[j] * rs) * gw[j]);
                ob_v[j] = hb;
                v[j]    = arn_bf_f32(hb);
            }
            if (kp1->ob) {
                *(uint4*)(kp1->ob + (size_t)row * (size_t)kp1->ob_ld + c0) = make_uint4(
                    (uint32_t)ob_v[0] | ((uint32_t)ob_v[1] << 16),
                    (uint32_t)ob_v[2] | ((uint32_t)ob_v[3] << 16),
                    (uint32_t)ob_v[4] | ((uint32_t)ob_v[5] << 16),
                    (uint32_t)ob_v[6] | ((uint32_t)ob_v[7] << 16));
            }
            arn_fwht128_8(v, lane);
            float mx = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[j]));
            mx = (SUB == 2) ? r4d_wave_max(mx) : r4d_xor_max<16>(mx);
            const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
            const float inv = 1.0f / sc;
            if constexpr (SUB == 2) {
                if (lane == 0) kp1->s8[(size_t)row * (size_t)kp1->sc_ld + (uint32_t)wave] = sc;
            } else {
                if ((lane & 15) == 0)
                    kp1->s8[(size_t)row * (size_t)kp1->sc_ld + (uint32_t)(wave * 2 + (lane >> 4))] = sc;
            }
            const uint32_t pk0 = q8_pack4<true>(v[0], v[1], v[2], v[3], inv);
            const uint32_t pk1 = q8_pack4<true>(v[4], v[5], v[6], v[7], inv);
            *(uint2*)(kp1->q8 + (size_t)row * (size_t)kp1->q_ld + c0) = make_uint2(pk0, pk1);
            if (lr + 1u < r1) lds_barrier();
        }
        if (c_base + chunk_step < M_tot) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace */

extern "C" int r4d_rad_nemo_ar_nrank_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    NemoArNrankInst* in = static_cast<NemoArNrankInst*>(a->instance);
    if (!in || !in->peer_tab || !in->my_scratch) return R4D_NO(RAD_E_STATE);
    if (in->world != 4 && in->world != 8) return R4D_NO(RAD_E_SHAPE);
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

    const int64_t n     = (int64_t)r4d_geti_or(a, "n", (int64_t)tx->shape[1]);
    const int64_t grp   = (int64_t)r4d_geti_or(a, "group", 128);
    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    if ((n != (int64_t)kNanoLatN && n != (int64_t)kLatN) || (grp != 128 && grp != 256))
        return R4D_NO(RAD_E_SHAPE);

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

    uint32_t res_ld = 0u;
    if (res_ptr) {
        if (trs->rank != 2 || trs->stride[1] != 1 || (int64_t)trs->shape[0] < M ||
            (int64_t)trs->shape[1] < n)
            return R4D_NO(RAD_E_SHAPE);
        if (((uintptr_t)res_ptr & 15u) || (trs->stride[0] & 7)) return R4D_NO(RAD_E_ALIGN);
        res_ld = (uint32_t)trs->stride[0];
    }
    uint32_t ob_ld = 0u;
    if (ob_ptr) {
        if (tob->rank != 2 || tob->stride[1] != 1 || (int64_t)tob->shape[0] < M ||
            (int64_t)tob->shape[1] < n)
            return R4D_NO(RAD_E_SHAPE);
        if (((uintptr_t)ob_ptr & 15u) || (tob->stride[0] & 7)) return R4D_NO(RAD_E_ALIGN);
        ob_ld = (uint32_t)tob->stride[0];
    }

    const uint32_t lat_wpr   = (uint32_t)(n >> 3);
    const uint32_t lat_waves = (uint32_t)(n / 256);
    const int64_t max_chunk_rows = in->slot16 / (int64_t)lat_wpr;
    if (max_chunk_rows < 1L) return R4D_NO(RAD_E_SCRATCH);

    const int overlap = (r4d_geti_or(a, "overlap", 0) != 0) ? 1 : 0;
    const uint32_t cap_nbw = (uint32_t)in->max_blocks;
    uint32_t max_nb = std::min<uint32_t>(32u,
                                         std::min<uint32_t>(cap_nbw, (uint32_t)arn_max_blocks_cfg()));
    if (overlap && max_nb > 8u) max_nb = 8u; /* 8 * (3|6) = 24|48 waves for prefill overlap */
    const uint32_t first_c = (uint32_t)std::min<int64_t>(M, max_chunk_rows);
    const uint32_t nblk = std::min<uint32_t>(first_c, std::max<uint32_t>(1u, max_nb));

    const bool ch    = (r4d_geti_or(a, "chain", 0) != 0) &&
                       (arn_chain_unbounded() || (nblk * lat_waves <= 384u));
    const bool wf32  = (tw->dtype == RAD_F32);
    const hipStream_t st = (hipStream_t)s;
    const NemoArNrankPeerTab* const pt = arn_ptab(in);
    const int4* const mb = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const int64_t gate  = arn_link_gate(a);
    const int64_t early = in->host ? 0L : gate;
    long long* const lg_ptr    = early ? reinterpret_cast<long long*>(early) : nullptr;
    unsigned int* const gc_ptr = early ? (sq + 2u * cap_nbw) : nullptr;

    ArnRmsHqKargs ka{};
    std::memset(&ka, 0, sizeof(ka));
    ka.x = (uint16_t*)tx->data; ka.res = res_ptr; ka.w = tw->data;
    ka.q8 = (int8_t*)tq->data; ka.s8 = (float*)ts8->data; ka.ob = ob_ptr;
    ka.ptab = pt; ka.my_base = mb; ka.my_flags = mfl; ka.seq_ctrs = sq;
    ka.link_gate = lg_ptr; ka.gate_ctr = gc_ptr;
    ka.M = (uint32_t)M; ka.max_chunk_rows = (uint32_t)max_chunk_rows;
    ka.x_ld = (uint32_t)tx->stride[0]; ka.res_ld = res_ld;
    ka.q_ld = (uint32_t)tq->stride[0]; ka.sc_ld = (uint32_t)ts8->stride[0]; ka.ob_ld = ob_ld;
    ka.eps = eps; ka.wadd = wadd;
    ka.slot_stride16 = (uint32_t)in->slot16; ka.nbw = cap_nbw; ka.rank = in->rank;

    int rc = RAD_OK;
#define ARN_RMSHQ_EMIT(NL_, WS_, WF_, SUB_, CH_) \
    rc = R4D_EMIT(st, (ar_nrank_rmsnorm_had_quant_i8g_kernel<NL_, WS_, WF_, SUB_, CH_>), \
                  dim3(nblk), dim3((uint32_t)((NL_) >> 3)), 0, ka)
#define ARN_RMSHQ_C(NL_, WS_, WF_, SUB_) \
    do { if (ch) ARN_RMSHQ_EMIT(NL_, WS_, WF_, SUB_, r4dchain); \
         else    ARN_RMSHQ_EMIT(NL_, WS_, WF_, SUB_, R4dUnchained); } while (0)
#define ARN_RMSHQ_DISPATCH(NL_, WS_) do { \
    if (wf32) { \
        if (grp == 256) ARN_RMSHQ_C(NL_, WS_, true, 2); \
        else            ARN_RMSHQ_C(NL_, WS_, true, 1); \
    } else { \
        if (grp == 256) ARN_RMSHQ_C(NL_, WS_, false, 2); \
        else            ARN_RMSHQ_C(NL_, WS_, false, 1); \
    } \
} while (0)
    if (n == (int64_t)kNanoLatN) {
        if (in->world == 4) ARN_RMSHQ_DISPATCH(768, 4);
        else                ARN_RMSHQ_DISPATCH(768, 8);
    } else {
        if (in->world == 4) ARN_RMSHQ_DISPATCH(1536, 4);
        else                ARN_RMSHQ_DISPATCH(1536, 8);
    }
#undef ARN_RMSHQ_DISPATCH
#undef ARN_RMSHQ_C
#undef ARN_RMSHQ_EMIT
    if (rc != RAD_OK) return rc;
    return early ? RAD_LINK_ENDED : RAD_OK;
}
