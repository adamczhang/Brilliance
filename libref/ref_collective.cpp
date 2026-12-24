/* ref_collective.cpp -- all_reduce and all_gather on the host backend.
 *
 * At world_size 1 all_reduce is a no-op (inout) and all_gather a copy. Above 1 they rely on the
 * engine's shape: one process, one thread per rank, one address space (spec §1). A peer's buffer is
 * a pointer, so a collective is a rendezvous, a read of every rank's pointer, and a second
 * rendezvous before anyone overwrites theirs.
 *
 * This makes the host backend a fake multi-device backend, so tensor-parallel paths (sharded
 * declare, collective placement, distributed top-k) can run without an accelerator. It does not
 * test a device all-reduce's numerics.
 *
 * Reduction order is ascending rank, in f32, on every rank (libr4d's rule). Tensor-parallel ranks
 * hold replicated state that must stay bit-identical; different summation orders would drift apart
 * over a generation. -ffp-contract=off is part of the same rule (docs/OPS.md).
 *
 * exact=0 (caller accepts a lossy quantised wire) also gets the exact sum, since there is no wire;
 * the constraint only forbids handing a lossy result to a caller that asked for exact. `hops` is
 * ignored: one-shot and two-shot are the same walk when peers are pointers.
 */
#include "ref_common.h"
#include "ref_ops.h"

#include <atomic>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace ref;

namespace {

enum { REF_MAX_RANKS = 8 };

/* ------------------------------------------------------------------ Brilliance, PPC-1 (ppc4-engine)
 *
 * A process-per-card job's ranks are separate processes, so a peer's buffer is no longer a
 * pointer. On the host backend (the CPU test loop: BRILLIANCE_DEVICE=host children of a job),
 * the group lives in a named section, `Local\Brilliance-<job>-hostcoll`, pagefile-backed and
 * never registered with any device: a 4 KiB header (world, the arrival counter and generation of
 * a sense-reversing barrier, each rank's element count and dtype), then one slot a rank that
 * holds a copy of its operand. A collective is the same walk as in one process -- publish (copy
 * into the slot), barrier, read every slot, barrier -- so the sums keep ascending rank order and
 * every rank gets the same bits as the threaded host backend.
 *
 * A process holds one group for each model it serves, keyed by init's `tp_group` and the world: a
 * job may serve several models, over different numbers of cards, and may load one again. The name
 * ends in `-g<tp_group>-w<world>` when a group is given. The last instance of a group closes it.
 *
 * On when BRILLIANCE_PPC_JOB names a job (the supervisor's contract, core/ppc/job.h) and the
 * collective is wider than world 1. Slots hold BRILLIANCE_PPC_HOSTCOLL_MIB MiB a rank (default 32);
 * a larger operand is refused (RAD_E_SHAPE) with a line saying so. Bounded by the same timeout as
 * the threaded group. Windows only: elsewhere a job is refused before any collective runs. */
struct XHdr {
    uint64_t              magic;
    int32_t               world;
    uint32_t              rsv0;
    int64_t               slot_bytes;
    alignas(64) std::atomic<uint32_t> arrived;
    alignas(64) std::atomic<uint32_t> gen;
    alignas(64) std::atomic<uint32_t> broken;   /* a rank timed out: the group is unusable */
    alignas(64) int64_t   nel[REF_MAX_RANKS];
    uint32_t              dt[REF_MAX_RANKS];
};
static_assert(sizeof(XHdr) <= 4096, "the cross-process group's header fits its 4 KiB");
constexpr uint64_t kXMagic = 0x4c4f434854534f48ull;   /* "HOSTCOLL" */

struct XGroup {
    long long  key = -1;         /* init's tp_group; -1: none was given */
    int        world = 0;
    int        members = 0;      /* instances not yet finalised */
    void*      map = nullptr;
    XHdr*      hdr = nullptr;
    char*      slots = nullptr;
    int64_t    slot_bytes = 0;
};
/* The job's groups this process has open. An instance holds its group's address, so a group is
 * freed only by its last instance. */
static std::mutex& xgroups_mu() { static std::mutex m; return m; }
static std::vector<std::unique_ptr<XGroup>>& xgroups() {
    static std::vector<std::unique_ptr<XGroup>> g;
    return g;
}

static const char* job_env() {
    const char* j = std::getenv("BRILLIANCE_PPC_JOB");
    return j && *j ? j : nullptr;
}

/* This rank's instance of the job's group (`key`, `world`): opened by the first, shared by the
 * rest. Null with RAD_OK when no job is named. */
static int xjoin(long long key, int world, XGroup** out) {
    *out = nullptr;
    const char* job = job_env();
    if (!job) return RAD_OK;
    std::lock_guard<std::mutex> lk(xgroups_mu());
    for (auto& g : xgroups())
        if (g->key == key && g->world == world) {
            ++g->members;
            *out = g.get();
            return RAD_OK;
        }
#if defined(_WIN32)
    int64_t mib = 32;
    if (const char* v = std::getenv("BRILLIANCE_PPC_HOSTCOLL_MIB"))
        if (std::atoll(v) > 0) mib = std::atoll(v);
    const int64_t slot = mib << 20;
    const int64_t total = 4096 + (int64_t)world * slot;
    std::string name = std::string("Local\\Brilliance-") + job + "-hostcoll";
    if (key >= 0) name += "-g" + std::to_string(key) + "-w" + std::to_string(world);
    HANDLE h = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                  (DWORD)((uint64_t)total >> 32), (DWORD)((uint64_t)total & 0xffffffffu),
                                  name.c_str());
    if (!h) {
        std::fprintf(stderr, "E libref: process-per-card: could not create %s (error %lu)\n",
                     name.c_str(), GetLastError());
        return RAD_E_DEVICE;
    }
    char* base = (char*)MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, (SIZE_T)total);
    if (!base) {
        CloseHandle(h);
        return RAD_E_DEVICE;
    }
    XHdr* hd = (XHdr*)base;
    /* The first mapper stamps the header; every later one checks it. A race between two first
     * mappers writes the same values. */
    if (hd->magic == 0) {
        hd->world = world;
        hd->slot_bytes = slot;
        hd->magic = kXMagic;
    }
    if (hd->world != world || hd->slot_bytes != slot) {
        std::fprintf(stderr, "E libref: process-per-card: %s holds world %d with %lld-byte slots; "
                     "this rank expects world %d with %lld (BRILLIANCE_PPC_HOSTCOLL_MIB differs?)\n",
                     name.c_str(), hd->world, (long long)hd->slot_bytes, world, (long long)slot);
        UnmapViewOfFile(base);
        CloseHandle(h);
        return RAD_E_INVAL;
    }
    auto g = std::make_unique<XGroup>();
    g->key = key;
    g->world = world;
    g->members = 1;
    g->map = h;
    g->hdr = hd;
    g->slots = base + 4096;
    g->slot_bytes = slot;
    *out = g.get();
    xgroups().push_back(std::move(g));
    return RAD_OK;
#else
    (void)key; (void)world;
    return RAD_E_UNSUPPORTED;
#endif
}

/* True when `inst` was one of the job's groups; its last instance closes the section's view. */
static bool xleave(void* inst) {
    std::lock_guard<std::mutex> lk(xgroups_mu());
    auto& all = xgroups();
    for (size_t i = 0; i < all.size(); ++i) {
        if (all[i].get() != inst) continue;
        if (--all[i]->members > 0) return true;
#if defined(_WIN32)
        UnmapViewOfFile(all[i]->hdr);
        CloseHandle((HANDLE)all[i]->map);
#endif
        all.erase(all.begin() + (long)i);
        return true;
    }
    return false;
}

}  /* namespace */

/* Defined below (the threaded group's timeout); the cross-process barrier honours it too. */
static std::atomic<int>& ref_coll_timeout();

namespace {

/* A sense-reversing barrier on the section's words. False on timeout or a broken group; a rank
 * that gives up breaks the group, since an arrival cannot be withdrawn safely across processes. */
static bool xbarrier(XGroup& x) {
    XHdr* h = x.hdr;
    if (h->broken.load(std::memory_order_acquire)) return false;
    const uint32_t g = h->gen.load(std::memory_order_acquire);
    if (h->arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == (uint32_t)h->world) {
        h->arrived.store(0, std::memory_order_relaxed);
        h->gen.fetch_add(1, std::memory_order_acq_rel);
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto bound = std::chrono::milliseconds(ref_coll_timeout().load());
    for (uint64_t i = 0;; ++i) {
        if (h->gen.load(std::memory_order_acquire) != g) return true;
        if (h->broken.load(std::memory_order_acquire)) return false;
        if (i < 2000) continue;
        if (i < 4000) { std::this_thread::yield(); continue; }
        if ((i & 63) == 0 && std::chrono::steady_clock::now() - t0 > bound) {
            h->broken.store(1, std::memory_order_release);
            std::fprintf(stderr, "E libref: process-per-card: a host collective waited past %d ms "
                         "for its peers; the group is broken\n", ref_coll_timeout().load());
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

/* Copies this rank's operand into its slot and waits for every rank's. */
static int xpublish(XGroup& g, int rank, int world, const RadTensor* x, int64_t nel, int64_t esz_bits) {
    if (world != g.world || rank < 0 || rank >= world) return RAD_E_INVAL;
    const int64_t bytes = (nel * esz_bits + 7) / 8;
    if (bytes > g.slot_bytes) {
        std::fprintf(stderr, "E libref: process-per-card: a %lld-byte collective operand exceeds the "
                     "%lld-byte slot (raise BRILLIANCE_PPC_HOSTCOLL_MIB)\n", (long long)bytes,
                     (long long)g.slot_bytes);
        return RAD_E_SHAPE;
    }
    if (!rad_tensor_is_contiguous(x)) return RAD_E_STRIDE;
    std::memcpy(g.slots + (int64_t)rank * g.slot_bytes, x->data, (size_t)bytes);
    g.hdr->nel[rank] = nel;
    g.hdr->dt[rank] = x->dtype;
    if (!xbarrier(g)) return RAD_E_DEVICE;
    for (int r = 0; r < world; ++r) {
        if (g.hdr->nel[r] != nel) return RAD_E_SHAPE;
        if (g.hdr->dt[r] != x->dtype) return RAD_E_DTYPE;
    }
    return RAD_OK;
}
static const void* xslot(const XGroup& g, int r) {
    return g.slots + (int64_t)r * g.slot_bytes;
}

/* One group per process. A process has one world size and the rank threads run the same graph in
 * lockstep, so every rank issues the same sequence of collectives and one generation-counting
 * barrier pairs them. A per-op group would need a key the ABI does not carry: init() cannot tell
 * two ops apart from two ranks of one op. */
struct Group {
    std::mutex              m;
    std::condition_variable cv;
    int          world   = 0;
    int          members = 0;   /* initialised instances not yet finalised (see join) */
    int          arrived = 0;
    unsigned     gen     = 0;
    const void*  slot[REF_MAX_RANKS] = {};
    int64_t      nel [REF_MAX_RANKS] = {};
    uint32_t     dt  [REF_MAX_RANKS] = {};
};

// In-process collectives use separate barriers for different fleet widths.
// The process-per-card path still rendezvous in the job's shared section.
static Group& group(int world) {
    static Group groups[REF_MAX_RANKS + 1];
    return groups[world];
}

/* How long a rank waits for its peers. A collective must block, but an unbounded wait would turn a
 * mismatched call sequence into a silent hang; the engine exits non-zero instead (spec §17). The
 * 30 s default is far longer than any correct step and shorter than a CI timeout.
 * ref_collective_timeout_ms sets it for a test. */
static std::atomic<int> g_timeout_ms{ 30000 };

}  /* namespace */
static std::atomic<int>& ref_coll_timeout() { return g_timeout_ms; }
namespace {

/* Returns false on timeout. A rank that gives up withdraws its arrival, so the group's count is
 * again that of the ranks still waiting and the next collective pairs from a clean start. */
static bool barrier(Group& g) {
    std::unique_lock<std::mutex> lk(g.m);
    const unsigned mygen = g.gen;
    if (++g.arrived == g.world) {
        g.arrived = 0;
        ++g.gen;
        g.cv.notify_all();
        return true;
    }
    const bool met = g.cv.wait_for(lk, std::chrono::milliseconds(g_timeout_ms.load()),
                                   [&] { return g.gen != mygen; });
    if (!met) --g.arrived;
    return met;
}

/* The world size is fixed while it is in use: while an initialised instance is alive or a rank is
 * mid-collective. Otherwise the next join may state another one, so a process can run one group
 * after another (a re-initialised engine, a test). `member` counts an init, which fini releases. */
static int join(int rank, int world, bool member) {
    if (world <= 0 || world > REF_MAX_RANKS) return RAD_E_UNSUPPORTED;
    if (rank < 0 || rank >= world) return RAD_E_INVAL;
    Group& g = group(world);
    std::lock_guard<std::mutex> lk(g.m);
    if (g.world == 0 || (g.members == 0 && g.arrived == 0)) g.world = world;
    else if (g.world != world) return RAD_E_INVAL;
    if (member) ++g.members;
    return RAD_OK;
}

/* Publishes this rank's input and waits until every rank has published a matching one. Peers read
 * each other's input as `nel` contiguous elements, since only the pointer is published. */
static int publish(int rank, int world, const RadTensor* x, int64_t nel) {
    if (!rad_tensor_is_contiguous(x)) return RAD_E_STRIDE;
    RAD_REF_TRY(join(rank, world, false));
    Group& g = group(world);
    {
        std::lock_guard<std::mutex> lk(g.m);
        g.slot[rank] = x->data;
        g.nel [rank] = nel;
        g.dt  [rank] = x->dtype;
    }
    if (!barrier(g)) return RAD_E_DEVICE;
    for (int r = 0; r < world; ++r) {
        if (!g.slot[r] || g.nel[r] != nel) return RAD_E_SHAPE;
        if (g.dt[r] != x->dtype) return RAD_E_DTYPE;
    }
    return RAD_OK;
}

/* Staging, so a rank does not overwrite its buffer while a peer still reads it. Uses the arena's
 * scratch when large enough, else the per-thread workspace (for direct callers that pass none). */
static float* staging(const RadArgs* a, int64_t nel) {
    if (a->scratch && a->scratch_bytes >= nel * (int64_t)sizeof(float))
        return (float*)a->scratch;
    return ws_get((size_t)nel);
}

/* Brilliance (upstream #1239): BRILLIANCE_TEST_COLL_INIT_NOMEM=<rank>, the host backend's stand-in
 * for a collective whose init cannot allocate its scratch. libr4d and libhalo report one as
 * RAD_E_NOMEM (kernelcommon/rad_ar_entry.h, libr4d/r4d_ar_entry.hip); here that rank's init of
 * every collective wider than one rank returns it, so the engine's and the fleet's handling can be
 * tested without a card. In one process the other ranks' inits return RAD_E_STATE, as libr4d's
 * peers do when they leave the rendezvous of a rank whose build failed (rv_fail_arrival); a
 * process-per-card rank's peers are other processes and are left as they are. Read only by a
 * process started with BRILLIANCE_DEVICE=host, so a card's process never carries it. -1: off. */
static int test_init_nomem_rank() {
    static const int r = [] {
        const char* v = std::getenv("BRILLIANCE_TEST_COLL_INIT_NOMEM");
        if (!v || !*v) return -1;
        const char* dev = std::getenv("BRILLIANCE_DEVICE");
        char* end = nullptr;
        const long long k = std::strtoll(v, &end, 10);
        if (!dev || std::strcmp(dev, "host") != 0 || end == v || *end || k < 0 || k >= REF_MAX_RANKS) {
            std::fprintf(stderr, "W libref: BRILLIANCE_TEST_COLL_INIT_NOMEM=%s ignored: it takes a "
                         "rank, and only a BRILLIANCE_DEVICE=host process reads it\n", v);
            return -1;
        }
        std::fprintf(stderr, "W libref: BRILLIANCE_TEST_COLL_INIT_NOMEM: rank %lld's collective "
                     "inits report out of memory (a test stand-in)\n", k);
        return (int)k;
    }();
    return r;
}

}  /* namespace */

int ref_collective_init(const RadParam* p, int n_p, int rank, int world_size,
                        void** out) {
    /* The geometry's world size wins: declare states it and RadBuildCtx divided the model by it
     * (spec §9). */
    int ws = world_size;
    long long key = -1;
    for (int i = 0; i < n_p; ++i) {
        if (!p[i].key || p[i].kind != RAD_P_INT) continue;
        if (std::strcmp(p[i].key, "world_size") == 0) ws = (int)p[i].ival;
        else if (std::strcmp(p[i].key, "tp_group") == 0) key = (long long)p[i].ival;
    }
    if (out) *out = nullptr;
    if (ws <= 1) return RAD_OK;
    if (rank == test_init_nomem_rank()) return RAD_E_NOMEM;   /* Brilliance: the test stand-in */
    /* PPC-1: a job's ranks meet in the job's section instead (above). */
    XGroup* x = nullptr;
    RAD_REF_TRY(xjoin(key, ws, &x));
    if (x) {
        if (out) *out = x;
        else (void)xleave(x);
        return RAD_OK;
    }
    /* Brilliance: the test stand-in's other ranks, in one process (above). */
    if (test_init_nomem_rank() >= 0 && test_init_nomem_rank() < ws) return RAD_E_STATE;
    RAD_REF_TRY(join(rank, ws, true));
    if (out) *out = &group(ws);
    return RAD_OK;
}

/* Pairs with an init that joined (its instance is the group); one that did not has none. */
void ref_collective_fini(void* inst) {
    if (!inst || xleave(inst)) return;
    Group& g = *static_cast<Group*>(inst);
    std::lock_guard<std::mutex> lk(g.m);
    if (g.members > 0) --g.members;
}

/* Brilliance, PPC-1 (ppc4-engine): the job's abort, exported beside the ABI entry points. Breaks
 * every cross-process group this process has open, so every rank waiting in a host collective returns
 * RAD_E_DEVICE at once instead of at the timeout (the host backend's counterpart of libr4d's
 * r4d_ar_open_gates). 1 when a group was broken, 0 when this process has none. */
extern "C" int ref_collective_abort(void) {
    std::lock_guard<std::mutex> lk(xgroups_mu());
    for (auto& g : xgroups()) g->hdr->broken.store(1, std::memory_order_release);
    return xgroups().empty() ? 0 : 1;
}

/* Test hook, exported beside the ABI entry points: how long a rank waits for its peers before
 * the collective returns RAD_E_DEVICE. A non-positive value restores the default. */
extern "C" void ref_collective_timeout_ms(int ms) { g_timeout_ms.store(ms > 0 ? ms : 30000); }

int64_t ref_all_reduce_scratch(const RadArgs* a) {
    const int64_t ws = p_int(a, "world_size", a->world_size > 0 ? a->world_size : 1);
    if (ws <= 1) return 0;
    const int64_t nel = p_int(a, "numel", a->n_t > 0 ? numel(&a->t[0]) : 0);
    return nel * (int64_t)sizeof(float);
}

/* ------------------------------------------------------------------ all_reduce */
/* `y` is optional; absent means in place (docs/OPS.md's form, all the one-shot kernels need).
 * libr4d's two-shot rows are not safe in place, since a rank gathers into the output while its
 * input is still read for the scatter, so a separate destination must be expressible. */
int ref_all_reduce(const RadArgs* a, RadStream) {
    if (!have(a, 1)) return RAD_E_INVAL;
    const RadTensor* x = &a->t[0];
    const RadTensor* y = t_in(a, 1);
    /* The message is the operand; `numel` is the band. See band_rows in ref_common.h. */
    const int64_t nel = band_rows(numel(x), p_int(a, "numel", 0));
    if (nel <= 0) return RAD_E_SHAPE;
    if (y && numel(y) < nel) return RAD_E_SHAPE;
    const RadTensor* dst = y ? y : x;

    const int world = (int)p_int(a, "world_size", a->world_size > 0 ? a->world_size : 1);
    if (world <= 1) {
        /* x already holds the answer; copy it to a separate destination if one was given. */
        if (y) for (int64_t i = 0; i < nel; ++i) stt(y, offlin(y, i), ldt(x, offlin(x, i)));
        return RAD_OK;
    }
    if (job_env()) {
        XGroup* const g = static_cast<XGroup*>(a->instance);
        if (!g) return RAD_E_STATE;
        RAD_REF_TRY(xpublish(*g, a->rank, world, x, nel, rad_dtype_bits(x->dtype)));
        float* acc = staging(a, nel);
        for (int64_t i = 0; i < nel; ++i) {
            float s = 0.0f;
            for (int r = 0; r < world; ++r) s += ld_dt(x->dtype, xslot(*g, r), i);
            acc[i] = s;
        }
        if (!xbarrier(*g)) return RAD_E_DEVICE;
        for (int64_t i = 0; i < nel; ++i) stt(dst, offlin(dst, i), acc[i]);
        return RAD_OK;
    }
    RAD_REF_TRY(publish(a->rank, world, x, nel));
    Group& g = group(world);
    float* acc = staging(a, nel);
    for (int64_t i = 0; i < nel; ++i) {
        float s = 0.0f;
        for (int r = 0; r < world; ++r) s += ld_dt(g.dt[r], g.slot[r], i);
        acc[i] = s;
    }

    /* Every rank finishes reading before any writes; otherwise a fast rank overwrites input a
     * slower peer has not consumed, giving rank-dependent answers under load. */
    if (!barrier(g)) return RAD_E_DEVICE;
    for (int64_t i = 0; i < nel; ++i) stt(dst, offlin(dst, i), acc[i]);
    return RAD_OK;
}

/* ------------------------------------------------------------------ all_gather */
/* y is [world_size * numel] with rank r's contribution at offset r * numel.
 *
 * A gather moves bytes, not numbers. The vocab-parallel candidate merge gathers (id, score) pairs
 * as an opaque u32 payload of i32 ids and f32 bit patterns. Through float, the -1 empty-candidate
 * id (0xFFFFFFFF) becomes 4294967296.0f, which stores back as zero (undefined), and ids above 2^24
 * round. */
int ref_all_gather(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *y = &a->t[1];
    /* The contribution is the operand; `numel` is the band. See band_rows in ref_common.h. */
    const int64_t nel = band_rows(numel(x), p_int(a, "numel", 0));
    const int world = (int)p_int(a, "world_size", a->world_size > 0 ? a->world_size : 1);
    if (nel <= 0 || numel(y) < nel * world) return RAD_E_SHAPE;
    /* A byte copy needs whole-byte elements; sub-byte codes are refused (no caller gathers packed
     * weights). */
    const int64_t esz = rad_dtype_bytes(x->dtype, 1);
    if (esz <= 0 || y->dtype != x->dtype) return RAD_E_DTYPE;

    if (world <= 1) {
        for (int64_t i = 0; i < nel; ++i)
            std::memcpy((char*)y->data + offlin(y, i) * esz,
                        (const char*)x->data + offlin(x, i) * esz, (size_t)esz);
        return RAD_OK;
    }

    const void* const* peers = nullptr;
    const void* xs[REF_MAX_RANKS] = {};
    XGroup* job_group = nullptr;
    if (job_env()) {
        job_group = static_cast<XGroup*>(a->instance);
        if (!job_group) return RAD_E_STATE;
        RAD_REF_TRY(xpublish(*job_group, a->rank, world, x, nel, esz * 8));
        for (int r = 0; r < world; ++r) xs[r] = xslot(*job_group, r);
        peers = xs;
    }
    if (!peers) {
        RAD_REF_TRY(publish(a->rank, world, x, nel));
        peers = group(world).slot;
    }
    /* Placement. `row` absent (or the whole message) is plain concatenation; present, it is
     * row-interleaved, x [rows][row] into y [rows][world][row], the form the vocab-parallel
     * candidate merge reads (one row of candidates per sampled position at one stride). */
    const int64_t row = p_int(a, "row", 0);
    if (row < 0 || (row > 0 && nel % row)) return RAD_E_SHAPE;
    for (int r = 0; r < world; ++r)
        for (int64_t i = 0; i < nel; ++i) {
            const int64_t o = (row > 0 && row < nel)
                                  ? (i / row) * (world * row) + (int64_t)r * row + (i % row)
                                  : (int64_t)r * nel + i;
            std::memcpy((char*)y->data + offlin(y, o) * esz,
                        (const char*)peers[r] + i * esz, (size_t)esz);
        }

    /* y is separate from x, but ranks must not start the next collective while a peer still reads
     * this one's input; the barrier also keeps call sequences paired. */
    if (job_group) return xbarrier(*job_group) ? RAD_OK : RAD_E_DEVICE;
    if (!barrier(group(world))) return RAD_E_DEVICE;
    return RAD_OK;
}
