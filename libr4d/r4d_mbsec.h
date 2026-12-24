/* r4d_mbsec.h -- Brilliance, PPC-1 stage ppc3-mailbox: libr4d's host mailboxes in named sections.
 *
 * Host only (no HIP): the layout, its signature, the section's name and the Win32 plumbing, so a
 * host test (tests/r4d_mbsec_test.cpp) can hold all of it without a card. r4d_ar_entry.hip does the
 * HIP part: the two registrations, the card addresses and the startup coherence check.
 *
 * THE SWITCH. BRILLIANCE_MAILBOX_SECTIONS=1 (or on) moves every host-mailbox instance's slots and
 * flags into a pagefile-backed named section; unset, 0 or off (the default) keeps today's
 * hipHostMalloc buffers, byte for byte. Read once a process (r4d_ar_env_read).
 *
 * THE NAME. `Local\Brilliance-<job>-g<group>-w<world>-ar-<k>`: <job> is BRILLIANCE_PPC_JOB (the
 * supervisor of a process-per-card job sets it for every rank) or, unset, `p<pid>` (one process);
 * <group> the tensor-parallel group (init's `tp_group`); <world> the instance's rank count; <k> the
 * k-th host instance this rank has built in that (group, world). Every rank declares the same graph
 * in the same order, so the k-th instance of one rank meets the k-th of every other (the same
 * assumption the in-process rendezvous makes).
 *
 * THE LAYOUT. Fixed offsets, so no pointer is ever published: a peer's slots are this rank's own
 * registration's card address plus an offset.
 *
 *   [0, 4 KiB)                 the header (R4dMbSecHdr): magic, version, the layout signature, the
 *                              size, the barrier's arrival counter, the abort word, each rank's pid
 *                              and card ordinal
 *   [4 KiB + r x fl_stride)    rank r's flags: handshake words, check words, control words and the
 *                              fault record (R4D_AR2_* / R4D_ARW_*), fl_stride = fl_bytes to 4 KiB
 *   ctl_bytes                  the end of the control part, at a 64 KiB boundary
 *   [ctl_bytes + r x sc_stride) rank r's data slots, sc_stride = nslots x slot_bytes to 4 KiB
 *
 * Each process (each rank, in one process) maps its own view and registers it twice for its own
 * card: [0, ctl_bytes) with hipHostRegisterMapped (coherent, as today's flags: the CPU reads the
 * fault record after every step), and [ctl_bytes, total) with hipHostRegisterMapped |
 * hipExtHostRegisterCoarseGrained when the slots are non-coherent (today's default), or
 * hipHostRegisterMapped when they are coherent (BRILLIANCE_MAILBOX_MEM=default or coherent, and
 * every eight-rank instance). ppc0-probe (2026-11-30) showed a plain registration of a section is
 * coherent, the type that hung on the TP2 fast trigger, so the startup check in r4d_ar_entry.hip
 * re-reads the slot pages on the card and refuses them if they read at link speed.
 *
 * THE SIGNATURE. A 64-bit FNV-1a of every field that fixes an offset or a memory type. The first
 * rank to arrive writes it (compare-and-swap from 0); every other rank compares, and a mismatch is
 * refused before anything is registered: two ranks that disagree on the layout would otherwise write
 * each other's words. */
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cmath>
#include <string>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include "r4d_brt_mailbox.h"
#endif

namespace r4d_mbsec {

constexpr uint32_t kMagic    = 0x424d4252u;   /* "RBMB" little-endian: Brilliance mailbox */
constexpr uint32_t kVersion  = 1;
constexpr int      kMaxRanks = 8;
constexpr long long kHdrBytes = 4096;
constexpr long long kPage     = 4096;
constexpr long long kCtlAlign = 65536;          /* the two registrations meet at a 64 KiB boundary */

/* The slot pages' memory type, as part of the signature. */
enum SlotType : int { kSlotsCoherent = 0, kSlotsNonCoherent = 1 };

inline long long align_up(long long v, long long a) { return (v + a - 1) / a * a; }

struct Layout {
    int       world = 0, nslots = 0, maxb = 0, wide_x = 0, slot_type = kSlotsNonCoherent;
    long long slot_bytes = 0, fl_bytes = 0;
    long long fl_stride = 0, sc_stride = 0, ctl_bytes = 0, total = 0;
    uint64_t  sig = 0;

    long long fl_off(int r) const { return kHdrBytes + (long long)r * fl_stride; }
    long long sc_off(int r) const { return ctl_bytes + (long long)r * sc_stride; }
};

inline uint64_t fnv1a(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) { h ^= (v >> (8 * i)) & 0xffu; h *= 1099511628211ULL; }
    return h;
}

/* The layout of one instance. False for a shape no section can hold (bad world, sizes <= 0). */
inline bool make_layout(Layout* L, int world, int nslots, long long slot_bytes, long long fl_bytes,
                        int maxb, int wide_x, int slot_type) {
    if (!L || world < 2 || world > kMaxRanks || nslots <= 0 || slot_bytes <= 0 || fl_bytes <= 0 ||
        maxb <= 0 || (slot_type != kSlotsCoherent && slot_type != kSlotsNonCoherent))
        return false;
    Layout l;
    l.world = world; l.nslots = nslots; l.maxb = maxb; l.wide_x = wide_x ? 1 : 0;
    l.slot_type = slot_type; l.slot_bytes = slot_bytes; l.fl_bytes = fl_bytes;
    l.fl_stride = align_up(fl_bytes, kPage);
    l.sc_stride = align_up((long long)nslots * slot_bytes, kPage);
    l.ctl_bytes = align_up(kHdrBytes + (long long)world * l.fl_stride, kCtlAlign);
    l.total     = l.ctl_bytes + (long long)world * l.sc_stride;
    uint64_t h = 1469598103934665603ULL;
    const long long f[] = { kVersion, world, nslots, maxb, l.wide_x, slot_type, slot_bytes, fl_bytes,
                            l.fl_stride, l.sc_stride, l.ctl_bytes, l.total };
    for (long long x : f) h = fnv1a(h, (uint64_t)x);
    l.sig = h ? h : 1;   /* 0 means "not written yet" in the header */
    *L = l;
    return true;
}

/* The header at offset 0. Every field a peer reads is an atomic; the section starts zeroed. */
struct Hdr {
    std::atomic<uint32_t> magic;
    std::atomic<uint32_t> version;
    std::atomic<uint64_t> sig;
    std::atomic<int64_t>  total;
    std::atomic<uint32_t> arrive;    /* the barrier: each arrival adds 1; round n waits for world x n */
    std::atomic<uint32_t> abort;     /* 0, or the failing rank + 1 */
    std::atomic<uint32_t> pid[kMaxRanks];
    std::atomic<int32_t>  dev[kMaxRanks];
    /* A peer can see the section abort before the failing rank returns from start and posts
     * STATUS. Use spare header space for the cause, keeping all offsets and the abort word. */
    std::atomic<uint32_t> nomem[kMaxRanks];
};
static_assert(sizeof(Hdr) <= (size_t)kHdrBytes, "the header must fit its page");
static_assert(std::atomic<uint64_t>::is_always_lock_free && std::atomic<uint32_t>::is_always_lock_free,
              "the header's atomics must be lock-free to work across processes");

/* Claim or check the header: the first rank writes the signature, the others compare. Returns
 * empty on success, else why. */
inline std::string claim(Hdr* h, const Layout& L) {
    uint32_t m = 0;
    if (!h->magic.compare_exchange_strong(m, kMagic) && m != kMagic)
        return "the section's magic is not a Brilliance mailbox's";
    uint32_t v = 0;
    if (!h->version.compare_exchange_strong(v, kVersion) && v != kVersion)
        return "the section's layout version is " + std::to_string(v) + ", this build's " +
               std::to_string(kVersion);
    uint64_t s = 0;
    if (!h->sig.compare_exchange_strong(s, L.sig) && s != L.sig) {
        char b[160];
        std::snprintf(b, sizeof b, "layout signature 0x%016llx differs from this rank's 0x%016llx "
                      "(the ranks disagree on the instance's shape)",
                      (unsigned long long)s, (unsigned long long)L.sig);
        return b;
    }
    int64_t t = 0;
    if (!h->total.compare_exchange_strong(t, L.total) && t != L.total)
        return "the section holds " + std::to_string(t) + " bytes, this rank's layout " +
               std::to_string(L.total);
    return "";
}

/* Brilliance (ppcfast-041): set once this process's job has aborted (r4d_ar_open_gates, which the
 * engine calls from the job's abort). A section still being registered is in no instance cache yet,
 * so its own abort word is not written; every barrier reads this as well. */
inline std::atomic<uint32_t> g_job_abort{ 0 };

/* A barrier on the arrival counter: this rank's `round`-th (1-based) wait on this section. Every
 * rank calls it the same number of times. Returns empty, or why it gave up: a peer's abort, the
 * job's abort (g_job_abort), or `timeout_ms` with the count. */
inline std::string barrier(Hdr* h, int world, int round, int timeout_ms) {
    const uint32_t want = (uint32_t)world * (uint32_t)round;
    h->arrive.fetch_add(1);
    const auto t0 = std::chrono::steady_clock::now();
    for (unsigned spin = 0;; ++spin) {
        if (h->arrive.load() >= want) return "";
        const uint32_t a = h->abort.load();
        if (a) {
            const bool oom = a <= kMaxRanks && h->nomem[a - 1].load();
            return "rank " + std::to_string((int)a - 1) +
                   (oom ? " ran out of memory" : " gave up on this mailbox");
        }
        if (g_job_abort.load()) return "the job was aborted";
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(timeout_ms))
            return std::to_string(h->arrive.load()) + " of " + std::to_string(want) +
                   " arrivals after " + std::to_string(timeout_ms / 1000) + " s";
        if (spin < 64) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

/* A job id is 1-64 of [A-Za-z0-9_.-]: it goes into an object name. */
inline bool job_ok(const std::string& j) {
    if (j.empty() || j.size() > 64) return false;
    for (char c : j)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
              c == '_' || c == '.' || c == '-'))
            return false;
    return true;
}

inline std::string name(const std::string& job, long long group, int world, long long k) {
    return "Local\\Brilliance-" + job + "-g" + std::to_string(group) + "-w" +
           std::to_string(world) + "-ar-" + std::to_string(k);
}

/* The switch's value: 1 on, 0 off, -1 not a value it knows (treated as off, with a warning). */
inline int parse_switch(const char* v) {
    if (!v || !*v || !std::strcmp(v, "0") || !std::strcmp(v, "off")) return 0;
    if (!std::strcmp(v, "1") || !std::strcmp(v, "on")) return 1;
    return -1;
}

#if defined(_WIN32)
/* Capture only after the real AR join. The expected layout comes from make_layout,
 * independently of claim's shared header. Never derive the name from a launch packet. */
inline bool joined_evidence(BrlBrtMailboxV1& out, int rank, long long ordinal,
                            const std::string& name, const Layout& local, const Hdr& h) {
    static_assert(kMaxRanks == BRL_BRT_MAILBOX_RANKS_V1, "private mailbox rank count");
    out = {};
    if (ordinal < 0 || name.empty() || name.size() >= sizeof out.name ||
        name.find('\0') != std::string::npos) return false;
    out.version = BRL_BRT_MAILBOX_V1;
    out.bytes = static_cast<uint32_t>(sizeof out);
    out.rank = rank;
    out.ordinal = ordinal;
    out.name_bytes = static_cast<uint32_t>(name.size());
    std::memcpy(out.name, name.data(), name.size());
    out.local.world = local.world;
    out.local.sig = local.sig;
    out.local.total = local.total;
    auto& j = out.joined;
    j.magic.value = h.magic.load();
    j.version.value = h.version.load();
    j.sig.value = h.sig.load();
    j.total.value = h.total.load();
    j.arrive.value = h.arrive.load();
    for (int r = 0; r < kMaxRanks; ++r) {
        j.pid[r].value = h.pid[r].load();
        j.dev[r].value = h.dev[r].load();
        j.nomem[r].value = h.nomem[r].load();
    }
    j.abort.value = h.abort.load();
    return true;
}

/* One rank's view of a section. */
struct View {
    HANDLE    h = nullptr;
    char*     v = nullptr;
    long long bytes = 0;
    bool      created = false;
};

/* Create or open `nm` at `bytes` and map all of it. Empty on success. */
inline std::string open_view(View* out, const std::string& nm, long long bytes) {
    *out = View{};
    SetLastError(0);
    HANDLE h = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                  (DWORD)((unsigned long long)bytes >> 32),
                                  (DWORD)((unsigned long long)bytes & 0xffffffffu), nm.c_str());
    const DWORD le = GetLastError();
    if (!h) return "CreateFileMapping: Windows error " + std::to_string((unsigned)le);
    char* v = (char*)MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, (SIZE_T)bytes);
    if (!v) {
        const DWORD e2 = GetLastError();
        CloseHandle(h);
        return "MapViewOfFile: Windows error " + std::to_string((unsigned)e2) +
               (le == ERROR_ALREADY_EXISTS ? " (the existing section is smaller than this rank's layout)" : "");
    }
    out->h = h; out->v = v; out->bytes = bytes; out->created = le != ERROR_ALREADY_EXISTS;
    return "";
}

inline void close_view(View* w) {
    if (w->v) UnmapViewOfFile(w->v);
    if (w->h) CloseHandle(w->h);
    *w = View{};
}

/* Fault every page of [p, p + bytes) in, writable, without changing a word a peer may already
 * have written: a locked OR of 0 into its first word. Registration is then fast (ppc0-probe: 2 ms for
 * 64 MiB touched against about 100 ms untouched) and no page faults later. */
inline void pretouch(char* p, long long bytes) {
    for (long long o = 0; o < bytes; o += kPage)
        (void)InterlockedOr((volatile LONG*)(p + o), 0);
}
#endif

/* THE COHERENCE CHECK'S MEASUREMENT (ppc-cohfix, 2026-12-01). The card re-reads the slot pages and
 * the rate decides: under kChkCachedGbs they re-read at link speed, so they are coherent and refused
 * (r4d_ar_entry.hip). This part is host only, so a test can drive it with a fake timer: it decides
 * how much to read, which readings count, and when to stop.
 *
 * Why it changed. Until ppc-cohfix the rate came from two hipEventRecord markers around one 64 MiB
 * launch. On the cards the cached re-read takes tens of microseconds, and the markers' timestamps
 * did not bracket it: the same start read 1,518 to 14,913 GB/s on four ranks (14,913 GB/s is 4.5 us
 * for 64 MiB, faster than the card's L2), and now and then 0 ms, three times in a row, which ended a
 * valid start (GLM's f32 all_gather on bus 32, 2026-12-01 1:29 AM; bus 6, 2026-11-30 8:09 PM).
 * Now:
 *   - the kernel times itself with the card's constant clock (wall_clock64): the first block's start
 *     to the last block's end, after every load has returned;
 *   - the work is size-independent: a fixed 2 MiB window folded onto the region, kChkStartPasses
 *     passes (64 MiB) first, then grown (at most 64 times a step, toward kChkTargetMs) until one
 *     launch takes kChkMinMs or more, so no verdict rests on a launch shorter than that;
 *   - a zero, non-finite or implausible reading (faster than kChkMaxGbs, or longer on the card than
 *     the host waited for it) is measured again at the same size, never taken as a verdict, at most
 *     kChkMaxBad times. A coherent region is never grown past what a few milliseconds cover: it
 *     reads 64 MiB in 2-5 ms at link speed, so it stops at the first launch.
 * The threshold and the refusal are unchanged.
 *
 * WHERE THE STAMPS GO. Each block writes its start, its end and the launch's token into pinned host
 * memory (chk_marks). Until 2026-12-23 the blocks folded them with 64-bit atomics into 16 bytes of the
 * card's memory, reset by one kernel and copied back after the launch. Twice in one night (bus 6, then
 * bus 9) all five launches of one check read 0 there, while the events around them read the usual time
 * for that mailbox, and none of 8,362 other checks had one such launch: the reads ran and the stamps
 * were lost, for as long as that buffer and stream lived. A third followed (bus 32). Which part lost
 * them (the buffer, the atomics, the reset or the copy) is not known. The marks use none of the four.
 * Card memory that loses writes would matter beyond this check, so the first timed launch still fills
 * the old stamps as a witness (ChkWitness). It never decides; when it is lost, a probe of the same buffer
 * is logged that says which part failed.
 *
 * WHEN THE CARD'S CLOCK GIVES NO READING. No time between the stamps, or a block without its mark, is a
 * failed measurement, not yet a failed card. Its raw stamps are logged, and chk_decide goes on:
 *   1. the same measurement on a fresh stream and buffer;
 *   2. if that clock gives nothing either, the host's (chk_by_host). The host waited for the whole
 *      launch, so its wait is never shorter than the reads took, and bytes / wait is a rate the card
 *      reached or passed. Over the threshold that proves cached pages. What is given up is the exact
 *      rate, not the check. A figure under the threshold can also be a busy machine, so it is taken
 *      again after a pause (chk_host_tries), and the start is refused only if every one is under it.
 * Every reading needs every block's mark, written after its loads returned. A launch by the host's clock
 * that leaves one out did not run, and the check fails as a card fault. The events never decide (above: they have read too short,
 * which would pass coherent pages). */
constexpr double    kChkCachedGbs   = 100.0;       /* the threshold (see r4d_ar_entry.hip) */
constexpr long long kChkWindow      = 2LL << 20;   /* the virtual window, bytes */
constexpr int       kChkStartPasses = 32;          /* the first timed launch: 64 MiB */
constexpr int       kChkMaxPasses   = 65536;       /* the largest launch: 128 GiB, 2.7 ms at kChkMaxGbs */
constexpr double    kChkMinMs       = 2.0;         /* a verdict needs a launch at least this long */
constexpr double    kChkTargetMs    = 4.0;         /* a grown launch aims at this */
constexpr double    kChkMaxGbs      = 50000.0;     /* faster than any card's L2: not a reading */
constexpr int       kChkMaxBad      = 4;           /* readings measured again, at most */
constexpr int       kChkMaxLaunches = 12;          /* timed launches in all, at most */
constexpr int       kChkBlocks      = 256;         /* the launch's blocks */
constexpr int       kChkMarkWords   = 3;           /* a block's mark: its start, its end, the launch's token */
constexpr int       kChkHostPasses[] = { 256, 1024, 1024, 1024 };   /* 512 MiB, then 2 GiB: at the
                                                      threshold 5 and 21 ms, far over a launch's overhead */

/* The pauses before the host's clock is tried again. Five tries over 1.5 s: doubling, so both a short
 * disturbance (a driver call, a page-in) and one of about a second, as a peer registering its memory,
 * are outlasted by some try, and far inside the 60 s the peers wait in the section's barrier. */
constexpr int       kChkHostPauseMs[] = { 100, 200, 400, 800 };
constexpr int       kChkHostTries     = 1 + (int)(sizeof kChkHostPauseMs / sizeof kChkHostPauseMs[0]);

/* One timed launch, as the device part reports it. */
struct ChkReading {
    double dev_ms  = 0.0;    /* the card's own clock: first block's start to last block's end */
    double host_ms = -1.0;   /* the host's wait for the launch (an upper bound), or -1 */
    double ev_ms   = -1.0;   /* hipEventElapsedTime around it, for the log only, or -1 */
    unsigned long long t0 = 0, t1 = 0;   /* the raw stamps dev_ms came from, for the log */
    int    blocks = kChkBlocks;          /* the blocks that left this launch's mark */
};

enum class ChkFail { None, Card, NoReading };   /* Card: a HIP error, or a launch that did not run */

struct ChkResult {
    double      gbs = -1.0;   /* the verdict's rate; -1 when there is none (err says why) */
    double      ms = 0.0;     /* the deciding launch's time on the card */
    double      ev_ms = -1.0; /* the deciding launch's event time (log only) */
    long long   bytes = 0;    /* the deciding launch's bytes */
    int         passes = 0;   /* the deciding launch's passes over the window */
    int         launches = 0; /* timed launches */
    int         bad = 0;      /* readings measured again */
    std::string err;          /* a HIP error, or why no reading counted */
    std::string trail;        /* every timed launch: "<passes>p <ms> ms[ ev <ms>][ bad: why, stamps a..b]" */
    ChkFail     fail = ChkFail::None;   /* what `err` is */
    bool        by_host = false;        /* `gbs` is the least it can be, from the host's clock, and `ms` its wait */
    std::string witness;      /* the old stamps were lost: chk_witness_text, and the buffer (log only) */
    std::string first;        /* the launches of the attempts before this one, which gave no reading */
};

/* Why a reading does not count, or empty when it does. */
inline std::string chk_bad(const ChkReading& r, long long bytes) {
    if (r.blocks != kChkBlocks)
        return "only " + std::to_string(r.blocks) + " of " + std::to_string(kChkBlocks) + " blocks left a mark";
    if (!(r.dev_ms > 0.0) || !std::isfinite(r.dev_ms)) return "no time on the card";
    const double gbs = (double)bytes / (r.dev_ms * 1e-3) / 1e9;
    if (gbs > kChkMaxGbs) return "faster than any card";
    if (r.host_ms >= 0.0 && r.dev_ms > r.host_ms * 1.05 + 0.5) return "longer on the card than the host waited";
    return "";
}

/* The measurement. `read(passes, &reading, &err)` runs one timed launch of `passes` passes over the
 * window and returns false (with err) on a HIP error. */
template <class Read>
inline ChkResult chk_measure(Read&& read) {
    ChkResult out;
    int passes = kChkStartPasses;
    char one[160];
    while (out.launches < kChkMaxLaunches) {
        const long long bytes = kChkWindow * (long long)passes;
        ChkReading r;
        std::string err;
        ++out.launches;
        if (!read(passes, &r, &err)) {
            out.err = err.empty() ? std::string("the coherence check's launch failed") : err;
            out.fail = ChkFail::Card;
            return out;
        }
        const std::string why = chk_bad(r, bytes);
        std::snprintf(one, sizeof one, "%s%dp %.3f ms", out.trail.empty() ? "" : ", ", passes, r.dev_ms);
        out.trail += one;
        if (r.ev_ms >= 0.0) { std::snprintf(one, sizeof one, " ev %.3f", r.ev_ms); out.trail += one; }
        if (!why.empty()) {
            std::snprintf(one, sizeof one, ", stamps 0x%llx..0x%llx", r.t0, r.t1);
            out.trail += " bad: " + why + one;
            if (++out.bad > kChkMaxBad) break;
            continue;   /* measured again at the same size, never grown on a reading that does not count */
        }
        if (r.dev_ms < kChkMinMs && passes < kChkMaxPasses) {
            double f = std::ceil(kChkTargetMs / r.dev_ms);
            f = f < 2.0 ? 2.0 : (f > 64.0 ? 64.0 : f);
            const double np = (double)passes * f;
            passes = np > (double)kChkMaxPasses ? kChkMaxPasses : (int)np;
            continue;
        }
        out.gbs = (double)bytes / (r.dev_ms * 1e-3) / 1e9;
        out.ms = r.dev_ms;
        out.ev_ms = r.ev_ms;
        out.bytes = bytes;
        out.passes = passes;
        return out;
    }
    std::snprintf(one, sizeof one, "the coherence check timed nothing: %d of %d launches gave no reading "
                  "(%s)", out.bad, out.launches, out.bad > kChkMaxBad ? "too many bad readings" : "too many launches");
    out.err = one;
    out.err += "; " + out.trail;
    out.fail = ChkFail::NoReading;
    return out;
}

/* One launch's marks: kChkMarkWords words a block. The blocks that wrote `token`, and the launch's
 * first start and last end. */
inline int chk_marks(const unsigned long long* m, unsigned long long token, unsigned long long* t0,
                     unsigned long long* t1) {
    int done = 0;
    *t0 = ~0ull;
    *t1 = 0ull;
    for (int b = 0; b < kChkBlocks; ++b, m += kChkMarkWords) {
        if (m[2] != token) continue;
        ++done;
        if (m[0] < *t0) *t0 = m[0];
        if (m[1] > *t1) *t1 = m[1];
    }
    return done;
}

/* The old stamps of one launch, and a probe of their buffer when they are lost: what the host's copy and
 * the card's own read (`look`) give after the launch, after two plain stores of kWitPlain and after a
 * 64-bit atomic min and max that lower the first and raise the second by one. */
constexpr unsigned long long kWitUnread = 0x5A5A5A5A5A5A5A5Aull;   /* the host's words before a copy */
constexpr unsigned long long kWitPlain[2] = { 0x1111111111111111ull, 0x2222222222222222ull };
struct ChkWitness {
    unsigned long long copy[3][2] = {}, look[3][2] = {};
    ChkWitness() { for (auto* w : { &copy, &look }) for (auto& p : *w) p[0] = p[1] = kWitUnread; }
};
inline bool chk_witness_kept(const unsigned long long* t) {
    return t[0] != kWitUnread && t[0] != 0 && t[0] != ~0ull && t[1] > t[0];
}
/* Which part lost the stamps, from the probe. */
inline std::string chk_witness_text(const ChkWitness& w) {
    const auto is = [](const unsigned long long* t, unsigned long long a, unsigned long long b) {
        return t[0] == a && t[1] == b;
    };
    const unsigned long long a = kWitPlain[0], b = kWitPlain[1];
    const char* part = "every later write and copy is kept, so the loss did not last";
    if (chk_witness_kept(w.look[0]))              part = "the card has them, so the copy to the host lost them";
    else if (!is(w.look[1], a, b))                part = "plain stores to the buffer are lost too";
    else if (!is(w.look[2], a - 1, b + 1))        part = "plain stores are kept and 64-bit atomics are lost";
    else if (!is(w.copy[1], a, b) || !is(w.copy[2], a - 1, b + 1))
                                                  part = "the card keeps later writes and the copy to the host does not show them";
    std::string s = part;
    static const char* const step[3] = { "launch", "stores", "atomics" };
    char one[160];
    for (int i = 0; i < 3; ++i) {
        std::snprintf(one, sizeof one, "%s%s: copied 0x%llx 0x%llx, on the card 0x%llx 0x%llx", i ? "; " : " [",
                      step[i], w.copy[i][0], w.copy[i][1], w.look[i][0], w.look[i][1]);
        s += one;
    }
    return s + "]";
}

/* The check by the host's clock alone: accepted by the first launch whose bytes over the host's wait
 * pass the threshold. A slow wait proves nothing by itself, so the largest launch is tried again; pages
 * that never pass are refused as link speed is, at the best rate shown. `read` as in chk_measure. A
 * launch some block of which left no mark did not run, and is a card fault. */
template <class Read>
inline ChkResult chk_by_host(Read&& read) {
    ChkResult out;
    char one[160];
    for (int passes : kChkHostPasses) {
        const long long bytes = kChkWindow * (long long)passes;
        ChkReading r;
        std::string err;
        ++out.launches;
        bool ok = read(passes, &r, &err);
        if (ok && r.blocks != kChkBlocks) {
            err = "the coherence check's launch returned, but only " + std::to_string(r.blocks) + " of its " +
                  std::to_string(kChkBlocks) + " blocks ran to their end on the card";
            ok = false;
        }
        if (!ok || !(r.host_ms > 0.0)) {
            out.gbs = -1.0;
            out.err = err.empty() ? std::string("the coherence check's launch failed") : err;
            out.fail = ChkFail::Card;
            return out;
        }
        std::snprintf(one, sizeof one, "%s%dp host %.3f ms", out.trail.empty() ? "" : ", ", passes, r.host_ms);
        out.trail += one;
        const double gbs = (double)bytes / (r.host_ms * 1e-3) / 1e9;
        if (gbs <= out.gbs) continue;
        out.gbs = gbs;
        out.ms = r.host_ms;
        out.ev_ms = r.ev_ms;
        out.bytes = bytes;
        out.passes = passes;
        out.by_host = true;
        if (gbs >= kChkCachedGbs) break;
    }
    return out;
}

/* The host's clock, tried until a try passes the threshold, `pause(ms)` between two. Every figure is the
 * least the rate can be, so the best of them is too: coherent pages stay under it however often they
 * are read. The trail has each try's figure. A card fault ends it. */
template <class Host, class Pause>
inline ChkResult chk_host_tries(Host&& host, Pause&& pause) {
    ChkResult best;
    std::string trail;
    int launches = 0;
    for (int t = 0; t < kChkHostTries; ++t) {
        if (t) pause(kChkHostPauseMs[t - 1]);
        ChkResult r = host();
        launches += r.launches;
        char one[64];
        std::snprintf(one, sizeof one, "%stry %d of %d: %.1f GB/s (", t ? "; " : "", t + 1, kChkHostTries, r.gbs);
        trail += one + r.trail + ")";
        const bool ends = r.fail != ChkFail::None || r.gbs >= kChkCachedGbs;
        if (ends || r.gbs > best.gbs) best = r;
        if (ends) break;
    }
    best.trail = trail;
    best.launches = launches;
    return best;
}

/* Why a start is refused when every try by the host's clock stayed under the threshold. */
inline std::string chk_slow_text(unsigned slot_reg, const ChkResult& r) {
    char b[700];
    std::snprintf(b, sizeof b, "REFUSED: slow coherence reading. The card's clock gave no reading, and by the "
                  "host's clock the slot pages (registered 0x%x) re-read at %.1f GB/s at best in %d tries, under "
                  "the %.0f GB/s that proves the card caches them. Either they are coherent, the memory type the "
                  "TP2 hang mitigation forbids for the slots, or every try waited on something else: this clock "
                  "cannot tell. The card reported no error. Start again; if it repeats, serve in one process "
                  "(process-per-card: false) with BRILLIANCE_MAILBOX_SECTIONS unset",
                  slot_reg, r.gbs, kChkHostTries, kChkCachedGbs);
    return b + (" [" + r.trail + "]");
}

/* The whole check: `first`, `again` and `host` each make one attempt and return its ChkResult. Only a
 * missing reading goes on to the next; a card fault ends it, and so does any verdict. */
template <class First, class Again, class Host, class Pause>
inline ChkResult chk_decide(First&& first, Again&& again, Host&& host, Pause&& pause) {
    ChkResult r = first();
    if (r.fail != ChkFail::NoReading) return r;
    std::string before = r.trail;
    const std::string witness = r.witness;
    r = again();
    if (r.fail == ChkFail::NoReading) {
        before += "; again on a fresh stream: " + r.trail;
        r = chk_host_tries(host, pause);
    }
    r.first = before;
    r.witness = witness;
    return r;
}

}  /* namespace r4d_mbsec */
