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
        if (a) return "rank " + std::to_string((int)a - 1) + " gave up on this mailbox";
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
 *     to the last block's end, after every load has returned, so a launch that ran cannot read 0;
 *   - the work is size-independent: a fixed 2 MiB window folded onto the region, kChkStartPasses
 *     passes (64 MiB) first, then grown (at most 64 times a step, toward kChkTargetMs) until one
 *     launch takes kChkMinMs or more, so no verdict rests on a launch shorter than that;
 *   - a zero, non-finite or implausible reading (faster than kChkMaxGbs, or longer on the card than
 *     the host waited for it) is measured again at the same size, never taken as a verdict, at most
 *     kChkMaxBad times. A coherent region is never grown past what a few milliseconds cover: it
 *     reads 64 MiB in 2-5 ms at link speed, so it stops at the first launch.
 * The threshold and the refusal are unchanged. */
constexpr double    kChkCachedGbs   = 100.0;       /* the threshold (see r4d_ar_entry.hip) */
constexpr long long kChkWindow      = 2LL << 20;   /* the virtual window, bytes */
constexpr int       kChkStartPasses = 32;          /* the first timed launch: 64 MiB */
constexpr int       kChkMaxPasses   = 65536;       /* the largest launch: 128 GiB, 2.7 ms at kChkMaxGbs */
constexpr double    kChkMinMs       = 2.0;         /* a verdict needs a launch at least this long */
constexpr double    kChkTargetMs    = 4.0;         /* a grown launch aims at this */
constexpr double    kChkMaxGbs      = 50000.0;     /* faster than any card's L2: not a reading */
constexpr int       kChkMaxBad      = 4;           /* readings measured again, at most */
constexpr int       kChkMaxLaunches = 12;          /* timed launches in all, at most */

/* One timed launch, as the device part reports it. */
struct ChkReading {
    double dev_ms  = 0.0;    /* the card's own clock: first block's start to last block's end */
    double host_ms = -1.0;   /* the host's wait for the launch (an upper bound), or -1 */
    double ev_ms   = -1.0;   /* hipEventElapsedTime around it, for the log only, or -1 */
};

struct ChkResult {
    double      gbs = -1.0;   /* the verdict's rate; -1 when there is none (err says why) */
    double      ms = 0.0;     /* the deciding launch's time on the card */
    double      ev_ms = -1.0; /* the deciding launch's event time (log only) */
    long long   bytes = 0;    /* the deciding launch's bytes */
    int         passes = 0;   /* the deciding launch's passes over the window */
    int         launches = 0; /* timed launches */
    int         bad = 0;      /* readings measured again */
    std::string err;          /* a HIP error, or why no reading counted */
    std::string trail;        /* every timed launch: "<passes>p <ms> ms[ ev <ms>][ bad: why]" */
};

/* Why a reading does not count, or empty when it does. */
inline std::string chk_bad(const ChkReading& r, long long bytes) {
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
            return out;
        }
        const std::string why = chk_bad(r, bytes);
        std::snprintf(one, sizeof one, "%s%dp %.3f ms", out.trail.empty() ? "" : ", ", passes, r.dev_ms);
        out.trail += one;
        if (r.ev_ms >= 0.0) { std::snprintf(one, sizeof one, " ev %.3f", r.ev_ms); out.trail += one; }
        if (!why.empty()) {
            out.trail += " bad: " + why;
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
    return out;
}

}  /* namespace r4d_mbsec */
