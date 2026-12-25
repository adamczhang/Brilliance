/* ctl.cpp -- see ctl.h.
 *
 * The Win32 plumbing (a pagefile-backed named section, named events, a section-header counter as
 * the agreements' barrier) follows the first Brilliance's core/split/section.cpp and agree.cpp
 * (radiance 1.10, read only). New here: one section holding every region at fixed offsets with a
 * layout signature, the framed ring a follower (it had two slots and a per-step acknowledgement),
 * multi-round agreements, the job pin ledger and the doorbell events. */
#include "ppc/ctl.h"
#include "ppc/life.h"
#include "ppc/wire.h"
#include "rad_internal.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <immintrin.h>
#include <csignal>
#include "os/os.h"
#include "os/host_budget.h"
#endif

namespace rad {
namespace ppc {

const char* rank_state_name(int s) {
    static const char* const n[] = { "none", "starting", "agreeing", "loaded", "serving",
                                     "stopping", "done", "failed", "closed" };
    return s >= 0 && s < (int)(sizeof n / sizeof n[0]) ? n[s] : "?";
}

const char* abort_reason_name(uint32_t r) {
    static const char* const n[] = { "none", "a rank's error", "a rank died", "a startup failure",
                                     "a launch failure", "the supervisor is gone",
                                     "a damaged ring frame", "a stop not obeyed in time", "a test" };
    return r < sizeof n / sizeof n[0] ? n[r] : "?";
}

static int64_t up4k(int64_t v) { return (v + 4095) & ~(int64_t)4095; }
static int64_t up64(int64_t v) { return (v + 63) & ~(int64_t)63; }

CtlLayout ctl_layout(int world, int64_t ring_bytes) {
    CtlLayout l;
    // The supervisor accepts up to 256 MiB. Reject an invalid peer value
    // before alignment or multiplication, even on the initial 4 KiB view.
    if (world < 1 || world > kMaxRanks || ring_bytes < 64 * 1024 || ring_bytes > 256 * kMiB) return l;
    ring_bytes = up4k(ring_bytes);
    l.header = 0;
    l.ledger = 4096;
    l.status = 8192;
    l.rpc = l.status + (int64_t)world * 4096;
    l.agree = up4k(l.rpc + (int64_t)world * (int64_t)sizeof(RpcSlot));
    l.agree_round = 4096 + (int64_t)world * kAgreeBytes;
    l.rings = l.agree + (int64_t)kAgreeRounds * l.agree_round;
    l.ring_bytes = ring_bytes;
    l.ring_stride = 4096 + ring_bytes;
    l.total = l.rings + (int64_t)(world - 1) * l.ring_stride;
    const int64_t f[] = { (int64_t)kCtlVersion, world, l.ledger, l.status, l.rpc, l.agree,
                          l.agree_round, l.rings, l.ring_bytes, l.ring_stride, l.total,
                          (int64_t)sizeof(CtlHeader), (int64_t)offsetof(CtlHeader, launch),
                          (int64_t)sizeof(CtlHeader::launch), (int64_t)sizeof(RankStatus), kAgreeRounds };
    l.sig = fnv1a(f, sizeof f);
    return l;
}

namespace {

uint64_t now_ns() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

/* The head of one agreement round; each rank's data follows at 4 KiB + rank x kAgreeBytes. */
struct AgreeHead {
    std::atomic<int32_t> arrived;
    uint32_t rsv;
    uint64_t tag[kMaxRanks];
    int64_t  bytes[kMaxRanks];     /* this round's part */
    int64_t  total[kMaxRanks];     /* the whole agreement's size */
};
static_assert(sizeof(AgreeHead) <= 4096, "AgreeHead fits its 4 KiB head");

/* A wait's pacing: spin briefly, then give the core away. */
struct Pace {
    uint64_t n = 0;
    void step() {
#if defined(_WIN32)
        if (++n < 2048) _mm_pause();
        else if (n < 4096) SwitchToThread();
        else Sleep(1);
#else
        ++n;
        std::this_thread::yield();
#endif
    }
};

}  /* namespace */

#if defined(_WIN32)

/* ------------------------------------------------------------------ the process's job link */
namespace {
std::atomic<Ctl*> g_link{ nullptr };
std::atomic<bool> g_stop{ false }, g_abort{ false }, g_leaving{ false };
}  /* namespace */

Ctl* link_ctl() { return g_link.load(std::memory_order_acquire); }
bool link_stop_requested() { return g_stop.load(std::memory_order_acquire); }
bool link_abort_requested() { return g_abort.load(std::memory_order_acquire); }
bool link_leaving_requested() { return g_leaving.load(std::memory_order_acquire); }

/* ------------------------------------------------------------------ the section */

Ctl::~Ctl() { close(); }

CtlHeader*  Ctl::header() const { return base_ ? reinterpret_cast<CtlHeader*>(base_ + lay_.header) : nullptr; }
JobLedger*  Ctl::ledger() const {
    if (home_) return home_->ledger();
    return base_ ? reinterpret_cast<JobLedger*>(base_ + lay_.ledger) : nullptr;
}
RankStatus* Ctl::status(int r) const {
    return base_ && r >= 0 && r < world_ ? reinterpret_cast<RankStatus*>(base_ + lay_.status + (int64_t)r * 4096)
                                         : nullptr;
}
RpcSlot* Ctl::rpc(int r) const {
    return base_ && r >= 0 && r < world_
        ? reinterpret_cast<RpcSlot*>(base_ + lay_.rpc + (int64_t)r * (int64_t)sizeof(RpcSlot)) : nullptr;
}

int Ctl::open_events(bool create) {
    auto ev = [&](const std::string& what, bool manual) -> HANDLE {
        const std::string n = object_name(job_, what);
        HANDLE h = create ? CreateEventA(nullptr, manual ? TRUE : FALSE, FALSE, n.c_str())
                          : OpenEventA(EVENT_MODIFY_STATE | SYNCHRONIZE, FALSE, n.c_str());
        if (!h) RAD_ERR("process-per-card: could not %s the event %s (error %lu)",
                        create ? "create" : "open", n.c_str(), GetLastError());
        return h;
    };
    ev_abort_ = ev("abort", true);
    if (!ev_abort_) return RAD_E_STATE;
    ev_cmd_.assign((size_t)world_, nullptr);
    ev_rpc_.assign((size_t)world_, nullptr);
    for (int r = 1; r < world_; ++r) {
        ev_cmd_[(size_t)r] = ev("cmd-" + std::to_string(r), false);
        ev_rpc_[(size_t)r] = ev("rpc-" + std::to_string(r), false);
        if (!ev_cmd_[(size_t)r] || !ev_rpc_[(size_t)r]) return RAD_E_STATE;
    }
    if (create) {
        /* The stop event: the supervisor's request to the leader to drain (a service stop). */
        stop_ev_ = ev("stop", true);
        if (!stop_ev_) return RAD_E_STATE;
    }
    return RAD_OK;
}

int Ctl::create(const std::string& job, int world, int64_t ring_bytes, uint64_t generation) {
    close();
    if (!valid_job_id(job) || world < 1 || world > kMaxRanks) {
        RAD_ERR("process-per-card: job id '%s' or world %d is not valid", job.c_str(), world);
        return RAD_E_INVAL;
    }
    lay_ = ctl_layout(world, ring_bytes);
    if (lay_.total <= 0) return RAD_E_INVAL;
    const std::string name = object_name(job, "ctl");
    HANDLE h = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                  (DWORD)((uint64_t)lay_.total >> 32),
                                  (DWORD)((uint64_t)lay_.total & 0xffffffffu), name.c_str());
    if (!h) {
        RAD_ERR("process-per-card: could not create the %s control section %s (error %lu)",
                gib_text(lay_.total).c_str(), name.c_str(), GetLastError());
        return RAD_E_NOMEM;
    }
    if (GetLastError() == ERROR_ALREADY_EXISTS) {
        CloseHandle(h);
        RAD_ERR("process-per-card: the control section %s already exists (another job of the same id?)",
                name.c_str());
        return RAD_E_STATE;
    }
    map_ = h;
    base_ = (char*)MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, (SIZE_T)lay_.total);
    if (!base_) {
        RAD_ERR("process-per-card: could not map the control section (error %lu)", GetLastError());
        close();
        return RAD_E_NOMEM;
    }
    job_ = job;
    world_ = world;
    rank_ = -1;
    owner_ = true;
    /* A new pagefile section is zero: every counter, word and ring starts at 0. */
    CtlHeader* hd = header();
    hd->version = kCtlVersion;
    hd->world = world;
    std::snprintf(hd->job, sizeof hd->job, "%s", job.c_str());
    hd->generation = generation;
    hd->layout_sig = lay_.sig;
    hd->ring_bytes = lay_.ring_bytes;
    hd->total_bytes = lay_.total;
    hd->supervisor_pid = GetCurrentProcessId();
    ledger()->floor.store(kDefaultFloor);
    /* No job limit until the supervisor sets one: -1. A zeroed limit would be no room. */
    ledger()->limit.store(-1);
    ledger()->before.avail.store(-1);
    if (open_events(true) < 0) { close(); return RAD_E_STATE; }
    std::atomic_thread_fence(std::memory_order_release);
    hd->magic = kCtlMagic;
    return RAD_OK;
}

int Ctl::open(const std::string& job, int rank, int world) {
    close();
    if (!valid_job_id(job) || world < 1 || world > kMaxRanks || rank < 0 || rank >= world) {
        RAD_ERR("process-per-card: cannot open job '%s' as rank %d of %d", job.c_str(), rank, world);
        return RAD_E_INVAL;
    }
    const std::string name = object_name(job, "ctl");
    HANDLE h = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, name.c_str());
    if (!h) {
        RAD_ERR("process-per-card: rank %d could not open the control section %s (error %lu); was it "
                "started by its supervisor?", rank, name.c_str(), GetLastError());
        return RAD_E_NOTFOUND;
    }
    map_ = h;
    /* The header first, to learn the ring size the supervisor chose. */
    auto* peek = (CtlHeader*)MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, 4096);
    if (!peek) { close(); return RAD_E_NOMEM; }
    struct {
        uint64_t magic, sig, generation;
        uint32_t supervisor;
        uint32_t version;
        int32_t  world;
        int64_t  ring_bytes, total;
        char     job[72];
    } hv{};
    hv.magic = peek->magic;
    hv.generation = peek->generation;
    hv.supervisor = peek->supervisor_pid;
    hv.sig = peek->layout_sig;
    hv.version = peek->version;
    hv.world = peek->world;
    hv.ring_bytes = peek->ring_bytes;
    hv.total = peek->total_bytes;
    std::memcpy(hv.job, peek->job, sizeof hv.job);
    UnmapViewOfFile(peek);
    lay_ = ctl_layout(world, hv.ring_bytes);
    if (hv.magic != kCtlMagic || hv.version != kCtlVersion || hv.world != world ||
        !hv.supervisor || std::strncmp(hv.job, job.c_str(), sizeof hv.job) != 0 ||
        !std::all_of(hv.job + job.size(), hv.job + sizeof hv.job, [](char c) { return !c; }) ||
        lay_.total <= 0 || hv.ring_bytes != lay_.ring_bytes ||
        hv.sig != lay_.sig || hv.total != lay_.total) {
        RAD_ERR("process-per-card: the control section %s is not this job's layout (magic %s, world %d "
                "against %d, signature %s)", name.c_str(), hv.magic == kCtlMagic ? "ok" : "wrong",
                (int)hv.world, world, hv.sig == lay_.sig ? "ok" : "different");
        close();
        return RAD_E_STATE;
    }
    base_ = (char*)MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, (SIZE_T)lay_.total);
    if (!base_) { close(); return RAD_E_NOMEM; }
    // The initial view was only a sizing probe. Validate the view that will
    // actually be used before opening events or publishing rank state.
    const auto* actual = reinterpret_cast<const CtlHeader*>(base_);
    if (actual->magic != hv.magic || actual->version != hv.version ||
        actual->generation != hv.generation || actual->supervisor_pid != hv.supervisor ||
        actual->world != world || actual->layout_sig != lay_.sig ||
        actual->ring_bytes != lay_.ring_bytes || actual->total_bytes != lay_.total ||
        std::memcmp(actual->job, hv.job, sizeof hv.job) != 0) {
        close();
        return RAD_E_STATE;
    }
    job_ = job;
    world_ = world;
    rank_ = rank;
    if (open_events(false) < 0) { close(); return RAD_E_STATE; }
    pend_off_.assign((size_t)world, 0);
    pend_need_.assign((size_t)world, 0);
    if (RankStatus* s = status(rank)) {
        read_seq_ = s->consumed_seq.load();
        read_off_ = s->consumed_off.load();
    }
    // A supervised rank must not overwrite another process's assignment.
    // Unsponsored host fixtures may still claim an empty row atomically.
    const uint32_t self = GetCurrentProcessId();
    uint32_t pid = 0;
    if (!header()->rank[rank].pid.compare_exchange_strong(pid, self) && pid != self) {
        RAD_ERR("process-per-card: rank %d belongs to pid %u, not %u", rank, pid, self);
        close();
        return RAD_E_STATE;
    }
    return RAD_OK;
}

void Ctl::close() {
    char* view = base_;
    base_ = nullptr;
    if (view) UnmapViewOfFile(view);
    auto shut = [](void*& h) { if (h) CloseHandle((HANDLE)h); h = nullptr; };
    for (void*& e : ev_cmd_) shut(e);
    for (void*& e : ev_rpc_) shut(e);
    ev_cmd_.clear();
    ev_rpc_.clear();
    shut(ev_abort_);
    shut(stop_ev_);
    shut(map_);
    rank_ = -1;
    world_ = 0;
    owner_ = false;
    home_ = nullptr;
    k_ = 0;
    read_seq_ = read_off_ = next_off_ = 0;
}

/* ------------------------------------------------------------------ the job's words */

void Ctl::set_abort(int rank, uint32_t reason) {
    if (!base_) return;
    uint64_t want = 0;
    const uint64_t w = ((uint64_t)(uint32_t)(rank + 1) << 32) | reason;
    header()->abort.compare_exchange_strong(want, w);
    if (ev_abort_) SetEvent((HANDLE)ev_abort_);
    /* Wake every parked follower so its wait sees the word now. */
    for (size_t r = 1; r < ev_cmd_.size(); ++r)
        if (ev_cmd_[r]) SetEvent((HANDLE)ev_cmd_[r]);
}

bool Ctl::aborted(uint64_t* word) const {
    const uint64_t w = base_ ? header()->abort.load(std::memory_order_acquire) : 0;
    if (word) *word = w;
    return w != 0 || link_abort_requested();
}

void Ctl::set_stop() {
    if (!base_) return;
    header()->stop.store(1, std::memory_order_release);
    for (size_t r = 1; r < ev_cmd_.size(); ++r)
        if (ev_cmd_[r]) SetEvent((HANDLE)ev_cmd_[r]);
}
bool Ctl::stopped() const { return base_ && header()->stop.load(std::memory_order_acquire) != 0; }

void Ctl::request_stop() {
    if (stop_ev_) SetEvent((HANDLE)stop_ev_);
}

void Ctl::set_state(RankState s) {
    if (base_ && rank_ >= 0) header()->rank[rank_].state.store(s, std::memory_order_release);
}

void Ctl::beat() {
    if (!base_ || rank_ < 0) return;
    const uint64_t t = now_ns();
    status(rank_)->heartbeat_ns.store(t, std::memory_order_relaxed);
    if (rank_ == 0) header()->heartbeat_ns.store(t, std::memory_order_relaxed);
}

/* ------------------------------------------------------------------ the ring */

namespace {
struct RingView {
    RingHead* head;
    char*     frames;
    int64_t   size;
};
}  /* namespace */

static RingView ring_of(char* base, const CtlLayout& l, int f) {
    char* r = base + l.rings + (int64_t)(f - 1) * l.ring_stride;
    return RingView{ reinterpret_cast<RingHead*>(r), r + 4096, l.ring_bytes };
}

int Ctl::ring_reserve(int f, int64_t bytes, uint8_t** dst, uint32_t timeout_ms) {
    if (!base_) return RAD_E_STATE;
    if (f < 1 || f >= world_ || bytes < 0 || !dst) return RAD_E_INVAL;
    /* After the job's abort nothing more is sent, room or not. */
    if (aborted()) return RAD_E_CANCELLED;
    const RingView rv = ring_of(base_, lay_, f);
    const int64_t need = up64((int64_t)sizeof(RingFrame) + bytes);
    if (need > rv.size / 2) {
        RAD_ERR("process-per-card: a %lld-byte frame for rank %d is larger than half its %s ring "
                "(BRILLIANCE_PPC_RING_MIB)", (long long)bytes, f, gib_text(rv.size).c_str());
        return RAD_E_INVAL;
    }
    const uint64_t woff = rv.head->write_off.load(std::memory_order_relaxed);
    const int64_t pos = (int64_t)(woff % (uint64_t)rv.size);
    const bool wrap = pos + need > rv.size;
    const uint64_t at = wrap ? woff + (uint64_t)(rv.size - pos) : woff;   /* the frame's offset */
    const uint64_t end = at + (uint64_t)need;
    /* Space: the follower has consumed everything older than `end - size`. */
    RankStatus* st = status(f);
    const auto t0 = std::chrono::steady_clock::now();
    Pace pace;
    while (end - st->consumed_off.load(std::memory_order_acquire) > (uint64_t)rv.size) {
        if (aborted()) return RAD_E_CANCELLED;
        if (timeout_ms && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(timeout_ms)) {
            RAD_ERR("process-per-card: rank %d has not consumed its ring in %u ms (consumed frame %llu)",
                    f, timeout_ms, (unsigned long long)st->consumed_seq.load());
            return RAD_E_FULL;
        }
        pace.step();
    }
    if (wrap && rv.size - pos >= (int64_t)sizeof(RingFrame)) {
        RingFrame w{};
        w.magic = kFrameMagic;
        w.type = kFrameWrap;
        w.seq = rv.head->write_seq.load(std::memory_order_relaxed) + 1;
        std::memcpy(rv.frames + pos, &w, sizeof w);
    }
    pend_off_[(size_t)f] = at;
    pend_need_[(size_t)f] = need;
    *dst = reinterpret_cast<uint8_t*>(rv.frames + (int64_t)(at % (uint64_t)rv.size)) + sizeof(RingFrame);
    return RAD_OK;
}

int Ctl::ring_publish(int f, uint16_t type, int64_t bytes) {
    if (!base_) return RAD_E_STATE;
    if (f < 1 || f >= world_ || pend_need_[(size_t)f] <= 0) return RAD_E_STATE;
    if (aborted()) { pend_need_[(size_t)f] = 0; return RAD_E_CANCELLED; }
    const RingView rv = ring_of(base_, lay_, f);
    const uint64_t at = pend_off_[(size_t)f];
    if (up64((int64_t)sizeof(RingFrame) + bytes) > pend_need_[(size_t)f]) return RAD_E_INVAL;
    char* p = rv.frames + (int64_t)(at % (uint64_t)rv.size);
    RingFrame fr{};
    fr.magic = kFrameMagic;
    fr.type = type;
    fr.seq = rv.head->write_seq.load(std::memory_order_relaxed) + 1;
    fr.bytes = (uint64_t)bytes;
    fr.checksum = fnv1a(p + sizeof(RingFrame), (size_t)bytes);
    std::memcpy(p, &fr, sizeof fr);
    rv.head->write_off.store(at + (uint64_t)up64((int64_t)sizeof(RingFrame) + bytes), std::memory_order_release);
    rv.head->write_seq.store(fr.seq, std::memory_order_seq_cst);
    pend_need_[(size_t)f] = 0;
    /* The doorbell, when the follower has parked (it rechecks write_seq after raising `waiting`). */
    if (status(f)->waiting.load(std::memory_order_seq_cst)) SetEvent((HANDLE)ev_cmd_[(size_t)f]);
    return RAD_OK;
}

int Ctl::ring_write(int f, uint16_t type, const void* src, int64_t bytes, uint32_t timeout_ms) {
    uint8_t* dst = nullptr;
    RAD_TRY(ring_reserve(f, bytes, &dst, timeout_ms));
    if (bytes) std::memcpy(dst, src, (size_t)bytes);
    return ring_publish(f, type, bytes);
}

int Ctl::ring_next(const uint8_t** src, uint16_t* type, int64_t* bytes, uint32_t timeout_ms,
                   const std::function<void()>& idle) {
    if (!base_ || rank_ < 1) return RAD_E_STATE;
    const RingView rv = ring_of(base_, lay_, rank_);
    RankStatus* st = status(rank_);
    const auto t0 = std::chrono::steady_clock::now();
    auto last_idle = t0;
    uint64_t spins = 0;
    /* After the job's abort a frame already queued is not applied either. */
    if (aborted()) return RAD_E_CANCELLED;
    for (;;) {
        if (rv.head->write_seq.load(std::memory_order_acquire) > read_seq_) {
            const int64_t pos = (int64_t)(read_off_ % (uint64_t)rv.size);
            RingFrame fr{};
            if (pos + (int64_t)sizeof fr <= rv.size) std::memcpy(&fr, rv.frames + pos, sizeof fr);
            if (pos + (int64_t)sizeof fr > rv.size || (fr.magic == kFrameMagic && fr.type == kFrameWrap)) {
                read_off_ += (uint64_t)(rv.size - pos);
                continue;
            }
            const char* why = nullptr;
            if (fr.magic != kFrameMagic) why = "a frame with no magic";
            else if (fr.seq != read_seq_ + 1) why = "a frame out of sequence";
            /* Unsigned and before up64(): a damaged length near INT64_MAX must not wrap the sum and
             * send the checksum past the section. `pos + sizeof fr <= rv.size` holds here. */
            else if (fr.bytes > (uint64_t)(rv.size - pos) - sizeof fr ||
                     (uint64_t)up64((int64_t)sizeof fr + (int64_t)fr.bytes) > (uint64_t)(rv.size - pos))
                why = "a frame running past the ring";
            else if (fnv1a(rv.frames + pos + sizeof fr, (size_t)fr.bytes) != fr.checksum)
                why = "a frame whose checksum does not match";
            if (why) {
                RAD_ERR("process-per-card: rank %d's ring holds %s at frame %llu (offset %llu)", rank_,
                        why, (unsigned long long)(read_seq_ + 1), (unsigned long long)read_off_);
                set_abort(rank_, kAbortRingDamaged);
                return RAD_E_STATE;
            }
            *src = reinterpret_cast<const uint8_t*>(rv.frames + pos + sizeof fr);
            *type = fr.type;
            *bytes = (int64_t)fr.bytes;
            next_off_ = read_off_ + (uint64_t)up64((int64_t)sizeof fr + (int64_t)fr.bytes);
            return RAD_OK;
        }
        if (aborted()) return RAD_E_CANCELLED;
        /* The leader's STOP with nothing queued: this follower's stop record was never written
         * (Engine::ppc_stop_followers skips a ring it cannot reserve), so it leaves here instead of
         * waiting out the stop grace. The leader publishes its frames before the word, so a frame
         * seen missing after the word is seen set is truly absent; queued frames are handed out
         * first, above. The caller tells this from the abort with aborted(). */
        if (stopped() && rv.head->write_seq.load(std::memory_order_seq_cst) <= read_seq_)
            return RAD_E_CANCELLED;
        const auto now = std::chrono::steady_clock::now();
        if (timeout_ms && now - t0 > std::chrono::milliseconds(timeout_ms)) return RAD_E_FULL;
        if (++spins < 4096) { _mm_pause(); continue; }
        /* Park: raise `waiting`, look once more, then sleep on the doorbell. */
        st->waiting.store(1, std::memory_order_seq_cst);
        if (rv.head->write_seq.load(std::memory_order_seq_cst) <= read_seq_ && !aborted() && !stopped())
            WaitForSingleObject((HANDLE)ev_cmd_[(size_t)rank_], 50);
        st->waiting.store(0, std::memory_order_relaxed);
        beat();
        if (idle && (std::chrono::steady_clock::now() - last_idle > std::chrono::milliseconds(50) ||
                     rpc(rank_)->req.load(std::memory_order_acquire) != rpc(rank_)->rep.load())) {
            last_idle = std::chrono::steady_clock::now();
            idle();
        }
    }
}

void Ctl::ring_done() {
    if (!base_ || rank_ < 1) return;
    ++read_seq_;
    read_off_ = next_off_;
    RankStatus* st = status(rank_);
    st->consumed_off.store(read_off_, std::memory_order_release);
    st->consumed_seq.store(read_seq_, std::memory_order_release);
}

/* ------------------------------------------------------------------ STATUS */

void Ctl::post_error(int err, int step) {
    if (!base_ || rank_ < 0) return;
    RankStatus* st = status(rank_);
    st->err_step.store(step, std::memory_order_relaxed);
    st->err.store(err, std::memory_order_release);
}

int Ctl::follower_error(int* who, int* step) const {
    if (!base_) return RAD_E_STATE;
    for (int r = 1; r < world_; ++r) {
        const int e = status(r)->err.load(std::memory_order_acquire);
        if (e < 0) {
            if (who) *who = r;
            if (step) *step = status(r)->err_step.load();
            return e;
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ RPC */

int Ctl::rpc_call(int f, int32_t verb, const int64_t args[4], int64_t values[2], uint32_t timeout_ms) {
    RAD_TRY(rpc_post(f, verb, args));
    return rpc_wait(f, values, timeout_ms);
}

int Ctl::rpc_post(int f, int32_t verb, const int64_t args[4]) {
    if (!base_) return RAD_E_STATE;
    if (f < 1 || f >= world_) return RAD_E_INVAL;
    RpcSlot* s = rpc(f);
    const uint64_t seq = s->req.load(std::memory_order_relaxed) + 1;
    s->verb = verb;
    s->status = 0;
    for (int i = 0; i < 4; ++i) s->args[i] = args ? args[i] : 0;
    s->req.store(seq, std::memory_order_seq_cst);
    SetEvent((HANDLE)ev_cmd_[(size_t)f]);
    return RAD_OK;
}

int Ctl::rpc_wait(int f, int64_t values[2], uint32_t timeout_ms) {
    if (!base_) return RAD_E_STATE;
    if (f < 1 || f >= world_) return RAD_E_INVAL;
    RpcSlot* s = rpc(f);
    const uint64_t seq = s->req.load(std::memory_order_relaxed);
    const auto t0 = std::chrono::steady_clock::now();
    Pace pace;
    while (s->rep.load(std::memory_order_acquire) != seq) {
        if (aborted()) return RAD_E_CANCELLED;
        if (timeout_ms && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(timeout_ms)) {
            RAD_ERR("process-per-card: rank %d did not answer request %d in %u ms", f, (int)s->verb, timeout_ms);
            return RAD_E_STATE;
        }
        pace.step();
    }
    if (values) { values[0] = s->values[0]; values[1] = s->values[1]; }
    return s->status;
}

int Ctl::rpc_serve(const std::function<int(int32_t, const int64_t*, int64_t*)>& fn) {
    if (!base_ || rank_ < 1) return RAD_E_STATE;
    RpcSlot* s = rpc(rank_);
    const uint64_t req = s->req.load(std::memory_order_acquire);
    if (req == s->rep.load(std::memory_order_relaxed)) return 0;
    /* The request was read first, so a frame published before it is seen here. */
    if (ring_of(base_, lay_, rank_).head->write_seq.load(std::memory_order_acquire) > read_seq_) return 0;
    int64_t v[2] = { 0, 0 };
    s->status = fn ? fn(s->verb, s->args, v) : RAD_E_UNSUPPORTED;
    s->values[0] = v[0];
    s->values[1] = v[1];
    s->rep.store(req, std::memory_order_release);
    return 1;
}

/* ------------------------------------------------------------------ AGREE */

int Ctl::agree_round(const char* tag, uint64_t th, int part, const void* mine, int64_t bytes,
                     int64_t total, void* out) {
    if (!base_ || rank_ < 0) return RAD_E_STATE;
    if (k_ >= kAgreeRounds) {
        RAD_ERR("process-per-card: more than %d agreement rounds ('%s')", kAgreeRounds, tag);
        return RAD_E_FULL;
    }
    const int k = k_++;
    char* round = base_ + lay_.agree + (int64_t)k * lay_.agree_round;
    auto* h = reinterpret_cast<AgreeHead*>(round);
    h->tag[rank_] = th;
    h->bytes[rank_] = bytes;
    h->total[rank_] = total;
    if (bytes) std::memcpy(round + 4096 + (int64_t)rank_ * kAgreeBytes, mine, (size_t)bytes);
    h->arrived.fetch_add(1, std::memory_order_acq_rel);
    set_state(kRankAgreeing);
    const auto t0 = std::chrono::steady_clock::now();
    Pace pace;
    while (h->arrived.load(std::memory_order_acquire) < world_) {
        if (aborted()) {
            const Fault f = read_fault(*this);
            if (f.reason == kAbortRankError && f.err_rank == f.rank && f.step == kStartStep)
                RAD_ERR("process-per-card: startup aborted: %s", fault_text(f).c_str());
            else
                RAD_ERR("process-per-card: the job was aborted during startup (agreement %d, '%s'%s): %s%s",
                        k, tag, part ? ", a later part" : "", abort_reason_name(f.reason),
                        f.rank >= 0 ? (" from rank " + std::to_string(f.rank)).c_str() : "");
            return RAD_E_CANCELLED;
        }
        if (link_stop_requested()) {
            RAD_INFO("process-per-card: the job was asked to stop during startup (agreement %d, '%s')", k, tag);
            return RAD_E_CANCELLED;
        }
        if (agree_bounded_ && std::chrono::steady_clock::now() - t0 > std::chrono::minutes(15)) {
            RAD_ERR("process-per-card: agreement %d ('%s'): %d of %d ranks arrived in 15 minutes", k, tag,
                    (int)h->arrived.load(), world_);
            set_abort(rank_, kAbortStartup);
            return RAD_E_STATE;
        }
        pace.step();
    }
    for (int q = 0; q < world_; ++q) {
        if (h->tag[q] != th || h->bytes[q] != bytes || h->total[q] != total) {
            RAD_ERR("process-per-card: agreement %d: this rank reached '%s' (%lld bytes) and rank %d "
                    "another agreement or size (%lld bytes) -- the ranks' startups diverged", k, tag,
                    (long long)total, q, (long long)h->total[q]);
            set_abort(rank_, kAbortStartup);
            return RAD_E_STATE;
        }
        if (out && bytes)
            std::memcpy(static_cast<char*>(out) + (int64_t)q * bytes,
                        round + 4096 + (int64_t)q * kAgreeBytes, (size_t)bytes);
    }
    return RAD_OK;
}

int Ctl::agree_all(const char* tag, const void* mine, int64_t bytes, void* out) {
    if (!base_ || rank_ < 0) return RAD_E_STATE;
    if (bytes < 0 || (bytes > 0 && !mine)) return RAD_E_INVAL;
    const uint64_t th = fnv1a(tag, std::strlen(tag));
    if (bytes <= kAgreeBytes) return agree_round(tag, th, 0, mine, bytes, bytes, out);
    /* Larger: kAgreeBytes a round, gathered into a scratch per part, then laid out rank-major. */
    std::vector<char> part((size_t)(world_ * kAgreeBytes));
    for (int64_t off = 0, p = 0; off < bytes; off += kAgreeBytes, ++p) {
        const int64_t n = std::min<int64_t>(kAgreeBytes, bytes - off);
        RAD_TRY(agree_round(tag, th, (int)p, static_cast<const char*>(mine) + off, n, bytes, part.data()));
        if (out)
            for (int q = 0; q < world_; ++q)
                std::memcpy(static_cast<char*>(out) + (int64_t)q * bytes + off, part.data() + (int64_t)q * n,
                            (size_t)n);
    }
    return RAD_OK;
}

int Ctl::agree_min(const char* tag, int64_t v, int64_t* out) {
    std::vector<int64_t> a((size_t)std::max(world_, 1));
    RAD_TRY(agree_all(tag, &v, sizeof v, a.data()));
    *out = *std::min_element(a.begin(), a.end());
    return RAD_OK;
}
int Ctl::agree_max(const char* tag, int64_t v, int64_t* out) {
    std::vector<int64_t> a((size_t)std::max(world_, 1));
    RAD_TRY(agree_all(tag, &v, sizeof v, a.data()));
    *out = *std::max_element(a.begin(), a.end());
    return RAD_OK;
}
int Ctl::agree_sum(const char* tag, int64_t v, int64_t* out) {
    std::vector<int64_t> a((size_t)std::max(world_, 1));
    RAD_TRY(agree_all(tag, &v, sizeof v, a.data()));
    int64_t t = 0;
    for (int64_t x : a) t += x;
    *out = t;
    return RAD_OK;
}
int Ctl::agree_any(const char* tag, bool v, bool* out) {
    int64_t m = 0;
    RAD_TRY(agree_max(tag, v ? 1 : 0, &m));
    *out = m != 0;
    return RAD_OK;
}
int Ctl::agree_equal(const char* tag, uint64_t hash, int* who) {
    std::vector<uint64_t> a((size_t)std::max(world_, 1));
    RAD_TRY(agree_all(tag, &hash, sizeof hash, a.data()));
    for (int q = 0; q < world_; ++q)
        if (a[(size_t)q] != a[0]) {
            if (who) *who = q;
            RAD_ERR("process-per-card: agreement '%s': rank %d differs from rank 0 (%016llx against %016llx)",
                    tag, q, (unsigned long long)a[(size_t)q], (unsigned long long)a[0]);
            return RAD_E_STATE;
        }
    return RAD_OK;
}

int Ctl::agree_pins(const RankPlan& mine, int64_t mailbox_bytes, JobAdmitOut* out) {
    if (!base_ || rank_ < 0 || !out) return RAD_E_STATE;
    RankPlan p = mine;
    const int64_t mail = std::max<int64_t>(0, mailbox_bytes);
    p.pinned_now += mail;
    p.avail = os::mem_info().avail;
    std::vector<RankPlan> all((size_t)world_);
    RAD_TRY(agree_all("ppc.pins", &p, sizeof p, all.data()));
    JobAdmitIn in;
    in.ranks = all;
    in.shared = 0;
    in.limit = ledger_limit();
    if (home_) {
        /* Read each live row once. Count it against that process's cap and subtract that
         * same number from the job total. The n-gram and mailbox charges in the plan are
         * prospective here. Their registrations follow admission. */
        const JobLedger* L = ledger();
        struct Held { int64_t mine, total; } held{ L->row[home_->rank_].pinned.load(),
                                                   L->total.load() };
        std::vector<Held> seen((size_t)world_);
        RAD_TRY(agree_all("ppc.pins.others", &held, sizeof held, seen.data()));
        int64_t others = seen[0].total;
        for (int r = 0; r < world_; ++r) {
            others -= seen[(size_t)r].mine;
            in.ranks[(size_t)r].pinned_now += seen[(size_t)r].mine;
        }
        p.pinned_now = in.ranks[(size_t)rank_].pinned_now;
        /* What processes outside this session have pinned comes off the job's limit, not onto the
         * new host peak: it is resident already. Rank 0's total, so every rank reaches one verdict. */
        if (others > 0 && in.limit > 0) in.limit = std::max<int64_t>(in.limit - others, 0);
    }
    in.avail = all[0].avail;
    in.before = all[0].before;
    in.floor = ledger()->floor.load();
    if (in.floor <= 0) in.floor = kDefaultFloor;
    *out = admit_job(in);
    ledger_plan(p.pinned_now + p.pool + p.pinned_other);
    if (!out->ok) {
        RAD_ERR("%s", out->why.c_str());
        return RAD_E_NOMEM;
    }
    /* The mailbox registrations bypass the device layer's pin hook: entered here, once a rank. */
    if (mailbox_bytes > 0) {
        std::string why;
        if (ledger_reserve(mailbox_bytes, &why) < 0) {
            RAD_ERR("process-per-card: rank %d's mailboxes: %s", rank_, why.c_str());
            return RAD_E_NOMEM;
        }
    }
    if (rank_ == 0)
        RAD_INFO("process-per-card: the job plans to pin %s (limit %s), a host peak of %s leaving %s above "
                 "the %s floor", gib_text(out->pins).c_str(),
                 in.limit >= 0 ? gib_text(in.limit).c_str() : "none", gib_text(out->peak).c_str(),
                 gib_text(out->left - in.floor).c_str(), gib_text(in.floor).c_str());
    if (rank_ == 0 && in.before >= 0)
        RAD_INFO("process-per-card: %s available now, %s before the ranks started; they have taken %s of "
                 "their %s allowance, which is not subtracted twice", gib_text(in.avail).c_str(),
                 gib_text(in.before).c_str(), gib_text(out->taken).c_str(),
                 gib_text(kLeaderMisc + (world_ - 1) * kFollowerMisc).c_str());
    return RAD_OK;
}

/* ------------------------------------------------------------------ the ledger */

int Ctl::ledger_reserve(int64_t bytes, std::string* why) {
    if (home_) return home_->ledger_reserve(bytes, why);
    if (!base_ || rank_ < 0) return RAD_E_STATE;
    if (bytes <= 0) return RAD_OK;
    JobLedger* L = ledger();
    const int64_t limit = L->limit.load(std::memory_order_acquire);
    int64_t cur = L->total.load(std::memory_order_acquire);
    for (;;) {
        if (bytes > INT64_MAX - cur || !hb::fits(hb::from_pin_limit(limit), cur, 0, bytes)) {
            L->refusals.fetch_add(1, std::memory_order_relaxed);
            const std::string w = "the job would pin " + gib_text(bytes > INT64_MAX - cur ? INT64_MAX : cur + bytes) + " (rank " +
                                  std::to_string(rank_) + " asks " + gib_text(bytes) + "), over its " +
                                  gib_text(limit) + " limit (ppc-pin-limit-gib / BRILLIANCE_PPC_PIN_LIMIT_GIB)";
            if (why) *why = w;
            return RAD_E_NOMEM;
        }
        if (L->total.compare_exchange_weak(cur, cur + bytes, std::memory_order_acq_rel)) break;
    }
    LedgerRow& row = L->row[rank_];
    const int64_t now = row.pinned.fetch_add(bytes, std::memory_order_acq_rel) + bytes;
    int64_t pk = row.peak.load(std::memory_order_relaxed);
    while (now > pk && !row.peak.compare_exchange_weak(pk, now)) {}
    return RAD_OK;
}

void Ctl::ledger_release(int64_t bytes) {
    if (home_) return home_->ledger_release(bytes);
    if (!base_ || rank_ < 0 || bytes <= 0) return;
    JobLedger* L = ledger();
    L->total.fetch_sub(bytes, std::memory_order_acq_rel);
    L->row[rank_].pinned.fetch_sub(bytes, std::memory_order_acq_rel);
}

void Ctl::ledger_plan(int64_t planned) {
    if (home_) return home_->ledger_plan(planned);
    if (base_ && rank_ >= 0) ledger()->row[rank_].planned.store(planned, std::memory_order_release);
}
int64_t Ctl::ledger_limit() const { return ledger() ? ledger()->limit.load(std::memory_order_acquire) : -1; }
bool Ctl::ledger_read(int64_t* limit, int64_t* total) const {
    if (!base_ || !limit || !total) return false;
    const JobLedger* L = ledger();
    const int64_t lim = L->limit.load(std::memory_order_acquire);
    const int64_t tot = L->total.load(std::memory_order_acquire);
    *limit = lim;
    *total = tot;
    return true;
}
void Ctl::ledger_set_limit(int64_t limit) { if (base_) ledger()->limit.store(limit, std::memory_order_release); }
void Ctl::ledger_set_before(int64_t avail, uint64_t now_ns) {
    if (base_) ledger()->before.set(avail, now_ns);
}
BeforeStart Ctl::ledger_take_before() { return base_ ? ledger()->before.take() : BeforeStart{}; }
void Ctl::set_served() { if (base_) ledger()->served.store(1, std::memory_order_release); }
bool Ctl::served() const { return base_ && ledger()->served.load(std::memory_order_acquire) != 0; }
void Ctl::ledger_set_shared(int64_t bytes) {
    if (!base_) return;
    const int64_t was = ledger()->shared.exchange(bytes);
    ledger()->total.fetch_add(bytes - was);
}
void Ctl::ledger_clear_rank(int r) {
    if (!base_ || r < 0 || r >= world_) return;
    const int64_t held = ledger()->row[r].pinned.exchange(0);
    ledger()->total.fetch_sub(held);
}

/* ------------------------------------------------------------------ the job link */

namespace {
struct LinkState {
    std::mutex  mu;
    Ctl         ctl;
    HANDLE      quit = nullptr, stop = nullptr, abort = nullptr, sup = nullptr;
    std::thread watch;

    int start_watch(const std::string& job, int rank);
    void close() {
        /* The owner holds mu. Neither watcher needs it, including on abort. */
        link_leaving();
        if (quit) SetEvent(quit);
        if (watch.joinable()) watch.join();
        g_link.store(nullptr, std::memory_order_release);
        ctl.close();
        for (HANDLE* h : {&quit, &stop, &abort, &sup}) {
            if (*h) CloseHandle(*h);
            *h = nullptr;
        }
    }
    void stop_link() {
        std::lock_guard<std::mutex> lk(mu);
        if (!link_ctl()) return;
        link_leaving();
        if (watch.get_id() == std::this_thread::get_id()) return;  /* owner must join */
        rank_life_stop();
        close();
    }
    ~LinkState() { if (watch.joinable() || quit) stop_link(); }
};

LinkState& link_state() {
    static LinkState state;
    return state;
}

BOOL WINAPI shield_handler(DWORD t) { return t == CTRL_C_EVENT || t == CTRL_BREAK_EVENT; }
}  /* namespace */

void shield_console_interrupt(bool on) { SetConsoleCtrlHandler(shield_handler, on); }

int LinkState::start_watch(const std::string& job, int rank) {
    stop = OpenEventA(SYNCHRONIZE, FALSE, object_name(job, "stop").c_str());
    abort = OpenEventA(SYNCHRONIZE, FALSE, object_name(job, "abort").c_str());
    if (const char* s = std::getenv(kEnvSupervisor); s && *s) {
        sup = OpenProcess(SYNCHRONIZE, FALSE, (DWORD)std::strtoul(s, nullptr, 10));
        if (!sup) {
            RAD_ERR("process-per-card: rank %d cannot watch its supervisor (pid %s, error %lu); it would "
                    "have nothing tying it to the job", rank, s, GetLastError());
            return RAD_E_STATE;
        }
    }
    if (!stop || !abort) {
        RAD_ERR("process-per-card: rank %d could not open its job's stop and abort events", rank);
        return RAD_E_STATE;
    }
    quit = CreateEventA(nullptr, TRUE, FALSE, nullptr);
    if (!quit) {
        RAD_ERR("process-per-card: rank %d could not create its link quit event (error %lu)",
                rank, GetLastError());
        return RAD_E_STATE;
    }
    g_link.store(&ctl, std::memory_order_release);
    watch = std::thread([this, rank] {
        HANDLE hs[4] = { quit, stop, abort, sup };
        DWORD n = sup ? 4 : 3;
        for (;;) {
            const DWORD w = WaitForMultipleObjects(n, hs, FALSE, 1000);
            if (w >= WAIT_OBJECT_0 + n) continue;
            const HANDLE event = hs[w - WAIT_OBJECT_0];
            if (event == quit) break;
            if (event == stop) {
                g_stop.store(true, std::memory_order_release);
                /* The leader drains as on Ctrl-Break. Keep watching abort and
                 * supervisor loss without waiting on the manual-reset STOP again. */
                if (rank == 0 && !link_leaving_requested()) (void)os::request_terminate(SIGTERM);
                hs[1] = abort;
                hs[2] = sup;
                --n;
            } else {
                if (event == sup) ctl.set_abort(-1, kAbortSupervisorGone);
                g_abort.store(true, std::memory_order_release);
                if (rank == 0 && !link_leaving_requested()) (void)os::request_terminate(SIGTERM);
                break;
            }
        }
    });
    return RAD_OK;
}

int link_start(const std::string& job, int rank, int world) {
    auto& state = link_state();
    std::lock_guard<std::mutex> lk(state.mu);
    if (link_ctl()) return RAD_E_STATE;
    g_stop.store(false, std::memory_order_release);
    g_abort.store(false, std::memory_order_release);
    g_leaving.store(false, std::memory_order_release);
    bool claimed = false;
    try {
        RAD_TRY(state.ctl.open(job, rank, world));
        claimed = true;
        state.ctl.set_state(kRankStarting);
        state.ctl.beat();
        const int rc = state.start_watch(job, rank);
        if (rc < 0) {
            state.close();
            return rc;
        }
        rank_life_start(rank);
        return RAD_OK;
    } catch (...) {
        /* No caller owns the link yet. Never publish into a row before open
         * validated the section and claimed it. The handles stay owned even
         * if either thread constructor throws. */
        struct Rollback {
            LinkState& link;
            ~Rollback() { link.close(); }
        } rollback{state};
        link_leaving();
        if (claimed) state.ctl.startup_exception();
        if (state.watch.joinable()) rank_life_stop();
        return RAD_E_STATE;
    }
}

void link_leaving() {
    g_leaving.store(true, std::memory_order_release);
}

void link_stop() {
    link_state().stop_link();
}

int job_pin_reserve(int64_t bytes, std::string* why) {
    Ctl* c = link_ctl();
    return c ? c->ledger_reserve(bytes, why) : RAD_OK;
}
void job_pin_release(int64_t bytes) {
    if (Ctl* c = link_ctl()) c->ledger_release(bytes);
}

#else   /* !_WIN32: a PPC job is a Windows feature */

Ctl::~Ctl() {}
int  Ctl::create(const std::string&, int, int64_t, uint64_t) { return RAD_E_UNSUPPORTED; }
int  Ctl::open(const std::string&, int, int) { return RAD_E_UNSUPPORTED; }
void Ctl::close() {}
CtlHeader*  Ctl::header() const { return nullptr; }
JobLedger*  Ctl::ledger() const { return nullptr; }
RankStatus* Ctl::status(int) const { return nullptr; }
RpcSlot*    Ctl::rpc(int) const { return nullptr; }
void Ctl::set_abort(int, uint32_t) {}
bool Ctl::aborted(uint64_t*) const { return true; }
void Ctl::set_stop() {}
bool Ctl::stopped() const { return true; }
void Ctl::request_stop() {}
void Ctl::set_state(RankState) {}
void Ctl::beat() {}
int  Ctl::ring_write(int, uint16_t, const void*, int64_t, uint32_t) { return RAD_E_UNSUPPORTED; }
int  Ctl::ring_reserve(int, int64_t, uint8_t**, uint32_t) { return RAD_E_UNSUPPORTED; }
int  Ctl::ring_publish(int, uint16_t, int64_t) { return RAD_E_UNSUPPORTED; }
int  Ctl::ring_next(const uint8_t**, uint16_t*, int64_t*, uint32_t, const std::function<void()>&) {
    return RAD_E_UNSUPPORTED;
}
void Ctl::ring_done() {}
void Ctl::post_error(int, int) {}
int  Ctl::follower_error(int*, int*) const { return RAD_E_UNSUPPORTED; }
int  Ctl::rpc_call(int, int32_t, const int64_t*, int64_t*, uint32_t) { return RAD_E_UNSUPPORTED; }
int  Ctl::rpc_post(int, int32_t, const int64_t*) { return RAD_E_UNSUPPORTED; }
int  Ctl::rpc_wait(int, int64_t*, uint32_t) { return RAD_E_UNSUPPORTED; }
int  Ctl::rpc_serve(const std::function<int(int32_t, const int64_t*, int64_t*)>&) { return RAD_E_UNSUPPORTED; }
int  Ctl::agree_all(const char*, const void*, int64_t, void*) { return RAD_E_UNSUPPORTED; }
int  Ctl::agree_min(const char*, int64_t, int64_t*) { return RAD_E_UNSUPPORTED; }
int  Ctl::agree_max(const char*, int64_t, int64_t*) { return RAD_E_UNSUPPORTED; }
int  Ctl::agree_sum(const char*, int64_t, int64_t*) { return RAD_E_UNSUPPORTED; }
int  Ctl::agree_any(const char*, bool, bool*) { return RAD_E_UNSUPPORTED; }
int  Ctl::agree_equal(const char*, uint64_t, int*) { return RAD_E_UNSUPPORTED; }
int  Ctl::agree_pins(const RankPlan&, int64_t, JobAdmitOut*) { return RAD_E_UNSUPPORTED; }
int  Ctl::ledger_reserve(int64_t, std::string*) { return RAD_E_UNSUPPORTED; }
void Ctl::ledger_release(int64_t) {}
void Ctl::ledger_plan(int64_t) {}
int64_t Ctl::ledger_limit() const { return RAD_E_UNSUPPORTED; }
bool Ctl::ledger_read(int64_t*, int64_t*) const { return false; }   /* no section: unavailable */
void Ctl::ledger_set_limit(int64_t) {}
void Ctl::ledger_set_shared(int64_t) {}
void Ctl::ledger_set_before(int64_t, uint64_t) {}
BeforeStart Ctl::ledger_take_before() { return {}; }
void Ctl::set_served() {}
bool Ctl::served() const { return false; }
void Ctl::ledger_clear_rank(int) {}
int  Ctl::open_events(bool) { return RAD_E_UNSUPPORTED; }
int  Ctl::agree_round(const char*, uint64_t, int, const void*, int64_t, int64_t, void*) { return RAD_E_UNSUPPORTED; }
int  link_start(const std::string&, int, int) { return RAD_E_UNSUPPORTED; }
Ctl* link_ctl() { return nullptr; }
bool link_stop_requested() { return false; }
bool link_abort_requested() { return false; }
bool link_leaving_requested() { return false; }
void link_leaving() {}
void link_stop() {}
void shield_console_interrupt(bool) {}
int  job_pin_reserve(int64_t, std::string*) { return RAD_OK; }
void job_pin_release(int64_t) {}

#endif

/* A startup exception can itself be an allocation failure. Publish the
 * rank_fault record without formatting or allocating, ahead of diagnostics.
 * Unwinding may have already posted the error before draining the engine. */
void Ctl::startup_exception() noexcept {
    if (!on() || rank_ < 0) return;
    if (status(rank_)->err.load(std::memory_order_acquire) >= 0)
        post_error(RAD_E_STATE, kStartStep);
    set_state(kRankFailed);
    set_abort(rank_, kAbortRankError);
}

void GateWatch::start(Ctl* c, std::function<bool(bool first)> on_abort) {
    stop();
    if (!c || !on_abort) return;
    std::lock_guard<std::mutex> start_lock(mu_);
    stop_ = false;
    thread_ = std::thread([this, c, cb = std::move(on_abort)] {
        auto finish = [&] {
            std::lock_guard<std::mutex> lk(mu_);
            active_ = false;
        };
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (stop_) { active_ = false; return; }
            }
            /* Leaving is not a fence. A peer can abort while our streams drain.
             * aborted() checks both the shared word and the link's abort flag. */
            if (c->aborted()) break;
            std::unique_lock<std::mutex> lk(mu_);
            if (cv_.wait_for(lk, std::chrono::milliseconds(2), [this] { return stop_; })) {
                active_ = false;
                return;
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (!cb(true)) { finish(); return; }
        for (;;) {
            const bool early = std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5);
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (cv_.wait_for(lk, std::chrono::milliseconds(early ? 5 : 50),
                                 [this] { return stop_; })) {
                    active_ = false;
                    return;
                }
            }
            if (!cb(false)) { finish(); return; }
        }
    });
    active_ = true;
}

void GateWatch::stop() {
    std::unique_lock<std::mutex> lk(mu_);
    stop_ = true;
    cv_.notify_all();
    const auto self = std::this_thread::get_id();
    /* A callback can request a stop, never detach a reader of this and Ctl.
     * A second external stop must also wait for the first join to finish. */
    if (thread_.get_id() == self || joining_ == self) return;
    cv_.wait(lk, [this] { return joining_ == std::thread::id{}; });
    if (!thread_.joinable()) return;
    joining_ = thread_.get_id();
    std::thread t = std::move(thread_);
    lk.unlock();
    t.join();
    lk.lock();
    joining_ = {};
    active_ = false;
    cv_.notify_all();
}

bool GateWatch::running() const {
    std::lock_guard<std::mutex> lk(mu_);
    return active_;
}

}  /* namespace ppc */
}  /* namespace rad */
