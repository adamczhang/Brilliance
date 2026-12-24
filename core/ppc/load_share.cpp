/* load_share.cpp -- see load_share.h. */
#include "ppc/load_share.h"
#include "device/device.h"
#include "rad_internal.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include "os/os.h"
#endif

namespace rad {
namespace ppc {

/* The section's head; the ranks' units follow at 4 KiB. A new pagefile section is zero. */
struct LoadShare::State {
    alignas(64) std::atomic<uint32_t> go;
    alignas(64) std::atomic<uint64_t> error;             /* (rank + 1) << 32 | -RAD_E_*, 0 none */
    alignas(64) std::atomic<uint64_t> taken;             /* segments claimed */
    alignas(64) std::atomic<int64_t>  bytes;
    alignas(64) std::atomic<uint64_t> done[kMaxWindows]; /* a window's segments finished, ever */
    alignas(64) std::atomic<uint64_t> released[kMaxRanks];   /* reads each rank is done with */
};

int64_t LoadShare::cut(int64_t c0, int64_t c1) const {
    int64_t at = c1;
    for (bool again = true; again;) {
        again = false;
        auto it = std::lower_bound(whole_.begin(), whole_.end(), at,
                                   [](const Unit& u, int64_t v) { return u.lo < v; });
        while (it != whole_.begin()) {
            --it;
            if (it->lo + window_ < at) break;
            if (it->hi > at) {
                at = it->lo;
                again = true;
                break;
            }
        }
    }
    return at > c0 ? at : c1;
}

void LoadShare::plan(std::vector<size_t> read_of_segment) {
    read_of_ = std::move(read_of_segment);
    need_.assign(read_of_.empty() ? 0 : read_of_.back() + 1, 0);
    for (size_t r : read_of_) ++need_[r];
    for (size_t r = (size_t)n_win_; r < need_.size(); ++r) need_[r] += need_[r - (size_t)n_win_];
}

#if defined(_WIN32)

static int64_t up4k(int64_t v) { return (v + 4095) & ~(int64_t)4095; }

bool LoadShare::map_units(const std::string& name, int64_t bytes, std::string* why) {
    sec_ = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, (DWORD)((uint64_t)bytes >> 32),
                              (DWORD)((uint64_t)bytes & 0xffffffffu), name.c_str());
    if (sec_) st_ = (State*)MapViewOfFile(sec_, FILE_MAP_ALL_ACCESS, 0, 0, (SIZE_T)bytes);
    if (!st_) *why = "it could not map " + humanb(bytes) + " (error " + std::to_string(GetLastError()) + ")";
    return st_ != nullptr;
}

int LoadShare::open(Ctl* ctl, const std::vector<Unit>& mine, int64_t bytes, int64_t window,
                    int64_t pad, std::unique_ptr<LoadShare>* out, uint32_t stall_ms) {
    static_assert(sizeof(State) <= 4096 && std::atomic<uint64_t>::is_always_lock_free, "a shared layout");
    out->reset();
    const int world = ctl->world(), me = ctl->rank();
    /* What each rank brings. `serial` names the sections: above every earlier load's of any rank. */
    struct Post { int64_t units, bytes, window, serial; };
    static std::atomic<int64_t> last{ 0 };
    const Post my{ (int64_t)mine.size(), bytes, window, last.load() + 1 };
    std::vector<Post> all((size_t)world);
    RAD_TRY(ctl->agree_all("load-share", &my, sizeof my, all.data()));
    int64_t n = 0, first = 0, sum = 0, least = INT64_MAX, serial = 0;
    bool same = true;
    for (int r = 0; r < world; ++r) {
        const Post& p = all[(size_t)r];
        if (r < me) first += p.units;
        n += p.units;
        sum += p.bytes;
        least = std::min(least, p.bytes);
        serial = std::max(serial, p.serial);
        same = same && p.window == window;
    }
    for (int64_t v = last.load(); v < serial && !last.compare_exchange_weak(v, serial);) {}
    if (!n || !least) return RAD_OK;
    if (!same) {
        if (!me) RAD_INFO("load: each rank reads the container for itself: their windows differ in size");
        return RAD_OK;
    }

    /* A rank that cannot join says why, and then no rank does. */
    struct Can { int32_t ok; char why[252]; };
    auto agreed = [&](bool ok, const std::string& why, bool* yes) -> int {
        Can c{};
        c.ok = ok;
        std::snprintf(c.why, sizeof c.why, "%s", why.c_str());
        std::vector<Can> cans((size_t)world);
        RAD_TRY(ctl->agree_all("load-share-can", &c, sizeof c, cans.data()));
        *yes = true;
        for (int r = 0; r < world && *yes; ++r)
            if (!cans[(size_t)r].ok) {
                *yes = false;
                if (!me)
                    RAD_WARN("load: each rank reads the container for itself, which reads it up to %d "
                             "times: rank %d cannot share the read: %s", world, r, cans[(size_t)r].why);
            }
        return RAD_OK;
    };
    std::unique_ptr<LoadShare> s(new LoadShare());
    s->ctl_ = ctl;
    s->stall_ms_ = stall_ms;
    s->window_ = window;
    s->stride_ = up4k(window + pad);
    const std::string base = "load-" + std::to_string(serial);
    std::string why;
    bool yes = s->map_units(object_name(ctl->job(), base + "-units"),
                            up4k(4096 + n * (int64_t)sizeof(Unit)), &why);
    Unit* const shared = yes ? (Unit*)((char*)s->st_ + 4096) : nullptr;
    if (yes) std::copy(mine.begin(), mine.end(), shared + first);
    RAD_TRY(agreed(yes, why, &yes));
    if (!yes) return RAD_OK;

    s->units_.assign(shared, shared + n);
    std::sort(s->units_.begin(), s->units_.end(), [](const Unit& a, const Unit& b) {
        return a.lo != b.lo ? a.lo < b.lo : a.hi != b.hi ? a.hi > b.hi : a.whole > b.whole;
    });
    int64_t hi = -1;
    for (const Unit& u : s->units_) {
        s->bytes_ += std::max<int64_t>(0, u.hi - std::max(u.lo, hi));
        hi = std::max(hi, u.hi);
        if (u.whole && u.hi - u.lo <= window) s->whole_.push_back(u);
    }
    /* Under an eighth of the file read twice is not worth meeting for. */
    if (sum - s->bytes_ < s->bytes_ / 8) {
        if (!me) RAD_INFO("load: each rank reads its own share of the container: together %s, for the %s "
                          "it holds of them", humanb(sum).c_str(), humanb(s->bytes_).c_str());
        return RAD_OK;
    }
    /* No more windows than the rank with the least to read would have pinned. */
    s->n_win_ = (int)std::min<int64_t>(kMaxWindows, (least + window - 1) / window);
    s->win_ = (uint8_t*)rad_dev_map_shared(object_name(ctl->job(), base + "-win").c_str(),
                                           s->n_win_ * s->stride_, nullptr);
    if (!s->win_) why = rad_dev_last_error();
    RAD_TRY(agreed(s->win_ != nullptr, why, &yes));
    if (yes) *out = std::move(s);
    return RAD_OK;
}

LoadShare::~LoadShare() {
    if (win_) rad_dev_free(win_, RAD_MEM_HOST_MAPPED);
    if (st_) UnmapViewOfFile(st_);
    if (sec_) CloseHandle(sec_);
}

void LoadShare::go() { st_->go.store(1, std::memory_order_release); }

void LoadShare::fail(int rc) {
    uint64_t none = 0;
    st_->error.compare_exchange_strong(none, (uint64_t)(ctl_->rank() + 1) << 32 | (uint32_t)-rc);
}

uint64_t LoadShare::moved() const {
    uint64_t n = st_->taken.load();
    for (int b = 0; b < n_win_; ++b) n += st_->done[b].load();
    for (int r = 0; r < ctl_->world(); ++r) n += st_->released[r].load();
    return n;
}

size_t LoadShare::freed() const {
    uint64_t least = UINT64_MAX;
    for (int r = 0; r < ctl_->world(); ++r)
        least = std::min(least, st_->released[r].load(std::memory_order_acquire));
    return (size_t)least + (size_t)n_win_;
}

int LoadShare::wait(const std::function<bool()>& ready, const std::function<bool()>& stop) {
    using Clock = std::chrono::steady_clock;
    /* Until the leader has its turn at the drive nothing moves: an agreement's bound, then. */
    constexpr uint32_t kTurnMs = 15 * 60 * 1000;
    uint64_t seen = 0;
    Clock::time_point since = Clock::now();
    for (uint64_t n = 0;; ++n) {
        if (const uint64_t e = st_->error.load(std::memory_order_acquire)) {
            const int rc = -(int)(uint32_t)e, who = (int)(e >> 32) - 1;
            if (who != ctl_->rank())
                RAD_ERR("load: rank %d stopped the shared read of the container: %s", who, rad_strerror(rc));
            return rc;
        }
        if (ready()) return RAD_OK;
        if (ctl_->aborted() || (stop && stop())) return RAD_E_CANCELLED;
        if (n % 64 == 0) {
            const bool going = st_->go.load(std::memory_order_acquire) != 0;
            const uint64_t now = moved() * 2 + going;
            if (now != seen) {
                seen = now;
                since = Clock::now();
            } else if (const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - since).count();
                       ms >= (int64_t)(going ? stall_ms_ : kTurnMs)) {
                RAD_ERR("load: the shared read of the container has not moved for %lld s; a rank of the job "
                        "holds it", (long long)(ms / 1000));
                fail(RAD_E_STATE);
                return RAD_E_STATE;
            }
        }
        os::sleep_us(n < 8 ? 50 : 600);
    }
}

int LoadShare::take(size_t* k, const std::function<bool()>& stop) {
    for (;;) {
        uint64_t at = 0;
        RAD_TRY(wait([&] {
            at = st_->taken.load(std::memory_order_acquire);
            return at >= read_of_.size() ||
                   (st_->go.load(std::memory_order_acquire) && read_of_[(size_t)at] < freed());
        }, stop));
        if (at >= read_of_.size()) return 0;
        if (st_->taken.compare_exchange_strong(at, at + 1)) {
            *k = (size_t)at;
            return 1;
        }
    }
}

void LoadShare::filled(size_t k, int64_t bytes) {
    st_->bytes.fetch_add(bytes);
    st_->done[read_of_[k] % (size_t)n_win_].fetch_add(1, std::memory_order_acq_rel);
}

int LoadShare::wait_read(size_t r) {
    return wait([&] {
        return st_->done[r % (size_t)n_win_].load(std::memory_order_acquire) >= need_[r];
    }, {});
}

void LoadShare::release(size_t r) {
    st_->released[ctl_->rank()].store(r + 1, std::memory_order_release);
}

int64_t LoadShare::read_bytes() const { return st_->bytes.load(); }

#else   /* a process-per-card job is a Windows feature: each rank would read for itself */

int LoadShare::open(Ctl*, const std::vector<Unit>&, int64_t, int64_t, int64_t,
                    std::unique_ptr<LoadShare>* out, uint32_t) {
    out->reset();
    return RAD_OK;
}
LoadShare::~LoadShare() = default;
bool     LoadShare::map_units(const std::string&, int64_t, std::string*) { return false; }
void     LoadShare::go() {}
int      LoadShare::take(size_t*, const std::function<bool()>&) { return RAD_E_UNSUPPORTED; }
void     LoadShare::filled(size_t, int64_t) {}
int      LoadShare::wait_read(size_t) { return RAD_E_UNSUPPORTED; }
void     LoadShare::release(size_t) {}
void     LoadShare::fail(int) {}
int64_t  LoadShare::read_bytes() const { return 0; }
int      LoadShare::wait(const std::function<bool()>&, const std::function<bool()>&) { return RAD_E_UNSUPPORTED; }
uint64_t LoadShare::moved() const { return 0; }
size_t   LoadShare::freed() const { return 0; }

#endif

}  /* namespace ppc */
}  /* namespace rad */
