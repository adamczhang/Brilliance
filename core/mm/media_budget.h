/* media_budget.h -- Brilliance: the host memory and decoder slots that preparing media may take,
 * shared by every request of the process.
 *
 * A request's pictures, video and audio are decoded on its own HTTP worker while the request is
 * parsed, which is before the admission queue counts it. Each decode is bounded by itself
 * (max_source_pixels, a video's 2 GiB of kept frames), but nothing bounded their sum. Here a decode
 * takes a lease on a shared budget first, sized from the media's stated dimensions, and gives it
 * back when its working buffers are gone, however it ends.
 *
 *   - A decode that does not fit waits its turn, first come first served, for a bounded time and in
 *     a bounded line. Past either it is refused with RAD_E_FULL (the API's 429, retry later), before
 *     anything is decoded.
 *   - A thread never waits while it holds a lease (acquire and resize give up what `lease` holds
 *     before they wait), so waiting decodes cannot block each other for good.
 *   - A cost above the whole budget is refused immediately, even on an idle server.
 *
 * media_budget() is the decode budget. media_hold_budget() counts what outlives the decode: the
 * patches of processed media, from the parse until the encoder has read them (mm::Item::hold). It
 * is only ever tried, never waited for, since a request holds its earlier items meanwhile.
 *
 * Header only: tests compile media.cpp and processor.cpp without the rest of the core. */
#pragma once
#include "rad_types.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace rad {
namespace mm {

/* ---- the client's cancellation, for the work done on its thread */

/* Names the request's "the peer is gone" test for this thread while the scope lives. The decode
 * loops and the budget's line poll it, so a client that hung up stops paying for its video. Null
 * (an in-process request) never cancels. Scopes nest; `gone` must outlive the scope. */
class MediaCancelScope {
public:
    explicit MediaCancelScope(const std::function<bool()>* gone) : before_(slot()) { slot() = gone; }
    ~MediaCancelScope() { slot() = before_; }
    MediaCancelScope(const MediaCancelScope&) = delete;
    MediaCancelScope& operator=(const MediaCancelScope&) = delete;

    static bool cancelled() {
        const std::function<bool()>* g = slot();
        return g && *g && (*g)();
    }

private:
    static const std::function<bool()>*& slot() {
        static thread_local const std::function<bool()>* s = nullptr;
        return s;
    }
    const std::function<bool()>* before_;
};

inline constexpr const char* kMediaCancelled = "the client closed the connection";

/* a * b * c for non-negative factors, INT64_MAX when it does not fit. */
inline int64_t media_bytes(int64_t a, int64_t b, int64_t c = 1) {
    int64_t r = 0;
    if (a < 0 || b < 0 || c < 0 || __builtin_mul_overflow(a, b, &r) ||
        __builtin_mul_overflow(r, c, &r))
        return INT64_MAX;
    return r;
}
inline int64_t media_sum(int64_t a, int64_t b) {
    int64_t r = 0;
    return __builtin_add_overflow(a, b, &r) ? INT64_MAX : r;
}

/* ---- the budget */

struct MediaBudgetLimits {
    int64_t bytes = (int64_t)4 << 30;
    int32_t slots = 0;            /* decodes at once; 0: one a hardware thread, at least 4 */
    int32_t max_waiting = 32;     /* under the transport's 64 spare workers, so probes still serve */
    int64_t wait_ms = 60000;
};

class MediaBudget;

/* What one decode holds. Moves, never copies; returns its share when it dies. */
class MediaLease {
public:
    MediaLease() = default;
    ~MediaLease() { reset(); }
    MediaLease(MediaLease&& o) noexcept
        : of_(std::exchange(o.of_, nullptr)), bytes_(std::exchange(o.bytes_, 0)),
          slots_(std::exchange(o.slots_, 0)) {}
    MediaLease& operator=(MediaLease&& o) noexcept {
        if (this != &o) {
            reset();
            of_ = std::exchange(o.of_, nullptr);
            bytes_ = std::exchange(o.bytes_, 0);
            slots_ = std::exchange(o.slots_, 0);
        }
        return *this;
    }
    MediaLease(const MediaLease&) = delete;
    MediaLease& operator=(const MediaLease&) = delete;

    inline void reset();
    explicit operator bool() const { return of_ != nullptr; }
    int64_t bytes() const { return bytes_; }

    /* Add bytes without waiting. On failure the lease is unchanged. */
    inline bool grow(int64_t more);

private:
    friend class MediaBudget;
    MediaBudget* of_ = nullptr;
    int64_t      bytes_ = 0;
    int32_t      slots_ = 0;
};

class MediaBudget {
public:
    explicit MediaBudget(MediaBudgetLimits l = MediaBudgetLimits{}) : l_(l) {}
    MediaBudget(const MediaBudget&) = delete;
    MediaBudget& operator=(const MediaBudget&) = delete;

    /* A lease of `bytes` and `slots`, waiting for it if need be. Whatever `out` held is given back
     * first. RAD_E_FULL when the line is full or the wait ran out, RAD_E_CANCELLED when the client
     * left; `why` says which, and `out` is then empty. */
    int acquire(int64_t bytes, int32_t slots, MediaLease* out, std::string* why) {
        out->reset();
        std::unique_lock<std::mutex> lk(m_);
        if (bytes < 0 || bytes > l_.bytes) {
            ++refused_;
            if (why) *why = "the decoded media exceeds the server's preprocessing memory limit";
            return RAD_E_INVAL;
        }
        if (line_.empty() && fits(bytes, slots)) { grant(bytes, slots, out); return RAD_OK; }
        if ((int64_t)line_.size() >= l_.max_waiting || l_.wait_ms <= 0) {
            ++refused_;
            return busy(why);
        }
        const uint64_t me = ++last_;
        line_.push_back(me);
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(l_.wait_ms);
        for (;;) {
            if (line_.front() == me && fits(bytes, slots)) {
                line_.pop_front();
                grant(bytes, slots, out);
                cv_.notify_all();   /* the next in line may fit beside this one */
                return RAD_OK;
            }
            /* Asked without the lock: it reads the client's socket. */
            lk.unlock();
            const bool gone = MediaCancelScope::cancelled();
            lk.lock();
            const auto now = std::chrono::steady_clock::now();
            if (gone || now >= until) {
                line_.erase(std::find(line_.begin(), line_.end(), me));
                ++refused_;
                cv_.notify_all();
                if (!gone) return busy(why);
                if (why) *why = kMediaCancelled;
                return RAD_E_CANCELLED;
            }
            if (line_.front() == me && fits(bytes, slots)) continue;   /* freed meanwhile */
            cv_.wait_until(lk, std::min(until, now + std::chrono::milliseconds(100)));
        }
    }

    /* `held` changed to `bytes`, once the media's real size is known. A smaller size is kept in
     * place; a larger one is given back whole and waited for again, so nothing is held in line. */
    int resize(MediaLease* held, int64_t bytes, std::string* why) {
        const int32_t slots = std::max<int32_t>(held->slots_, 1);
        if (held->of_ == this) {
            std::lock_guard<std::mutex> lk(m_);
            const int64_t want = bytes;
            if (want < 0 || want > l_.bytes) {
                ++refused_;
                if (why) *why = "the decoded media exceeds the server's preprocessing memory limit";
                return RAD_E_INVAL;
            }
            if (want <= held->bytes_) {
                used_ -= held->bytes_ - want;
                held->bytes_ = want;
                cv_.notify_all();
                return RAD_OK;
            }
        }
        return acquire(bytes, slots, held, why);
    }

    /* A lease of `bytes` and no slot if it fits now. */
    bool try_acquire(int64_t bytes, MediaLease* out) {
        out->reset();
        std::lock_guard<std::mutex> lk(m_);
        if (!line_.empty() || !fits(bytes, 0)) { ++refused_; return false; }
        grant(bytes, 0, out);
        return true;
    }

    /* Replaces the limits and returns the old ones. Leases already out are kept. */
    MediaBudgetLimits set_limits(const MediaBudgetLimits& l) {
        std::lock_guard<std::mutex> lk(m_);
        cv_.notify_all();
        return std::exchange(l_, l);
    }

    int64_t capacity() const { std::lock_guard<std::mutex> lk(m_); return l_.bytes; }
    int64_t used() const { std::lock_guard<std::mutex> lk(m_); return used_; }
    int32_t active_slots() const { std::lock_guard<std::mutex> lk(m_); return slots_used_; }
    int64_t waiting() const { std::lock_guard<std::mutex> lk(m_); return (int64_t)line_.size(); }
    int64_t refused() const { std::lock_guard<std::mutex> lk(m_); return refused_; }

private:
    friend class MediaLease;

    int32_t slot_count() const {
        if (l_.slots > 0) return l_.slots;
        static const int32_t hw =
            std::max<int32_t>(4, (int32_t)std::thread::hardware_concurrency());
        return hw;
    }
    int32_t clamp_slots(int32_t s) const { return std::min(std::max(s, 0), slot_count()); }
    bool fits(int64_t bytes, int32_t slots) const {
        return bytes >= 0 && bytes <= l_.bytes - used_ &&
               slots_used_ + clamp_slots(slots) <= slot_count();
    }
    void grant(int64_t bytes, int32_t slots, MediaLease* out) {
        out->of_ = this;
        out->bytes_ = bytes;
        out->slots_ = clamp_slots(slots);
        used_ += out->bytes_;
        slots_used_ += out->slots_;
    }
    static int busy(std::string* why) {
        if (why)
            *why = "the server is preparing as much media as its memory budget allows; retry shortly";
        return RAD_E_FULL;
    }
    void give_back(int64_t bytes, int32_t slots) {
        std::lock_guard<std::mutex> lk(m_);
        used_ -= bytes;
        slots_used_ -= slots;
        cv_.notify_all();
    }

    mutable std::mutex      m_;
    std::condition_variable cv_;
    MediaBudgetLimits       l_;
    int64_t                 used_ = 0;
    int32_t                 slots_used_ = 0;
    std::deque<uint64_t>    line_;      /* who waits, oldest first */
    uint64_t                last_ = 0;
    int64_t                 refused_ = 0;
};

inline void MediaLease::reset() {
    if (!of_) return;
    MediaBudget* b = std::exchange(of_, nullptr);
    b->give_back(std::exchange(bytes_, 0), std::exchange(slots_, 0));
}

inline bool MediaLease::grow(int64_t more) {
    if (!of_) return false;
    if (more <= 0) return true;
    std::lock_guard<std::mutex> lk(of_->m_);
    if (more > of_->l_.bytes - of_->used_) return false;
    of_->used_ += more;
    bytes_ += more;
    return true;
}

/* The two budgets of the process. Never destroyed: a lease may outlive main's statics. */
inline MediaBudget& media_budget() {
    static MediaBudget* b = new MediaBudget();
    return *b;
}
inline MediaBudget& media_hold_budget() {
    static MediaBudget* b = [] {
        MediaBudgetLimits l;
        l.bytes = (int64_t)8 << 30;
        return new MediaBudget(l);
    }();
    return *b;
}

/* ---- what a decode is charged */

/* A decoded surface, the conversion's padded copy and the packed result, at four bytes a pixel
 * each: above what any 8-bit source needs. */
inline int64_t media_image_cost(int64_t w, int64_t h) { return media_bytes(w, h, 12); }

/* Before the size is known: the stream probe may decode one frame of up to `max_pixels`. */
inline int64_t media_probe_cost(int64_t max_pixels) {
    return media_bytes(std::max<int64_t>(max_pixels, 0), 4);
}

/* The kept RGB frames and the decoder's reference surfaces. */
inline int64_t media_video_cost(int64_t kept, int64_t w, int64_t h) {
    return media_sum(media_bytes(kept, media_bytes(w, h, 3)), media_bytes(w, h, 32));
}

/* During a decode: `held` was charged `*charged` for what the header stated, and the work now
 * needs `need`. The difference is taken without waiting, since the decode is under way; RAD_E_FULL
 * when it does not fit. */
inline int media_cover(MediaLease* held, int64_t* charged, int64_t need, std::string* why) {
    if (need <= *charged) return RAD_OK;
    if (!held->grow(need - *charged)) {
        *why = "the media is larger than its header says, and the server has no room for the rest "
               "now; retry shortly";
        return RAD_E_FULL;
    }
    *charged = need;
    return RAD_OK;
}

inline constexpr int32_t kImageSlots = 1;
inline constexpr int32_t kVideoSlots = 4;    /* the decoder's slice threads (media.cpp) */
inline constexpr int32_t kAudioSlots = 1;

}  /* namespace mm */
}  /* namespace rad */
