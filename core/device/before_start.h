/* before_start.h -- Brilliance: the part of a start's memory allowance that it has already taken.
 *
 * The host check (place/host_admit.h, ppc/job.h) reads Available RAM after the start has brought up
 * the GPU runtime, the kernels and the model's program. What those took is gone from the reading, and
 * the allowance that stands for them was subtracted again in full: a start that fits could be refused.
 *
 * So Available is read twice, before the start takes anything (`before`) and at the check (`now`), and
 * a plan whose peak holds `allowance` must keep the floor by both:
 *     before - held - peak               >= floor     from the start's own beginning
 *     now    - (peak - allowance)        >= floor     what is left, less what is certainly still to come
 * `held` is what the start has pinned by then. The peak has no part for that, so it comes off the first
 * reading. Both together are one subtraction: the check may add allowance_taken() to `now`. It is never
 * negative, so no start is held to less than `now` alone gives it.
 *
 * What it cannot see: memory another program takes between the two readings looks like this start's
 * own, up to the allowance. The first reading is therefore good for kBeforeStartNs only, and for one
 * start: the first model a server loads. A later one has the server's own memory behind it already,
 * and is checked from `now` alone.
 *
 * Pure but for the slot's atomics: no HIP, no Win32. */
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>

namespace rad {

/* Past this the first reading is too old to speak for the start. */
constexpr uint64_t kBeforeStartNs = 30ull * 1000 * 1000 * 1000;

/* What of `allowance` is gone from `now` already; 0 when a reading is missing (negative). */
constexpr int64_t allowance_taken(int64_t before, int64_t now, int64_t held, int64_t allowance) {
    if (before < 0 || now < 0 || held < 0 || allowance <= 0 || now >= before || held >= before - now) return 0;
    return std::min(before - now - held, allowance);
}

/* Available RAM before a start took anything, and when it was read (rad_mono_ns). */
struct BeforeStart {
    int64_t  avail = -1;
    uint64_t at_ns = 0;
    /* The reading at `now_ns`, or -1: none, or too old. */
    int64_t fresh(uint64_t now_ns) const {
        return avail >= 0 && now_ns >= at_ns && now_ns - at_ns <= kBeforeStartNs ? avail : -1;
    }
};

/* Where the reading waits for the first start: in the process, or in a job's control section
 * (ppc/ctl.h), whose writer is the supervisor. take() gives it once. */
struct BeforeStartSlot {
    std::atomic<int64_t>  avail{ -1 };
    std::atomic<uint64_t> at_ns{ 0 };
    void set(int64_t bytes, uint64_t now_ns) {
        at_ns.store(now_ns, std::memory_order_relaxed);
        avail.store(bytes, std::memory_order_release);
    }
    BeforeStart take() {
        BeforeStart b;
        b.avail = avail.exchange(-1, std::memory_order_acq_rel);
        b.at_ns = at_ns.load(std::memory_order_relaxed);
        return b;
    }
};
static_assert(sizeof(BeforeStartSlot) == 16 && std::atomic<int64_t>::is_always_lock_free,
              "BeforeStartSlot is a shared layout");
inline BeforeStartSlot process_before_start;   /* main sets it before anything can start HIP */

/* One start's use of the reading, over its checks. The first check decides what was taken, while the
 * reading is fresh; a later one, after the load, may only find less. */
struct StartAllowance {
    BeforeStart before;
    int64_t     taken = -1;      /* -1: not checked yet */
    int64_t at_check(int64_t now, int64_t held, int64_t allowance, uint64_t now_ns) {
        taken = taken < 0 ? allowance_taken(before.fresh(now_ns), now, held, allowance)
                          : std::min(taken, allowance_taken(before.avail, now, held, allowance));
        return taken;
    }
};

}  /* namespace rad */
