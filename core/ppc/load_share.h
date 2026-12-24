/* load_share.h -- one read of the container for every rank of a process-per-card job.
 *
 * Brilliance. A load reads the container front to back once and hands each card its share. With one
 * process per card each rank did that for itself, and a column share is strips narrower than a
 * drive block, so a rank reads the bytes between its strips too: the job read the same stretch of
 * file once a card. Here the ranks read it once between them. The staging windows are one named
 * section every rank registers, the union of what the ranks want is cut into reads that every rank
 * computes alike, each read is made by whichever rank's reader is free, and each rank copies its
 * own bytes out of the window.
 *
 * Pins: a rank registers the windows it would otherwise have allocated, never more of them, so its
 * pinned bytes and the job ledger's count of them (one view a rank, reserved by the device layer)
 * are not above those of a load of its own. In memory the windows are there once.
 *
 * WAITING. A window is read into again once every rank has released it. Every wait ends on the
 * job's abort, on a rank's posted failure, and when nothing of the read has moved for the stall
 * bound, so a rank that dies holding a read stops the others instead of leaving them. */
#pragma once
#include "ppc/ctl.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rad {
namespace ppc {

class LoadShare {
public:
    /* A stretch of the container a rank wants. `whole`: it must lie in one window (a weight laid
     * out straight from it), which only a stretch no longer than a window may ask. */
    struct Unit { int64_t lo, hi, whole; };
    static constexpr int kMaxWindows = 8;
    static constexpr uint32_t kStallMs = 5 * 60 * 1000;

    /* Every rank calls it at the same point of its load, with the device its windows are pinned for
     * selected. `bytes`: what its own read would take. `window`: the bytes a window holds, `pad`:
     * what its allocation adds. RAD_OK with *out set: the ranks share the read. RAD_OK with *out
     * null: each reads for itself, because one of them could not join (the leader logs which and
     * why) or because hardly a byte would be read twice. */
    static int open(Ctl* ctl, const std::vector<Unit>& mine, int64_t bytes, int64_t window,
                    int64_t pad, std::unique_ptr<LoadShare>* out, uint32_t stall_ms = kStallMs);
    ~LoadShare();
    LoadShare(const LoadShare&) = delete;
    LoadShare& operator=(const LoadShare&) = delete;

    const std::vector<Unit>& units() const { return units_; }   /* every rank's, in file order */
    int64_t  bytes() const { return bytes_; }                   /* their union */
    int      windows() const { return n_win_; }
    uint8_t* window(int b) const { return win_ + (int64_t)b * stride_; }
    /* Where to end a read that must stop by `c1`: before the first whole stretch it would split,
     * or at `c1` when that leaves [c0, ...) nothing. */
    int64_t  cut(int64_t c0, int64_t c1) const;
    /* The reads, alike in every rank: the read each segment belongs to, in order. */
    void     plan(std::vector<size_t> read_of_segment);

    /* The leader's: the reads may start (it has its turn at the drive). */
    void go();
    /* A reader's: claims the next segment, once its window is free. 1 with *k, 0 when none is
     * left, RAD_E_CANCELLED when `stop` says so, else the failure. */
    int  take(size_t* k, const std::function<bool()>& stop);
    void filled(size_t k, int64_t bytes);
    /* The issuing thread's: waits for read `r`, and hands its window back once this rank's copies
     * out of it are done (in order). */
    int  wait_read(size_t r);
    void release(size_t r);
    /* This rank cannot go on: every other rank's waits end. */
    void fail(int rc);
    int64_t read_bytes() const;                                 /* read so far, by every rank */

private:
    struct State;
    LoadShare() = default;
    int  wait(const std::function<bool()>& ready, const std::function<bool()>& stop);
    bool map_units(const std::string& name, int64_t bytes, std::string* why);
    uint64_t moved() const;
    size_t   freed() const;      /* reads below this may be filled */

    Ctl*     ctl_ = nullptr;
    uint32_t stall_ms_ = kStallMs;
    void*    sec_ = nullptr;     /* the state and units section's handle */
    State*   st_ = nullptr;
    uint8_t* win_ = nullptr;     /* this rank's view of the windows */
    int64_t  stride_ = 0, window_ = 0, bytes_ = 0;
    int      n_win_ = 0;
    std::vector<Unit>     units_, whole_;
    std::vector<size_t>   read_of_;
    std::vector<uint64_t> need_; /* read -> its window's count of finished segments once filled */
};

}  /* namespace ppc */
}  /* namespace rad */
