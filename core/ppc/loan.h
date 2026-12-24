/* loan.h -- the KV loan across a job's processes: which figures the leader may trust.
 *
 * Brilliance. The leader's cache lends idle blocks to the expert slab of every card
 * (Engine::loan_tick). In one process it reads each slab as it moves the boundary. Across
 * processes a follower learns an offer when it applies the record that carries it and posts what
 * its slab holds, so the leader reads old figures. A figure that is too high only delays a shrink;
 * one that is too low would hand out a block an expert still sits in.
 *
 * The rule. Between two offers a slab never reaches past the larger of the offer it applied last
 * and what it held then: it fills up to the offer and only drains above it. So:
 *   - a follower that has applied the newest offer holds at most max(that offer, its posted
 *     figure), whenever it posted the figure after applying it;
 *   - of one that has not, only this is known: it holds no more than the cache's mark, which
 *     covered every offer when it was made and has not come down since.
 * The mark therefore never goes below the larger of the new offer and each follower's bound.
 *
 * Host only, no engine type: tests/ppc_loan_test.cpp walks every order of the two sides. */
#pragma once
#include <algorithm>
#include <cstdint>

namespace rad::ppc {

/* How long a request may wait for the other cards to give lent blocks back, all of them together,
 * before the job ends (Engine::ppc_take_back). A sound card needs only what is left of its pass. */
constexpr uint32_t kTakeBackWaitMs = 60000;
/* What is left of it after `spent_ns`. Never 0, which Ctl::rpc_wait takes as no limit. */
constexpr uint32_t take_back_left(uint64_t spent_ns) {
    const uint64_t ms = spent_ns / 1000000ull;
    return ms < kTakeBackWaitMs ? kTakeBackWaitMs - (uint32_t)ms : 1u;
}

struct LoanLeader {
    int64_t  offer = 0;     /* what the slabs may fill, in the cache's tokens */
    uint64_t seq = 0;       /* its number; 0 before the first */

    /* The most a follower's slab can hold now or later under the current offer. `mark` is the
     * cache's. Read `applied` before `held`: a follower posts them the other way round. */
    int64_t bound(uint64_t applied, int64_t held, int64_t mark) const {
        return applied == seq ? std::min(mark, std::max(offer, held)) : mark;
    }
    /* A new offer: it is numbered, so a follower applies each once and never an older one. */
    void make(int64_t tokens) {
        if (seq && tokens == offer) return;
        offer = tokens;
        ++seq;
    }
};

struct LoanFollower {
    uint64_t applied = 0;
    /* Whether an offer that arrives with a record is newer than the one in force. A record written
     * before a take-back can be read after it. */
    bool newer(uint64_t seq) const { return seq > applied; }
};

}  /* namespace rad::ppc */
