/* ppc_loan_test.cpp -- the KV loan between a job's processes, in every order (core/ppc/loan.h).
 *
 * Brilliance. The leader lends idle cache blocks to the expert slab of every card, and takes them
 * back at once when a request needs them, holding the scheduler's lock while it waits. Two things
 * must hold in every order the processes can run in:
 *   - a block the cache may hand out is never one a slab still holds;
 *   - nobody waits for ever: the leader never waits for a card that is itself waiting for work the
 *     leader has not issued.
 * The model below takes the engine's steps one memory access at a time (Engine::loan_tick,
 * ppc_take_back, rank_loop; Engine::follow, follow_offer, follow_take_back; Ctl::rpc_serve) and
 * visits every state they reach. The decisions are the real ones, LoanLeader and LoanFollower. Each
 * rule is then dropped in turn, and the walk must find what it prevents. Host only, no device. */
#include "rad_test.h"
#include "ppc/loan.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <set>
#include <string>
#include <vector>

using namespace rad::ppc;

namespace {

constexpr int kTokens = 3;      /* what the cache could lend at most */

struct Record { int8_t pass, offer, seq; };

struct Follower {
    std::vector<Record> ring;
    int pc = 0;                 /* 0 at its ring wait */
    int pass = 0;               /* the pass being applied; 0 none */
    int issued = 0;             /* passes whose share it has issued */
    int offer = 0, held = 0;    /* the slab: what it may fill, what it holds */
    LoanFollower seen;
    int posted_held = 0, posted_seq = 0;      /* RankStatus */
    int req = 0, rep = 0, req_tokens = 0, req_seq = 0;   /* RpcSlot */
};

struct State {
    int pc = 0, f = 0;          /* the leader's step, and the follower it is at */
    int ops = 0;                /* what it has done */
    int mark = 0;               /* the cache's loan: blocks above it may be handed out */
    LoanLeader loan;
    int passes = 0, issued = 0; /* published; its own share issued */
    int want = 0;               /* the tick's offer or the request's tokens */
    int read_seq = 0, bound = 0;
    std::vector<char> ask;
    std::vector<Follower> fs;
};

/* The rules, each of which a case drops. */
struct Rules {
    bool ask_after_issue = true;    /* take back only once the leader's own share is issued */
    bool number_checked = true;     /* a posted figure counts only with the newest offer's number */
    bool frames_first = true;       /* a request is answered with no frame unread... */
    bool never_older = true;        /* ...and an offer older than the one in force is not applied */
};

struct Found { bool overlap = false, stuck = false; size_t states = 0; int take_backs = 0; };

std::string key(const State& s) {
    std::string k;
    auto put = [&k](int64_t v) { k += (char)(v + 1); };
    for (int64_t v : { (int64_t)s.pc, (int64_t)s.f, (int64_t)s.ops, (int64_t)s.mark, s.loan.offer,
                       (int64_t)s.loan.seq, (int64_t)s.passes, (int64_t)s.issued, (int64_t)s.want,
                       (int64_t)s.read_seq, (int64_t)s.bound }) put(v);
    for (char a : s.ask) put(a);
    for (const Follower& f : s.fs) {
        for (int v : { f.pc, f.pass, f.issued, f.offer, f.held, (int)f.seen.applied, f.posted_held,
                       f.posted_seq, f.req, f.rep, f.req_tokens, f.req_seq, (int)f.ring.size() }) put(v);
        for (const Record& r : f.ring) { put(r.pass); put(r.offer); put(r.seq); }
    }
    return k;
}

enum { kPlan, kPublish, kIssue, kTickSeq, kTickHeld, kTickSet, kBackSeq, kBackHeld, kBackAsk,
       kBackDrain, kBackWait };

int64_t figure(const State& s, const Follower& f, const Rules& R) {
    if (!R.number_checked) return f.posted_held;
    return s.loan.bound((uint64_t)s.read_seq, f.posted_held, s.mark);
}

/* Every state one step of the leader reaches. */
void leader(const State& s, const Rules& R, int max_ops, std::vector<State>* out) {
    const int F = (int)s.fs.size();
    auto to = [&](auto edit) { State n = s; edit(n); out->push_back(std::move(n)); };
    auto each = [](State& n, int next) { if (++n.f == (int)n.fs.size()) { n.f = 0; n.pc = next; } };
    auto take_backs = [&] {
        for (int t = 0; t < s.mark; ++t)
            to([&](State& n) { ++n.ops; n.want = t; n.f = 0; n.pc = kBackSeq; n.ask.assign((size_t)F, 0); });
    };
    switch (s.pc) {
    case kPlan:
        if (s.ops == max_ops) return;
        to([&](State& n) { ++n.ops; ++n.passes; n.f = 0; n.pc = kPublish; });
        for (int t = 0; t <= kTokens; ++t)
            to([&](State& n) { ++n.ops; n.want = t; n.f = 0; n.bound = 0; n.pc = kTickSeq; });
        take_backs();
        return;
    case kPublish:
        to([&](State& n) {
            n.fs[(size_t)n.f].ring.push_back({ (int8_t)n.passes, (int8_t)n.loan.offer, (int8_t)n.loan.seq });
            each(n, kIssue);
        });
        return;
    case kIssue:
        to([&](State& n) { n.issued = n.passes; n.pc = kPlan; });
        if (!R.ask_after_issue && s.ops < max_ops) take_backs();
        return;
    case kTickSeq:
        to([&](State& n) { n.read_seq = n.fs[(size_t)n.f].posted_seq; n.pc = kTickHeld; });
        return;
    case kTickHeld:
        to([&](State& n) {
            n.bound = std::max(n.bound, (int)figure(n, n.fs[(size_t)n.f], R));
            n.pc = kTickSeq;
            each(n, kTickSet);
        });
        return;
    case kTickSet:
        to([&](State& n) { n.mark = std::max(n.want, n.bound); n.loan.make(n.want); n.pc = kPlan; });
        return;
    case kBackSeq:
        to([&](State& n) { n.read_seq = n.fs[(size_t)n.f].posted_seq; n.pc = kBackHeld; });
        return;
    case kBackHeld:
        to([&](State& n) {
            n.ask[(size_t)n.f] = figure(n, n.fs[(size_t)n.f], R) > n.want;
            n.pc = kBackSeq;
            each(n, kBackAsk);
            if (n.pc == kBackAsk) n.loan.make(n.want);
        });
        return;
    case kBackAsk:
        to([&](State& n) {
            Follower& f = n.fs[(size_t)n.f];
            if (n.ask[(size_t)n.f]) { ++f.req; f.req_tokens = n.want; f.req_seq = (int)n.loan.seq; }
            each(n, kBackDrain);
        });
        return;
    case kBackDrain:
        /* The leader's own card finishes only what every card has issued. */
        for (const Follower& f : s.fs) if (f.issued < s.issued) return;
        to([&](State& n) { n.pc = kBackWait; });
        return;
    case kBackWait:
        if (s.ask[(size_t)s.f] && s.fs[(size_t)s.f].rep != s.fs[(size_t)s.f].req) return;
        to([&](State& n) {
            each(n, n.issued == n.passes ? kPlan : kIssue);
            if (n.pc != kBackWait) n.mark = n.want;
        });
        return;
    }
}

/* Every state one step of follower `i` reaches. */
void follower(const State& s, size_t i, const Rules& R, std::vector<State>* out) {
    const Follower& f = s.fs[i];
    auto to = [&](auto edit) { State n = s; edit(n.fs[i]); out->push_back(std::move(n)); };
    switch (f.pc) {
    case 0:
        if (!f.ring.empty())
            to([&](Follower& n) {
                const Record r = n.ring.front();
                n.ring.erase(n.ring.begin());
                n.pass = r.pass;
                n.pc = 3;
                if (n.seen.newer((uint64_t)r.seq) || (!R.never_older && r.seq)) {
                    n.offer = r.offer;
                    n.seen.applied = (uint64_t)r.seq;
                    n.pc = 1;
                }
            });
        if (f.req != f.rep && (f.ring.empty() || !R.frames_first)) to([](Follower& n) { n.pc = 4; });
        break;
    case 1: to([](Follower& n) { n.posted_held = n.held; n.pc = 2; }); break;
    case 2: to([](Follower& n) { n.posted_seq = (int)n.seen.applied; n.pc = 3; }); break;
    case 3:
        /* The strictest reading of a collective: its issue may wait for the leader's share. */
        if (s.issued >= f.pass) to([](Follower& n) { n.issued = n.pass; n.pc = 0; });
        break;
    case 4:
        if (s.issued >= f.issued)
            to([](Follower& n) {
                n.offer = n.req_tokens;
                n.held = std::min(n.held, n.offer);
                if (n.seen.newer((uint64_t)n.req_seq)) n.seen.applied = (uint64_t)n.req_seq;
                n.pc = 5;
            });
        break;
    case 5: to([](Follower& n) { n.posted_held = n.held; n.pc = 6; }); break;
    case 6: to([](Follower& n) { n.posted_seq = (int)n.seen.applied; n.pc = 7; }); break;
    case 7: to([](Follower& n) { n.rep = n.req; n.pc = 0; }); break;
    }
    /* Its slab fills up to the offer and drains above it, at its own pace, posted or not. */
    if (f.pc == 0 || f.pc == 3) {
        if (f.held < f.offer) to([](Follower& n) { ++n.held; });
        if (f.held > f.offer) to([](Follower& n) { --n.held; });
    }
}

Found walk(int followers, int max_ops, const Rules& R) {
    Found out;
    State first;
    first.fs.resize((size_t)followers);
    std::set<std::string> seen = { key(first) };
    std::deque<State> todo = { first };
    std::vector<State> next;
    while (!todo.empty()) {
        const State s = std::move(todo.front());
        todo.pop_front();
        for (const Follower& f : s.fs) out.overlap |= f.held > s.mark;
        out.take_backs += s.pc == kBackWait;
        next.clear();
        leader(s, R, max_ops, &next);
        for (size_t i = 0; i < s.fs.size(); ++i) follower(s, i, R, &next);
        const bool done = s.pc == kPlan && s.ops == max_ops &&
                          std::all_of(s.fs.begin(), s.fs.end(), [](const Follower& f) {
                              return f.pc == 0 && f.ring.empty() && f.req == f.rep;
                          });
        out.stuck |= next.empty() && !done;
        for (State& n : next)
            if (seen.insert(key(n)).second) todo.push_back(std::move(n));
    }
    out.states = seen.size();
    return out;
}

}  /* namespace */

TEST(no_order_hands_out_a_held_block_or_waits_for_ever) {
    for (const auto& [followers, ops] : std::vector<std::pair<int, int>>{ { 1, 6 }, { 2, 3 } }) {
        const Found r = walk(followers, ops, {});
        fprintf(stderr, "    %d follower(s), %d operations: %zu states\n", followers, ops, r.states);
        CHECK(!r.overlap);
        CHECK(!r.stuck);
        CHECK(r.take_backs > 0);
        CHECK(r.states > 1000);
    }
}

/* The one thing that could make the leader wait on a card that waits for the leader. */
TEST(asking_before_the_leaders_share_is_issued_waits_for_ever) {
    Rules r;
    r.ask_after_issue = false;
    CHECK(walk(1, 5, r).stuck);
}

TEST(trusting_an_old_figure_hands_out_a_held_block) {
    Rules r;
    r.number_checked = false;
    CHECK(walk(1, 5, r).overlap);
}

/* Either of these two alone is enough; without both, a record written before a take-back gives the
 * slab back what was just taken. */
TEST(an_old_offer_after_a_take_back_hands_out_a_held_block) {
    Rules r;
    r.never_older = false;
    CHECK(!walk(1, 5, r).overlap);
    r.frames_first = false;
    CHECK(walk(1, 6, r).overlap);
    r.never_older = true;
    CHECK(!walk(1, 5, r).overlap);
}

/* The wait for the other cards is 60 seconds in all, not for each, and never turns into no limit. */
TEST(the_cards_share_one_minute_to_give_blocks_back) {
    constexpr uint64_t second = 1000000000ull;
    CHECK_EQ(kTakeBackWaitMs, 60000u);
    CHECK_EQ(take_back_left(0), 60000u);
    CHECK_EQ(take_back_left(59 * second), 1000u);
    CHECK_EQ(take_back_left(60 * second), 1u);
    CHECK_EQ(take_back_left(3600 * second), 1u);
}

RAD_TEST_MAIN()
