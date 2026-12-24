/* stats.h -- figures a follower process shows the leader: its card, and its rank's counters.
 *
 * In one process the server reads every card and every rank itself: /server_info, the dashboard, the
 * live view and the fleet's room for a load. Under one process per card each process sees one card.
 * So the leader ASKS and the others answer in their row's stat block (ctl.h, RankStatus::stat):
 *
 *   the JOB's control section      a process's card (CardRow), answered as long as the server lives
 *   a SESSION's control section    a model's rank (the engine's counters), while the model serves
 *
 * Nothing is posted unasked and nothing crosses the step records, so a job nobody looks at pays only a
 * thread that sleeps. A reader waits a bounded time for a fresh answer and otherwise uses the last one.
 *
 * The block: stat[0] and stat[1] of the leader's own row are the ask counters (plain, and with the
 * costlier part); the same words of a follower's row say what it has answered. The figures follow from
 * stat[2], under stats_seq as a sequence lock (odd while they change). */
#pragma once
#include "ppc/ctl.h"

#include <cstdint>
#include <functional>
#include <string>
#include <thread>

namespace rad {
namespace ppc {

constexpr int kStatFigures = kStatCount - 2;

/* A follower's side: a thread that answers the leader's asks on `ctl` until stop(). `fill` writes up to
 * kStatFigures values; `full` asks for the costlier part too. */
class StatPoster {
public:
    using Fill = std::function<void(int64_t* v, bool full)>;
    ~StatPoster() { stop(); }
    void start(Ctl* ctl, Fill fill);
    void stop();

private:
    std::thread       thread_;
    std::atomic<bool> quit_{ false };
};

/* The leader's side: one ask for every row, then each row's figures. */
uint64_t stat_ask(Ctl& ctl, bool full);
/* Row r's figures, fresh for ask `n` or, past `wait_ms`, the last it gave; false when it gave none.
 * `fresh` says which of the two they are. */
bool stat_read(Ctl& ctl, int r, uint64_t n, bool full, int64_t* v, int count, uint32_t wait_ms,
               bool* fresh = nullptr);

/* One process's card. Negative: not known. */
struct CardRow {
    int64_t     card = -1;                    /* as the configuration numbers it */
    int64_t     vram = 0, free = 0, used = -1;
    int64_t     queues = 0, queues_idle = 0;
    bool        integrated = false;
    double      busy = -1, power_w = -1, temp_c = -1;   /* the costlier part */
    std::string name, arch, bdf;
};
void card_pack(const CardRow& c, int64_t* v);          /* kCardFigures values */
void card_unpack(const int64_t* v, CardRow* out);
constexpr int kCardFigures = 24;

}  /* namespace ppc */
}  /* namespace rad */
