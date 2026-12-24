/* choose.cpp -- choosing one process or one per card from the pins (choose.h). Brilliance. */
#include "ppc/choose.h"
#include "ppc/ctl.h"
#include "ppc/job.h"

#include <algorithm>

namespace rad {
namespace ppc {

int64_t split_room(int cards, int64_t card_cap, int64_t job_limit, int64_t ram_room) {
    int64_t room = card_cap >= 0 ? card_cap * std::max(cards, 1) : -1;
    for (const int64_t bound : { job_limit, ram_room })
        if (bound >= 0) room = room < 0 ? bound : std::min(room, bound);
    return room;
}

Choice choose(const ChooseIn& in) {
    Choice c;
#if !defined(_WIN32)
    c.why = "one process per card is for Windows";
    return c;
#endif
    if (in.cards < 2) {
        c.why = in.cards < 1 ? "no card" : "the model runs on one card";
        return c;
    }
    if (in.cards > kMaxRanks) {
        c.why = "one process per card serves up to " + std::to_string(kMaxRanks) + " cards, and the model runs on " +
                std::to_string(in.cards);
        return c;
    }
    if (in.one_cap < 0) {
        c.why = "the cards' shared-memory budget could not be read";
        return c;
    }
    /* The loader's staging is pinned beside the pools, and the planner keeps this much for it. */
    const int64_t staging = hb::Policy{}.staging_reserve;
    c.room = std::max<int64_t>(in.one_cap - staging, 0);
    /* Over the cap the split helps only by the room it adds. Without any, one process gives the refusal,
     * or places less in host memory, as it does today. */
    const auto over = [&] {
        c.shape = Shape::Split;
        if (in.split_room >= 0 && in.split_room <= in.one_cap) {
            c.shape = Shape::One;
            c.why = "one process per card may pin no more here (" + gib_text(in.split_room) + ")";
        }
        return c;
    };
    const int64_t stated = in.pool + in.prefix_tier;
    if (stated > c.room) {
        c.pins = stated;
        return over();
    }
    if (in.planned) {
        if (!in.plan_ok) {
            c.why = "its plan gave no figures: " + in.plan_why;
            return c;
        }
        c.pins = std::max(in.plan_pins, stated);
        return c.pins > c.room ? over() : c;
    }
    /* Without a plan: only when the most the settings can come to fits. Automatic snapshots take at most
     * an eighth of the RAM a model (Engine::size_checkpoint_store). A given count has no size before the
     * model is read, and gets the same allowance; more than that is what the start's own check is for. One
     * more GiB each stands for the step staging and what the host sites pin. */
    if (!in.unsized.empty() || (in.snapshots != 0 && in.ram_total <= 0)) {
        c.shape = Shape::Plan;
        c.why = !in.unsized.empty() ? in.unsized + " does not say how much it pins"
                                    : "the size of the checkpoint snapshots is not known yet";
        return c;
    }
    const int64_t most = stated + in.allowance + in.models * ((in.snapshots ? in.ram_total / 8 : 0) + kGiB);
    if (most > c.room) {
        c.shape = Shape::Plan;
        c.why = "the settings can come to " + gib_text(most) + " of pins, over the " + gib_text(c.room) +
                " one process may pin";
        return c;
    }
    c.pins = most;
    c.at_most = true;
    c.assumed = in.snapshots > 0 || in.allowance > 0;
    return c;
}

const char* shape_name(Shape s) {
    switch (s) {
    case Shape::One:   return "one-process";
    case Shape::Split: return "process-per-card";
    case Shape::Plan:  return "undecided";
    }
    return "?";
}

std::string choice_text(const ChooseIn& in, const Choice& c) {
    if (c.shape == Shape::Plan) return "auto decides after a plan: " + c.why;
    std::string s = c.shape == Shape::Split ? "auto chose one process per card" : "auto chose one process";
    if (c.pins >= 0) {
        const int seen = std::max(in.visible, in.cards);
        s += std::string(": ") + (c.shape == Shape::Split || c.pins > c.room ? "one process" : "it") + " would pin " +
             (c.assumed ? "an estimated " : c.at_most ? "at most " : "") + gib_text(c.pins) + " of the " +
             gib_text(c.room) + " one process may pin for " + std::to_string(seen) + " cards";
        if (!c.why.empty()) s += ", and " + c.why;
    } else if (!c.why.empty()) {
        s += ": " + c.why;
    }
    return s;
}

}  /* namespace ppc */
}  /* namespace rad */
