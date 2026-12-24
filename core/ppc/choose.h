/* choose.h -- which shape `process-per-card: auto` takes: one process, or one process per card.
 *
 * Brilliance. One process per card exists to give Windows more pinned memory, so pinned memory alone
 * decides: one process when it can pin what the model asks for, else one process per card. No model is
 * named here, and no file is read, no card touched: the caller gives the figures. `true` and `false`
 * (the profile, serve.ps1 -Ppc, BRILLIANCE_PPC) never come here.
 *
 * Most starts are settled by the settings alone. Some of those rest on an allowance for a setting that
 * does not say how much it pins (Choice::assumed); the start itself has the exact figure before it pins
 * anything, and holds it to the same room (OneCheck, auto.h). When the settings come to more than the room,
 * choose() answers Shape::Plan and the caller asks again with a one-process plan's figures (PlanFigures,
 * advise.h). */
#pragma once
#include <cstdint>
#include <string>

namespace rad {
namespace ppc {

enum class Shape { One, Split, Plan };   /* Plan: the settings do not settle it */

struct ChooseIn {
    /* the machine */
    int     cards = 1;             /* the model's tp */
    int     visible = 0;           /* the cards one process would see: Windows divides the budget by these */
    int64_t one_cap = -1;          /* what that process may pin (one_process_cap); -1 unknown */
    int64_t split_room = -1;       /* what a job of `cards` processes may pin in all; -1 unknown */
    int64_t ram_total = -1;
    /* the settings, over all ranks */
    int         models = 1;        /* the models they are of, loaded at once */
    int64_t     pool = 0;          /* host-pool-mib, and handoff-pool-mib */
    int64_t     prefix_tier = 0;   /* prefix-cache-mib */
    int64_t     snapshots = 0;     /* checkpoint slots pinned in host memory: a count, 0 none, -1 auto */
    int64_t     allowance = 0;     /* for tables in host memory whose size the settings do not say */
    std::string assumed;           /* the setting `allowance` is for, or empty */
    std::string unsized;           /* a setting that can pin more than any allowance, or empty */
    /* the plan, once one was made */
    bool        planned = false;
    bool        plan_ok = false;   /* it wrote its figures (a plan that was refused has them too) */
    int64_t     plan_pins = 0;     /* its pools and every KV pin still to come, snapshots as wanted */
    std::string plan_why;          /* why there are no figures */
};

struct Choice {
    Shape       shape = Shape::One;
    int64_t     pins = -1;         /* what the model would pin in one process; -1 not known */
    int64_t     room = -1;         /* what one process may pin for it: one_cap less the loader's staging */
    bool        at_most = false;   /* `pins` is a bound from the settings, not a plan's figure */
    bool        assumed = false;   /* ... and part of it is an allowance: the start has the exact figure */
    std::string why;
};
Choice choose(const ChooseIn& in);

/* The most a job of `cards` rank processes may pin in all: each process's own cap for the one card it
 * sees, the job pin limit and the RAM above the floor. A negative figure is unknown and bounds
 * nothing; -1 when none is known. */
int64_t split_room(int cards, int64_t card_cap, int64_t job_limit, int64_t ram_room);

/* The line the start prints and /server_info and the advisor repeat, without its prefix:
 * "auto chose one process: it would pin 18.00 GiB of the 21.92 GiB one process may pin for 4 cards". */
std::string choice_text(const ChooseIn& in, const Choice& c);
const char* shape_name(Shape s);   /* "one-process", "process-per-card", "undecided" */

}  /* namespace ppc */
}  /* namespace rad */
