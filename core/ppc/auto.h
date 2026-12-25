/* auto.h -- `process-per-card: auto`, the default, at a server's start.
 *
 * Brilliance. choose.h has the rule; here are its figures: what the file's settings pin, what this machine
 * lets one process and a job pin, and, where the settings do not say enough, one plan of the model in a
 * process of its own. It runs in the first process, before HIP, and what it decides is handed on as
 * BRILLIANCE_PPC, so nothing after it knows the word `auto`. No model is named. */
#pragma once
#include "ppc/choose.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace rad {
struct Config;
namespace ppc {
struct PlanFigures;

/* The machine and the operator's limits, read once. The strings are environment values, or null. */
struct StartFacts {
    int         visible = 0;            /* the cards one process would see */
    int64_t     budget = -1;            /* the smallest discrete card's shared-memory budget */
    int64_t     ram_total = -1, ram_avail = -1;
    const char* pin_limit = nullptr;    /* BRILLIANCE_PIN_LIMIT_GIB: a process's */
    const char* job_limit = nullptr;    /* BRILLIANCE_PPC_PIN_LIMIT_GIB */
    const char* floor = nullptr;        /* BRILLIANCE_PPC_RAM_FLOOR_GIB */
    const char* sections = nullptr;     /* BRILLIANCE_MAILBOX_SECTIONS */
    bool        host = false;           /* the CPU backend: only `pin_limit` bounds a pin there */
};
StartFacts start_facts();
/* How many cards a HIP_VISIBLE_DEVICES value (may be null) leaves of `cards`. */
int visible_cards(const char* mask, int cards);

/* Plans the file's one model in one process and gives its figures; false with `why` when it has none. */
using PlanFn = std::function<bool(PlanFigures* out, std::string* why)>;

struct StartChoice {
    ChooseIn in;
    Choice   choice;
    int64_t  kept_unix_s = 0;   /* the figures came from a plan an earlier start made, then (Unix seconds) */
    /* What the model's start in one process holds its exact pins to before it pins anything (OneCheck);
     * -1: nothing to hold them to, or one process per card would not help. */
    int64_t  check_room = -1;
    std::string text() const;
};

/* The one-process start that `auto` chose, checked by the engine itself. The first model's plan has the
 * exact figure before any pool is made, so a choice that rested on an allowance, or on a kept plan that no
 * longer holds, never pins: past `room` the start stops there and main goes on with one process per card in
 * the same launch. */
struct OneCheck {
    std::atomic<int64_t> room{ -1 };                 /* main sets it; the first start takes it */
    std::atomic<int64_t> pins{ -1 }, kv{ 0 }, spare{ 0 };   /* what that start found, set only past the room */
    bool over() const { return pins.load() >= 0; }
    /* The engine's question, once: false when these pins are over the room. */
    bool holds(int64_t pool_pins, int64_t kv_pins, int64_t spare_pins);
};
inline OneCheck one_check;
/* `models`: fleet::job_configs. What counts is every single model, and together the ones that load before
 * the listener opens: models loaded on demand can make room for each other, as they do today. A file that
 * one process per card would refuse stays in one process. An empty `plan` leaves Shape::Plan standing;
 * several models are never planned, and what their settings leave open is one process, as before.
 * `kept` gives the figures of an earlier start's plan, when there are any; it is asked first. A choice that
 * rests on an allowance needs no plan when the model loads at the start, which has the exact figure. */
StartChoice choose_start(const std::vector<Config>& models, const StartFacts& facts, const PlanFn& plan,
                         const PlanFn& kept = {});
/* Windows environment variable names are case-insensitive, values are not. Fold the name (ASCII
 * only) for filters, exclusions, sorting and hashing, while hashing the value verbatim. */
inline void fold_env_name(std::string& entry) {
    for (char& c : entry) {
        if (c == '=') break;
        if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
    }
}
/* Folded names of the environment variables that differ between ranks, bucketed by name. */
struct ConfigParts {
    static constexpr int kEnvParts = 64;
    uint64_t model = 0, sizes = 0, settings = 0, env[kEnvParts] = {};
    bool operator==(const ConfigParts&) const = default;
};
ConfigParts ppc_config_parts(const Config& c, std::vector<std::string>* names);

/* What a plan's figures depend on, as one number: the file's text (its api-key line left out), the
 * variables that change a server (`env`: NAME=VALUE; the listener's and this choice's own left out), and
 * `facts`, whatever else the caller knows them to depend on. */
uint64_t plan_key(const std::string& yaml, std::vector<std::string> env, const std::vector<uint64_t>& facts);
/* The same rule with one process's exact figures in hand: a plan's (serve.ps1 -Advise), or a start's. */
StartChoice choose_planned(const Config& model, const StartFacts& facts, const PlanFigures& one);
/* What the advisor prints for it: the choice where the profile leaves the shape to `auto`, else the shape the
 * profile sets, and what `auto` would choose. */
std::string advised_text(const Config& model, const StartChoice& c);

}  /* namespace ppc */
}  /* namespace rad */
