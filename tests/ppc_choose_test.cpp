/* ppc_choose_test.cpp -- what `process-per-card: auto` chooses (core/ppc/choose.h).
 *
 * Brilliance. The rule alone, with figures from no-load plans and settled runs of 2026-12-22 on a
 * machine whose shared-memory budget is 99.67 GiB: one process may pin 22.92 GiB at four cards and
 * 47.83 at two. choose_start is held to the same with a configuration file's text and a stand-in for the
 * plan. The last test holds every shipped profile for two or more cards to the shape its table says. No card,
 * no server, no model. */
#include "rad_test.h"
#include "fleet/config.h"
#include "ppc/advise.h"
#include "ppc/auto.h"
#include "ppc/choose.h"
#include "ppc/ctl.h"
#include "ppc/job.h"
#include "rad_core.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace rad::ppc;
namespace fs = std::filesystem;

#if defined(_WIN32)

namespace {

int64_t gib(double g) { return (int64_t)(g * (double)kGiB); }
bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

/* A model on `cards` cards with a pool and no snapshots, on that machine. */
ChooseIn on(int cards, double pool) {
    ChooseIn in;
    in.cards = in.visible = cards;
    in.one_cap = gib(99.67 / cards - 2);
    in.split_room = split_room(cards, gib(97.67), -1, gib(114));
    in.ram_total = gib(124);
    in.pool = gib(pool);
    return in;
}

ChooseIn plan_of(ChooseIn in, double pins) {
    in.planned = in.plan_ok = true;
    in.plan_pins = gib(pins);
    return in;
}

}  // namespace

TEST(choose_the_settings_alone) {
    /* A pool past the cap: the split, and no plan. */
    Choice c = choose(on(4, 36));
    CHECK(c.shape == Shape::Split);
    CHECK_EQ(c.pins, gib(36));
    /* Both sides of the room, 21.92 GiB: the pool itself, then the pool and the GiB for what is unstated. */
    ChooseIn in = on(4, 0);
    const int64_t room = in.one_cap - kGiB;
    in.pool = room;
    CHECK(choose(in).shape == Shape::Plan);
    in.pool = room + 1;
    CHECK(choose(in).shape == Shape::Split);
    in.pool = room - kGiB;
    CHECK(choose(in).shape == Shape::One);
    in.pool = room - kGiB + 1;
    CHECK(choose(in).shape == Shape::Plan);
    /* The host prefix tier counts with the pool. */
    in = on(4, 20);
    in.prefix_tier = gib(2);
    CHECK(choose(in).shape == Shape::Split);
    /* The same pool on two cards is one process: the budget is divided by the cards. */
    CHECK(choose(on(2, 36)).shape == Shape::One);
}

/* Snapshots are pinned too, and one process short of room would keep fewer without a refusal. */
TEST(choose_counts_the_snapshots) {
    ChooseIn in = on(4, 0);
    in.snapshots = -1;                      /* automatic: at most an eighth of the RAM, 15.5 GiB */
    Choice c = choose(in);
    CHECK(c.shape == Shape::One);
    CHECK(c.at_most);
    CHECK(!c.assumed);
    CHECK_EQ(c.pins, gib(124) / 8 + kGiB);
    in.pool = gib(6);
    CHECK(choose(in).shape == Shape::Plan);
    /* The plan decides: 18 GiB of pool and 3.81 of snapshots fit, 4.5 do not. */
    in.pool = gib(18);
    CHECK(choose(plan_of(in, 21.81)).shape == Shape::One);
    CHECK(choose(plan_of(in, 22.5)).shape == Shape::Split);
    /* A given count has no size until the model is read: it gets the automatic ceiling, as an estimate. */
    in = on(4, 0);
    in.snapshots = 4;
    c = choose(in);
    CHECK(c.shape == Shape::One);
    CHECK(c.assumed);
    CHECK_EQ(c.pins, gib(124) / 8 + kGiB);
    CHECK(has(choice_text(in, c), "it would pin an estimated 16.50 GiB of the 21.92 GiB"));
    in.pool = gib(6);
    CHECK(choose(in).shape == Shape::Plan);
    CHECK(!choose(plan_of(in, 10)).assumed);
    /* A table whose size only the file says gets an allowance. */
    in = on(4, 16);
    in.allowance = gib(4);
    c = choose(in);
    CHECK(c.shape == Shape::One);
    CHECK(c.assumed);
    CHECK_EQ(c.pins, gib(21));
    in.pool = gib(17);
    CHECK(choose(in).shape == Shape::Plan);
    /* An unknown RAM bounds nothing. */
    in = on(4, 0);
    in.snapshots = -1;
    in.ram_total = -1;
    CHECK(choose(in).shape == Shape::Plan);
    in = on(4, 0);
    in.unsized = "draft-expert-placement: host";
    c = choose(in);
    CHECK(c.shape == Shape::Plan);
    CHECK(has(choice_text(in, c), "auto decides after a plan: draft-expert-placement: host does not say"));
}

TEST(choose_by_the_plan) {
    ChooseIn in = on(4, 18);
    in.snapshots = -1;
    const int64_t room = in.one_cap - kGiB;
    in = plan_of(in, 0);
    in.plan_pins = room;
    CHECK(choose(in).shape == Shape::One);
    in.plan_pins = room + 1;
    CHECK(choose(in).shape == Shape::Split);
    /* A plan never lowers what the settings state. */
    in.plan_pins = 0;
    CHECK_EQ(choose(in).pins, gib(18));
    /* No figures: one process, which plans again and refuses by its own check when it does not fit. */
    in.plan_ok = false;
    in.plan_why = "the plan did not answer in 60 s";
    const Choice c = choose(in);
    CHECK(c.shape == Shape::One);
    CHECK(has(choice_text(in, c), "auto chose one process: its plan gave no figures: the plan did not answer"));
}

TEST(choose_where_the_split_does_not_apply) {
    ChooseIn in = on(1, 500);
    CHECK(choose(in).shape == Shape::One);
    in.cards = 0;
    CHECK(choose(in).shape == Shape::One);
    in = on(kMaxRanks, 500);
    in.split_room = gib(1000);
    CHECK(choose(in).shape == Shape::Split);
    in.cards = kMaxRanks + 1;
    CHECK(choose(in).shape == Shape::One);
    CHECK(has(choose(in).why, "serves up to"));
    in = on(4, 36);
    in.one_cap = -1;
    CHECK(choose(in).shape == Shape::One);
    /* No more room in the split than in one process: it would only cost RAM. */
    in = on(4, 36);
    in.split_room = in.one_cap;
    Choice c = choose(in);
    CHECK(c.shape == Shape::One);
    CHECK(has(choice_text(in, c), "may pin no more here"));
    in.split_room = in.one_cap + 1;
    CHECK(choose(in).shape == Shape::Split);
    in.split_room = -1;                     /* unknown is not none */
    CHECK(choose(in).shape == Shape::Split);
}

TEST(choose_split_room) {
    CHECK_EQ(split_room(4, gib(10), -1, -1), gib(40));
    CHECK_EQ(split_room(4, gib(10), gib(30), gib(35)), gib(30));
    CHECK_EQ(split_room(4, gib(10), gib(30), gib(25)), gib(25));
    CHECK_EQ(split_room(4, -1, -1, gib(25)), gib(25));
    CHECK_EQ(split_room(4, -1, -1, -1), (int64_t)-1);
    CHECK_EQ(split_room(4, gib(10), 0, -1), (int64_t)0);
}

TEST(choose_says_both_figures) {
    ChooseIn in = plan_of(on(4, 18), 20.0);
    CHECK_EQ(choice_text(in, choose(in)),
             std::string("auto chose one process: it would pin 20.00 GiB of the 21.92 GiB one process may pin for 4 cards"));
    in = on(4, 36);
    CHECK_EQ(choice_text(in, choose(in)),
             std::string("auto chose one process per card: one process would pin 36.00 GiB of the 21.92 GiB one "
                         "process may pin for 4 cards"));
    CHECK_EQ(std::string(shape_name(Shape::One)), std::string("one-process"));
    CHECK_EQ(std::string(shape_name(Shape::Split)), std::string("process-per-card"));
}

namespace {

StartFacts machine(int visible = 4) {
    StartFacts f;
    f.visible = visible;
    f.budget = gib(99.67);
    f.ram_total = gib(124);
    f.ram_avail = gib(114);
    return f;
}

std::vector<rad::Config> models(const std::string& yaml) {
    rad::fleet::FleetConfig fc;
    if (rad::fleet::parse(yaml, "auto.yaml", &fc) != RAD_OK) return {};
    return rad::fleet::job_configs(fc);
}

std::string model(const char* name, int tp, double pool_gib, const char* more = "") {
    return std::string("  ") + name + ": {model: /m/" + name + ".rad, tp: " + std::to_string(tp) +
           ", host-pool-mib: " + std::to_string((int64_t)(pool_gib * 1024)) + more + "}\n";
}

/* What an earlier start's plan was kept with. */
PlanFn keeps(int* asked, double pools, double kv) {
    return [=](PlanFigures* f, std::string*) {
        ++*asked;
        f->shape = "one";
        f->pins = gib(pools);
        f->kv_pins = gib(kv);
        f->made_unix_s = 1766480000;   /* 2025-12-23 08:53:20 UTC */
        return true;
    };
}

/* A plan that pins this much, counting how often it was asked. */
PlanFn plans(int* asked, double pools, double kv) {
    return [=](PlanFigures* f, std::string*) {
        ++*asked;
        f->shape = "one";
        f->pins = gib(pools);
        f->kv_pins = gib(kv);
        return true;
    };
}

}  // namespace

TEST(choose_visible_cards) {
    CHECK_EQ(visible_cards(nullptr, 5), 5);
    CHECK_EQ(visible_cards("", 5), 5);
    CHECK_EQ(visible_cards("2", 5), 1);
    CHECK_EQ(visible_cards("0,1, 3", 5), 3);
    CHECK_EQ(visible_cards("0,1,2,3", 2), 2);
    CHECK_EQ(visible_cards("0,1", 0), 2);
}

TEST(choose_start_reads_the_file) {
    int asked = 0;
    /* The pool alone says it: no plan. */
    StartChoice c = choose_start(models("models:\n" + model("a", 4, 36)), machine(), plans(&asked, 0, 0));
    CHECK(c.choice.shape == Shape::Split);
    CHECK_EQ(c.in.pool, gib(36));
    c = choose_start(models("models:\n" + model("a", 2, 4)), machine(2), plans(&asked, 0, 0));
    CHECK(c.choice.shape == Shape::One);
    c = choose_start(models("models:\n" + model("a", 1, 500)), machine(), plans(&asked, 0, 0));
    CHECK(c.choice.shape == Shape::One);
    CHECK_EQ(asked, 0);
    /* One process sees every card the mask leaves it, and its cap is divided by them all. */
    c = choose_start(models("models:\n" + model("a", 2, 36)), machine(4), plans(&asked, 0, 0));
    CHECK(c.choice.shape == Shape::Split);
    CHECK_EQ(asked, 0);
    /* 18 GiB with automatic snapshots: a plan says. */
    const auto m = models("models:\n" + model("a", 4, 18));
    CHECK(choose_start(m, machine(), nullptr).choice.shape == Shape::Plan);
    CHECK(choose_start(m, machine(), plans(&asked, 18, 3.8)).choice.shape == Shape::One);
    CHECK(choose_start(m, machine(), plans(&asked, 18, 4.5)).choice.shape == Shape::Split);
    CHECK_EQ(asked, 2);
    c = choose_start(m, machine(), [](PlanFigures*, std::string* why) { *why = "it broke"; return false; });
    CHECK(c.choice.shape == Shape::One);
    CHECK(has(c.text(), "its plan gave no figures: it broke"));
    /* What the snapshots take is not known: the plan did not say. */
    c = choose_start(m, machine(), [](PlanFigures* f, std::string*) { f->shape = "one"; f->refusal = "no room"; return true; });
    CHECK(c.choice.shape == Shape::One);
    CHECK(has(c.text(), "no room"));
    /* The advisor has the plan already. */
    PlanFigures f;
    int one = 0;
    std::string why;
    (void)plans(&one, 18, 4.5)(&f, &why);
    CHECK(choose_planned(m.front(), machine(), f).choice.shape == Shape::Split);
}

/* What the settings leave to an allowance needs no plan at the start: the start checks it. */
TEST(choose_start_estimates_and_leaves_the_check_to_the_start) {
    int asked = 0;
    const int64_t room = on(4, 0).one_cap - kGiB;
    auto start = [&](const char* more, const PlanFn& kept = {}) {
        return choose_start(models("models:\n" + model("a", 4, 0, more)), machine(), plans(&asked, 0, 0), kept);
    };
    for (const char* more : { ", checkpoint-slots: 8", ", checkpoint-slots: 0, vision-tower-placement: ram",
                              ", checkpoint-slots: 0, embedding-placement: ram" }) {
        const StartChoice c = start(more);
        CHECK(c.choice.shape == Shape::One);
        CHECK(c.choice.assumed);
        CHECK_EQ(c.check_room, room);
        CHECK(has(c.text(), "an estimated"));
    }
    CHECK_EQ(asked, 0);
    /* An n-gram table can be larger than any allowance. */
    (void)start(", checkpoint-slots: 0, ngram-placement: ram");
    CHECK_EQ(asked, 1);
    /* A model loaded on demand has no start that could still change the shape: planned. */
    (void)start(", checkpoint-slots: 8, preload: false");
    CHECK_EQ(asked, 2);
    CHECK_EQ(start(", checkpoint-slots: 8, preload: false").check_room, (int64_t)-1);
    /* What an earlier start found comes first, and the text says so. */
    asked = 0;
    int had = 0;
    StartChoice c = start(", checkpoint-slots: 8", keeps(&had, 0, 30));
    CHECK(c.choice.shape == Shape::Split);
    CHECK_EQ(c.check_room, (int64_t)-1);
    CHECK(has(c.text(), "(figures from a kept plan of 2025-12-23T08:53Z)"));
    c = start(", checkpoint-slots: 8", keeps(&had, 0, 3));
    CHECK(c.choice.shape == Shape::One);
    CHECK_EQ(c.check_room, room);   /* the start checks a kept figure too */
    CHECK_EQ(had, 2);
    CHECK_EQ(asked, 0);
    /* Nothing kept: as if there were no such folder. */
    c = start(", checkpoint-slots: 8", [](PlanFigures*, std::string*) { return false; });
    CHECK(c.choice.assumed);
    CHECK_EQ(c.kept_unix_s, (int64_t)0);
    /* No check where the other shape would not help or would not start. */
    StartFacts f = machine();
    f.job_limit = "20";
    CHECK_EQ(choose_start(models("models:\n" + model("a", 4, 0, ", checkpoint-slots: 8")), f, nullptr).check_room,
             (int64_t)-1);
    f = machine();
    f.sections = "0";
    CHECK_EQ(choose_start(models("models:\n" + model("a", 4, 0, ", checkpoint-slots: 8")), f, nullptr).check_room,
             (int64_t)-1);
    /* The exact figures of a start that went past its room give the other shape. */
    PlanFigures exact;
    std::string why;
    (void)plans(&asked, 0, 30)(&exact, &why);
    c = choose_planned(models("models:\n" + model("a", 4, 0, ", checkpoint-slots: 8")).front(), machine(), exact);
    CHECK(c.choice.shape == Shape::Split);
    CHECK_EQ(c.choice.pins, gib(30));
    /* What the start pinned only because there was room is no reason to split. */
    exact.pins = gib(19);
    exact.kv_pins = gib(3);
    exact.spare_pins = gib(19);
    c = choose_planned(models("models:\n" + model("a", 4, 0, ", checkpoint-slots: 8")).front(), machine(), exact);
    CHECK(c.choice.shape == Shape::One);
}

TEST(choose_the_starts_own_check) {
    OneCheck k;
    CHECK(k.holds(gib(500), 0, 0));   /* no room set: not a start that auto chose */
    k.room = gib(20);
    CHECK(k.holds(gib(17), gib(3), 0));
    CHECK(!k.over());
    CHECK(k.holds(gib(500), 0, 0));   /* one start only */
    k.room = gib(20);
    CHECK(k.holds(gib(30), gib(3), gib(13)));
    k.room = gib(20);
    CHECK(k.holds(gib(500), -1, 0));   /* unknown is not over */
    k.room = gib(20);
    CHECK(!k.holds(gib(17), gib(3) + 1, 0));
    CHECK(k.over());
    CHECK_EQ(k.pins.load(), gib(17));
    CHECK_EQ(k.kv.load(), gib(3) + 1);
}

/* A kept plan is another start's only when nothing its figures depend on differs. */
TEST(choose_plan_key) {
    const std::string yaml = "server:\n  api-key: one\nmodels:\n  a: {model: /m/a.rad, tp: 4}\n";
    const std::vector<std::string> env = { "PATH=x", "BRILLIANCE_MODEL_DRAFT=a=off", "HIP_VISIBLE_DEVICES=0,1" };
    const uint64_t key = plan_key(yaml, env, { 1, 2 });
    CHECK(plan_key(yaml, { env[2], env[1], "PATH=y" }, { 1, 2 }) == key);
    CHECK(plan_key("server:\n  api-key: two\nmodels:\n  a: {model: /m/a.rad, tp: 4}\n", env, { 1, 2 }) == key);
    std::vector<std::string> more = env;
    for (const char* e : { "BRILLIANCE_SERVER_PORT=8001", "BRILLIANCE_SERVER_API_KEY=k", "BRILLIANCE_PPC=0",
                           "BRILLIANCE_PPC_LOG=C:/l" }) more.push_back(e);
    CHECK(plan_key(yaml, more, { 1, 2 }) == key);
    CHECK(plan_key(yaml, env, { 1, 3 }) != key);
    CHECK(plan_key(yaml, { env[1], "HIP_VISIBLE_DEVICES=0,2" }, { 1, 2 }) != key);
    more = env;
    more.push_back("BRILLIANCE_PIN_LIMIT_GIB=2");
    CHECK(plan_key(yaml, more, { 1, 2 }) != key);
    CHECK(plan_key("server:\n  api-key: one\nmodels:\n  a: {model: /m/a.rad, tp: 2}\n", env, { 1, 2 }) != key);
    /* Windows environment names are case-insensitive; values are not, and key material stays out. */
    const std::vector<std::string> cased = { "PATH=x", "brilliance_model_draft=a=off",
                                             "hip_visible_devices=0,1" };
    CHECK(plan_key(yaml, cased, { 1, 2 }) == key);
    std::vector<std::string> keyed = cased;
    for (const char* e : { "Brilliance_Server_Api_Key=s", "brilliance_server_host=127.0.0.1",
                           "BRILLIANCE_SERVER_PORT=8001", "brilliance_ppc=0",
                           "Brilliance_Plan_Figures=C:/f" }) keyed.push_back(e);
    CHECK(plan_key(yaml, keyed, { 1, 2 }) == key);
    CHECK(plan_key(yaml, { "Brilliance_Pin_Limit_Gib=2" }, { 1, 2 }) ==
          plan_key(yaml, { "brilliance_pin_limit_gib=2" }, { 1, 2 }));
    CHECK(plan_key(yaml, { "brilliance_model_draft=A=off", "HIP_VISIBLE_DEVICES=0,1" }, { 1, 2 }) != key);
}

TEST(choose_config_parts_fold_windows_env_names) {
    struct VarGuard {
        std::string name;
        std::string value;
        bool had = false;
        VarGuard(const char* n, const char* v) : name(n) {
            char buf[32768];
            const DWORD len = GetEnvironmentVariableA(n, buf, (DWORD)sizeof buf);
            if (len && len < sizeof buf) { value = buf; had = true; }
            SetEnvironmentVariableA(n, v);
        }
        ~VarGuard() { SetEnvironmentVariableA(name.c_str(), had ? value.c_str() : nullptr); }
    };
    rad::Config c{};
    c.model = "/m/a.rad";
    auto parts = [&](std::vector<std::string>* names = nullptr) {
        std::vector<std::string> local;
        return ppc_config_parts(c, names ? names : &local);
    };
    VarGuard g("RADIANCE_PPC_CASE_PROBE", "one");
    std::vector<std::string> upper;
    const ConfigParts base = parts(&upper);
    /* Force a lower-case spelling into the environment block: it is the same variable on Windows,
     * so the agreed parts and the reported name must not change. */
    SetEnvironmentVariableA("RADIANCE_PPC_CASE_PROBE", nullptr);
    {
        VarGuard lower_case("radiance_ppc_case_probe", "one");
        std::vector<std::string> lower;
        CHECK(parts(&lower) == base);
        CHECK(lower == upper);
        /* Values stay case-sensitive. */
        SetEnvironmentVariableA("radiance_ppc_case_probe", "ONE");
        CHECK(!(parts() == base));
    }
    /* A lower-case prefix is ours too, and rank-specific exclusions are case-insensitive. */
    VarGuard low("r4d_ppc_case_probe", "a");
    const ConfigParts with_low = parts();
    CHECK(!(with_low == base));
    VarGuard rank("brilliance_ppc_rank", "1"), vmm("brilliance_vmm", "0"),
           log("brilliance_ppc_log", "C:/l"), stop("brilliance_stop_log", "C:/s");
    VarGuard key("Brilliance_Server_Api_Key", "test-value");
    CHECK(parts() == with_low);
}

TEST(choose_start_keeps_a_file_the_split_refuses_in_one_process) {
    const auto m = models("models:\n" + model("a", 4, 36));
    StartFacts f = machine();
    f.sections = "0";
    StartChoice c = choose_start(m, f, nullptr);
    CHECK(c.choice.shape == Shape::One);
    CHECK(has(c.text(), "one process per card does not carry this file: "));
    c = choose_start(models("models:\n" + model("a", 4, 36, ", p2p: on")), machine(), nullptr);
    CHECK(c.choice.shape == Shape::One);
    CHECK(has(c.text(), "p2p"));
    /* The job may pin no more than one process: the file's limit, and the operator's. */
    CHECK(choose_start(models("server: {ppc-pin-limit-gib: 20}\nmodels:\n" + model("a", 4, 36)), machine(), nullptr)
              .choice.shape == Shape::One);
    f = machine();
    f.job_limit = "20";
    CHECK(choose_start(m, f, nullptr).choice.shape == Shape::One);
}

TEST(choose_start_with_several_models) {
    int asked = 0;
    const std::string two = "models:\n" + model("a", 4, 12, ", checkpoint-slots: 0, preload: true") +
                            model("b", 4, 12, ", checkpoint-slots: 0, preload: true");
    /* Loaded together they pin 24 GiB, which is over; each alone fits. */
    StartChoice c = choose_start(models(two), machine(), plans(&asked, 0, 0));
    CHECK(c.choice.shape == Shape::Split);
    CHECK_EQ(c.in.models, 2);
    const std::string demand = "models:\n" + model("a", 4, 12, ", checkpoint-slots: 0, preload: false") +
                               model("b", 4, 12, ", checkpoint-slots: 0, preload: false");
    CHECK(choose_start(models(demand), machine(), plans(&asked, 0, 0)).choice.shape == Shape::One);
    /* What the settings leave open is one process, and nothing is planned. */
    c = choose_start(models("models:\n" + model("a", 4, 12) + model("b", 4, 12)), machine(), plans(&asked, 0, 0));
    CHECK(c.choice.shape == Shape::One);
    CHECK(has(c.text(), "several models are not planned ahead"));
    CHECK_EQ(asked, 0);
}

/* The advisor repeats the choice, and says when the profile has made it already. */
TEST(choose_advised_text) {
    PlanFigures f;
    int asked = 0;
    std::string why;
    (void)plans(&asked, 18, 2.41)(&f, &why);
    const auto say = [&](const char* server, double pool) {
        const auto m = models(std::string(server) + "models:\n" + model("a", 4, pool));
        CHECK_EQ(m.size(), (size_t)1);
        return m.empty() ? std::string() : advised_text(m.front(), choose_planned(m.front(), machine(), f));
    };
    const std::string one = "one process: it would pin 20.41 GiB of the 21.92 GiB one process may pin for 4 cards";
    CHECK_EQ(say("", 18), "auto chose " + one);
    CHECK_EQ(say("server: {process-per-card: auto}\n", 18), "auto chose " + one);
    CHECK_EQ(say("server: {process-per-card: true}\n", 18),
             "true (set in the profile, so it decides); auto would choose " + one);
    CHECK_EQ(say("server: {process-per-card: false}\n", 36),
             std::string("false (set in the profile, so it decides); auto would choose one process per card: one "
                         "process would pin 36.00 GiB of the 21.92 GiB one process may pin for 4 cards"));
}

namespace {

struct ShapeRow { std::string shape, by, pins, stated; };

/* A table's rows by profile: tabs between the columns, `#` before a comment. */
void read_shapes(const fs::path& file, std::map<std::string, ShapeRow>* out) {
    std::ifstream in(file, std::ios::binary);
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> col;
        std::istringstream cells(line);
        for (std::string c; std::getline(cells, c, '\t');) col.push_back(c);
        CHECK_EQ(col.size(), (size_t)6);
        if (col.size() != 6) continue;
        CHECK(out->emplace(col[0], ShapeRow{ col[1], col[2], col[3], col[4] }).second);
    }
}

}  // namespace

/* A pool, a tier or a rule that changes must not move a shipped profile to the other shape unseen. The tables
 * (ppc_profile_shapes.tsv: here for the shipped profiles, beside its profiles for a machine's own folder) say
 * the shape and what decides it, on that machine with only the profile's cards visible. */
TEST(choose_every_shipped_profile) {
    const fs::path root = RAD_PPC_SOURCE_ROOT, dir = root / "win" / "profiles";
    std::map<std::string, ShapeRow> rows;
    read_shapes(root / "tests" / "ppc_profile_shapes.tsv", &rows);
    CHECK(!rows.empty());
    for (const fs::directory_entry& e : fs::directory_iterator(dir))
        if (e.is_directory()) read_shapes(e.path() / "ppc_profile_shapes.tsv", &rows);
    for (const fs::directory_entry& e : fs::recursive_directory_iterator(dir)) {
        if (e.path().extension() != ".yaml") continue;
        const std::string name = e.path().lexically_relative(dir).replace_extension().generic_string();
        std::ifstream in(e.path(), std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(in)), {});
        const auto wrong = [&](const std::string& what) {
            radtest::fail(__FILE__, __LINE__, name + ": " + what);
        };
        rad::fleet::FleetConfig fc;
        if (rad::fleet::parse(text, name, &fc, true) != RAD_OK) { wrong("does not parse"); continue; }
        const std::vector<rad::Config> m = rad::fleet::job_configs(fc);
        int cards = 1;
        for (const rad::Config& c : m) cards = std::max(cards, c.tp);
        const auto at = rows.find(name);
        if (cards < 2) {
            if (at != rows.end()) wrong("runs on one card and has a row");
            continue;
        }
        if (at == rows.end()) { wrong("has no row"); continue; }
        const ShapeRow row = at->second;
        rows.erase(at);
        if (!m.front().ppc_auto) {
            const char* shape = m.front().process_per_card ? "split" : "one";
            if (row.by != "profile" || row.shape != shape) wrong(std::string("the profile itself says ") + shape);
            continue;
        }
        int asked = 0;
        const StartChoice c = choose_start(m, machine(cards), [&](PlanFigures* f, std::string* why) {
            ++asked;
            if (row.by != "plan") { *why = "the row has no plan"; return false; }
            f->shape = "one";
            f->pins = gib(std::atof(row.pins.c_str()));
            f->kv_pins = 0;
            return true;
        });
        const char* by = asked ? "plan" : has(c.choice.why, "does not carry this file") ? "file" : "settings";
        const char* shape = c.choice.shape == Shape::Split ? "split" : "one";
        if (row.by != by || row.shape != shape) wrong(std::string(shape) + " by " + by + ": " + c.text());
        /* The plan's figure is for the pools and the tier it was made with. */
        const double stated = (double)(c.in.pool + c.in.prefix_tier) / (double)kGiB;
        if (asked && std::abs(stated - std::atof(row.stated.c_str())) > 0.001)
            wrong("its pools and tier come to " + gib_text(c.in.pool + c.in.prefix_tier) +
                  " now: plan it again (serve.ps1 <profile> -Advise) and renew the row");
    }
    for (const auto& [name, row] : rows) radtest::fail(__FILE__, __LINE__, name + ": a row without a profile");
}

/* The CPU backend pins against no budget: only the operator's limit bounds one process. */
TEST(choose_start_on_the_cpu) {
    StartFacts f = machine();
    f.host = true;
    const auto m = models("models:\n" + model("a", 2, 1.5));
    CHECK(choose_start(m, f, nullptr).choice.shape == Shape::One);
    f.pin_limit = "2";
    CHECK(choose_start(m, f, nullptr).choice.shape == Shape::Split);
}

#else

TEST(choose_is_one_process_elsewhere) {
    ChooseIn in;
    in.cards = 4;
    in.one_cap = 0;
    in.pool = 1;
    CHECK(choose(in).shape == Shape::One);
}

#endif

RAD_TEST_MAIN()
