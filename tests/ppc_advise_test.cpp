/* ppc_advise_test.cpp -- the process-per-card advisor's profile half (core/ppc/advise.h), stage
 * ppc6: the plan-only figures round-trip as JSON, and the verdict for the shapes the shipped profiles
 * take: ERNIE-5.5-Flash in one process (experts in the RAM store) and as a PPC job (every off-card
 * expert pinned), a model that fits one process, a profile PPC refuses as written, and a PPC plan
 * past the job limit. Pure arithmetic over figures; no device, no Win32. */
#include "rad_test.h"
#include "ppc/advise.h"
#include "ppc/job.h"
#include "util/json.h"

#include <string>
#include <vector>

using namespace rad::ppc;
using rad::Json;

namespace {
constexpr int64_t G = kGiB;
constexpr int64_t M = kMiB;

RankFigures rank(int r, int64_t pool_budget, int64_t vram, int64_t pool, int64_t ram, int64_t drive = 0) {
    RankFigures x;
    x.rank = r;
    x.planned = true;
    x.pool_budget = pool_budget;
    x.vram = vram;
    x.pool = pool;
    x.ram = ram;
    x.drive = drive;
    return x;
}

/* ERNIE-5.5-Flash hot-first in one process on the test machine (its server log, 2026-11-30):
 * 4.5 GiB of pool a rank, 3.22 GiB of experts in it, about 11.5 GiB in the RAM store. */
PlanFigures ernie_one() {
    PlanFigures f;
    f.shape = "one";
    f.world = 4;
    f.admitted = true;
    f.proc_cap = (int64_t)(21.92 * G);
    f.pins = 18 * G;
    f.prefix_tier = 2 * G;
    f.ram_store = 48 * G;
    for (int r = 0; r < 4; ++r)
        f.ranks.push_back(rank(r, (int64_t)(4.5 * G), (int64_t)(18.72 * G), (int64_t)(3.22 * G),
                               r == 1 ? (int64_t)(11.55 * G) : (int64_t)(11.52 * G)));
    return f;
}

/* The PPC profile's four rank processes: 16 GiB a rank, every off-card expert pinned. */
std::vector<PlanFigures> ernie_ppc(int64_t pool_rank, int64_t unpinned_rank, bool job_ok) {
    std::vector<PlanFigures> v;
    for (int r = 0; r < 4; ++r) {
        PlanFigures f;
        f.shape = "ppc";
        f.world = 4;
        f.admitted = job_ok;
        f.refusal = job_ok ? "" : "process-per-card: the job does not fit: over the job limit";
        f.proc_cap = (int64_t)(97.67 * G);
        f.pins = pool_rank;
        f.job_known = true;
        f.job_ok = job_ok;
        f.job_pins = 4 * pool_rank;
        f.job_peak = 4 * pool_rank + job_misc(4);
        f.job_left = 100 * G - f.job_peak;
        f.job_limit = 100 * G;
        f.job_why = job_ok ? "" : "over the job limit";
        f.ranks.push_back(rank(r, pool_rank, (int64_t)(19.5 * G), (int64_t)(14.0 * G), unpinned_rank));
        v.push_back(f);
    }
    return v;
}

AdviseIn red(const std::string& profile) {
    AdviseIn in;
    in.profile = profile;
    in.world = 4;
    in.avail = 105 * G;
    in.floor = kDefaultFloor;
    in.one_cap = (int64_t)(22.92 * G);
    in.card_cap = (int64_t)(97.67 * G);
    in.job_limit = 100 * G;
    in.job_limit_source = "ppc-pin-limit-gib";
    return in;
}
}  /* namespace */

TEST(advise_figures_round_trip) {
    PlanFigures f = ernie_one();
    f.refusal = "a \"quoted\" reason\\with a backslash";
    f.ranks[2].mapped = 5 * M;
    f.ranks[3].planned = false;
    PlanFigures g;
    std::string err;
    CHECK(plan_figures_parse(plan_figures_json(f), &g, &err));
    CHECK_EQ(g.shape, std::string("one"));
    CHECK_EQ(g.world, 4);
    CHECK(g.admitted);
    CHECK_EQ(g.refusal, f.refusal);
    CHECK_EQ(g.pins, f.pins);
    CHECK_EQ(g.prefix_tier, f.prefix_tier);
    CHECK_EQ(g.ranks.size(), (size_t)4);
    CHECK_EQ(g.ranks[1].ram, f.ranks[1].ram);
    CHECK_EQ(g.ranks[2].mapped, 5 * M);
    CHECK(!g.ranks[3].planned);
    CHECK_EQ(g.kv_pins, (int64_t)-1);   /* unsaid */
    CHECK(!has(plan_figures_json(f), "kv_pins"));
    f.kv_pins = 3 * G;
    CHECK(plan_figures_parse(plan_figures_json(f), &g, &err));
    CHECK_EQ(g.kv_pins, 3 * G);
    CHECK_EQ(g.spare_pins, (int64_t)0);
    CHECK(!has(plan_figures_json(f), "spare_pins"));
    CHECK(!has(plan_figures_json(f), "made_unix_s"));
    f.spare_pins = G;
    f.made_unix_s = 1766480000;
    CHECK(plan_figures_parse(plan_figures_json(f), &g, &err));
    CHECK_EQ(g.spare_pins, G);
    CHECK_EQ(g.made_unix_s, (int64_t)1766480000);
    CHECK(!plan_figures_parse("{\"x\":1}", &g, &err));
    CHECK(!plan_figures_parse("not json", &g, &err));
    CHECK(!plan_figures_parse("{\"shape\":\"two\",\"ranks\":[]}", &g, &err));
}

/* One process as written, PPC refused by its prefix tier: the advisor sizes the pool from the
 * one-process plan (14.77 GiB off the card at most a rank -> 16 GiB a rank, 65,536 MiB in all). */
TEST(advise_ernie_one_process_profile) {
    AdviseIn in = red("ernie55-4card.yaml");
    in.have_one = true;
    in.one = ernie_one();
    in.ppc_refusals = { "the prefix cache's host tier is not carried yet; set prefix-cache-mib: 0" };
    const AdviseOut o = advise_profile(in);
    CHECK(o.verdict == Verdict::PpcAfterChanges);
    CHECK_EQ(o.suggest_pool_mib, (int64_t)65536);
    CHECK_EQ(o.est_pins, 64 * G);
    CHECK_EQ(o.est_peak, 64 * G + job_misc(4));
    CHECK(has(o.verdict_text, "expert-ram-mib: 0"));
    CHECK(has(o.verdict_text, "prefix-cache-mib: 0"));
    bool saw_unpinned = false, saw_refused = false;
    for (const std::string& l : o.lines) {
        if (has(l, "are not pinned")) saw_unpinned = true;
        if (has(l, "refused as written")) saw_refused = true;
    }
    CHECK(saw_unpinned);
    CHECK(saw_refused);
}

/* The PPC profile: one process refused at its cap, the job admitted with every expert pinned. */
TEST(advise_ernie_ppc_profile) {
    AdviseIn in = red("ernie55-4card-ppc.yaml");
    in.have_one = true;
    in.one.shape = "one";
    in.one.world = 4;
    in.one.admitted = false;
    in.one.refusal = "host admission (before the pools): pins past the cap";
    in.one.pins = 64 * G;
    for (int r = 0; r < 4; ++r) {
        RankFigures x;
        x.rank = r;
        x.pool_budget = 16 * G;
        in.one.ranks.push_back(x);
    }
    in.have_ppc = true;
    in.ppc = ernie_ppc(16 * G, 0, true);
    const AdviseOut o = advise_profile(in);
    CHECK(o.verdict == Verdict::Ppc);
    CHECK_EQ(o.est_pins, 64 * G);
    CHECK(has(o.verdict_text, "every off-card expert pinned"));
    bool saw_job = false, saw_not_planned = false;
    for (const std::string& l : o.lines) {
        if (has(l, "the job pins 64.00 GiB of the 100.00 GiB job limit")) saw_job = true;
        if (has(l, "no completed placement figures")) saw_not_planned = true;
    }
    CHECK(saw_job);
    CHECK(saw_not_planned);
}

TEST(advise_refusal_during_placement_keeps_reason_and_omits_incomplete_figures) {
    AdviseIn in = red("p.yaml");
    in.have_one = true;
    in.one.refusal = "expert placement failed";
    in.one.ranks.emplace_back();
    in.one.ranks.back().rank = 1;
    bool saw_failure = false, saw_rank = false;
    for (const auto& line : advise_profile(in).lines) {
        if (has(line, "expert placement failed")) saw_failure = true;
        if (has(line, "rank 1: no completed placement figures")) saw_rank = true;
        CHECK(!has(line, "rank 1: experts VRAM"));
    }
    CHECK(saw_failure);
    CHECK(saw_rank);
}

/* A PPC plan that still leaves experts in the RAM store: PPC, with a larger pool suggested. */
TEST(advise_ppc_pool_too_small) {
    AdviseIn in = red("p.yaml");
    in.have_one = true;
    in.one = ernie_one();
    in.have_ppc = true;
    in.ppc = ernie_ppc(12 * G, 2 * G, true);
    const AdviseOut o = advise_profile(in);
    CHECK(o.verdict == Verdict::Ppc);
    CHECK(o.suggest_pool_mib > 0);
    CHECK(has(o.verdict_text, "still unpinned"));
}

/* The job refused (past its limit) with one process admitted: one process. */
TEST(advise_ppc_refused_one_admitted) {
    AdviseIn in = red("p.yaml");
    in.have_one = true;
    in.one = ernie_one();
    in.have_ppc = true;
    in.ppc = ernie_ppc(30 * G, 0, false);
    const AdviseOut o = advise_profile(in);
    CHECK(o.verdict == Verdict::OneProcess);
    CHECK(has(o.verdict_text, "refused"));
}

/* A model whose experts all sit on the cards or in the pool: one process, whatever PPC plans. */
TEST(advise_fits_one_process) {
    AdviseIn in = red("small.yaml");
    in.world = 2;
    in.have_one = true;
    in.one.shape = "one";
    in.one.world = 2;
    in.one.admitted = true;
    in.one.pins = 8 * G;
    for (int r = 0; r < 2; ++r) in.one.ranks.push_back(rank(r, 4 * G, 20 * G, 3 * G, 0));
    AdviseOut o = advise_profile(in);
    CHECK(o.verdict == Verdict::OneProcess);
    CHECK_EQ(o.suggest_pool_mib, (int64_t)0);
    in.have_ppc = true;
    for (int r = 0; r < 2; ++r) {
        PlanFigures f;
        f.shape = "ppc";
        f.world = 2;
        f.admitted = true;
        f.ranks.push_back(rank(r, 4 * G, 20 * G, 3 * G, 0));
        in.ppc.push_back(f);
    }
    o = advise_profile(in);
    CHECK(o.verdict == Verdict::OneProcess);
    CHECK(has(o.verdict_text, "No expert streaming needed"));
    CHECK(!has(o.verdict_text, "speed"));
}

TEST(advise_compare_staging_and_file_reads) {
    AdviseIn in = red("tiers.yaml");
    in.have_one = in.have_ppc = true;
    in.one = ernie_one();
    in.ppc = ernie_ppc(12 * G, 2 * G, true);
    for (auto& r : in.one.ranks) r.ram = 2 * G;
    CHECK(advise_profile(in).verdict == Verdict::OneProcess);
    // An equal total can still require reads from the model file.
    in.one.ranks[1].ram -= G;
    in.one.ranks[1].drive = G;
    const auto from_ram = advise_profile(in);
    CHECK(from_ram.verdict == Verdict::Ppc);
    CHECK(has(from_ram.verdict_text, "file-backed"));
    in.ppc[2].ranks[0].ram = 0;
    in.ppc[2].ranks[0].mapped = 2 * G;
    CHECK(advise_profile(in).verdict == Verdict::OneProcess);
    // The only admitted shape must win even if the refused plan pinned more.
    in.one.admitted = false;
    CHECK(advise_profile(in).verdict == Verdict::Ppc);
    in.ppc[0].job_ok = false;
    CHECK(advise_profile(in).verdict == Verdict::Neither);
}

/* A suggested pool past the job limit: not process per card. */
TEST(advise_suggestion_past_the_limit) {
    AdviseIn in = red("big.yaml");
    CHECK(has(advise_profile(in).lines.front(), "assuming only the chosen cards are visible, as the launcher and the supervisor arrange"));
    in.job_limit = 40 * G;
    in.have_one = true;
    in.one = ernie_one();
    in.ppc_refusals = { "set prefix-cache-mib: 0" };
    const AdviseOut o = advise_profile(in);
    CHECK(o.verdict == Verdict::OneProcess);
    CHECK(has(o.verdict_text, "job limit"));
    const std::string j = advise_json(in, o);
    CHECK(has(j, "\"verdict\":\"one-process\""));
}

/* The architecture review's zero-cap finding (2026-12-13): a rank cap or job limit of 0 is no room,
 * so the advisor does not suggest a process-per-card pool that the ranks would refuse. Read as "none"
 * (> 0 tests), both used to pass the suggestion. */
TEST(advise_a_zero_cap_or_limit_suggests_no_pool) {
    AdviseIn in = red("small.yaml");
    in.have_one = true;
    in.one = ernie_one();
    in.ppc_refusals = { "set prefix-cache-mib: 0" };
    in.card_cap = 0;
    AdviseOut o = advise_profile(in);
    CHECK(o.verdict == Verdict::OneProcess);
    CHECK(has(o.verdict_text, "a rank process may pin (0.00 GiB)"));
    in.card_cap = (int64_t)(97.67 * G);
    in.job_limit = 0;
    o = advise_profile(in);
    CHECK(o.verdict == Verdict::OneProcess);
    CHECK(has(o.verdict_text, "job limit (0.00 GiB)"));
    /* -1 is no limit: the suggestion stands. */
    in.job_limit = -1;
    o = advise_profile(in);
    CHECK(o.verdict == Verdict::PpcAfterChanges);
}

/* ------------------------------------------------------------------ BRT W2 T2: the plan report
 * PlanFigures::report is written as the figures file's last member, "plan_report", only when it is
 * set and fits; everything before it, device_budgets version 1 included, keeps its bytes, and
 * neither plan_figures_parse nor the advice reads it. The goldens are the W2 design's fixtures
 * (brt-budget.figures: plan.rank0.legacy.json, and plan.rank0.success.json's block, compact). */
namespace {

/* plan.rank0.legacy.json: today's figures for the design's admitted one-card MoE spill. */
const std::string kLegacyGolden =
    R"J({"shape":"one","world":1,"admitted":true,"refusal":"","proc_cap":105226698752,)J"
    R"J("avail":96636764160,"pins":8589934592,"prefix_tier":0,"ram_store":2147483648,)J"
    R"J("job_known":false,"job_ok":false,"job_pins":0,"job_peak":0,"job_left":-1,"job_limit":-1,)J"
    R"J("job_why":"","ranks":[{"rank":0,"planned":true,"pool_budget":8589934592,)J"
    R"J("vram":17179869184,"pool":7516192768,"ram":1610612736,"drive":0,"mapped":0,)J"
    R"J("units_vram":2048,"units_off":1088,"ram_budget":2147483648}],)J"
    R"J("device_budgets":{"version":1,"max_model_len":32768,"max_num_seqs":2,"ranks":[{"rank":0,)J"
    R"J("bdf":"0000:03:00.0","integrated":false,"weights_pool_bytes":21474836480,)J"
    R"J("kv_budget_bytes":4294967296,"arena_and_scratch_bytes":805306368,)J"
    R"J("batch_and_tier_staging_bytes":67108864,"expert_prefetch_bytes":268435456}]}})J"
    "\n";

/* plan.rank0.success.json's plan_report, compact. Its members reuse the legacy names at depth
 * (ranks, rank, planned, vram, pool, ram, shape, world, ...). */
const std::string kSuccessReport =
    R"J({"schema":{"name":"brilliance.plan-report","major":1,"minor":0},)J"
    R"J("units":{"memory":"bytes","time":"utc-iso8601-ms"},"captured_utc":"2026-12-14T21:05:41.512Z",)J"
    R"J("producer":{"command":"radiance --estimate-gpu-memory","plan_only":true,"reserves":false,"grants":false},)J"
    R"J("identity":{"model":"example-moe-q8.rad","revision":null,"served_name":"example-moe",)J"
    R"J("profile":"example-moe-1card.yaml"},"snapshot":{"source":"engine-host-probe",)J"
    R"J("from_utc":"2026-12-14T21:05:38.020Z","to_utc":"2026-12-14T21:05:38.031Z",)J"
    R"J("ram":{"total":134754598912,"available":96636764160},)J"
    R"J("pin":{"visible_cards":1,"shared_budget":107374182400,"proc_pin_cap":105226698752},)J"
    R"J("cards":[{"rank":0,"id":"pci-bus:3","bdf":"0000:03:00.0","integrated":false,)J"
    R"J("vram":34359738368,"other_processes":2147483648,"vram_free":null}]},)J"
    R"J("layout":{"requested":{"shape":"one","world":1,"ranks":1},)J"
    R"J("effective":{"shape":"one","world":1,"ranks":1},"changed":false},)J"
    R"J("settings":[{"key":"--tp","unit":"count","requested":1,"effective":1,"source":"profile",)J"
    R"J("changed":false,"changed_by":null},{"key":"--process-per-card","unit":"bool",)J"
    R"J("requested":false,"effective":false,"source":"default-or-resolved","changed":false,)J"
    R"J("changed_by":null},{"key":"--max-model-len","unit":"tokens","requested":32768,)J"
    R"J("effective":32768,"source":"profile","changed":false,"changed_by":null},)J"
    R"J({"key":"--max-num-seqs","unit":"count","requested":4,"effective":2,"source":"profile",)J"
    R"J("changed":true,"changed_by":"busy-card-fit"},{"key":"--host-pool-mib","unit":"mib",)J"
    R"J("requested":8192,"effective":8192,"source":"profile","changed":false,"changed_by":null},)J"
    R"J({"key":"--expert-ram-mib","unit":"mib","requested":2048,"effective":2048,"source":"profile",)J"
    R"J("changed":false,"changed_by":null},{"key":"--weights-disk-tier","unit":"bool",)J"
    R"J("requested":true,"effective":true,"source":"default-or-resolved","changed":false,)J"
    R"J("changed_by":null},{"key":"--weights-file-relayout","unit":"bool","requested":false,)J"
    R"J("effective":false,"source":"default-or-resolved","changed":false,"changed_by":null},)J"
    R"J({"key":"--prefix-cache-mib","unit":"mib","requested":0,"effective":0,)J"
    R"J("source":"default-or-resolved","changed":false,"changed_by":null},)J"
    R"J({"key":"--vram-weights-mib","unit":"mib","requested":20480,"effective":20480,)J"
    R"J("source":"default-or-resolved","changed":false,"changed_by":null},)J"
    R"J({"key":"--vram-kv-mib","unit":"mib","requested":4096,"effective":4096,)J"
    R"J("source":"default-or-resolved","changed":false,"changed_by":null}],)J"
    R"J("fit_notice":"other programs hold 2.0 GiB on this card: serving 2 concurrent requests instead of 4",)J"
    R"J("ranks":[{"rank":0,"card":"pci-bus:3","planned":true,"experts":{"bytes":{"vram":17179869184,)J"
    R"J("pool":7516192768,"ram":1610612736,"drive":0,"mapped":0},"units":{"vram":2048,"pool":896,)J"
    R"J("ram":192,"drive":0,"mapped":0}},"budgets":{"pool":8589934592,"ram_share":2147483648,)J"
    R"J("ram_store_allocated":1660944384,"vram_committed":26910654464,"vram_pools":25769803776}}],)J"
    R"J("host":{"charges":{"pinned":8589934592,"pageable":2147483648,"misc":8589934592},)J"
    R"J("floor":6442450944,"required_available":25769803776,"available":96636764160,"shortfall":0,)J"
    R"J("pins_lower_bound":false},"verdict":{"ok":true,"code":"","stage":"from-the-plans","text":"",)J"
    R"J("limiting":null,"estimate_only":true},"candidate":{"ok":true,"code":"",)J"
    R"J("reference_path":"host-admission","agree":true,"difference":"",)J"
    R"J("unverified_cards":[{"card":"pci-bus:3","reason":"vram-not-read"}]},)J"
    R"J("unknown":[{"field":"snapshot.cards[0].vram_free","reason":"vram-not-read"}],)J"
    R"J("not_measured":["card_vram_in_use","card_live_local_budget"]})J";

/* Every legacy member's name at depth, with values unlike the file's own, and a nested block of the
 * same name. */
const std::string kNestedCollisions =
    R"J({"shape":"ppc","world":8,"admitted":false,"refusal":"nested","proc_cap":1,"avail":2,)J"
    R"J("pins":3,"prefix_tier":4,"ram_store":5,"job_known":true,"job_ok":true,"job_pins":6,)J"
    R"J("job_peak":7,"job_left":8,"job_limit":9,"job_why":"nested","ranks":[{"rank":7,)J"
    R"J("planned":false,"pool_budget":1,"vram":1,"pool":1,"ram":1,"drive":1,"mapped":1,)J"
    R"J("units_vram":1,"units_off":1,"ram_budget":1}],"device_budgets":{"version":2,)J"
    R"J("max_model_len":1,"max_num_seqs":1,"ranks":[]},"plan_report":{"schema":{"major":9}}})J";

/* Legacy member text inside strings and keys: escaped quotes, braces, brackets and commas. */
const std::string kStringCollisions =
    R"J({"note":"\",\"admitted\":false,\"shape\":\"ppc\",\"ranks\":[]}",)J"
    R"J("shape\",\"world\":9,\"x":"},{\"device_budgets\":{\"version\":2}}",)J"
    R"J("ranks":"[{\"rank\":5,\"planned\":false}]","admitted":"false"})J";

/* The figures behind kLegacyGolden. */
PlanFigures success_figures() {
    PlanFigures f;
    f.shape = "one";
    f.world = 1;
    f.admitted = true;
    f.proc_cap = 105226698752;
    f.avail = 96636764160;
    f.pins = 8 * G;
    f.ram_store = 2 * G;
    RankFigures r = rank(0, 8 * G, 16 * G, 7 * G, (int64_t)(1.5 * G));
    r.units_vram = 2048;
    r.units_off = 1088;
    r.ram_budget = 2 * G;
    r.bdf = "0000:03:00.0";
    r.weights_pool_bytes = 20 * G;
    r.kv_budget_bytes = 4 * G;
    r.arena_and_scratch_bytes = 768 * M;
    r.batch_and_tier_staging_bytes = 64 * M;
    r.expert_prefetch_bytes = 256 * M;
    f.ranks.push_back(r);
    f.max_model_len = 32768;
    f.max_num_seqs = 2;
    return f;
}

/* `legacy` (a whole figures file) with `report` as its last member. */
std::string with_report(const std::string& legacy, const std::string& report) {
    return legacy.substr(0, legacy.size() - 2) + ",\"plan_report\":" + report + "}\n";
}

/* Every member plan_figures_parse reads, equal. */
void check_same_legacy(const PlanFigures& a, const PlanFigures& b) {
    CHECK_EQ(a.shape, b.shape);
    CHECK_EQ(a.world, b.world);
    CHECK_EQ(a.admitted, b.admitted);
    CHECK_EQ(a.refusal, b.refusal);
    CHECK_EQ(a.proc_cap, b.proc_cap);
    CHECK_EQ(a.avail, b.avail);
    CHECK_EQ(a.pins, b.pins);
    CHECK_EQ(a.prefix_tier, b.prefix_tier);
    CHECK_EQ(a.ram_store, b.ram_store);
    CHECK_EQ(a.job_known, b.job_known);
    CHECK_EQ(a.job_ok, b.job_ok);
    CHECK_EQ(a.job_pins, b.job_pins);
    CHECK_EQ(a.job_peak, b.job_peak);
    CHECK_EQ(a.job_left, b.job_left);
    CHECK_EQ(a.job_limit, b.job_limit);
    CHECK_EQ(a.job_why, b.job_why);
    CHECK_EQ(a.report, b.report);
    REQUIRE(a.ranks.size() == b.ranks.size());
    for (size_t i = 0; i < a.ranks.size(); ++i) {
        const RankFigures &x = a.ranks[i], &y = b.ranks[i];
        CHECK_EQ(x.rank, y.rank);
        CHECK_EQ(x.planned, y.planned);
        CHECK_EQ(x.pool_budget, y.pool_budget);
        CHECK_EQ(x.vram, y.vram);
        CHECK_EQ(x.pool, y.pool);
        CHECK_EQ(x.ram, y.ram);
        CHECK_EQ(x.drive, y.drive);
        CHECK_EQ(x.mapped, y.mapped);
        CHECK_EQ(x.units_vram, y.units_vram);
        CHECK_EQ(x.units_off, y.units_off);
        CHECK_EQ(x.ram_budget, y.ram_budget);
    }
}

/* A written file with the report is the legacy file plus that one last member, as any reader of
 * the file's top level sees it (the C++ reader here; dashboard.py's plan_budget reads the same
 * top-level members and device_budgets). */
void check_reads_as_legacy_plus(const std::string& file, const std::string& legacy, const std::string& report) {
    Json with = Json::parse(file, nullptr, false), old = Json::parse(legacy, nullptr, false);
    REQUIRE(with.is_object() && old.is_object());
    CHECK_EQ(with.size(), old.size() + 1);
    REQUIRE(with.contains(kPlanReportKey));
    CHECK(with[kPlanReportKey] == Json::parse(report));
    with.erase(kPlanReportKey);
    CHECK(with == old);
    PlanFigures a, b;
    std::string ea, eb;
    REQUIRE(plan_figures_parse(file, &a, &ea));
    REQUIRE(plan_figures_parse(legacy, &b, &eb));
    CHECK(a.report.empty());
    check_same_legacy(a, b);
}

/* `f` written (with `report`) and read back, as the advisor reads a figures file. */
PlanFigures reread(PlanFigures f, const std::string& report) {
    f.report = report;
    PlanFigures g;
    std::string err;
    CHECK(plan_figures_parse(plan_figures_json(f), &g, &err));
    return g;
}

void check_same_advice(const AdviseIn& a, const AdviseIn& b) {
    const AdviseOut x = advise_profile(a), y = advise_profile(b);
    CHECK(x.verdict == y.verdict);
    CHECK_EQ(x.verdict_text, y.verdict_text);
    CHECK(x.lines == y.lines);
    CHECK_EQ(x.suggest_pool_mib, y.suggest_pool_mib);
    CHECK_EQ(x.est_pins, y.est_pins);
    CHECK_EQ(x.est_peak, y.est_peak);
    CHECK_EQ(advise_json(a, x), advise_json(b, y));
}
}  /* namespace */

/* No report: the file is the golden, byte for byte (device_budgets version 1 included). */
TEST(advise_figures_without_a_report_are_the_legacy_golden) {
    PlanFigures f = success_figures();
    CHECK_EQ(plan_figures_json(f), kLegacyGolden);
    CHECK(!plan_figures_keeps_report(f));
    PlanFigures g;
    std::string err;
    CHECK(plan_figures_parse(kLegacyGolden, &g, &err));
    CHECK(g.report.empty());
}

/* A report follows every legacy byte unchanged and is the file's last member, admitted or not. */
TEST(advise_figures_report_follows_every_legacy_byte) {
    PlanFigures f = success_figures();
    f.report = kSuccessReport;
    CHECK(plan_figures_keeps_report(f));
    const std::string out = plan_figures_json(f);
    CHECK_EQ(out, with_report(kLegacyGolden, kSuccessReport));
    CHECK_EQ(out.compare(0, kLegacyGolden.size() - 2, kLegacyGolden, 0, kLegacyGolden.size() - 2), 0);
    CHECK_EQ(out.find('\n'), out.size() - 1);
    f.report = "{}";
    CHECK_EQ(plan_figures_json(f), with_report(kLegacyGolden, "{}"));

    /* Refused before the pools (no device_budgets), and admitted with no context (none either). */
    const std::string refused_report =
        R"J({"schema":{"name":"brilliance.plan-report","major":1,"minor":0},"verdict":{"ok":false,)J"
        R"J("code":"host-floor","stage":"before-the-pools"},"ranks":[{"rank":0,"planned":false,"experts":null}]})J";
    PlanFigures r = success_figures();
    r.admitted = false;
    r.refusal = "host admission (before the pools): Available RAM below the floor";
    r.ranks[0] = rank(0, 8 * G, 0, 0, 0);
    r.ranks[0].planned = false;
    PlanFigures z = success_figures();
    z.max_model_len = 0;
    for (PlanFigures* p : { &r, &z }) {
        const std::string legacy = plan_figures_json(*p);
        CHECK(!has(legacy, "device_budgets"));
        p->report = refused_report;
        CHECK_EQ(plan_figures_json(*p), with_report(legacy, refused_report));
        check_reads_as_legacy_plus(plan_figures_json(*p), legacy, refused_report);
    }
}

/* A report that is not one object on one line, or would change a legacy member, is left out: the
 * file is the golden, byte for byte. */
TEST(advise_figures_malformed_report_is_left_out) {
    const std::vector<std::string> bad = {
        " ", "{", "}", "[]", "[{}]", "null", "true", "1", "\"{}\"",
        " {}", "{} ", "\t{}", "{}\n", "{\n}", "{\"a\":1}\r", "{\"a\":\r1}",
        "{\"a\":1}{\"b\":2}", "{\"a\":1},{\"b\":2}", "{\"a\":1},\"admitted\":false,\"b\":{}",
        "{\"a\":1}},{\"admitted\":false}", "{\"a\":}", "{'a':1}", "{\"a\":1,}", "{a:1}",
        "{\"a\":\"unterminated}", "{\"a\":\"\x01\"}", "{\"a\":\"\xff\xfe\"}",
        "{\"a\":\"\xc3\"}", std::string("{\"a\":1}\0}", 9), std::string("{\0}", 3),
        "{\"a\":1} //}", "{/*x*/\"a\":1}",
        /* The parser must reject trailing data even when the extra member repeats a legacy value. */
        "{\"a\":1},\"admitted\":true", "{\"a\":1}],[\"x\"]}", "{\"a\":1}},{\"admitted\":true}",
    };
    for (const std::string& b : bad) {
        PlanFigures f = success_figures();
        f.report = b;
        CHECK(!plan_figures_keeps_report(f));
        CHECK_EQ(plan_figures_json(f), kLegacyGolden);
    }
}

/* The report round-trips: the file reads as the legacy file plus the block, the block reads back
 * as written, and the advisor's figures are the legacy ones (the report is not read). */
TEST(advise_figures_report_round_trip) {
    PlanFigures f = success_figures();
    f.report = kSuccessReport;
    const std::string out = plan_figures_json(f);
    check_reads_as_legacy_plus(out, kLegacyGolden, kSuccessReport);
    const Json block = Json::parse(out)[kPlanReportKey];
    CHECK(block["schema"]["name"] == "brilliance.plan-report");
    CHECK(block["schema"]["major"] == 1);
    CHECK(block["ranks"][0]["experts"]["units"]["pool"] == 896);

    /* The original round-trip's figures (four ranks, a quoted refusal), with a report. */
    PlanFigures e = ernie_one();
    e.refusal = "a \"quoted\" reason\\with a backslash";
    e.ranks[3].planned = false;
    const std::string legacy = plan_figures_json(e);
    e.report = kSuccessReport;
    CHECK_EQ(plan_figures_json(e), with_report(legacy, kSuccessReport));
    check_reads_as_legacy_plus(plan_figures_json(e), legacy, kSuccessReport);
}

/* Legacy names inside the block, as keys at depth or as string text, never reach the legacy
 * reader, and the C++ reader's accept/refuse decisions and messages are those of the file without
 * the block. */
TEST(advise_figures_nested_and_string_keys_stay_in_the_block) {
    for (const std::string& rep : { kNestedCollisions, kStringCollisions }) {
        PlanFigures f = success_figures();
        f.report = rep;
        CHECK(plan_figures_keeps_report(f));
        const std::string out = plan_figures_json(f);
        CHECK_EQ(out, with_report(kLegacyGolden, rep));
        check_reads_as_legacy_plus(out, kLegacyGolden, rep);
    }

    struct Case { const char* without; const char* with; };
    const Case cases[] = {
        { R"J({"x":1})J", R"J({"x":1,"plan_report":{"shape":"one","ranks":[]}})J" },
        { R"J({})J", R"J({"plan_report":{"shape":"one","ranks":[]}})J" },
        { R"J({"shape":"two","ranks":[]})J", R"J({"shape":"two","ranks":[],"plan_report":{"shape":"one"}})J" },
        { R"J({"shape":"one","ranks":{}})J", R"J({"shape":"one","ranks":{},"plan_report":{"ranks":[]}})J" },
        { R"J({"shape":"one","ranks":[]})J",
          R"J({"shape":"one","ranks":[],"plan_report":{"admitted":true,"world":4,"ranks":[{"rank":3,"planned":true}]}})J" },
        { R"J({"shape":"one","ranks":[]})J", R"J({"shape":"one","ranks":[],"plan_report":"{\"admitted\":true}"})J" },
    };
    for (const Case& c : cases) {
        PlanFigures a, b;
        std::string ea, eb;
        const bool ok_without = plan_figures_parse(c.without, &a, &ea);
        const bool ok_with = plan_figures_parse(c.with, &b, &eb);
        CHECK_EQ(ok_with, ok_without);
        CHECK_EQ(eb, ea);
        if (ok_with && ok_without) check_same_legacy(b, a);
    }
}

/* The advice is the same with and without the block in every figures file it reads. */
TEST(advise_verdicts_do_not_depend_on_the_report) {
    auto both = [](const AdviseIn& base, bool one, const std::vector<PlanFigures>& ppc) {
        AdviseIn plain = base, rep = base;
        if (one) {
            plain.one = reread(base.one, "");
            rep.one = reread(base.one, kNestedCollisions);
        }
        for (const PlanFigures& p : ppc) {
            plain.ppc.push_back(reread(p, ""));
            rep.ppc.push_back(reread(p, kStringCollisions));
        }
        check_same_advice(plain, rep);
        return advise_profile(rep).verdict;
    };
    AdviseIn in = red("p.yaml");
    in.have_one = true;
    in.one = ernie_one();
    in.have_ppc = true;
    CHECK(both(in, true, ernie_ppc(16 * G, 0, true)) == Verdict::Ppc);
    CHECK(both(in, true, ernie_ppc(12 * G, 2 * G, true)) == Verdict::Ppc);
    CHECK(both(in, true, ernie_ppc(30 * G, 0, false)) == Verdict::OneProcess);
    AdviseIn after = red("ernie55-4card.yaml");
    after.have_one = true;
    after.one = ernie_one();
    after.ppc_refusals = { "set prefix-cache-mib: 0" };
    CHECK(both(after, true, {}) == Verdict::PpcAfterChanges);
}

RAD_TEST_MAIN()
