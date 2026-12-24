/* advise.h -- the process-per-card advisor's profile half (PPC-1).
 *
 * The machine half is supervise.h's machine report (RAM, the cards' shared-memory budgets, what one
 * process may pin by card count). This half answers, for one profile on this machine: one process
 * or one process a card, the pool a rank, the job's pins against the job pin limit, and the job's
 * host peak against the floor.
 *
 * How it is fed (win\serve.ps1 <profile> -Advise):
 *   1. a --plan-only start of the profile in one process (BRILLIANCE_PPC=0), and one as a
 *      process-per-card job (BRILLIANCE_PPC=1) unless the configuration alone is refused under PPC;
 *      each process writes its PlanFigures as JSON to `<BRILLIANCE_PLAN_FIGURES>.rank<r>.json`
 *      (r: the first rank the process holds) -- the planner's own figures, no log parsing;
 *   2. `radiance --ppc-advise DIR --config FILE [--json]` reads `DIR\plan-one.rank*.json` and
 *      `DIR\plan-ppc.rank*.json`, the machine (DXGI, no GPU) and the configuration, and prints the
 *      report (advise_profile, below, is pure and is what tests/ppc_advise_test.cpp holds).
 *
 * A plan-only start declares on the cards and loads no weight (a functional card run). */
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace rad {
struct Config;
namespace ppc {

/* The variable that names where a --plan-only start writes its figures (a path prefix). */
constexpr const char* kEnvPlanFigures = "BRILLIANCE_PLAN_FIGURES";

/* One rank's routed experts by where its plan put them (Plan::expert_tiers), and its pool. */
struct RankFigures {
    int     rank = 0;
    int64_t pool_budget = 0;   /* this rank's pinned host pool (its share of host-pool-mib) */
    int64_t vram = 0, pool = 0, ram = 0, drive = 0, mapped = 0;   /* routed expert bytes by tier */
    int64_t units_vram = 0, units_off = 0;                        /* routed expert units */
    int64_t ram_budget = 0;    /* this rank's share of expert-ram-mib */
    bool    planned = false;   /* the planner ran for this rank (false: refused before it) */
    int64_t off_card() const { return pool + ram + drive + mapped; }
    std::string bdf;
    bool integrated = false;
    int64_t weights_pool_bytes = 0, kv_budget_bytes = 0, arena_and_scratch_bytes = 0;
    int64_t batch_and_tier_staging_bytes = 0, expert_prefetch_bytes = 0;
};

/* What one --plan-only process saw. */
struct PlanFigures {
    std::string shape;          /* "one" (one process, every card) or "ppc" (one rank process) */
    int         world = 0;      /* the model's tp */
    bool        admitted = false;
    std::string refusal;        /* why the plan was refused, when it was */
    int64_t     proc_cap = -1;  /* this process's own pin cap; < 0 unknown, 0 no room */
    int64_t     avail = -1;     /* Available RAM when the process planned, as its host check used it */
    int64_t     pins = 0;       /* the pools this process pins (every rank it holds) */
    int64_t     prefix_tier = 0;/* the prefix cache's host tier (prefix-cache-mib) */
    /* What one process still pins after its pools, checkpoint snapshots as many as wanted: with `pins`,
     * what `process-per-card: auto` decides from (choose.h). -1, and not written: not known, or one card. */
    int64_t     kv_pins = -1;
    /* The part of `pins` the start took because there was room (an n-gram table under `auto`): it is no
     * reason to split. Written when above 0. */
    int64_t     spare_pins = 0;
    int64_t     made_unix_s = 0;   /* when a kept plan was made (supervise.h, plan_kept); written when set */
    int64_t     ram_store = 0;  /* the expert RAM store's budget, every rank it holds */
    /* process-per-card only: the PINS agreement's verdict over every rank (job.h, admit_job) */
    bool        job_known = false, job_ok = false;
    int64_t     job_pins = 0, job_peak = 0, job_left = -1, job_limit = -1;
    std::string job_why;
    std::vector<RankFigures> ranks;
    int64_t max_model_len = 0, max_num_seqs = 0;
    /* Brilliance (BRT W2 T2): the optional model plan report, written as the file's last member,
     * "plan_report" (its own schema, brilliance.plan-report). Empty: no block, and the file is byte
     * for byte what it was before the block existed. Otherwise one JSON object, compact on one
     * line, from the engine's own serializer -- never text from a user, a file or the environment.
     * plan_figures_json writes it unchanged after a check (plan_figures_keeps_report);
     * plan_figures_parse never reads it, so the advisor's figures and verdicts do not depend on it. */
    std::string report;
};

/* The member that carries PlanFigures::report. */
constexpr const char* kPlanReportKey = "plan_report";

/* The figures as one line of compact JSON and a newline. Every member before kv_pins, and
 * device_budgets version 1, are written exactly as they always were; kv_pins follows them when known,
 * and the report comes last, only when plan_figures_keeps_report(f). */
std::string plan_figures_json(const PlanFigures& f);
/* True when f.report is non-empty and plan_figures_json writes it: exactly one JSON object, from
 * its first byte to its last, with no CR or LF, that leaves every other member's key, position and
 * value as a reader of the file sees them. False otherwise: the figures are written without it
 * (the caller may log that the report was dropped). */
bool plan_figures_keeps_report(const PlanFigures& f);
/* False with `err` set on a file that is not a PlanFigures. Ignores kPlanReportKey (out->report
 * stays empty) and every other member it does not name, at any depth. */
bool plan_figures_parse(const std::string& text, PlanFigures* out, std::string* err);

/* The advisor's inputs: the machine, the job limit, and the figures of both shapes. */
struct AdviseIn {
    std::string profile;
    int         world = 0;
    int64_t     avail = -1;            /* Available RAM now */
    int64_t     floor = 0;             /* the owner's host-RAM floor (job.h ram_floor) */
    int64_t     one_cap = -1;          /* what one process that sees `world` cards may pin */
    int64_t     card_cap = -1;         /* what a one-card process may pin */
    int64_t     job_limit = -1;        /* the resolved job pin limit; < 0 none, 0 no room */
    std::string job_limit_source;
    std::vector<std::string> ppc_refusals;   /* config_refusals: the settings PPC refuses */
    bool        have_one = false, have_ppc = false;
    PlanFigures one;                   /* the one-process start (one file, every rank) */
    std::vector<PlanFigures> ppc;      /* the rank processes, one file each */
};

enum class Verdict { OneProcess, Ppc, PpcAfterChanges, Neither, Unknown };

struct AdviseOut {
    Verdict     verdict = Verdict::Unknown;
    std::string verdict_text;          /* one line */
    std::vector<std::string> lines;    /* the report, one item a line */
    int64_t     suggest_pool_mib = 0;  /* host-pool-mib for the whole model (every rank) */
    int64_t     est_pins = 0, est_peak = 0;   /* PPC's pins and host peak (planned or estimated) */
};
AdviseOut advise_profile(const AdviseIn& in);
const char* verdict_name(Verdict v);
std::string advise_json(const AdviseIn& in, const AdviseOut& o);

/* `radiance --ppc-advise DIR --config FILE [--json]`. */
int advise_main(const std::string& dir, const Config& cfg, const std::string& config_path, bool json, FILE* out);

}  /* namespace ppc */
}  /* namespace rad */
