/* job.h -- PPC-1's job contract: how a supervisor and its rank processes find each other, and the
 * job-wide memory rules both sides apply.
 *
 * Brilliance, stage ppc4-procs. A process-per-card job serves one model with one process a card:
 * rank 0 (the leader) serves HTTP and runs the scheduler, every other rank follows its step
 * records. A supervisor that never loads HIP starts the ranks and watches them.
 *
 * THE CONTRACT (supervisor -> each child):
 *   command line   the supervisor's own `--config FILE` plus `--ppc-rank <r>`;
 *   environment    BRILLIANCE_PPC_JOB=<job>         the job id, the same for every rank (the control
 *                                                    section, the events and libr4d's mailbox
 *                                                    sections, ppc3, are named after it);
 *                  BRILLIANCE_PPC_RANK=<r>, BRILLIANCE_PPC_WORLD=<N> (informational; the flag and the
 *                                                    model's tp are what a child uses);
 *                  BRILLIANCE_PPC_SUPERVISOR=<pid>  whom the rank watches (orphan rule);
 *                  HIP_VISIBLE_DEVICES=<one card>   the runtime's physical ordinal of that rank's card,
 *                                                    so the child sees one device and may pin up to that
 *                                                    card's shared-memory budget less 2 GiB;
 *                  BRILLIANCE_VMM=0                 unless the operator set it (audit WP16: one visible
 *                                                    device would otherwise turn HIP virtual memory on).
 *   output         rank 0 writes to the supervisor's stdout/stderr (the server log); a follower to
 *                  its own file, `<base>.rank<r>.log` (supervise.h, rank_log_path).
 *
 * The objects a job owns, all `Local\Brilliance-<job>-<what>`: `ctl` (ctl.h), the manual-reset
 * events `stop` and `abort`, one auto-reset `cmd-<r>` a follower (its ring's doorbell) and `rpc-<r>`.
 *
 * Nothing in this header touches HIP or Win32; the pure functions are what tests/ppc_job_test.cpp
 * holds. */
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "../device/before_start.h"
#include "../device/host_policy.h"

namespace rad {
namespace ppc {

constexpr int     kMaxRanks = 8;
constexpr int64_t kGiB = (int64_t)1 << 30;
constexpr int64_t kMiB = (int64_t)1 << 20;

/* ------------------------------------------------------------------ names and switches */

/* Command-line flags main.cpp accepts besides --config. */
constexpr const char* kFlagRank          = "--ppc-rank";        /* a rank: its global rank */
constexpr const char* kFlagProbe         = "--ppc-probe";       /* the probe child (supervise.h) */
constexpr const char* kFlagMachineReport = "--machine-report";  /* the advisor's machine half */

/* The supervisor's environment for its children (above). */
constexpr const char* kEnvJob        = "BRILLIANCE_PPC_JOB";
constexpr const char* kEnvRank       = "BRILLIANCE_PPC_RANK";
constexpr const char* kEnvWorld      = "BRILLIANCE_PPC_WORLD";
constexpr const char* kEnvSupervisor = "BRILLIANCE_PPC_SUPERVISOR";
/* The rank's card by the number the configuration knows it by (what one process would see). The
 * BRILLIANCE_PPC_RANK prefix keeps it out of the settings the ranks compare (Engine::ppc_agree_config). */
constexpr const char* kEnvRankCard   = "BRILLIANCE_PPC_RANK_CARD";
/* Every process's card by process (the leader's first), and every card the supervisor could have used,
 * both in the configuration's numbers: from them each process works out the same placement of every
 * model (supervise.h, plan_job), at the start and at a reload. Unset for a bound launch. */
constexpr const char* kEnvCards      = "BRILLIANCE_PPC_CARDS";
constexpr const char* kEnvUsable     = "BRILLIANCE_PPC_USABLE";
/* Where the models that a file names by Hugging Face repository are on this disk, one line a model:
 * its name, the repository and the path, or no path when it could not be fetched. The supervisor
 * fetches once, before any rank starts (supervise.h, fetch_job_models). */
constexpr const char* kEnvModels     = "BRILLIANCE_PPC_MODELS";
/* The operator's switches. BRILLIANCE_PPC: 1/on turns the job on over the YAML, 0/off keeps one
 * process whatever the YAML says; unset leaves it to `process-per-card`. */
constexpr const char* kEnvPpc        = "BRILLIANCE_PPC";
/* Why the server has the shape it has, in words, from the process that decided to the one that serves
 * (/server_info). Not for operators. */
constexpr const char* kEnvShape      = "BRILLIANCE_PPC_SHAPE";
/* What a first process that began as the one-process server still holds on each card, for the rank that
 * plans it (mem/vram_others.h, StayedCard). Not for operators. */
constexpr const char* kEnvStayed     = "BRILLIANCE_PPC_STAYED";
/* 0: no plan is kept for the next start, and none kept before is read (supervise.h, plan_kept). */
constexpr const char* kEnvPlans      = "BRILLIANCE_PPC_PLANS";
constexpr const char* kEnvPinLimit   = "BRILLIANCE_PPC_PIN_LIMIT_GIB";
/* Raises the job's host-RAM floor (never lowers it below kDefaultFloor). */
constexpr const char* kEnvRamFloor   = "BRILLIANCE_PPC_RAM_FLOOR_GIB";
/* The follower ring's size, MiB (default kDefaultRingBytes). */
constexpr const char* kEnvRingMib    = "BRILLIANCE_PPC_RING_MIB";
/* Where follower logs go: `<base>.rank<r>.log` (default: beside the supervisor's stdout file, or
 * `radiance-ppc-<job>` in the working directory). */
constexpr const char* kEnvLogBase    = "BRILLIANCE_PPC_LOG";

/* Which file `path` is now: its volume, file number, size and last write, hashed. 0 when it cannot be
 * opened. Ranks of one job read the same disk, so equal stamps are one file, unchanged. */
uint64_t file_stamp(const std::string& path);

/* `Local\Brilliance-<job>-<what>`. */
std::string object_name(const std::string& job, const std::string& what);
/* 1 to 64 characters of [A-Za-z0-9_.-] (ppc3's rule for BRILLIANCE_PPC_JOB). */
bool valid_job_id(const std::string& job);
/* A fresh id: "j<pid>-<n>", n from the tick count. */
std::string make_job_id(uint32_t pid, uint64_t tick);

/* Whether a start is a PPC job: the YAML's `process-per-card` and BRILLIANCE_PPC (`env`, may be
 * null). `said` names the deciding source. A value of BRILLIANCE_PPC other than 1/on/true/0/off/false
 * is reported in `bad` and ignored. */
bool ppc_wanted(bool yaml_on, const char* env, std::string* said, std::string* bad = nullptr);

/* ------------------------------------------------------------------ memory figures */

/* hipnative.cpp's per-process pin margin, and the owner's host-RAM floor (2026-11-30). */
constexpr int64_t kPinMargin    = hb::Policy{}.pin_margin;
constexpr int64_t kDefaultFloor = hb::kDefaultHostFloor;
/* The misc host allowance a rank plans beside its pools: the leader keeps the engine's 8 GiB
 * (place/host_admit.h, kHostMiscAllowance); a follower has no HTTP, no scheduler and no requests
 * (est. 2 GiB, audit R6; ppc6 measures it). */
constexpr int64_t kLeaderMisc   = 8 * kGiB;
constexpr int64_t kFollowerMisc = 2 * kGiB;
/* What Windows itself keeps, for the advisor's room figure (est.). */
constexpr int64_t kWindowsReserve = 4 * kGiB;
constexpr int64_t kDefaultRingBytes = 4 * kMiB;
/* The rows section (rows.h): one area every follower reads, and one lane and one reply cell back from
 * each. Pageable, and its size follows from the world alone, never from a request. */
constexpr int64_t kRowsDownBytes = 32 * kMiB;
constexpr int64_t kRowsUpBytes   = 8 * kMiB;
constexpr int64_t kRowsReplyBytes = 4096;
constexpr int64_t rows_section_bytes(int world) {
    return world < 2 ? 0 : 4096 + kRowsDownBytes + (int64_t)(world - 1) * (kRowsUpBytes + kRowsReplyBytes);
}
/* What a job plans beside its ranks' pools and stores: each rank's allowance and the section. */
constexpr int64_t job_misc(int world) {
    return kLeaderMisc + (int64_t)(world > 1 ? world - 1 : 0) * kFollowerMisc + rows_section_bytes(world);
}

/* What one process that sees `n_cards` cards may pin: the shared-memory budget / n - 2 GiB, by the
 * runtime's own arithmetic (core/device/pin_cap.h, choose_pin_limit). 0 when nothing (no room, not
 * "no limit"); -1 when the budget is unknown (<= 0). */
int64_t one_process_cap(int64_t budget, int n_cards, int64_t ram_total = -1, const char* override_gib = nullptr);
inline constexpr int64_t kUnknownRankCap = -2;
inline constexpr const char* kVisibility = "assuming only the chosen cards are visible, as the launcher and the supervisor arrange";

/* The host-RAM floor: kDefaultFloor, or BRILLIANCE_PPC_RAM_FLOOR_GIB (`env`) when higher. A value
 * lower than the default, or unreadable, is reported in `said` and ignored. */
int64_t ram_floor(const char* env, std::string* said = nullptr);

#if defined(_WIN32)
// A separate agreement from PINS. Already-resident memory has reduced the
// machine reading, and each rank posts only the charges still to come.
struct LoadCommit {
    int64_t available, pools, staging, cards;
    int64_t store = 0, table = 0;
};
int64_t system_commit_available();
bool load_commit_fits(const std::vector<LoadCommit>& ranks, std::string& detail);
#endif

/* ------------------------------------------------------------------ the job pin limit (audit 7)
 *
 * Two limits, both lowering only: each process keeps its own cap (budget / visible cards - 2 GiB,
 * BRILLIANCE_PIN_LIMIT_GIB may lower it as today), and the job's total over every rank, with the
 * mailbox sections counted once. The job's limit is the lower of the YAML key `ppc-pin-limit-gib`
 * and BRILLIANCE_PPC_PIN_LIMIT_GIB when both are set, and is never above the default: the sum of the
 * ranks' own caps and the RAM a job could pin (Available - floor - the job's pageable plan). A value
 * above the default is clamped to it, with a warning. */
struct PinLimitIn {
    double      yaml_gib = -1;       /* `ppc-pin-limit-gib`; <= 0: unset */
    const char* env = nullptr;       /* BRILLIANCE_PPC_PIN_LIMIT_GIB, or null */
    int64_t     sum_caps = -1;       /* the ranks' own caps, summed; < 0 unknown */
    int64_t     avail = -1;          /* Available RAM now; < 0 unknown */
    int64_t     floor = kDefaultFloor;
    bool        unbounded_caps = false;
    int64_t     pageable = 0;        /* the job's pageable plan: RAM stores, scratch, misc */
};
struct PinLimit {
    int64_t     bytes = -1;          /* the job's limit; -1 when a required reading is missing */
    int64_t     deflt = -1;          /* the default before the operator's values */
    std::string source;              /* "default", "ppc-pin-limit-gib", "BRILLIANCE_PPC_PIN_LIMIT_GIB" */
    bool        clamped = false;     /* an operator's value was above the default */
    std::string warn;                /* a clamp or an unreadable env value, for a W line */
};
PinLimit resolve_pin_limit(const PinLimitIn& in);

/* ------------------------------------------------------------------ the job's admission (PINS)
 *
 * Every rank posts one RankPlan in the PINS agreement after its plan and before any pool is pinned
 * (ctl.h, Ctl::agree_all). Every rank (and the supervisor, reading the section) runs admit_job on
 * the same set, so every process reaches the same verdict. It refuses:
 *   - a rank past its own process cap (pinned_now + pool + pinned_other > proc_cap);
 *   - the job past its pin limit (sum of every rank's pins + the shared sections > limit);
 *   - the job's combined host peak past Available - floor (ONE floor for all ranks: four ranks each
 *     checking their own peak would not hold the floor between them), by the reading taken before any
 *     rank started and by the one at the agreement (device/before_start.h).
 * A refusal names the largest pool a rank that fits every rule (the first Brilliance's af266df0
 * shape), with the ranks' pools taken as equal. */
struct RankPlan {               /* 80 B, posted as-is in the PINS agreement */
    int64_t pool = 0;           /* the pinned expert pool */
    int64_t pinned_other = 0;   /* other pins: checkpoint store, staging, sampler, arenas, tables */
    int64_t ram_store = 0;      /* pageable RAM the expert RAM store will hold */
    int64_t scratch = 0;        /* loader and relayout transients (pageable) */
    int64_t misc = 0;           /* the misc allowance (kLeaderMisc / kFollowerMisc) */
    int64_t proc_cap = -1;      /* -1 unbounded, kUnknownRankCap unreadable, 0 no room */
    int64_t pinned_now = 0;     /* already pinned by THIS process at the agreement: its mailbox
                                 * registrations (charged once per process that registers a
                                 * section) and kernel tables. Counted in the job's pins and the
                                 * process's cap; not in the host peak (already resident) */
    int64_t avail = -1;         /* this rank's reading of Available RAM (Ctl::agree_pins fills it) */
    int64_t before = -1;        /* the leader's: Available RAM before any rank started (the ledger's
                                 * reading, while it is fresh); -1: none */
    int64_t held = 0;           /* every pin this process holds now, for device/before_start.h */
};
static_assert(sizeof(RankPlan) == 80, "RankPlan is posted in an agreement");

struct JobAdmitIn {
    std::vector<RankPlan> ranks;
    int64_t shared = 0;         /* pins counted once for the whole job (none today: a mailbox
                                 * section is charged to each rank that registers it, so it is
                                 * in each rank's pinned_now) */
    int64_t limit = -1;         /* the job pin limit (resolve_pin_limit); < 0: none, 0: no room */
    int64_t avail = -1;         /* Available RAM; < 0: unknown, which refuses */
    int64_t before = -1;        /* Available RAM before any rank started; < 0: unknown. What the ranks
                                 * took of their own allowances since (kLeaderMisc, kFollowerMisc) is
                                 * then not subtracted from `avail` a second time */
    int64_t floor = kDefaultFloor;
};
struct JobAdmitOut {
    bool        ok = false;
    int64_t     pins = 0;       /* every rank's pins + shared */
    int64_t     peak = 0;       /* the job's new host footprint: pins + stores + scratch + misc */
    int64_t     taken = 0;      /* of the allowances, gone from `avail` already (allowance_taken) */
    int64_t     left = -1;      /* avail + taken - peak; -1 unknown */
    int64_t     max_pool = -1;  /* the largest equal pool a rank that fits; 0: none; -1: unbounded */
    int         rank = -1;      /* the rank a per-process refusal names */
    std::string what;           /* "", "proc-cap", "job-limit", "host-floor", "unknown-ram" */
    std::string why;            /* the refusal's text, naming the setting and the largest pool */
};
JobAdmitOut admit_job(const JobAdmitIn& in);

/* "12.34 GiB". */
std::string gib_text(int64_t bytes);

}  /* namespace ppc */
}  /* namespace rad */
