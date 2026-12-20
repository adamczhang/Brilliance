/* engine_ppc.cpp -- Brilliance, PPC-1 stage ppc4-engine: a process-per-card job's rank.
 *
 * A job serves one model with one process a card (core/ppc/job.h). Each process holds ONE rank of
 * the job: Rank::index is its global rank (cfg_.ppc_rank) and cfg_.tp the job's world, so the
 * plugins declare exactly what they declare in one process (they keep state by rad_build_slot or by
 * global rank). The ranks talk only through the job's control section (core/ppc/ctl.h):
 *
 *   - startup: every reduction that read every rank's object in one process is an agreement
 *     (the VRAM facts folded to the least room and the most cost, the KV token count, the
 *     checkpoint slots, the arena levels, lending, the carve, the sampler windows, PINS);
 *   - serving: the leader (rank 0) runs the threaded engine's step loop with its one rank and
 *     writes each follower's share of every step into that follower's ring -- the step record
 *     (core/ppc/wire.h, with the build itself as a SPAN section) before the release, the sampler
 *     packet before the gate opens -- and a follower applies them in order (follow, below);
 *   - STATUS: a follower posts what it consumed and any error; the leader reads the errors after
 *     each step's join, before the commit.
 *
 * Reused from the first Brilliance (radiance 1.10, `core/split`): the shape -- one rank a process
 * with its global index, agreements for every startup reduction, follow() in place of a server,
 * STOP only after the leader's loop has ended. Rewritten for Radiance 2.4: everything here (the
 * follower applies ppc2's tagged records and a replica of the build instead of reading rank 0's
 * objects; issue-ahead's three release kinds are carried; POST rides the next record). */
#include "engine_priv.h"
#include "ppc/ctl.h"
#include "ppc/job.h"
#include "ppc/advise.h"
#include "util/stoplog.h"
#include "util/stallwatch.h"
#include "mem/vram_budget.h"
#include "sched/batch.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#if defined(_WIN32)
#include "device/pin_snapshot.h"
#include "os/os.h"
#include "device/transport.h"
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include "rad_plugin.h"
#include "brt/ppc_rank_device_win32.h"
namespace bound_rank = brl::brt::ppc_rank;
#endif

/* The job lifecycle (core/ppc/life.h): the calls below go to it when the header is present
 * (BRL_PPC_LIFE); without it each falls back to the control section's own words, which do the
 * same job with fewer checks (no exit bound, no test hook). */
#if defined(__has_include)
#if __has_include("ppc/life.h")
#include "ppc/life.h"
#define BRL_PPC_LIFE 1
#endif
#endif

namespace rad {

namespace {
void life_start(int rank) {
#ifdef BRL_PPC_LIFE
    (void)rank;   /* ppc::link_start runs ppc::rank_life_start itself */
#else
    if (rank > 0) ppc::shield_console_interrupt();
#endif
}
int life_fault(ppc::Ctl* c, int err, int step) {
#ifdef BRL_PPC_LIFE
    return ppc::rank_fault(*c, err, step);
#else
    c->post_error(err, step);
    c->set_state(ppc::kRankFailed);
    c->set_abort(c->rank(), ppc::kAbortRankError);
    return err;
#endif
}
int life_leader_check(ppc::Ctl* c, std::string* why) {
#ifdef BRL_PPC_LIFE
    ppc::Fault f;
    const int st = ppc::leader_check(*c, &f);
    if (st < 0 && why) *why = ppc::fault_text(f);
    return st;
#else
    int who = -1, step = -1;
    if (const int fe = c->follower_error(&who, &step); fe < 0) {
        c->set_abort(who, ppc::kAbortRankError);
        if (why) *why = fmt("rank %d failed at step %d: %s", who, step, rad_strerror(fe));
        return RAD_E_CANCELLED;
    }
    if (c->aborted()) {
        if (why) *why = "the job was aborted";
        return RAD_E_CANCELLED;
    }
    return RAD_OK;
#endif
}
void life_leader_stopped(ppc::Ctl* c) {
#ifdef BRL_PPC_LIFE
    ppc::leader_stopped(*c);
#else
    c->set_state(ppc::kRankStopping);
    c->set_stop();
#endif
}
void life_leaving(ppc::Ctl* c, bool failed) {
#ifdef BRL_PPC_LIFE
    ppc::rank_leaving(*c, failed);
#else
    c->set_state(failed ? ppc::kRankFailed : ppc::kRankDone);
    ppc::link_leaving();
#endif
}
/* The BRILLIANCE_PPC_TEST_FAIL hook is ppc5's; without it no fault is injected. */
int life_test_fail(int rank, int step) {
#ifdef BRL_PPC_LIFE
    return ppc::test_fail_check(rank, step);
#else
    (void)rank; (void)step;
    return RAD_OK;
#endif
}
}  /* namespace */

/* The job's abort opens every collective wait in this process (ppc4-engine, after the first card
 * run of ppc5's fault test: the peers of a failed follower stayed inside the four-rank all-reduce
 * until libr4d's W1 bound, 30 s, the supervisor's whole abort grace). One watcher a rank process
 * polls the abort word (and the link's abort event) every 2 ms; once set, it opens libr4d's gates
 * (r4d_ar_open_gates: every flag word of every section to a value no handshake reaches) and breaks
 * libref's host group (ref_collective_abort), every 5 ms for 5 s and every 50 ms after that, since
 * a peer still running can write a flag back down. The kernels then end with garbage within
 * milliseconds; the steps' fault polls and the job's abort stop every rank. It never runs before an
 * abort. The engine joins the watcher before releasing the job link. */
void Engine::ppc_gate_watch_start() {
#if defined(_WIN32)
    if (!ppc_) return;
    const int rank = cfg_.ppc_rank;
    auto generation = std::make_shared<uint64_t>(0);
    ppc_gate_watch_.start(ppc_, [rank, generation](bool first) -> bool {
        if (first) {
            long long words = 0;
            int broke = 0;
            {
                const transport::View hooks;
                *generation = hooks->generation;
                words = hooks->open_gates ? hooks->open_gates() : 0;
                broke = hooks->abort_ref ? hooks->abort_ref() : 0;
            }
            RAD_WARN("process-per-card: rank %d: the job was aborted; its collective waits are opened "
                     "(%lld mailbox flag words%s), so a pass inside a collective ends now", rank, words,
                     broke ? ", the host group broken" : "");
            return true;
        }
        const transport::View hooks;
        if (hooks->generation != *generation) return false;
        if (hooks->open_gates) (void)hooks->open_gates();
        if (hooks->abort_ref) (void)hooks->abort_ref();
        return true;
    });
#endif
}

int Engine::ppc_leader_check() {
    if (!ppc_leader()) return RAD_OK;
    std::string why;
    const int st = life_leader_check(ppc_, &why);
    if (st < 0) RAD_ERR("process-per-card: %s -- the job cannot continue", why.c_str());
    return st;
}

/* ------------------------------------------------------------------ the link */

/* What every rank of a job must share for the collectives to pair: the model, the shapes and the
 * environment the plugins and libr4d read (audit CO8). Rank-specific variables are left out. */
static uint64_t ppc_config_seed(const Config& c) {
    uint64_t h = ppc::fnv1a(c.model.data(), c.model.size());
    const int64_t v[] = { c.tp, c.max_tok, c.max_seqs, c.max_ctx, c.n_spec,
                          (int64_t)c.deterministic, (int64_t)c.tp_wire_exact, c.prefix_cache_mib };
    h = ppc::fnv1a(v, sizeof v, h);
    /* Brilliance (ppc-stager): the VRAM split and the ring follow --prefill-stage on, so the ranks
     * must agree on it; folded only when on, so a job without it hashes as before. */
    if (c.prefill_stage_static) {
        const int64_t s = 1;
        h = ppc::fnv1a(&s, sizeof s, h);
    }
    return h;
}

static uint64_t ppc_config_hash(const Config& c) {
    uint64_t h = ppc_config_seed(c);
    std::vector<std::string> env;
#if defined(_WIN32)
    char* const block = GetEnvironmentStringsA();
    for (const char* e = block; e && *e; e += std::strlen(e) + 1) {
        const std::string s = e;
        const bool ours = !s.compare(0, 9, "RADIANCE_") || !s.compare(0, 4, "R4D_") ||
                          !s.compare(0, 11, "BRILLIANCE_");
        if (!ours) continue;
        /* Per rank by design. */
        if (!s.compare(0, 19, "BRILLIANCE_PPC_RANK") || !s.compare(0, 14, "BRILLIANCE_VMM") ||
            !s.compare(0, 18, "BRILLIANCE_PPC_LOG") || !s.compare(0, 19, "BRILLIANCE_STOP_LOG"))
            continue;
        env.push_back(s);
    }
    if (block) FreeEnvironmentStringsA(block);
#endif
    std::sort(env.begin(), env.end());
    for (const std::string& s : env) h = ppc::fnv1a(s.data(), s.size() + 1, h);
    return h;
}

int Engine::ppc_link_start() try {
#if defined(_WIN32)
    if (auto* launch = bound_rank::active.get()) {
        // main already joined the frozen job. Never reopen from live settings
        // or supply a missing mailbox switch for a bound child.
        ppc_ = ppc::link_ctl();
        if (!ppc_) return RAD_E_STATE;
        if (ppc_->rank() != cfg_.ppc_rank || ppc_->world() != cfg_.tp || slot_base_ != -1 ||
            !ranks_.empty() || reg_)
            return bound_rank::fail(*ppc_, "engine entry", bound_rank::Error::Job);
        life_start(cfg_.ppc_rank);
        ppc_gate_watch_start();
        return bound_rank::begin(*launch, *ppc_, cfg_, dev_ids_, ppc_config_seed(cfg_));
    }
    if (bound_rank::requested()) return ppc::rank_fault(RAD_E_STATE, ppc::kStartStep);
#endif
    const char* job = std::getenv(ppc::kEnvJob);
    if (!job || !*job || !ppc::valid_job_id(job)) {
        RAD_ERR("--ppc-rank %d: %s does not name a job (the supervisor sets it)", cfg_.ppc_rank,
                ppc::kEnvJob);
        return RAD_E_INVAL;
    }
    if (cfg_.tp < 2 || cfg_.ppc_rank >= cfg_.tp || cfg_.ppc_rank > ppc::kMaxRanks - 1) {
        RAD_ERR("--ppc-rank %d: the model's tp is %d; a process-per-card job needs tp 2 to %d and a "
                "rank below it", cfg_.ppc_rank, cfg_.tp, ppc::kMaxRanks);
        return RAD_E_INVAL;
    }
    /* libr4d's host mailboxes must live in the job's named sections (ppc3): a peer in another
     * process has no pointer to publish. Read when the first collective instance is made, which is
     * after this; set here unless the operator chose, so every rank hashes the same value below. */
#if defined(_WIN32)
    if (const char* mb = std::getenv("BRILLIANCE_MAILBOX_SECTIONS"); !mb || !*mb)
        _putenv_s("BRILLIANCE_MAILBOX_SECTIONS", "1");
    else if (!std::strcmp(mb, "0") || !std::strcmp(mb, "off")) {
        RAD_ERR("process-per-card: BRILLIANCE_MAILBOX_SECTIONS=%s, but a job's ranks are separate "
                "processes and their collectives need the section mailboxes; unset it", mb);
        return RAD_E_INVAL;
    }
#endif
    if (!ppc::link_ctl()) RAD_TRY(ppc_owned_link_.start(job, cfg_.ppc_rank, cfg_.tp));
    ppc_ = ppc::link_ctl();
    if (!ppc_ || ppc_->rank() != cfg_.ppc_rank || ppc_->world() != cfg_.tp) {
        RAD_ERR("process-per-card: this process's job link is rank %d of %d, not rank %d of %d",
                ppc_ ? ppc_->rank() : -1, ppc_ ? ppc_->world() : 0, cfg_.ppc_rank, cfg_.tp);
        return RAD_E_STATE;
    }
    life_start(cfg_.ppc_rank);
    ppc_gate_watch_start();
#if defined(_WIN32)
    if (ppc_->header()->launch_bytes.load(std::memory_order_acquire))
        return bound_rank::fail(*ppc_, "unbound IDENT", bound_rank::Error::Implementation);
#endif
    ppc_->set_state(ppc::kRankAgreeing);
    int who = -1;
    if (const int st = ppc_->agree_equal("ident.config", ppc_config_hash(cfg_), &who); st < 0) {
        RAD_ERR("process-per-card: rank %d's configuration or environment (RADIANCE_*, R4D_*, "
                "BRILLIANCE_*) differs from rank 0's; every rank must run the same model and "
                "settings", who);
        return st;
    }
    RAD_INFO("process-per-card: rank %d of %d (job %s), one card in this process", cfg_.ppc_rank,
             cfg_.tp, job);
    return RAD_OK;
} catch (...) {
    /* A direct caller may catch before destroying the engine. Wake peers
     * immediately even if creating the gate thread itself failed. */
    if (auto* owned = ppc_owned_link_.get()) owned->startup_exception();
    throw;
}

size_t Engine::pos_of(const Rank& r) const {
    for (size_t i = 0; i < ranks_.size(); ++i)
        if (ranks_[i].get() == &r) return i;
    return 0;
}

Engine::Rank& Engine::rank_by_index(int index) {
    for (auto& r : ranks_)
        if (r->index == index) return *r;
    fatal("rank %d is not held by this process", index);
}

/* ------------------------------------------------------------------ agreements */

int Engine::ppc_agree_min(const char* tag, int64_t* v) {
    if (!ppc_) return RAD_OK;
#if defined(_WIN32)
    // The first reduction in declare() is unconditional for PPC. The actual
    // claim, rank and plugin registry now exist. Complete both IDENT rounds
    // before plan.shard_bw, plan.shard and any collective initialization.
    if (auto* launch = bound_rank::active.get(); launch &&
        launch->phase != bound_rank::Launch::Phase::Agreed) {
        if (!tag || std::strcmp(tag, "plan.shard_bw") || !reg_ || ranks_.size() != 1 ||
            !ranks_.front() || !file_ || side_ || ext_ ||
            file_->size() != launch->frozen.model_bytes())
            return bound_rank::fail(*ppc_, "first reduction", bound_rank::Error::Incomplete);
        const auto* arch = reg_->plugin(plugins_.arch_plugin);
        RAD_TRY(bound_rank::finish(*launch, *ppc_, cfg_, ranks_.front()->index,
                                  ranks_.front()->device, slot_base_, reg_->plugins(),
                                  arch ? static_cast<HMODULE>(arch->handle) : nullptr));
    }
#endif
    int64_t o = *v;
    RAD_TRY(ppc_->agree_min(tag, *v, &o));
    *v = o;
    return RAD_OK;
}
int Engine::ppc_agree_max(const char* tag, int64_t* v) {
    if (!ppc_) return RAD_OK;
    int64_t o = *v;
    RAD_TRY(ppc_->agree_max(tag, *v, &o));
    *v = o;
    return RAD_OK;
}
int Engine::ppc_agree_sum(const char* tag, int64_t* v) {
    if (!ppc_) return RAD_OK;
    int64_t o = *v;
    RAD_TRY(ppc_->agree_sum(tag, *v, &o));
    *v = o;
    return RAD_OK;
}
int Engine::ppc_agree_any(const char* tag, bool* v) {
    if (!ppc_) return RAD_OK;
    bool o = *v;
    RAD_TRY(ppc_->agree_any(tag, *v, &o));
    *v = o;
    return RAD_OK;
}
int Engine::ppc_agree_all_true(const char* tag, bool* v) {
    if (!ppc_) return RAD_OK;
    int64_t o = *v ? 1 : 0;
    RAD_TRY(ppc_->agree_min(tag, o, &o));
    *v = o != 0;
    return RAD_OK;
}

/* vram_budget_resolve folds the smallest card with the largest program; folding the job's facts
 * into one the same way before it runs gives every process the split the threaded engine resolves
 * from every rank's facts, and the same split in every process. */
int Engine::ppc_fold_facts(std::vector<VramFacts>* facts) {
    if (!ppc_) return RAD_OK;
    if (facts->size() != 1) return RAD_E_STATE;
    std::vector<VramFacts> all((size_t)cfg_.tp);
    RAD_TRY(ppc_->agree_all("plan.facts", &(*facts)[0], (int64_t)sizeof(VramFacts), all.data()));
    VramFacts f = all[0];
    for (size_t i = 1; i < all.size(); ++i) {
        const VramFacts& o = all[i];
        f.capacity = std::min(f.capacity, o.capacity);
        if (o.free < f.free) f.others_hidden = o.others_hidden;   /* the card that binds (issue #22) */
        f.free = std::min(f.free, o.free);
        f.arena = std::max(f.arena, o.arena);
        f.staging = std::max(f.staging, o.staging);
        f.n_queues = std::max(f.n_queues, o.n_queues);
        f.queue_bytes = std::max(f.queue_bytes, o.queue_bytes);
        f.queue_scratch = std::max(f.queue_scratch, o.queue_scratch);
        f.prefetch = std::max(f.prefetch, o.prefetch);
        f.kv_ceiling = std::max(f.kv_ceiling, o.kv_ceiling);
        f.kv_fixed = std::max(f.kv_fixed, o.kv_fixed);
        f.statics = std::max(f.statics, o.statics);
        f.experts = std::max(f.experts, o.experts);
        f.expert_layer_max = std::max(f.expert_layer_max, o.expert_layer_max);
        f.expert_floor = std::max(f.expert_floor, o.expert_floor);
        f.kv_one = std::max(f.kv_one, o.kv_one);
        f.held_out = std::max(f.held_out, o.held_out);
        f.host_reserve = std::max(f.host_reserve, o.host_reserve);
        f.host_pinned = std::max(f.host_pinned, o.host_pinned);
        f.lends = f.lends && o.lends;
        f.unified = f.unified && o.unified;
        /* An uneven world (a rank whose cache costs less) is refused in PPC-1 (audit P10). */
        if (o.kv_ceiling != all[0].kv_ceiling) {
            RAD_ERR("process-per-card: rank %zu's cache costs %lld bytes at the context and rank 0's "
                    "%lld (an uneven world); ranks with different shares are not carried; use a tp "
                    "where every rank runs attention", i, (long long)o.kv_ceiling,
                    (long long)all[0].kv_ceiling);
            return RAD_E_UNSUPPORTED;
        }
    }
    (*facts)[0] = f;
    return RAD_OK;
}

/* The job's admission (core/ppc/job.h, PINS): every rank posts its plan before any pool is pinned
 * and every rank runs admit_job on the same set, so all reach the same verdict. */
int Engine::ppc_admit(int64_t pool, int64_t pinned_other, int64_t ram_store, int64_t scratch) {
    if (!ppc_) return RAD_OK;
    ppc::RankPlan mine{};
    mine.pool = pool;
    mine.pinned_other = pinned_other;
    mine.ram_store = ram_store;
    mine.scratch = scratch;
    mine.misc = cfg_.ppc_rank == 0 ? ppc::kLeaderMisc : ppc::kFollowerMisc;
#if defined(_WIN32)
    const auto cap = hb::budget(device_pin_snapshot(), {}).proc_pin_cap;
    mine.proc_cap = cap.state == hb::State::Unknown ? ppc::kUnknownRankCap : hb::to_legacy_cap(cap);
#endif
    mine.pinned_now = 0;
    /* The mailbox sections (libr4d, ppc3) are counted once, by the ledger; the host backend has
     * none. */
    ppc::JobAdmitOut out;
    const int st = ppc_->agree_pins(mine, 0, &out);
    if (cfg_.plan_only) {
        /* Brilliance (ppc6): the job's verdict for the advisor's figures. */
        plan_fig_.job_known = true;
        plan_fig_.job_ok = st >= 0 && out.ok;
        plan_fig_.job_pins = out.pins;
        plan_fig_.job_peak = out.peak;
        plan_fig_.job_left = out.left;
        plan_fig_.job_limit = ppc_->ledger_limit();
        plan_fig_.job_why = out.why;
        if (st < 0 && plan_fig_.refusal.empty())
            plan_fig_.refusal = "process-per-card: the job does not fit: " + out.why;
    }
    if (st < 0) {
        RAD_ERR("process-per-card: the job does not fit: %s", out.why.c_str());
        /* Brilliance (ppcfast-041): the setting that fits. A rank's posted pool is its share of
         * host-pool-mib (the job's total, split over the ranks) plus what else it pins in that
         * pool (the token embedding, a tower); the hint above is in those terms. */
        const int64_t share = rank_cfg_.empty() ? 0 : rank_cfg_[0].host_pool_mib * ((int64_t)1 << 20);
        const int64_t extra = pool - share;
        if (cfg_.ppc_rank == 0 && out.max_pool > extra && extra >= 0)
            RAD_ERR("process-per-card: host-pool-mib %lld fits (the job's total: %s a rank for the "
                    "experts, beside the %s each rank's pool also holds)",
                    (long long)((out.max_pool - extra) / ((int64_t)1 << 20) * cfg_.tp),
                    ppc::gib_text(out.max_pool - extra).c_str(), ppc::gib_text(extra).c_str());
        return st;
    }
    if (cfg_.ppc_rank == 0)
        RAD_INFO("process-per-card: the job pins %s and needs %s of host memory at its peak; %s "
                 "stays free", ppc::gib_text(out.pins).c_str(), ppc::gib_text(out.peak).c_str(),
                 out.left >= 0 ? ppc::gib_text(out.left).c_str() : "an unknown amount");
    return RAD_OK;
}

/* Every rank declares the same program, and selects the same kernel for every band, in the same
 * order: libr4d names its collective instances by the order a rank builds them (ppc3), so two
 * processes that disagree would meet the wrong sections (audit CO8). After declare, before any
 * collective runs. */
int Engine::ppc_agree_program() {
    if (!ppc_ || ranks_.empty()) return RAD_OK;
#if defined(_WIN32)
    if (const auto* launch = bound_rank::active.get(); launch &&
        (launch->phase != bound_rank::Launch::Phase::Agreed || launch->rejected.load()))
        return bound_rank::fail(*ppc_, "program before IDENT", bound_rank::Error::Incomplete);
#endif
    const Program& P = ranks_[0]->program;
    uint64_t h = 0xcbf29ce484222325ull;
    const int64_t counts[3] = { (int64_t)P.ops.size(), (int64_t)P.buffers.size(),
                                (int64_t)P.kv_groups.size() };
    h = ppc::fnv1a(counts, sizeof counts, h);
    for (const OpInfo& op : P.ops) {
        h = ppc::fnv1a(op.op.data(), op.op.size() + 1, h);
        for (const Band& b : op.bands)
            for (int dm = 0; dm < RAD_N_DOMAINS; ++dm) {
                const KernelRow* row = b.dom[dm].row;
                const char* nm = row && row->info && row->info->name ? row->info->name : "-";
                h = ppc::fnv1a(nm, std::strlen(nm) + 1, h);
                if (row) h = ppc::fnv1a(row->plugin.data(), row->plugin.size() + 1, h);
            }
    }
    int who = -1;
    if (const int st = ppc_->agree_equal("declare.program", h, &who); st < 0) {
        // Log only the selected implementation and its shape band on a
        // mismatch. Never relax the agreement for uneven local slices.
        if (std::getenv("BRILLIANCE_PPC_TRACE_PROGRAM")) {
            for (size_t i = 0; i < P.ops.size(); ++i) {
                const auto& op = P.ops[i];
                for (const Band& b : op.bands) {
                    for (int dm = 0; dm < RAD_N_DOMAINS; ++dm) {
                        const auto* row = b.dom[dm].row;
                        RAD_INFO("PPC program %zu %s %lld %d %s %s", i, op.op.c_str(),
                                 static_cast<long long>(b.hi), dm, row ? row->plugin.c_str() : "-",
                                 row && row->info && row->info->name ? row->info->name : "-");
                    }
                }
            }
        }
        if (who >= 0)
            RAD_ERR("process-per-card: rank %d declared a different program, or selected other kernels, "
                    "than rank 0; every rank must declare the same collectives in the same order", who);
        return st;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the leader's side */

int Engine::seam_upload() {
    if (!ppc_) {
        for (size_t i = 1; i < seam_links_.size(); ++i) seam_links_[i]->pending.upload(sched_.builds());
        return RAD_OK;
    }
    if (const int st = sched_.span_record(&span_buf_); st < 0) {
        RAD_ERR("process-per-card: the build could not be recorded for the followers: %s",
                rad_strerror(st));
        return st;
    }
    for (size_t i = 1; i < seam_links_.size(); ++i)
        seam_links_[i]->pending.raw(ppc::kSecSpan, span_buf_.data(), span_buf_.size());
    return RAD_OK;
}

void Engine::ppc_stop_followers() {
    if (!ppc_leader()) return;
    const int ls = loop_status_.load(std::memory_order_acquire);
    if (ls < 0) {
        /* The step loop failed: the job aborts, naming the leader (or the follower whose error
         * the leader read, which set the word first). */
        (void)life_fault(ppc_, ls, -1);
        life_leaving(ppc_, true);
        return;
    }
    /* Only after the step loop has ended (audit LC1): a follower that left first would strand
     * the leader's card mid-collective. What is still pending rides the STOP and is applied. */
    if (!ppc_->aborted())
        for (size_t i = 1; i < seam_links_.size(); ++i) {
            SeamLink& L = *seam_links_[i];
            const int64_t want = L.pending.bytes();
            uint8_t* dst = nullptr;
            if (ppc_->ring_reserve((int)i, want, &dst, 10000) < 0) continue;
            const int64_t n = L.pending.encode(dst, want, ppc::kCmdStop, L.cmd_seq + 1, -1, 0);
            if (n < 0 || ppc_->ring_publish((int)i, ppc::kFrameCmd, n) < 0) continue;
            ++L.cmd_seq;
            L.pending.reset();
        }
    life_leader_stopped(ppc_);
    life_leaving(ppc_, false);
}

/* ------------------------------------------------------------------ a follower */

const RadBatch* Engine::follower_batch() const { return fbuild_ ? fbuild_->batch_for(0) : nullptr; }

int Engine::follow() {
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    if (!ppc_follower() || ranks_.size() != 1 || !ranks_[0]->ctx.program()) {
        RAD_ERR("follow: this process is not a started follower of a process-per-card job");
        return RAD_E_STATE;
    }
    Rank& r = *ranks_[0];
    const int index = r.index;
    /* Every Ctrl-C and Ctrl-Break of the job's console is the leader's to act on. */
    ppc::shield_console_interrupt();
    RAD_TRY(rad_dev_set(r.device));
    if (r.program.pooled_buf != RAD_NULL_HANDLE || r.program.is_pass_driven()) {
        RAD_ERR("process-per-card: this program kind runs one process");
        return RAD_E_UNSUPPORTED;
    }
    /* The carve (audit KV2): one block table serves every rank. */
    {
        uint64_t h = 0xcbf29ce484222325ull;
        for (const KVGroupPlan& p : r.kv.plans()) {
            const int64_t v[2] = { p.n_blocks, p.n_states };
            h = ppc::fnv1a(v, sizeof v, h);
        }
        int who = -1;
        if (ppc_->agree_equal("serve.carve", h, &who) < 0) {
            RAD_ERR("process-per-card: rank %d carved its KV groups differently from rank 0", who);
            return RAD_E_STATE;
        }
    }
    /* This rank's replica of rank 0's builder: the same carve and ring on this card. */
    {
        KVGeom kg = KVGeom::of(r.program.kv_groups);
        for (size_t i = 0; i < kg.g.size(); ++i) {
            const int64_t w = r.kv.state_index_width((int32_t)i);
            if (w > 0) kg.g[i].sidx_width = w;
        }
        rank_stream_views_.assign(1, std::vector<const RadKVStream*>(r.program.kv_groups.size(), nullptr));
        std::vector<BatchBuilder::RankIO> rio;
        rio.push_back({ r.device, r.ctx.stream(), &r.program, r.pools.kv().base(),
                        rank_stream_views_[0].data() });
        fbuild_ = std::make_unique<BatchBuilder>();
        RAD_TRY(fbuild_->init(r.program, cfg_, geo_, kg, rio));
    }
    RAD_TRY(ckpt_stage_open());
    r.sampler.attach_vocab(vocab_view_.get());
    if (const int ss = seam_init(); ss < 0) return ss;
    /* The checkpoint stage's layout: rank 0's is the one its records name (audit KV10). */
    {
        const std::vector<int64_t> empty;
        const auto& offsets = ck_stage_off_.empty() ? empty : ck_stage_off_[0];
        const auto& layer_bytes = ck_stage_lb_.empty() ? empty : ck_stage_lb_[0];
        uint64_t h = ppc::fnv1a(offsets.data(), offsets.size() * sizeof(int64_t));
        h = ppc::fnv1a(layer_bytes.data(), layer_bytes.size() * sizeof(int64_t), h);
        int who = -1;
        if (ppc_->agree_equal("serve.ckpt_stage", h, &who) < 0) {
            RAD_ERR("process-per-card: rank %d's checkpoint stage is laid out differently from "
                    "rank 0's", who);
            return RAD_E_STATE;
        }
    }
#if defined(_WIN32)
    // The follower consumes its ring here, bypassing rank_loop. Slot zero
    // holds the global rank assigned to this process.
    auto binding = os::bind_rank_thread(index, cfg_.tp, ppc_->header()->rank[0].pid.load());
#endif
    ppc_->set_state(ppc::kRankServing);
    RAD_INFO("process-per-card: rank %d follows the leader's steps", index);
    if (startup_watch_) startup_watch_.reset();

    ppc::CmdView view;
    std::vector<ppc::SecClear> clears;
    std::vector<ppc::Ckpt> cks;
    std::vector<int32_t> snap;
    uint64_t passes = 0, packets = 0;
    int rc = RAD_OK;
    auto idle = [this, &r] {
        (void)ppc_->rpc_serve([&r](int32_t verb, const int64_t*, int64_t*) -> int {
            switch (verb) {
            case ppc::kRpcPing:  return RAD_OK;
            case ppc::kRpcDrain: return rad_stream_sync(r.ctx.stream());
            default:             return RAD_E_UNSUPPORTED;
            }
        });
    };
    auto fail = [&](int st, int step) {
        rc = life_fault(ppc_, st, step);
    };
    for (;;) {
        const uint8_t* src = nullptr;
        uint16_t type = 0;
        int64_t n = 0;
#if defined(_WIN32)
        binding.check("ring");
#endif
        int st = ppc_->ring_next(&src, &type, &n, 0, idle);
        if (st == RAD_E_CANCELLED) {
            /* The leader's STOP with no stop record queued for this rank (ppc_stop_followers could
             * not reserve or publish it): every queued record has been applied, so this is the
             * ordered stop. An abort, also when it came after the STOP, stays the failure. */
            if (!ppc_->aborted() && ppc_->stopped()) {
                RAD_INFO("process-per-card: rank %d: the leader stopped without a stop record; "
                         "leaving", index);
                break;
            }
            RAD_ERR("process-per-card: rank %d: the job was aborted; leaving", index);
            rc = st;
            break;
        }
        if (st < 0) { fail(st, -1); break; }
        if (type != ppc::kFrameCmd) {
            RAD_ERR("process-per-card: rank %d expected a step record and found frame type %d", index,
                    (int)type);
            fail(RAD_E_STATE, -1);
            break;
        }
        const char* why = nullptr;
        if (ppc::decode_cmd(src, n, ppc_cmd_seq_ + 1, &view, &why) < 0) {
            RAD_ERR("rank %d: refused step record %llu: %s", index,
                    (unsigned long long)(ppc_cmd_seq_ + 1), why ? why : "?");
            fail(RAD_E_STATE, -1);
            break;
        }
        const ppc::CmdHdr h = view.hdr;
        /* ppc5's cooperative fault (BRILLIANCE_PPC_TEST_FAIL=<rank>:<step>), before the record. */
        if (h.step >= 0) {
            if (const int tf = life_test_fail(index, h.step); tf < 0) {
                ppc_->ring_done();
                rc = tf;
                break;
            }
        }
        st = seam_sections(r, index, view, &clears, &cks, &snap);
        ppc_->ring_done();
        ppc_cmd_seq_ = h.seq;
        ppc_->status(index)->cmd_seq.store(h.seq, std::memory_order_release);
        if (h.kind < 7) seam_kinds_[h.kind].fetch_add(1, std::memory_order_relaxed);
        if (st < 0) { fail(st, h.step); break; }
        if (h.kind == ppc::kCmdStop) break;
        if (h.kind == ppc::kCmdPost) continue;
        if (h.kind != ppc::kCmdAll && h.kind != ppc::kCmdModel && h.kind != ppc::kCmdSampler) {
            RAD_ERR("rank %d: a %s record, which this stage does not apply", index,
                    ppc::cmd_kind_name(h.kind));
            fail(RAD_E_UNSUPPORTED, h.step);
            break;
        }
        const RadBatch* b = follower_batch();
        if (!b || b->step != h.step || b->draft_pass != h.draft_pass) {
            RAD_ERR("rank %d: record %llu names step %d pass %d, batch has step %d pass %d", index,
                    (unsigned long long)h.seq, (int)h.step, (int)h.draft_pass,
                    b ? b->step : -1, b ? (int)b->draft_pass : 0);
            fail(RAD_E_STATE, h.step);
            break;
        }
        if (h.kind != ppc::kCmdSampler && b->draft_pass == 0 && r.heat.enabled()) {
            if (xs_early_publish_) (void)r.mover.publish_landed(&r.heat);
            if (r.mover.pacing()) r.mover.pace_begin(r.ctx.n_route_layers());
        }
        int s = h.kind == ppc::kCmdSampler ? RAD_OK : r.ctx.run_step(b);
#if defined(_WIN32)
        binding.check("model");
#endif
        if (s < 0) RAD_ERR("rank %d step %d: %s", index, b->step, r.ctx.step_error());
        ++passes;
        if (b->n_out > 0 && h.kind != ppc::kCmdModel) {
            /* The leader writes this step's packet before its gate opens; it is the next frame. */
            st = ppc_->ring_next(&src, &type, &n, 0, idle);
            if (st < 0) { fail(st, h.step); break; }
            if (type != ppc::kFrameSamp) {
                RAD_ERR("rank %d step %d: expected the sampler packet, found frame type %d", index,
                        b->step, (int)type);
                fail(RAD_E_STATE, h.step);
                break;
            }
            bool skip = false;
            const int ls = r.sampler.load_packet(src, n, ppc_samp_seq_ + 1, &skip, b);
            ppc_->ring_done();
            if (ls < 0) { fail(ls, h.step); break; }
            ++ppc_samp_seq_;
            ++packets;
            ppc_->status(index)->samp_seq.store(ppc_samp_seq_, std::memory_order_release);
            if (s >= 0 && !skip) {
                s = r.sampler.run(&r.ctx, r.program.logits_buf, r.tok_buf);
                if (s < 0) RAD_ERR("rank %d step %d: sampler: %s", index, b->step, rad_strerror(s));
            }
        }
        if (s >= 0 && b->draft_pass == 0 && h.kind != ppc::kCmdModel)
            tiering_dispatch(r, b->step, b->n_tok > b->n_seq);
        if (s < 0) { fail(s, h.step); break; }
    }
    /* Sync the primary stream here. The gate watch stays armed through all lanes in ~Engine. */
    (void)rad_stream_sync(r.ctx.stream());
    std::string kinds;
    for (int k = 0; k < 7; ++k)
        if (const uint64_t c = seam_kinds_[k].load(std::memory_order_relaxed))
            kinds += fmt("%s%s %llu", kinds.empty() ? "" : ", ", ppc::cmd_kind_name(k),
                         (unsigned long long)c);
    std::string secs;
    for (int t = 1; t < 11; ++t)
        if (const uint64_t c = seam_applied_[t].load(std::memory_order_relaxed))
            secs += fmt("%s%s %llu", secs.empty() ? "" : ", ", ppc::sec_tag_name(t),
                        (unsigned long long)c);
    RAD_INFO("process-per-card: rank %d leaves: %llu passes, %llu sampler packets, records %s; "
             "sections applied %s", index, (unsigned long long)passes, (unsigned long long)packets,
             kinds.empty() ? "none" : kinds.c_str(), secs.empty() ? "none" : secs.c_str());
    life_leaving(ppc_, rc < 0 && rc != RAD_E_CANCELLED);
    return rc;
}

/* Brilliance (ppc6): a --plan-only start's figures for the advisor (ppc/advise.h), written to
 * <BRILLIANCE_PLAN_FIGURES>.rank<r>.json, r the first rank this process holds. Unset: nothing. */
void Engine::plan_figures_write(int status) {
    const char* base = std::getenv(ppc::kEnvPlanFigures);
    if (!base || !*base) return;
    plan_fig_.shape = ppc_ ? "ppc" : "one";
    plan_fig_.world = cfg_.tp;
    plan_fig_.admitted = status == RAD_E_CANCELLED && plan_admitted_;
    if (!plan_fig_.admitted && plan_fig_.refusal.empty())
        plan_fig_.refusal = status < 0 && status != RAD_E_CANCELLED ? rad_strerror(status) : "refused";
    if (plan_fig_.admitted) plan_fig_.refusal.clear();
    /* Brilliance (BRT W2 T3): the optional plan report, stating the verdict just set; empty (and
     * every byte of the file as before) when it is not written. */
    plan_report_attach();
    const int first = ranks_.empty() ? std::max(cfg_.ppc_rank, 0) : ranks_[0]->index;
    const std::string path = std::string(base) + ".rank" + std::to_string(first) + ".json";
    const std::string text = ppc::plan_figures_json(plan_fig_);
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(text.data(), 1, text.size(), f) != text.size()) {
        RAD_WARN("plan figures: could not write %s", path.c_str());
        if (f) std::fclose(f);
        return;
    }
    std::fclose(f);
    RAD_INFO("plan figures: %s", path.c_str());
}

}  /* namespace rad */
