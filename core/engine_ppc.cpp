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
#include "gen/replica.h"
#include "ppc/auto.h"
#include "ppc/ctl.h"
#include "ppc/job.h"
#include "ppc/advise.h"
#include "ppc/refusals.h"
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
 * (r4d_ar_open_gates: every flag word of every section to a value no handshake reaches), those of any
 * kernel plugin with collectives of its own (rad_ppc_open_gates), and breaks
 * libref's host group (ref_collective_abort), every 5 ms for 5 s and every 50 ms after that, since
 * a peer still running can write a flag back down. The kernels then end with garbage within
 * milliseconds; the steps' fault polls and the job's abort stop every rank. It never runs before an
 * abort. The engine joins the watcher before releasing the job link. */
void Engine::ppc_gate_watch_start() {
#if defined(_WIN32)
    if (!ppc_) return;
    const int rank = cfg_.ppc_rank;
    auto generation = std::make_shared<uint64_t>(0);
    /* A load that fails to start ends its own session, not the job, and libr4d's gates cannot be
     * closed again in this process: they stay shut and its waits end by their own bounds (30 to 60
     * s), unless the job exists for this load alone. */
    ppc::Ctl* const job = cfg_.ppc_sole ? nullptr : ppc_->home();
    auto opened = std::make_shared<bool>(false);
    ppc_gate_watch_.start(ppc_, [rank, generation, job, opened](bool) -> bool {
        if (job && !job->aborted()) return true;
        if (!*opened) {
            *opened = true;
            long long words = 0;
            int broke = 0;
            {
                const transport::View hooks;
                *generation = hooks->generation;
                words = hooks->open_gates ? hooks->open_gates() : 0;
                for (const auto gate : hooks->plugin_gates) words += gate();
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
        for (const auto gate : hooks->plugin_gates) (void)gate();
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
                          (int64_t)c.deterministic, (int64_t)c.tp_wire_exact, c.prefix_cache_mib,
                          c.tp_wire_min_kb };
    h = ppc::fnv1a(v, sizeof v, h);
    /* Brilliance (ppc-stager): the VRAM split and the ring follow --prefill-stage on, so the ranks
     * must agree on it; folded only when on, so a job without it hashes as before. */
    if (c.prefill_stage_static) {
        const int64_t s = 1;
        h = ppc::fnv1a(&s, sizeof s, h);
    }
    return h;
}

namespace ppc {

/* The same facts in parts, so that a job whose ranks disagree says about what. An environment variable
 * falls into one of kEnvParts by its folded name, and each rank names its own in a part that differs,
 * never their values. */
ConfigParts ppc_config_parts(const Config& c, std::vector<std::string>* names) {
    ConfigParts p;
    p.model = ppc::fnv1a(c.model.data(), c.model.size());
    p.sizes = ppc_config_seed(c);
    p.settings = c.ppc_settings;
    names->assign((size_t)ConfigParts::kEnvParts, {});
    std::vector<std::string> env;
#if defined(_WIN32)
    char* const block = GetEnvironmentStringsA();
    for (const char* e = block; e && *e; e += std::strlen(e) + 1) {
        std::string s = e;
        fold_env_name(s);
        const bool ours = s.starts_with("RADIANCE_") || s.starts_with("R4D_") ||
                          s.starts_with("BRILLIANCE_");
        if (!ours || s.starts_with("BRILLIANCE_SERVER_API_KEY=")) continue;
        /* Per rank by design. */
        if (s.starts_with("BRILLIANCE_PPC_RANK") || s.starts_with("BRILLIANCE_VMM") ||
            s.starts_with("BRILLIANCE_PPC_LOG") || s.starts_with("BRILLIANCE_STOP_LOG"))
            continue;
        env.push_back(s);
    }
    if (block) FreeEnvironmentStringsA(block);
#endif
    std::sort(env.begin(), env.end());
    for (const std::string& s : env) {
        const std::string name = s.substr(0, s.find('='));
        const size_t i = (size_t)(ppc::fnv1a(name.data(), name.size()) % ConfigParts::kEnvParts);
        p.env[i] = ppc::fnv1a(s.data(), s.size() + 1, p.env[i] ? p.env[i] : 0xcbf29ce484222325ull);
        (*names)[i] += ((*names)[i].empty() ? "" : ", ") + name;
    }
    return p;
}

}  /* namespace ppc */

int Engine::ppc_agree_config() {
    std::vector<std::string> names;
    const ppc::ConfigParts mine = ppc::ppc_config_parts(cfg_, &names);
    std::vector<ppc::ConfigParts> all((size_t)cfg_.tp);
    /* A rank that left is that rank's story: nothing here says the settings differ. */
    RAD_TRY(ppc_->agree_all("ident.config", &mine, sizeof mine, all.data()));
    for (size_t r = 1; r < all.size(); ++r) {
        const ppc::ConfigParts &a = all[0], &b = all[r];
        if (a == b) continue;
        std::string what, vars;
        auto add = [&](const std::string& s) { what += (what.empty() ? "" : "; ") + s; };
        if (a.model != b.model) add("the model (here " + cfg_.model + ")");
        else if (a.sizes != b.sizes) add("tp, the context, the batch, drafting or the cache");
        if (a.settings != b.settings) add("the model's settings in the configuration file");
        bool env = false;
        for (int i = 0; i < ppc::ConfigParts::kEnvParts; ++i) {
            if (a.env[i] == b.env[i]) continue;
            env = true;
            if (!names[(size_t)i].empty()) vars += (vars.empty() ? "" : ", ") + names[(size_t)i];
        }
        if (env) add("the environment (" + (vars.empty() ? "a variable this rank does not have" : "among " + vars) + ")");
        RAD_ERR("process-per-card: rank %zu differs from rank 0 in %s; every rank must run the same model "
                "and settings", r, what.c_str());
        return RAD_E_STATE;
    }
    return RAD_OK;
}

uint32_t Engine::ppc_session_id() const {
    const ppc::Session* s = cfg_.ppc_session ? cfg_.ppc_session : ppc_session_.get();
    return s ? s->id() : 0;
}

int Engine::ppc_fault(int err, int step) {
#ifdef BRL_PPC_LIFE
    if (ppc_->home()) return ppc::session_fault(*ppc_, true, err, step);
#endif
    return life_fault(ppc_, err, step);
}

void Engine::ppc_leaving(bool failed) {
    /* The process outlives a session: only its own state, never the process-wide link's. */
    ppc::Ctl* job = ppc_->home();
    if (!job) return life_leaving(ppc_, failed);
    ppc_->set_state(failed ? ppc::kRankFailed : ppc::kRankDone);
    /* An aborted job takes the process with it: the exit bound stands down, as for a job of one. */
    if (job->aborted()) life_leaving(job, failed);
}

int Engine::ppc_start_error(int st) const {
    if (st != RAD_E_CANCELLED || !ppc_ || !ppc_->home()) return st;
    int who = -1, step = -1;
    const int fe = ppc_->follower_error(&who, &step);
    if (fe >= 0 || fe == RAD_E_CANCELLED) return st;
    RAD_ERR("process-per-card: rank %d ended the start: %s (its log has the reason)", who,
            rad_strerror(fe));
    return fe;
}

/* The leader's side of a load: its section, and every follower told. A follower's process joined
 * the session before it built this engine. */
int Engine::ppc_session_open() {
    if (cfg_.ppc_session) {
        ppc_ = cfg_.ppc_session->ctl();
        return ppc_ ? RAD_OK : RAD_E_STATE;
    }
    ppc::Ctl* job = ppc::link_ctl();
    if (!job || (int)cfg_.ppc_procs.size() != cfg_.tp) return RAD_E_STATE;
    int64_t ring = ppc::kDefaultRingBytes;
    if (const char* e = std::getenv(ppc::kEnvRingMib); e && *e)
        if (const long long v = std::atoll(e); v >= 1 && v <= 256) ring = v * ppc::kMiB;
    ppc_session_ = std::make_unique<ppc::Session>();
    RAD_TRY(ppc_session_->open(*job, cfg_.served_model_name, cfg_.ppc_text, cfg_.ppc_procs, ring,
                               cfg_.ppc_sole, cfg_.model));
    ppc_ = ppc_session_->ctl();
    return RAD_OK;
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
    if (cfg_.tp < 2 || cfg_.tp > ppc::kMaxRanks || cfg_.ppc_rank >= cfg_.tp) {
        RAD_ERR("--ppc-rank %d: a job of tp %d has no such rank (the supervisor starts the ranks, for "
                "2 to %d cards)", cfg_.ppc_rank, cfg_.tp, ppc::kMaxRanks);
        return RAD_E_INVAL;
    }
    /* libr4d's host mailboxes must live in the job's named sections (ppc3): a peer in another
     * process has no pointer to publish. Read when the first collective instance is made, which is
     * after this; set here unless the operator chose, so every rank hashes the same value below. */
#if defined(_WIN32)
    if (const char* mb = std::getenv("BRILLIANCE_MAILBOX_SECTIONS"); !mb || !*mb)
        _putenv_s("BRILLIANCE_MAILBOX_SECTIONS", "1");
    else if (!std::strcmp(mb, "0") || !std::strcmp(mb, "off")) {
        RAD_ERR("process-per-card: %s", ppc::refusal_text(ppc::Refuse::MailboxSections, { mb }).c_str());
        return RAD_E_INVAL;
    }
#endif
    if (cfg_.ppc_session || !cfg_.ppc_procs.empty()) {
        RAD_TRY(ppc_session_open());
    } else {
        if (!ppc::link_ctl()) RAD_TRY(ppc_owned_link_.start(job, cfg_.ppc_rank, cfg_.tp));
        ppc_ = ppc::link_ctl();
    }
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
    RAD_TRY(ppc_agree_config());
    RAD_INFO("process-per-card: rank %d of %d (job %s), one card in this process", cfg_.ppc_rank,
             cfg_.tp, ppc_->job().c_str());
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

/* The followers wait here for as long as the leader waits for room, which the fleet's load timeout
 * bounds; the leader's failure, the job's stop and its abort end the wait. Other models' bring-ups go on
 * meanwhile, in this process as in the leader's. */
int Engine::ppc_fleet_word(int64_t* v, int n) {
    if (!ppc_) return RAD_OK;
    const bool wait = ppc_follower();
    if (wait) bringup_pause();
    std::vector<int64_t> all((size_t)(n * cfg_.tp));
    ppc_->agree_bounded(!wait);
    const int st = ppc_->agree_all("fleet.word", v, n * (int64_t)sizeof(int64_t), all.data());
    ppc_->agree_bounded(true);
    if (wait) bringup_resume();
    if (st < 0) return st;
    std::copy_n(all.begin(), n, v);
    return RAD_OK;
}

Engine::RankLive Engine::rank_live(const Rank& r) {
    RankLive v;
    const Ctx::PassCounts pc = r.ctx.pass_counts();
    v.played         = pc.played;
    v.recorded       = pc.recorded;
    v.audited        = pc.audited;
    v.issued_unkeyed = pc.issued_unkeyed;
    v.issued_refused = pc.issued_refused;
    v.issued_first   = pc.issued_first;
    v.dispatched     = pc.dispatched;
    v.unordered      = pc.unordered;
    v.ar_calls = r.ctx.ar_calls();
    v.ar_bytes = r.ctx.ar_bytes();
    const MoverStats ms = r.mover.stats();
    v.h2d_bytes          = (int64_t)ms.h2d_bytes;
    v.d2h_bytes          = (int64_t)ms.d2h_bytes;
    v.ssd_reads          = (int64_t)ms.ssd_reads;
    v.ssd_bytes          = (int64_t)ms.ssd_bytes;
    v.ram_weights        = (int64_t)ms.ram_weights;
    v.ram_bytes          = (int64_t)ms.ram_bytes;
    v.relaid_weights     = (int64_t)ms.relaid_weights;
    v.ssd_staging_bytes  = (int64_t)ms.ssd_staging_bytes;
    v.ssd_promoted_bytes = (int64_t)ms.ssd_promoted_bytes;
    v.ssd_deposits       = (int64_t)ms.ssd_deposits;
    v.ssd_deposit_bytes  = (int64_t)ms.ssd_deposit_bytes;
    v.pool_evictions     = (int64_t)ms.pool_evictions;
    v.prefetched         = (int64_t)ms.prefetched;
    v.prefetch_bytes     = (int64_t)ms.prefetch_bytes;
    v.staged_bytes       = (int64_t)ms.staged_bytes;
    v.promotions         = (int64_t)ms.promotions;
    v.demotions          = (int64_t)ms.demotions;
    v.starved_slab       = (int64_t)ms.starved_slab;
    v.starved_pool       = (int64_t)ms.starved_pool;
    v.loan_changes       = (int64_t)ms.loan_changes;
    v.recalls_kv         = (int64_t)ms.recalls_kv;
    v.recalls_arena      = (int64_t)ms.recalls_arena;
    v.recalled_slots     = (int64_t)ms.recalled_slots;
    v.lent_bytes         = r.mover.flex_used_bytes();
    v.lent_capacity      = r.mover.flex_offered_bytes();
    v.donated            = (int64_t)ms.donated;
    v.relocated          = (int64_t)ms.relocated;
    v.stranded           = (int64_t)ms.stranded;
    const bool live = r.heat.enabled();
    if (live) {
        const HeatStats hs = r.heat.stats();
        v.stream_bytes    = (int64_t)hs.stream_bytes;
        v.routed          = (int64_t)hs.routed;
        v.routed_resident = (int64_t)hs.routed_resident;
    }
    for (size_t u = 0; u < r.plan.units.size(); ++u) {
        const MoveUnit& mu = r.plan.units[u];
        if (mu.expert < 0 || mu.layer < 0) continue;
        const Tier t = live ? r.heat.tier_published((int32_t)u) : mu.tier;
        v.units++;
        if (t == Tier::VRAM) v.units_vram++;
        else if (t == Tier::HostPinned) v.units_pinned++;
    }
    const Ctx::LinkTraffic tr = r.ctx.traffic();
    v.traffic = tr.present;
    v.ar_uncounted = (int64_t)tr.uncounted;
    for (int q = 0; q < Ctx::kTrafficRanks; ++q) v.to[q] = (int64_t)tr.to[q];
    for (int i = 0; i < Ctx::kTrafficRoutes; ++i) {
        v.route_calls[i] = (int64_t)tr.route_calls[i];
        v.route_bytes[i] = (int64_t)tr.route_bytes[i];
    }
    return v;
}

std::vector<Engine::RankLive> Engine::ranks_live() {
    std::vector<RankLive> v;
    for (const auto& r : ranks_) v.push_back(rank_live(*r));
    if (!ppc_leader()) return v;
    const uint64_t n = ppc::stat_ask(*ppc_, false);
    for (int r = 1; r < cfg_.tp; ++r) {
        RankLive o;
        int64_t raw[sizeof(RankLive) / sizeof(int64_t)];
        bool fresh = false;
        const bool got = ppc::stat_read(*ppc_, r, n, false, raw, (int)std::size(raw), 100, &fresh);
        if (got) std::memcpy(&o, raw, sizeof o);
        o.answered = got;
        o.fresh = fresh;
        v.push_back(o);
    }
    return v;
}

std::vector<ppc::CardRow> Engine::ppc_cards() const {
    std::vector<ppc::CardRow> v;
    ppc::Ctl* job = ppc_leader() && ppc_session_ ? ppc_session_->job() : nullptr;
    if (!job) return v;
    const uint64_t n = ppc::stat_ask(*job, false);
    for (size_t r = 1; r < cfg_.ppc_procs.size(); ++r) {
        ppc::CardRow c;
        int64_t raw[ppc::kCardFigures];
        if (ppc::stat_read(*job, cfg_.ppc_procs[r], n, false, raw, ppc::kCardFigures, 100))
            ppc::card_unpack(raw, &c);
        v.push_back(std::move(c));
    }
    return v;
}

/* vram_budget_resolve folds the smallest card with the largest program; folding the job's facts
 * into one the same way before it runs gives every process the split the threaded engine resolves
 * from every rank's facts, and the same split in every process. An uneven world's ranks are split
 * again after it, each from its own row. */
int Engine::ppc_job_facts(std::vector<VramFacts>* facts, std::vector<WeightFootprint>* wfs) {
    if (!ppc_) return RAD_OK;
    if (facts->size() != 1 || (wfs && wfs->size() != 1)) return RAD_E_STATE;
    int64_t kept_mib = vram_budget_headroom_mib(cfg_, 0);
    const bool named = cfg_.card_headroom_mib.count(ranks_[0]->device) != 0;
    if (named) (*facts)[0].reserve = kept_mib * ((int64_t)1 << 20);
    std::vector<VramFacts> all((size_t)cfg_.tp);
    RAD_TRY(ppc_->agree_all("plan.facts", &(*facts)[0], (int64_t)sizeof(VramFacts), all.data()));
    /* Two worlds whose ranks are split again after the common split, each from its own facts: caches
     * that cost different amounts, and cards sized by their own memory (--per-card-budget). */
    bool uneven = vram_budget_sizes_each_card(cfg_, all);
    for (const VramFacts& o : all) uneven |= o.kv_ceiling != all[0].kv_ceiling;
    if (uneven && wfs) {
        /* What the split reads of a footprint; the rest names this rank's own weights. */
        struct Row {
            int64_t statics, experts, experts_no_file, expert_layer_max, expert_unit_max, draft_experts,
                draft_experts_no_file, draft_unit_max, expert_spare, layer_unit_max, routed;
        };
        const WeightFootprint& w = (*wfs)[0];
        const Row mine = { w.statics, w.experts, w.experts_no_file, w.expert_layer_max, w.expert_unit_max,
                           w.draft_experts, w.draft_experts_no_file, w.draft_unit_max, w.expert_spare,
                           w.layer_unit_max, w.routed ? 1 : 0 };
        std::vector<Row> rows((size_t)cfg_.tp);
        RAD_TRY(ppc_->agree_all("plan.footprints", &mine, (int64_t)sizeof mine, rows.data()));
        std::vector<WeightFootprint> every(rows.size(), w);
        for (size_t i = 0; i < rows.size(); ++i) {
            if ((int)i == cfg_.ppc_rank) continue;
            const Row& o = rows[i];
            every[i] = WeightFootprint{};
            every[i].statics = o.statics;
            every[i].experts = o.experts;
            every[i].experts_no_file = o.experts_no_file;
            every[i].expert_layer_max = o.expert_layer_max;
            every[i].expert_unit_max = o.expert_unit_max;
            every[i].draft_experts = o.draft_experts;
            every[i].draft_experts_no_file = o.draft_experts_no_file;
            every[i].draft_unit_max = o.draft_unit_max;
            every[i].expert_spare = o.expert_spare;
            every[i].layer_unit_max = o.layer_unit_max;
            every[i].routed = o.routed != 0;
        }
        *wfs = std::move(every);
        vram_budget_state_reserves(cfg_, &all);
        *facts = std::move(all);
        return RAD_OK;
    }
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
    }
    ppc_card_spare_mib_ = vram_budget_fold_reserves(cfg_, all, (size_t)cfg_.ppc_rank, &f);
    if (!named && cfg_.gpu_memory_mib > 0)
        kept_mib = std::max<int64_t>(f.capacity / ((int64_t)1 << 20) - cfg_.gpu_memory_mib, 0);
    if (f.reserve >= 0 && !wfs)   /* the tables' call, which every start makes first */
        RAD_INFO("process-per-card: rank %d holds card %d and keeps %lld MiB of it free (%s); the "
                 "common split follows the card with least room after its own reserve", cfg_.ppc_rank,
                 cfg_.ppc_card >= 0 ? cfg_.ppc_card : ranks_[0]->device, (long long)kept_mib,
                 named ? "card-headroom-mib" : cfg_.gpu_memory_mib > 0 ? "--gpu-memory-mib"
                                                                       : "--gpu-headroom-mib");
    (*facts)[0] = f;
    return RAD_OK;
}

int Engine::ppc_tier_layout(PpcTier* t) {
    uint64_t h = ppc::fnv1a(nullptr, 0);
    for (const std::string& n : t->names) h = ppc::fnv1a(n.c_str(), n.size() + 1, h);
    int who = -1;
    if (const int st = ppc_->agree_equal("tier.groups", h, &who); st < 0) {
        RAD_ERR("process-per-card: rank %d caches other KV groups than rank 0", who);
        return st;
    }
    const size_t n = t->shares.size();
    std::vector<TierExec::GroupShare> all(n * (size_t)cfg_.tp);
    if (n) RAD_TRY(ppc_->agree_all("tier.shares", t->shares.data(),
                                   (int64_t)(n * sizeof(TierExec::GroupShare)), all.data()));
    std::vector<std::vector<TierExec::GroupShare>> shares;
    for (int q = 0; q < cfg_.tp; ++q)
        shares.emplace_back(all.begin() + (ptrdiff_t)(n * (size_t)q),
                            all.begin() + (ptrdiff_t)(n * (size_t)(q + 1)));
    return TierExec::slot_layout(shares, t->names, &t->layout);
}

int Engine::ppc_tier_agree(const char* tag, bool* on, const std::string& why) {
    if (!ppc_) return RAD_OK;
    struct Say { int32_t off; char why[508]; } mine{};
    mine.off = *on ? 0 : 1;
    std::snprintf(mine.why, sizeof mine.why, "%s", why.c_str());
    std::vector<Say> all((size_t)cfg_.tp);
    RAD_TRY(ppc_->agree_all(tag, &mine, (int64_t)sizeof mine, all.data()));
    for (int q = 0; q < cfg_.tp; ++q) {
        const Say& s = all[(size_t)q];
        if (!s.off) continue;
        *on = false;
        if (ppc_leader())
            RAD_WARN("kv tiers: rank %d could not set up the host tier: %.*s. It is off on every "
                     "rank: a finished conversation's KV stays in VRAM until the cache drops it", q,
                     (int)sizeof s.why - 1, s.why);
    }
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
    if (cfg_.ppc_rank == 0) mine.misc += ppc::rows_section_bytes(cfg_.tp);   /* one for the job */
#if defined(_WIN32)
    const auto cap = hb::budget(device_pin_snapshot(), {}).proc_pin_cap;
    mine.proc_cap = cap.state == hb::State::Unknown ? ppc::kUnknownRankCap : hb::to_legacy_cap(cap);
#endif
    /* An n-gram table in RAM is one copy for the job, so its memory is planned once. Windows charges a
     * section to the pins of every process that registers it, so each plans its own charge. */
    mine.pinned_now = ngram_ram_pins_;
    if (cfg_.ppc_rank == 0) mine.misc += ngram_ram_bytes_;
    /* The mailbox sections (libr4d, ppc3) are counted once, by the ledger; the host backend has
     * none. */
    /* What the ranks have taken since the supervisor read Available: the leader's word for all. */
    int64_t mapped = 0;
    rad_dev_alloc_totals(RAD_MEM_HOST_PINNED, &mine.held, nullptr);
    rad_dev_alloc_totals(RAD_MEM_HOST_MAPPED, &mapped, nullptr);
    mine.held += mapped;
    mine.before = start_allowance_.before.fresh(rad_mono_ns());
    if (mine.before < 0 && start_allowance_.before.avail >= 0)
        RAD_INFO("process-per-card: Available from before the ranks started is over %d s old, so the host "
                 "check goes by what is available now alone", (int)(kBeforeStartNs / 1000000000));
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

int Engine::ppc_agree_files() {
    if (!ppc_) return RAD_OK;
#if defined(_WIN32)
    if (bound_rank::active) return RAD_OK;   /* its identities are locked and agreed already */
#endif
    std::vector<std::string> files = {
#if defined(_WIN32)
                                       os::exe_path(),
#else
                                       "/proc/self/exe",   /* os/ is Windows only; file_stamp is 0 here */
#endif
                                       cfg_.model, cfg_.draft_model, cfg_.weight_sidecar,
                                       cfg_.prefill_model, cfg_.override_chat_template, cfg_.expert_profile };
    for (const auto& pl : reg_->plugins()) files.push_back(pl.path);
    std::vector<uint64_t> mine;
    for (const std::string& f : files) mine.push_back(f.empty() ? 0 : ppc::file_stamp(f));
    std::vector<uint64_t> n((size_t)cfg_.tp);
    const uint64_t count = files.size();
    RAD_TRY(ppc_->agree_all("ident.files.n", &count, sizeof count, n.data()));
    for (size_t r = 1; r < n.size(); ++r)
        if (n[r] != n[0]) {
            RAD_ERR("process-per-card: rank %zu loaded %llu plugins and files and rank 0 %llu; the "
                    "installation changed while the ranks started", r, (unsigned long long)n[r],
                    (unsigned long long)n[0]);
            return RAD_E_STATE;
        }
    std::vector<uint64_t> all(files.size() * (size_t)cfg_.tp);
    RAD_TRY(ppc_->agree_all("ident.files", mine.data(), (int64_t)(mine.size() * sizeof(uint64_t)), all.data()));
    for (size_t r = 1; r < n.size(); ++r)
        for (size_t i = 0; i < files.size(); ++i)
            if (all[r * files.size() + i] != all[i]) {
                RAD_ERR("process-per-card: rank %zu opened another version of %s than rank 0; the file "
                        "changed while the ranks started. Start again", r, files[i].c_str());
                return RAD_E_STATE;
            }
    return RAD_OK;
}

/* The operations that meet the other cards must be the same ones on every rank, in the same order,
 * with the same kernels: libr4d names its collective instances by the order a rank builds them, so
 * two processes that disagreed would meet the wrong sections. What a rank runs on its own card is its
 * own business, as in one process: shares differ (a padded split, a card without attention, a slice
 * another kernel suits better), and with them the operations and the kernels between the meetings.
 * After declare, before any collective runs. */
int Engine::ppc_agree_program() {
    if (!ppc_ || ranks_.empty()) return RAD_OK;
#if defined(_WIN32)
    if (const auto* launch = bound_rank::active.get(); launch &&
        (launch->phase != bound_rank::Launch::Phase::Agreed || launch->rejected.load()))
        return bound_rank::fail(*ppc_, "program before IDENT", bound_rank::Error::Incomplete);
#endif
    const Program& P = ranks_[0]->program;
    const bool trace = std::getenv("BRILLIANCE_PPC_TRACE_PROGRAM") != nullptr;
    std::string list;   /* the shared operations, for the trace of a mismatch */
    const int64_t groups = (int64_t)P.kv_groups.size();   /* the step records count them */
    uint64_t h = ppc::fnv1a(&groups, sizeof groups, 0xcbf29ce484222325ull);
    for (const OpInfo& op : P.ops) {
        /* As Ctx::freeze: the conventional all_reduce, or a row that says it meets its peers. */
        auto meets = [&](const KernelRow* row) { return row && (row->collective || op.op == "all_reduce"); };
        bool shared = false;
        for (const Band& b : op.bands)
            for (int dm = 0; dm < RAD_N_DOMAINS; ++dm) shared |= meets(b.dom[dm].row);
        if (!shared) continue;
        h = ppc::fnv1a(op.op.data(), op.op.size() + 1, h);
        for (int dm = 0; dm < RAD_N_DOMAINS; ++dm)
            for (size_t i = 0; i < op.bands.size(); ++i) {
                const KernelRow* row = op.bands[i].dom[dm].row;
                /* A kernel's rows end where the next band has another one, however the bands between
                 * were cut. */
                if (i + 1 < op.bands.size() && op.bands[i + 1].dom[dm].row == row) continue;
                const std::string nm = meets(row) ? row->plugin + ":" + (row->info && row->info->name
                                                                             ? row->info->name : "-") : "-";
                const int64_t hi = op.bands[i].hi;
                h = ppc::fnv1a(&hi, sizeof hi, h);
                h = ppc::fnv1a(nm.data(), nm.size() + 1, h);
                if (trace) list += fmt("%s%s up to %lld rows, domain %d: %s", list.empty() ? "" : "\n",
                                       op.op.c_str(), (long long)hi, dm, nm.c_str());
            }
    }
    int who = -1;
    const int st = ppc_->agree_equal("declare.program", h, &who);
    if (st < 0) {
        if (trace) RAD_INFO("process-per-card: this rank's shared operations:\n%s", list.c_str());
        if (who >= 0)
            RAD_ERR("process-per-card: rank %d's operations between the cards differ from rank 0's; the "
                    "ranks could never meet (BRILLIANCE_PPC_TRACE_PROGRAM=1 lists each rank's)", who);
    }
    return st;
}

/* serve() compares the ranks of one process itself; these are in other processes. */
int Engine::ppc_agree_kind() {
    if (!ppc_) return RAD_OK;
    const Program& p = ranks_[0]->program;
    const int64_t v[] = { p.is_generator(), p.is_audio_generator(), p.is_video_generator(),
                          p.is_shape_generator(), p.is_image_filter(), p.is_restoration(),
                          p.pooled_buf == RAD_NULL_HANDLE ? 0 : p.buffers[p.pooled_buf].decl.shape[1] };
    int who = -1;
    if (ppc_->agree_equal("serve.program", ppc::fnv1a(v, sizeof v), &who) < 0) {
        RAD_ERR("process-per-card: rank %d declared a different generator or pooled output from rank 0's",
                who);
        return RAD_E_STATE;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the leader's side */

/* A generator's pass, staged and uploaded on rank 0's card: its bytes, then the pass itself. The
 * follower's copy of the staging is this one's twin, so only what the pass wrote crosses. */
int Engine::gen_send(const RadBatch* b) {
    gen::IPassDriver::Staged s;
    std::string why = "the driver serves one rank only";
    const int st = gen_->staged(&s) ? gen::pass_record(*b, s, gen_->lora_slot(), &span_buf_, &why)
                                    : RAD_E_UNSUPPORTED;
    if (st < 0) {
        RAD_ERR("process-per-card: generator pass %d cannot be given to the other cards: %s", b->step,
                why.c_str());
        return st;
    }
    for (const gen::StagedRange& u : s.used)
        RAD_TRY(rows_send(ppc::kRowsGenStage, 0, s.host + u.off, u.bytes, u.off));
    for (size_t i = 1; i < seam_links_.size(); ++i)
        seam_links_[i]->pending.raw(ppc::kSecGenPass, span_buf_.data(), span_buf_.size());
    return RAD_OK;
}

int Engine::seam_upload() {
    if (!ppc_) {
        for (size_t i = 1; i < seam_links_.size(); ++i) seam_links_[i]->pending.upload(sched_.builds());
        return RAD_OK;
    }
    RAD_TRY(rows_media());
    if (const int st = sched_.span_record(&span_buf_); st < 0) {
        RAD_ERR("process-per-card: the build could not be recorded for the followers: %s",
                rad_strerror(st));
        return st;
    }
    for (size_t i = 1; i < seam_links_.size(); ++i)
        seam_links_[i]->pending.raw(ppc::kSecSpan, span_buf_.data(), span_buf_.size());
    return RAD_OK;
}

/* ------------------------------------------------------------------ the KV loan
 *
 * loan_tick (engine.cpp) moves the boundary between the cache and the expert slabs. In one process
 * it reads and tells every slab itself. In a job the offer rides every KV mark, and a follower
 * posts what its slab holds; ppc/loan.h says which posts the leader may act on.
 *
 * Why taking blocks back cannot leave two processes waiting for each other. The leader asks under
 * the scheduler's lock, from planning or commit, with its rank thread parked. It asks only when its
 * own share of every pass it has published is issued (seam_open_). A follower answers only from its
 * ring wait with no frame unread (Ctl::rpc_serve), so it has issued its own share of the same
 * passes. The work both then drain is complete: no collective in it lacks a side. What the leader
 * has done and not yet published (a POST's saves and acceptance) runs on one card alone. */

void Engine::seam_marks() {
    ppc::SecKvMarks m{};
    m.loan = ranks_[0]->kv.loan_tokens();
    if (ppc_) {
        m.offer = loan_.offer;
        m.offer_seq = loan_.seq;
    }
    for (size_t g = 1; g < seam_links_.size(); ++g) seam_links_[g]->pending.kv_marks(m);
}

void Engine::seam_idle() {
    if (seam_idle_ && seam_idle_offer_ == loan_.seq) return;
    seam_marks();
    seam_idle_offer_ = loan_.seq;
    if (const int st = seam_write(ppc::kCmdIdle, nullptr); st < 0 && !ppc_->aborted())
        RAD_WARN("process-per-card: the followers could not be told the engine is idle: %s", rad_strerror(st));
}

int64_t Engine::ppc_loan_held(int64_t mark) const {
    int64_t held = 0;
    for (int f = 1; f < cfg_.tp; ++f) {
        const ppc::RankStatus* s = ppc_->status(f);
        const uint64_t applied = s->applied_offer_seq.load(std::memory_order_acquire);
        held = std::max(held, loan_.bound(applied, s->loan_held.load(std::memory_order_acquire), mark));
    }
    return held;
}

int Engine::ppc_take_back(int64_t tokens) {
    if (seam_open_.load(std::memory_order_acquire)) {
        RAD_ERR("process-per-card: internal fault, not a setting: a request asked for lent cache blocks "
                "while a published pass was not yet issued on rank 0's card; the request waits");
        return RAD_E_FULL;
    }
    ++loan_log_.take_backs;
    const int64_t mark = ranks_[0]->kv.loan_tokens();
    std::vector<char> ask((size_t)cfg_.tp, 0);
    for (int f = 1; f < cfg_.tp; ++f) {
        const ppc::RankStatus* s = ppc_->status(f);
        const uint64_t applied = s->applied_offer_seq.load(std::memory_order_acquire);
        /* A slab that can reach no further than `tokens` has nothing to give back. */
        ask[(size_t)f] = loan_.bound(applied, s->loan_held.load(std::memory_order_acquire), mark) > tokens;
    }
    loan_.make(tokens);
    int st = RAD_OK;
    auto worse = [&st](int rc) {
        if (rc < 0 && (st >= 0 || st == RAD_E_FULL)) st = rc;
    };
    /* Every card at once: each drains its own work, and the request waits for the slowest. */
    const int64_t args[4] = { tokens, (int64_t)loan_.seq, 0, 0 };
    bool asked = false;
    for (int f = 1; f < cfg_.tp; ++f) {
        if (!ask[(size_t)f]) continue;
        if (const int rc = ppc_->rpc_post(f, ppc::kRpcReclaimKv, args); rc < 0) {
            ask[(size_t)f] = 0;
            worse(rc);
        } else asked = true;
    }
    Rank& lead = *ranks_[0];
    worse(rad_dev_set(lead.device));
    worse(lead.mover.reclaim(Mover::kLendKV, tokens, &lead.heat));
    /* The followers' drains wait for the leader's share of the last pass: see it run. */
    if (asked) worse(rad_stream_sync(lead.ctx.stream()));
    const uint64_t t0 = rad_mono_ns();
    for (int f = 1; f < cfg_.tp; ++f) {
        if (!ask[(size_t)f]) continue;
        int64_t v[2] = { 0, 0 };
        const int rc = ppc_->rpc_wait(f, v, ppc::take_back_left(rad_mono_ns() - t0));
        worse(rc);
        if (rc >= 0 && v[0] > tokens) worse(RAD_E_FULL);
        if (rc < 0 && rc != RAD_E_FULL && !ppc_->aborted()) {
            RAD_ERR("process-per-card: rank %d did not give back the cache's lent blocks: %s; the job "
                    "ends", f, rad_strerror(rc));
            (void)ppc_fault(rc, -1);
        }
    }
    loan_log_.wait_ms = std::max(loan_log_.wait_ms, (double)(rad_mono_ns() - t0) / 1e6);
    return st;
}

/* ---- a follower's half */

void Engine::follow_post(Rank& r) {
    ppc::RankStatus* s = ppc_->status(r.index);
    const int64_t held = r.mover.loan_held(Mover::kLendKV);
    loan_log_.most_held = std::max(loan_log_.most_held, held);
    /* The figure first: the leader reads the number, then the figure. */
    s->loan_held.store(held, std::memory_order_release);
    s->applied_offer_seq.store(loan_seen_.applied, std::memory_order_release);
}

void Engine::follow_offer(Rank& r, int64_t offer, uint64_t seq) {
    (void)r.mover.set_loan(Mover::kLendKV, offer);
    loan_seen_.applied = seq;
    ++loan_log_.offers;
    follow_post(r);
}

int Engine::follow_take_back(Rank& r, int64_t tokens, uint64_t seq, int64_t* held) {
    RAD_TRY(rad_dev_set(r.device));
    const int st = r.mover.reclaim(Mover::kLendKV, tokens, &r.heat);
    if (st >= 0 && tokens < r.kv.loan_tokens()) (void)r.kv.set_loan(tokens);
    if (loan_seen_.newer(seq)) loan_seen_.applied = seq;
    ++loan_log_.take_backs;
    follow_post(r);
    *held = r.mover.loan_held(Mover::kLendKV);
    return st;
}

void Engine::ppc_log_moves(const Rank& r) const {
    if (!r.heat.enabled() && !lending_) return;
    const MoverStats m = r.mover.stats();
    RAD_INFO("process-per-card: rank %d moved experts: %llu to the card, %llu off it; the cache's "
             "loan: %llu offers, at most %lld tokens held, %llu idle fills, taken back %llu times",
             r.index, (unsigned long long)m.promotions, (unsigned long long)m.demotions,
             (unsigned long long)loan_log_.offers, (long long)loan_log_.most_held,
             (unsigned long long)loan_log_.fills, (unsigned long long)loan_log_.take_backs);
}

int Engine::ppc_gather_ids(std::vector<std::vector<std::vector<int32_t>>>* ids) {
    /* One rank's ids as [layers, then each layer's count and ids], padded to the longest rank's. */
    std::vector<int32_t> mine;
    const auto& layers = ids->front();
    mine.push_back((int32_t)layers.size());
    for (const auto& row : layers) {
        mine.push_back((int32_t)row.size());
        mine.insert(mine.end(), row.begin(), row.end());
    }
    int64_t n = (int64_t)mine.size();
    RAD_TRY(ppc_agree_max("stats.ids_size", &n));
    mine.resize((size_t)n, 0);
    std::vector<int32_t> all((size_t)(n * cfg_.tp));
    RAD_TRY(ppc_->agree_all("stats.ids", mine.data(), n * (int64_t)sizeof(int32_t), all.data()));
    ids->assign((size_t)cfg_.tp, {});
    for (int q = 0; q < cfg_.tp; ++q) {
        const int32_t* p = all.data() + (size_t)q * (size_t)n;
        const int32_t* const end = p + n;
        int32_t count = *p++;
        for (; count > 0 && p < end; --count) {
            const int64_t k = *p++;
            if (k < 0 || k > end - p) return RAD_E_STATE;
            (*ids)[(size_t)q].emplace_back(p, p + k);
            p += k;
        }
        if (count) return RAD_E_STATE;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the prefix cache's host tier
 *
 * Rank 0 decides, as in one process: which entries are copied out, into which slots, and which
 * blocks a restore takes. A follower moves its own shard of the same blocks to or from the same
 * slots of its own arena (TierExec, `own_arena`), on its own streams, and posts how that went in
 * its status words. A copy counts as made, and a restore as back, only when every rank's has. */

/* The rule of ppc_take_back, for the same reason: a follower's transfer waits for its own passes, and
 * a pass whose leader's share is not issued may never finish there. */
bool Engine::ppc_may_wait(const char* what) {
    if (!ppc_) return true;
    if (ppc_->aborted()) return false;
    if (!seam_open_.load(std::memory_order_acquire)) return true;
    RAD_ERR("process-per-card: internal fault, not a setting: %s asked for the other cards while a "
            "published pass was not yet issued on rank 0's card; it is not made", what);
    return false;
}

int Engine::ppc_tier_send(uint16_t tag, const std::vector<TierJob>& jobs, size_t n, uint64_t batch,
                          bool async) {
    std::vector<const TierJob*> go;
    for (size_t i = 0; i < n; ++i) if (!jobs[i].blocks.empty()) go.push_back(&jobs[i]);
    const size_t ids = go.empty() ? 0 : go[0]->blocks.size();
    const size_t most = std::max<size_t>(1, ppc::kTierSectionBytes / (4 * (1 + ids)));
    std::vector<int32_t> rows;
    int st = RAD_OK;
    for (size_t at = 0; st >= 0; at += most) {
        ppc::SecTier t{};
        t.batch = batch;
        t.n_jobs = (uint32_t)std::min(most, go.size() - at);
        t.n_blocks = (uint32_t)ids;
        t.more = at + t.n_jobs < go.size();
        t.async = async;
        rows.clear();
        for (size_t i = at; i < at + t.n_jobs; ++i) {
            if (go[i]->blocks.size() != ids) return RAD_E_STATE;
            rows.push_back(go[i]->host_slot);
            rows.insert(rows.end(), go[i]->blocks.begin(), go[i]->blocks.end());
        }
        /* The blocks may have come back from the loan for this: the follower's pool first. */
        seam_marks();
        for (size_t g = 1; g < seam_links_.size(); ++g) seam_links_[g]->pending.tier(tag, t, rows.data());
        st = seam_write(ppc::kCmdPost, nullptr);
        if (!t.more) break;
    }
    /* A follower that has part of a batch, or none where another has it, holds other bytes than the
     * leader's index says: the job cannot go on. */
    if (st < 0 && !ppc_->aborted()) {
        RAD_ERR("process-per-card: a host-tier batch could not be sent to every rank: %s; the job ends",
                rad_strerror(st));
        (void)ppc_fault(st, -1);
    }
    return st;
}

int Engine::ppc_tier_ask(uint32_t what, uint64_t number) {
    ppc::SecTierWait w{};
    w.what = what;
    w.number = number;
    for (size_t g = 1; g < seam_links_.size(); ++g)
        seam_links_[g]->pending.raw(ppc::kSecTierWait, &w, sizeof w);
    const int st = seam_write(ppc::kCmdPost, nullptr);
    if (st < 0 && !ppc_->aborted()) (void)ppc_fault(st, -1);
    return st;
}

int Engine::ppc_tier_wait(int f, std::atomic<uint64_t> ppc::RankStatus::*word, uint64_t number,
                          uint32_t* jobs) {
    const std::atomic<uint64_t>& w = ppc_->status(f)->*word;
    const uint64_t t0 = rad_mono_ns();
    for (int spin = 0;; ++spin) {
        const ppc::TierWord t = ppc::TierWord::of(w.load(std::memory_order_acquire));
        if (const int st = t.about(number); st != 0) {
            if (jobs) *jobs = t.jobs;
            return st > 0 ? 1 : RAD_E_DEVICE;
        }
        if (ppc_->aborted()) return RAD_E_CANCELLED;
        if (rad_mono_ns() - t0 > (uint64_t)kPpcRingWaitMs * 1000000ull) {
            RAD_ERR("process-per-card: rank %d did not finish a host-tier transfer in %u s; the job "
                    "ends", f, kPpcRingWaitMs / 1000);
            (void)ppc_fault(RAD_E_STATE, -1);
            return RAD_E_STATE;
        }
        if (spin < 2000) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

int Engine::tier_copy_state(size_t i, bool wait) {
    if (i < ranks_.size())
        return wait ? ranks_[i]->tierx.wait_copy() : ranks_[i]->tierx.copy_state();
    if (wait) return ppc_tier_wait((int)i, &ppc::RankStatus::tier_copy, tier_copy_no_, nullptr);
    const int st = ppc::TierWord::of(ppc_->status((int)i)->tier_copy.load(std::memory_order_acquire))
                       .about(tier_copy_no_);
    return st < 0 ? RAD_E_DEVICE : st;
}

int Engine::tier_restore_state(size_t i, uint32_t* jobs) {
    if (i < ranks_.size()) return ranks_[i]->tierx.restore_state();
    if (!tier_restore_sent_) return 1;
    const ppc::TierWord t =
        ppc::TierWord::of(ppc_->status((int)i)->tier_restore.load(std::memory_order_acquire));
    const int st = t.about(tier_restore_no_);
    if (st > 0) *jobs = std::min(*jobs, t.jobs);
    return st < 0 ? RAD_E_DEVICE : st;
}

/* A follower looks at its transfers after each record and every 50 ms without one. An engine with
 * no steps sends none, so once rank 0's own transfer has landed the leader sends one to look. */
void Engine::ppc_tier_nudge(uint64_t now_ns) {
    if (!ppc_leader() || now_ns - tier_nudge_ns_ < 1000000ull || !ppc_may_wait("a poll")) return;
    tier_nudge_ns_ = now_ns;
    (void)ppc_tier_ask(ppc::kTierPoll, 0);
}

void Engine::ppc_restore(std::vector<TierJob>& jobs, bool async, std::vector<char>* ok) {
    Rank& lead = *ranks_[0];
    ok->assign(jobs.size(), 0);
    if (!ppc_may_wait("a restore")) return;
    lead.tierx.reserve_restore(jobs);
    size_t m = 0;
    while (m < jobs.size() && !jobs[m].blocks.empty()) ++m;
    tier_restore_sent_ = m > 0;
    if (!m) return;
    ++tier_restore_no_;
    if (ppc_tier_send(ppc::kSecTierRestore, jobs, m, tier_restore_no_, async) < 0) return;
    (void)lead.tierx.issue_restore(jobs, async ? nullptr : lead.ctx.stream(), ok, nullptr,
                                   /*reserved=*/true);
    if (async) return;   /* poll_restore_locked reads the answers */
    /* What came back everywhere. The followers' compute streams wait for their own transfers, so
     * this waits for the enqueue alone. */
    uint32_t all = (uint32_t)m;
    for (int f = 1; f < cfg_.tp; ++f) {
        uint32_t n = 0;
        if (ppc_tier_wait(f, &ppc::RankStatus::tier_restore, tier_restore_no_, &n) < 0) n = 0;
        all = std::min(all, n);
    }
    for (size_t i = all; i < ok->size(); ++i) (*ok)[i] = 0;
}

int Engine::ppc_drain_tiers() {
    if (!ppc_leader() || seam_links_.empty()) return RAD_OK;
    if (!ppc_may_wait("a drain")) return ppc_->aborted() ? RAD_E_CANCELLED : RAD_E_STATE;
    ++tier_drain_no_;
    RAD_TRY(ppc_tier_ask(ppc::kTierDrain, tier_drain_no_));
    int st = RAD_OK;
    for (int f = 1; f < cfg_.tp; ++f) {
        const int rc = ppc_tier_wait(f, &ppc::RankStatus::tier_drain, tier_drain_no_, nullptr);
        if (rc >= 0) continue;
        RAD_ERR("KV ownership handoff: rank %d transfer did not drain: %s", f, rad_strerror(rc));
        if (st >= 0) st = rc;
    }
    return st;
}

/* ---- a follower's half */

int Engine::follow_tier(Rank& r, const ppc::CmdSection& s) {
    ppc::RankStatus* const me = ppc_->status(r.index);
    if (s.tag == ppc::kSecTierWait) {
        ppc::SecTierWait w{};
        if (!ppc::read_pod(s, &w) || w.what > ppc::kTierDrain) return RAD_E_STATE;
        if (w.what != ppc::kTierDrain) {
            follow_tier_post(r, w.what == ppc::kTierLandCopy);
            return RAD_OK;
        }
        const int st = r.tierx.quiesce();
        me->tier_drain.store(ppc::TierWord::pack(w.number, st < 0 ? -1 : 1), std::memory_order_release);
        return RAD_OK;
    }
    ppc::SecTier t{};
    std::vector<int32_t> rows;
    if (!ppc::read_tier(s, &t, &rows)) return RAD_E_STATE;
    const bool copy = s.tag == ppc::kSecTierCopy;
    if (t.batch != (copy ? follow_copy_no_ : follow_restore_no_) + 1) return RAD_E_STATE;
    const int32_t* p = rows.data();
    for (uint32_t i = 0; i < t.n_jobs; ++i, p += 1 + t.n_blocks) {
        TierJob j;
        j.kind = copy ? TierJob::Kind::WriteBack : TierJob::Kind::ToDevice;
        j.host_slot = p[0];
        /* The key only pairs a slot's copy with its restores (RADIANCE_DEBUG_TIER_VERIFY). */
        j.key.hi = 1;
        j.key.lo = (uint64_t)(uint32_t)p[0];
        j.blocks.assign(p + 1, p + 1 + t.n_blocks);
        follow_jobs_.push_back(std::move(j));
    }
    if (t.more) return RAD_OK;
    std::vector<TierJob> jobs;
    jobs.swap(follow_jobs_);
    RadStream const compute = r.ctx.stream();
    if (copy) {
        follow_copy_no_ = t.batch;
        const int st = r.tierx.issue_copy(jobs, compute);
        follow_copy_out_ = st >= 0;
        if (st < 0) me->tier_copy.store(ppc::TierWord::pack(t.batch, -1), std::memory_order_release);
        follow_tier_post(r, false);
        return RAD_OK;
    }
    follow_restore_no_ = t.batch;
    std::vector<char> ok;
    if (t.async && r.tierx.order_after(compute) < 0) {
        me->tier_restore.store(ppc::TierWord::pack(t.batch, -1), std::memory_order_release);
        return RAD_OK;
    }
    (void)r.tierx.issue_restore(jobs, t.async ? nullptr : compute, &ok);
    follow_restored_ = (uint32_t)(std::find(ok.begin(), ok.end(), 0) - ok.begin());
    if (t.async) {
        follow_restore_out_ = true;
        follow_tier_post(r, false);
    } else {
        me->tier_restore.store(ppc::TierWord::pack(t.batch, 1, follow_restored_),
                               std::memory_order_release);
    }
    return RAD_OK;
}

void Engine::follow_tier_post(Rank& r, bool wait_copy) {
    ppc::RankStatus* const me = ppc_->status(r.index);
    if (follow_copy_out_) {
        const int st = wait_copy ? r.tierx.wait_copy() : r.tierx.copy_state();
        if (st != 0) {
            follow_copy_out_ = false;
            me->tier_copy.store(ppc::TierWord::pack(follow_copy_no_, st > 0 ? 1 : -1),
                                std::memory_order_release);
        }
    }
    if (follow_restore_out_) {
        const int st = r.tierx.restore_state();
        if (st != 0) {
            follow_restore_out_ = false;
            me->tier_restore.store(ppc::TierWord::pack(follow_restore_no_, st > 0 ? 1 : -1,
                                                       follow_restored_), std::memory_order_release);
        }
    }
}

/* ---- a saved prefix cache (--prefix-cache-save) */

int Engine::ppc_prefix_send(bool load, const PrefixCache::SlotList& l) {
    if (!ppc_may_wait("a saved cache")) return ppc_->aborted() ? RAD_E_CANCELLED : RAD_E_STATE;
    std::vector<int32_t> slots = l.ents;
    slots.insert(slots.end(), l.cks.begin(), l.cks.end());
    ++prefix_file_no_;
    const size_t most = ppc::kTierSectionBytes / sizeof(int32_t);
    int st = RAD_OK;
    for (size_t at = 0; st >= 0; at += most) {
        ppc::SecPrefixFile f{};
        f.number = prefix_file_no_;
        f.set = l.set;
        f.load = load;
        f.n = (uint32_t)std::min(most, slots.size() - at);
        f.ents = (uint32_t)l.ents.size();
        f.more = at + f.n < slots.size();
        for (size_t g = 1; g < seam_links_.size(); ++g)
            seam_links_[g]->pending.prefix_file(f, slots.data() + at);
        st = seam_write(ppc::kCmdPost, nullptr);
        if (!f.more) break;
    }
    if (st < 0 && !ppc_->aborted()) (void)ppc_fault(st, -1);
    return st;
}

/* As long as the disks take, as in one process: a rank that died or failed ends the job, which ends
 * this. */
int Engine::ppc_prefix_wait(int* who) {
    int st = RAD_OK;
    for (int f = 1; f < cfg_.tp; ++f) {
        const std::atomic<uint64_t>& w = ppc_->status(f)->prefix_file;
        int got = 0;
        while (!(got = ppc::TierWord::of(w.load(std::memory_order_acquire)).about(prefix_file_no_))) {
            if (ppc_->aborted()) { *who = f; return RAD_E_CANCELLED; }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (got < 0 && st >= 0) { *who = f; st = RAD_E_IO; }
    }
    return st;
}

int Engine::ppc_prefix_write(const std::string& path, const PrefixCache::SaveSnapshot& snap,
                             PrefixCache::FileStats* st) {
    const int own = PrefixCache::write_save(path, snap, st);
    int who = -1;
    const int rest = ppc_prefix_wait(&who);
    if (rest < 0)
        RAD_WARN("prefix cache: rank %d could not write its share of %s; the next start will be cold",
                 who, path.c_str());
    return own < 0 ? own : rest;
}

int Engine::follow_prefix_file(Rank& r, const ppc::CmdSection& s) {
    ppc::SecPrefixFile f{};
    if (!ppc::read_prefix_file(s, &f, &follow_slots_)) return RAD_E_STATE;
    if (f.more) return RAD_OK;
    PrefixCache::SlotList l;
    l.set = f.set;
    l.ents.assign(follow_slots_.begin(), follow_slots_.begin() + f.ents);
    l.cks.assign(follow_slots_.begin() + f.ents, follow_slots_.end());
    follow_slots_.clear();
    /* The copies rank 0 counts as made were made here too; the snapshots' may still be on their way. */
    RAD_TRY(r.ctx.quiesce());
    RAD_TRY(r.tierx.quiesce());
    if (follow_file_.joinable()) follow_file_.join();
    /* Rank 0 holds the slots until every rank has answered, so the steps go on meanwhile. */
    follow_file_ = std::thread([this, &r, l = std::move(l), load = f.load != 0, number = f.number,
                                id = prefix_file_identity()] {
        EngineScope es(owner_, cfg_.served_model_name.c_str());
        const std::string path = cfg_.prefix_cache_save + ".rank" + std::to_string(r.index);
        const auto stop = [this] { return ppc_->aborted(); };
        const uint64_t t0 = rad_mono_ns();
        int64_t bytes = 0;
        const int st = id.empty() ? RAD_E_UNSUPPORTED
                     : load ? PrefixCache::read_share(path, id, l, r.tiers.arena(), ck_store_.mem_arena(),
                                                      stop, &bytes)
                            : PrefixCache::write_share(path, id, l, r.tiers.arena(), ck_store_.mem_arena(),
                                                       stop, &bytes);
        if (st >= 0)
            RAD_INFO("process-per-card: rank %d %s its share of the prefix cache, %s in %.1f s (%s)",
                     r.index, load ? "loaded" : "saved", humanb(bytes).c_str(),
                     (double)(rad_mono_ns() - t0) * 1e-9, path.c_str());
        else
            RAD_WARN("process-per-card: rank %d could not %s its share of the prefix cache: %s (%s)",
                     r.index, load ? "load" : "save", rad_strerror(st), path.c_str());
        ppc_->status(r.index)->prefix_file.store(ppc::TierWord::pack(number, st < 0 ? -1 : 1),
                                                 std::memory_order_release);
    });
    return RAD_OK;
}

void Engine::ppc_log_tier(const Rank& r) const {
    if (!r.tierx.enabled()) return;
    const TierExec::Stats& s = r.tierx.stats();
    RAD_INFO("process-per-card: rank %d host tier: %lld transfers of %lld entries, %s to host memory, "
             "%s back", r.index, (long long)s.passes, (long long)s.jobs, humanb(s.bytes_out).c_str(),
             humanb(s.bytes_in).c_str());
}

void Engine::ppc_stop_followers() {
    if (!ppc_leader()) return;
    if (!ranks_.empty()) ppc_log_moves(*ranks_[0]);
    if (loan_log_.take_backs)
        RAD_INFO("process-per-card: after rank 0's own card had finished, a request waited at most "
                 "%.1f ms for the other cards to give lent cache blocks back", loan_log_.wait_ms);
    if (!ranks_.empty()) ppc_log_tier(*ranks_[0]);
    const int ls = loop_status_.load(std::memory_order_acquire);
    if (ls < 0) {
        /* The step loop failed: the job aborts, naming the leader (or the follower whose error
         * the leader read, which set the word first). */
        (void)ppc_fault(ls, -1);
        ppc_leaving(true);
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
    ppc_leaving(false);
}

/* ------------------------------------------------------------------ a follower */

const RadBatch* Engine::follower_batch() const {
    return greplica_ ? greplica_batch_ : fbuild_ ? fbuild_->batch_for(0) : nullptr;
}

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
    RAD_TRY(life_test_fail(index, ppc::kFollowStep));
    /* As serve() decides it: neither kind reuses a prefix. */
    const bool generator = r.program.is_pass_driven();
    if (r.program.pooled_buf != RAD_NULL_HANDLE || generator) cfg_.prefix_cache = false;
    RAD_TRY(ppc_agree_kind());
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
    if (generator) {
        /* The leader's driver has no builder; what it stages lands in a slab of the same size. */
        int64_t slab = 0;
        RAD_TRY(ppc_agree_max("serve.gen_stage", &slab));
        greplica_ = std::make_unique<gen::Replica>();
        RAD_TRY(greplica_->init(slab, r.device, r.ctx.stream()));
        RAD_INFO("process-per-card: rank %d takes the generator's passes in %s of pinned memory and as "
                 "much on its card", index, humanb(slab).c_str());
    } else {
    /* This rank's replica of rank 0's builder: the same carve and ring on this card. */
        KVGeom kg = KVGeom::of(r.program.kv_groups);
        for (size_t i = 0; i < kg.g.size(); ++i) {
            const int64_t w = r.kv.state_index_width((int32_t)i);
            if (w > 0) kg.g[i].sidx_width = w;
        }
        rank_stream_views_.assign(1, {});
        for (size_t g = 0; g < r.program.kv_groups.size(); ++g)
            rank_stream_views_[0].push_back(r.kv.stream_view((int32_t)g));
        std::vector<BatchBuilder::RankIO> rio;
        rio.push_back({ r.device, r.ctx.stream(), &r.program, r.pools.kv().base(),
                        rank_stream_views_[0].data() });
        fbuild_ = std::make_unique<BatchBuilder>();
        RAD_TRY(fbuild_->init(r.program, cfg_, geo_, kg, rio));
        fbuild_->set_cvec_cast(&cvec_cast_);
    }
    {
        /* The leader's stager threshold is the largest of every rank's (Engine::serve). */
        int64_t stage_rows = r.stager.enabled() ? r.stager.min_rows() : 0;
        RAD_TRY(ppc_agree_max("serve.stage_rows", &stage_rows));
    }
    RAD_TRY(ckpt_stage_open());
    r.sampler.attach_vocab(vocab_view_.get());
    if (const int xs = xstats_open(); xs < 0) return xs;
    if (const int ss = seam_init(); ss < 0) return ss;
    /* The checkpoint stage: rank 0's records name its slots on every rank (audit KV10). Each rank
     * lays out its own share of a slot, which an uneven world's differ in. */
    {
        const std::vector<int64_t> empty;
        const auto& offsets = ck_stage_off_.empty() ? empty : ck_stage_off_[0];
        const auto& layer_bytes = ck_stage_lb_.empty() ? empty : ck_stage_lb_[0];
        const uint64_t n[2] = { offsets.size(), layer_bytes.size() };
        const uint64_t h = ppc::fnv1a(n, sizeof n);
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
    ppc::StatPoster figures;
    figures.start(ppc_, [&r](int64_t* v, bool) {
        const RankLive l = rank_live(r);
        std::memcpy(v, &l, sizeof l);
    });

    ppc::CmdView view;
    std::vector<ppc::SecClear> clears;
    std::vector<ppc::Ckpt> cks;
    std::vector<int32_t> snap;
    uint64_t passes = 0, packets = 0;
    int rc = RAD_OK;
    auto fail = [&](int st, int step) {
        rc = ppc_fault(st, step);
    };
    /* Between steps: neither a pass nor its sampler is half applied. */
    bool between = true;
    /* From an IDLE record to the next record: fill the lent slots, at loan_tick's pace. */
    bool fill = false;
    uint64_t fill_ns = 0;
    auto idle = [&] {
        (void)ppc_->rpc_serve([&](int32_t verb, const int64_t* a, int64_t* v) -> int {
            switch (verb) {
            case ppc::kRpcPing:  return RAD_OK;
            case ppc::kRpcDrain: return rad_stream_sync(r.ctx.stream());
            case ppc::kRpcKept:  return kept_serve(a, v);
            case ppc::kRpcReclaimKv: {
                if (!between) return RAD_E_STATE;
                const int st = follow_take_back(r, a[0], (uint64_t)a[1], &v[0]);
                if (st < 0 && st != RAD_E_FULL) {
                    RAD_ERR("rank %d: giving the cache's lent blocks back: %s", index, rad_strerror(st));
                    fail(st, -1);
                }
                return st;
            }
            default:             return RAD_E_UNSUPPORTED;
            }
        });
        follow_tier_post(r, false);
        if (!between || ppc_->aborted()) return;
        r.ctx.ct_idle();
        const uint64_t now = rad_mono_ns();
        if (!fill || now - fill_ns < 100000000ull) return;
        fill_ns = now;
        ++loan_log_.fills;
        if (const int st = r.mover.idle_tick(&r.heat); st < 0) {
            const char* why = rad_dev_last_error();
            RAD_WARN("rank %d (device %d): filling the lent slots while idle: %s%s%s", index, r.device,
                     rad_strerror(st), why && *why ? ": " : "", why && *why ? why : "");
        }
        follow_post(r);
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
            if (rc >= 0) rc = st;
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
        fill = h.kind == ppc::kCmdIdle;
        st = seam_sections(r, index, view, &clears, &cks, &snap);
        follow_tier_post(r, false);
        ppc_->ring_done();
        ppc_cmd_seq_ = h.seq;
        ppc_->status(index)->cmd_seq.store(h.seq, std::memory_order_release);
        if (h.kind < 7) seam_kinds_[h.kind].fetch_add(1, std::memory_order_relaxed);
        if (st < 0) { fail(st, h.step); break; }
        if (h.kind == ppc::kCmdStop) break;
        if (h.kind == ppc::kCmdPost || h.kind == ppc::kCmdIdle) continue;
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
        if (xstats_ && h.kind != ppc::kCmdSampler && b->enc == 0)
            if (XsTally* xs = xstats_->tally(index)) xs->issued(*b);
        if (h.kind != ppc::kCmdSampler && b->draft_pass == 0 && r.heat.enabled()) {
            if (xs_early_publish_) (void)r.mover.publish_landed(&r.heat);
            if (r.mover.pacing()) r.mover.pace_begin(r.ctx.n_route_layers());
        }
        if (generator) r.ctx.set_gen_lora_slot(greplica_->lora_slot());
        int s = h.kind == ppc::kCmdSampler ? RAD_OK : r.ctx.run_step(b);
#if defined(_WIN32)
        binding.check("model");
#endif
        if (s < 0) RAD_ERR("rank %d step %d: %s", index, b->step, r.ctx.step_error());
        /* As gen_loop: each pass is drained before the next is staged. */
        if (generator && s >= 0 && (s = greplica_->done()) < 0)
            RAD_ERR("rank %d: generator pass %d: the device failed: %s", index, b->step, rad_strerror(s));
        ++passes;
        if (b->n_out > 0 && h.kind != ppc::kCmdModel) {
            /* The leader writes this step's packet before its gate opens; it is the next frame. */
            between = false;
            st = ppc_->ring_next(&src, &type, &n, 0, idle);
            between = true;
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
            if (s >= 0 && !skip) s = keep_issue(r, b->step);
            if (s >= 0 && !skip && b->draft_pass == 0) s = issue_think_exit_rows(r);
            if (b->draft_pass == 0) think_exit_rows_.clear();
            if (s >= 0 && !skip) {
                s = r.sampler.run(&r.ctx, r.program.logits_buf, r.tok_buf);
                if (s < 0) RAD_ERR("rank %d step %d: sampler: %s", index, b->step, rad_strerror(s));
            }
        }
        if (s >= 0 && b->draft_pass == 0 && h.kind != ppc::kCmdModel) {
            tiering_dispatch(r, b->step, b->n_tok > b->n_seq);
            if (lending_) follow_post(r);
            /* A follower cannot invalidate the leader's requests locally. Signal the
             * failed step through the job instead of ignoring missing expert rows. */
            if (r.ctx.ct_poll()) s = RAD_E_DEVICE;
            profile_tick(r, b->step);
        }
        if (s < 0) { fail(s, h.step); break; }
    }
    lora_follow_join();
    if (follow_file_.joinable()) follow_file_.join();
    /* Sync the primary stream here. The gate watch stays armed through all lanes in ~Engine. */
    (void)rad_stream_sync(r.ctx.stream());
    std::string kinds;
    for (int k = 0; k < 7; ++k)
        if (const uint64_t c = seam_kinds_[k].load(std::memory_order_relaxed))
            kinds += fmt("%s%s %llu", kinds.empty() ? "" : ", ", ppc::cmd_kind_name(k),
                         (unsigned long long)c);
    std::string secs;
    for (int t = 1; t < ppc::kSecTags; ++t)
        if (const uint64_t c = seam_applied_[t].load(std::memory_order_relaxed))
            secs += fmt("%s%s %llu", secs.empty() ? "" : ", ", ppc::sec_tag_name(t),
                        (unsigned long long)c);
    RAD_INFO("process-per-card: rank %d leaves: %llu passes, %llu sampler packets, records %s; "
             "sections applied %s", index, (unsigned long long)passes, (unsigned long long)packets,
             kinds.empty() ? "none" : kinds.c_str(), secs.empty() ? "none" : secs.c_str());
    ppc_log_moves(r);
    xstats_close(rc >= 0 || rc == RAD_E_CANCELLED);
    ppc_log_tier(r);
    ppc_leaving(rc < 0 && rc != RAD_E_CANCELLED);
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
