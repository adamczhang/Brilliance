/* scheduler.cpp -- one decision per step. See scheduler.h for the shape and spec §7.1 for why.
 */
#include "scheduler.h"
#include "rad_gdn_anchor.h"
#include "rad_gdp_anchor.h"
#include "mem/parcel.h"
#include "mm/processor.h"

#include "server/sink.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>

namespace rad {

/* Microseconds on the monotonic clock, for the live request table only; the step path keeps its
 * own steady_clock points. */
static int64_t mono_us() { return (int64_t)(rad_mono_ns() / 1000u); }

/* Reclaiming KV from the prefix cache for a request: at most kEvictRounds rounds of
 * kEvictBlocks blocks each. Bounded, because an unbounded loop on the scheduler thread stalls the
 * server silently; batched, so a large shortfall does not walk the LRU list block by block. */
static constexpr int kEvictRounds = 256;
static constexpr int kEvictBlocks = 256;

/* ------------------------------------------------------------------ ordering */
/* Priority first, then arrival. A preempted request keeps its original arrival number, so it
 * re-enters at the front of its priority class instead of the back. */
bool Scheduler::ahead_of(int32_t a, int32_t b) const {
    const SchedReq& x = *reqs_[(size_t)a];
    const SchedReq& y = *reqs_[(size_t)b];
    if (x.req->priority != y.req->priority) return x.req->priority > y.req->priority;
    return x.arrival < y.arrival;
}

bool Scheduler::waits_ahead_of(int32_t a, int32_t b) const {
    if (!throughput()) return ahead_of(a, b);
    const SchedReq& x = *reqs_[(size_t)a];
    const SchedReq& y = *reqs_[(size_t)b];
    if (x.req->priority != y.req->priority) return x.req->priority > y.req->priority;
    if (x.aged != y.aged) return x.aged > y.aged;
    if (x.aged) {
        if (x.wait_since_us() != y.wait_since_us()) return x.wait_since_us() < y.wait_since_us();
    } else if (x.cost != y.cost) {
        return x.cost < y.cost;
    }
    return x.arrival < y.arrival;
}

void Scheduler::unscore(SchedReq& s) const {
    s.cost = s.req ? s.seq_len() : 0;
    s.scored_us = 0;
    s.aged = 0;
}

/* A request is rescored this often at most, and this many stale ones a step: a lookup hashes the
 * whole prompt, and host time on the step path is GPU idle time. An unscored request is always
 * scored, so a new arrival is placed by its real cost before the walk that could admit it. */
static constexpr int64_t kRescoreUs    = 500000;
static constexpr int     kRescoreStale = 4;
/* A token the idle tiers restore costs this fraction of one prefilled: a host-to-card copy against
 * a pass through every layer. */
static constexpr int64_t kRestoreDiv   = 8;

void Scheduler::score_waiting() {
    if (!throughput() || waiting_.size() < 2) return;   /* one waiter has no order to keep */
    const int64_t now = mono_us();
    const int64_t max_wait_us = cfg_.sched_max_wait_ms * 1000;
    auto score = [&](SchedReq& s) {
        const Request& r = *s.req;
        const int64_t len = s.seq_len();
        int64_t done = r.n_computed, off = 0;
        /* Media keys are read off encoded items: one still waiting for the encoder scores as
         * cold until it is rescored. */
        const bool encoded = !r.media ||
            std::all_of(r.media->items.begin(), r.media->items.end(),
                        [](const mm::Placed& p) { return !p.item || p.item->encoded; });
        if (cfg_.prefix_cache && pc_ && r.n_computed == 0 && encoded) {
            const CacheHit h = pc_->probe(r, &off);
            int64_t hit = h.n_attn_tokens;
            /* As admit_one adopts it: the linear layers replay from the last checkpoint. */
            if (geo_.checkpoints() && h.n_linear_tokens < hit) hit = h.n_linear_tokens;
            done = std::max<int64_t>(done, hit);
        }
        off = std::clamp<int64_t>(off, 0, std::max<int64_t>(len - done, 0));
        s.cost = std::max<int64_t>(len - done - off, 0) + off / kRestoreDiv;
        s.scored_us = now;
    };
    int stale = 0;
    /* Oldest score first among the stale, so a long queue is rescored in turn. */
    for (int pass = 0; pass < 2; ++pass) {
        for (int32_t slot : waiting_) {
            SchedReq& s = *reqs_[(size_t)slot];
            if (!s.req) continue;
            if (pass == 0) {
                if (s.scored_us == 0) score(s);
            } else if (stale < kRescoreStale && now - s.scored_us >= kRescoreUs) {
                score(s);
                ++stale;
            }
        }
    }
    for (int32_t slot : waiting_) {
        SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req || s.aged == 2) continue;
        /* An overdue preempted prefill goes first too, as it does in arrival order: the step
         * forces a victim off for it (step(), preempt_wait_overdue), and that victim, its prompt
         * just published, is the cheapest request in the queue. Ordered by cost it would take the
         * room straight back, be forced off again, and the two would trade places forever. */
        if (preempt_wait_overdue(s)) {
            s.aged = 2;
            continue;
        }
        if (!s.aged && now - s.wait_since_us() >= max_wait_us) {
            s.aged = 1;
            RAD_DEBUG("sched: request %llu waited %lld ms, past --sched-max-wait-ms; it goes "
                      "first in its priority", (unsigned long long)s.req->id,
                      (long long)((now - s.wait_since_us()) / 1000));
        }
    }
    std::stable_sort(waiting_.begin(), waiting_.end(),
                     [&](int32_t a, int32_t b) { return waits_ahead_of(a, b); });
}

void Scheduler::queue_insert(std::vector<int32_t>& q, int32_t slot) {
    const bool waiting = &q == &waiting_;
    if (waiting && throughput()) unscore(*reqs_[(size_t)slot]);
    auto it = std::lower_bound(q.begin(), q.end(), slot, [&](int32_t a, int32_t b) {
        return waiting ? waits_ahead_of(a, b) : ahead_of(a, b);
    });
    q.insert(it, slot);   /* capacity is reserved, so this moves and does not allocate */
}

void Scheduler::queue_erase(std::vector<int32_t>& q, int32_t slot) {
    auto it = std::find(q.begin(), q.end(), slot);
    if (it != q.end()) q.erase(it);
}

/* ------------------------------------------------------------------ init */
/* Depth 0 and the hybrid between steps (scheduler.h): for tests; a deployment sets them at load. */
int Scheduler::set_draft_depth0(int v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (v == 1 && !draft_.adaptive())
        RAD_WARN("draft depth 0 refused: it acts only under the adaptive window "
                 "(--draft-window adaptive)");
    else
        draft_.set_depth0(v == 1);
    return draft_.depth0() ? 1 : 0;
}

int Scheduler::set_draft_probe(int v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (v >= 2 && v <= 4096) draft_.set_probe_every(v);
    return draft_.probe_every();
}

int Scheduler::set_draft_hybrid(int v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (v == 1 && !draft_head_)
        RAD_WARN("draft hybrid refused: this deployment has no draft head that drafts chains");
    else
        hybrid_ = v == 1;
    return hybrid_ ? 1 : 0;
}

int Scheduler::set_draft_hybrid_match(int v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (v >= 1 && v <= 256) hybrid_match_ = v;
    return hybrid_match_;
}

int Scheduler::init(Program& prog, const Config& cfg, IKVManager* kv, IPrefixCache* pc,
                    const std::vector<BatchBuilder::RankIO>& ranks, const ChunkGeometry* geo) {
    if (!kv || !pc) return RAD_E_INVAL;
    prog_ = &prog;
    cfg_ = cfg;
    kv_ = kv;
    pc_ = pc;
    /* THE STEP RECORD EXISTS ONLY FOR --diagnose. Sized here, once, and never on the serving
     * path: 64 Ki steps is minutes of decode at any step rate this engine reaches and 2.5 MiB, and
     * a record a step is work a serving process has no reader for. A reader that falls further
     * behind is told how many it lost, not handed the wrong ones. The recorder is chosen here so
     * the step path calls one instead of testing the mode on every step. */
    if (cfg_.diagnose_mode()) {
        step_ring_.reset(1u << 16);
        record_step_ = &Scheduler::record_step;
    }

    /* The engine resolves the geometry once, because the prefix cache needs its checkpoint
     * interval first; a caller without one (tests) resolves its own from prog and cfg. Both
     * must use the resolved interval, never the raw flag, so chunks split in one place. */
    if (geo) geo_ = *geo;
    else RAD_TRY(chunk_geometry_resolve(prog, cfg, &geo_));
    if (!prefill_span_enabled(cfg)) cfg_.prefill_span = 1;

    /* A verify of more rows than an anchor-form state keeps replay records for is not served:
     * the gdn kernel leaves such a sequence's state and output unwritten, and a gdp state has no
     * record to replay for the rows past them. Every chain draft is cut to fit (step(),
     * expect_draft(), set_draft()), and the cut is said once here. */
    verify_rows_ = RAD_SCHED_MAX_SPEC + 1;
    for (const OpInfo& o : prog.ops) {
        const bool gdp = o.op == "gdp_update";
        if (!gdp && o.op.rfind("gdn_", 0) != 0) continue;
        const char* form = o.base.get_s("state_form");
        long long hk = 0, hv = 0, householder = 0;
        if (!form || std::strcmp(form, "anchor") != 0 || !o.base.get_i("head_k", &hk) ||
            !o.base.get_i("head_v", &hv))
            continue;
        if (gdp && (!o.base.get_i("householder", &householder) || householder <= 0 || householder > INT32_MAX ||
                    hk <= 0 || hk > INT32_MAX || hv <= 0 || hv > INT32_MAX))
            return RAD_E_SHAPE;
        const int64_t tmax = gdp ? rad_gdp_anchor_tmax(hk, hv, householder) : rad_gdn_anchor_tmax(hk, hv);
        if (gdp && !tmax) return RAD_E_SHAPE;
        if (tmax > 0 && tmax < verify_rows_) verify_rows_ = (int)tmax;
    }
    const int req_spec = std::max(cfg_.n_spec, cfg_.draft_suffix ? cfg_.draft_suffix_max : 0);
    if (req_spec + 1 > verify_rows_)
        RAD_WARN("speculation: an anchor state holds %d verified rows per sequence. "
                 "Limiting the requested window of %d to %d drafts.",
                 verify_rows_, req_spec, verify_rows_ - 1);

    kvgeom_ = KVGeom::of(prog.kv_groups);
    for (size_t i = 0; i < kvgeom_.g.size(); ++i) {
        const int64_t w = kv->state_index_width((int32_t)i);
        if (w > 0) kvgeom_.g[i].sidx_width = w;
    }
    has_linear_state_ = false;
    for (const auto& g : kvgeom_.g) if (!g.paged) has_linear_state_ = true;

    /* R-SWA: which groups carry runtime per-sequence windows, and the W they arm a sequence
     * with. Empty unless the engine declared one (KVManager::declare_runtime_window), so a model
     * with a fixed window (gemma4) takes none of the runtime-window paths. */
    rswa_windows_.clear();
    for (size_t i = 1; i < kvgeom_.g.size(); ++i) {
        const int64_t w = kv->runtime_window_tokens((int32_t)i);
        if (w > 0) rswa_windows_.push_back({(int32_t)i, w});
    }
    if (!rswa_windows_.empty())
        RAD_INFO("R-SWA: %zu KV group(s) with a runtime window; a sequence keeps its prompt as the "
                 "reference and decodes into a ring of %lld token(s) after it, and is excluded from "
                 "the prefix cache, checkpoints and speculation",
                 rswa_windows_.size(), (long long)rswa_windows_[0].tokens);

    /* A hit can leave a drafter's own cache short only where a paged group is neither
     * prefix-cached nor carried by the window snapshot a hit resumes from (scheduler.h,
     * hit_holes_draft_). With the cache off cached_groups() is empty and this is true, which
     * costs nothing: no hits are taken, and every first block pass is at ctx_len 0. */
    {
        /* Paged as the cache counts it (KVGroupPlan::paged(), via block_tokens()), not kvgeom_'s
         * `paged` flag, which is also true for an empty placeholder group and would pin this
         * predicate true. */
        size_t n_paged = 0, n_snap = 0;
        ckpt_draft_win_ = false;
        for (size_t i = 0; i < kvgeom_.g.size(); ++i) {
            if (kv->block_tokens((int32_t)i) <= 0) continue;
            ++n_paged;
            const auto& cg = pc->cached_groups();
            /* Snapshots are taken only on a checkpoint grid (ChunkGeometry::checkpoints()), the
             * window's alone or beside linear state; without one no window rides in a slot. */
            if (cfg.prefix_cache && geo_.checkpoints() && kv->window_snapshot((int32_t)i) &&
                std::find(cg.begin(), cg.end(), (int32_t)i) == cg.end()) {
                ++n_snap;
                if (geo_.window_ckpt && prog.kv_groups[i].drafter) ckpt_draft_win_ = true;
            }
        }
        hit_holes_draft_ = pc->cached_groups().size() + n_snap < n_paged;
        RAD_INFO("draft floor: %zu paged group(s), %zu prefix-cached, %zu in the window snapshot "
                 "-> a hit %s", n_paged, pc->cached_groups().size(), n_snap,
                 hit_holes_draft_ ? "leaves a hole in a drafter's own KV" : "leaves no hole");
    }
    /* The trunk's share: a paged group a trunk layer reads (a bound layer below the trunk's layer
     * count; a drafter borrows from base_layer up) that the cache does not index. Recomputing the
     * tail cannot repair that hole; see scheduler.h. A windowed group is restored by a hit that
     * resumes at a window snapshot (a checkpoint slot carries the trunk's window, with or without
     * linear state beside it); any other such group refuses every hit. */
    hit_holes_trunk_ = false;
    hit_needs_window_ = false;
    for (size_t i = 0; i < prog.kv_groups.size(); ++i) {
        if (kv->block_tokens((int32_t)i) <= 0) continue;
        bool trunk = false;
        for (int l : prog.kv_groups[i].layers) if (l < prog.meta.n_layers) { trunk = true; break; }
        if (!trunk) continue;
        const std::vector<int32_t>& cg = pc->cached_groups();
        if (std::find(cg.begin(), cg.end(), (int32_t)i) != cg.end()) continue;
        if (prog.kv_groups[i].decl.kind == RAD_KV_WINDOW) hit_needs_window_ = true;
        else hit_holes_trunk_ = true;
    }
    if (hit_holes_trunk_ && cfg.prefix_cache)
        RAD_INFO("prefix cache: a trunk layer's paged group is neither prefix-cached nor carried "
                 "by a checkpoint slot -- a hit re-prefills");
    else if (hit_needs_window_ && cfg.prefix_cache)
        RAD_INFO("prefix cache: a trunk layer's windowed group is not prefix-cached -- a hit "
                 "resumes from a window snapshot (a checkpoint slot)");
    if (cfg.prefill_interleave > 0)
        RAD_INFO("scheduler: --prefill-interleave %lld: after a prefill chunk that leaves its "
                 "prompt unfinished while other sequences decode, the next %lld steps carry "
                 "decode rows only and admit nothing", (long long)cfg.prefill_interleave,
                 (long long)cfg.prefill_interleave);
    else if (cfg.prefill_interleave < 0)
        RAD_INFO("scheduler: --prefill-interleave auto: after a prefill chunk that leaves its "
                 "prompt unfinished while other sequences decode, decode-only steps follow for up "
                 "to %.2f of the chunk step's measured time (at most %lld steps)",
                 cfg.prefill_interleave_share, (long long)kInterleaveAutoMax);
    mixed_target_.reset();
    m_.mixed_step_target_prefill_cap = 0;
    if (cfg.mixed_step_target_ms > 0) {
        const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
        /* A mixed step never receives a span's wide lone-prefill budget. Validate the same
         * shared budget step() will use, or a spanned deployment can start even though no legal
         * prefill quantum fits beside a decoder. */
        const int64_t mixed_budget = geo_.shared_tok;
        const int64_t draft_rows = 1 + std::max<int64_t>(cfg.n_spec, 0);
        const int64_t mixed_floor = cfg.max_seqs > 1 ? Q + draft_rows : 0;
        if ((cfg.busy_prefill_chunk > 0 && cfg.busy_prefill_chunk < Q) ||
            (mixed_floor > 0 && mixed_budget < mixed_floor)) {
            RAD_ERR("mixed-step target needs room for one legal prefill quantum and "
                    "the active decode rows: quantum=%lld, max_seqs=%lld, draft_rows=%lld, "
                    "mixed_step_budget=%lld, max_num_batched_tokens=%lld, busy_prefill_chunk=%lld",
                    (long long)Q, (long long)cfg.max_seqs, (long long)draft_rows,
                    (long long)mixed_budget,
                    (long long)cfg.max_tok, (long long)cfg.busy_prefill_chunk);
            return RAD_E_INVAL;
        }
        const int64_t max_prefill_quanta = mixed_budget > draft_rows
            ? (mixed_budget - draft_rows) / Q : 0;
        if (cfg.max_seqs > 1 && cfg.max_seqs - 1 > max_prefill_quanta)
            RAD_WARN("mixed-step target: this batch budget can carry at most %lld legal "
                     "prefill quantum(s) beside a speculative decode row; with more simultaneous "
                     "prefills, priority and arrival order continue across later steps",
                     (long long)max_prefill_quanta);
        mixed_target_.seed(std::max<int64_t>(Q, geo_.shared_tok / 4), Q, geo_.shared_tok);
        m_.mixed_step_target_prefill_cap = mixed_target_.cap();
        RAD_INFO("scheduler: mixed-step target %lld: completed mixed steps teach an adaptive "
                 "aggregate prefill-row cap; while another sequence decodes the cap starts at "
                 "%lld rows, aims for a full mixed-step duration near %lld ms (a soft target), "
                 "and never sizes a chunk under the prefill stager's smallest step",
                 (long long)cfg.mixed_step_target_ms, (long long)mixed_target_.cap(),
                 (long long)cfg.mixed_step_target_ms);
    }
    interleave_left_ = 0;
    ema_chunk_s_ = 0.0;
    ema_decode_s_ = 0.0;
    held_prefill_ = 0;
    held_decode_ = 0;
    mixed_target_active_ = false;
    mixed_target_prefill_planned_ = 0;
    mixed_target_prefill_continues_ = false;
    draft_refill_ = 0;
    /* S-02: the chunk a step carries may be planned as m layer-sliced sub-steps only when the
     * plugin reports it can run the trunk over a layer range and resume from a slice
     * (RadArchProbe::slice_layers_ok, which Engine::declare put in cfg) and the trunk has more than
     * one layer to split. --chunk-slices off (the default) never slices. */
    n_layers_  = prog.meta.n_layers;
    slice_ok_  = cfg.slice_layers_ok;
    group_ = ChunkGroup{};
    if (cfg.chunk_slices != 0 && n_layers_ > 1) {
        if (!slice_ok_)
            RAD_INFO("scheduler: --chunk-slices: this model's plugin reports no resumable layer "
                     "range (RadArchProbe::slice_layers_ok), so a chunk is never sliced");
        else if (cfg.chunk_slices < 0)
            RAD_INFO("scheduler: --chunk-slices auto: m from --chunk-slice-target-ms %lld and "
                     "--chunk-slice-cost-pct %lld once a chunk step and a decode step are "
                     "measured", (long long)cfg.chunk_slice_target_ms,
                     (long long)cfg.chunk_slice_cost_pct);
        else
            RAD_INFO("scheduler: --chunk-slices %lld: a prefill chunk sharing a step with decode "
                     "rows is planned as %lld layer-sliced sub-steps",
                     (long long)cfg.chunk_slices,
                     (long long)std::min<int64_t>(std::min<int64_t>(cfg.chunk_slices, 8),
                                                  n_layers_));
    }
    draft_local_window_ = 0;
    if (cfg.n_spec > 0 && prog.drafter.kind == RAD_DRAFT_BLOCK && prog.drafter.window == 0) {
        /* A drafter whose scheduler-staged window is 0 (its full layer reads every position) can
         * still keep some layers in a window group of its own (the split cache): that group is not
         * prefix-cached, so a hit leaves a hole there and only there. The span that must be
         * recomputed is the widest such group's window. */
        for (const KVGroupInfo& g : prog.kv_groups)
            if (g.drafter && g.decl.kind == RAD_KV_WINDOW && g.decl.window > draft_local_window_)
                draft_local_window_ = g.decl.window;
    }
    if (cfg.n_spec > 0 && prog.drafter.kind == RAD_DRAFT_BLOCK &&
        (prog.drafter.window > 0 || draft_local_window_ > 0) && hit_holes_draft_) {
        draft_refill_ = prog.drafter.window > 0 ? (int64_t)prog.drafter.window : draft_local_window_;
        RAD_INFO("draft refill: a prefix hit ends %lld tokens before the prompt's end, so the "
                 "drafter's window is recomputed (--checkpoint-draft-window carries the window in the "
                 "checkpoint slots instead)", (long long)draft_refill_);
    }
    if (pc) pc->set_drafter_floor(draft_refill_);

    /* A tree drafter (rad_drafter_tree): every trunk step verifies its proposals as trees. */
    tree_ = cfg.n_spec > 0 && prog.drafter.kind == RAD_DRAFT_BLOCK && prog.drafter_tree;
    serial_shared_    = cfg.n_spec > 0 && prog.drafter.kind == RAD_DRAFT_SERIAL &&
                        prog.drafter_shared_kv;
    serial_rot_shift_ = serial_shared_ ? prog.drafter_pos_offset : 0;
    if (serial_shared_)
        RAD_INFO("serial drafter: reads the trunk's cache and keeps none -- no history pass, one "
                 "row a drafting sequence, every round at the committed position%s",
                 serial_rot_shift_ ? " (rotated one past it)" : "");

    DraftController::Params dp;
    dp.max_depth = cfg.n_spec;
    dp.head_depth = cfg.n_spec_head > 0 && cfg.n_spec_head < cfg.n_spec ? cfg.n_spec_head : 0;
    /* The adaptive window (draft.h) prices a draft by the measured cost of the step it adds to.
     * A block drafter proposes its block in one pass, but each verified draft is still a verify
     * row, which is not free on a MoE that reads each row's routed experts. So it takes the same
     * policy with fixed rounds: each sequence verifies the first min(D, its stop) of the block.
     * Prompt lookup as the only drafter runs no pass either, and takes the policy the same way:
     * its drafts feed each sequence's estimate and its proposal is cut to the sequence's window.
     * As a fallback beside a head it keeps the step's window and stays out of the head's
     * estimate. The outcome is logged either way. */
    lookup_adapt_ = false;
    /* The verify-path harness (scheduler.h): --debug-draft-oracle names a file of token ids,
     * whitespace or comma separated, a plain greedy run's continuation of the one prompt the test
     * sends; kDebugMiss of the drafts are corrupted. The text must stay the plain run's whatever is
     * accepted. */
    debug_oracle_.clear();
    debug_oracle_mode_ = 0;
    if (const char* m = std::getenv("RADIANCE_DEBUG_ORACLE_MODE"); m && *m) {
        static const char* const kModes[] = { "miss", "right", "wrong", "random", "close", "close2", "after" };
        for (int i = 0; i < 7; ++i)
            if (!std::strcmp(m, kModes[i])) debug_oracle_mode_ = i;
    }
    if (const char* f = cfg.debug_draft_oracle.c_str(); *f && cfg.n_spec > 0) {
        if (FILE* fp = std::fopen(f, "r")) {
            std::string text;
            char buf[4096];
            for (size_t k; (k = std::fread(buf, 1, sizeof buf, fp)) > 0;) text.append(buf, k);
            std::fclose(fp);
            for (char& ch : text)
                if ((ch < '0' || ch > '9') && ch != '-') ch = ' ';
            const char* q = text.c_str();
            for (char* e = nullptr;; q = e) {
                const long long v = std::strtoll(q, &e, 10);
                if (e == q) break;
                if (v >= 0 && v < prog.meta.n_vocab) debug_oracle_.push_back((int32_t)v);
            }
        }
        RAD_WARN("--debug-draft-oracle: prompt lookup proposes from %zu fixed ids in %s, "
                 "%.0f%% of drafts corrupted -- a verify-path test, not a drafter",
                 debug_oracle_.size(), f, 100.0 * kDebugMiss);
    }
    draft_gate_off_ = false;
    if (cfg.draft_max_lanes > 0) {
        if (prog.drafter.kind != RAD_DRAFT_BLOCK || prog.drafter.depth <= 0 || cfg.n_spec <= 0)
            RAD_WARN("--draft-max-lanes %lld: this deployment runs no block drafter, so there is "
                     "nothing to gate (ignored)", (long long)cfg.draft_max_lanes);
        else if (cfg.draft_max_lanes >= cfg.max_seqs)
            RAD_WARN("--draft-max-lanes %lld is not below --max-num-seqs %lld, so the drafter is "
                     "never gated", (long long)cfg.draft_max_lanes, (long long)cfg.max_seqs);
        else if (const int64_t win = prog.drafter.window > 0 ? (int64_t)prog.drafter.window
                                                           : draft_local_window_;
                 win > 0 && !tree_)
            RAD_INFO("--draft-max-lanes %lld: the block drafter drafts while at most %lld sequences "
                     "decode; above that every sequence takes the plain target step and the drafter "
                     "runs neither pass on an all-decode step, its %lld-token window refilling from "
                     "the committed end before it proposes again (steps gated off: "
                     "radiance:draft_gated_steps_total)",
                     (long long)cfg.draft_max_lanes, (long long)cfg.draft_max_lanes, (long long)win);
        else
            RAD_INFO("--draft-max-lanes %lld: the block drafter drafts while at most %lld sequences "
                     "decode; above that every sequence takes the plain target step and the drafter "
                     "still runs its context pass (%s), so drafting resumes at once "
                     "(steps gated off: radiance:draft_gated_steps_total)",
                     (long long)cfg.draft_max_lanes, (long long)cfg.draft_max_lanes,
                     tree_ ? "a tree reads its accepted path"
                           : "its attention has no window to slide past the skipped positions");
    }
    acc_flips_ = 0;
    gate_flips_ = 0;
    ckpt_skip_.clear();
    if (cfg.draft_min_accept > 0) {
        if (prog.drafter.kind != RAD_DRAFT_BLOCK || prog.drafter.depth <= 0 || cfg.n_spec <= 0)
            RAD_WARN("--draft-min-accept %.2f: this deployment runs no block drafter, so there is "
                     "nothing to gate (ignored)", cfg.draft_min_accept);
        else {
            RAD_INFO("--draft-min-accept %.2f: the block drafter stops for a sequence whose smoothed "
                     "tokens per verify step (after %d verifies) is below %.2f, resumes at %.2f, and "
                     "proposes one block after %lld generated tokens while stopped (doubling after each "
                     "failed probe, up to %lld; steps skipped: radiance:draft_acc_gated_steps_total)",
                     cfg.draft_min_accept, (int)kAccWarm, cfg.draft_min_accept,
                     cfg.draft_min_accept + kAccBand, (long long)kAccProbeFirst,
                     (long long)kAccProbeMax);
            if (cfg.draft_min_accept + kAccBand > 1.0 + (double)cfg.n_spec)
                RAD_WARN("--draft-min-accept %.2f: a verify carries at most %d tokens, below the %.2f "
                         "needed to resume; a stopped sequence would stay stopped",
                         cfg.draft_min_accept, 1 + cfg.n_spec, cfg.draft_min_accept + kAccBand);
        }
    }
    /* One block for an operator: a block drafter's own KV groups and the policy gating it, so a
     * drafter that silently sits out (hit cap, lane gate, acceptance gate) is attributable. Log
     * only; nothing here is read back. */
    if (cfg.n_spec > 0 && prog.drafter.kind == RAD_DRAFT_BLOCK) {
        std::string groups;
        for (size_t i = 0; i < prog.kv_groups.size(); ++i) {
            const KVGroupInfo& g = prog.kv_groups[i];
            if (!g.drafter) continue;
            const char* kind = g.decl.kind == RAD_KV_FULL ? "full" : g.decl.kind == RAD_KV_WINDOW ? "window"
                             : g.decl.kind == RAD_KV_LINEAR ? "linear" : g.decl.kind == RAD_KV_CONV ? "conv"
                             : "ring";
            char buf[256];
            std::snprintf(buf, sizeof buf, "\n    %s: %s, window %lld, %lld block(s), %lld byte(s)",
                          g.name.c_str(), kind, (long long)g.decl.window,
                          (long long)kv->total_blocks((int32_t)i), (long long)kv->pool_bytes((int32_t)i));
            groups += buf;
        }
        if (!groups.empty()) {
            std::string cap = "no hit cap for the drafter";
            if (!cfg.prefix_cache)
                cap = "no hit cap (prefix cache off, no hits are taken)";
            else if (draft_refill_ > 0)
                cap = "a prefix hit ends " + std::to_string((long long)draft_refill_) +
                      " tokens before the prompt's end so the drafter's window is recomputed "
                      "(radiance:draft_refill_tokens_total), " +
                      std::string(prog.drafter.window > 0 ? "drafter window " : "local window ") +
                      std::to_string((long long)(prog.drafter.window > 0 ? (int64_t)prog.drafter.window
                                                                        : draft_local_window_));
            RAD_INFO("draft policy: block drafter depth %d, draft-max-lanes %lld, draft-min-accept %.2f; "
                     "prefix cache %s, hit_holes_draft %s: %s\ndrafter KV groups:%s",
                     cfg.n_spec, (long long)cfg.draft_max_lanes, cfg.draft_min_accept,
                     cfg.prefix_cache ? "on" : "off", hit_holes_draft_ ? "yes" : "no",
                     cap.c_str(), groups.c_str());
        }
    }
    if (cfg.draft_window == DraftWindow::Adaptive) {
        const RadDrafterDecl& dd = prog.drafter;
        if (cfg.n_spec <= 0)
            RAD_WARN("--draft-window adaptive: this deployment does not speculate "
                     "(--num-speculative-tokens %d), so there is no window to adapt", cfg.n_spec);
        else if ((dd.kind != RAD_DRAFT_SERIAL && dd.kind != RAD_DRAFT_BLOCK) || dd.depth <= 0) {
            dp.adapt = true;
            lookup_adapt_ = true;
            RAD_INFO("--draft-window adaptive with prompt lookup only: each sequence verifies its "
                     "lookup's first min(D, its stop) drafts, %d at most, priced like a head's",
                     cfg.n_spec);
        } else {
            dp.adapt = true;
            if (dd.kind == RAD_DRAFT_BLOCK)
                RAD_INFO("--draft-window adaptive with a block drafter: the block of %d is "
                         "proposed whole, and each sequence verifies the first min(D, its stop) "
                         "of it", dd.depth);
        }
        if (dp.adapt)
            RAD_WARN("--draft-window adaptive: adaptive drafting is nondeterministic (varying "
                     "verify width across steps changes floating-point rounding even at "
                     "temperature 0); use --draft-window fixed for deterministic output");
    }
    /* Depth 0, its probes and the hybrid (draft.h; hybrid_ in scheduler.h): --draft-depth0,
     * --draft-probe, --draft-probe-backoff, --draft-hybrid and --draft-hybrid-match, each off
     * (the plain adaptive window) by default. */
    draft_head_ = cfg.n_spec > 0 && (prog.drafter.kind == RAD_DRAFT_SERIAL ||
                                     prog.drafter.kind == RAD_DRAFT_BLOCK) &&
                  prog.drafter.depth > 0 && !tree_;
    {
        dp.depth0 = cfg.draft_depth0;
        dp.probe_every = std::clamp(cfg.draft_probe, 2, 4096);
        dp.backoff = std::clamp(cfg.draft_probe_backoff, 0, DraftController::kBackoffMax);
        hybrid_ = cfg.draft_hybrid;
        hybrid_match_ = std::clamp(cfg.draft_hybrid_match, 1, 256);
        /* the engine widened n_spec (the window) to --draft-hybrid-max when it is past the head */
        hybrid_max_ = cfg.draft_hybrid_max > 0 ? std::min(cfg.draft_hybrid_max, cfg.n_spec) : 0;
        if (dp.depth0 && !dp.adapt)
            RAD_WARN("--draft-depth0 on: depth 0 acts only under the adaptive window, which is off "
                     "(--draft-window)");
        if (dp.depth0 && dp.adapt)
            RAD_INFO("--draft-depth0 on: the adaptive window may choose depth 0 (the plain step), "
                     "probing the drafting depth every %d cycles there (back-off: %d doubling(s))",
                     dp.probe_every, dp.backoff);
        if (hybrid_ && !draft_head_) {
            if (cfg_.given.count("--draft-hybrid"))
                RAD_WARN("--draft-hybrid on: this deployment has no draft head that drafts chains%s; off",
                         tree_ ? " (a tree head is verified only ahead)" : "");
            hybrid_ = false;
        }
        if (hybrid_)
            RAD_INFO("--draft-hybrid on: a sequence whose prompt lookup matches %d or more tokens back "
                     "verifies the lookup's proposal (up to %d draft(s)) instead of the head's, and "
                     "its next step is planned after the commit", hybrid_match_,
                     hybrid_max_ > 0 ? std::max(hybrid_max_, cfg.n_spec_head > 0 ? cfg.n_spec_head
                                                                                 : cfg.n_spec)
                                     : (cfg.n_spec_head > 0 ? cfg.n_spec_head : cfg.n_spec));
        hybrid_lookup_ = hybrid_head_ = hybrid_unahead_ = 0;
    }
    RAD_TRY(draft_.configure(dp));
    /* Prompt lookup as the deployment's only drafter verifies a proposal only when it pays
     * (lookup.h). The one deployment property it needs, the cost of a verify row, is measured
     * unless --spec-ngram-cost gives it. */
    {
        const RadDrafterDecl& dd = prog.drafter;
        const bool head =
            ((dd.kind == RAD_DRAFT_SERIAL || dd.kind == RAD_DRAFT_BLOCK) && dd.depth > 0) ||
            cfg.pipe_remote_drafter;  // PP2XTP2: hugypufy
        lookup_gate_on_ = cfg.n_spec > 0 && !head;
        /* A given cost, or the prior's under --deterministic, whose schedule must not follow time. */
        const int fixed = cfg.spec_ngram_cost > 0 ? cfg.spec_ngram_cost
                        : cfg.deterministic ? (int)(LookupGate::kRowCost * 100.0 + 0.5) : 0;
        lookup_.configure(lookup_gate_on_ ? cfg.n_spec : 0, fixed);
        if (lookup_gate_on_) {
            const std::string at = fixed > 0 ? "a fixed cost of " + std::to_string(fixed) +
                                                   "% of a plain step a row"
                                             : std::string("the measured step cost");
            RAD_INFO("prompt lookup: a proposal is verified when its sequence's record says it "
                     "pays for its verify rows at %s; one held back is still scored against the "
                     "text that follows", at.c_str());
        }
    }
    draft_est_.clear();
    draft_est_.reserve((size_t)cfg.max_seqs);

    RAD_TRY(builder_.init(prog, cfg, geo_, kvgeom_, ranks));
    /* The builder's bound, not a second derivation: the block tables were sized for it. */
    ctx_limit_ = builder_.max_ctx();
    /* The pool's own bound on one sequence, searched once (can_ever_fit is monotonic in the
     * length): add_locked refuses a prompt past it. */
    pool_tokens_ = -1;
    pool_refusal_.clear();
    if (const int64_t top = ctx_limit_ > 0 ? ctx_limit_ : ((int64_t)1 << 40);
        !kv->can_ever_fit(top)) {
        int64_t lo = 0, hi = top;
        if (!kv->can_ever_fit(0)) hi = 0;
        while (hi - lo > 1) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (kv->can_ever_fit(mid)) lo = mid; else hi = mid;
        }
        pool_tokens_ = hi == 0 ? 0 : lo;
        /* Worded for clients that compact a conversation on a context overflow by its message. */
        pool_refusal_ = fmt("This model's maximum context length is %lld tokens, all the KV cache "
                            "holds for one sequence: the prompt exceeds the available context "
                            "size; shorten it or give the cache more room",
                            (long long)pool_tokens_);
    }
    n_deferred_ = 0;
    n_restoring_ = 0;
    restore_done_ids_.reserve((size_t)cfg.max_seqs * 4 + 64);
    closed_ = false;
    closed_status_ = RAD_E_STATE;

    /* Everything the step path touches is reserved here, so a step never calls the allocator. */
    plan_.e.reserve((size_t)cfg.max_seqs);
    plan_next_.e.reserve((size_t)cfg.max_seqs);  // PP2XTP2: hugypufy
    part_.reserve((size_t)cfg.max_seqs);
    running_.reserve((size_t)cfg.max_seqs);
    waiting_.reserve((size_t)cfg.max_seqs * 4 + 64);
    free_slots_.reserve((size_t)cfg.max_seqs);
    init_max_seqs_ = cfg.max_seqs;   /* the slots sized here: retune() caps admission below */
    free_cards_.resize((size_t)cfg.max_seqs);
    for (int64_t c = 0; c < cfg.max_seqs; ++c)
        free_cards_[(size_t)c] = (int32_t)(cfg.max_seqs - 1 - c);   /* 0 is taken first */
    reqs_.reserve((size_t)cfg.max_seqs);
    completed_.reserve((size_t)cfg.max_seqs);
    committed_.reserve((size_t)cfg.max_seqs);
    by_id_.reserve((size_t)cfg.max_seqs * 2);
    /* At most one deferred wake per stream in a step, and a step has at most max_seqs of them. */
    wake_sinks_.reserve((size_t)cfg.max_seqs);
    max_in_flight_.store(cfg.max_seqs, std::memory_order_relaxed);
    hit_blocks_.resize(prog.kv_groups.size());
    for (auto& v : hit_blocks_) v.reserve(64);
    return RAD_OK;
}

void Scheduler::fini() {
    clear_tps_pending();
    for (auto& s : reqs_)
        if (s && s->req && (s->running || s->pending_free)) kv_->free_sequence(s->req->id);
    builder_.fini();
    reqs_.clear();
    free_slots_.clear();
    free_cards_.clear();
    by_id_.clear();
    running_.clear();
    waiting_.clear();
    recent_done_.clear();
    /* One numeric footer on the private diagnostic pipe, even at Warn level.
     * No logging on arrival or on the step path. */
    if (independent_ && !draft_reset_filter_)
        std::fprintf(stderr, "brt_independent candidates=%llu idle=%llu resets=%llu\n",
                     (unsigned long long)independent_counts_.candidates,
                     (unsigned long long)independent_counts_.idle,
                     (unsigned long long)independent_counts_.resets);
    independent_ = false;
    independent_counts_ = {};
    draft_reset_filter_ = nullptr;
    draft_reset_pending_ = false;
}

/* ------------------------------------------------------------------ arrival */
int Scheduler::add(std::unique_ptr<Request> r) {
    int rc;
    {
        std::lock_guard<std::mutex> lk(mu_);
        rc = add_locked(std::move(r));
    }
    wake();
    return rc;
}

/* One lock for all of them, so the step that admits the first finds them all waiting. Otherwise a
 * step could start between two adds and admit a timing-dependent subset, and the batch (and its
 * tie-level rounding) would vary between identical runs. */
void Scheduler::add_all(std::unique_ptr<Request>* rs, size_t n, int* rc) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < n; ++i) rc[i] = add_locked(std::move(rs[i]));
        if (n > 1) draft_reset_pending_ = false;  /* even a partial batch */
    }
    wake();
}

uint64_t Scheduler::wake_seq() {
    std::lock_guard<std::mutex> lk(wake_mu_);
    return wake_n_;
}

void Scheduler::wait_idle(uint64_t seen, std::chrono::microseconds max) {
    std::unique_lock<std::mutex> lk(wake_mu_);
    wake_cv_.wait_for(lk, max, [&] { return wake_n_ != seen; });
}

int Scheduler::set_max_in_flight(int64_t n) {
    if (n < 1 || n > cfg_.max_seqs) return RAD_E_INVAL;
    max_in_flight_.store(n, std::memory_order_release);
    wake();
    return RAD_OK;
}

void Scheduler::wake() {
    {
        std::lock_guard<std::mutex> lk(wake_mu_);
        ++wake_n_;
    }
    wake_cv_.notify_all();
}

/* The HTTP marker proves origin, not effective settings or ownership. Check
 * the final request, including deployment defaults. Greedy logprob rows use
 * top-1, so the probability cuts do not change the pick (Sampler::build_step). */
static bool independent_greedy(const Request& r) {
    const auto& p = r.sp;
    return r.independent_completion && p.greedy() && r.may_speculate &&
           r.session_label.empty() && !r.history_end && !r.checkpoint_at &&
           r.output.empty() && !r.n_computed && !r.n_cached && r.blocks.empty() &&
           r.state_slot < 0 && !r.n_draft && !r.draft && !r.draft_parent && !r.n_accepted &&
           !r.draft_suffix && !r.draft_ngram && r.finish_reason.empty() &&
           r.reasoning_start < 0 && r.reasoning_end < 0 && !p.reasoning.starts_open &&
           !r.media && !r.embed && !r.score && !r.token_scores && !r.parcel_in && !r.parcel_out &&
           r.plugin_words.empty() && !r.has_tools && r.reasoning_effort.empty() &&
           r.lora_slot < 0 && !r.lora_uid && !p.use_control_vector && !r.cvec_on2 &&
           !r.cvec_hold && !r.cvec_hold2 && !r.cvec_salt &&
           p.grammar.empty() && !p.grammar_program && !p.grammar_lazy &&
           p.grammar_prefix.empty() && p.grammar_triggers.empty() &&
           !p.thinking_min_tokens && p.thinking_budget < 0 && !p.min_tokens &&
           p.suppress_tokens.empty() && !p.ngram_ban_n && p.dry_multiplier == 0.0f &&
           p.rep_penalty == 1.0f && p.pres_penalty == 0.0f && p.freq_penalty == 0.0f &&
           p.xtc_probability == 0.0f;
}

int Scheduler::add_locked(std::unique_ptr<Request> r) {
    if (!r) return RAD_E_INVAL;
    if (r->prompt.empty()) return RAD_E_INVAL;
    if (by_id_.count(r->id)) return RAD_E_DUPLICATE;
    /* An embedding input runs in one step or not at all (Request::embed); one longer than a step
     * could never be admitted. */
    if (r->embed && (int64_t)r->prompt.size() > cfg_.max_tok) return RAD_E_INVAL;
    /* The words a request hands the plugin are bounded by the plugin's declaration. The batch
     * stage refuses a sequence past it, and a refused build restages the step forever -- an
     * over-cap request admitted here would stall every queue behind it. The server-side route
     * caps its own words; this is the promise no future route can miss. */
    if (!r->plugin_words.empty() &&
        (int64_t)r->plugin_words.size() > builder_.plugin_words_cap())
        return RAD_E_INVAL;
    /* Every prompt id, tokenised or client-supplied, names a real vocabulary row: an id past the
     * embedding table is refused at admission, never staged into a pass. Raw id arrays reach here
     * straight from the request body, and an op failing mid-step is a device fault (spec §17) --
     * the whole engine would die for one bad number. Same bound as the scored-prompt check below.
     */
    for (int32_t t : r->prompt)
        if (t < 0 || t >= prog_->meta.n_vocab) {
            RAD_WARN("request %llu refused: prompt token id %d is outside the vocabulary [0, %lld)",
                     (unsigned long long)r->id, t, (long long)prog_->meta.n_vocab);
            return RAD_E_INVAL;
        }
    /* Nor could a prompt the KV pool cannot hold even alone: admission takes only what the pool
     * holds, so it would wait at the head of the queue, and everything behind it, forever. The
     * prompt is the least an embedding needs. Generation reserves one position after the prompt,
     * as the context check at admission does: a prompt of exactly the pool's size would prefill
     * and then fail its first decode step as kv_exhausted, a server error, rather than be refused
     * here as the context overflow it is (Brilliance, 2026-11-20).
     * RAD_E_FULL with the sink failed here, so the caller answers it as a context overflow. */
    if (!kv_->can_ever_fit((int64_t)r->prompt.size() + (r->embed ? 0 : 1))) {
        RAD_WARN("request %llu refused: its %zu-token prompt %s the KV cache can hold for one "
                 "sequence (%lld tokens)", (unsigned long long)r->id, r->prompt.size(),
                 r->embed || (int64_t)r->prompt.size() != pool_tokens_
                     ? "is longer than" : "leaves no room to generate in",
                 (long long)pool_tokens_);
        server::sink_fail(r->sink, RAD_E_FULL,
                          pool_refusal_.empty() ? "the prompt is longer than the KV cache can "
                                                  "hold for one sequence"
                                                : pool_refusal_.c_str());
        return RAD_E_FULL;
    }
    /* A scored prompt names real vocabulary rows and needs one step's decision; drafts would be
     * proposed for a continuation nobody reads.
     *
     * The candidate COUNT is capped as well as their values: a scored step stages the union of
     * every staged request's candidate list as hidden and table rows in one pinned host buffer,
     * so the lists are that buffer's size and must not be a client's choice. d1's questions name
     * their prompt's written answers -- a few dozen at most -- so the cap leaves every real
     * decision request far under it and refuses only the pathological. A step whose union still
     * outgrows the pinned pool survives: Engine::stage_scored_rows cancels the scored requests
     * rather than the engine. */
    /* 65536: Decider-4B's pointer head reads its projections off the logits row, one 256-wide row
     * an option and one for the decide token (abi/rad_decider.h, RAD_DECIDER_MAX_COLS). */
    static const size_t kMaxScoredCandidates = 1u << 16;
    if (r->token_scores) {
        if (r->embed || r->token_scores->tokens.empty()) return RAD_E_INVAL;
        if (r->token_scores->tokens.size() > kMaxScoredCandidates) {
            RAD_WARN("request %llu refused: %zu scored candidate ids, over the cap of %zu",
                     (unsigned long long)r->id, r->token_scores->tokens.size(),
                     kMaxScoredCandidates);
            return RAD_E_INVAL;
        }
        for (int32_t t : r->token_scores->tokens)
            if (t < 0 || t >= prog_->meta.n_vocab) return RAD_E_INVAL;
        r->may_speculate = false;
    }
    /* With control-vector slots a projected request names its block of the table and holds it. One
     * without both would be hashed into the stock model's prefix cache and read whatever block
     * its offset names, so it is refused here whichever route built it. */
    {
        const int64_t n_slots = cfg_.control_vector_slots;
        const int64_t block = prog_->meta.n_layers * prog_->meta.n_embd;
        const bool slotted = n_slots > 0 && r->sp.use_control_vector;
        const int64_t off = r->cvec_offset;
        const int64_t off2 = r->cvec_offset2;
        const bool bad1 =
            slotted ? (!r->cvec_hold || r->cvec_salt == 0 || block <= 0 || off < 0 ||
                       off % block != 0 || off / block >= n_slots)
                    : (off != 0 || (!r->sp.use_control_vector && r->cvec_add));
        const bool bad2 =
            r->cvec_on2
                ? (!slotted || !r->cvec_hold2 || r->cvec_salt == 0 || block <= 0 || off2 < 0 ||
                   off2 % block != 0 || off2 / block >= n_slots)
                : (off2 != 0 || r->cvec_add2 || r->cvec_hold2 != nullptr);
        if (bad1 || bad2) {
            RAD_ERR("request %llu refused: control-vector offset %lld/%lld does not name a held "
                    "slot",
                    (unsigned long long)r->id, (long long)off, (long long)off2);
            return RAD_E_INVAL;
        }
    }
    /* The engine has stopped. Fail the sink, which is what the caller listens to, so it is not
     * left waiting on a step that never comes. */
    if (closed_) {
        RAD_WARN("request %llu refused: %s", (unsigned long long)r->id, closed_reason_);
        server::sink_fail(r->sink, closed_status_, closed_reason_);
        return RAD_E_STATE;
    }

    int32_t slot;
    if (!free_slots_.empty()) { slot = free_slots_.back(); free_slots_.pop_back(); }
    else { slot = (int32_t)reqs_.size(); reqs_.emplace_back(); }
    if (!reqs_[(size_t)slot]) reqs_[(size_t)slot] = std::make_unique<SchedReq>();

    SchedReq& s = *reqs_[(size_t)slot];
    s.req = std::move(r);
    s.arrival = ++arrival_;
    s.arrived_us = mono_us();
    s.first_tok_us = 0;
    s.preempted_us = 0;
    /* A new request's own drafted steps, never the last tenant's. */
    s.spec_steps = 0;
    s.spec_tokens = 0;
    s.spec_accepted = 0;
    /* A recycled slot keeps its struct, and the prefill figure is computed from admitted_us
     * whenever it is non-zero: left standing, it would date this request's first token to the
     * admission of whichever request held the slot before. The re-admission guard below needs
     * it zero for the same reason -- a stale stamp would read as an earlier admission. */
    s.admitted_us = 0;
    s.slot = slot;
    s.card = -1;
    s.running = false;
    s.drafter_reset();
    s.acc_ewma = 0.0;
    s.acc_n = 0;
    s.spec_off = false;
    s.probe_at = 0;
    s.probe_gap = kAccProbeFirst;
    s.probing = false;
    /* A new request's text, so a new estimate. */
    s.adapt.depth = 0;
    s.adapt.held  = 0;
    s.look.started = false;
    s.sched_tokens = 0;
    s.grp = -1;  // PP2XTP2: hugypufy
    s.entry = -1;
    s.entry_next = -1;
    s.pending_free = false;
    s.reap_pending = false;
    s.reply_copy = false;
    s.ckpt_src = -1;
    s.hit_attn = 0;
    s.hit_owed = false;
    /* The slot's chain belonged to whatever request held it: drop it rather than trust it. */
    s.chain.reset();
    s.hit_cut = SchedReq::HitCut::None;
    s.restoring = false;
    /* Slots are reused: a request that inherited `restore_waited` would never wait for a deferred
     * release and its restore would be cut. */
    s.restore_waited = false;
    s.restore_wait_free = -1;
    s.restore_cut = false;
    s.media_no_skip = false;
    s.media_skip_checked = false;
    s.req->state = ReqState::Waiting;

    /* Claim in arrival order, even if cancelled before the first commit. A reused slot
     * or request id cannot replace a partial reply. */
    if (draft_trace_ && cfg_.tp == 1 && draft_trace_->claimed < DraftTrace::kReplies) {
        const Request& q = *s.req;
        if (q.max_tokens == DraftTrace::kTokens && q.sp.greedy() && q.output.empty() &&
            !q.n_computed && !q.n_cached && !q.embed && !q.score && !q.token_scores &&
            !q.media && !q.parcel_in && !q.parcel_out && q.plugin_words.empty() &&
            !q.history_end && !q.checkpoint_at) {
            auto& reply = draft_trace_->replies[draft_trace_->claimed++];
            reply.arrival = s.arrival;
            reply.prompt = (int64_t)q.prompt.size();
        }
    }

    /* The step path appends to `output`, so its capacity is settled here, on the arrival thread.
     * Bounded by the context's remaining room: reserving a caller's max_tokens as given could ask
     * for gigabytes. */
    int64_t out_cap = s.req->max_tokens > 0 ? (int64_t)s.req->max_tokens : 1;
    const int64_t ctx_room = ctx_limit_ - (int64_t)s.req->prompt.size();
    if (ctx_limit_ > 0 && out_cap > ctx_room) out_cap = ctx_room > 1 ? ctx_room : 1;
    s.req->output.reserve((size_t)out_cap + (size_t)RAD_SCHED_MAX_SPEC);

    /* Mark only an arrival into an empty scheduler. A second accepted arrival
     * (including add_all) disqualifies both, even if one is cancelled before step(). */
    if (draft_reset_filter_) {
        draft_reset_pending_ = by_id_.empty();
    } else if (independent_) {
        const bool candidate = independent_greedy(*s.req);
        if (candidate) ++independent_counts_.candidates;
        draft_reset_pending_ = candidate && by_id_.empty();
    }
    by_id_[s.req->id] = slot;
    /* Enough headroom that a step preempting every running request does not grow the queue under
     * the lock. */
    const size_t need = waiting_.size() + (size_t)cfg_.max_seqs + 1;
    if (waiting_.capacity() < need)
        waiting_.reserve(std::max(need, waiting_.capacity() + waiting_.capacity() / 2));
    queue_insert(waiting_, slot);
    return RAD_OK;
}

Request* Scheduler::find(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    return it == by_id_.end() ? nullptr : reqs_[(size_t)it->second]->req.get();
}

bool Scheduler::running(uint64_t id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return false;
    const SchedReq& s = *reqs_[(size_t)it->second];
    return s.req && s.req->state == ReqState::Running;
}

bool Scheduler::committed_seq(uint64_t seq, uint64_t* n_out, bool* live) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const CommittedSeq& c : committed_)
        if (c.seq == seq) {
            if (n_out) *n_out = c.n_out;
            if (live) *live = c.live;
            return true;
        }
    return false;
}

int Scheduler::set_draft(uint64_t id, const int32_t* tokens, int n, const int32_t* parents) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return RAD_E_NOTFOUND;
    SchedReq& s = *reqs_[(size_t)it->second];
    if (n < 0) return RAD_E_INVAL;
    /* A tree's parents travel with its tokens; a prefix of a tree is a tree (every parent
     * precedes its child), so the caps below keep them valid. */
    s.draft_tree = parents != nullptr;
    if (parents)
        for (int i = 0; i < n && i < RAD_SCHED_MAX_SPEC; ++i) s.draft_par[i] = parents[i];
    s.req->draft_parent = parents ? s.draft_par : nullptr;
    if (!parents) n = std::min(n, verify_rows_ - 1);

    /* The step issued ahead already verifies these: it was planned with the drafter's count, cut
     * to verify_rows_ by expect_draft() as it is here, and the card has the tokens. The host copy
     * is what its commit emits accepted tokens from, so it must match that count. Under the
     * adaptive window the rounds ran for the deepest sequence and expect_draft() cut this one's
     * count to its window, so a longer proposal is cut to the planned count (the window may have
     * moved at the commit since). */
    if (next_open_ && s.entry_next >= 0) {
        if (draft_.adaptive() && n > s.draft_next) n = s.draft_next;
        if (n != s.draft_next) {
            RAD_ERR("request %llu: %d draft(s) published for a step planned to verify %d",
                    (unsigned long long)id, n, s.draft_next);
            return RAD_E_STATE;
        }
        for (int i = 0; i < n; ++i) s.draft[i] = tokens[i];
        s.n_draft = n;
        s.req->n_draft = n;
        s.req->draft = n ? s.draft : nullptr;
        return RAD_OK;
    }

    /* An ineligible request gets no proposal rather than a refusal, so it decodes one token a step
     * as without a drafter. See Request::may_speculate, and step() for the gate that also catches
     * the n-gram fallback. */
    if (!s.req->may_speculate) {
        s.n_draft = 0; s.req->n_draft = 0; s.req->draft = nullptr;
        return RAD_OK;
    }

    int cap = draft_cap(s);
    if (n > cap) n = cap;
    if (n > RAD_SCHED_MAX_SPEC) n = RAD_SCHED_MAX_SPEC;
    for (int i = 0; i < n; ++i) s.draft[i] = tokens[i];
    s.n_draft = n;
    s.req->n_draft = n;
    s.req->draft = s.draft;
    return RAD_OK;
}

int Scheduler::copy_draft_chain(uint64_t id, int32_t* tokens, int capacity) const {  // PP2XTP2: Brilliance
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = by_id_.find(id);
    if (it == by_id_.end()) return 0;
    const SchedReq& s = *reqs_[(size_t)it->second];
    if (s.req->state != ReqState::Running || s.n_draft == 0) return 0;
    if (s.draft_tree || s.n_draft > capacity) return RAD_E_UNSUPPORTED;
    std::copy_n(s.draft, s.n_draft, tokens);
    return s.n_draft;
}

/* ------------------------------------------------------------------ cancellation */
/* ------------------------------------------------------------------ the sink
 *
 * `Request::sink` is the server's per-request channel (core/server/sink.h), a `void*` so core/sched
 * does not depend on server types; null means nobody is listening. Tokens reach the client only
 * through a push, and every sink_* call is made from this file. A push returns false only on
 * overflow, after the sink has already failed the request, so false means stop generating. */
static server::Finish finish_of(ReqState st, const std::string& reason) {
    if (st == ReqState::Cancelled) return server::Finish::Cancelled;
    if (st == ReqState::Failed)    return server::Finish::Error;
    if (reason == "length")        return server::Finish::Length;
    return server::Finish::Stop;
}

/* The cache may not own the whole pool: it holds a reference on every block it indexes, and an
 * unbounded cache keeps the pool full, so admission pays eviction on every chunk and a run of
 * distinct large prompts wedges. A fraction of the pool is kept free (what it protects is the
 * ability to admit any sequence), trimmed after a publish rather than during admission.
 *
 * Live sequences count against the reserve too and can put it out of reach; evicting in LRU
 * order until it is met would drop shared entries (freeing nothing) and the conversation just
 * published. So the trim asks only for the blocks it is short, and the cache gives only what
 * frees a block without losing a conversation (PrefixCache::trim). */

/* Drop every entry, in VRAM or not (IPrefixCache::reset): an eviction does not forget an entry
 * the idle tiers hold a copy of. */
int64_t Scheduler::reset_prefix_cache() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pc_ || !cfg_.prefix_cache) return RAD_E_UNSUPPORTED;
    /* When no step is in flight (neither the current forward nor an issued-ahead next step),
     * every snapshot handed out or reserved by the previous step has already completed; expire
     * that epoch before resetting so its checkpoint slots are freed immediately. */
    if (!step_open_ && !next_open_) pc_->begin_step();
    const int64_t dropped = pc_->reset();
    RAD_INFO("prefix cache: reset, %lld entries dropped", (long long)dropped);
    return dropped;
}

int64_t Scheduler::drop_vram_prefix_cache() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pc_ || !cfg_.prefix_cache) return RAD_E_UNSUPPORTED;
    const int64_t dropped = pc_->drop_vram();
    const int64_t kept = pc_->entry_count();
    if (kept > 0)
        RAD_INFO("prefix cache: parked, %lld VRAM entries released (%lld kept in host tier)",
                 (long long)dropped, (long long)kept);
    else
        RAD_INFO("prefix cache: reset, %lld entries dropped", (long long)dropped);
    return dropped;
}

int64_t Scheduler::evict_prefix_until(const std::function<bool()>& enough) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pc_ || !cfg_.prefix_cache) return 0;
    int64_t total = 0;
    /* Doubling, since the blocks that free the top of the pool may be anywhere in the LRU order. */
    for (int64_t n = 64; !enough(); n *= 2) {
        const int64_t done = pc_->trim(n);
        if (done <= 0) break;
        total += done;
    }
    /* What is left has no host copy to fall back on, or one still on its way. */
    if (!enough()) {
        if (!step_open_ && !next_open_) pc_->begin_step();
        const int64_t dropped = pc_->reset();
        RAD_INFO("prefix cache: reset for room, %lld entries dropped", (long long)dropped);
        total += dropped;
    }
    return total;
}

int Scheduler::preempt_until(const std::function<bool()>& enough) {
    std::lock_guard<std::mutex> lk(mu_);
    /* A group's rows are frozen to its last sub-step: the chunk's remaining sub-steps write the
     * layers above them into the same blocks, and a decoder's row is the base the plugin carries
     * across them. Preempting one mid-group would hand its blocks to the next sequence while the
     * group still writes them. The wait is one chunk of sub-steps, so the group finishes first. */
    if (group_.active) return 0;
    int n = 0;
    while (!running_.empty() && !enough()) {
        size_t victim = running_.size();
        for (size_t k = running_.size(); k-- > 0; ) {
            if (!reqs_[(size_t)running_[k]]->export_busy()) { victim = k; break; }
        }
        if (victim == running_.size()) break;   /* every running sequence has an export copy in flight */
        if (victim + 1 < running_.size()) {
            const int32_t vslot = running_[victim];
            running_.erase(running_.begin() + (ptrdiff_t)victim);
            running_.push_back(vslot);
        }
        if (preempt_back() == PreemptResult::Skipped) break;
        ++n;
    }
    return n;
}

int Scheduler::release_session(const std::string& label, uint64_t id, int64_t keep_tokens,
                               SessionRelease* out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pc_ || !cfg_.prefix_cache) return RAD_E_UNSUPPORTED;
    if (label.empty() && id == 0) return RAD_E_INVAL;
    for (const auto& p : reqs_) {
        if (!p || !p->req) continue;
        const Request& r = *p->req;
        if (r.state == ReqState::Finished || r.state == ReqState::Failed ||
            r.state == ReqState::Cancelled)
            continue;
        if ((id != 0 && r.id == id) || (!label.empty() && r.session_label == label))
            return RAD_E_STATE;
    }
    const int rc = pc_->release_session(label, id, keep_tokens, out);
    if (rc == RAD_OK && out) {
        if (label.empty())
            RAD_INFO("prefix cache: session %llu released: %lld entries (%lld tokens), %lld "
                     "snapshots; kept %lld tokens as asked, %lld blocks shared, %lld live",
                     (unsigned long long)id, (long long)out->entries, (long long)out->tokens,
                     (long long)out->snapshots, (long long)out->kept_tokens,
                     (long long)out->kept_shared, (long long)out->kept_live);
        else
            RAD_INFO("prefix cache: session '%s' released (%lld rows): %lld entries (%lld "
                     "tokens), %lld snapshots; kept %lld tokens as asked, %lld blocks shared, "
                     "%lld live",
                     log_sanitize(label).c_str(), (long long)out->sessions, (long long)out->entries,
                     (long long)out->tokens, (long long)out->snapshots,
                     (long long)out->kept_tokens, (long long)out->kept_shared,
                     (long long)out->kept_live);
    }
    return rc;
}

void Scheduler::trim_prefix_cache(const Request* spare, int64_t spare_tokens) {
    if (!pc_ || !cfg_.prefix_cache) return;
    const std::vector<int32_t>& cg = pc_->cached_groups();
    if (cg.empty()) return;
    /* An entry covers the lcm of the cached groups' block sizes and holds lcm / B blocks of a
     * group with B-token blocks (PrefixCache::blocks_per_entry). The trim asks for entries, as
     * many as the group furthest short needs. */
    int64_t entry = 0;
    for (int32_t g : cg) {
        const int64_t bs = kvgeom_.g[(size_t)g].block_size;
        if (bs > 0) entry = entry > 0 ? std::lcm(entry, bs) : bs;
    }
    int64_t short_by = 0;
    for (int32_t g : cg) {
        const int64_t total = kv_->total_blocks(g), bs = kvgeom_.g[(size_t)g].block_size;
        if (total <= 0 || bs <= 0) continue;
        const int64_t reserve = total / 4;          /* a quarter of the pool stays free */
        /* Free against the carve, not free_blocks(): on an elastic pool free_blocks() is bounded
         * by the live mark, so a pool that returned its unused top would read as nearly full and
         * the trim would drain the cache for room the pool can grow back into. */
        const int64_t blocks = reserve - (total - kv_->held_blocks(g));
        const int64_t per = std::max<int64_t>(entry / bs, 1);
        if (blocks > 0) short_by = std::max(short_by, (blocks + per - 1) / per);
    }
    if (short_by > 0) {
        if (spare && spare_tokens > 0) (void)pc_->trim_sparing(*spare, spare_tokens, short_by);
        else (void)pc_->trim(short_by);
    }
}

/* What a request computed, into the prefix cache, while it still owns the blocks: at its close,
 * and at a preemption, whose recompute then adopts its prompt instead of computing it again.
 * True when published. */
bool Scheduler::publish_prefix(SchedReq& s) {
    if (cfg_.prefix_cache && pc_ && kv_->has_sequence(s.req->id) &&
        s.req->n_computed > 0 && !kv_->has_runtime_window(s.req->id)) {
        /* R-SWA: a sequence with a runtime window is not published (KVManager::set_window). Its
         * table is a reference plus a ring rather than a prefix from position 0, and the window
         * length is runtime data that no cache key carries; a hit would adopt blocks for a window
         * this sequence does not have. prefix.cpp already skips a windowed group -- this makes the
         * policy explicit, rather than a consequence of the kind declared at build time. */
        const std::vector<int32_t>& cg = pc_->cached_groups();
        pub_blocks_.assign(cg.size(), {});
        bool ok = !cg.empty();
        for (size_t i = 0; i < cg.size(); ++i) {
            /* A rebased table does not describe the prefix from position 0, so it cannot be
             * published. cached_groups() already excludes windowed groups; this is a backstop. */
            if (kv_->first_block_pos(s.req->id, cg[i]) != 0) { ok = false; break; }
            pub_blocks_[i] = kv_->block_table(s.req->id, cg[i]);
        }
        if (ok) {
            int64_t n_pub = s.req->n_computed;
            if (geo_.exact) {
                /* --prefix-resume exact: publish only prefixes computed in whole cold-prefill
                 * grid chunks (up to grid_floor of the computed prompt). Short prompts, partial
                 * tail chunks and 1-token decode steps compute KV in a different step shape than
                 * a full grid chunk; publishing them pins non-grid-rounded blocks in the prefix
                 * cache that a later long prompt's insert() cannot replace, causing hits on that
                 * chain to diverge from a cold run. An explicit Request::checkpoint_at is kept
                 * so callers opting into a shared-head checkpoint can still resume there. */
                const int64_t prompt_done =
                    std::min<int64_t>(s.req->n_computed, (int64_t)s.req->prompt.size());
                n_pub = geo_.grid_floor(prompt_done);
                if (s.req->checkpoint_at > 0 && geo_.quantum > 0) {
                    const int64_t keep = s.req->checkpoint_at / geo_.quantum * geo_.quantum;
                    if (keep <= prompt_done && keep > n_pub) n_pub = keep;
                }
                if (n_pub <= 0) return false;
            }
            const int rc = pc_->insert(*s.req, pub_blocks_, n_pub, &s.chain);
            if (rc < 0)
                RAD_DEBUG("prefix cache: request %llu not published: %s",
                          (unsigned long long)s.req->id, rad_strerror(rc));
            trim_prefix_cache(rc >= 0 ? s.req.get() : nullptr, rc >= 0 ? n_pub : 0);
            return rc >= 0;
        }
    }
    return false;
}

void Scheduler::close_request(SchedReq& s, ReqState st, const char* reason, bool defer_free,
                              bool publish, int status, const char* why) {
    ++step_finished_;
    /* What a slot did, kept apart from the model's totals: the adapter a finished row ran under
     * took the model's compute, and a view that attributes work by adapter reads these. */
    if (st == ReqState::Finished) {
        const int32_t sl = s.req->lora_slot;
        if (sl >= 0 && sl < SchedMetrics::MAX_LORA_SLOTS) {
            SchedMetrics::LoraCount& L = m_.loras[sl];
            ++L.requests;
            L.prompt_tokens += (int64_t)s.req->prompt.size();
            L.output_tokens += (int64_t)s.req->output.size();
        }
    }
    /* A prefill-only request closing before its parcel is whole (cancelled, failed, the engine
     * stopping) leaves a parcel nobody may read: say so to whoever waits on it. finish_export
     * marks a good one Ready before it closes the request. */
    export_end(s);
    if (s.req->parcel_out) {
        int filling = KVParcel::Filling;
        (void)s.req->parcel_out->state.compare_exchange_strong(
            filling, st == ReqState::Cancelled ? RAD_E_CANCELLED : RAD_E_STATE);
    }
    /* Publish before freeing: this is the only moment the whole prefix is both computed and still
     * owned. insert() takes its own KV references, so the blocks survive the free below. Cancelled
     * and failed requests are published too; their prompts were computed, and a client that hangs
     * up mid-answer is likely to ask for that prefix again. */
    const bool published = publish && publish_prefix(s);
    if (published && (st == ReqState::Finished || st == ReqState::Cancelled)) {
        if (const int64_t pos = reply_end(s); pos > 0) {
            replies_.push_back({ s.req->id, pos });
            reply_due_.store(true, std::memory_order_release);
            s.reply_copy = true;
            defer_free = true;
        }
    }

    if (s.restoring) {
        s.restoring = false;
        if (n_restoring_ > 0) --n_restoring_;
        ++m_.prefix_restores_cancelled;
    }
    /* Always cancel any pending or completed restore state (even if poll_restores() already
     * cleared s.restoring before cancel arrived). */
    if (cfg_.prefix_cache && pc_) pc_->cancel_restore(s.req->id);
    if (cfg_.prefix_cache && pc_) pc_->release(*s.req);
    /* The control-vector slot may be written again once no request can reach a step: this one is
     * done with it. A step already issued keeps reading the block, and a write waits for the
     * streams to drain (Engine::run_quiet). */
    s.req->cvec_hold.reset();
    s.req->cvec_hold2.reset();
    /* Prompt lookup's index is this text's alone. */
    s.ngram_ix.reset();
    s.guard_ix.reset();
    s.suffix_ix.reset();
    if (lookup_gate_on_ && s.look.started && s.look.proposed > 0)
        RAD_DEBUG("prompt lookup: request %llu made %lld proposals, held back %lld (%lld drafts, "
                  "%lld of those scored came true); a %d-draft verify costs %.2f plain steps",
                  (unsigned long long)s.req->id, (long long)s.look.proposed,
                  (long long)s.look.held, (long long)s.look.held_drafts,
                  (long long)s.look.held_hits, lookup_.max_depth(),
                  lookup_.step_cost(1 + lookup_.max_depth()) / lookup_.step_cost(1));
    s.look.started = false;
    /* Fold what the draft head did on this text into the next text's starting estimate, once:
     * marking it unstarted makes a second close add nothing. */
    if (draft_.adaptive()) {
        draft_.adapt_retire(s.adapt);
        s.adapt.depth = 0;
    }

    if (defer_free) {
        if (!s.pending_free) ++n_deferred_;
        s.pending_free = true;
    } else if (kv_->has_sequence(s.req->id)) {
        /* A preempted request has had its blocks taken, but the manager may still know the
         * sequence and a state slot; asking first avoids relying on free_sequence() being
         * idempotent. */
        kv_->free_sequence(s.req->id);
    }
    if (!defer_free) drop_card(s);
    s.running = false;
    s.req->state = st;
    if (s.req->finish_reason.empty() && reason) s.req->finish_reason = reason;
    queue_erase(running_, s.slot);
    queue_erase(waiting_, s.slot);
    if (s.req->media) {
        for (mm::Placed& p : s.req->media->items)
            if (p.item) p.item->cancelled.store(true, std::memory_order_release);
        if (!enc_want_.empty())
            enc_want_.erase(
                std::remove_if(enc_want_.begin(), enc_want_.end(),
                               [](const std::shared_ptr<mm::Item>& ip) {
                                   return !ip || ip->cancelled.load(std::memory_order_acquire);
                               }),
                enc_want_.end());
    }
    if (st == ReqState::Finished && !s.req->embed && !running_.empty()) finished_beside_ = true;
    s.n_draft = 0;

    /* Terminal. The sink keeps the first finish, so a cancel racing a natural stop yields one
     * reason. This is the producer's last touch of the sink, which the HTTP thread waits on. */
    if (st == ReqState::Failed && status < 0) server::sink_fail(s.req->sink, status, why);
    else server::sink_finish(s.req->sink, finish_of(st, s.req->finish_reason));

    if (st == ReqState::Failed)         ++m_.failed;
    else if (st == ReqState::Cancelled) ++m_.cancelled;
    else                                ++m_.finished;
    {
        const int64_t now = mono_us();
        const Request& r = *s.req;
        DoneStat ds;
        ds.closed_us            = now;
        ds.stat.id              = r.id;
        ds.stat.state           = (int)st;
        ds.stat.running         = false;
        ds.stat.prompt_tokens   = (int64_t)r.prompt.size();
        ds.stat.computed_tokens = r.n_computed;
        ds.stat.cached_tokens   = r.n_cached;
        ds.stat.output_tokens   = (int64_t)r.output.size();
        ds.stat.max_tokens      = r.max_tokens;
        ds.stat.ctx_tokens      = s.seq_len();
        ds.stat.slot            = s.slot;
        ds.stat.lora_slot       = r.lora_slot;
        ds.stat.age_s           = (double)(now - s.arrived_us) / 1e6;
        ds.stat.ttft_s          = s.first_tok_us ? (double)(s.first_tok_us - s.arrived_us) / 1e6 : -1.0;
        ds.stat.prefill_s       = (s.first_tok_us && s.admitted_us)
                                  ? (double)(s.first_tok_us - s.admitted_us) / 1e6 : -1.0;
        const double dec        = s.first_tok_us ? (double)(now - s.first_tok_us) / 1e6 : 0.0;
        ds.stat.decode_tps      = dec > 1e-3 ? (double)r.output.size() / dec : 0.0;
        while (!recent_done_.empty() && now - recent_done_.front().closed_us > kRecentDoneUs)
            recent_done_.pop_front();
        if (recent_done_.size() >= kRecentDoneCap) recent_done_.pop_front();
        recent_done_.push_back(ds);
    }
    completed_.push_back(s.req->id);
}

/* --reply-snapshot: where a closing request's window can be snapshotted, 0 for nowhere. A window is
 * recycled only below what the last step's first row reads, and a step begins at or before the end
 * it commits, so the window behind the last quantum boundary is whole when a reply ends; nothing has
 * to be copied while it is decoded. A drafter's window is whole too (its context pass ran behind the
 * same steps) unless --draft-max-lanes skipped passes inside it. */
int64_t Scheduler::reply_end(const SchedReq& s) const {
    const Request& r = *s.req;
    /* Decoding, and not prefilling its own reply again behind a preemption. */
    if (!reply_snap_ || r.output.empty() || r.n_computed + 1 < s.seq_len()) return 0;
    const int64_t pos = r.n_computed / geo_.quantum * geo_.quantum;
    if (pos <= (int64_t)r.prompt.size() ||
        pos < std::min<int64_t>(geo_.checkpoint_interval, kWindowSnapshotMin))
        return 0;
    if (block_skip_) return 0;
    if (const int64_t lo = draft_floor(s, r.n_computed); lo > 0) {
        const int64_t w = std::max<int64_t>(block_win_, draft_local_window_);
        if (w <= 0 || pos - w + 1 < lo) return 0;
    }
    return pos;
}

std::vector<Scheduler::ReplyDue> Scheduler::take_replies_locked() {
    reply_due_.store(false, std::memory_order_release);
    return std::exchange(replies_, {});
}

int32_t Scheduler::reserve_reply_locked(const ReplyDue& d) {
    const auto it = by_id_.find(d.id);
    int32_t cs = -1;
    if (it == by_id_.end() ||
        pc_->reserve_reply_checkpoint(*reqs_[(size_t)it->second]->req, d.pos, &cs) < 0)
        return -1;
    ++m_.checkpoints_written;
    return cs;
}

void Scheduler::finish_reply_locked(const ReplyDue& d, int32_t slot, bool saved) {
    const auto it = by_id_.find(d.id);
    if (it == by_id_.end()) return;
    SchedReq& s = *reqs_[(size_t)it->second];
    if (slot >= 0 && !saved) {
        pc_->abort_checkpoint(*s.req, d.pos);
        --m_.checkpoints_written;
    } else if (slot >= 0) {
        pc_->commit_checkpoint(*s.req, d.pos);
        RAD_DEBUG("request %llu: a snapshot at %lld, where its reply ends (prompt %zu)",
                  (unsigned long long)d.id, (long long)d.pos, s.req->prompt.size());
    }
    s.reply_copy = false;
    sweep_deferred();
}

/* Reserve a checkpoint slot for the state at `pos`, written after the entry's row `tok`. A
 * refusal leaves the entry without one. */
void Scheduler::reserve_ckpt(StepEntry& e, const Request& r, int64_t pos, int32_t tok) {
    int32_t cs = -1;
    /* R-SWA: a sequence with a runtime window is never checkpointed. The window is runtime data
     * (the prompt's own length), so a slot would describe a window the sequence does not have, and
     * the ring is not the [lo, pos) block list a restore seeds. The prefix cache can never reuse
     * it either, so the copy would be dead weight. */
    if (kv_->has_runtime_window(r.id)) return;
    if (pc_->reserve_checkpoint(r, pos, &cs) < 0 || cs < 0) return;
    e.ckpt_tok = tok;
    e.ckpt_slot = cs;
    ++m_.checkpoints_written;
    if (r.history_end > 0 && pos == r.history_end / geo_.quantum * geo_.quantum)
        RAD_DEBUG("request %llu: a snapshot at %lld, where its chat history ends (%lld)",
                  (unsigned long long)r.id, (long long)pos, (long long)r.history_end);
}

int Scheduler::fail_prefilling(const char* why) {
    std::lock_guard<std::mutex> lk(mu_);
    /* The sink keeps this pointer past the call (Sink::why_). */
    stream_why_ = why ? why : "kv streaming overflow";
    why = stream_why_.c_str();
    int n = 0;
    /* The prompts the step just committed completed; when it produced no row (a middle prefill
     * chunk), every request still prefilling, whose next chunk would read the failed table. */
    const bool by_step = !last_prefill_ids_.empty();
    auto fail = [&](SchedReq& s) {
        if (s.req->state != ReqState::Running && s.req->state != ReqState::Preempted &&
            s.req->state != ReqState::Waiting)
            return;
        /* The next step or an in-flight handoff copy may still read these blocks, so defer
         * freeing until commit or finish_export, as for cancel(). */
        const bool in_flight = in_step(s) || block_holds(s.req->id) || s.export_busy();
        /* RAD_E_FULL: the ring ran out (RAD_E_STATE would read "called in the wrong phase"). */
        close_request(s, ReqState::Failed, "kv_stream_overflow", in_flight,
                      /*publish=*/false, RAD_E_FULL, why);
        ++n;
    };
    if (by_step) {
        for (uint64_t id : last_prefill_ids_) {
            auto it = by_id_.find(id);
            if (it != by_id_.end()) fail(*reqs_[(size_t)it->second]);
        }
    } else {
        std::vector<int32_t> live(running_);
        live.insert(live.end(), waiting_.begin(), waiting_.end());
        for (int32_t slot : live) {
            if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) continue;
            SchedReq& s = *reqs_[(size_t)slot];
            if ((int64_t)s.req->n_computed < (int64_t)s.req->prompt.size()) fail(s);
        }
    }
    return n;
}

int Scheduler::fail_media_item(const mm::Item* item, int status, const char* why) {
    if (!item) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    int n = 0;
    for (auto& sp : reqs_) {
        if (!sp || !sp->req || !sp->req->media) continue;
        SchedReq& s = *sp;
        if (s.req->state != ReqState::Running && s.req->state != ReqState::Preempted &&
            s.req->state != ReqState::Waiting)
            continue;
        bool owns = false;
        for (const mm::Placed& p : s.req->media->items)
            if (p.item.get() == item) { owns = true; break; }
        if (!owns) continue;
        const bool in_flight = in_step(s) || block_holds(s.req->id) || s.export_busy();
        close_request(s, ReqState::Failed, "media_error", in_flight,
                      /*publish=*/false, status < 0 ? status : RAD_E_INVAL,
                      why ? why : "media item cannot be encoded");
        ++n;
    }
    return n;
}

int Scheduler::fail_request(uint64_t id, int status, const char* why) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return RAD_E_NOTFOUND;
    SchedReq& s = *reqs_[(size_t)it->second];
    if (s.req->state == ReqState::Finished || s.req->state == ReqState::Cancelled ||
        s.req->state == ReqState::Failed)
        return RAD_OK;
    const bool in_flight = in_step(s) || block_holds(id) || s.export_busy();
    close_request(s, ReqState::Failed, "draft batch build failed", in_flight, true,
                  status, why ? why : rad_strerror(status));
    wake();
    return RAD_OK;
}

int Scheduler::fail_running(int status, const char* why) {
    std::lock_guard<std::mutex> lk(mu_);
    int n = 0;
    const std::vector<int32_t> live(running_);   /* close_request erases from the queue */
    for (int32_t slot : live) {
        SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req || s.req->state != ReqState::Running) continue;
        const bool in_flight = in_step(s) || block_holds(s.req->id) || s.export_busy();
        close_request(s, ReqState::Failed, "rows_lost", in_flight, /*publish=*/false, status, why);
        ++n;
    }
    if (pc_ && cfg_.prefix_cache) (void)pc_->reset();
    wake();
    return n;
}

int Scheduler::cancel(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return RAD_E_NOTFOUND;
    SchedReq& s = *reqs_[(size_t)it->second];
    if (s.req->state == ReqState::Finished || s.req->state == ReqState::Cancelled ||
        s.req->state == ReqState::Failed)
        return RAD_OK;

    /* Blocks go back now (spec §14), unless a step in flight, a drafter snapshot, or an in-flight
     * handoff copy out still names the request; then commit, sweep_deferred, or finish_export
     * releases them (SchedReq::pending_free). */
    const bool in_flight = in_step(s) || block_holds(id) || s.export_busy();
    close_request(s, ReqState::Cancelled, "cancelled", in_flight);
    /* The idle loop drains what a cancel releases. */
    wake();
    return RAD_OK;
}

/* ------------------------------------------------------------------ the copy out of a prefill */

void Scheduler::export_end(SchedReq& s) {
    s.export_cursor = -1;
    if (!s.exporting) {
        if (s.req && s.req->parcel_out) ++s.export_gen;
        return;
    }
    s.exporting = false;
    ++s.export_gen;
    n_exporting_.fetch_sub(1, std::memory_order_acq_rel);
}

void Scheduler::take_exports(std::vector<ExportDue>* out) {
    if (!out) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (ExportDue& d : exports_) out->push_back(std::move(d));
    exports_.clear();
    n_export_due_.store(0, std::memory_order_release);
}

bool Scheduler::export_live_locked(uint64_t id, uint32_t gen, bool is_final) const {
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return false;
    const SchedReq& s = *reqs_[(size_t)it->second];
    if (!s.req || s.export_gen != gen || s.req->state != ReqState::Running) return false;
    return is_final ? s.exporting : true;
}

bool Scheduler::begin_export_locked(uint64_t id, uint32_t gen, bool is_final) {
    if (!export_live_locked(id, gen, is_final)) return false;
    SchedReq& s = *reqs_[(size_t)by_id_.find(id)->second];
    s.export_copy = true;
    s.export_copy_gen = gen;
    return true;
}

bool Scheduler::begin_export_snap_locked(uint64_t id, uint32_t gen) {
    if (!export_live_locked(id, gen, /*is_final=*/true)) return false;
    SchedReq& s = *reqs_[(size_t)by_id_.find(id)->second];
    s.export_snap_copy = true;
    s.export_snap_gen = gen;
    return true;
}

void Scheduler::finish_export_snap(uint64_t id, uint32_t gen, bool fenced) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return;
    SchedReq& s = *reqs_[(size_t)it->second];
    if (!s.req) return;
    if (fenced && s.export_snap_copy && s.export_snap_gen == gen) {
        s.export_snap_copy = false;
        if (!s.export_busy()) {
            sweep_deferred();
            wake();
        }
    }
}

void Scheduler::finish_export(uint64_t id, uint32_t gen, int status, bool fenced, bool is_final,
                              bool copy_owned) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return;
    SchedReq& s = *reqs_[(size_t)it->second];
    if (!s.req) return;
    if (!export_live_locked(id, gen, is_final)) {
        /* Cancelled or failed while the copy was in flight: once the copy has landed or been
         * fenced, release only the pins owned by `gen`. Behind a failed fence they stay held.
         * Sub-chunks that failed before begin_export_locked pass copy_owned=false so they cannot
         * clear an earlier sub-chunk's unfenced export_copy pin for the same generation. */
        if (fenced && s.export_busy()) {
            if (copy_owned && s.export_copy && s.export_copy_gen == gen) s.export_copy = false;
            if (is_final && s.export_snap_copy && s.export_snap_gen == gen)
                s.export_snap_copy = false;
            if (!s.export_busy()) {
                sweep_deferred();
                wake();
            }
        }
        return;
    }
    if (fenced) {
        if (copy_owned && s.export_copy && s.export_copy_gen == gen) s.export_copy = false;
        if (is_final && s.export_snap_copy && s.export_snap_gen == gen) s.export_snap_copy = false;
    }
    if (!is_final) {
        /* Intermediate streaming chunk: on success the request keeps prefilling subsequent chunks;
         * on failure mark the parcel failed and close the prefill request cleanly (deferring free
         * if a step, drafter hold, failed fence, or final snapshot copy is still in flight). */
        if (status < 0) {
            if (s.req->parcel_out) {
                s.req->parcel_out->stream_failed.store(true, std::memory_order_release);
                s.req->parcel_out->state.store(status, std::memory_order_release);
            }
            const bool defer = !fenced || in_step(s) || block_holds(id) || s.export_busy();
            close_request(s, ReqState::Failed, "handoff", defer, /*publish=*/true,
                          status, "a streamed prefill chunk could not be copied out for the handoff");
            wake();
        }
        return;
    }
    if (status >= 0) {
        s.req->parcel_out->state.store(KVParcel::Ready, std::memory_order_release);
        close_request(s, ReqState::Finished, "handoff", /*defer_free=*/!fenced);
    } else {
        s.req->parcel_out->state.store(status, std::memory_order_release);
        close_request(s, ReqState::Failed, "handoff", /*defer_free=*/!fenced, /*publish=*/true,
                      status, "the prefix could not be copied out for the handoff");
    }
    wake();
}

void Scheduler::take_completed(std::vector<uint64_t>* out) {
    if (!out) return;
    out->clear();
    std::lock_guard<std::mutex> lk(mu_);
    if (!next_open_) { out->swap(completed_); return; }
    /* A request the next step still carries is held back: that step's sampler is staged for it
     * after this one commits, so its sampler state must outlive the finish by one step. */
    size_t keep = 0;
    for (uint64_t id : completed_) {
        auto it = by_id_.find(id);
        const bool held = it != by_id_.end() && reqs_[(size_t)it->second]->entry_next >= 0;
        if (held) completed_[keep++] = id;
        else out->push_back(id);
    }
    completed_.resize(keep);
}

void Scheduler::release_locked(SchedReq& s) {
    if (s.pending_free) { free_kv(s); s.pending_free = false; --n_deferred_; }
    if (s.reap_pending) { s.reap_pending = false; --n_deferred_; }
    by_id_.erase(s.req->id);
    s.req.reset();
    free_slots_.push_back(s.slot);
}

void Scheduler::free_kv(SchedReq& s) {
    kv_->free_sequence(s.req->id);
    drop_card(s);
}

void Scheduler::drop_card(SchedReq& s) {
    if (s.card < 0) return;
    free_cards_.push_back(s.card);
    s.card = -1;
}

bool Scheduler::block_holds(uint64_t id) const {
    for (const BlockSeq& d : block_) if (d.seq == id) return true;
    for (const SerialSeq& m : serial_) if (m.seq == id) return true;
    return false;
}

const Request* Scheduler::live_req(int32_t slot, uint64_t id) const {
    if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) return nullptr;
    const SchedReq& s = *reqs_[(size_t)slot];
    return (s.req && s.req->id == id) ? s.req.get() : nullptr;
}

void Scheduler::sweep_deferred() {
    if (n_deferred_ <= 0) return;
    for (auto& up : reqs_) {
        if (!up) continue;
        SchedReq& s = *up;
        if (!s.req || (!s.reap_pending && !s.pending_free)) continue;
        if (in_step(s)) continue;
        if (block_holds(s.req->id)) continue;
        if (s.export_busy()) continue;
        if (s.reap_pending) { release_locked(s); continue; }
        /* A free deferred on a drafter snapshot, for a request not yet reaped: only the blocks
         * go back. */
        free_kv(s);
        s.pending_free = false;
        --n_deferred_;
    }
}

bool Scheduler::has_deferred() const {
    std::lock_guard<std::mutex> lk(mu_);
    return n_deferred_ > 0;
}

void Scheduler::release_deferred() {
    std::lock_guard<std::mutex> lk(mu_);
    sweep_deferred();
}

void Scheduler::shutdown(const char* reason, int status) {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = true;
    closed_reason_ = reason ? reason : "the engine has stopped";
    closed_status_ = status < 0 ? status : RAD_E_STATE;
    /* Copied first: close_request erases from both queues. */
    std::vector<int32_t> live(running_);
    live.insert(live.end(), waiting_.begin(), waiting_.end());
    for (int32_t slot : live) {
        SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req) continue;
        close_request(s, ReqState::Failed, closed_reason_, /*defer_free=*/false,
                      /*publish=*/false, closed_status_, closed_reason_);
    }
    /* Nothing will commit again, so no entry of the last step still owns its slot. */
    step_open_ = false;
    next_open_ = false;
    for (auto& up : reqs_) if (up) { up->entry = -1; up->entry_next = -1; up->export_copy = false; up->export_snap_copy = false; up->reply_copy = false; }
    replies_.clear();
    reply_due_.store(false, std::memory_order_release);
    block_.clear();
    serial_.clear();
    for (auto& ip : enc_want_)
        if (ip) ip->cancelled.store(true, std::memory_order_release);
    enc_want_.clear();
    sweep_deferred();
}

int Scheduler::reap(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return RAD_E_NOTFOUND;
    int32_t slot = it->second;
    SchedReq& s = *reqs_[(size_t)slot];
    if (s.req->state == ReqState::Running || s.req->state == ReqState::Waiting ||
        s.req->state == ReqState::Preempted)
        return RAD_E_STATE;
    /* Not while a step in flight, a drafter snapshot, or an in-flight handoff copy still points at
     * the slot (SchedReq::reap_pending). For a drafter snapshot, keeping the Request alive rather
     * than dropping the row also preserves the row mapping the engine sized its readback from. */
    if (in_step(s) || block_holds(id) || s.export_busy()) {
        if (!s.reap_pending) ++n_deferred_;
        s.reap_pending = true;
        return RAD_OK;
    }
    release_locked(s);
    return RAD_OK;
}

bool Scheduler::retune(int64_t max_seqs, bool suffix, int suffix_min_match, int suffix_max,
                       float suffix_min_score) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!running_.empty() || !waiting_.empty()) return false;
    if (max_seqs < 1 || max_seqs > init_max_seqs_) return false;
    cfg_.max_seqs = max_seqs;
    cfg_.draft_suffix = suffix;
    cfg_.draft_suffix_min_match = suffix_min_match;
    cfg_.draft_suffix_max = suffix_max;
    cfg_.draft_suffix_min_score = suffix_min_score;
    return true;
}

int Scheduler::queue_snapshot(uint64_t* out, int max) const {
    std::lock_guard<std::mutex> lk(mu_);
    int n = 0;
    for (int32_t slot : waiting_) {
        if (n >= max) break;
        out[n++] = reqs_[(size_t)slot]->req->id;
    }
    return n;
}

/* Copied out under the step lock rather than handed out as pointers; see ReqStat. */
int Scheduler::requests(ReqStat* out, int max) const {
    std::lock_guard<std::mutex> lk(mu_);
    return requests_locked(out, max);
}

int Scheduler::requests_locked(ReqStat* out, int max) const {
    const int64_t now = mono_us();
    const int32_t n_groups = prog_ ? (int32_t)prog_->kv_groups.size() : 0;

    int n = 0;
    for (const auto& p : reqs_) {
        if (n >= max) break;
        if (!p || !p->req) continue;
        const SchedReq& s = *p;
        const Request&  r = *s.req;
        /* Closed requests are emitted from recent_done_ below with their frozen final counters. */
        if (r.state != ReqState::Waiting && r.state != ReqState::Preempted &&
            r.state != ReqState::Running)
            continue;
        ReqStat& o = out[n++];
        o.id              = r.id;
        o.state           = (int)r.state;
        o.running         = s.running;
        o.prompt_tokens   = (int64_t)r.prompt.size();
        o.computed_tokens = r.n_computed;
        o.cached_tokens   = r.n_cached;
        o.output_tokens   = (int64_t)r.output.size();
        o.max_tokens      = r.max_tokens;
        o.ctx_tokens      = s.seq_len();
        /* Blocks add up across paged groups, tokens do not: the groups share one token axis, so
         * summing tokens would count the context once per group against a pool capacity that is
         * one group's. The token figure is the largest group's, comparable with
         * SchedMetrics::kv_tokens_used. */
        o.kv_blocks = o.kv_tokens = 0;
        for (int32_t g = 0; g < n_groups; ++g) {
            const int64_t bt = kv_->block_tokens(g);
            if (bt <= 0) continue;                    /* stateful groups are not paged */
            const int64_t held = (int64_t)kv_->block_table(r.id, g).size();
            o.kv_blocks += held;
            if (held * bt > o.kv_tokens) o.kv_tokens = held * bt;
        }
        o.n_draft         = s.n_draft;
        o.draft_steps     = (int64_t)s.spec_steps;
        o.draft_tokens    = (int64_t)s.spec_tokens;
        o.draft_accepted  = (int64_t)s.spec_accepted;
        o.slot            = s.slot;
        o.lora_slot       = r.lora_slot;
        o.age_s           = (double)(now - s.arrived_us) / 1e6;
        o.ttft_s          = s.first_tok_us ? (double)(s.first_tok_us - s.arrived_us) / 1e6 : -1.0;
        o.prefill_s       = (s.first_tok_us && s.admitted_us)
                            ? (double)(s.first_tok_us - s.admitted_us) / 1e6 : -1.0;
        /* Since the first token, not admission, so time spent queued does not read as slow
         * decode. */
        const double dec = s.first_tok_us ? (double)(now - s.first_tok_us) / 1e6 : 0.0;
        o.decode_tps      = dec > 1e-3 ? (double)r.output.size() / dec : 0.0;
    }
    while (!recent_done_.empty() && now - recent_done_.front().closed_us > kRecentDoneUs)
        recent_done_.pop_front();
    for (const DoneStat& ds : recent_done_) {
        if (n >= max) break;
        out[n++] = ds.stat;
    }
    std::sort(out, out + n, [](const ReqStat& a, const ReqStat& b) { return a.id < b.id; });
    return n;
}

/* ------------------------------------------------------------------ drafting */
/* The request's committed history: prompt, then output. */
static TokenSeq history_of(const Request& r) {
    return TokenSeq{ r.prompt.data(), (int64_t)r.prompt.size(), r.output.data(),
                     (int64_t)r.output.size() };
}

/* Prompt-lookup drafting: find where the last few committed tokens last occurred in the same
 * sequence and propose what followed. On code, diffs and JSON it is right often enough to pay,
 * and a wrong guess costs only bandwidth, since the verify still emits the target's token. Built
 * in rather than a plugin because there is no model to load and no extra forward pass.
 *
 * Longest pattern and most recent occurrence first: a longer match predicts better, and falling
 * back to shorter ones only on a miss keeps common bigrams from dragging acceptance down. A
 * declared draft head calls set_draft() before step(), so this only fills an empty proposal.
 *
 * The occurrence comes from the sequence's own index (ngram.h): O(pattern) a lookup, plus the
 * n-grams the last commit added, rather than a scan of the context. */
int Scheduler::draft_ngram(SchedReq& s, int depth, int* match) const {
    if (match) *match = -1;
    if (depth <= 0 || !s.req) return 0;
    const Request& r = *s.req;
    const TokenSeq seq = history_of(r);
    if (seq.size() < 2) return 0;
    if (depth > RAD_SCHED_MAX_SPEC) depth = RAD_SCHED_MAX_SPEC;
    if (!debug_oracle_.empty()) {
        /* The harness: ids n.. of the plain run's continuation, each replaced by its neighbour id
         * where a hash of (n, position) falls under the miss rate. */
        const int64_t n = seq.nb;
        int d = 0;
        /* RADIANCE_DEBUG_ORACLE_MODE (a rollback test, WP13.0): where the first wrong draft sits.
         * Every draft from there on is wrong too, so the rows from it are rejected. Unset or
         * `miss`: each draft wrong at kDebugMiss, by hash. `right`: none. `wrong`: the first.
         * `random`: a hash picks the index (depth: all right). `close` / `close2`: the first /
         * second draft whose row (position size + d) is the last of an indexer group of 4, i.e.
         * the row that closes it is rejected. `after`: the first draft whose row follows a
         * closing row (the closing row is accepted). Position size - 1 is row 0. */
        int first_wrong = -1;
        const int mode = debug_oracle_mode_;
        if (mode != 0) {
            first_wrong = depth;
            auto mix = [&](uint64_t x) {
                x = (x + 1) * 0x9E3779B97F4A7C15ull;
                x ^= x >> 31; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 29;
                return x;
            };
            if (mode == 2) first_wrong = 0;
            else if (mode == 3) first_wrong = (int)(mix((uint64_t)n) % (uint64_t)(depth + 1));
            else if (mode >= 4) {
                int seen = 0;
                const int want = mode == 5 ? 1 : 0;
                for (int e = 0; e < depth; ++e) {
                    const int64_t pe = seq.size() + e;
                    if (mode == 6 ? (pe % 4 == 0) : (pe % 4 == 3)) {
                        if (seen++ == want || mode == 6) { first_wrong = e; break; }
                    }
                }
            }
        }
        for (; d < depth && n + d < (int64_t)debug_oracle_.size(); ++d) {
            uint64_t h = (uint64_t)(n * RAD_SCHED_MAX_SPEC + d + 1) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 31;
            h *= 0xbf58476d1ce4e5b9ull;
            h ^= h >> 29;
            const bool miss = first_wrong >= 0 ? d >= first_wrong
                                               : (double)(h >> 11) * 0x1.0p-53 < kDebugMiss;
            const int32_t t = debug_oracle_[(size_t)(n + d)];
            s.draft[d] = miss ? (int32_t)((t + 1) % (int32_t)prog_->meta.n_vocab) : t;
        }
        return d;
    }
    if (s.ngram_ix.owner() != r.id) s.ngram_ix.reset(r.id);
    return s.ngram_ix.propose(seq, cfg_.spec_ngram_min, cfg_.spec_ngram_max, depth, s.draft, match,
                              LookupGate::kLongMatch);
}

/* --draft-suffix: SuffixDecoding's chain for the sequence's committed history (suffix.h). */
int Scheduler::suffix_propose(SchedReq& s, int32_t* out, int* match) {
    if (match) *match = -1;
    if (!s.req) return 0;
    const Request& r = *s.req;
    const TokenSeq seq = history_of(r);
    const SuffixIndex::Out o =
        s.suffix_ix.propose(seq, r.id, cfg_.draft_suffix_min_match,
                            std::min({ cfg_.draft_suffix_max, (int)RAD_SCHED_MAX_SPEC,
                                       verify_rows_ - 1 }),
                            cfg_.draft_suffix_min_score, out);
    if (match && o.n > 0) *match = o.match;
    return o.n;
}

/* --draft-suffix: the same index brought up to `r`'s committed history without proposing. A chunk
 * of a prompt is indexed as it commits, while the card runs the next one, so the first decode does
 * not index the prompt (O(prompt) at 64K) inside the step that issues it (S-06). */
void Scheduler::suffix_index(SchedReq& s, const Request& r) {
    TokenSeq seq;
    seq.a = r.prompt.data();
    seq.na = (int64_t)r.prompt.size();
    seq.b = r.output.data();
    seq.nb = (int64_t)r.output.size();
    s.suffix_ix.index(seq, r.id, cfg_.draft_suffix_min_match, r.n_computed);
}

int Scheduler::lookup_into(SchedReq& s, int depth, int32_t* out, int* match, int match_cap) const {
    *match = 0;
    if (depth <= 0 || !s.req) return 0;
    const Request& r = *s.req;
    const TokenSeq seq = history_of(r);
    if (seq.size() < 2) return 0;
    if (depth > RAD_SCHED_MAX_SPEC) depth = RAD_SCHED_MAX_SPEC;
    if (s.ngram_ix.owner() != r.id) s.ngram_ix.reset(r.id);
    int m = -1;
    const int n = s.ngram_ix.propose(seq, cfg_.spec_ngram_min, cfg_.spec_ngram_max, depth, out, &m,
                                     match_cap);
    *match = n > 0 && m > 0 ? m : 0;
    return n;
}

/* ------------------------------------------------------------------ chunking */
int64_t Scheduler::chunk_end(const Request& r, int64_t n_target) const {
    if (rswa_windows_.empty() || !kv_->has_runtime_window(r.id)) return n_target;
    const int64_t prompt = (int64_t)r.prompt.size();
    return std::min(n_target, r.n_computed < prompt ? prompt : r.n_computed + 1);
}

/* A prefill chunk splits at the linear-state checkpoint interval so a checkpoint is always
 * written (spec §7.3; see scheduler.h).
 *
 * The checkpoint clamp comes before the quantum clamp. The interval is a multiple of the quantum,
 * so a chunk clamped to it is already aligned; in the other order a chunk past the checkpoint
 * would be rounded down and miss the boundary. */
int64_t Scheduler::plan_chunk(int64_t n_computed, int64_t n_target, int64_t budget,
                              int64_t* checkpoint_pos, int64_t keep_at, const Request* r) const {
    if (checkpoint_pos) *checkpoint_pos = -1;
    int64_t remaining = n_target - n_computed;
    if (remaining <= 0 || budget <= 0) return 0;

    int64_t want = remaining < budget ? remaining : budget;

    if (geo_.exact && geo_.grid > 0 && !geo_.checkpoints()) {
        /* --prefix-resume exact without linear checkpoints: when max_tok is not a multiple of the
         * quantum (budget > grid), cut at the cold-prefill grid boundary so every published prefix
         * is computed in whole grid chunks rather than a longer unaligned step. */
        const int64_t gf = geo_.grid_floor(n_computed + want);
        if (gf > n_computed && n_computed + want > gf) want = gf - n_computed;
    } else if (geo_.checkpoints() && geo_.exact) {
        /* --prefix-resume exact: checkpoints only where an idle cold prefill of this prompt starts
         * a chunk (ChunkGeometry::grid), so a hit that resumes at one recomputes the cold run's
         * own chunks. Splits at the interval and a span's end as nearest does (below). The tail
         * snapshot is at the start of the prompt's last chunk (tail_checkpoint), a boundary an
         * idle chunk already ends on, so it costs a copy and no step. A step that shares the
         * budget (another request, decode rows) may straddle it, and is split there. */
        const int64_t I = geo_.checkpoint_interval;
        const bool periodic = !geo_.window_ckpt || geo_.window_periodic;
        const int64_t next = periodic ? ((n_computed / I) + 1) * I : INT64_MAX;
        int64_t far = next;
        if (geo_.span > 1 && span_now_ && n_computed % I == 0 &&
            (n_computed >= I || cfg_.prefill_span_first))
            far = n_computed + geo_.span * I;
        if (n_computed + want > far)
            want = far - n_computed;
        else if (n_computed + want > next && n_computed + want < n_target)
            want = (n_computed + want) / I * I - n_computed;
        const int64_t tail = tail_checkpoint(n_target);
        if (tail > n_computed && n_computed + want >= tail) {
            want = tail - n_computed;
            if (checkpoint_pos) *checkpoint_pos = tail;
        } else if (periodic && (n_computed + want) % I == 0 && geo_.on_grid(n_computed + want)) {
            if (checkpoint_pos) *checkpoint_pos = n_computed + want;
        }
        /* A request's own checkpoint (Request::checkpoint_at), wherever it falls, as nearest
         * takes it: the head the request shares with others resumes there by design. */
        const int64_t keep = keep_at / geo_.quantum * geo_.quantum;
        if (keep > n_computed && keep <= n_computed + want && keep <= n_target) {
            want = keep - n_computed;
            if (checkpoint_pos) *checkpoint_pos = keep;
        }
    } else if (geo_.checkpoints()) {
        /* --prefix-resume nearest, or no prefix cache: interval checkpoints, and a tail snapshot
         * as deep in the prompt as the rules below allow. */
        const int64_t I = geo_.checkpoint_interval;
        int64_t next = ((n_computed / I) + 1) * I;      /* strictly after n_computed */
        /* Where a chat prompt's history ends (Request::history_end), on the quantum below it: the
         * next turn of the conversation parts from this prompt there, so a snapshot there is the
         * one it resumes from. It takes the tail snapshot's place (below): that one lies past the
         * history, inside the template's generation prompt, where only an identical prompt reaches
         * it, and as the session's deepest it would be the tip its retention keeps instead of this
         * one. It is taken where the tail would be (tail_checkpoint, at the history's end in place
         * of the prompt's): past the first interval and at least a quarter interval past the
         * interval snapshot below, or the snapshot slot a short prompt (a title or summary
         * request) takes evicts a long conversation's from the store, and a cut that gains little
         * costs a step. Either way no tail snapshot is taken past it. With the prefix cache on
         * (nothing else reads it) and --prefill-tail-snapshot on (an operator who turned the
         * tail's cut off turned this one off too). Not with a window snapshot, which keeps its own
         * margin inside its chunk, and not under exact (above), whose hits resume only on the cold
         * run's grid. */
        const bool chat = r && r->history_end > 0 && r->output.empty() && cfg_.prefix_cache &&
                          cfg_.prefill_tail_snapshot && !geo_.window_ckpt;
        /* On the 16-token nearest-resume grid, keep a checkpoint before a
         * rewritten suffix. Use the history end for chat, where the generation
         * prompt can change. Cut at a real step boundary just as for hist_cut:
         * this also handles a suffix that straddles the last two chunks. */
        int64_t editable = -1;
        const int64_t edit_end = chat ? r->history_end : n_target;
        if (geo_.tail_64 && keep_at <= 0 && r && !r->media && !r->score && !r->embed &&
            r->output.empty() && edit_end <= n_target &&
            n_target == (int64_t)r->prompt.size() && edit_end >= 2112) {
            // Keep the original minimum prompt size. On shorter intervals a
            // fixed 2048-token gap would suppress one in four 8K tails.
            const int64_t cut = (edit_end - 64) / geo_.quantum * geo_.quantum;
            if (cut % I >= std::min<int64_t>(2048, I / 32)) editable = cut;
        }
        const int64_t hist = editable > 0 ? editable :
                             chat ? std::max<int64_t>(tail_checkpoint(r->history_end), 0) : 0;
        int64_t hist_cut = hist;    /* 0 once it is taken inside the last chunk instead */
        if ((geo_.window_ckpt && !geo_.window_periodic) || (chat && next > r->history_end)) {
            /* An explicit tail-only policy should not pay for intermediate window copies or chunk
             * splits just to retire those snapshots; and a chat prompt's generation prompt does
             * not split or snapshot on an interval boundary past history_end. */
            next = INT64_MAX;
        }
        /* Otherwise a window keeps interval snapshots too (a tail-only one is unreachable after a
         * prompt edit; the ordinary retention policy bounds their storage), each splitting the
         * prefill at its boundary. The tail's is taken inside the chunk that carries it
         * (wtail below), so it splits nothing. */
        /* A span (ChunkGeometry::span) starts only on an interval boundary past the first
         * interval, and its chunk is the span's intervals in a row, each the piece a span of 1
         * makes a chunk of its own. Not from a prompt's start: the first interval may be served on
         * another path (QSA's dense attention below its exactness bound). Not from a tail
         * checkpoint: the pieces after it would no longer start on the interval. A chunk the
         * budget cuts short of the span's end steps back to the last boundary it crosses.
         * --prefill-span-first on spans from the prompt's start too: the first interval's rows
         * then read QSA's selection, which below the exactness bound holds the same keys as the
         * dense pass (summed in another order). */
        int64_t far = next;
        if (geo_.span > 1 && span_now_ && next < INT64_MAX) {
            if (n_computed % I == 0 && (n_computed >= I || cfg_.prefill_span_first))
                far = n_computed + geo_.span * I;
            else if (!geo_.exact && n_computed >= I && n_computed % I != 0)
                far = next + (geo_.span - 1) * I;
        }
        if (n_computed + want > far)
            want = far - n_computed;
        else if (n_computed + want > next && n_computed + want < n_target)
            want = std::min(n_computed + want, chat ? r->history_end : n_target) / I * I - n_computed;
        /* A window snapshot at the prompt's tail, a block short of its end (the next turn's
         * rendering may differ there), even where the prompt ends on an interval boundary. The
         * window's rows behind it are still held when the chunk ends (a window slides from a
         * step's first query, KVManager::recycle_window), so it is taken inside whichever chunk
         * carries that position, and the prompt is not split there: no extra step. It wins over
         * an interval snapshot at the same chunk's end, which lies past it. */
        const int64_t wtail = geo_.window_ckpt ? tail_checkpoint(n_target) : -1;
        if (wtail > n_computed && wtail <= n_computed + want) {
            if (checkpoint_pos) *checkpoint_pos = wtail;
        } else if ((geo_.window_ckpt && n_computed + want == next) ||
                   (!geo_.window_ckpt && (n_computed + want) % I == 0 &&
                    (!chat || n_computed + want <= r->history_end))) {
            if (checkpoint_pos) *checkpoint_pos = n_computed + want;
        } else if (n_computed + want == n_target) {
            /* Also one at the prompt's tail. The next turn resumes from the deepest snapshot
             * under its hit, which on the interval alone can be nearly an interval short of this
             * prompt's end, re-prefilled every turn. Linear state is what the chunk's last token
             * leaves, so the final chunk splits at the last quantum boundary and the remainder
             * (under a quantum) runs as the next step's chunk (tail_checkpoint decides when that
             * is worth it). A window's tail snapshot is taken above, inside its chunk. */
            /* A prefill alone in its spanned step whose plugin snapshots inside the step
             * (set_ckpt_inside) takes either snapshot below inside its last chunk, at the same
             * position, and runs to the prompt's end: the rows past it would otherwise be a step
             * of their own, which on a routed model reads nearly every expert for a few dozen
             * rows. Its tail snapshot splits nothing, so it is taken however few rows it lies
             * past the interval boundary below it (tail_checkpoint's in_step). */
            const bool inside = ckpt_inside_ && cfg_.prefill_tail_snapshot && geo_.span > 1 &&
                                span_now_ && cfg_.prefill_span > 1 && !geo_.window_ckpt;
            /* A history's end takes the tail's place, inside the last chunk as the tail would be,
             * by the in-step rule (then it cuts nothing, below), or as a cut (the loop at the end). */
            int64_t tail = -1;
            if (chat) {
                const int64_t h = inside ? tail_checkpoint(r->history_end, true) : hist;
                if (h > n_computed && h < n_computed + want) {
                    tail = h;
                    hist_cut = 0;
                }
            } else if (!geo_.window_ckpt && editable < 0) {
                tail = tail_checkpoint(n_target, inside);
                // Even a short remainder after an interval can hide the end
                // of a picture. Pay for a split below the usual quarter-interval
                // threshold only when it makes an additional item reusable.
                // Leave a quantum for the rewritten assistant prefix.
                const int64_t q = geo_.quantum;
                if (tail < 0 && cfg_.prefix_cache && cfg_.prefill_tail_snapshot &&
                    r && r->media && !r->score && !r->embed && r->output.empty() &&
                    n_target == (int64_t)r->prompt.size() &&
                    q > 0 && n_target >= 2 * q && keep_at <= 0) {
                    const int64_t at = (n_target / q - 1) * q;
                    const int64_t interval = n_target / I * I;
                    if (at > n_computed && at > interval) {
                        for (const auto& p : r->media->items) {
                            if (p.item && media_item_covered(*r, *p.item, at) &&
                                !media_item_covered(*r, *p.item, interval)) {
                                tail = at;
                                break;
                            }
                        }
                    }
                }
            }
            if (inside && tail > n_computed) {
                if (checkpoint_pos) *checkpoint_pos = tail;
            } else if (inside && n_computed + want > next) {
                if (checkpoint_pos)
                    *checkpoint_pos = std::min(n_computed + want, chat ? r->history_end : n_target) / I * I;
            } else if (!cfg_.prefill_tail_snapshot) {
                /* --prefill-tail-snapshot off: neither cut below, so the last chunk runs to the
                 * prompt's end; its snapshot is kept where that end is the tail (no cut). */
                if (tail == n_target && tail > n_computed && checkpoint_pos) *checkpoint_pos = tail;
            } else if (tail > n_computed) {
                want = tail - n_computed;
                if (checkpoint_pos) *checkpoint_pos = tail;
            } else if (n_computed + want > next) {
                /* A spanned last chunk with no tail checkpoint still ends on the last boundary it
                 * crosses, where a span of 1 writes the prompt's deepest checkpoint, and the rest
                 * (under a quarter interval) is the next chunk; otherwise the next turn would
                 * resume up to an interval earlier. */
                want = std::min(n_computed + want, chat ? r->history_end : n_target) / I * I - n_computed;
                if (checkpoint_pos) *checkpoint_pos = n_computed + want;
            }
        }
        /* When a prefill staging ring is active (stage_rows_ > 0) and a lone cold prompt's
         * final remainder would fall below stage_rows_, shift just enough rows from the first
         * chunk to the final chunk so both ends arm the staging ring without adding a step or
         * moving any checkpoint. Zero-op when no stager is active or the tail already qualifies. */
        if (stage_rows_ > 0 && !cfg_.prefix_exact && cfg_.prefix_cache &&
            cfg_.prefill_tail_snapshot && cfg_.prefill_span == 1 && geo_.span == 1 &&
            !geo_.window_ckpt && !chat && keep_at <= 0 && checkpoint_pos && *checkpoint_pos < 0 &&
            n_computed == 0 && want == budget && budget == cfg_.max_tok &&
            n_target > budget && n_target < I && budget >= 8192 && budget % (8 * geo_.quantum) == 0 &&
            r && !r->media && !r->score && !r->embed &&
            r->output.empty() && n_target == (int64_t)r->prompt.size() &&
            running_.empty() && waiting_.size() == 1 && plan_.e.empty() && took_.empty() &&
            reqs_[(size_t)waiting_.front()]->req.get() == r) {
            const int64_t rem = (n_target - 1) % budget + 1;
            if (rem < stage_rows_) {
                const int64_t tile = budget / 8;
                const int64_t floor_tile = (stage_rows_ + tile - 1) / tile * tile;
                const int64_t first = std::max(std::max(budget / 2, floor_tile),
                                               (rem + tile - 1) / tile * tile);
                if (first < budget && first >= stage_rows_ && budget - first + rem >= stage_rows_)
                    want = first;
            }
        }
        /* And one where the request asked (Request::checkpoint_at), on its quantum: the end of a
         * prefix other requests are about to start from. The history's end is kept beside it,
         * not in its place: the shared-head rule (admit_one) and the server's fan-out trunk set
         * checkpoint_at, and a chat request's head and history end are different points that
         * serve different requests. Whichever of the two this chunk crosses first cuts it; the
         * other is the next chunk's. */
        for (const int64_t at : { hist_cut, keep_at / geo_.quantum * geo_.quantum }) {
            if (at > n_computed && at <= n_computed + want && at <= n_target) {
                want = at - n_computed;
                if (checkpoint_pos) *checkpoint_pos = at;
            }
        }
    }

    if (want < remaining) {
        /* A non-final chunk must end on a quantum boundary measured from the sequence origin,
         * or the next chunk hands the linear kernel a partial tile and attention a partial
         * block. The final chunk may be short. */
        const int64_t Q = geo_.quantum;
        int64_t end = n_computed + want;
        int64_t aligned = end / Q * Q;
        if (aligned <= n_computed) {
            if (checkpoint_pos) *checkpoint_pos = -1;
            return 0;                     /* the budget left cannot hold one quantum */
        }
        if (aligned < end) {
            want = aligned - n_computed;
            /* A checkpoint at the old end goes with it (the chunk that reaches it takes it); a
             * window's tail snapshot the trimmed chunk still carries stays, or the next chunk
             * would start past it and the prompt take none. */
            if (checkpoint_pos && *checkpoint_pos > aligned) *checkpoint_pos = -1;
        }
    }
    if (r) {
        const int64_t fit = bidi_fit(*r, n_computed, n_target, want, budget);
        /* A trimmed chunk keeps a window snapshot it still carries (as above); a grown one drops it. */
        if (fit != want && checkpoint_pos && (fit > want || *checkpoint_pos > n_computed + fit))
            *checkpoint_pos = -1;
        want = fit;
    }
    return want;
}

/* A chunk that ended inside a run read both ways would give the run's rows of this chunk keys the
 * next chunk writes. So it ends before the run, on a quantum (and before every run that lands in,
 * as a video's frames do); a chunk that starts at or inside the run (nothing fits before it) runs
 * to the run's end, rounded up to a quantum unless the sequence ends first, past every run that
 * lands in, or waits for a step that holds that. A run no step holds is cut where the chunk falls,
 * and its rows see the run up to the cut (RadBatch::bidi_used). */
int64_t Scheduler::bidi_fit(const Request& r, int64_t n_computed, int64_t n_target, int64_t want,
                            int64_t budget) const {
    if (!prog_ || !prog_->encoder.bidirectional || !r.media || want <= 0) return want;
    const mm::PromptMedia& pm = *r.media;
    const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
    /* The run read both ways that a chunk ending at `end` would cut, or null. */
    auto cut = [&](int64_t end) -> const mm::RopeLayout::Run* {
        if (end >= n_target) return nullptr;
        const mm::RopeLayout::Run* run = pm.rope.run_at(end);
        if (!run || run->tok == end || pm.items[(size_t)run->item].item->kind == mm::Kind::Audio)
            return nullptr;
        return run;
    };
    int64_t end = n_computed + want;
    for (const mm::RopeLayout::Run* run = cut(end); run; run = cut(end)) {
        const int64_t before = (int64_t)run->tok / Q * Q;
        if (before <= n_computed) break;
        end = before;
    }
    if (!cut(end)) return end - n_computed;
    for (const mm::RopeLayout::Run* run = cut(end); run; run = cut(end))
        end = std::min<int64_t>(n_target, ((int64_t)run->tok + run->n + Q - 1) / Q * Q);
    if (end - n_computed <= budget) return end - n_computed;
    return end - n_computed > cfg_.max_tok ? want : 0;
}

/* The tail checkpoint of a `target`-token prompt, or -1. Under --prefix-resume exact, where its
 * last chunk starts (below). Under nearest, its last quantum boundary, only past the first
 * interval (a shorter prompt is cheap to redo) and only where it gains at least a quarter
 * interval over the interval checkpoint below it, which pays for the extra step; a window
 * snapshot follows its own rule (below). A snapshot taken inside the last chunk (`in_step`)
 * costs no step, only its copy, and is taken wherever it lies past the interval below it. */
int64_t Scheduler::tail_checkpoint(int64_t target, bool in_step) const {
    const int64_t I = geo_.checkpoint_interval, Q = geo_.quantum;
    if (I <= 0 || Q <= 0) return -1;
    if (geo_.exact) {
        /* --prefix-resume exact: where the prompt's last chunk starts on the resume grid, so an
         * exact repeat re-prefills that chunk as the cold run did, and an appended turn that chunk
         * and what it added. A window snapshot keeps nearest's margin (next comment): the grid
         * point under the end less a block. From the first interval on, as nearest's linear-state
         * rule (a window's lower floor, kWindowSnapshotMin, is nearest's only). */
        const int64_t margin = geo_.window_ckpt ? std::max<int64_t>(Q, 16) : 1;
        const int64_t t = geo_.grid_floor(target - margin);
        if (geo_.window_ckpt) return t >= I ? t : -1;
        return t > I ? t : -1;
    }
    const int64_t tail = target / Q * Q;
    /* A window snapshot is taken at the tail of a prompt, a block short of its end: the next turn
     * re-renders the last few tokens (the generation prompt is replaced by the reply), and a
     * snapshot past where the two renderings diverge is unreachable. Prompts that left fewer than
     * ~8 tokens in their last block always missed. It is taken where that position is at least
     * kWindowSnapshotMin, or an interval where that is lower: from a 528-token prompt at a quantum
     * of 16. The snapshot is the only way a hit resumes on a model whose windowed layers the cache
     * does not index, so the floor is low: copying the window out and back costs a few
     * milliseconds, recomputing the prompt a prefill. */
    if (geo_.window_ckpt) {
        const int64_t t = (target - std::max<int64_t>(Q, 16)) / Q * Q;
        return t >= std::min<int64_t>(I, kWindowSnapshotMin) ? t : -1;
    }
    if (in_step) return tail > I && tail % I != 0 ? tail : -1;
    return tail > I && tail - tail / I * I >= std::max<int64_t>(Q, I / 4) ? tail : -1;
}

/* ------------------------------------------------------------------ a prefill sharing a step */
void Scheduler::set_span_min(int64_t tokens) {
    span_min_ = tokens > 0 ? tokens : 0;
    if (geo_.span <= 1) return;
    if (cfg_.prefill_span_min >= 0) {
        /* The deployment's own bound (--prefill-span-min), whatever the experts' placement. */
        if (span_min_ > 0)
            RAD_INFO("scheduler: --prefill-span-min %lld: a prefill spans when it is %lld tokens "
                     "or longer", (long long)cfg_.prefill_span_min, (long long)span_min_);
        else
            RAD_INFO("scheduler: --prefill-span-min 0: every prefill alone in its step spans from "
                     "its second interval on");
    } else if (span_min_ > 0) {
        RAD_INFO("scheduler: --prefill-span: a prefill spans when it is %lld tokens or longer -- "
                 "routed experts are read from host memory, and the arena a spanned step takes is "
                 "room they lose for it", (long long)span_min_);
    }
}

void Scheduler::set_stage_rows(int64_t rows) {
    stage_rows_ = rows > 0 ? rows : 0;
    const int64_t n = cfg_.busy_prefill_chunk;
    if (n == 0) {
        RAD_INFO("scheduler: --busy-prefill-chunk off: a prefill chunk takes every token the step "
                 "has left, so decode rows behind it and requests waiting to start get none until "
                 "it ends");
        return;
    }
    const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
    if (n > 0) {
        RAD_INFO("scheduler: --busy-prefill-chunk %lld: a prefill chunk sharing a step with other "
                 "work takes at most %lld tokens of it", (long long)n, (long long)(n / Q * Q));
        if (stage_rows_ > 0 && n < stage_rows_)
            RAD_WARN("scheduler: --busy-prefill-chunk %lld is under the %lld-token step the prefill "
                     "stager overlaps at: a held-back chunk alone reads every routed layer's "
                     "pooled experts synchronously, which slows a long prefill far more than the "
                     "smaller step saves (leave it at auto, which keeps the floor, or set "
                     "at least %lld)", (long long)n, (long long)stage_rows_,
                     (long long)stage_rows_);
        return;
    }
    RAD_INFO("scheduler: --busy-prefill-chunk auto: a prefill chunk sharing a step leaves decode "
             "rows and waiting requests their room and keeps at least %lld tokens%s",
             (long long)std::max(Q, stage_rows_ / Q * Q),
             stage_rows_ > 0 ? " (the prefill stager's smallest pass)" : "");
}

/* How much of the step a prefill chunk may take when other work wants in.
 *
 * Uncapped, a prefill row takes every token the step has left, and on a prompt of a few hundred
 * thousand tokens that lasts a minute or more, during which decode rows behind it get nothing and
 * admission never runs. The cap leaves `reserve` (computed by step()) and never goes under the
 * floor: the smallest step the prefill stager overlaps, rounded down to the quantum, or one
 * quantum with no stager. A smaller step reads every routed layer's pooled experts
 * synchronously, which costs a long prefill far more than sharing saves.
 *
 * Chunks end on the checkpoint interval (plan_chunk), so a chunk held short leaves a remainder,
 * about the size of the reserve, as the next step's whole chunk. When that would be under the
 * floor, the interval is split into two chunks at or above the floor instead. */
int64_t Scheduler::busy_cap(int64_t n_computed, int64_t n_target, int64_t budget,
                            int64_t reserve, bool shared, bool rows_only,
                            int64_t mixed_target_shares, int64_t mixed_target_decode_reserve) const {
    const int64_t mode = cfg_.busy_prefill_chunk;
    if (budget <= 0) return budget;
    const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
    /* Long-prefill fair share (vLLM's long_prefill_token_threshold), applied to whatever cap the
     * rest of this function settles on: when another request is eligible and this one would take a
     * big chunk, hold it to N, floored by the fair share of the token budget. A lone prefill still
     * gets the whole budget, so TTFT does not suffer when there is nobody to starve. Off (0), this
     * is the plain clamp. */
    const auto finish = [&](int64_t cap) -> int64_t {
        const int64_t long_thr = cfg_.long_prefill_token_threshold;
        const int64_t eligible = (int64_t)running_.size() + (int64_t)waiting_.size();
        if (long_thr > 0 && eligible > 1 && n_target - n_computed > long_thr)
            cap = std::min(cap, std::max(long_thr, budget / eligible));
        return std::min(std::max(cap, Q), budget);
    };
    if (mode == 0 && !mixed_target_active_) return finish(budget);
    /* Auto holds a chunk back only for work that would otherwise get nothing this step: rows
     * behind it, or a request waiting to start. Rows planned ahead of it are in the step anyway.
     * An explicit N trades prefill speed for every other row's latency, so it applies whenever
     * the chunk shares the step. */
    if (reserve <= 0 && !(mode > 0 && shared) && !(mixed_target_active_ && shared)) return finish(budget);
    reserve = std::max<int64_t>(reserve, 0);

    int64_t cap = mode == 0 ? budget : budget - reserve;
    if (mode > 0) {
        /* The operator's number, with no floor; set_stage_rows warns when it is under the
         * stager's step. */
        cap = std::min(cap, mode);
    } else if (mode < 0) {
        const int64_t floor = std::max(Q, stage_rows_ / Q * Q);
        cap = std::max(cap, floor);
        const int64_t remaining = n_target - n_computed;
        int64_t span = remaining;                       /* where this run of chunks must end */
        if (geo_.checkpoints() && !geo_.window_ckpt) {
            const int64_t I = geo_.checkpoint_interval;
            span = std::min(span, ((n_computed / I) + 1) * I - n_computed);
        }
        /* ...but not for decode rows alone: their reserve is a few tokens, so the chunk ends a
         * quantum short and the next step finishes the interval, a step pair a prefill already
         * runs when decode rows are ahead of it. Halving would hold a long prompt to
         * half-interval chunks while anything decodes behind it, which costs more. The split is
         * for a share (a waiting request, another prefill), which lasts a step or two. */
        if (!rows_only && cap < span && span - cap < floor && span - floor >= floor)
            cap = span - floor;
    }
    /* Apply the decoder reservation after the auto staging floor. Otherwise the floor can raise
     * a reduced cap back to the whole budget, exclude the decoder, and prevent feedback. */
    if (mixed_target_active_ && mixed_target_decode_reserve > 0)
        cap = std::min(cap, budget - mixed_target_decode_reserve);
    if (mixed_target_active_ && mixed_target_.cap() > 0) {
        mixed_target_shares = std::max<int64_t>(0, mixed_target_shares);
        /* The learned cap may not push a chunk under the prefill stager's smallest step: below it
         * every routed layer reads its pooled experts synchronously, which costs a long prefill
         * far more than the shorter step buys (set_stage_rows warns about the same for an explicit
         * cap). A target shorter than one floor-sized step is then missed rather than broken, and
         * the misses stay visible in the counters. */
        const int64_t floor_share = std::max(Q, stage_rows_ / Q * Q);
        /* Share the aggregate allowance evenly among this prefill and those expected later in
         * the step. Stable queue order must not let the first request consume the cap while the
         * others receive only the floor on every step. If the learned cap cannot hold the floor
         * apiece, the effective allowance grows just enough to make progress; this may miss an
         * impossible target, but it cannot silently starve a queued prompt. */
        const int64_t floor = mixed_target_prefill_planned_ +
                              (mixed_target_shares + 1) * floor_share;
        const int64_t allowance = std::max(mixed_target_.cap(), floor);
        const int64_t left = std::max<int64_t>(0, allowance - mixed_target_prefill_planned_);
        const int64_t participants = mixed_target_shares + 1;
        const int64_t fair = left / participants / Q * Q;
        if (fair < Q || cap < Q) return 0;
        cap = std::min(cap, fair);
    }
    return finish(cap);
}

/* ------------------------------------------------------------------ decode-only steps */
/* How many decode-only steps follow a chunk that ran beside decoding sequences
 * (--prefill-interleave). N as given; under auto, as many as fit in Config::prefill_interleave_share of a chunk
 * step's measured time at a decode step's, so the prefill gives up at most a fifth of its rate
 * (a quarter of a chunk step) however many sequences decode, and the decoders get the steps that
 * share buys: several where decode steps are cheap beside the chunk, none where one costs more
 * than a quarter of it (they still ride every chunk). One until both costs are measured, which
 * takes the first decode-only step. Both are wall times read off step_finished, so under auto
 * which steps carry a chunk follows the device's timing and differs from run to run; a number
 * schedules the same steps every time. */
void Scheduler::step_cost_locked(bool chunk, double seconds) {
    double& ema = chunk ? ema_chunk_s_ : ema_decode_s_;
    ema = ema > 0.0 ? ema + kInterleaveEma * (seconds - ema) : seconds;
}

void Scheduler::note_step_cost(bool chunk, double seconds) {
    std::lock_guard<std::mutex> lk(mu_);
    if (seconds > 0) step_cost_locked(chunk, seconds);
}

int64_t Scheduler::interleave_steps_for(double chunk_s) const {
    if (cfg_.prefill_interleave >= 0) return cfg_.prefill_interleave;
    if (chunk_s <= 0.0 || ema_decode_s_ <= 0.0) return 1;
    const double n = cfg_.prefill_interleave_share * chunk_s / ema_decode_s_;
    return n >= (double)kInterleaveAutoMax ? kInterleaveAutoMax : (int64_t)n;
}

/* ------------------------------------------------------------------ the layer-sliced chunk */

/* S-02's m law (§2.2 of notes/backlog/design/S-02.md). `--chunk-slices N` fixes m = N; `auto` derives it
 * from the learned step costs: m = clamp(ceil(C / target), 1, min(8, 1 + floor(cost_pct * C / D))) -- enough
 * slices to bring a sub-step to the target, no more of them than the decode wait they add may buy (the
 * cap is what keeps a chunk from growing by more than `cost_pct` percent). The chunk itself must be at
 * least 128 rows (rule 2 of §2.3) and the trunk at least two layers, or a slice has nothing to run.
 * 1 means "do not slice". */
int32_t Scheduler::chunk_slice_count(int64_t tokens) const {
    if (!slice_ok_ || cfg_.chunk_slices == 0 || n_layers_ < 2) return 1;
    if (tokens < 128) return 1;
    int32_t m = 0;
    if (cfg_.chunk_slices > 0) {
        m = (int32_t)cfg_.chunk_slices;
    } else {
        const double C = ema_chunk_s_, D = ema_decode_s_;
        if (C <= 0.0 || D <= 0.0) return 1;   /* nothing measured yet: leave the chunk whole */
        const double target = (double)cfg_.chunk_slice_target_ms / 1000.0;
        if (target <= 0.0) return 1;
        int32_t top = 1 + (int32_t)std::floor((double)cfg_.chunk_slice_cost_pct / 100.0 * C / D);
        if (top > 8) top = 8;
        m = (int32_t)std::ceil(C / target);
        if (m > top) m = top;
    }
    if (m > 8) m = 8;
    if (m > n_layers_) m = n_layers_;   /* at least one layer a slice */
    return m < 2 ? 1 : m;
}

int32_t Scheduler::next_prefill_first_layer(bool next_plan) const {
    const StepPlan& p = next_plan ? plan_next_ : plan_;
    if (p.slice_m > 0 && !p.slice_last) return p.layer_hi;
    return 0;
}

/* The next sub-step's rows: the frozen decode rows, one token each, then the carried chunk. The
 * chunk's row base is therefore the same on every sub-step, which is what lets a plugin keep its
 * transient row state and resume at layer_lo. */
void Scheduler::fill_group_step(StepPlan& p, bool ahead) {
    p.slice_m = group_.n_slices;
    p.slice_j = group_.next;
    p.layer_lo = group_.lo;
    p.slice_last = group_.next + 1 >= group_.n_slices;
    p.layer_hi = p.slice_last ? n_layers_
                              : (int32_t)(((int64_t)(group_.next + 1) * n_layers_) / group_.n_slices);
    p.n_spec = 0;
    p.spec_is_tree = tree_;
    p.phase = RAD_PHASE_MIXED;

    int32_t row = 0;
    for (int32_t slot : group_.dec) {
        SchedReq& s = *reqs_[(size_t)slot];
        Request& r = *s.req;
        StepEntry e;
        e.req = &r;
        e.seq = r.id;
        e.slot = slot;
        e.card = s.card;
        e.n_tokens = 1;
        /* Planned the way a decode step plans its row: after the previous sub-step committed,
         * n_computed is the last committed token and it is on the host, so the row is host-staged
         * at that position. Issued ahead of that commit the token is not on the host yet, so the
         * card owns the row (dev) exactly as a plain ahead decode row's, and ctx_len is only the
         * position ceiling: ADV_TRUNK restages the token and its position from the StepSlot. */
        e.ctx_len = (int32_t)(r.n_computed + (ahead ? 1 : 0));
        e.n_spec = 0;
        e.n_accepted = r.n_accepted + 1;
        e.conv_cursor = s.conv_cursor;
        e.draft = s.draft;
        e.n_draft = 0;
        e.is_prefill = false;
        e.produces_token = true;
        e.dev = ahead;
        e.dev_tok = row;
        e.dev_out = row;
        e.dev_aux = 0;
        if (ahead) s.entry_next = (int32_t)p.e.size(); else s.entry = (int32_t)p.e.size();
        p.e.push_back(e);
        p.n_tok += 1;
        ++row;
    }
    p.n_seq_decode = (int64_t)group_.dec.size();
    p.n_tok_decode = (int64_t)group_.dec.size();

    StepEntry ce = group_.entry;
    ce.n_tokens = group_.n_tokens;
    ce.n_spec = 0;
    ce.n_draft = 0;
    ce.draft = nullptr;
    ce.draft_parent = nullptr;
    ce.hidden_row = -1;
    ce.hidden_n = 0;
    ce.ckpt_restore = -1;
    /* The checkpoint is the state after the chunk's last token read through every layer. Before
     * the last sub-step the layers above layer_hi have not written this chunk's keys and values,
     * so a snapshot now would be partial and must neither be taken nor published (S-02 D4). The
     * carried entry keeps its slot and token until then. */
    if (!p.slice_last) {
        ce.ckpt_slot = -1;
        ce.ckpt_tok = -1;
    }
    ce.dev = false;
    ce.dev_tok = 0;
    ce.dev_aux = 0;
    ce.produces_token = p.slice_last && group_.produces_token;
    ce.dev_out = ce.produces_token ? row : -1;
    SchedReq& cs = *reqs_[(size_t)group_.slot];
    if (ahead) cs.entry_next = (int32_t)p.e.size(); else cs.entry = (int32_t)p.e.size();
    cs.sched_tokens = group_.n_tokens;
    cs.n_draft = 0;
    p.e.push_back(ce);
    p.n_tok += group_.n_tokens;

    group_.lo = p.layer_hi;
    ++group_.next;
    ++m_.substeps;
}

bool Scheduler::plan_group_slice() {
    if (!group_.active) return false;
    fill_group_step(plan_, false);
    return true;
}

bool Scheduler::plan_group_ahead() {
    if (!group_.active || group_.next >= group_.n_slices) return false;
    fill_group_step(plan_next_, true);
    return true;
}

/* Decide whether the mixed step just planned opens a group (§2.3 of the design). Every refusal
 * here leaves the step exactly as it was: one whole chunk with its decode rows. */
bool Scheduler::start_group() {
    if (!slice_ok_ || cfg_.chunk_slices == 0 || n_layers_ < 2) return false;
    if (plan_.phase != RAD_PHASE_MIXED || plan_.n_tok_decode <= 0) return false;
    if (plan_.n_spec != 0) return false;   /* drafting inside a group would move the base */
    int32_t pf = -1;
    for (int32_t i = 0; i < (int32_t)plan_.e.size(); ++i) {
        const StepEntry& e = plan_.e[(size_t)i];
        if (e.is_prefill) {
            if (pf >= 0) return false;      /* one chunk a step, or the base is not one row */
            pf = i;
            continue;
        }
        if (e.n_spec != 0 || e.n_tokens != 1) return false;
    }
    if (pf < 0) return false;
    const StepEntry ce = plan_.e[(size_t)pf];
    /* A checkpoint inside the chunk, or a restore from a prefix hit, is one whole pass. */
    if (ce.ckpt_restore >= 0) return false;
    if (ce.ckpt_tok >= 0 && ce.ckpt_slot >= 0 && ce.ckpt_tok + 1 < ce.n_tokens) return false;
    const int32_t m = chunk_slice_count(ce.n_tokens);
    if (m < 2) return false;
    /* Reserve the frozen decode rows' KV for the whole group now: no sub-step may fail an
     * ensure, and a shortfall is one more reason to leave the chunk whole. */
    for (int32_t i = 0; i < pf; ++i) {
        const StepEntry& e = plan_.e[(size_t)i];
        if (kv_->ensure_from(e.seq, e.ctx_len + m, e.ctx_len) < 0) return false;
    }
    group_.active = true;
    group_.slot = ce.slot;
    group_.n_tokens = ce.n_tokens;
    group_.n_slices = m;
    group_.next = 1;                 /* sub-step 0 is the step just planned */
    group_.lo = (int32_t)((int64_t)n_layers_ / m);
    group_.produces_token = ce.produces_token;
    group_.entry = ce;
    group_.dec.clear();
    for (int32_t i = 0; i < pf; ++i) group_.dec.push_back(plan_.e[(size_t)i].slot);

    plan_.slice_m = m;
    plan_.slice_j = 0;
    plan_.layer_lo = 0;
    plan_.layer_hi = group_.lo;
    plan_.slice_last = false;
    ++m_.steps_sliced;
    ++m_.substeps;
    /* The chunk plans its token once, on the last sub-step; unmasked it would emit m of them. */
    StepEntry& e = plan_.e[(size_t)pf];
    e.produces_token = false;
    e.dev_out = -1;
    return true;
}

int64_t Scheduler::interleave_steps() const {
    return interleave_steps_for(ema_chunk_s_);
}

/* ------------------------------------------------------------------ preemption */
Scheduler::PreemptResult Scheduler::preempt_back() {
    int32_t slot = running_.back();
    SchedReq& s = *reqs_[(size_t)slot];
    if (s.export_busy()) return PreemptResult::Skipped;   /* GPU gather/snapshot in flight: blocks must stay held */
    Request& r = *s.req;

    /* Preemption by recompute: the blocks go back and the request restarts from zero. Its output
     * is the tail of its token sequence, so it simply re-prefills prompt ++ output. What it computed
     * is published first: the recompute adopts it from the cache, and under pressure the cache gives
     * the blocks back (the newest entries last). */
    const bool published = publish_prefix(s);
    /* Lost only when not published: published KV is the cache's now, counted if it gives it up. */
    if (!published) m_.preempted_tokens += r.n_computed;
    /* Its blocks go: a copy out of them stops here, and starts over once the recompute (which
     * adopts what was just published) is back at the prompt's end. */
    export_end(s);
    kv_->preempt(r.id);
    drop_card(s);
    r.n_computed = 0;
    r.n_cached = 0;
    r.n_accepted = 0;
    r.state = ReqState::Preempted;
    s.preempted_us = mono_us();
    server::sink_preempted(r.sink);
    s.drafter_reset();
    /* Also clear the request's own window. The sampler stages 1 + Request::n_draft rows
     * (Sampler::build_step), and a drafter may have set it for the step this preemption removed;
     * left standing, the recompute's first sampled step stages rows its batch lacks and every
     * later request in the step samples another's logits row. */
    r.n_draft = 0;
    r.draft = nullptr;
    s.running = false;

    running_.pop_back();
    queue_insert(waiting_, slot);   /* original arrival -> the front of its priority class */
    ++m_.preemptions;
    return published ? PreemptResult::PreemptedPublished : PreemptResult::Preempted;
}

/* ------------------------------------------------------------------ admission */
/* Admission checks the KV budget before a request enters running; a request admitted without the
 * blocks to run would be preempted on its first step, a full recompute for nothing. */
int Scheduler::admit_one(SchedReq& s, int64_t budget, int64_t reserve,
                         int64_t mixed_target_shares, bool independent) {
    idle_refuse_ = false;
    room_wait_ = false;
    if (s.restoring) {
        /* Async host-tier KV restore is still in flight (poll_restores() at step start did not
         * report completion yet): do not run overdue eviction or block ready peers behind it. */
        admit_next_step_ = true;
        return kAdmitWait;
    }
    Request& r = *s.req;

    /* A REQUEST THAT WAS PREEMPTED WAITS FOR ROOM FOR THE WHOLE RECOMPUTE, plus one block of
     * headroom for every sequence already running. Admitting it on a shortfall is what turns
     * preemption into a loop: it prefills a chunk, the pool refuses the next step, it is taken
     * back to zero, and the same chunk is attempted again. The predicate counts blocks the cache
     * can lend back, not cache-held entries, so an overdue request reclaims first; a fresh one
     * reclaims inside ensure() below. */
    if (r.state == ReqState::Preempted) {
        const bool idle = running_.empty() && took_.empty();
        if (preempt_wait_overdue(s) || idle || preempted_could_prefill(s)) {
            int rounds = 0;
            while (!preempted_can_prefill(s) && rounds < kEvictRounds &&
                   cfg_.prefix_cache && pc_ && pc_->evict(kEvictBlocks) > 0)
                ++rounds;
            /* Nothing else is running, so a missing state slot will not come back by waiting.
             * Put leaked slots back, then admit. A recompute the empty pool cannot hold is
             * failed below (spec §17) rather than left in kAdmitWait, which parks the engine.
             * A request this pass has just admitted is not in running_ yet, and it runs. */
            if (!preempted_can_prefill(s) && idle && !restore_busy())
                (void)kv_->release_idle_states();
        }
        if (!preempted_can_prefill(s)) {
            if (!(idle && !restore_busy() && preempt_wait_overdue(s) &&
                  kv_->can_ever_fit(s.seq_len())))
                return kAdmitWait;
        }
    }

    if (!kv_->has_sequence(r.id)) RAD_TRY(kv_->add_sequence(r.id));

    /* R-SWA: the visible set becomes [0, prompt) plus a ring of W once the prompt is placed. The
     * floor is this sequence's own prompt length (image tokens included, they are prompt rows),
     * and it is armed here rather than at the prefill's end so no checkpoint is reserved for the
     * sequence: a snapshot would describe a window the sequence no longer has (set_window). */
    auto arm_rswa = [&]() -> int {
        for (const RswaWindow& w : rswa_windows_) {
            const int wrc = kv_->set_window(r.id, (int64_t)r.prompt.size(), w.tokens);
            if (wrc < 0) {
                RAD_WARN("request %llu: runtime window of %lld tokens over a %zu-token prompt: %s",
                         (unsigned long long)r.id, (long long)w.tokens, r.prompt.size(),
                         rad_strerror(wrc));
                return wrc;
            }
        }
        return RAD_OK;
    };
    if (const int wrc = arm_rswa(); wrc < 0) return wrc;

    /* A fresh attempt: nothing looked up or counted yet. A request that kept an earlier
     * attempt's hit (n_computed > 0) keeps what it found. */
    if (r.n_computed == 0) {
        s.ckpt_src = -1;
        s.hit_attn = 0;
        s.hit_owed = true;
        s.hit_cut = SchedReq::HitCut::None;
    }

    /* Check what no hit can change first (a free card index, a budget that fits a chunk): a
     * restore copies the whole context back, and an admission refused after it would repeat the
     * copy on the next attempt. */
    if (s.card < 0 && free_cards_.empty()) return RAD_E_FULL;
    if (budget < std::max<int64_t>(geo_.quantum, 1) && budget < s.seq_len() - r.n_computed)
        return RAD_E_FULL;

    /* A fresh prefill the room gate below would refuse whatever the cache gives up is refused
     * here, before the restore. The restore copies the whole chain back from the host and the
     * gate's reclaim pushes the rest of the cache out to make room; with a long sequence running
     * beside a long waiter neither can succeed, and the chain the refusal holds is not safe from
     * the next eviction (PrefixCache::trim does not spare holds), so every step copied the same
     * chain in and dropped it again: 21K entries a second with one 183K-token sequence decoding
     * beside four waiters of 136-202K. Nothing is lost by waiting: the chain stays on the host
     * for the attempt that can fit. An idle engine goes on to the gate, which fails a prompt the
     * empty pool cannot hold. */
    const bool runners_busy = !(running_.empty() && took_.empty());
    if (cfg_.prefill_room_gate && r.state != ReqState::Preempted &&
        (int64_t)r.n_computed < (int64_t)r.prompt.size() &&
        runners_busy && !fresh_prefill_could_fit(s)) {
        room_wait_ = true;
        return kAdmitWait;
    }

    if (r.n_computed == 0 && cfg_.prefix_cache) {
        /* Restore before the lookup, which stops at the first block the tiers hold. This is
         * where a cold session gets its context back for the cost of a copy instead of a
         * prefill.
         *
         * A sequence closed while a step issued ahead still read its blocks keeps them until the
         * next commit, and the room a restore makes cannot include them yet: a request right
         * behind another conversation's last turn would come back cut and prefill the rest. Such
         * a restore waits one step, once, instead of being cut. Likewise, while active runners
         * hold blocks in the pool, a request that fits in an empty pool asks for a whole restore
         * and waits for a runner to free room rather than cutting its cached prefix. */
        const bool defer_wait = n_deferred_ > 0 && !s.restore_waited;
        const bool hold_for_runners = runners_busy && kv_->can_ever_fit(s.seq_len() + 1);
        const bool whole_only = defer_wait || hold_for_runners;
        int64_t avail_free = INT64_MAX;
        if (hold_for_runners) {
            const auto& cg = pc_->cached_groups();
            for (int32_t g : cg) avail_free = std::min(avail_free, kv_->free_blocks(g));
            if (avail_free == INT64_MAX) avail_free = 0;
            if (!defer_wait && s.restore_wait_free >= 0 && avail_free <= s.restore_wait_free) {
                room_wait_ = true;
                return kAdmitWait;
            }
        }
        const RestoreResult rr = pc_->restore(r, whole_only);
        /* Once handoff_import() is done with the parcel (imported == true), drop Request's hold
         * immediately so P2P staging slots and the host snapshot slot return to their pools as
         * soon as Engine::import_hold_ drains (one step), rather than staying pinned for the
         * entire decode generation. */
        if (r.parcel_in && r.parcel_in->imported) r.parcel_in.reset();
        if (rr == RestoreResult::Pending) {
            if (!s.restoring) {
                s.restoring = true;
                ++n_restoring_;
                ++m_.prefix_restores_async;
            }
            /* Pin the full known prefix chain (both already-resident blocks and off-device /
             * mid-promotion keys) so lending drop_clean cannot evict the resident prefix while
             * the tail restores — or evict newly restored keys before admission runs. */
            pc_->hold(r);
            admit_next_step_ = true;
            RAD_DEBUG("admit %llu: waiting for async host-tier KV restore",
                      (unsigned long long)r.id);
            return kAdmitWait;
        }
        if (s.restoring) {
            s.restoring = false;
            if (n_restoring_ > 0) --n_restoring_;
        }
        if (rr == RestoreResult::Declined) {
            if (defer_wait) {
                s.restore_waited = true;
                admit_next_step_ = true;
                RAD_DEBUG("admit %llu: the restore waits a step for %d deferred release(s)",
                          (unsigned long long)r.id, n_deferred_);
                return RAD_E_FULL;
            }
            if (hold_for_runners) s.restore_wait_free = avail_free;
            room_wait_ = true;
            RAD_DEBUG("admit %llu: the restore waits for active runner(s) to free KV room",
                      (unsigned long long)r.id);
            return kAdmitWait;
        }
        s.restore_wait_free = -1;
        s.restore_cut = rr == RestoreResult::Cut;
        HitCap cap;
        const bool capped = refill_cap(r, &cap);
        const CacheHit h = pc_->lookup(r, &hit_blocks_, capped ? &cap : nullptr, &s.chain);
        /* Lookup can transfer snapshot ownership even if a later cut makes
         * the prefill cold. A mere hash match takes no ownership. */
        if (rr != RestoreResult::Whole || h.checkpoint_slot >= 0) independent = false;
        if (h.given_back > 0) {
            m_.draft_refill_tokens += h.given_back;
            ++m_.draft_refills;
        }
        int32_t reuse = h.n_attn_tokens;
        if (geo_.checkpoints() && h.n_linear_tokens < reuse) {
            /* A hit between checkpoints reuses the attention blocks but must replay the linear
             * layers from the last checkpoint (§7.3). RadBatch carries one query length for all
             * groups (per-group q_lens on RadKVGroupBatch would be needed), so recompute from
             * the checkpoint instead. */
            reuse = h.n_linear_tokens;
        }
        int32_t last = (int32_t)r.prompt.size() - 1;   /* one token must remain to produce logits */
        if (reuse > last) reuse = last;
        if (reuse < 0) reuse = 0;

        /* --prefix-resume exact: resume only on the grid an idle cold prefill chunks this prompt
         * on (ChunkGeometry::grid), so the tokens recomputed below are cut into the cold run's own
         * chunks. A snapshot is already on it (plan_chunk writes none off it, but for a request's
         * own Request::checkpoint_at); a hit at a block (no snapshot needed) steps back to it. */
        if (geo_.exact && reuse > 0 &&
            !(geo_.checkpoints() && h.checkpoint_slot >= 0 && reuse == h.n_linear_tokens)) {
            const int32_t g = (int32_t)geo_.grid_floor(reuse);
            if (g < reuse)
                RAD_DEBUG("admit %llu: prefix hit of %lld tokens resumes at %lld, on the "
                          "%lld-token chunk grid (--prefix-resume exact)", (unsigned long long)r.id,
                          (long long)reuse, (long long)g, (long long)geo_.grid);
            reuse = g;
        }

        /* A hit on a hybrid model needs a checkpoint. The adopted blocks cover the paged
         * attention groups, but nothing covers a recurrent group, whose state lives in a
         * per-sequence slot; skipping tokens also requires restoring that state (`ckpt_src`,
         * then KVManager::checkpoint_restore). `reuse` is already clamped to h.n_linear_tokens;
         * this guarantees reuse > 0 never happens without a snapshot, which would continue every
         * recurrent layer from stale state and produce fluent but wrong text. */
        if (reuse > 0 && has_linear_state_ && h.checkpoint_slot < 0) reuse = 0;
        if (h.n_attn_tokens > 0 && reuse == 0 && geo_.checkpoints()) {
            s.hit_cut = SchedReq::HitCut::NoSnapshot;
            RAD_DEBUG("admit %llu: prefix hit of %lld tokens reuses nothing -- no snapshot at or "
                      "below it", (unsigned long long)r.id, (long long)h.n_attn_tokens);
        } else if (reuse < h.n_attn_tokens) {
            /* Within an interval of the hit is the ordinary case: a turn's tail past its last
             * checkpoint. Further down, the previous reply was longer than an interval (decode
             * writes no snapshot), the retention policy kept nothing nearer, or the attention
             * blocks reach past the snapshot a cut restore stopped at. */
            if (geo_.checkpoints() && h.n_attn_tokens - reuse > geo_.checkpoint_interval)
                s.hit_cut = SchedReq::HitCut::ResumedBelow;
            RAD_DEBUG("admit %llu: prefix hit of %lld tokens resumes at the snapshot at %lld",
                      (unsigned long long)r.id, (long long)h.n_attn_tokens, (long long)reuse);
        }
        /* A window snapshot covers the trunk's windowed groups at the checkpoint only. The lookup
         * clamped the hit to it (a window counts as state there, and linear state beside it
         * resumes there too), so a hit with a slot is exactly at a snapshot; one without is no
         * hit. */
        const bool win_hit = geo_.checkpoints() && kv_->has_window_snapshot() && reuse > 0 &&
                             h.checkpoint_slot >= 0 && reuse == h.n_linear_tokens;

        /* Windowed-group clamp: the trunk's own KV includes a paged group the cache does not
         * index. prefix.cpp skips RAD_KV_WINDOW groups (their blocks below the window are
         * recycled), so the adopted blocks cover the cached groups only, while `used = ctx_len +
         * n_tokens` (batch.cpp) makes each windowed trunk layer read positions below ctx_len this
         * sequence never wrote. grab_block's min-heap (kv.cpp) hands out the blocks the latest
         * tenant wrote, so the model would attend to the previous request's KV. Zero the reuse
         * and re-prefill unless a window snapshot covers it.
         *
         * A drafter's own group (bound at base_layer and above) is not this clamp's business: it
         * rides in the window snapshot where the engine puts it there
         * (IKVManager::window_snapshot; on a model with linear state only under
         * --checkpoint-draft-window), and otherwise draft refill caps the hit so the recompute
         * covers the drafter's window. */
        if (reuse > 0 && (hit_holes_trunk_ || (hit_needs_window_ && !win_hit))) {
            reuse = 0;
            s.hit_cut = SchedReq::HitCut::Window;
            RAD_DEBUG("admit %llu: prefix hit %lld zeroed -- a trunk paged group is not "
                      "prefix-cached (windowed) and no window snapshot covers it; re-prefilling",
                      (unsigned long long)r.id,
                      (long long)h.n_attn_tokens);
        }

        /* Claim the cached blocks; otherwise the sequence would skip those tokens and attend to
         * blocks it does not own. adopt() takes a whole block multiple, which `reuse` is: a whole
         * number of blocks, or a checkpoint position (on the interval, or on a quantum boundary at
         * a prompt's tail per plan_chunk), both block multiples by geometry.h. */
        if (reuse > 0) {
            const std::vector<int32_t>& cg = pc_->cached_groups();
            for (size_t i = 0; i < cg.size() && i < hit_blocks_.size(); ++i) {
                int64_t nb = reuse / kvgeom_.g[(size_t)cg[i]].block_size;
                if ((int64_t)hit_blocks_[i].size() > nb) hit_blocks_[i].resize((size_t)nb);
                if (kv_->adopt(r.id, cg[i], hit_blocks_[i], reuse) < 0) {
                    /* Return what earlier groups adopted, or the recompute would write its KV
                     * into the cache's own blocks. Re-arm R-SWA windows wiped by preempt(). */
                    kv_->preempt(r.id);
                    if (const int wrc = arm_rswa(); wrc < 0) return wrc;
                    reuse = 0;
                    s.hit_cut = SchedReq::HitCut::Adopt;
                    break;
                }
            }
            /* The windowed groups start at the floor of the window behind the hit, in fresh
             * blocks the entry's restore fills from the snapshot. */
            const int seeded = (reuse > 0 && win_hit) ? kv_->seed_window(r.id, reuse) : RAD_OK;
            if (seeded < 0) {
                /* With a drafter's window in the slot (--checkpoint-draft-window) the seed needs
                 * its blocks too, so a full pool drops the whole hit, not only the drafter's part. */
                const int64_t nf = ++m_.window_seed_failures;
                /* Rate-limited: the 1st, 2nd, 4th, 8th ... */
                if ((nf & (nf - 1)) == 0)
                    RAD_INFO("admit %llu: the window behind the prefix hit at %lld could not be "
                             "seeded (%s); the hit is dropped and the prompt re-prefilled "
                             "(%lld such so far; radiance:prefix_window_seed_failures_total)",
                             (unsigned long long)r.id, (long long)reuse, rad_strerror(seeded),
                             (long long)nf);
                kv_->preempt(r.id);
                if (const int wrc = arm_rswa(); wrc < 0) return wrc;
                reuse = 0;
                s.hit_cut = SchedReq::HitCut::Adopt;
            }
        }

        /* A head other prompts share (CacheHit::branch_at) that no snapshot lets this request
         * skip: it takes one there on its way past (Request::checkpoint_at), and every later
         * request with the same head skips it -- the same system prompt or instructions in front
         * of a different text, as TranslateGemma's chunks are. The interval and tail snapshots
         * miss it: the head is shorter than an interval, and each prompt's tail is its own. */
        if (geo_.checkpoints() && r.checkpoint_at == 0 && h.branch_at - reuse >= kSharedHeadMin) {
            r.checkpoint_at = h.branch_at;
            RAD_DEBUG("admit %llu: a head other prompts share ends at %lld; a snapshot there",
                      (unsigned long long)r.id, (long long)h.branch_at);
        }

        if (reuse > 0 || s.hit_cut == SchedReq::HitCut::Adopt) independent = false;
        r.n_computed = reuse;
        r.n_cached = reuse;
        s.ckpt_src = (reuse > 0 && reuse == h.n_linear_tokens &&
                      (has_linear_state_ || win_hit)) ? h.checkpoint_slot : -1;
        s.hit_attn = h.n_attn_tokens;
    }

    /* A fresh prefill is admitted only when its WHOLE prompt plus one decode position fits
     * beside the whole prompt of every runner and their next-token headroom. The generic
     * admission below only reserves this chunk; without this gate a long prompt can reach 100%
     * and then be preempted at the first decode step, wasting the entire prefill. */
    if (cfg_.prefill_room_gate && r.state != ReqState::Preempted && (int64_t)r.n_computed < (int64_t)r.prompt.size()) {
        int rounds = 0;
        while (!fresh_prefill_can_fit(s) && rounds < kEvictRounds &&
               cfg_.prefix_cache && pc_ && pc_->evict(kEvictBlocks) > 0)
            ++rounds;
        if (!fresh_prefill_can_fit(s)) {
            /* A prompt the empty pool cannot hold must not starve the queue: it fails below
             * (spec §17) like the preempted path, rather than waiting forever. */
            if (!kv_->can_ever_fit(s.seq_len() + 1))
                ;   /* fall through: ensure_from() reports the shortfall */
            else if (running_.empty() && took_.empty() && !restore_busy()) {
                /* Nothing is running, so the next step will not free a block or a slot. The
                 * rounds above reclaim at most kEvictRounds x kEvictBlocks entries, less than a
                 * long prompt needs from a cache that fills a large pool (a 370K-token prompt is
                 * 92K four-token entries); with nothing running nothing waits on this thread, so
                 * the cache gives way until the prompt fits or it holds nothing more to give.
                 * A hit kept from the previous bounce (n_computed > 0) can be what can_grow
                 * refuses; drop it once and reclaim again. Still short: refuse, and the step
                 * loop fails this request instead of parking every waiter behind kAdmitWait. */
                const auto drain = [&] {
                    while (!fresh_prefill_can_fit(s) && cfg_.prefix_cache && pc_ &&
                           pc_->evict(kEvictBlocks) > 0) {}
                };
                drain();
                if (!fresh_prefill_can_fit(s) && r.n_computed > 0) {
                    undo_hit(s);
                    if (const int wrc = arm_rswa(); wrc < 0) return wrc;
                    drain();
                }
                if (!fresh_prefill_can_fit(s)) (void)kv_->release_idle_states();
                if (!fresh_prefill_can_fit(s)) {
                    idle_refuse_ = true;
                    return RAD_E_NOMEM;
                }
            } else {
                if (r.n_computed > 0 || s.ckpt_src >= 0) undo_hit(s);
                if (cfg_.prefix_cache) pc_->hold(r);
                room_wait_ = true;
                return kAdmitWait;
            }
        }
    }

    /* A media item marked encoded from a prefix hit has no embeddings, so the reuse admission
     * finally got must cover every row it expands to. Any cut the hit took after the pre-check (a
     * restore cut, an adoption or window-seed failure, a capacity rewrite) invalidates that; clear
     * the covered marks, keep the hit for the retry, and let the encoder run. */
    if (r.media) {
        bool need_encoder = false;
        for (const mm::Placed& p : r.media->items) {
            if (!p.item) continue;
            const mm::Item& it = *p.item;
            if (!it.encoded ||
                (it.prefix_covered && !media_item_covered(r, it, r.n_computed))) {
                need_encoder = true;
                break;
            }
        }
        if (need_encoder) {
            if (r.n_computed > 0 || s.ckpt_src >= 0) undo_hit(s);
            if (cfg_.prefix_cache) pc_->hold(r);
            s.media_no_skip = true;
            s.media_skip_checked = true;
            for (mm::Placed& p : r.media->items) {
                if (!p.item) continue;
                mm::Item& it = *p.item;
                if (it.prefix_covered) {
                    it.encoded = false;
                    it.prefix_covered = false;
                    it.queued = true;
                    enc_want_.push_back(p.item);
                }
            }
            return kAdmitWait;
        }
    }

    int64_t target = s.seq_len();
    int64_t ckpt = -1;
    int64_t want;
    if (r.embed) {
        /* The whole input or nothing this step (Request::embed): the next step starts with a
         * whole budget, and add_locked refused an input no budget holds. Not through plan_chunk,
         * whose checkpoint splits would cut every input longer than the interval short, and an
         * input that can only run whole would then never be admitted, nor anything queued behind
         * it. An embedding input is never resumed, so it takes no checkpoint. */
        const int64_t rest = target - (int64_t)r.n_computed;
        want = rest <= budget ? rest : 0;
    } else {
        /* An admission shares the step the same way: otherwise a cold prompt with requests
         * queued behind it takes every token left. The hit is known by now, so the cap applies
         * to what really has to run. */
        const int64_t cap = busy_cap(r.n_computed, target, budget, reserve,  // PP2XTP2: hugypufy
                                     /* rows already ahead of it in this plan: the one step_impl
                                      * builds, else (step_next_locked, issue-ahead) plan_, as before
                                      * the pipeline port */
                                     !(planning_ ? planning_ : &plan_)->e.empty(),
                                     false, mixed_target_shares, 0);
        const int64_t end = chunk_end(r, target);
        want = plan_chunk(r.n_computed, end, cap, &ckpt, r.checkpoint_at, &r);
        /* A run read both ways (bidi_fit) the share cannot hold takes the step instead. */
        if (want <= 0 && cap < budget && prog_->encoder.bidirectional &&
            (!mixed_target_active_ || r.media))
            want = plan_chunk(r.n_computed, end, budget, &ckpt, r.checkpoint_at, &r);
        else if (cap < budget && want > 0)
            admit_full_ = plan_chunk(r.n_computed, end, budget, nullptr, r.checkpoint_at, &r);
    }
    int rc = RAD_OK;
    if (want <= 0)                                          rc = RAD_E_FULL;
    else if (s.card < 0 && free_cards_.empty())             rc = RAD_E_FULL;
    else {
        /* The cache gives way to a new request as it does to a running one; with nothing
         * running, no other path would reclaim from it and the request would wait forever. */
        int rounds = 0;
        bool waiting_for_fleet = false;
        while ((rc = kv_->ensure_admission(r.id, r.n_computed + want, r.n_computed,
                                           &waiting_for_fleet)) < 0) {
            /* A mapping or device error is not a shortage eviction can repair. Preserve its
             * status instead of disguising it as an indefinitely retryable allocation wait. */
            if (rc != RAD_E_FULL) {
                admission_failure_ = AdmissionFailure::Allocator;
                break;
            }
            admission_failure_ = waiting_for_fleet ? AdmissionFailure::ExternalCapacity
                                                    : AdmissionFailure::Capacity;
            if (rounds >= kEvictRounds) {
                admission_reclaim_pending_ = true;
                break;
            }
            if (!cfg_.prefix_cache || !pc_ || pc_->evict(kEvictBlocks) <= 0) break;
            ++rounds;
        }
    }
    if (rc < 0) {
        /* Release any adopted blocks (as well as snapshot hits) on a failed admission attempt so
         * an unadmitted waiting request never pins KV blocks against eviction by running or
         * higher-priority requests. pc_->hold(r) below keeps the prefix pinned in cache LRU. */
        if (r.n_computed > 0 || s.ckpt_src >= 0) undo_hit(s);
        /* What the restore brought back stays for the next attempt (IPrefixCache::hold). */
        if (cfg_.prefix_cache) pc_->hold(r);
        return rc;
    }

    /* Still under the idle check's lock, before this sole waiter starts.
     * With no running rows draft_cycle() was a no-op. Admission has now
     * ruled out a prefix takeover, including an inferred shared head. */
    if (independent && !r.n_cached && !r.n_computed && !r.checkpoint_at &&
        s.ckpt_src < 0 && !kv_->has_runtime_window(r.id) && !restore_busy()) {
        draft_.reset_adaptation();
        ++independent_counts_.resets;
    }

    /* Pre-reclaim the KV loan once at admission for a lone multi-chunk prefill so later chunks do
     * not repeatedly drain the in-flight pipeline via mover.reclaim(). */
    if (running_.empty() && r.n_computed + want < target && kv_->can_ever_fit(target))
        (void)kv_->prereclaim(r.id, target);

    if (s.card < 0) { s.card = free_cards_.back(); free_cards_.pop_back(); }
    s.sched_tokens = (int32_t)want;
    s.pending_ckpt = ckpt;
    return RAD_OK;
}

/* An ahead admission is provisional until its upload succeeds. Only then notify
 * the client and count the prompt and its cache hit. */
void Scheduler::publish_admission(SchedReq& s) {
    Request& r = *s.req;
    if (s.hit_owed) {
        m_.prompt_tokens += (int64_t)r.prompt.size();
        if (cfg_.prefix_cache) {
            m_.attn_cached_tokens += s.hit_attn;
            m_.linear_cached_tokens += r.n_cached;
            if (s.hit_attn > r.n_cached) m_.hit_cut_tokens += s.hit_attn - r.n_cached;
            if (s.restore_cut) ++m_.prefix_restore_cuts;
            switch (s.hit_cut) {
                case SchedReq::HitCut::NoSnapshot: ++m_.hit_cut_no_snapshot; break;
                case SchedReq::HitCut::Window:     ++m_.hit_cut_window;      break;
                case SchedReq::HitCut::Adopt:      ++m_.hit_cut_adopt;       break;
                case SchedReq::HitCut::ResumedBelow: ++m_.hit_cut_resumed_below; break;
                case SchedReq::HitCut::None:       break;
            }
        }
        s.hit_owed = false;
    }

    r.state = ReqState::Running;
    if (!s.admitted_us) s.admitted_us = mono_us();   /* first admission; a re-admit after
                                                     * preemption keeps the original stamp */
    s.preempted_us = 0;
    s.running = true;
    server::sink_admitted(r.sink);
    server::sink_prompt_progress(r.sink, r.n_computed, (int32_t)r.prompt.size(), r.n_cached);
    /* Sequence now owns its adopted KV references; drop any temporary restore/refusal hold
     * (--tier-restore async, upstream #863; the sync path keeps its hold until the request ends,
     * as before). */
    if (cfg_.prefix_cache && pc_ && cfg_.tier_restore_async) pc_->release(r);
    ++m_.admitted;
}

void Scheduler::undo_hit(SchedReq& s) {
    Request& r = *s.req;
    /* preempt(), not free_sequence(): the sequence stays known to the manager at zero tokens,
     * where a fresh attempt starts. */
    if (kv_->has_sequence(r.id)) kv_->preempt(r.id);
    r.n_computed = 0;
    r.n_cached = 0;
    s.ckpt_src = -1;
    s.hit_attn = 0;
}

/* The cap a drafter refill puts on a prefix hit (draft_refill_): the hit ends one window before the
 * prompt's end, giving back at most two windows. False when no refill is armed. admit_one and
 * preempted_can_prefill both use it, so the gate credits what admission adopts. */
bool Scheduler::refill_cap(const Request& r, HitCap* cap) const {
    if (draft_refill_ <= 0) return false;
    cap->tokens = std::max<int64_t>(0, (int64_t)r.prompt.size() - draft_refill_);
    cap->max_give_back = 2 * draft_refill_;
    return true;
}

/* The blocks a running request still wants in KV group `g`: enough for its whole prompt if it is
 * still prefilling, else for the next position, minus what it holds, plus one block past that so
 * its next step is not the preemption victim. */
int64_t Scheduler::blocks_still_needed(const Request& r, int32_t g, int64_t block_size) const {
    int64_t goal = r.n_computed + 1;
    if (r.n_computed < (int64_t)r.prompt.size()) goal = std::max(goal, (int64_t)r.prompt.size());
    const int64_t rows = (goal + block_size - 1) / block_size;
    const int64_t held = (int64_t)kv_->block_table(r.id, g).size();
    return std::max<int64_t>(rows - held, 0) + 1;
}

/* Whether a preempted request can be admitted without becoming the next victim. The first
 * requirement is the whole recompute's blocks. The second is the blocks every running sequence
 * still needs: a prefill must be able to finish its prompt, and every runner keeps one block
 * past that. Counting only the next token admits this recompute against the loan those remaining
 * chunks still need; the next ensure then fails and preempt_back() resets that prefill to zero,
 * which is the loop. */
bool Scheduler::preempted_could_prefill(const SchedReq& s) const {
    const Request& r = *s.req;
    const int64_t target = s.seq_len();
    for (size_t g = 0; g < kvgeom_.g.size(); ++g) {
        const KVGeom::G& gg = kvgeom_.g[g];
        if (gg.kind != RAD_KV_FULL || !gg.paged || kv_->total_blocks((int32_t)g) <= 0) continue;
        int64_t need = (target + 1 + gg.block_size - 1) / gg.block_size -
                       (int64_t)kv_->block_table(r.id, (int32_t)g).size();
        if (need < 0) need = 0;
        auto beside = [&](int32_t slot) {
            const SchedReq& rs = *reqs_[(size_t)slot];
            if (!rs.req || &rs == &s) return;
            need += blocks_still_needed(*rs.req, (int32_t)g, gg.block_size);
        };
        for (int32_t slot : running_) beside(slot);
        for (size_t i : took_) beside(waiting_[i]);
        const int64_t room = kv_->available_blocks((int32_t)g) + kv_->cache_only_blocks((int32_t)g);
        if (need > room) return false;
    }
    return true;
}

bool Scheduler::preempted_can_prefill(const SchedReq& s) const {
    const Request& r = *s.req;
    const int64_t target = s.seq_len();
    /* Whether the pools hold the recompute plus every runner's remaining need, given `hit` tokens
     * of prefix the recompute adopts without new blocks. The recompute's blocks cover its whole
     * prompt and its first decode position. */
    auto enough = [&](int64_t hit) {
        for (size_t g = 0; g < kvgeom_.g.size(); ++g) {
            const KVGeom::G& gg = kvgeom_.g[g];
            /* FULL groups grow with the prompt. WINDOW and RING groups recycle past their window,
             * so counting ceil(prompt / block) against them keeps every long sparse-attention
             * prompt (DeepSeek-V4.1's QSA) out for good. A group the manager gives no blocks (the
             * sentinel at index 0) asks nothing: counting it would want the whole prompt from a
             * pool of none and keep a preempted request out for good. */
            if (gg.kind != RAD_KV_FULL || !gg.paged || kv_->total_blocks((int32_t)g) <= 0) continue;
            int64_t need = (target + 1 + gg.block_size - 1) / gg.block_size -
                           (int64_t)kv_->block_table(r.id, (int32_t)g).size() - hit / gg.block_size;
            if (need < 0) need = 0;
            auto beside = [&](int32_t slot) {
                const SchedReq& rs = *reqs_[(size_t)slot];
                if (!rs.req || &rs == &s) return;
                need += blocks_still_needed(*rs.req, (int32_t)g, gg.block_size);
            };
            for (int32_t slot : running_) beside(slot);
            for (size_t i : took_) beside(waiting_[i]);
            if (need > kv_->available_blocks((int32_t)g)) return false;
        }
        return true;
    };

    /* The hash-chain lookup costs the request's length in CPU, and this gate runs per waiting
     * slot per scheduling round, under mu_. The zero-credit count answers "yes" without it
     * whenever the pools plainly hold the recompute; the lookup is consulted only when the
     * credit decides, which is precisely when the gate is about to deny anyway. */
    if (!enough(0)) {
        if (!cfg_.prefix_cache || !pc_) return false;
        /* Credit what the recompute ADOPTS, not the raw attention hit: admit_one clamps the
         * attention hit to the linear hit under checkpoints -- the linear layers replay from the
         * checkpoint regardless of how deep the attention matched -- and never adopts the whole
         * prompt, one token staying for the logits. Crediting deeper than admission adopts
         * subtracts blocks the recompute will really need: the preempted request is admitted
         * against a loan it cannot repay, the next ensure preempts it again, and that is the
         * loop this gate exists to stop. The exact-mode grid floor is folded in as a bound too
         * -- crediting less than admission adopts only delays a re-admission by one round,
         * crediting more reopens the loop. */
        /* The same drafter-refill cap admit_one applies, so the credit is what admission adopts. */
        HitCap cap;
        const bool capped = refill_cap(r, &cap);
        const CacheHit h = pc_->lookup(r, nullptr, capped ? &cap : nullptr, &s.chain);
        int64_t hit = h.n_attn_tokens;
        if (geo_.checkpoints() && h.n_linear_tokens < hit) hit = h.n_linear_tokens;
        if (geo_.exact && hit > 0) hit = geo_.grid_floor(hit);
        const int64_t last = target - 1;
        if (hit > last) hit = last;
        if (hit < 0) hit = 0;
        if (!enough(hit)) return false;
    }

    /* Stateful groups: the recompute needs its state slots back, and every running sequence must
     * keep the slot it already holds. Paged FULL groups were already checked above with prefix
     * credit, so check only n_computed + 1 here (same as fresh_prefill_can_fit). */
    if (kv_->has_sequence(r.id) && !kv_->can_grow(r.id, (int64_t)r.n_computed + 1)) return false;
    for (int32_t slot : running_) {
        const SchedReq& rs = *reqs_[(size_t)slot];
        if (rs.req && !kv_->can_grow(rs.req->id, rs.req->n_computed + 1)) return false;
    }
    return true;
}

/* Whether a FRESH prefill may start: the whole prompt plus one decode position has to fit in
 * every FULL paged group, beside the whole prompt (or the next position) of every running
 * sequence and of every request this step's admission has already taken, with one block past
 * that for each. Admitting on the first chunk alone lets the pool reach 100% mid-prompt, and
 * preempt_back() then hands back the whole prefill's KV, so the request starts again at zero.
 * WINDOW/RING groups recycle; counting the whole prompt against them livelocks a long chat in
 * Waiting. */
bool Scheduler::prefill_room(const SchedReq& s, bool count_cache) const {
    const Request& r = *s.req;
    const int64_t target = s.seq_len() + 1;             /* prompt + one decode token */

    for (size_t g = 0; g < kvgeom_.g.size(); ++g) {
        const KVGeom::G& gg = kvgeom_.g[g];
        if (gg.kind != RAD_KV_FULL || !gg.paged || kv_->total_blocks((int32_t)g) <= 0) continue;
        int64_t need = (target + gg.block_size - 1) / gg.block_size -
                       (int64_t)kv_->block_table(r.id, (int32_t)g).size();
        if (need < 0) need = 0;
        auto beside = [&](int32_t slot) {
            const SchedReq& rs = *reqs_[(size_t)slot];
            if (!rs.req || &rs == &s) return;
            need += blocks_still_needed(*rs.req, (int32_t)g, gg.block_size);
        };
        for (int32_t slot : running_) beside(slot);
        for (size_t i : took_) beside(waiting_[i]);
        int64_t room = kv_->available_blocks((int32_t)g);
        if (count_cache) room += kv_->cache_only_blocks((int32_t)g);
        if (need > room) return false;
    }
    return true;
}

/* An upper bound on what the room gate's reclaim can reach: it evicts cache entries no live
 * sequence reads, which frees exactly the blocks only the cache holds. The stateful half of
 * fresh_prefill_can_fit is left out, since a state slot or a runner's growth is not what an
 * eviction changes, and leaving a test out only makes this bound looser. */
bool Scheduler::fresh_prefill_could_fit(const SchedReq& s) const {
    return prefill_room(s, /*count_cache=*/true);
}

bool Scheduler::fresh_prefill_can_fit(const SchedReq& s) const {
    const Request& r = *s.req;
    if (!prefill_room(s, /*count_cache=*/false)) return false;

    /* Stateful groups: the fresh prefill needs a state slot, and every running sequence must keep
     * the slot it already holds. Asked at the next position, not the prompt's end: the FULL
     * groups were counted above, and a window or ring group recycles its blocks, so counting the
     * whole prompt there refuses a prompt longer than its window that the model serves (an idle
     * engine then fails it). */
    if (kv_->has_sequence(r.id) && !kv_->can_grow(r.id, (int64_t)r.n_computed + 1)) return false;
    for (int32_t slot : running_) {
        const SchedReq& rs = *reqs_[(size_t)slot];
        if (rs.req && !kv_->can_grow(rs.req->id, rs.req->n_computed + 1)) return false;
    }
    return true;
}

bool Scheduler::preempt_wait_overdue(const SchedReq& s) const {
    if (!s.req || s.req->state != ReqState::Preempted) return false;
    /* 0 means fall back on the next step; a timed request must have been preempted before. */
    if (s.preempted_us <= 0) return false;
    /* Throughput: a preempted request waits its turn like any other, up to --sched-max-wait-ms.
     * Forcing a running sequence off for it after a few seconds only moves the shortfall: the
     * victim is preempted in turn, and under a pool that holds two of four long sessions every
     * natural preemption was followed by a forced one (6 and 3 in 17 min on a live server). */
    const int64_t wait_ms = throughput() ? std::max<int64_t>(cfg_.preempt_wait_ms, cfg_.sched_max_wait_ms)
                                         : cfg_.preempt_wait_ms;
    if (wait_ms == 0) return true;
    const int64_t waited_ms = (mono_us() - s.preempted_us) / 1000;
    return waited_ms >= wait_ms;
}

/* ------------------------------------------------------------------ the step */
/* A sink can close before step_finished() prices the last verify. Consume the
 * arrival once, on the engine thread before planning, never on an HTTP thread,
 * an ahead step, an admission retry or a preempted request's return. */
const SchedReq* Scheduler::draft_boundary_locked(bool prior_step_drained) {
    draft_reset_pending_ = false;
    if (!prior_step_drained || !draft_.adaptive() || !draft_head_ || cfg_.tp != 1 ||
        closed_ || split_ || forced_group_ >= 0 || step_open_ || next_open_ || group_.active ||
        step_start_.time_since_epoch().count() != 0 || !block_.empty() || !serial_.empty() ||
        n_deferred_ || !completed_.empty() || exporting() || exports_pending() ||
        enc_active_ || !enc_want_.empty() || restore_busy() || !running_.empty() ||
        by_id_.size() != 1 || waiting_.size() != 1) return nullptr;
    const SchedReq& s = *reqs_[(size_t)waiting_.front()];
    if (!s.req || s.req->state != ReqState::Waiting || s.admitted_us || s.adapt.depth)
        return nullptr;
    if (draft_reset_filter_) {
        /* A trace limits the original trial only. Never fall through on a miss. */
        if (draft_trace_ && (s.arrival > DraftTrace::kReplies || !s.arrival ||
            draft_trace_->replies[s.arrival - 1].arrival != s.arrival)) return nullptr;
        if (draft_reset_filter_(*s.req)) {
            draft_.reset_adaptation();
            ++draft_resets_;
        }
        return nullptr;
    }
    if (!independent_ || !independent_greedy(*s.req) || kv_->has_sequence(s.req->id) ||
        s.chain.holds() || s.restoring || s.restore_waited || s.hit_owed || s.ckpt_src >= 0)
        return nullptr;
    size_t handed = 0, reserved = 0;
    if (pc_) pc_->step_holds(&handed, &reserved);
    if (handed || reserved) return nullptr;
    ++independent_counts_.idle;
    return &s;
}

const RadBatch* Scheduler::step(int* status, bool prior_step_drained) {
    if (status) *status = RAD_OK;
    std::lock_guard<std::mutex> lk(mu_);
    const auto* independent = draft_reset_pending_ ? draft_boundary_locked(prior_step_drained) : nullptr;
    /* The mirror of a pipeline's last stage (Engine::pipe_plan_step) builds the step the
     * planner already decided: its group, and every request the plan admitted. */
    if (forced_group_ >= 0) {  // PP2XTP2: hugypufy
        const int32_t g = forced_group_;
        forced_group_  = -1;
        admit_all_     = true;
        const RadBatch* b = step_impl(plan_, false, g, status);
        admit_all_     = false;
        return b;
    }
    if (!split_) return step_impl(plan_, false, -1, status, independent);
    /* The split (scheduler.h): the group whose turn it is, else the one that ran last; one group
     * with nothing to run is skipped, so a single sequence runs as without the split. */
    int32_t g = 1 - last_group_;
    if (!group_has_work(g)) g = last_group_;
    if (!group_has_work(g)) return nullptr;
    const RadBatch* b = step_impl(plan_, false, g, status);
    /* It had work on paper and nothing could be planned for it (a request that cannot be admitted
     * yet): the other group's turn now, not after an idle loop that would starve its decoders. */
    if (!b && status && *status == RAD_OK && g != last_group_ && group_has_work(last_group_))
        b = step_impl(plan_, false, last_group_, status);
    return b;
}

/* ------------------------------------------------------------------ the batch split */
bool Scheduler::set_split(bool on) {
    std::lock_guard<std::mutex> lk(mu_);
    split_     = on && split_allowed();
    last_group_ = 0;
    return split_;
}

/* The per-step policies a step planned before the previous commit cannot run with (scheduler.h,
 * the batch split). Read once, at set_split; stage_rows_ is fixed by then (Engine::serve sets it
 * before the step loop). */
bool Scheduler::split_allowed() const {
    /* A spanned step is planned alone (span_now_, span_slot); a mixed-step target is a count
     * over the whole running set, which the mirror sees one commit later, and so is the
     * long-prefill fair share, over the queue too; the adaptive window's
     * depth is chosen per cycle over every decoding sequence; the lookup gate, the hybrid and the
     * suffix lookup score proposals against the step that verifies them. The expert stager stages
     * a chunk's first layers at the end of the step before it (Engine::arena_step), which a step
     * of another group in between would misuse. The busy-prefill reserve and --prefill-interleave
     * run: a group's step counts its own rows and holds nothing for a request that only waits, and
     * a hold is armed over a group's own decoders, from the planner's count (step_impl). */
    if (cfg_.prefill_span > 1 || cfg_.mixed_step_target_ms > 0 ||
        cfg_.long_prefill_token_threshold > 0 || cfg_.draft_suffix != 0 || stage_rows_ != 0)
        return false;
    if (draft_.adaptive() || hybrid_on() || lookup_gate_on_ || tree_) return false;
    return true;
}

/* How many sequences group `g` may hold after this step's admissions. Level with the other group
 * within one (a group never grows past a smaller one by two); no more than an even share of what
 * is running or waiting, so that a burst fills both groups in two steps and a pair of requests
 * lands one in each; never more than the slots left beside the other group. */
int64_t Scheduler::admit_target(int32_t g, int64_t n_g, int64_t n_other, int64_t waiting_fresh) const {
    (void)g;
    const int64_t cap  = max_in_flight();
    const int64_t half = (cap + 1) / 2;
    int64_t even = (n_g + n_other + waiting_fresh + 1) / 2;
    if (even > half) even = half;
    int64_t t = n_other + 1;
    if (even > t) t = even;
    const int64_t room = cap - n_other;
    if (t > room) t = room;
    return t < 0 ? 0 : t;
}

bool Scheduler::group_has_work(int32_t g) const {
    int64_t n_g = 0, n_other = 0, waiting_fresh = 0;
    bool waiting_own = false;
    for (int32_t slot : running_) {
        const SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req || !s.running) continue;
        if (s.grp != g) { ++n_other; continue; }
        ++n_g;
        /* A row it can take now: running, not stepping already, not waiting on a copy out. */
        if (s.req->state == ReqState::Running && !s.exporting && !in_step(s)) return true;
    }
    for (int32_t slot : waiting_) {
        const SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req) continue;
        /* A request never admitted goes to either group; a preempted one back to its own. */
        if (s.grp < 0) ++waiting_fresh;
        else if (s.grp == g) waiting_own = true;
    }
    if (waiting_own || waiting_fresh == 0) return waiting_own;
    return n_g + n_other < max_in_flight() && n_g < admit_target(g, n_g, n_other, waiting_fresh);
}

/* The other group's next step, planned while the open one is in flight (scheduler.h). Nothing is
 * preempted here: a sequence the pool cannot serve now sits this step out, and the full step()
 * after the commit makes the room for it. */
const RadBatch* Scheduler::step_sibling(int* status) {
    if (status) *status = RAD_OK;
    std::lock_guard<std::mutex> lk(mu_);
    if (!split_ || !step_open_ || next_open_ || plan_.e.empty()) return nullptr;
    const int32_t g = 1 - cur_group_;
    if (g < 0 || !group_has_work(g)) return nullptr;
    size_t h0 = 0, r0 = 0;
    if (pc_) pc_->step_holds(&h0, &r0);
    const RadBatch* b = step_impl(plan_next_, true, g, status);
    if (!b) {
        plan_next_.reset();
        next_open_ = false;
        return nullptr;
    }
    remember_next_holds(h0, r0);
    next_open_  = true;
    next_split_ = true;
    next_group_ = g;
    return b;
}

void Scheduler::remember_next_holds(size_t handed, size_t reserved) {
    size_t h = 0, r = 0;
    if (pc_) pc_->step_holds(&h, &r);
    keep_handed_   = h > handed ? h - handed : 0;
    keep_reserved_ = r > reserved ? r - reserved : 0;
}

/* The open step has committed and the one planned behind it is in flight (Engine::issue_ahead):
 * the step boundary of the prefix cache, for everything but what that step still restores from
 * and saves into. */
void Scheduler::step_boundary() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pc_) return;
    pc_->begin_step_keep(next_open_ ? keep_handed_ : 0, next_open_ ? keep_reserved_ : 0);
}

/* The mirror of a pipeline's last stage: the group the planner's next step carries, and whether
 * that step held its prefill rows (--prefill-interleave: the planner's count is its own). */
void Scheduler::mirror_group(int group, bool hold) {
    std::lock_guard<std::mutex> lk(mu_);
    forced_group_ = group;
    mirror_hold_  = hold;
}

/* Whether a planned step leaves a prompt to prefill (a chunk that is not its last: the hold is
 * armed over it), and whether it carried a chunk at all. Not for the last chunk of a prompt: then
 * nothing is left to interleave. Nor after a chunk cut at a chat prompt's history end
 * (plan_chunk): what is left is the generation prompt and, under a quantum of history, a last
 * chunk in all but name, which runs in the next step. */
bool Scheduler::interleave_continues(const StepPlan& P, bool* any_prefill) const {
    bool continues = false, any_pf = false;
    for (const StepEntry& e : P.e) {
        if (!e.is_prefill) continue;
        any_pf = true;
        if (e.produces_token) continue;
        if (e.req && e.req->history_end > 0 && e.req->output.empty() &&
            (int64_t)e.ctx_len + e.n_tokens == e.req->history_end / geo_.quantum * geo_.quantum)
            continue;
        continues = true;
    }
    if (any_prefill) *any_prefill = any_pf;
    return continues;
}

/* One planner for step() and step_sibling(), the scheduler's lock held: the step into `P` (plan_,
 * or plan_next_ when `next`), of the sequences of `group` (-1: every sequence). A step planned
 * behind an open one (`next`) opens no cycle, clears no drafter snapshot and touches none of the
 * per-step state the open step's commit and timing still read; its entries are the requests'
 * entry_next, which promote_next turns into entry. */
const RadBatch* Scheduler::step_impl(StepPlan& P, bool next, int32_t group, int* status,
                                     const SchedReq* independent) {
    if (status) *status = RAD_OK;
    const auto plan_start = std::chrono::steady_clock::now();
    /* What admit_one reads of the plan being built (busy_cap's `shared`): not always plan_. */
    StepPlan* const was_planning = planning_;
    struct Planning { StepPlan*& into; StepPlan* was; ~Planning() { into = was; } } planning{planning_, was_planning};
    planning_ = &P;
    /* A cycle opens here, so its head depth is chosen here (scheduler.h, draft_cycle); for a step
     * planned behind an open one it opens at promote_next. */
    if (!next) draft_cycle();

    /* The drafter's snapshots describe the previous step and nothing reads them now. block_end()
     * and serial_end() normally clear them; this covers a drafter that stopped part way, so a
     * stale snapshot cannot keep deferring a release. */
    if (!next) {  // PP2XTP2: hugypufy
        block_.clear();
        serial_.clear();
        /* The last step's admissions have read their snapshots: its forward committed before this. */
        if (pc_) pc_->begin_step();
    }

    P.reset();
    P.spec_is_tree = tree_;
    P.group        = group;
    /* `took_` names waiting_ positions only while the admission walk runs; a later step's
     * overdue-preemption gate must not see the previous step's pre-compaction indices. */
    took_.clear();
    if (!next) {
        step_prefill_tok_ = 0;
        step_decode_tok_ = 0;
        mixed_target_prefill_planned_ = 0;
        mixed_target_prefill_continues_ = false;
    }
    /* U32 (main): the prefix cache's finished tier restores, polled at every planning pass -- the
     * batch split's sibling too, which admits against the same queue. */
    if (cfg_.prefix_cache && pc_) {
        restore_done_ids_.clear();
        (void)pc_->poll_restores(&restore_done_ids_);
        for (uint64_t done_id : restore_done_ids_) {
            auto it = by_id_.find(done_id);
            if (it == by_id_.end()) continue;
            SchedReq& sr = *reqs_[(size_t)it->second];
            if (sr.restoring) {
                sr.restoring = false;
                if (n_restoring_ > 0) --n_restoring_;
            }
        }
    }

    /* S-02: an open chunk group's next sub-step is planned from its frozen set, ahead of every
     * gate below: the group's rows and their base may not move, so nothing is admitted, preempted
     * or held in this step. The build failure path is the ordinary one, with the group dropped. */
    if (group_.active) {
        plan_group_slice();
        span_now_ = false;
        mixed_target_active_ = false;
        held_prefill_ = 0;
        held_decode_ = 0;
        step_start_ = std::chrono::steady_clock::now();
        const RadBatch* gb = builder_.build(plan_, *kv_, step_);
        if (!gb) {
            for (StepEntry& e : plan_.e)
                if (e.slot >= 0 && (size_t)e.slot < reqs_.size()) reqs_[(size_t)e.slot]->entry = -1;
            plan_.reset();
            group_ = ChunkGroup{};
            step_open_ = false;
            return nullptr;
        }
        ++step_;
        step_open_ = true;
        return gb;
    }

    /* A preempted prefill waits for the whole-recompute gate so it cannot loop. That wait is
     * bounded here, for every overdue preempted request, not only the queue head: a head that
     * still cannot fit after one victim must not leave the rest of the queue waiting forever.
     * Reclaim cache blocks first (not just once: even with nothing running, cached conversations
     * can hold the pool and the admission predicate below counts only blocks the cache can lend
     * back), then preempt a running request until one overdue request can prefill or nothing is
     * left running. The admission pass below sees the reclaimed blocks; nothing is planned for a
     * victim this step.
     *
     * A request still prefilling its prompt is never a victim while another running request is
     * decoding: killing it throws away a mostly built recompute, and three long prefills over a
     * pool that fits two is exactly when that reset repeats. Past this gate a decoder can still
     * be preempted after its prompt is built. */
    bool overdue = false;
    if (!next)  // PP2XTP2: hugypufy
        for (int32_t slot : waiting_) {
            const SchedReq& s = *reqs_[(size_t)slot];
            if (s.req && s.req->state == ReqState::Preempted && !s.restoring &&
                preempt_wait_overdue(s)) {
                overdue = true;
                break;
            }
        }
    if (overdue) {
        int evict_rounds = 0;
        bool released_states = false;
        for (;;) {
            bool fit = false;
            for (int32_t slot : waiting_) {
                SchedReq& s = *reqs_[(size_t)slot];
                if (!s.req || s.req->state != ReqState::Preempted || s.restoring ||
                    !preempt_wait_overdue(s))
                    continue;
                if (preempted_can_prefill(s)) { fit = true; break; }
            }
            if (fit) break;
            if (evict_rounds < kEvictRounds && pc_ && cfg_.prefix_cache &&
                pc_->evict(kEvictBlocks) > 0) {
                ++evict_rounds;
                continue;
            }
            if (running_.empty()) {
                /* One reclaim of state slots no runner holds. Waiting again changes nothing. */
                if (!released_states && kv_->release_idle_states() > 0) {
                    released_states = true;
                    continue;
                }
                break;
            }
            /* The victim is a decoding request the overdue waiter is ahead of (higher priority, or
             * the same priority and an earlier arrival). Killing a request the waiter is not ahead
             * of just swaps who is at zero: that request is re-admitted at once and the prefill
             * resets forever. A runner still building its prompt is never a victim. */
            int32_t waiter = -1;
            for (int32_t slot : waiting_) {
                const SchedReq& s = *reqs_[(size_t)slot];
                if (s.req && s.req->state == ReqState::Preempted && !s.restoring && preempt_wait_overdue(s)) {
                    if (waiter < 0 || ahead_of(slot, waiter)) waiter = slot;
                }
            }
            int32_t victim = -1;
            for (int32_t slot : running_) {
                const SchedReq& sr = *reqs_[(size_t)slot];
                const Request& r = *sr.req;
                if (sr.export_busy() || r.n_computed < (int64_t)r.prompt.size()) continue;
                if (waiter >= 0 && ahead_of(waiter, slot)) victim = slot;
            }
            if (victim < 0) break;
            const SchedReq& v = *reqs_[(size_t)victim];
            RAD_DEBUG("step: preempted prefill overdue; preempting the lowest-priority running "
                      "request %llu",
                      v.req ? (unsigned long long)v.req->id : 0ull);
            ++m_.preempt_forced;
            /* preempt_back() always takes running_.back(); move the chosen victim there. Popping
             * it leaves the rest of running_ in its sorted order. */
            int32_t back = running_.back();
            if (victim != back) {
                running_.erase(std::find(running_.begin(), running_.end(), victim));
                running_.push_back(victim);
            }
            if (preempt_back() == PreemptResult::PreemptedPublished) evict_rounds = 0;   /* its blocks stay in the cache: evict them first */
        }
    }

    int64_t budget = cfg_.max_tok;
    bool preempted_here = false;
    /* --prefill-interleave: after a step that carried a chunk beside decoding sequences, with the
     * prompt continuing, the next N steps carry decode rows only and admit nothing. With nothing
     * decoding there is nothing to give steps to, and the hold is dropped.
     *
     * Under uncovered KV streaming (where a non-decode step stages through KVView::Stage rather
     * than running in-ring), mixing decode rows into a prefill step re-stages every decoder's
     * entire history on every layer; hold decode rows out of prefill steps so prefill and decode
     * stay separated. */
    bool any_decoding = false;
    /* The walk a step takes to know what it can carry: whether a row decodes, and the longest
     * prefill that could run beside it. */
    bool has_runnable_prefill = false;
    int64_t next_pf_tok = 0;
    for (int32_t slot : running_) {
        const SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req || !s.running || s.exporting) continue;
        /* The batch split: the decoders a chunk step holds the next steps for are its own
         * group's; the other group's decode in their own steps, beside it. */
        if (group >= 0 && s.grp != group) continue;  // PP2XTP2: hugypufy
        const Request& r = *s.req;
        const int64_t tg = s.seq_len();
        if (r.n_computed < (int64_t)r.prompt.size() || r.n_computed + 1 < tg) {
            has_runnable_prefill = true;
            next_pf_tok = std::max(next_pf_tok, tg - r.n_computed);
        } else {
            any_decoding = true;
        }
    }
    const int64_t admit_cap = max_in_flight();
    if (!waiting_.empty() && !free_cards_.empty() && (int64_t)running_.size() < admit_cap) {
        for (int32_t slot : waiting_) {
            SchedReq& s = *reqs_[(size_t)slot];
            if (!s.req) continue;
            if (s.req->media && !media_ready(s)) continue;
            has_runnable_prefill = true;
            next_pf_tok = std::max(next_pf_tok, s.seq_len());
            break;
        }
    }
    /* Brilliance: a group's step (the batch split) and the mirror of one keep their decode rows:
     * a mirror must plan exactly what the planner planned, and it reads neither count. */
    const bool stream_uncovered = !next && group < 0 && !admit_all_ && any_decoding &&
                                  has_runnable_prefill && stream_uncovered_locked(next_pf_tok);
    bool hold_prefill = false;
    bool hold_decode = false;
    int64_t held_here = 0;  // PP2XTP2: hugypufy
    if (!next) { held_prefill_ = 0; held_decode_ = 0; }
    if (!any_decoding) interleave_left_ = 0;
    if (cfg_.prefill_interleave != 0)
        hold_prefill = interleave_left_ > 0;
    /* The mirror keeps no count of its own: the plan says whether its step held. */
    if (admit_all_) hold_prefill = mirror_hold_;  // PP2XTP2: hugypufy
    if (stream_uncovered && !hold_prefill)
        hold_decode = true;
    mixed_target_active_ = cfg_.mixed_step_target_ms > 0 && any_decoding && !hold_decode;

    /* A span is for a prefill alone in its step (ChunkGeometry::span). A spanned step takes as
     * long as the intervals it carries, so a decode row riding along would wait that long for its
     * token. The span is taken only when the step can hold nothing but one prefill: a single
     * request in an empty engine, or running requests that all have prompt left with no admission
     * possible. Of several, the one with the fewest prompt tokens left takes the step alone and the
     * others wait for it (shortest remaining first): a step of shared_tok split between them runs
     * well under a spanned step's rate, and the first token of the shortest comes first. Every
     * other step -- one with a decode row, or a request to admit -- is planned at
     * ChunkGeometry::shared_tok as a deployment without a span plans it, --busy-prefill-chunk
     * included. So is the one step after a request finished beside them (finished_beside_): a
     * follow-up turn its client sends at once arrives while that step runs, and waits for it
     * rather than for a span several times as long. Both kinds of chunk end on the same interval
     * grid, so a prompt may switch between them at any step. */
    span_now_ = true;
    struct SpanReset { bool& f; ~SpanReset() { f = true; } } span_reset{span_now_};
    /* The running request a spanned step holds, or -1: every other running request sits it out. */
    int32_t span_slot = -1;
    /* Keyed on the flag, not on whether this model has intervals to span: the engine told the
     * plugin that a step wider than shared_tok is one sequence (RadBuildCtx::max_mixed_tok),
     * whatever the geometry turned out to be. */
    if (cfg_.prefill_span > 1) {
        bool lone = false;
        const bool admit_possible = !waiting_.empty() && !free_cards_.empty() &&
                                    (int64_t)running_.size() < admit_cap;
        const bool after_finish = finished_beside_;
        finished_beside_ = false;
        if (!running_.empty() && !admit_possible && !after_finish) {
            int64_t fewest = INT64_MAX;
            for (int32_t slot : running_) {
                const SchedReq& sr = *reqs_[(size_t)slot];
                const Request& rr = *sr.req;
                const int64_t tg = sr.seq_len();
                /* A decode row: a shared step. And a prefill-only request whose prompt is
                 * computed and being copied out (SchedReq::exporting) reads as one here: it takes
                 * no row, but its copy's end is seen at the next step boundary and a first token
                 * on the engine that generates waits on it, so the steps beside it stay short. */
                if (rr.n_computed >= (int64_t)rr.prompt.size() && rr.n_computed + 1 >= tg) {
                    span_slot = -1;
                    break;
                }
                if (tg - rr.n_computed < fewest) { fewest = tg - rr.n_computed; span_slot = slot; }
            }
            lone = span_slot >= 0;
            /* By the whole prefill, not what is left of it, so a prompt keeps spanning through
             * its last intervals (set_span_min). */
            if (lone && span_min_ > 0) {
                const SchedReq& s0 = *reqs_[(size_t)span_slot];
                lone = std::max<int64_t>((int64_t)s0.req->prompt.size(), s0.seq_len()) >= span_min_;
            }
            if (!lone) span_slot = -1;
        } else if (running_.empty() && waiting_.size() == 1) {
            const SchedReq& w = *reqs_[(size_t)waiting_[0]];
            lone = span_min_ == 0 || (w.req && (int64_t)w.req->prompt.size() >= span_min_);
        }
        span_now_ = lone;
        if (!lone) budget = geo_.shared_tok;
    }

    /* A mixed step takes drafts like any other: the linear blocks run the recurrent path over its
     * decode rows and the chunked path over its prefill rows, so a verifying row rolls back as in
     * a pure decode step. Run through the chunked path (which has no num_accepted operand), its
     * rejected tokens would stay folded into the recurrent state and conv window. */
    const int depth = draft_.next_depth();

    /* What else wants into this step, for --busy-prefill-chunk (busy_cap): each decode row still
     * to be walked needs 1 + the deepest window it can take, each prefill row a share, plus one
     * share when a request waits and a slot is free. Counted down as the loop walks, so a row's
     * reserve is what is behind it. */
    const bool share_step = cfg_.busy_prefill_chunk != 0 || mixed_target_active_;
    const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
    /* An eighth of this step's budget, which under a span is shared_tok for a shared step. */
    const int64_t share_tok = std::max<int64_t>(Q, budget / 8 / Q * Q);
    const int64_t dec_row_tok = 1 + std::max<int64_t>({ (int64_t)depth, (int64_t)draft_.step_window(),
                                                         cfg_.draft_suffix ? (int64_t)cfg_.draft_suffix_max : 0 });
    int64_t behind_dec = 0, behind_pf = 0;
    if (share_step) {
        for (int32_t slot : running_) {
            /* Those a spanned step leaves out take no share of it. */
            if (span_slot >= 0 && slot != span_slot) continue;
            /* The batch split (a group's step, the mirror's too): only this group's rows are
             * behind the chunk in this step, and the step is planned before the other group's
             * step before it commits, so its rows are neither counted here. */
            if (group >= 0) {  // PP2XTP2: hugypufy
                const SchedReq& gs = *reqs_[(size_t)slot];
                if (!gs.req || gs.grp != group || in_step(gs)) continue;
            }
            const Request& rr = *reqs_[(size_t)slot]->req;
            const int64_t tg = reqs_[(size_t)slot]->seq_len();
            const bool pf = (rr.n_computed < (int64_t)rr.prompt.size()) || (rr.n_computed + 1 < tg);
            if (pf) { if (!hold_prefill) ++behind_pf; }
            else    { if (!hold_decode) behind_dec += dec_row_tok; }
        }
    }
    const int64_t admit_room = std::min<int64_t>(
        (int64_t)free_cards_.size(), std::max<int64_t>(0, admit_cap - (int64_t)running_.size()));
    const int64_t mixed_target_waits = mixed_target_active_
        ? std::min<int64_t>((int64_t)waiting_.size(), admit_room) : 0;
    /* A waiting request's share is not held in a group's step (the batch split): the planner
     * queues more than the mirror ever sees, and a step's entries must not depend on how many
     * wait behind the one it admits -- the plan would differ between the two. */
    const bool admit_waits = group < 0 && share_step && !waiting_.empty() &&  // PP2XTP2: hugypufy
                             !free_cards_.empty() && (int64_t)running_.size() < admit_cap;
    /* The first prefill chunk held back this step (its index in P.e before the sort) and what
     * it would have taken: whatever the work it made room for did not use goes back to it. */
    int32_t capped_at = -1;
    int64_t capped_full = 0;

    /* The verify gate's view of the step: every decoding sequence's own row, before any drafts. */
    if (lookup_gate_on_) {
        gate_rows_ = 0;
        for (int32_t slot : running_) {
            const SchedReq& g = *reqs_[(size_t)slot];
            if (!g.req) continue;
            const Request& gr = *g.req;
            if (gr.n_computed >= (int64_t)gr.prompt.size() && gr.n_computed + 1 >= g.seq_len())
                ++gate_rows_;
        }
        gate_tokens_ = (double)gate_rows_;
    }

    /* ---------------------------------------------------------- running requests first */
    /* Continuous batching: requests already holding blocks are served before new ones are
     * admitted, so new work never preempts work half done. Wrapped so that if hold_decode
     * leaves P.e empty (no prefill could be admitted or grown), we fall back once to
     * scheduling the held decode rows so decoding never stalls. */
    for (int sched_attempt = 0; sched_attempt < 2; ++sched_attempt) {
    for (size_t i = 0; i < running_.size(); ) {
        if ((int64_t)P.e.size() >= cfg_.max_seqs || budget <= 0) break;  // PP2XTP2: hugypufy
        /* A spanned step holds one sequence (RadBuildCtx::max_mixed_tok): the one chosen above. */
        if (cfg_.prefill_span > 1 && span_now_ && !P.e.empty()) break;
        if (span_slot >= 0 && running_[i] != span_slot) { ++i; continue; }

        int32_t slot = running_[i];
        SchedReq& s = *reqs_[(size_t)slot];
        /* The split: a step carries one group's rows, and one planned behind an open step
         * carries none of the sequences that step already holds. */
        if (group >= 0 && (s.grp != group || in_step(s))) { ++i; continue; }  // PP2XTP2: hugypufy
        Request& r = *s.req;
        /* Its prompt is computed and the engine is copying it out: no row until that ends. */
        if (s.exporting) { ++i; continue; }

        const int64_t target = s.seq_len();
        const bool prefill = (r.n_computed < (int64_t)r.prompt.size()) ||
                             (r.n_computed + 1 < target);
        if (share_step) {
            if (prefill) { if (!hold_prefill) behind_pf = std::max<int64_t>(0, behind_pf - 1); }
            else         { if (!hold_decode) behind_dec = std::max<int64_t>(0, behind_dec - dec_row_tok); }
        }

        int64_t ckpt = -1;
        int64_t want;
        if (prefill && hold_prefill) { ++held_here; ++i; continue; }  // PP2XTP2: hugypufy
        if (!prefill && hold_decode) { ++held_decode_; ++i; continue; }
        if (prefill) {
            const int64_t shares = share_step ? behind_pf + (admit_waits ? 1 : 0) : 0;
            const int64_t mixed_target_shares = mixed_target_active_ ? behind_pf + mixed_target_waits : 0;
            const int64_t reserve = share_step ? behind_dec + share_tok * shares : 0;
            const int64_t cap = busy_cap(r.n_computed, target, budget, reserve, !P.e.empty(),  // PP2XTP2: hugypufy
                                         /*rows_only=*/shares == 0, mixed_target_shares, behind_dec);
            const int64_t end = chunk_end(r, target);
            want = plan_chunk(r.n_computed, end, cap, &ckpt, r.checkpoint_at, &r);
            /* A run read both ways (bidi_fit) the share cannot hold takes the step instead. */
            if (want <= 0 && cap < budget && prog_->encoder.bidirectional &&
                (!mixed_target_active_ || r.media))
                want = plan_chunk(r.n_computed, end, budget, &ckpt, r.checkpoint_at, &r);
            else if (cap < budget && want > 0 && capped_at < 0) {
                const int64_t full = plan_chunk(r.n_computed, end, budget, nullptr,
                                                r.checkpoint_at, &r);
                if (want < full) { capped_at = (int32_t)P.e.size(); capped_full = full; }  // PP2XTP2: hugypufy
            }
            /* A prefill with no room left does not end the walk: it takes nothing this step, but
             * a decode row behind it needs only 1 + its window. With --busy-prefill-chunk off the
             * walk stops here. */
            if (want <= 0 && share_step) { ++i; continue; }
        } else {
            /* A verify step is 1 + n_draft query rows, which is why attention kernels take a
             * query length (spec §10). */
            /* The final speculation gate. It must be here, not only in set_draft, because the
             * n-gram fallback below fills any empty proposal; refusing upstream alone would just
             * swap in a different draft. See Request::may_speculate.
             *
             * The cap is the sequence's own window: `depth`, or under the adaptive policy what
             * its acceptance of the head's drafts pays for. That estimate says nothing about the
             * n-gram fallback, so the fallback is held to the step's window, as deep as the head
             * drafts this step and no deeper. */
            const int cap = draft_.adaptive() ? draft_cap(s) : depth;
            bool ngram = false;
            bool suffix = false;
            /* --draft-suffix: a sequence whose own history ends in a recurring pattern verifies that
             * pattern's earlier continuation in place of the head's draft (the head still drafted
             * behind the step before, so a miss costs nothing but that draft). A function of the
             * committed text alone, so the choice never reads a draw; the rows it verifies carry no
             * coupled state (Request::draft_suffix below), so each is the target's plain draw. */
            const bool can_spec = r.may_speculate && !kv_->has_runtime_window(r.id);
            if (cfg_.draft_suffix && can_spec) {
                int32_t buf[RAD_SCHED_MAX_SPEC];
                const int np = suffix_propose(s, buf);
                if (np > 0) {
                    std::copy(buf, buf + np, s.draft);
                    s.n_draft = np;
                    s.draft_tree = false;
                    suffix = true;
                }
            }
            if (suffix) ngram = true;
            else if (!can_spec) s.n_draft = 0;
            else if (s.n_draft == 0) {
                /* As the only drafter under the adaptive window, the lookup is the head: its
                 * proposal is cut to the sequence's own window. */
                int match = -1;
                s.n_draft = (int32_t)draft_ngram(s, lookup_adapt_ ? cap : draft_.step_window(),
                                                 &match);
                s.draft_tree = false;
                ngram = s.n_draft > 0;
                /* The verify gate (lookup.h). Every proposal is offered, so a held one is still
                 * scored against the text; the --debug-draft-oracle harness (match < 0) is a
                 * verify-path test and always verified. */
                if (ngram && lookup_gate_on_ && match >= 0) {
                    const int64_t pos = (int64_t)r.prompt.size() + (int64_t)r.output.size();
                    lookup_.offer(s.look, pos, s.draft, s.n_draft, match);
                    const double gain =
                        lookup_.expect(s.look, LookupGate::class_of(match), s.n_draft);
                    if (lookup_.pays(gain, s.n_draft, gate_rows_, gate_tokens_)) {
                        gate_rows_ += s.n_draft;
                        gate_tokens_ += gain;
                    } else {
                        lookup_.held(s.look, s.n_draft);
                        s.n_draft = 0;
                        ngram = false;
                    }
                }
            } else if (hybrid_on() && draft_.head_runs()) {
                /* The hybrid (scheduler.h): the head proposed; a long lookup match takes the
                 * window instead, the whole of it. */
                int32_t look[RAD_SCHED_MAX_SPEC];
                int match = 0;
                const int k = lookup_into(s, hybrid_depth(), look, &match, hybrid_match_);
                if (k > 0 && match >= hybrid_match_) {
                    for (int j = 0; j < k; ++j) s.draft[j] = look[j];
                    s.n_draft = k;
                    s.draft_tree = false;
                    ngram = true;
                    ++hybrid_lookup_;
                } else {
                    ++hybrid_head_;
                }
            }
            if (!ngram && s.n_draft > cap) s.n_draft = cap;
            /* A chain never verifies more rows than the program serves (verify_rows_). */
            if (!s.draft_tree && s.n_draft > verify_rows_ - 1) s.n_draft = verify_rows_ - 1;
            s.draft_ngram = ngram;
            s.draft_suffix = suffix;
            /* No verified position at or past the context end: nothing past ctx_limit_ - 1 has a
             * rotary row or block-table column. commit() finishes a sequence before it reaches
             * the limit, so the one token itself always fits. */
            const int64_t spare = ctx_limit_ - 1 - (int64_t)r.n_computed;
            if (ctx_limit_ > 0 && s.n_draft > spare) s.n_draft = spare > 0 ? (int32_t)spare : 0;
            want = 1 + s.n_draft;
            if (want > budget) want = 0;
        }
        if (want <= 0) break;   /* the budget is spent; the rest of running_ waits a step */

        /* A step planned behind an open one preempts nothing (step_sibling): a row the pool cannot
         * serve now sits this step out, and the full step after the commit makes the room for it. */
        if (next && kv_->ensure_from(r.id, r.n_computed + want, r.n_computed) < 0) {  // PP2XTP2: hugypufy
            if (capped_at == (int32_t)P.e.size()) capped_at = -1;
            ++i;
            continue;
        }

        /* KV first; on refusal preempt from the back (lowest priority, latest arrival), the one
         * that would be re-admitted last anyway. Reclaiming from the cache is tried first, but
         * only kEvictRounds times; past that the shortfall is preemption's to fix. */
        int evict_rounds = 0;
        bool failed = false, yielded = false, wait_export = false;
        while (kv_->ensure_from(r.id, r.n_computed + want, r.n_computed) < 0) {
            /* The cache gives blocks back before a running request does: a cached prefix saves
             * work done once, a running request is work in flight. Nothing else releases the
             * cache's references, so this also keeps publishing from leaking. */
            if (++evict_rounds <= kEvictRounds && pc_ && cfg_.prefix_cache &&
                pc_->evict(kEvictBlocks) > 0)
                continue;
            /* Never preempt a sequence whose GPU copy out is actively in flight (export_copy):
             * pick the backmost non-copying sequence at or behind `i`. If no other non-copying
             * sequence stands behind `i` and another running sequence has an in-flight copy out,
             * pause this sequence for the step so tier_tick() can land the copy and free all of
             * its blocks rather than failing or self-preempting `i`. */
            size_t victim_idx = running_.size();
            for (size_t k = running_.size(); k-- > i; ) {
                if (!reqs_[(size_t)running_[k]]->export_busy()) { victim_idx = k; break; }
            }
            const bool no_victim = (victim_idx == running_.size());
            const bool last = victim_idx == i;
            bool other_export_copy = false;
            if (last) {
                for (size_t k = 0; k < running_.size(); ++k) {
                    if (k != i && reqs_[(size_t)running_[k]]->export_busy()) {
                        other_export_copy = true;
                        break;
                    }
                }
            }
            const bool has_export_copy = no_victim || (last && other_export_copy);
            if (!kv_->can_ever_fit(r.n_computed + want) || (last && i == 0 && !has_export_copy)) {
                /* §17: either no pool could serve this length, or the request runs alone and
                 * still cannot grow. Fail the request rather than deadlock; defer block release if
                 * a streaming P2P copy is currently reading from this sequence's KV blocks. */
                RAD_WARN("request %llu failed: the KV pool cannot hold %lld tokens%s",
                         (unsigned long long)r.id, (long long)(r.n_computed + want),
                         kv_->can_ever_fit(r.n_computed + want)
                             ? " and nothing else is left to preempt"
                             : " at any occupancy");
                close_request(s, ReqState::Failed, "kv_exhausted", s.export_busy(), true, RAD_E_FULL,
                              "the KV pool cannot hold it");
                failed = true;
                break;
            }
            if (has_export_copy) { wait_export = true; break; }
            if (victim_idx + 1 < running_.size()) {
                const int32_t vslot = running_[victim_idx];
                running_.erase(running_.begin() + (ptrdiff_t)victim_idx);
                running_.push_back(vslot);
            }
            /* The back of the running set gives its blocks up. When that is this request, the
             * requests ahead of it hold the pool: it is preempted by recompute and waits for
             * them, rather than failed. */
            /* A victim that published keeps its blocks in the cache: eviction gets its rounds
             * back, so they are reclaimed before anyone else is preempted. */
            if (preempt_back() == PreemptResult::PreemptedPublished) evict_rounds = 0;
            preempted_here = true;
            if (last) { yielded = true; break; }
        }
        /* close_request or preempt_back removed it from running_; i now indexes the next. A chunk
         * marked as held back has no entry after all, and the mark would name whichever comes next
         * or none. */
        if (failed || yielded) {
            if (capped_at == (int32_t)P.e.size()) capped_at = -1;  // PP2XTP2: hugypufy
            continue;
        }
        if (wait_export) {
            if (capped_at == (int32_t)P.e.size()) capped_at = -1;
            ++i;
            continue;
        }

        StepEntry e;
        e.req = &r;
        e.seq = r.id;
        e.slot = slot;
        e.card = s.card;
        e.n_tokens = (int32_t)want;
        e.ctx_len = (int32_t)r.n_computed;
        e.n_spec = prefill ? 0 : s.n_draft;
        /* Keep the request's window equal to the entry's. Sampler::build_step sizes its staging
         * from Request::n_draft (1 + n_draft rows) while the batch sizes its logits rows from
         * `n_spec`; setting only one makes the sampler stage the wrong number of rows. Set here,
         * once, where the window is decided. */
        r.n_draft = e.n_spec;
        r.draft   = e.n_spec ? s.draft : nullptr;
        /* One-based: the number of tokens the previous step committed, with the rolling windows
         * read at `n_accepted - 1`, so 0 is never valid. A prefill rolls nothing back, which is
         * 1, as the kernels assume when the operand is absent (ple_conv's contract). Every chunk
         * after the first is warm (`has_init` is the context length), and a warm read at -1 would
         * take the slot before: the previous channel's sample in ple_conv, a foreign token in
         * ngram_ids. */
        e.n_accepted = prefill ? 1 : r.n_accepted + 1;
        e.conv_cursor = s.conv_cursor;
        e.draft = s.draft;
        e.n_draft = s.n_draft;
        e.is_prefill = prefill;
        e.ngram = !prefill && s.draft_ngram && s.n_draft > 0;
        e.suffix = e.ngram && s.draft_suffix;
        /* A suffix or hybrid prompt-lookup chain has no model node: the coupled sampler binds no
         * state to any row of it (core/sample/sampler.cpp), whatever stale state the head's own
         * draft for these positions left. */
        r.draft_suffix = e.suffix;
        r.draft_ngram  = e.ngram;
        /* A tree drafter's parents, unless prompt lookup replaced its proposal with a chain. */
        e.draft_parent = (!prefill && s.draft_tree && !e.ngram) ? s.draft_par : nullptr;
        r.draft_parent = e.n_spec ? e.draft_parent : nullptr;
        e.produces_token = (r.n_computed + want >= target);
        /* The snapshot a hit resumes from, consumed once: the state is in the slot for the whole
         * sequence after this, and restoring it again on a later chunk would rewind it. */
        e.ckpt_restore = s.ckpt_src;
        s.ckpt_src = -1;
        /* The checkpoint is the state after the chunk's token at `ckpt`: its last, where the split
         * put the interval boundary there, or inside it for a window snapshot (plan_chunk). */
        if (ckpt > 0) reserve_ckpt(e, r, ckpt, (int32_t)(ckpt - r.n_computed - 1));
        if (next) s.entry_next = (int32_t)P.e.size();  // PP2XTP2: hugypufy
        else      s.entry      = (int32_t)P.e.size();
        s.sched_tokens = (int32_t)want;
        P.e.push_back(e);
        P.n_tok += want;
        if (prefill && mixed_target_active_) {
            mixed_target_prefill_planned_ += want;
        }
        if (!prefill && s.n_draft > P.n_spec) P.n_spec = s.n_draft;
        budget -= want;
        ++i;
    }

    /* ---------------------------------------------------------- admission */
    /* Skipped in a step that preempted: the pool just refused a request that already had blocks,
     * so it would refuse a new one, and the queue's front is now the preempted request. */
    if (!preempted_here && !hold_prefill) {
        /* Throughput: the cheapest to start first, the aged before them (score_waiting). The walk
         * below then holds the queue behind a request that cannot be admitted, as in arrival
         * order: what stands behind it costs more, and an aged one gets the room it waits for. */
        score_waiting();
        /* `at` walks the queue and `took_` is what it admitted: a request whose media is not
         * encoded yet stays where it is and the one behind it is asked, so the queue is compacted
         * after the walk rather than cut at its front. */
        size_t at = 0;
        bool reclaimed_idle_states = false;
        /* The split: this step admits into its group until the group holds what admit_target
         * allows (the same count group_has_work made); the mirror admits all the plan admitted. */
        int64_t n_adm = 0, adm_room = INT64_MAX;  // PP2XTP2: hugypufy
        if (group >= 0 && !admit_all_) {
            int64_t n_g = 0, n_other = 0, waiting_fresh = 0;
            for (int32_t slot : running_) {
                const SchedReq& rs = *reqs_[(size_t)slot];
                if (!rs.req || !rs.running) continue;
                if (rs.grp == group) ++n_g; else ++n_other;
            }
            for (int32_t slot : waiting_) {
                const SchedReq& ws = *reqs_[(size_t)slot];
                if (ws.req && ws.grp < 0) ++waiting_fresh;
            }
            adm_room = admit_target(group, n_g, n_other, waiting_fresh) - n_g;
            if (adm_room < 0) adm_room = 0;
        }
        while (at < waiting_.size() &&
               (int64_t)(running_.size() + took_.size()) < admit_cap &&
               (int64_t)P.e.size() < admit_cap && budget > 0) {
            /* A step planned for one prefill holds that one (span_now_ above). */
            if (cfg_.prefill_span > 1 && span_now_ && !P.e.empty()) break;
            int32_t slot = waiting_[at];
            SchedReq& s = *reqs_[(size_t)slot];
            /* The split: a request never admitted joins the group of the step that admits it, a
             * preempted one goes back to its own; and no more of them than the group's target. */
            if (group >= 0) {
                if (s.req && s.grp >= 0 && s.grp != group) { ++at; continue; }
                if (n_adm >= adm_room) break;
            }
            /* Generation reserves one position after the prompt. An embedding consumes just
             * the prompt, so its exact context boundary fits without a generation slot.
             * close_request removes a refused input from waiting_, so `at` names the next one. */
            if (ctx_limit_ > 0 &&
                (s.seq_len() > ctx_limit_ || (!s.req->embed && s.seq_len() == ctx_limit_))) {
                RAD_WARN("request %llu failed: %lld tokens leave no room in a %lld-token context",
                         (unsigned long long)s.req->id, (long long)s.seq_len(),
                         (long long)ctx_limit_);
                close_request(s, ReqState::Failed, "context_length_exceeded", false, true,
                              RAD_E_FULL, "it leaves no room in the context");
                continue;
            }
            /* Media first: a request whose items are not encoded keeps its place and the next is
             * asked; the engine encodes before the next step (encodes_pending). */
            if (s.req->media && !media_ready(s)) { ++at; continue; }
            /* Leave one share for the next queued request when there is one and a slot for it
             * (busy_cap). Embed inputs are whole-or-nothing, so a share could only turn their
             * admission into a refusal. */
            const int64_t areserve =
                group < 0 && share_step && !s.req->embed && at + 1 < waiting_.size() &&  // PP2XTP2: hugypufy
                (int64_t)(running_.size() + took_.size()) + 1 < admit_cap &&
                (int64_t)P.e.size() + 1 < admit_cap && free_cards_.size() > 1
                    ? share_tok : 0;
            admit_full_ = 0;
            admit_next_step_ = false;
            admission_failure_ = AdmissionFailure::None;
            admission_reclaim_pending_ = false;
            const int64_t mixed_target_shares = mixed_target_active_
                ? std::min<int64_t>(
                    (int64_t)waiting_.size() - (int64_t)at - 1,
                    std::min<int64_t>(
                        admit_cap - (int64_t)P.e.size() - 1,  // PP2XTP2: hugypufy
                        (int64_t)free_cards_.size() - 1))
                : 0;
            const int as = admit_one(s, budget, areserve,
                                     std::max<int64_t>(0, mixed_target_shares), independent == &s);
            if (as == RAD_OK) publish_admission(s);
            independent = nullptr;  /* never on a retry, even in this walk */
            /* An idle engine that cannot start this request will not be able to on the next
             * step either: nothing is running to free a block or a slot. Fail it and ask the
             * next, instead of returning an empty plan forever (every waiter stays Waiting,
             * the GPU idles). A refusal that is only a wait for a deferred restore
             * (admit_next_step_) still waits. */
            if (idle_refuse_ && as < 0 && running_.empty() && took_.empty() && P.e.empty() &&  // PP2XTP2: hugypufy
                !restore_busy() && !admit_next_step_ && s.req) {
                idle_refuse_ = false;
                RAD_WARN("request %llu failed: its prompt of %zu tokens does not fit the KV "
                         "cache with nothing running (%s); a larger cache (gpu memory, "
                         "kv-cache-dtype) or a shorter prompt serves it",
                         (unsigned long long)s.req->id, s.req->prompt.size(), rad_strerror(as));
                close_request(s, ReqState::Failed, "idle_admission", false, true, as,
                              "the prompt does not fit the KV cache with nothing running");
                continue;
            }
            /* A preempted request waiting for its whole-recompute gate lets the next one be asked;
             * an overdue one does not. The room the overdue path made this step is for it, and a
             * request queued behind it would take that room back: a victim just forced off for it,
             * its prompt published, needs almost nothing to come back, and under KV pressure the
             * same victim was forced off and re-admitted 26 times in 16 s while the overdue request
             * waited. */
            if (as == kAdmitWait) {
                if (!s.restoring && s.req->state == ReqState::Preempted &&
                    preempt_wait_overdue(s))
                    break;
                /* A fresh prompt waiting for room holds the queue behind it: shorter requests
                 * admitted past it would keep taking the room it waits for, and nothing ages a
                 * waiting fresh request the way an overdue preempted one is aged. */
                if (room_wait_) break;
                ++at;
                continue;
            }
            if (as < 0 && admission_failure_ == AdmissionFailure::Allocator) {
                close_request(s, ReqState::Failed, "admission_allocator", false, true, as,
                              "cache allocation failed during admission");
                continue;
            }
            /* Keep FIFO while a runner can free room, or a deferred owner still needs its
             * fence. Otherwise an idle, fresh head has no actor that can repair a shortage:
             * reclaim idle state slots once, then fail it through normal ownership cleanup.
             * Eviction that reached its work bound while progressing gets another pass. */
            if (as < 0 && admission_failure_ == AdmissionFailure::Capacity &&
                s.req && s.req->state != ReqState::Preempted && running_.empty() &&
                took_.empty() && P.e.empty() && !restore_busy() && !admit_next_step_ &&  // PP2XTP2: Brilliance
                n_deferred_ == 0) {
                if (!reclaimed_idle_states) {
                    reclaimed_idle_states = true;
                    if (kv_->release_idle_states() > 0) continue;
                }
                if (!admission_reclaim_pending_) {
                    close_request(s, ReqState::Failed, "admission_capacity", false, true, as,
                                  "cache capacity unavailable on an idle engine");
                    continue;
                }
            }
            /* An overdue preempted prefill on an idle engine that still cannot be admitted will
             * not become admissible by waiting: nothing is running to finish and free the pool.
             * Fail it (spec §17) and ask the next request, instead of parking the step loop. Not
             * when this step admitted someone ahead of it (the budget or a card went to them) or
             * the refusal is a restore waiting a step for deferred releases: both clear by the
             * next step, and failing them lost two of ten preempted requests under KV pressure
             * once their prompts were published at the preemption (1. 11. 2026). */
            if (as < 0 && running_.empty() && took_.empty() && P.e.empty() &&  // PP2XTP2: hugypufy
                !restore_busy() && !admit_next_step_ &&
                admission_failure_ != AdmissionFailure::ExternalCapacity &&
                s.req && s.req->state == ReqState::Preempted &&
                preempt_wait_overdue(s)) {
                RAD_WARN("request %llu failed: overdue preempted prefill could not be admitted "
                         "with nothing running (%s)",
                         (unsigned long long)s.req->id, rad_strerror(as));
                close_request(s, ReqState::Failed, "preempt_admission", false, true, as,
                              "overdue preempted prefill could not be admitted on an idle engine");
                continue;
            }
            if (as < 0) break;                     /* head of line: do not admit behind it */
            if (admit_full_ > s.sched_tokens && capped_at < 0) {
                capped_at = (int32_t)P.e.size();  // PP2XTP2: hugypufy
                capped_full = admit_full_;
            }

            Request& r = *s.req;
            StepEntry e;
            e.req = &r;
            e.seq = r.id;
            e.slot = slot;
            e.card = s.card;
            e.n_tokens = s.sched_tokens;
            e.ctx_len = (int32_t)r.n_computed;
            e.n_spec = 0;
            /* The sampler sizes its staging off the Request's own window, and a request back from
             * preemption may still carry a drafter's proposal. */
            r.n_draft = 0;
            r.draft = nullptr;
            r.draft_parent = nullptr;
            e.n_accepted = 1;               /* one-based; a prefill rolls nothing back */
            e.conv_cursor = s.conv_cursor;
            e.draft = s.draft;
            e.n_draft = 0;
            e.is_prefill = true;
            e.produces_token = (r.n_computed + s.sched_tokens >= s.seq_len());
            /* admit_one just set ckpt_src, and this is the entry it applies to. Consumed once:
             * restoring again on a later chunk would rewind the recurrence to the hit. */
            e.ckpt_restore = s.ckpt_src;
            s.ckpt_src = -1;
            if (s.pending_ckpt > 0)
                reserve_ckpt(e, r, s.pending_ckpt, (int32_t)(s.pending_ckpt - r.n_computed - 1));
            if (next) s.entry_next = (int32_t)P.e.size();  // PP2XTP2: hugypufy
            else      s.entry      = (int32_t)P.e.size();
            if (group >= 0 && s.grp < 0) s.grp = group;   /* the split: the step's group, from its first admission */
            ++n_adm;
            P.e.push_back(e);
            P.n_tok += s.sched_tokens;
            if (mixed_target_active_) {
                mixed_target_prefill_planned_ += s.sched_tokens;
            }
            budget -= s.sched_tokens;
            took_.push_back(at);
            ++at;
        }
        if (!took_.empty()) {
            for (size_t i : took_) queue_insert(running_, waiting_[i]);
            size_t w = 0, k = 0;
            for (size_t i = 0; i < waiting_.size(); ++i) {
                if (k < took_.size() && took_[k] == i) { ++k; continue; }
                waiting_[w++] = waiting_[i];
            }
            waiting_.resize(w);
            /* Overdue preemptions check fit before the next admission walk.
             * These indices belong to the queue before compaction. */
            took_.clear();
        }
    }
    if (hold_decode && P.e.empty()) {
        hold_decode = false;
        hold_prefill = true;
        held_decode_ = 0;
        held_here = 0;
        preempted_here = false;
        continue;
    }
    break;
    }

    /* Budget the held-back chunk reserved for others but they did not use goes back to it. The
     * reserve is a forecast: a decode row drafts less than its window, an admission is refused,
     * a step preempts and skips admission. A chunk held to the stager's floor in a step with
     * nothing else is the slow pass the floor exists to avoid, so the unused budget is returned,
     * as far as plan_chunk allows and only if the pool grants the blocks without preempting. */
    if (capped_at >= 0) {
        StepEntry& e = P.e[(size_t)capped_at];  // PP2XTP2: hugypufy
        const Request& r = *e.req;
        SchedReq& s = *reqs_[(size_t)e.slot];
        const int64_t had = e.n_tokens;
        /* An explicit --busy-prefill-chunk N is a ceiling, not a forecast: the chunk grows back
         * to it at most. */
        int64_t limit = std::min(capped_full, had + budget);
        if (cfg_.busy_prefill_chunk > 0) limit = std::min(limit, std::max(had, cfg_.busy_prefill_chunk));
        if (mixed_target_active_ && mixed_target_.cap() > 0) {
            const int64_t other = std::max<int64_t>(0, mixed_target_prefill_planned_ - had);
            const int64_t left = std::max<int64_t>(0, mixed_target_.cap() - other);
            limit = std::min(limit, std::max(had, left));
        }
        int64_t ckpt = -1;
        const int64_t grown = e.ckpt_slot < 0 && limit > had
            ? plan_chunk(r.n_computed, chunk_end(r, s.seq_len()), limit, &ckpt, r.checkpoint_at, &r)
            : had;
        if (grown > had && kv_->ensure_from(r.id, r.n_computed + grown, r.n_computed) >= 0) {
            e.n_tokens = (int32_t)grown;
            e.produces_token = (r.n_computed + grown >= s.seq_len());
            if (ckpt > 0) reserve_ckpt(e, r, ckpt, (int32_t)(ckpt - r.n_computed - 1));
            s.sched_tokens = (int32_t)grown;
            P.n_tok += grown - had;  // PP2XTP2: hugypufy
            if (mixed_target_active_) mixed_target_prefill_planned_ += grown - had;
            budget -= grown - had;
        }
        if (e.n_tokens < capped_full) ++m_.prefill_chunks_capped;
    }

    if (P.e.empty()) {  // PP2XTP2: hugypufy
        if (!next) { interleave_left_ = 0; held_prefill_ = 0; held_decode_ = 0; }
        return nullptr;
    }

    /* Decode rows first, so each half is contiguous. The running loop walks `running_` in
     * priority order, interleaving the two kinds; sorted, a block can issue the recurrent path
     * over one run of sequences and the chunked path over the other. cu_seqlens holds absolute
     * row offsets, so a sub-array needs no rebasing (RadBatch::n_seq_decode).
     *
     * Stable, so each half keeps the scheduler's order. `s.entry` indexes this vector and was
     * assigned before the sort, so every one is rewritten here; a stale index makes a request
     * read another's result. */
    {
        part_.clear();
        size_t w = 0;
        for (size_t i = 0; i < P.e.size(); ++i) {  // PP2XTP2: hugypufy
            if (P.e[i].is_prefill) part_.push_back(P.e[i]);
            else P.e[w++] = P.e[i];
        }
        for (const StepEntry& e : part_) P.e[w++] = e;
    }
    for (size_t i = 0; i < P.e.size(); ++i) {
        StepEntry& e = P.e[i];
        if (e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
        if (next) reqs_[(size_t)e.slot]->entry_next = (int32_t)i;
        else      reqs_[(size_t)e.slot]->entry      = (int32_t)i;
    }

    /* Phase from what was scheduled; the run phase indexes bucket tables by it. A step with one
     * prefill chunk is MIXED, not DECODE, or it would pick the skinny-GEMM band for a large
     * GEMM. */
    bool any_pf = false; int64_t n_dec = 0;
    for (const StepEntry& e : P.e) { if (e.is_prefill) any_pf = true; else ++n_dec; }  // PP2XTP2: hugypufy
    P.phase = any_pf && n_dec ? RAD_PHASE_MIXED
                : any_pf         ? RAD_PHASE_PREFILL
                                 : RAD_PHASE_DECODE;
    if (mixed_target_active_) {
        mixed_target_prefill_continues_ = false;
        for (const StepEntry& e : P.e)  // PP2XTP2: hugypufy
            if (e.is_prefill && !e.produces_token) mixed_target_prefill_continues_ = true;
    }

    P.n_seq_decode = n_dec;
    P.n_tok_decode = 0;
    for (int64_t i = 0; i < n_dec; ++i) P.n_tok_decode += P.e[(size_t)i].n_tokens;
    /* The rows the card's acceptance reads (advance.h), in final order: each entry's token row of
     * its first verified position, its first sampled row, and its draft count. Entries that
     * produce a token get 1 + n_spec sampled rows each, in the order the builder writes out_ids
     * and the engine reads them back. */
    {
        int64_t k = 0;
        int32_t row = 0;
        for (StepEntry& e : P.e) {  // PP2XTP2: hugypufy
            e.dev_tok = (int32_t)(k + e.n_tokens - 1 - e.n_spec);
            e.dev_out = e.produces_token ? row : -1;
            e.dev_aux = e.n_spec;
            if (e.produces_token) row += 1 + e.n_spec;
            k += e.n_tokens;
        }
    }
    /* S-02: a mixed step carrying one whole chunk beside decode rows may open a chunk group.
     * Every refusal leaves the plan as it is, so a step is only ever sliced when the design's
     * conditions all hold. */
    start_group();
    /* Every snapshot this step restores from must still be in the store. The prefix cache keeps a
     * handed-out snapshot's slot until the next step begins (PrefixCache::begin_step), so this
     * should always hold; it is checked because restoring from a released slot reads another
     * session's state. A step that fails it is abandoned like a failed staging (below): the
     * request gives its hit back and is prefilled again. */
    bool lost_restore = false;
    for (const StepEntry& e : P.e) {  // PP2XTP2: hugypufy
        if (e.ckpt_restore < 0 || kv_->checkpoint_held(e.ckpt_restore)) continue;
        RAD_ERR("sequence %llu was to resume from checkpoint slot %d, which the store no longer "
                "holds; its hit is given back and its prompt prefilled again",
                (unsigned long long)e.seq, (int)e.ckpt_restore);
        if (pc_) pc_->retire_ckpt_slot(e.ckpt_restore);
        lost_restore = true;
    }

    /* Start the step clock from entry to step() so any synchronous KV-loan reclaim inside
     * kv_->ensure_from() (which drains in-flight GPU work from earlier non-waiting steps) is
     * charged to step_ns instead of disappearing into PH_PLAN. A step planned behind an open one
     * is timed from promote_next, not from here. */
    if (!next) step_start_ = plan_start;  // PP2XTP2: hugypufy
    BatchBuilder::BuildFault fault;
    const RadBatch* b = lost_restore ? nullptr : builder_.build(P, *kv_, step_, &fault);
    if (!b) {
        /* Staging failed. Nothing was computed, so nothing is committed and n_computed did not
         * advance. If the failure belongs to one request (fault.seq != 0), close only that
         * request with an error so its blocks are released and the remaining requests keep
         * stepping on the next pass. Otherwise, propagate the step-wide or device error status
         * to the caller so the step loop does not mistake a failed build for idle.
         *
         * A restore cannot be re-scheduled: the entry consumed its checkpoint slot, and the next
         * step would run on as if the recurrent state were in place. Such a request gives its
         * hit back and returns to the queue for a fresh lookup. */
        bool closed_offender = false;
        for (StepEntry& e : P.e) {  // PP2XTP2: hugypufy
            SchedReq& s = *reqs_[(size_t)e.slot];
            if (next) s.entry_next = -1;
            else      s.entry      = -1;
            if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0 && s.req) {
                const int64_t cpos = (int64_t)e.ctx_len + e.ckpt_tok + 1;
                (void)take_ckpt_skip(e.seq, cpos);
                if (pc_) pc_->abort_checkpoint(*s.req, cpos);
            }
            if (!lost_restore && fault.status < 0 && fault.seq != 0 &&
                e.seq == fault.seq && s.req) {
                close_request(s, ReqState::Failed, "batch_build_failed",
                              /*defer_free=*/s.export_busy(), /*publish=*/false,
                              fault.status, fault.why ? fault.why : "step batch build failed");
                closed_offender = true;
                continue;
            }
            if (e.ckpt_restore < 0 || !s.req) continue;
            undo_hit(s);
            drop_card(s);
            s.running = false;
            s.req->state = ReqState::Waiting;
            queue_erase(running_, s.slot);
            queue_insert(waiting_, s.slot);
        }
        P.reset();  // PP2XTP2: hugypufy
        if (!next) step_open_ = false;
        else       next_open_ = false;
        if (!lost_restore && fault.status < 0 && !closed_offender && status)
            *status = fault.status;
        return nullptr;
    }

    /* --prefill-interleave's bookkeeping of this step: held with the plan (StepPlan::hold), since
     * a step planned behind an open one arms or spends the hold when it opens (promote_next), and
     * the mirror of a pipeline's last stage keeps no count (it takes the hold from the plan). The
     * open step's own count is not touched for a step planned behind it. */
    P.hold     = hold_prefill;  // PP2XTP2: hugypufy
    P.decoding = any_decoding;
    P.held_n   = (int32_t)held_here;
    held_prefill_ = next ? held_prefill_ : held_here;

    /* A step planned behind an open one is counted, and opens, when promote_next makes it the open
     * one: until then the open step's counters and phase are the ones its commit and timing read. */
    if (next) return b;

    /* Step-shape counters, updated only once the batch exists so failed builds never inflate
     * them. `steps_mixed` / `steps` shows how often a step carries both kinds of row.
     * `decode_rows_unspeculated` counts every decode row that took no draft, whatever the reason
     * (depth 0, an ineligible request, nothing to propose). */
    switch (P.phase) {  // PP2XTP2: hugypufy
        case RAD_PHASE_PREFILL: ++m_.steps_prefill; break;
        case RAD_PHASE_MIXED:   ++m_.steps_mixed;   break;
        default:                ++m_.steps_decode;  break;
    }
    if (cfg_.prefill_interleave != 0 && !admit_all_) {  // PP2XTP2: hugypufy
        /* Armed only while a prompt continues past this step: after a last chunk nothing is left
         * to interleave, and holding would only keep the next request out. Nor after a chunk cut
         * at a chat prompt's history end (plan_chunk): what is left is the generation prompt and
         * under a quantum of history, a last chunk in all but name, which runs in the next step. */
        bool any_pf_i = false;  // PP2XTP2: hugypufy
        const bool continues = interleave_continues(P, &any_pf_i);
        if (any_pf_i) interleave_left_ = any_decoding && (continues || !enc_want_.empty()) ? interleave_steps() : 0;
        else if (interleave_left_ > 0) --interleave_left_;
        if (held_prefill_ > 0) ++m_.steps_held;
    }
    for (const StepEntry& e : P.e)  // PP2XTP2: hugypufy
        if (!e.is_prefill && e.n_spec == 0) ++m_.decode_rows_unspeculated;
    ++step_;
    step_open_ = true;
    cur_group_ = group;
    if (group >= 0) last_group_ = group;
    open_start_ns_.store(step_start_.time_since_epoch().count(), std::memory_order_relaxed);
    open_phase_.store(P.phase, std::memory_order_release);
    return b;
}

/* ------------------------------------------------------------------ media */
bool Scheduler::prefill_active_locked() const {
    for (int32_t slot : running_) {
        const SchedReq& s = *reqs_[(size_t)slot];
        if (s.req && s.req->n_computed < (int64_t)s.req->prompt.size()) return true;
    }
    return false;
}

/* Whether a prefill of up to `pf_tok` tokens beside decode rows would leave the ring of a streamed
 * KV group: its history would then be staged through KVView::Stage, every decoder's with it. */
bool Scheduler::stream_uncovered_locked(int64_t pf_tok) const {
    if (!prog_) return false;
    const int64_t step_pf = std::min(pf_tok, cfg_.max_tok);
    for (size_t gi = 1; gi < prog_->kv_groups.size(); ++gi) {
        const RadKVStream* sv = kv_->stream_view((int32_t)gi);
        if (!sv || sv->slots <= 0) continue;
        const int64_t top = kv_->held_top_blocks((int32_t)gi);
        if (top > sv->slots) return true;
        const int64_t bs = kv_->block_tokens((int32_t)gi);
        if (bs > 0 && top + (step_pf + bs - 1) / bs > sv->slots) return true;
    }
    return false;
}

bool Scheduler::prefill_continues(bool next_plan) const {
    std::lock_guard<std::mutex> lk(mu_);
    /* Only the step being released has a plan to read. Between a commit and the next step (an
     * encoder pass is prepared there) `plan_` is the committed step's, whose requests in_step() no
     * longer holds: a cancel and reap may have released one. A step issued ahead is released
     * against `plan_next_`, the plan it runs. */
    if (stage_rows_ <= 0) return false;
    if (next_plan ? !next_open_ : !step_open_) return false;
    const StepPlan& p = next_plan ? plan_next_ : plan_;
    /* The next step is held to decode rows (--prefill-interleave): experts staged for a chunk now
     * would be dropped by that step. A plan the scheduler has released (step(), or promote_next()
     * for one issued ahead) has armed the hold in interleave_left_ already; a step issued ahead is
     * released against plan_next_ before that, so its hold is the one its own shape will arm. */
    int64_t hold = interleave_left_;
    if (next_plan && cfg_.prefill_interleave != 0) {
        int64_t n_dec = 0;
        bool continues = false;
        for (const StepEntry& e : p.e) {
            if (e.is_prefill) { if (!e.produces_token) continues = true; }
            else ++n_dec;
        }
        hold = n_dec && continues ? interleave_steps() : 0;
    }
    if (hold > 0) return false;
    for (const StepEntry& e : p.e) {
        if (!e.is_prefill || e.slot < 0 || (size_t)e.slot >= reqs_.size() || !reqs_[(size_t)e.slot])
            continue;
        const int64_t left = reqs_[(size_t)e.slot]->seq_len() - ((int64_t)e.ctx_len + e.n_tokens);
        if (left >= stage_rows_) return true;
    }
    return false;
}

int64_t Scheduler::media_prefix_reuse(const Request& r) const {
    if (!cfg_.prefix_cache || !pc_ || !kv_ || r.prompt.empty()) return 0;
    /* Read-only lookup: the same capped hit admission would get, but without adopting blocks,
     * restoring from the host tier, or advancing the cache's use clocks. */
    HitCap cap;
    const bool capped = refill_cap(r, &cap);
    const CacheHit h = pc_->probe_cached(r, capped ? &cap : nullptr);
    int64_t reuse = h.n_attn_tokens;
    if (geo_.checkpoints() && h.n_linear_tokens < reuse) reuse = h.n_linear_tokens;
    const int64_t last = (int64_t)r.prompt.size() - 1;
    if (reuse > last) reuse = last;
    if (reuse < 0) reuse = 0;
    if (geo_.exact && reuse > 0 &&
        !(geo_.checkpoints() && h.checkpoint_slot >= 0 && reuse == h.n_linear_tokens)) {
        const int64_t g = geo_.grid_floor(reuse);
        if (g < reuse) reuse = g;
    }
    if (reuse > 0 && has_linear_state_ && h.checkpoint_slot < 0) reuse = 0;
    const bool win_hit = geo_.checkpoints() && kv_->has_window_snapshot() && reuse > 0 &&
                         h.checkpoint_slot >= 0 && reuse == h.n_linear_tokens;
    if (reuse > 0 && (hit_holes_trunk_ || (hit_needs_window_ && !win_hit))) reuse = 0;
    return reuse;
}

bool Scheduler::media_item_covered(const Request& r, const mm::Item& it, int64_t reuse) const {
    if (!r.media || reuse <= 0) return false;
    bool found = false, any_positive = false;
    for (const mm::RopeLayout::Run& run : r.media->rope.runs) {
        if (run.item < 0 || (size_t)run.item >= r.media->items.size()) continue;
        if (r.media->items[(size_t)run.item].item.get() != &it) continue;
        found = true;
        if (run.n > 0) any_positive = true;
        if ((int64_t)run.tok < 0 || (int64_t)run.tok + (int64_t)run.n > reuse) return false;
    }
    return found && any_positive;
}

bool Scheduler::media_ready(SchedReq& s) {
    Request& r = *s.req;
    bool ready = true;
    const bool can_probe = !s.media_skip_checked && !s.media_no_skip &&
                           cfg_.prefix_cache && pc_ && r.n_computed == 0 &&
                           !r.media->rope.runs.empty();
    int64_t reuse = -1;
    for (mm::Placed& p : r.media->items) {
        if (!p.item) continue;
        mm::Item& it = *p.item;
        if (it.encoded) continue;
        if (can_probe) {
            if (reuse < 0) reuse = media_prefix_reuse(r);
            if (reuse > 0 && media_item_covered(r, it, reuse)) {
                it.encoded = true;
                it.prefix_covered = true;
                continue;
            }
        }
        ready = false;
        if (!it.queued) {
            it.queued = true;
            enc_want_.push_back(p.item);
        }
    }
    if (can_probe) s.media_skip_checked = true;
    return ready;
}

bool Scheduler::has_decoding_locked() const {
    for (int32_t slot : running_) {
        const SchedReq& s = *reqs_[(size_t)slot];
        if (s.req && s.running && s.req->n_computed >= (int64_t)s.req->prompt.size()) return true;
    }
    return false;
}

bool Scheduler::has_running() const {
    std::lock_guard<std::mutex> lk(mu_);
    return !running_.empty();
}

bool Scheduler::encodes_pending() const {
    std::lock_guard<std::mutex> lk(mu_);
    return !enc_want_.empty();
}

bool Scheduler::encode_due() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (enc_want_.empty()) return false;
    if (cfg_.prefill_interleave != 0 && interleave_left_ > 0 && has_decoding_locked()) return false;
    return true;
}

/* A pass of the encoder can run for seconds with no step, so no step publishes while it runs.
 * Its start and end are published here instead, and the observers' copy carries the start
 * (SchedMetrics::encode_started_ns): a reader adds the time since, and the encoder reads busy
 * while it encodes rather than all at once when it is done. Both publications wait out a reader
 * instead of skipping, and the end's counter update is made under pub_mu_, so no reader sees the
 * pass ended and its time not yet added, or the time since its start larger than the pass. */
void Scheduler::take_encodes(std::vector<std::shared_ptr<mm::Item>>* out) {
    std::lock_guard<std::mutex> pk(pub_mu_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        out->clear();
        enc_want_.erase(
            std::remove_if(enc_want_.begin(), enc_want_.end(),
                           [](const std::shared_ptr<mm::Item>& ip) {
                               return !ip || ip->cancelled.load(std::memory_order_acquire);
                           }),
            enc_want_.end());
        out->swap(enc_want_);
        if (out->empty()) return;
        enc_active_ = (int64_t)out->size();
        enc_started_ns_ = (int64_t)rad_mono_ns();
    }
    publish_held();
}

void Scheduler::fail_encodes(const std::vector<BatchBuilder::EncoderPart>& parts, int status) {
    std::lock_guard<std::mutex> lk(mu_);
    /* Unencoded items still belong to waiting requests. A cancellation may
     * already have removed one. close_request erases the slot and marks all
     * its items cancelled, so requeue_encodes can keep the rest of the batch. */
    for (size_t i = 0; i < waiting_.size();) {
        SchedReq& s = *reqs_[(size_t)waiting_[i]];
        bool hit = false;
        if (s.req->media) {
            for (const auto& item : s.req->media->items)
                if (item.item && std::any_of(parts.begin(), parts.end(), [&](const auto& p) {
                        return p.item == item.item.get();
                    })) { hit = true; break; }
        }
        if (!hit) { ++i; continue; }
        close_request(s, ReqState::Failed, "vision_tower_unavailable", false, false, status,
                      status == RAD_E_IO ? "could not read the vision tower from the model file"
                                         : "insufficient host memory to pin the vision tower");
    }
}

void Scheduler::requeue_encodes(std::vector<std::shared_ptr<mm::Item>>* items) {
    if (!items || items->empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    /* Drop any item whose owning request cancelled while this encoder pass ran; live unfinished
     * items stay ahead of newly queued items so one multi-pass request completes without starving. */
    items->erase(
        std::remove_if(items->begin(), items->end(),
                       [](const std::shared_ptr<mm::Item>& ip) {
                           return !ip || ip->cancelled.load(std::memory_order_acquire);
                       }),
        items->end());
    if (!items->empty())
        enc_want_.insert(enc_want_.begin(),
                         std::make_move_iterator(items->begin()),
                         std::make_move_iterator(items->end()));
    items->clear();
}

void Scheduler::encodes_done(int64_t items, int64_t patches, double wall_s) {
    std::lock_guard<std::mutex> pk(pub_mu_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enc_started_ns_) return;
        const int64_t elapsed_ns = std::max<int64_t>(0, (int64_t)rad_mono_ns() - enc_started_ns_);
        m_.encode_items += items;
        m_.encode_patches += patches;
        m_.encode_ns += elapsed_ns;
        enc_started_ns_ = 0;
        enc_active_ = 0;
        if (cfg_.prefill_interleave != 0 && has_decoding_locked()) {
            const double pass_s = wall_s >= 0.0 ? wall_s : (double)elapsed_ns * 1e-9;
            interleave_left_ = std::max(interleave_left_, interleave_steps_for(pass_s));
        }
    }
    publish_held();
}

/* ------------------------------------------------------------------ the step's head depth */
void Scheduler::draft_cycle() {
    if (!draft_.adaptive()) return;
    /* The rows the opening step will decode: every running sequence past its prompt. Those that
     * may speculate choose D through their estimates; the rest emit one token each, which still
     * counts in the step's yield and cost. A sequence still prefilling is neither. */
    draft_est_.clear();
    int n_rows = 0;
    for (int32_t slot : running_) {
        SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req || !s.running) continue;
        const Request& r = *s.req;
        if (r.n_computed < (int64_t)r.prompt.size() || r.n_computed + 1 < s.seq_len()) continue;
        ++n_rows;
        if (r.may_speculate) draft_est_.push_back(&s.adapt);
    }
    (void)draft_.plan_step(draft_est_.data(), (int)draft_est_.size(), n_rows);
}

/* ------------------------------------------------------------------ the next step */
void Scheduler::expect_draft(uint64_t id, int n) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return;
    SchedReq& s = *reqs_[(size_t)it->second];
    /* Under the adaptive window the rounds ran for the deepest sequence; this one verifies the
     * first of them up to its own window. That is the cap serial_begin used: nothing commits
     * between the two, and D is the cycle's (draft_cycle). */
    if (draft_.adaptive() && n > 0) {
        const int cap = draft_cap(s);
        if (n > cap) n = cap;
    }
    if (!tree_) n = std::min(n, verify_rows_ - 1);
    s.draft_next = n > 0 ? n : 0;
}

const RadBatch* Scheduler::step_next() {
    std::lock_guard<std::mutex> lk(mu_);
    if (next_open_) return nullptr;
    size_t h0 = 0, r0 = 0;
    if (pc_) pc_->step_holds(&h0, &r0);
    const RadBatch* b = step_next_locked();
    if (b) remember_next_holds(h0, r0);
    else
        for (const StepEntry& e : plan_.e)
            if (e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot])
                reqs_[(size_t)e.slot]->draft_next = 0;
    return b;
}

void Scheduler::set_eog(std::vector<int32_t> ids) {
    std::lock_guard<std::mutex> lk(mu_);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    eog_ = std::move(ids);
}

bool Scheduler::is_eog(int32_t id) const {
    return std::binary_search(eog_.begin(), eog_.end(), id);
}

static bool req_has_stop_token_id(const Request& r, int32_t id) {
    for (int32_t s : r.sp.stop_token_ids)
        if (s == id) return true;
    return false;
}

/* Whether the step just issued likely ends every request it carries: its token and accepted drafts
 * can reach each request's max_tokens, or its drafts hold an end-of-generation id (unless
 * ignore_eos) or a per-request stop token id (once min_tokens is met). A step issued ahead behind
 * it would verify nothing, yet the card would run its forward pass and drafter passes, and a
 * request arriving as the reply ends (a client's next turn) would wait behind them, about a decode
 * step of TTFT. A wrong guess costs one step built after the commit instead of before it. */
bool Scheduler::ends_every_request() const {
    for (const StepEntry& e : plan_.e) {
        if (!e.produces_token || e.slot < 0 || (size_t)e.slot >= reqs_.size()) return false;
        const SchedReq& s = *reqs_[(size_t)e.slot];
        if (!s.req || s.req->state != ReqState::Running) return false;
        const Request& r = *s.req;
        const int32_t n_drafts = e.draft ? std::min(e.n_spec, e.n_draft) : 0;
        if (r.max_tokens > 0 && (int64_t)r.output.size() + 1 + n_drafts >= r.max_tokens) continue;
        if (n_drafts == 0) return false;
        bool end = false;
        for (int32_t k = 0; k < n_drafts && !end; ++k) {
            if ((int64_t)r.output.size() + k < (int64_t)r.sp.min_tokens) continue;
            end = (!r.ignore_eos && is_eog(e.draft[k])) || req_has_stop_token_id(r, e.draft[k]);
        }
        if (!end) return false;
    }
    return !plan_.e.empty();
}

/* S-07: name the reason the next step is left to the one after the commit, so /stats can say
 * where the gap between the engine's steps and engine_steps_ahead_total goes. The first check that
 * refuses counts; the reasons are in SchedMetrics::ahead_refused_*. */
const RadBatch* Scheduler::refuse_ahead(AheadRefused why) {
    switch (why) {
        case AheadRefused::Waiting:   ++m_.ahead_refused_waiting;    break;
        case AheadRefused::Held:      ++m_.ahead_refused_held;       break;
        case AheadRefused::MidPrompt: ++m_.ahead_refused_mid_prompt; break;
        case AheadRefused::Grammar:   ++m_.ahead_refused_grammar;    break;
        case AheadRefused::SuffixHot: ++m_.ahead_refused_suffix_hot; break;
        case AheadRefused::EndsEvery: ++m_.ahead_refused_ends_every; break;
        case AheadRefused::Kv:        ++m_.ahead_refused_kv;         break;
    }
    return nullptr;
}

const RadBatch* Scheduler::step_next_locked() {
    if (!step_open_ || next_open_ || plan_.e.empty()) return nullptr;
    /* `conv_state_index` derives a cursor the commit advances by the accepted count; an ahead
     * plan built before the commit cannot know it (Radiance 2.12.0). No current plugin consumes
     * this derivation, so the hold costs nothing today. */
    if (builder_.derives_conv_state_index()) return nullptr;
    /* S-02: a group's next sub-step is planned from its frozen set, with no admission against it;
     * the step after the last sub-step is planned normally by step() after the commit. */
    if (group_.active) {
        if (group_.next >= group_.n_slices) return refuse_ahead(AheadRefused::MidPrompt);
        const int32_t lo = group_.lo;
        plan_next_.reset();
        plan_next_.spec_is_tree = tree_;
        plan_group_ahead();
        const RadBatch* gb = builder_.build(plan_next_, *kv_, step_);
        if (!gb) {
            for (const StepEntry& e : plan_next_.e)
                if (e.slot >= 0 && (size_t)e.slot < reqs_.size())
                    reqs_[(size_t)e.slot]->entry_next = -1;
            plan_next_.reset();
            --group_.next;
            group_.lo = lo;
            return refuse_ahead(AheadRefused::Kv);
        }
        for (size_t i = 0; i < plan_next_.e.size(); ++i)
            reqs_[(size_t)plan_next_.e[i].slot]->entry_next = (int32_t)i;
        next_open_ = true;
        return gb;
    }
    /* Before the loop below, which reserves the next step's KV. */
    if (ends_every_request()) return refuse_ahead(AheadRefused::EndsEvery);

    const bool hold_prefill = cfg_.prefill_interleave != 0 && interleave_left_ > 0;
    /* The experiments that split a chunk against a learned target read that target where the
     * chunk is planned; a step is left to them as before. */
    const bool prefill_ahead = !hold_prefill && !mixed_target_active_;
    /* The head of the queue, when the full step would admit it: fresh, its media encoded, a free
     * slot and card, and room in the context. A request still to be encoded is left to the
     * engine (a step issued ahead in front of it would keep the encoders idle), and one step()
     * would fail is failed there, not here. */
    bool admit_head = false;
    /* Radiance 2.12.0: a full decode batch issues ahead with requests waiting, admitting none, when
     * no waiter can enter the next step: every slot decodes, no runner can finish on this step's own
     * limits (which would free a slot), and no waiter outranks a runner (which would preempt or
     * reorder the next plan). The step after it is the next decode of the same sequences. */
    const auto full_decode_batch = [&]() -> bool {
        if (plan_.phase != RAD_PHASE_DECODE || plan_.e.empty() ||
            plan_.e.size() != running_.size() || (int64_t)plan_.e.size() < max_in_flight())
            return false;
        int32_t min_prio = INT32_MAX;
        for (const StepEntry& e : plan_.e) {
            if (e.slot < 0 || (size_t)e.slot >= reqs_.size()) return false;
            const SchedReq& s = *reqs_[(size_t)e.slot];
            if (!s.req || !s.running || s.req->state != ReqState::Running ||
                e.is_prefill || !e.req || !e.req->stop.empty()) return false;
            const Request& r = *s.req;
            if (r.priority < min_prio) min_prio = r.priority;
            if (r.max_tokens > 0 &&
                (int64_t)r.output.size() + 1 + e.n_spec >= r.max_tokens) return false;
            /* A decode row starts at seq_len() == n_computed + 1 and can emit a + 1 tokens,
             * reaching n_computed + 2 + n_spec. */
            if (ctx_limit_ > 0 && r.n_computed + 2 + e.n_spec >= ctx_limit_) return false;
        }
        for (int32_t slot : waiting_) {
            if (slot < 0 || (size_t)slot >= reqs_.size()) return false;
            const SchedReq& s = *reqs_[(size_t)slot];
            if (!s.req || s.req->state != ReqState::Waiting || s.req->priority > min_prio)
                return false;
        }
        return true;
    };
    if (!waiting_.empty() && !full_decode_batch()) {
        if (!prefill_ahead) return refuse_ahead(AheadRefused::Held);
        /* step() admits as many waiters as the budget and the slots take, so one behind the head
         * would make the step after the commit differ from this plan: it is left to that step. */
        if (waiting_.size() > 1) return refuse_ahead(AheadRefused::Waiting);
        SchedReq& w = *reqs_[(size_t)waiting_[0]];
        if (!w.req || w.req->state != ReqState::Waiting) return refuse_ahead(AheadRefused::Waiting);
        if (ctx_limit_ > 0 &&
            (w.seq_len() > ctx_limit_ || (!w.req->embed && w.seq_len() == ctx_limit_)))
            return refuse_ahead(AheadRefused::Kv);
        if ((int64_t)running_.size() >= cfg_.max_seqs || free_cards_.empty())
            return refuse_ahead(AheadRefused::Waiting);
        if (!w.req->media || media_ready(w)) admit_head = true;
        else return refuse_ahead(AheadRefused::Waiting);
    }
    /* After a pure-prefill step that held decoders out (uncovered KV streaming), return to step()
     * so held decoders resume immediately (Radiance 2.13.0). A chunk --prefill-interleave held
     * is planned ahead below, so its own refusal is not taken here. */
    if (held_decode_ > 0) return refuse_ahead(AheadRefused::Held);
    /* The hybrid (scheduler.h): a sequence whose lookup matches long on the text committed so far
     * verifies the lookup's proposal next, which only step() can plan, after the commit. A match
     * can also appear at the commit of the step in flight: its last tokens are a prefix of the
     * current draft plus the target's bonus token, so a new H-token match needs a repeated (H-1)
     * suffix after some accepted prefix. Hold back only in those cases. Off, this is never
     * entered and no step is held back from issuing ahead. */
    if (hybrid_on() && draft_.head_runs()) {
        for (const StepEntry& e : plan_.e) {
            if (e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
            SchedReq& s = *reqs_[(size_t)e.slot];
            if (!s.req || !s.req->may_speculate) continue;
            int32_t look[RAD_SCHED_MAX_SPEC];
            int match = 0;
            if (lookup_into(s, hybrid_depth(), look, &match, hybrid_match_) > 0 &&
                match >= hybrid_match_) {
                ++hybrid_unahead_;
                return nullptr;
            }
            if (!e.produces_token) continue;
            const int h = hybrid_match_ - 1;
            if (h < 1 || h > NgramIndex::kMaxN || tree_ ||
                e.n_spec > e.n_draft || !e.req) return nullptr;
            const TokenSeq hist = history_of(*e.req);
            auto& ix = s.guard_ix;
            if (ix.owner() != e.req->id) ix.reset(e.req->id);
            if (ix.may_repeat(hist, h, e.draft, e.n_spec)) return nullptr;
        }
    }

    plan_next_.reset();
    plan_next_.spec_is_tree = tree_;

    /* The row (at most one) that continues a prompt. A prefill chunk advances n_computed by
     * exactly its rows, so the host knows where the next chunk starts before the commit; a
     * second continuing chunk, or a hold, is left to the step built after the commit. */
    const StepEntry* continuing = nullptr;
    int32_t n_continuing = 0;
    for (const StepEntry& e : plan_.e) {
        if (!e.is_prefill || e.produces_token) continue;
        if (++n_continuing > 1) return refuse_ahead(AheadRefused::MidPrompt);
        continuing = &e;
    }
    /* The step after the commit sees each request advanced by the row it carries here: a chunk that
     * reaches the prompt's end leaves a decode row there, and counts as one for the shares below
     * and for whether another prompt still wants a chunk (step() plans that step from that view). */
    auto pf_after = [&](const SchedReq& sr) -> bool {
        const Request& rr = *sr.req;
        int64_t nc = rr.n_computed;
        if (sr.entry >= 0 && (size_t)sr.entry < plan_.e.size() &&
            plan_.e[(size_t)sr.entry].slot == sr.slot && plan_.e[(size_t)sr.entry].is_prefill)
            nc += plan_.e[(size_t)sr.entry].n_tokens;
        return nc < (int64_t)rr.prompt.size() || nc + 1 < sr.seq_len();
    };
    int32_t pf_slot = continuing ? continuing->slot : -1;
    const int64_t pf_adv = continuing ? (int64_t)continuing->n_tokens : 0;
    /* A chunk the hold left over goes into the step after the one that spends its last held step:
     * step() takes it there, with the budget and the queue it finds then, so it is as planable
     * ahead as a chunk this step's plan already carries. */
    if (pf_slot < 0 && held_prefill_ > 0 && interleave_left_ == 0) {
        for (int32_t slot : running_) {
            if (!pf_after(*reqs_[(size_t)slot])) continue;
            if (pf_slot >= 0) return refuse_ahead(AheadRefused::MidPrompt);
            pf_slot = slot;
        }
        if (pf_slot < 0) return refuse_ahead(AheadRefused::Held);   /* the hold outlived its prompt */
    }
    /* A chunk beside decode rows that would leave a streamed KV group's ring is step()'s to hold
     * apart (hold_decode there). */
    if (pf_slot >= 0 || admit_head) {
        int64_t pf_tok = admit_head ? reqs_[(size_t)waiting_[0]]->seq_len() : 0;
        if (pf_slot >= 0) {
            const SchedReq& p = *reqs_[(size_t)pf_slot];
            pf_tok = std::max(pf_tok, p.seq_len() - p.req->n_computed - pf_adv);
        }
        if (stream_uncovered_locked(pf_tok)) return refuse_ahead(AheadRefused::Held);
    }
    if (pf_slot >= 0) {
        if (!prefill_ahead) return refuse_ahead(AheadRefused::Held);
        /* One chunk and one admission: a second prompt that still wants a chunk shares that step's
         * budget with the first, so the whole step is left to step(). */
        for (int32_t slot : running_)
            if (slot != pf_slot && pf_after(*reqs_[(size_t)slot]))
                return refuse_ahead(AheadRefused::MidPrompt);
    }

    /* The rows of this step that produce a token, in the sequences' order -- which is the order
     * step() sorts the decode half into, and is not the plan's order: a last chunk sits in the
     * prefill half there and its sequence may still precede a decoder's. */
    for (int32_t slot : running_) {
        SchedReq& s = *reqs_[(size_t)slot];
        if (s.entry < 0 || (size_t)s.entry >= plan_.e.size()) continue;
        const StepEntry& e = plan_.e[(size_t)s.entry];
        if (!e.produces_token || e.slot != slot) continue;   /* a continuing chunk, planned below */
        if (!s.req || s.req->state != ReqState::Running || !s.running)
            return refuse_ahead(AheadRefused::Waiting);
        Request& r = *s.req;
        /* A grammar that cannot rewind decides at commit whether the next step may speculate; one
         * that can, or no grammar, keeps its answer. */
        if (!r.speculation_fixed) return refuse_ahead(AheadRefused::Grammar);
        /* Only pause issue-ahead on the single boundary step where an active `min_tokens` gate
         * transitions to inactive so the sampler stages the exact post-commit count without
         * disabling pipelining on every earlier or later decode step (upstream #865, rkcth). */
        if (r.sp.min_tokens > 0 && (int64_t)r.output.size() < (int64_t)r.sp.min_tokens &&
            (int64_t)r.output.size() + 1 + e.n_spec >= (int64_t)r.sp.min_tokens)
            return nullptr;
        /* Brilliance (abi/rad_reasoning_rows.h): until the reasoning phase has ended, the next
         * step's reasoning mask depends on the accepted tokens. The host must commit the previous
         * step before it stages that step. Only for a program that reads the mask. */
        if (builder_.reasoning_rows_on() && r.sp.reasoning.known() && r.reasoning_end < 0)
            return nullptr;
        /* --draft-suffix: a sequence whose history ended in a recurring pattern at the last commit
         * is likely to continue it; its next step is built after the commit, where the lookup can
         * read the committed end (a step issued ahead is made on the card from the head's drafts). */
        if (cfg_.draft_suffix && s.suffix_hot) return refuse_ahead(AheadRefused::SuffixHot);
        /* A prefill-only request generates nothing, and a decode row ahead of its last chunk would
         * move the recurrent state its parcel is about to be given. */
        if (r.parcel_out) return nullptr;
        /* A SCORED row (Request::token_scores, a /v1/systemone question) that the step in flight
         * brings to max_tokens gets no step issued ahead: it would run a whole forward pass for a
         * request that finishes at the commit, and max_tokens=1 pays a decode step after its
         * prefill. Scored rows only -- every other decode keeps the step of overlap it had. */
        if (r.token_scores && r.max_tokens > 0 &&
            (int64_t)r.output.size() + 1 >= r.max_tokens)
            return refuse_ahead(AheadRefused::EndsEvery);

        /* The furthest context the row can reach: every position this step verifies committed,
         * counted from the last commit rather than this step's own bound (which would add a
         * window of slack per step issued ahead). The card knows the real position; this sizes
         * the pool, the block tables and every host-side ceiling. */
        const int64_t ctx_up = r.n_computed + e.n_tokens;
        const int32_t d      = s.draft_next;
        const int64_t want   = 1 + d;
        if (ctx_limit_ > 0 && ctx_up + want > ctx_limit_)
            return refuse_ahead(AheadRefused::Kv);
        if (kv_->ensure_from(r.id, ctx_up + want, r.n_computed) < 0)
            return refuse_ahead(AheadRefused::Kv);

        StepEntry n;
        n.req            = &r;
        n.seq            = r.id;
        n.slot           = e.slot;
        n.card           = e.card;
        n.n_tokens       = (int32_t)want;
        n.ctx_len        = (int32_t)ctx_up;
        n.n_spec         = d;
        n.n_accepted     = 1;          /* the card's: StepSlot::n_acc */
        n.conv_cursor    = s.conv_cursor;
        n.draft          = s.draft;    /* published before this step commits (set_draft) */
        /* And the tree drafter's parents, which the card verifies by (ADV_BTAKE took them). */
        n.draft_parent   = tree_ ? s.draft_par : nullptr;
        n.n_draft        = d;
        n.is_prefill     = false;
        n.produces_token = true;
        n.dev            = true;
        plan_next_.e.push_back(n);
        plan_next_.n_tok += want;
        if (d > plan_next_.n_spec) plan_next_.n_spec = d;
    }
    /* A step with no decode row beside its prefill row is not a mixed step. */
    if (plan_next_.e.empty()) { plan_next_.reset(); return refuse_ahead(AheadRefused::MidPrompt); }
    const size_t n_dec = plan_next_.e.size();

    const int64_t budget0 = cfg_.prefill_span > 1 ? geo_.shared_tok : cfg_.max_tok;
    const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
    const bool share_step = cfg_.busy_prefill_chunk != 0;
    const int64_t share_tok = std::max<int64_t>(Q, budget0 / 8 / Q * Q);
    const int64_t dec_row_tok =
        1 + std::max<int64_t>(std::max<int64_t>((int64_t)draft_.next_depth(),
                                                (int64_t)draft_.step_window()),
                              cfg_.draft_suffix ? (int64_t)cfg_.draft_suffix_max : 0);
    const bool admit_possible = !waiting_.empty() && !free_cards_.empty() &&
                                (int64_t)running_.size() < cfg_.max_seqs;
    auto planned_tok = [&](int32_t slot) -> int64_t {
        for (const StepEntry& pe : plan_next_.e)
            if (pe.slot == slot) return (int64_t)pe.n_tokens;
        return 0;
    };

    /* ------------------------------------------------------------- the next chunk */
    /* The step that follows this one spends its budget on the same running set in the same
     * priority order. Walk that order to the chunk: what comes before it has its row in
     * plan_next_ already (it sampled a token, or was a last chunk) and takes its budget; what
     * comes after it is what busy_cap holds the chunk back for. */
    if (pf_slot >= 0) {
        int64_t budget_at_pf = budget0, behind_dec = 0, behind_pf = 0;
        if (share_step) {
            for (int32_t slot : running_) {
                if (pf_after(*reqs_[(size_t)slot])) ++behind_pf;
                else behind_dec += dec_row_tok;
            }
        }
        for (int32_t slot : running_) {
            if (slot == pf_slot) break;   /* step() takes the row's own share before planning it */
            budget_at_pf -= planned_tok(slot);
            if (share_step) {
                if (pf_after(*reqs_[(size_t)slot])) --behind_pf;
                else behind_dec -= dec_row_tok;
            }
        }

        SchedReq& ps = *reqs_[(size_t)pf_slot];
        const Request& pr = *ps.req;
        const int64_t start  = pr.n_computed + pf_adv;
        const int64_t target = ps.seq_len();
        const int64_t shares = share_step ? behind_pf + (admit_possible ? 1 : 0) : 0;
        const int64_t reserve = share_step ? behind_dec + share_tok * shares : 0;
        const int64_t cap = busy_cap(start, target, budget_at_pf, reserve,
                                     !plan_next_.e.empty(), shares == 0, 0, behind_dec);
        const int64_t end = chunk_end(pr, target);
        int64_t ckpt = -1;
        int64_t want = plan_chunk(start, end, cap, &ckpt, pr.checkpoint_at, &pr);
        if (want <= 0 && cap < budget_at_pf && prog_ && prog_->encoder.bidirectional)
            want = plan_chunk(start, end, budget_at_pf, &ckpt, pr.checkpoint_at, &pr);
        /* The step that follows this one would run the chunk alone if the chunk spent the budget
         * the decode rows behind it need: that is not the mixed step this issues ahead. */
        if (want <= 0 || plan_next_.n_tok + want > budget0) {
            plan_next_.reset();
            return refuse_ahead(AheadRefused::MidPrompt);
        }
        /* A chunk the shares held back is planned after the commit, where the budget they did not
         * use goes back to it (step()'s reclaim): issuing it ahead would pin the shorter chunk. */
        if (want < plan_chunk(start, end, budget_at_pf, nullptr, pr.checkpoint_at, &pr)) {
            plan_next_.reset();
            return refuse_ahead(AheadRefused::Held);
        }
        /* No preemption from here: a request in flight holds its blocks until this step commits,
         * so a shortfall is the step after the commit's to fix. */
        if (kv_->ensure_from(pr.id, start + want, pr.n_computed) < 0) {
            plan_next_.reset();
            return refuse_ahead(AheadRefused::Kv);
        }
        /* A snapshot the store dropped since the hit was taken: step() gives the hit back and
         * prefills again, which only the step after the commit can do. */
        if (ps.ckpt_src >= 0 && !kv_->checkpoint_held(ps.ckpt_src)) {
            plan_next_.reset();
            return refuse_ahead(AheadRefused::Kv);
        }
        StepEntry n;
        n.req            = &pr;
        n.seq            = pr.id;
        n.slot           = pf_slot;
        n.card           = ps.card;
        n.n_tokens       = (int32_t)want;
        n.ctx_len        = (int32_t)start;
        n.n_spec         = 0;
        n.n_accepted     = 1;          /* one-based; a prefill rolls nothing back */
        n.conv_cursor    = ps.conv_cursor;
        n.draft          = ps.draft;
        n.n_draft        = 0;
        n.is_prefill     = true;
        n.produces_token = (start + want >= target);
        n.ckpt_restore   = ps.ckpt_src;   /* consumed once by this step's chunk */
        if (ckpt > 0) reserve_ckpt(n, pr, ckpt, (int32_t)(ckpt - start - 1));
        /* step() plans the decode rows before the prompt chunks, so this row follows the decode
         * rows planned above (an admission, which the full step also places last, follows it). */
        plan_next_.e.push_back(n);
        plan_next_.n_tok += want;
    }

    /* Only the prefill entries can reserve saves. Undo those reservations without touching
     * the open step's saves or the running sequences' live KV. */
    const auto abort_saves = [&]() {
        for (size_t i = n_dec; i < plan_next_.e.size(); ++i) {
            const StepEntry& e = plan_next_.e[i];
            if (e.ckpt_slot < 0 || e.ckpt_tok < 0) continue;
            const int64_t pos = (int64_t)e.ctx_len + e.ckpt_tok + 1;
            (void)take_ckpt_skip(e.seq, pos);
            pc_->abort_checkpoint(*e.req, pos);
            --m_.checkpoints_written;
        }
    };

    /* ----------------------------------------------------------------- an admission */
    /* The step after this one admits with what the running rows leave it: the same budget and
     * the same queue the full step would find. */
    int32_t admit_slot = -1;
    if (admit_head) {
        const int32_t slot = waiting_[0];
        SchedReq& s = *reqs_[(size_t)slot];
        const int64_t room = budget0 - plan_next_.n_tok;
        const int64_t areserve =
            share_step && !s.req->embed && waiting_.size() > 1 &&
            (int64_t)plan_next_.e.size() + 1 < cfg_.max_seqs && free_cards_.size() > 1
                ? share_tok : 0;
        admit_full_ = 0;
        admit_next_step_ = false;
        admission_failure_ = AdmissionFailure::None;
        admission_reclaim_pending_ = false;
        const int as = room > 0 ? admit_one(s, room, areserve, 0) : RAD_E_FULL;
        /* A wait is a refusal too (the prefill room gate, a recompute with no room): step() leaves
         * the waiter in the queue for the next attempt, so this step is not issued ahead with it,
         * and nothing of the attempt is undone -- a hit it took is kept, as step() keeps it. */
        if (as != RAD_OK) {
            abort_saves();
            plan_next_.reset();
            return refuse_ahead(AheadRefused::Waiting);
        }

        Request& r = *s.req;
        StepEntry n;
        n.req            = &r;
        n.seq            = r.id;
        n.slot           = slot;
        n.card           = s.card;
        n.n_tokens       = s.sched_tokens;
        n.ctx_len        = (int32_t)r.n_computed;
        n.n_spec         = 0;
        n.n_accepted     = 1;
        n.conv_cursor    = s.conv_cursor;
        n.draft          = s.draft;
        n.n_draft        = 0;
        n.is_prefill     = true;
        n.produces_token = (r.n_computed + s.sched_tokens >= s.seq_len());
        n.ckpt_restore   = s.ckpt_src;
        if (s.pending_ckpt > 0)
            reserve_ckpt(n, r, s.pending_ckpt, (int32_t)(s.pending_ckpt - r.n_computed - 1));
        plan_next_.e.push_back(n);
        plan_next_.n_tok += s.sched_tokens;
        admit_slot = slot;
    }

    plan_next_.phase        = plan_next_.e.size() > n_dec ? RAD_PHASE_MIXED : RAD_PHASE_DECODE;
    plan_next_.n_seq_decode = (int64_t)n_dec;
    plan_next_.n_tok_decode = 0;
    for (size_t i = 0; i < n_dec; ++i) plan_next_.n_tok_decode += plan_next_.e[i].n_tokens;
    {
        int64_t k = 0;
        int32_t row = 0;
        for (StepEntry& e : plan_next_.e) {
            e.dev_tok = (int32_t)(k + e.n_tokens - 1 - e.n_spec);
            e.dev_out = e.produces_token ? row : -1;
            e.dev_aux = e.n_spec;
            if (e.produces_token) row += 1 + e.n_spec;
            k += e.n_tokens;
        }
    }
    const RadBatch* b = builder_.build(plan_next_, *kv_, step_);
    if (!b) {
        abort_saves();
        if (admit_slot >= 0) {
            /* Even a cold admission owns blocks and a card by now. Retry from the queue
             * with a fresh lookup, leaving the current step's requests in place. */
            SchedReq& s = *reqs_[(size_t)admit_slot];
            undo_hit(s);
            drop_card(s);
            s.sched_tokens = 0;
            s.pending_ckpt = -1;
        }
        plan_next_.reset();
        return nullptr;
    }
    /* Publish only after staging, so a refusal consumes no continuing chunk's restore. */
    if (admit_slot >= 0) {
        publish_admission(*reqs_[(size_t)admit_slot]);
        queue_insert(running_, admit_slot);
        queue_erase(waiting_, admit_slot);
    }
    for (size_t i = 0; i < plan_next_.e.size(); ++i) {
        const StepEntry& e = plan_next_.e[i];
        SchedReq& s = *reqs_[(size_t)e.slot];
        s.entry_next = (int32_t)i;
        if (!e.is_prefill) continue;
        s.ckpt_src = -1;
        s.n_draft = 0;
        s.req->n_draft = 0;
        s.req->draft = nullptr;
        s.req->draft_parent = nullptr;
    }
    next_open_ = true;
    return b;
}

void Scheduler::promote_next() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!next_open_) return;
    /* The other place a cycle opens: the step issued ahead becomes current without step(). Its
     * proposals were counted under the last cycle's D; the next ones are drafted under this one. */
    draft_cycle();
    std::swap(plan_, plan_next_);
    plan_next_.reset();
    step_prefill_tok_ = 0;
    step_decode_tok_  = 0;
    const bool split = next_split_;  // PP2XTP2: hugypufy
    keep_handed_ = keep_reserved_ = 0;
    next_split_      = false;
    cur_group_       = next_group_;
    held_decode_     = 0;   /* a step issued ahead holds none */
    for (size_t i = 0; i < plan_.e.size(); ++i) {
        SchedReq& s = *reqs_[(size_t)plan_.e[i].slot];
        s.entry      = (int32_t)i;
        s.entry_next = -1;
        s.draft_next = 0;
        s.sched_tokens = plan_.e[i].n_tokens;
        if (s.req) {
            s.req->n_draft = plan_.e[i].n_spec;
            /* A split sibling may carry prefill rows (step() leaves a prefill entry's window
             * empty); step_next's rows all verify. */
            s.req->draft = !split || plan_.e[i].n_spec ? s.draft : nullptr;  // PP2XTP2: hugypufy
            s.req->draft_parent = tree_ && plan_.e[i].n_spec ? s.draft_par : nullptr;
        }
    }
    if (split) {
        /* The batch split (pipeline prototype, Scheduler::set_split): a sibling is shaped like any
         * step() planned it (a prefill chunk, a mixed step), and --prefill-interleave's bookkeeping
         * of the step that opens here is kept as step_impl keeps it for a step that opens at its
         * planning: armed over its group's decoders when it leaves a prompt to prefill, spent by
         * one otherwise. Sized now, from the step times measured up to the step before this one. */
        if (plan_.phase == RAD_PHASE_PREFILL)      ++m_.steps_prefill;
        else if (plan_.phase == RAD_PHASE_MIXED)   ++m_.steps_mixed;
        else                                       ++m_.steps_decode;
        held_prefill_ = plan_.held_n;
        if (cfg_.prefill_interleave != 0) {
            bool any_pf = false;
            const bool continues = interleave_continues(plan_, &any_pf);
            if (any_pf) interleave_left_ = plan_.decoding && continues ? interleave_steps() : 0;
            else if (interleave_left_ > 0) --interleave_left_;
            if (held_prefill_ > 0) ++m_.steps_held;
        }
    } else {
        /* The step was planned by step_next_locked, so its shape and its effect on the next hold are
         * counted here the way step() counts them when it plans the step itself. */
        switch (plan_.phase) {
            case RAD_PHASE_PREFILL: ++m_.steps_prefill; break;
            case RAD_PHASE_MIXED:   ++m_.steps_mixed;   break;
            default:                ++m_.steps_decode;  break;
        }
        if (cfg_.prefill_interleave != 0) {
            if (plan_.phase == RAD_PHASE_DECODE) {
                /* A step issued ahead during a hold is one of its decode-only steps. */
                if (interleave_left_ > 0) {
                    --interleave_left_;
                    if (held_prefill_ > 0) ++m_.steps_held;
                }
            } else {
                held_prefill_ = 0;   /* the chunk this step carries is not one the hold left over */
                bool continues = false;
                int64_t n_dec = 0;
                for (const StepEntry& e : plan_.e) {
                    if (e.is_prefill) { if (!e.produces_token) continues = true; }
                    else ++n_dec;
                }
                interleave_left_ = n_dec && continues ? interleave_steps() : 0;
            }
        }
    }
    ++m_.steps_ahead;
    for (const StepEntry& e : plan_.e)
        if (!e.is_prefill && e.n_spec == 0) ++m_.decode_rows_unspeculated;
    step_start_ = std::chrono::steady_clock::now();
    ++step_;
    step_open_ = true;
    next_open_ = false;
    next_group_ = -1;  // PP2XTP2: hugypufy
    open_start_ns_.store(step_start_.time_since_epoch().count(), std::memory_order_relaxed);
    open_phase_.store(plan_.phase, std::memory_order_release);
}

/* ------------------------------------------------------------------ commit */
/* commit's token pushes: the sink takes the wake it owes the stream, and commit issues it from
 * flush_wakes, which WakeFlush runs once it has released mu_ (item S-08). */
bool Scheduler::push_deferred(void* sink, int32_t token, const TokenLogprobs* lp, int64_t now) {
    bool owed = false;
    const bool ok = server::sink_push_deferred(sink, token, lp, now, &owed);
    if (owed) wake_sinks_.push_back(sink);
    return ok;
}

void Scheduler::push_progress(void* sink, int32_t processed, int32_t total, int32_t cached) {
    bool owed = false;
    server::sink_prompt_progress_deferred(sink, processed, total, cached, &owed);
    if (owed) wake_sinks_.push_back(sink);
}

void Scheduler::flush_wakes() {
    for (void* sink : wake_sinks_) server::sink_wake(sink);
    wake_sinks_.clear();
}

/* Under the existing commit lock, before acceptance moves the per-sequence stop. */
Scheduler::DraftTrace::Reply* Scheduler::trace_begin(const SchedReq& s, const StepEntry& e) const noexcept {
    for (auto& reply : draft_trace_->replies) {
        if (reply.arrival != s.arrival || !reply.arrival) continue;
        if (reply.count >= DraftTrace::kSteps) {
            reply.partial = reply.overflow = true;
            return nullptr;
        }
        const Request& r = *s.req;
        auto& row = reply.steps[reply.count];
        row.offset = (int)r.output.size();
        row.context = r.n_computed;  /* e.ctx_len is only a ceiling when issued ahead */
        row.matched = s.hit_attn;
        row.cached = r.n_cached;
        row.restore = e.ckpt_restore >= 0;
        row.prefill_rows = e.is_prefill ? e.n_tokens : 0;
        row.verify_rows = e.is_prefill ? 0 : e.n_tokens;
        row.batch_rows = plan_.n_tok;
        row.proposed = e.n_spec;
        row.source = !e.n_spec ? DraftTrace::NoDraft : e.suffix ? DraftTrace::Suffix :
                     e.ngram ? DraftTrace::Lookup : DraftTrace::Head;
        row.ahead = e.dev;
        row.cycle_depth = draft_.adaptive() ? draft_.step_depth() : draft_.next_depth();
        row.cycle_cap = draft_.adaptive() ? draft_.window_of(s.adapt) : draft_.next_depth();
        /* step_next sizes a device row during this request's preceding step. By commit,
         * promote_next has already chosen the depth for a new cycle. */
        const auto& sizing = e.dev && reply.count ? reply.steps[reply.count - 1] : row;
        row.depth = sizing.cycle_depth;
        row.cap = sizing.cycle_cap;
        return &reply;
    }
    return nullptr;
}

/* This may run while the card still runs the drafter's passes behind the step (Engine::StepOut::
 * early). It therefore issues no device work and allocates nothing: what it releases (KV blocks,
 * StepSlot cards, prefix-cache publications) may still be read by those passes, and is reused only
 * by work the engine issues after waiting for step_end_. */
int Scheduler::commit(StepResult& res) {
    /* The wakes its pushes owe go out once mu_ is gone: a stream woken while the step lock is
     * still held would only bounce off that lock on its own core (item S-08). */
    WakeFlush wakes(*this);
    std::lock_guard<std::mutex> lk(mu_);
    if (!step_open_) return RAD_E_STATE;
    /* The step's tokens are pushed at one time (Sink::push). */
    const int64_t pushed_ns = server::sink_now_ns();
    /* StepResult's counts describe this step only. */
    step_finished_ = 0;
    last_prefill_ids_.clear();
    if (res.n_seq != (int)plan_.e.size()) {
        RAD_ERR("commit of %d sequences against a step of %d", res.n_seq, (int)plan_.e.size());
        return RAD_E_INVAL;
    }
    step_open_ = false;

    /* What the serial bind reads after commit, copied here while the Requests are still held:
     * reap() may release a finished one before finish_serial_drafter runs. */
    committed_.clear();

    const int32_t W = conv_window();
    /* S-02: a sub-step of a chunk group commits only its decode rows; the chunk's own commit
     * waits for the last sub-step (`slice_more`), and the group ends with it. */
    const bool slice_step = plan_.slice_m > 0;
    const bool slice_more = slice_step && !plan_.slice_last;

    /* A mixed step leaves decode rows the same replay factors as a decode step (recurrent path
     * over [0, n_seq_decode), chunked over the rest), so their scratch is not invalidated; the
     * next verify needs it for rollback. This relies on step() sorting decode rows first: one
     * sorted into the prefill half would take the chunked path and leave stale factors. */
    for (int i = 0; i < res.n_seq; ++i) {
        const StepEntry& e = plan_.e[(size_t)i];
        SchedReq& s = *reqs_[(size_t)e.slot];
        Request& r = *s.req;
        if (r.state != ReqState::Running) {
            /* Cancelled between step and commit; its blocks were held until the device finished
             * with them. If the server also reaped it, the sweep at the end of this function
             * returns the slot once every entry is retired. */
            s.entry = -1;
            /* A mark for this step's checkpoint is retired with the entry, not counted: nothing
             * was committed to suppress. Retire any uncommitted reservation so its slot is freed. */
            if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0) {
                const int64_t cpos = (int64_t)e.ctx_len + e.ckpt_tok + 1;
                (void)take_ckpt_skip(e.seq, cpos);
                if (pc_) pc_->abort_checkpoint(r, cpos);
            }
            /* Unless the drafter's snapshot still names it, the next step carries it, or an
             * async P2P export is still reading its KV blocks: the sweep below, or that step's
             * commit / finish_export, releases it once nothing does. */
            if (s.pending_free && !block_holds(r.id) && !(next_open_ && s.entry_next >= 0) &&
                !s.export_busy() && !(slice_more && group_.holds(s.slot))) {
                free_kv(s);
                s.pending_free = false;
                --n_deferred_;
            }
            committed_.push_back({e.seq, (uint64_t)r.output.size(), false});
            continue;
        }

        /* `ignore_eos` drops the token's termination and nothing else: max_tokens, stop_token_ids
         * and the stop strings below still end the request. See Request::ignore_eos. */
        const int64_t out_before = (int64_t)r.output.size();
        auto* trace = draft_trace_ && !(e.is_prefill && slice_more) ? trace_begin(s, e) : nullptr;
        bool eos = res.eos && res.eos[i] && !r.ignore_eos;
        bool stop_tok_hit = false;

        bool overflowed = false;
        /* A token whose requested logprobs could not be computed (TokenLogprobs::token -1) fails
         * the request with the reason; that token and everything after it is not sent. */
        bool lp_failed = false;

        /* The snapshot the engine just took is now readable. Marked here, not at reservation
         * (which happens at planning), so a lookup in between cannot adopt a slot still holding
         * the previous tenant's state. A later restore is enqueued on the same stream behind this
         * save, so issuing the copy is enough. Brilliance (S-02): a sliced chunk stages its
         * checkpoint on the last sub-step only, so nothing is published before the chunk's state
         * is whole. */
        if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0 && pc_ && !(e.is_prefill && slice_more)) {
            const int64_t cpos = (int64_t)e.ctx_len + e.ckpt_tok + 1;
            /* Counted here, when a commit is actually suppressed; retire any uncommitted slot. */
            if (take_ckpt_skip(r.id, cpos)) {
                ++m_.draft_window_stale_ckpts;
                pc_->abort_checkpoint(r, cpos);
            } else {
                pc_->commit_checkpoint(r, cpos);
            }
        }

        if (e.is_prefill) {
            /* S-02: the chunk's rows and everything that follows from them (KV trim, sink
             * progress, the prompt's stats, the prefix publish, the suffix index, the token)
             * commit once, on the group's last sub-step. Before it the sub-step has only run this
             * chunk's rows through its layers. */
            if (!slice_more) {
                /* The checkpoint was committed above (the sliced chunk's on its last sub-step). */
                r.n_computed += e.n_tokens;
                /* The chunk is committed: a window group returns its blocks below the window now,
                 * not at this sequence's next ensure(), which may be steps away. */
                kv_->trim_window(r.id, r.n_computed);
                step_prefill_tok_ += e.n_tokens;
                push_progress(r.sink, r.n_computed, (int32_t)r.prompt.size(), r.n_cached);
                /* Once, when the prompt is fully placed: the usage block's admission accounting.
                 * `n_cached` is what the prefix cache supplied. */
                if (r.n_computed >= (int64_t)r.prompt.size()) {
                    server::sink_prompt_stats(r.sink, (int32_t)r.prompt.size(), r.n_cached);
                    /* From here a decode step reads the ring, and the engine checks the resolve's
                     * overflow. */
                    last_prefill_ids_.push_back(r.id);
                }
                if (e.produces_token && res.token && r.embed) {
                    /* The answer is the pooled vector the engine already put in the sink; there is
                     * no token to emit, and `eos` ends the request below. */
                    if (!s.first_tok_us) s.first_tok_us = mono_us();
                } else if (e.produces_token && r.parcel_out) {
                    /* A prefill-only request: what the step sampled is not its to emit. The engine
                     * that generates computes the prompt's last tokens itself and samples there. */
                } else if (e.produces_token && res.token) {
                    if (!s.first_tok_us) s.first_tok_us = mono_us();
                    const int64_t pos_idx = (int64_t)r.output.size();
                    if (builder_.reasoning_rows_on()) r.note_reasoning(res.token[i]);   /* Brilliance */
                    r.output.push_back(res.token[i]);
                    if (pos_idx >= (int64_t)r.sp.min_tokens && req_has_stop_token_id(r, res.token[i]))
                        stop_tok_hit = true;
                    const TokenLogprobs* lp =
                        res.lp && res.first_row[i] >= 0 && r.sp.n_probs >= 0
                            ? &res.lp[res.first_row[i]] : nullptr;
                    if (lp && lp->token < 0) lp_failed = true;
                    else overflowed = !push_deferred(r.sink, res.token[i], lp, pushed_ns);
                    /* The conv window absorbed this chunk; the cursor advances one committed
                     * position, as in decode. */
                    s.conv_cursor = (int32_t)((s.conv_cursor + 1) % (W ? W : 1));
                }
                /* --draft-suffix: index this chunk now, behind the token it just pushed, so the first
                 * decode does not index the whole prompt at once (suffix.h, S-06). */
                if (cfg_.draft_suffix && r.may_speculate) suffix_index(s, r);
            }
        } else {
            int32_t a = res.n_accepted ? res.n_accepted[i] : 0;
            if (a < 0) a = 0;
            if (a > e.n_spec) a = e.n_spec;
            /* A row issued ahead was staged at the furthest reachable context; it really
             * continued from the committed end. */
            const int64_t ctx0 = e.dev ? r.n_computed : (int64_t)e.ctx_len;

            /* Paged KV rolls back: blocks past the accepted position are freed, since KV written
             * for rejected tokens would be attended to later.
             *
             * Linear state does not. The recurrent state and conv window already absorbed the
             * rejected tokens; libr4d's conv update treats the state cache as a rolling window of
             * width-1 + num_spec entries and reads at the slot the last accepted token left, so a
             * rejection changes the read offset instead of recomputing (spec §10). */
            int64_t valid = ctx0 + 1 + a;
            /* Not while a step issued ahead writes past `valid`; that step's commit rolls back to
             * the end it reaches. Always call rollback() when not pipelined (even if a == e.n_spec)
             * so lookahead or deferred pipelined blocks are reclaimed (KVManager::rollback fast-
             * returns RAD_OK when valid >= s->n_tokens). */
            if (!(next_open_ && s.entry_next >= 0) && !kv_->has_runtime_window(r.id)) {
                int st = kv_->rollback(r.id, valid);
                if (st < 0) RAD_WARN("kv rollback for request %llu: %s",
                                     (unsigned long long)r.id, rad_strerror(st));
            }
            s.conv_cursor = (int32_t)((s.conv_cursor + 1 + a) % (W ? W : 1));
            r.n_accepted = a;

            /* Accepted drafts first, then the verified token: the sink is a stream, so order here
             * is order in the client's text.
             *
             * The budget is checked per token, because a verify step emits 1 + a at once.
             * Trimming `output` afterwards would leave the overshoot already streamed, so the
             * same prompt at the same max_tokens would come back longer with speculation. */
            int64_t room = r.max_tokens > 0
                         ? r.max_tokens - (int64_t)r.output.size() : (int64_t)1 << 62;
            /* The context bounds it whatever max_tokens says, including no limit. */
            if (ctx_limit_ > 0 && ctx_limit_ - s.seq_len() < room) room = ctx_limit_ - s.seq_len();
            /* `j` is the token's place in the step's emission: its logprobs row is the entry's
             * j-th, when the request asked for them. */
            auto emit = [&](int32_t t, int32_t j) {
                if (room <= 0 || stop_tok_hit) return;
                if (t < 0) { lp_failed = true; return; }
                --room;
                if (!s.first_tok_us) s.first_tok_us = mono_us();
                const int64_t pos_idx = (int64_t)r.output.size();
                if (builder_.reasoning_rows_on()) r.note_reasoning(t);   /* Brilliance */
                r.output.push_back(t);
                if (pos_idx >= (int64_t)r.sp.min_tokens && req_has_stop_token_id(r, t))
                    stop_tok_hit = true;
                const TokenLogprobs* lp =
                    res.lp && res.first_row[i] >= 0 && r.sp.n_probs >= 0
                        ? &res.lp[res.first_row[i] + j] : nullptr;
                if (lp_failed || (lp && lp->token < 0)) { lp_failed = true; return; }
                if (!push_deferred(r.sink, t, lp, pushed_ns)) overflowed = true;
            };
            /* On a tree step the accepted drafts are the path's nodes, in path order. */
            const int32_t* path = res.path ? res.path + (size_t)i * RAD_SCHED_MAX_SPEC : nullptr;
            for (int32_t j = 0; j < a; ++j) {
                const int32_t d = path ? path[j] - 1 : j;
                emit(d >= 0 && d < e.n_spec ? s.draft[d] : s.draft[j], j);
            }
            /* An end token past the budget never reached the client: that reply was cut. */
            if (room <= 0) eos = false;
            if (res.token) emit(res.token[i], a);
            /* When max_tokens / ctx_limit_ truncates a speculative verify step (a > room), clamp
             * n_computed to the actually stored tokens so close_request()->publish_prefix() does
             * not pass n_tokens > tokens.size() to PrefixCache::insert(). */
            r.n_computed = std::min(valid, (int64_t)(r.prompt.size() + r.output.size()));
            /* The gate's pending proposal against what this step emitted (lookup.h). */
            if (lookup_gate_on_ && s.look.started) {
                TokenSeq ts;
                ts.a = r.prompt.data();
                ts.na = (int64_t)r.prompt.size();
                ts.b = r.output.data();
                ts.nb = (int64_t)r.output.size();
                lookup_.advance(s.look, ts);
            }
            step_decode_tok_ += 1 + a;

            if (e.n_spec > 0) {
                /* This request's own, for the live request table (requests_locked). */
                ++s.spec_steps;
                s.spec_tokens += (uint64_t)e.n_spec;
                s.spec_accepted += (uint64_t)a;
                draft_.observe(e.n_spec, a);
                /* And this sequence's own estimate under the adaptive window, only when the head
                 * drafted: a prompt-lookup proposal is accepted on different text by a different
                 * rule. A move takes effect at the next draft; this step's drafter already ran. */
                if (draft_.adaptive() && (!e.ngram || lookup_adapt_)) {
                    const int was = s.adapt.depth;
                    const int now = draft_.adapt_observe(s.adapt, e.n_spec, a);
                    if (now != was && was > 0 && (int)log_level() >= (int)Log::Debug) {
                        char est[8 * RAD_SCHED_MAX_SPEC];
                        int o = 0;
                        for (int j = 0; j < draft_.next_depth() && o < (int)sizeof est - 8; ++j)
                            o += std::snprintf(est + o, sizeof est - (size_t)o, "%s%.2f",
                                               j ? " " : "", (double)s.adapt.a[j]);
                        est[o] = 0;
                        RAD_DEBUG("draft window: request %llu stops at %d, was %d (expected "
                                  "tokens a verify %.3f -> %.3f; acceptance by position %s)",
                                  (unsigned long long)r.id, now, was, draft_.yield(s.adapt, was),
                                  draft_.yield(s.adapt, now), est);
                    }
                }
                if (e.suffix) {
                    ++m_.suffix_steps;
                    m_.suffix_rows += e.n_spec;
                    m_.suffix_accepted += a;
                }
                /* --draft-min-accept: the block drafter's steps only; a prompt-lookup or suffix
                 * proposal is accepted on different text by a different rule. */
                if (cfg_.draft_min_accept > 0 && !e.ngram && !e.suffix) {
                    const double obs = 1.0 + (double)a;
                    /* A probe is the one block block_begin proposed while stopped; a verify that was
                     * already in flight when the sequence stopped is an ordinary sample. */
                    const bool probe = s.spec_off && s.probing;
                    const double al = probe ? kAccProbeAlpha : kAccAlpha;
                    s.acc_ewma = s.acc_n == 0 ? obs : s.acc_ewma + al * (obs - s.acc_ewma);
                    ++s.acc_n;
                    s.probing = false;
                    const bool was_off = s.spec_off;
                    if (!s.spec_off && s.acc_n >= kAccWarm && s.acc_ewma < cfg_.draft_min_accept) {
                        s.spec_off = true;
                        s.probe_gap = kAccProbeFirst;
                        s.probe_at = (int64_t)r.output.size() + s.probe_gap;
                    } else if (s.spec_off && s.acc_ewma >= cfg_.draft_min_accept + kAccBand) {
                        s.spec_off = false;
                        s.probe_gap = kAccProbeFirst;
                    } else if (probe) {       /* a failed probe: wait twice as long, up to the cap */
                        s.probe_gap = std::min<int64_t>(2 * s.probe_gap, kAccProbeMax);
                        s.probe_at = (int64_t)r.output.size() + s.probe_gap;
                    }
                    if (s.spec_off != was_off) {
                        ++acc_flips_;
                        if (acc_flips_ <= 8 || (acc_flips_ & 63) == 0)
                            RAD_INFO("--draft-min-accept %.2f: request %llu drafting %s (%.2f tokens "
                                     "a verify; %lld transition(s) so far)", cfg_.draft_min_accept,
                                     (unsigned long long)r.id, s.spec_off ? "off" : "on again",
                                     s.acc_ewma, (long long)acc_flips_);
                    }
                }
                m_.draft_tokens += e.n_spec;
                m_.draft_accepted += a;
                server::sink_drafts(r.sink, e.n_spec, a);
            }
        }
        s.n_draft = 0;
        r.n_draft = 0;
        s.draft_tree = false;
        r.draft_parent = nullptr;
        s.draft_suffix = false;
        r.draft_suffix = false;
        r.draft_ngram  = false;
        s.entry = -1;
        /* --draft-suffix: does the history now end in a pattern that recurred? (step_next_locked) */
        if (cfg_.draft_suffix && e.produces_token && r.state == ReqState::Running) {
            int32_t buf[RAD_SCHED_MAX_SPEC];
            s.suffix_hot = r.may_speculate && suffix_propose(s, buf) > 0;
        } else {
            s.suffix_hot = false;
        }

        /* A request the next step carries (or whose KV blocks an async P2P export is still
         * reading) finishes now but keeps its blocks until both finish. */
        const bool carried = (next_open_ && s.entry_next >= 0) ||
                             (slice_more && group_.holds(s.slot));
        if (r.sp.min_tokens > 0 && out_before < (int64_t)r.sp.min_tokens &&
            (int64_t)r.output.size() <= (int64_t)r.sp.min_tokens && r.sp.grammar.empty())
            eos = false;
        if (stop_tok_hit) eos = true;
        const bool defer_free = carried || s.export_busy();

        /* Finish. emit() already stops at max_tokens, so the resize below is a backstop: a >=
         * test that can only be == is easy to break quietly later. */
        if (overflowed) {
            /* The sink has already failed the request; stop generating and return its blocks. */
            close_request(s, ReqState::Failed, "sink_overflow", defer_free);
        } else if (lp_failed) {
            close_request(s, ReqState::Failed, "logprobs", defer_free, true, RAD_E_STATE,
                          "the logprobs of a token it generated could not be computed");
        } else if (server::sink_cancelled(r.sink)) {
            /* The client hung up: the blocks go back now (spec §14). */
            close_request(s, ReqState::Cancelled, "cancelled", defer_free);
        } else if (r.parcel_out && e.is_prefill) {
            KVParcel& p = *r.parcel_out;
            const int64_t bt = p.layout.block_tokens;
            const bool done = r.n_computed >= (int64_t)r.prompt.size();
            if (done && !s.exporting && (int64_t)r.prompt.size() != p.n_tokens) {
                /* The parcel was taken for another prefix than the prompt that came with it. */
                close_request(s, ReqState::Failed, "handoff", defer_free, true, RAD_E_INVAL,
                              "its parcel is for another prefix than its prompt");
            } else if (done && !s.exporting) {
                if (s.export_cursor < 0) s.export_cursor = p.first_entry();
                s.exporting = true;
                n_exporting_.fetch_add(1, std::memory_order_acq_rel);
                ExportDue d;
                d.id = r.id;
                d.gen = s.export_gen;
                d.parcel = r.parcel_out;
                d.from_entry = s.export_cursor;
                d.to_entry = p.end_entry();
                d.is_final = true;
                s.export_cursor = p.end_entry();
                exports_.push_back(std::move(d));
                n_export_due_.fetch_add(1, std::memory_order_acq_rel);
            } else if (!done && !s.exporting && p.p2p_streaming && bt > 0) {
                if (p.stream_failed.load(std::memory_order_acquire)) {
                    /* An earlier streamed chunk failed on decode: fail immediately instead of
                     * computing the rest of a prompt whose parcel can no longer succeed. */
                    p.state.store(RAD_E_FULL, std::memory_order_release);
                    close_request(s, ReqState::Failed, "handoff_stream_failed",
                                  carried || s.export_busy(), true, RAD_E_FULL,
                                  "streaming P2P handoff failed on decode");
                } else {
                    /* Intermediate prefill chunk finished: enqueue its newly completed immutable KV
                     * entries for async P2P streaming while the next prefill chunk computes. */
                    if (s.export_cursor < 0) s.export_cursor = p.first_entry();
                    const int64_t completed_end = std::min(r.n_computed / bt, p.end_entry());
                    if (completed_end > s.export_cursor) {
                        ExportDue d;
                        d.id = r.id;
                        d.gen = s.export_gen;
                        d.parcel = r.parcel_out;
                        d.from_entry = s.export_cursor;
                        d.to_entry = completed_end;
                        d.is_final = false;
                        s.export_cursor = completed_end;
                        exports_.push_back(std::move(d));
                        n_export_due_.fetch_add(1, std::memory_order_acq_rel);
                    }
                }
            }
        } else if (eos) {
            /* Before the limits: a reply whose end token is the last one they allow is complete. */
            close_request(s, ReqState::Finished, "stop", carried);
        } else if (r.max_tokens > 0 && (int64_t)r.output.size() >= r.max_tokens) {
            r.output.resize((size_t)r.max_tokens);
            close_request(s, ReqState::Finished, "length", carried);
        } else if (ctx_limit_ > 0 && s.seq_len() >= ctx_limit_) {
            /* The context is full: the same finish as max_tokens, since the generation ran out
             * of room. */
            close_request(s, ReqState::Finished, "length", carried);
        }
        /* -v: a request ended with a step issued ahead behind it, which ends_every_request did not
         * predict. */
        if (carried && r.state != ReqState::Running && (int)log_level() >= (int)Log::Debug) {
            const int32_t acc = res.n_accepted ? res.n_accepted[i] : 0;
            bool drafted_end = false;
            for (int32_t k = 0; e.draft && k < std::min(e.n_spec, e.n_draft); ++k)
                drafted_end = drafted_end || is_eog(e.draft[k]);
            RAD_DEBUG("request %llu ended (%s) with a step issued ahead behind it: %d token(s) "
                      "this step, %d of %d draft(s) accepted, %zu of max_tokens %d, %s",
                      (unsigned long long)r.id, r.finish_reason.c_str(), (int)acc + 1, (int)acc,
                      (int)e.n_spec, r.output.size(), (int)r.max_tokens,
                      drafted_end ? "an end-of-generation id among the drafts"
                                  : "no end-of-generation id among the drafts");
        }
        if (trace) {
            auto& row = trace->steps[trace->count++];
            row.accepted = e.is_prefill ? 0 : r.n_accepted;  /* clamped, before length trimming */
            row.emitted = (int)((int64_t)r.output.size() - out_before);
            trace->partial = r.state != ReqState::Finished || r.output.size() != DraftTrace::kTokens;
        }
        committed_.push_back({e.seq, (uint64_t)r.output.size(), r.state == ReqState::Running});
    }

    m_.prefill_tokens += step_prefill_tok_;
    m_.decode_tokens += step_decode_tok_;
    ++m_.steps;
    /* The group is over with its last sub-step: nothing is held for it after this commit. */
    if (slice_step && plan_.slice_last) group_ = ChunkGroup{};

    /* Every entry is retired, so anything deferred on this step, or on a drafter snapshot that
     * block_end() / serial_end() has since cleared, can be released: every pass naming them was
     * issued before this step's readback, and the engine waits for the drafter's passes behind it
     * before issuing anything that could reuse what is released here. */
    sweep_deferred();
    res.n_prefill_done = (int)last_prefill_ids_.size();
    res.n_finished     = step_finished_;
    return RAD_OK;
}

/* ------------------------------------------------------------------ the end of a step */
/* Closes the step's timing after the drafter has run. The next step's drafter runs after commit,
 * the first moment its inputs exist, and its rounds are real forward passes; timed at commit they
 * would be charged to nothing, so step time would read short and `decode_tps` high. A caller that
 * drives only commit() (the scheduler tests) gets counters and no timing.
 *
 * The rate is tokens over wall time across a decayed window, not an average of step rates: the
 * host does not wait on the card every step (a prefill chunk that samples nothing commits while
 * the card still runs it), so per-step rates are skewed by short intervals. Wall time runs from
 * the last step's end (so a step issued ahead is counted once), or from this step's start after
 * an idle gap. A step with no tokens of a kind still adds its time, or that rate would freeze.
 *
 * Host timing, always available. Per-op device timing adds synchronisations that change the
 * mover's slot supply, so profiled runs are not comparable (spec §16). */
void Scheduler::record_step(int64_t ns, int64_t end_ns) {
    diag::StepRecord r;
    r.step = m_.steps;
    r.phase = plan_.phase;
    r.n_seq = (int32_t)plan_.e.size();
    r.prefill_tok = (int32_t)step_prefill_tok_;
    r.decode_tok = (int32_t)step_decode_tok_;
    r.ns = ns;
    r.end_ns = end_ns;
    step_ring_.push(r);
}

void Scheduler::tps_observe_locked(int64_t prefill_tok, int64_t decode_tok,
                                   std::chrono::steady_clock::time_point start,
                                   std::chrono::steady_clock::time_point done) const {
    const bool have_last = last_tps_at_.time_since_epoch().count() != 0;
    if (have_last && done < last_tps_at_) done = last_tps_at_;
    const auto from = (have_last && start - last_tps_at_ < std::chrono::milliseconds(500))
                          ? last_tps_at_ : start;
    const double wall = std::chrono::duration<double>(done - from).count();
    const double aged = have_last
                          ? std::chrono::duration<double>(done - last_tps_at_).count()
                          : wall;
    if (wall > 0.0) {
        constexpr double kWindowS = 1.0;
        const double f = std::exp(-std::max(0.0, aged) / kWindowS);
        tps_win_prefill_ = tps_win_prefill_ * f + (double)prefill_tok;
        tps_win_decode_  = tps_win_decode_  * f + (double)decode_tok;
        tps_win_time_    = tps_win_time_    * f + wall;
        /* At least half a second of time under the rate. After an idle spell the window starts
         * over and a short first step could spike the rate; with the floor the first reads are
         * conservative instead, and the steady (~1 s) window is unaffected. */
        const double t = std::max(tps_win_time_, 0.5);
        tps_prefill_ = (float)(tps_win_prefill_ / t);
        tps_decode_  = (float)(tps_win_decode_  / t);
        /* The decay never reaches zero; below 0.05 tok/s it reads as zero. */
        if (tps_prefill_ < 0.05f) tps_prefill_ = 0.0f;
        if (tps_decode_  < 0.05f) tps_decode_  = 0.0f;
    }
    last_tps_at_ = done;
}

void Scheduler::poll_tps_locked(std::chrono::steady_clock::time_point now) const {
    int64_t pf = 0, dc = 0;
    std::chrono::steady_clock::time_point start{};
    bool any = false;
    while (tps_pend_count_ > 0) {
        const TpsPending& p = tps_pending_[tps_pend_head_];
        if (!p.ev) break;
        const int q = rad_event_query(p.ev);
        if (q <= 0) break;   /* still running on device (0) or device fault (< 0) */
        if (!any || p.start < start) start = p.start;
        any = true;
        pf += p.prefill_tok;
        dc += p.decode_tok;
        if (tps_retired_n_ < kTpsPendingCap)
            tps_retired_[tps_retired_n_++] = p.ev;
        tps_pending_[tps_pend_head_] = {};
        tps_pend_head_ = (tps_pend_head_ + 1) % kTpsPendingCap;
        --tps_pend_count_;
    }
    if (any) {
        if (tps_pend_count_ == 0 && (tps_overflow_prefill_ > 0 || tps_overflow_decode_ > 0)) {
            if (tps_overflow_start_.time_since_epoch().count() != 0 && tps_overflow_start_ < start)
                start = tps_overflow_start_;
            pf += tps_overflow_prefill_;
            dc += tps_overflow_decode_;
            tps_overflow_prefill_ = 0;
            tps_overflow_decode_ = 0;
            tps_overflow_start_ = {};
        }
        tps_observe_locked(pf, dc, start, now);
    }
}

void Scheduler::flush_tps_pending_locked(int64_t extra_prefill, int64_t extra_decode,
                                         std::chrono::steady_clock::time_point extra_start,
                                         bool has_extra,
                                         std::chrono::steady_clock::time_point done) const {
    int64_t pf = extra_prefill + tps_overflow_prefill_;
    int64_t dc = extra_decode + tps_overflow_decode_;
    std::chrono::steady_clock::time_point start = extra_start;
    bool any = has_extra || tps_overflow_prefill_ > 0 || tps_overflow_decode_ > 0;
    if (tps_overflow_start_.time_since_epoch().count() != 0 &&
        (!has_extra || tps_overflow_start_ < start))
        start = tps_overflow_start_;
    tps_overflow_prefill_ = 0;
    tps_overflow_decode_ = 0;
    tps_overflow_start_ = {};

    while (tps_pend_count_ > 0) {
        const TpsPending& p = tps_pending_[tps_pend_head_];
        if (!any || p.start < start) start = p.start;
        any = true;
        pf += p.prefill_tok;
        dc += p.decode_tok;
        if (p.ev && tps_retired_n_ < kTpsPendingCap)
            tps_retired_[tps_retired_n_++] = p.ev;
        tps_pending_[tps_pend_head_] = {};
        tps_pend_head_ = (tps_pend_head_ + 1) % kTpsPendingCap;
        --tps_pend_count_;
    }
    if (any) tps_observe_locked(pf, dc, start, done);
}

void Scheduler::read_tps_locked(float* prefill_tps, float* decode_tps, bool open,
                                std::chrono::steady_clock::time_point open_start,
                                std::chrono::steady_clock::time_point now) const {
    poll_tps_locked(now);
    float pf = tps_prefill_;
    float dc = tps_decode_;
    /* An idle engine runs no steps, so the window would hold the last rate forever. Decay it on
     * the way out (to 37% after half a second idle) without touching the stored window. While a
     * step is open or async chunks are in flight on the device, only idle time before the active
     * burst began counts as idle: a long prefill chunk does not decay its live rate, and a fresh
     * burst after a long idle spell does not resurrect a stale rate. */
    if (last_tps_at_.time_since_epoch().count() != 0) {
        auto active_since = now;
        if (open && open_start.time_since_epoch().count() != 0 && open_start < active_since)
            active_since = open_start;
        if (tps_pend_count_ > 0 && tps_pending_[tps_pend_head_].start < active_since)
            active_since = tps_pending_[tps_pend_head_].start;
        if ((tps_overflow_prefill_ > 0 || tps_overflow_decode_ > 0) &&
            tps_overflow_start_.time_since_epoch().count() != 0 &&
            tps_overflow_start_ < active_since)
            active_since = tps_overflow_start_;
        const double idle = std::chrono::duration<double>(active_since - last_tps_at_).count();
        if (idle > 0.05) {
            const float f = (float)std::exp(-idle / 0.5);
            pf *= f;
            dc *= f;
            if (pf < 0.05f) pf = 0.0f;
            if (dc < 0.05f) dc = 0.0f;
        }
    }
    *prefill_tps = pf;
    *decode_tps  = dc;
}

void Scheduler::poll_tps_pending() {
    std::lock_guard<std::mutex> lk(tps_mu_);
    poll_tps_locked(std::chrono::steady_clock::now());
}

void Scheduler::flush_tps_pending() {
    std::lock_guard<std::mutex> lk(tps_mu_);
    flush_tps_pending_locked(0, 0, {}, /*has_extra=*/false, std::chrono::steady_clock::now());
}

void Scheduler::clear_tps_pending() {
    std::lock_guard<std::mutex> lk(tps_mu_);
    for (int i = 0; i < kTpsPendingCap; ++i) {
        tps_pending_[i] = {};
        tps_retired_[i] = nullptr;
    }
    tps_pend_head_ = 0;
    tps_pend_count_ = 0;
    tps_retired_n_ = 0;
    tps_overflow_prefill_ = 0;
    tps_overflow_decode_ = 0;
    tps_overflow_start_ = {};
}

int Scheduler::take_retired_tps_events(RadEvent* out, int max) {
    if (!out || max <= 0) return 0;
    std::lock_guard<std::mutex> lk(tps_mu_);
    const int n = std::min(max, tps_retired_n_);
    for (int i = 0; i < n; ++i) out[i] = tps_retired_[i];
    const int rem = tps_retired_n_ - n;
    for (int i = 0; i < rem; ++i) tps_retired_[i] = tps_retired_[n + i];
    for (int i = rem; i < tps_retired_n_; ++i) tps_retired_[i] = nullptr;
    tps_retired_n_ = rem;
    return n;
}

void Scheduler::step_finished(RadEvent done_ev, bool synced) {
    std::lock_guard<std::mutex> lk(mu_);
    if (step_start_.time_since_epoch().count() == 0) {
        if (done_ev) {
            std::lock_guard<std::mutex> tlk(tps_mu_);
            if (tps_retired_n_ < kTpsPendingCap)
                tps_retired_[tps_retired_n_++] = done_ev;
        }
        return;   /* no step has run */
    }

    const auto step_end = std::chrono::steady_clock::now();
    const int64_t ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(step_end - step_start_).count();
    m_.step_ns += ns;
    if (plan_.phase == RAD_PHASE_MIXED) {
        m_.step_ns_mixed += ns;
        ++m_.steps_mixed_completed;
    }
    mixed_target_observe_locked(ns);
    (this->*record_step_)(ns, std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  step_end.time_since_epoch()).count());
    if (plan_.phase == RAD_PHASE_DECODE) {
        m_.step_ns_decode += ns;
        /* The single-sequence floor over the step just timed (rad::DecodeFloor). A mixed step
         * never counts: its decode row shares the step with a prefill chunk. */
        if (plan_.n_seq_decode == 1) {
            decode_floor_.update(ns);
            m_.step_ns_decode_best  = decode_floor_.best();
            m_.step_ns_decode_recent = decode_floor_.recent();
        }
    }

    const auto   from = step_start_ - last_step_at_ < std::chrono::milliseconds(500)
                            ? last_step_at_ : step_start_;
    const double wall = std::chrono::duration<double>(step_end - from).count();
    /* The learned step costs: --prefill-interleave auto's (interleave_steps) and --chunk-slices
     * auto's m law (chunk_slice_count). A chunk group's sub-step is neither a chunk step nor a
     * decode step -- it lasts C/m + D -- so it teaches nothing here (S-02). */
    if (wall > 0 && plan_.slice_m == 0 && (cfg_.prefill_interleave < 0 || cfg_.chunk_slices < 0))
        step_cost_locked(plan_.phase != RAD_PHASE_DECODE, wall);
    {
        std::lock_guard<std::mutex> tlk(tps_mu_);
        if (!synced) {
            /* Unsynchronised prefill chunk: its kernels are still queued on the device. Poll any
             * earlier chunks that have already completed, then hold this chunk until `done_ev`
             * signals (or a later synced step drains the stream). */
            poll_tps_locked(step_end);
            if (done_ev && tps_pend_count_ < kTpsPendingCap) {
                const int tail = (tps_pend_head_ + tps_pend_count_) % kTpsPendingCap;
                tps_pending_[tail] = TpsPending{ done_ev, step_prefill_tok_, step_decode_tok_,
                                                 step_start_ };
                ++tps_pend_count_;
            } else {
                if (tps_overflow_start_.time_since_epoch().count() == 0 ||
                    step_start_ < tps_overflow_start_)
                    tps_overflow_start_ = step_start_;
                tps_overflow_prefill_ += step_prefill_tok_;
                tps_overflow_decode_  += step_decode_tok_;
                if (done_ev && tps_retired_n_ < kTpsPendingCap)
                    tps_retired_[tps_retired_n_++] = done_ev;
            }
            poll_tps_locked(step_end);
        } else {
            if (done_ev && tps_retired_n_ < kTpsPendingCap)
                tps_retired_[tps_retired_n_++] = done_ev;
            flush_tps_pending_locked(step_prefill_tok_, step_decode_tok_, step_start_,
                                     /*has_extra=*/true, step_end);
        }
        m_.prefill_tps = tps_prefill_;
        m_.decode_tps  = tps_decode_;
    }
    /* The step's cost by query rows, for the prompt-lookup gate (lookup.h): every pure decode
     * step, drafting or not, since the plain step is what a verify is weighed against. */
    if (lookup_gate_on_ && plan_.phase == RAD_PHASE_DECODE && wall > 0) {
        int64_t rows = 0;
        for (const StepEntry& e : plan_.e) rows += e.is_prefill ? 0 : e.n_tokens;
        if (rows > 0) lookup_.step_time(rows, wall * 1e3);
    }
    /* The step's cost by query rows, for the adaptive window (draft.h): the same wall time,
     * including the draft rounds after it, with a step issued ahead counted once. Drafting decode
     * steps only: a step that verified nothing ran no head round. Under depth 0 the cycle decides
     * as well: a step verifying drafts while the head no longer runs (the step after a move to 0)
     * lacks the head's pass and is not a drafting step's time, and a step verifying none while
     * the head runs (the step after a move from 0) carries a pass it does not verify. A plain step
     * at D = 0 is depth 0's price (plain_time). With depth 0 off, `zero` is false and every such
     * step is a drafting sample. */
    if (draft_.adaptive() && plan_.phase == RAD_PHASE_DECODE && wall > 0) {
        const bool head = draft_.head_runs();
        const bool zero = draft_.depth0();
        int64_t rows = 0;
        int n_rows = 0;
        for (const StepEntry& e : plan_.e) {
            rows += e.is_prefill ? 0 : e.n_tokens;
            n_rows += (e.produces_token && !e.is_prefill) ? 1 : 0;
        }
        if (plan_.n_spec > 0 && (head || !zero)) {
            if (rows > 0)
                draft_.step_time((int)rows, wall * 1e3, n_rows, (double)step_decode_tok_);
        } else if (plan_.n_spec == 0 && !head && zero && n_rows > 0) {
            draft_.plain_time(n_rows, wall * 1e3);
        }
    }
    last_step_at_ = step_end;
    /* So a second call, or one on a loop iteration that ran no step, charges nothing. */
    step_start_ = {};
    open_phase_.store(-1, std::memory_order_release);
}

/* The mixed-step target's one timing entry point. `step_finished` supplies the live bracket;
 * note_mixed_step_cost supplies a deterministic bracket to scheduler tests and host simulations. */
void Scheduler::mixed_target_observe_locked(int64_t ns) {
    int64_t rows = 0;
    for (const StepEntry& e : plan_.e) if (e.is_prefill) rows += e.n_tokens;
    if (cfg_.mixed_step_target_ms <= 0 || plan_.phase != RAD_PHASE_MIXED ||
        rows <= 0 || plan_.n_seq_decode <= 0 || ns <= 0) return;

    const int64_t target_ns = cfg_.mixed_step_target_ms * 1000000ll;
    ++m_.mixed_step_target_steps;
    if (ns > target_ns) ++m_.mixed_step_target_misses;
    const int64_t before = mixed_target_.cap();
    mixed_target_.observe(rows, ns, target_ns, std::max<int64_t>(geo_.quantum, 1),
                          geo_.shared_tok, mixed_target_prefill_continues_);
    m_.mixed_step_target_prefill_cap = mixed_target_.cap();
    if (mixed_target_.cap() != before && (int)log_level() >= (int)Log::Debug)
        RAD_DEBUG("scheduler: mixed-step target observed %.2f ms over %lld prefill token(s); "
                  "adaptive mixed-prefill cap %lld -> %lld for a %lld ms target",
                  (double)ns / 1e6, (long long)rows, (long long)before,
                  (long long)mixed_target_.cap(), (long long)cfg_.mixed_step_target_ms);
}

void Scheduler::note_mixed_step_cost(int64_t ns) {
    std::lock_guard<std::mutex> lk(mu_);
    mixed_target_observe_locked(ns);
}

uint64_t Scheduler::step_record_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return step_ring_.count();
}

size_t Scheduler::step_record_capacity() const {
    std::lock_guard<std::mutex> lk(mu_);
    return step_ring_.capacity();
}

uint64_t Scheduler::step_records(uint64_t from, std::vector<diag::StepRecord>* out) const {
    std::lock_guard<std::mutex> lk(mu_);
    return step_ring_.copy_since(from, out);
}

/* ------------------------------------------------------------------ the serial drafter */
/* Which sequences may take a serial draft after the step just run, and what each needs. Called
 * while plan() still describes that step, since everything here indexes into it: the head reads
 * the trunk's hidden states from the buffer the step filled.
 *
 * Head indexing (StepPlan::tok_shift): head index i reads hidden(i) and the token at i + 1,
 * writes K and V at position i, and predicts i + 2. After a step that committed `n_computed`
 * positions the newest index the head can serve is n_computed - 1; that is draft round 1, and
 * each later round is one position further. */
/* ------------------------------------------------------------------- shared drafter helpers */
SchedReq* Scheduler::draft_slot_locked(int32_t slot, uint64_t seq, bool need_running) const {
    if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) return nullptr;
    SchedReq* s = reqs_[(size_t)slot].get();
    if (!s->req) return nullptr;
    if (seq != 0 && s->req->id != seq) return nullptr;
    if (need_running && (s->req->state != ReqState::Running || !s->running)) return nullptr;
    return s;
}

bool Scheduler::draft_spec_eligible(const Request& r) const {
    return r.may_speculate && !kv_->has_runtime_window(r.id);
}

void Scheduler::init_draft_plan(StepPlan& p, int draft_pass, int tok_shift, int n_spec,
                                size_t reserve) {
    p.reset();
    p.phase      = RAD_PHASE_DECODE;
    p.n_spec     = n_spec;
    p.draft_pass = draft_pass;
    p.tok_shift  = tok_shift;
    p.e.reserve(reserve);
}

StepEntry Scheduler::make_draft_entry(const Request* rq, uint64_t seq, int32_t slot, int32_t card,
                                      int32_t n_tokens, int32_t ctx_len) {
    StepEntry e;
    e.req            = rq;
    e.seq            = seq;
    e.slot           = slot;
    e.card           = card;
    e.n_tokens       = n_tokens;
    e.ctx_len        = ctx_len;
    e.n_spec         = 0;
    e.n_accepted     = 1;
    e.produces_token = false;
    return e;
}

template <class Row>
static void emit_draft_row(Row& dst, uint64_t seq, int32_t slot, int32_t card) {
    dst.seq  = seq;
    dst.slot = slot;
    dst.card = card;
}

int Scheduler::serial_begin(int* rounds, SerialRow* out, int max) {
    std::lock_guard<std::mutex> lk(mu_);
    serial_.clear();
    if (!rounds || *rounds <= 0 || !out || max <= 0) return 0;

    /* May anything draft? The controller sets depth from measured acceptance; 0 means drafting is
     * off. A step carrying a prefill chunk is no reason to refuse, since its decode rows still
     * take the recurrent path. Neither answer skips the history pass: the head's K and V must be
     * filled either way, e.g. for a sequence still in the middle of a long prompt. */
    const int depth = draft_.next_depth();
    /* Depth 0 holds D at 0 (draft.h): the history pass only. */
    bool may_draft = depth > 0 && draft_.head_runs();
    if (depth > 0 && *rounds > depth) *rounds = depth;
    if (*rounds > RAD_SCHED_MAX_SPEC) *rounds = RAD_SCHED_MAX_SPEC;

    /* Under the adaptive window, no more rounds than the deepest sequence wants. A round is one
     * head pass over every drafting row, and a sequence that wants fewer verifies the first of
     * them (expect_draft, set_draft); a round past the deepest window drafts for nobody. Only a
     * row that will draft counts. With none, the rounds stay as they are, because round 0 is the
     * history pass. The lookahead reservation below then matches the rounds that will run. */
    if (may_draft && draft_.adaptive()) {
        int want = 0;
        for (const StepEntry& e : plan_.e) {
            if (!e.produces_token) continue;
            SchedReq* sp = draft_slot_locked(e.slot);
            if (!sp || !sp->req->may_speculate) continue;
            const int c = draft_cap(*sp);
            if (c > want) want = c;
        }
        if (want > 0 && *rounds > want) *rounds = want;
    }

    int n_draft_rows = 0;
    int64_t cu = 0;                     /* this entry's first token in the step just run */
    for (size_t i = 0; i < plan_.e.size(); ++i) {
        const StepEntry& e = plan_.e[i];
        const int64_t base = cu;
        cu += e.n_tokens;

        if ((int)serial_.size() >= max) continue;
        SchedReq* sp = draft_slot_locked(e.slot);
        if (!sp) continue;
        SchedReq& s = *sp;
        Request& r = *s.req;

        /* The verified positions are the entry's last 1 + n_spec. Round 1 continues from the last
         * committed one, which depends on acceptance the card knows and the host does not yet,
         * so the host bounds it by all of them. A mid-prompt chunk verified nothing. On a
         * pipelined step (e.dev), e.ctx_len was staged as an upper bound before the preceding step
         * committed; r.n_computed holds the actual committed length. */
        const int64_t ctx0 = e.dev ? r.n_computed : (int64_t)e.ctx_len;
        const int64_t vstart = ctx0 + e.n_tokens - 1 - e.n_spec;
        const int64_t head_max = vstart + e.n_spec;
        /* A runtime-window (R-SWA) sequence is never drafted for: its rollback refuses (the ring
         * rewrites slots KVManager::rollback cannot unwind), so a rejected draft would only warn
         * and waste the draft compute. This is the gate kv.cpp's rollback comment states. */
        bool can_draft = may_draft && e.produces_token && draft_spec_eligible(r);

        /* Lookahead KV: round k writes the head's K and V at head + k - 1, past the committed end,
         * so blocks must exist up to the furthest head acceptance could leave. The next verify
         * writes the trunk's K and V there, so it would reserve them anyway. A row refused
         * lookahead (or too near the context end) still owes its history, which writes positions
         * it already has blocks for; skipping it would leave them unwritten in the head's layer. */
        if (can_draft && (!draft_ctx_fits(head_max + *rounds) ||
                          kv_->ensure_from(r.id, head_max + *rounds, r.n_computed) < 0))
            can_draft = false;

        /* The history this step owes: first the positions whose next token the host holds (a
         * prefill chunk's prompt), from the watermark on, clamped to rows this step produced (a
         * prefix hit's adopted blocks have no hidden states here to redo them from); then all
         * 1 + n_spec verified positions, whose next tokens exist only on the card.
         *
         * The last row is draft round 1: the card fills rows past the last committed position
         * with that position again (advance.h, ADV_HIST), so the final row holds round 1's inputs
         * and a drafting row takes its proposal from it (RadBatch::draft_out_ids). The repeats
         * rewrite identical K and V and nothing past it is written, so no query can see a
         * rejected draft's state. */
        const int64_t owed_end = e.produces_token ? vstart : ctx0 + e.n_tokens;
        int64_t hs = s.draft_filled > ctx0 ? s.draft_filled : ctx0;
        if (hs > owed_end) hs = owed_end;
        int64_t lead = owed_end - hs;
        const int64_t verified = e.produces_token ? e.n_spec + 1 : 0;
        int64_t hist_n = lead + verified;

        /* A head with no cache of its own owes no history (rad_drafter_shared_kv). Its one row is
         * round 1's at the committed position, and a non-drafting sequence runs nothing. */
        if (serial_shared_) {
            if (!can_draft) continue;
            hs = vstart;
            lead = 0;
            hist_n = 1;
        }

        if (!can_draft && hist_n <= 0) continue;   /* nothing owed and nothing to draft */

        SerialSeq m{};
        m.seq        = r.id;
        m.slot       = e.slot;
        m.card       = e.card;
        m.hist_row   = (int32_t)(base + (hs - ctx0));
        m.hist_n     = (int32_t)hist_n;
        /* The shared head's one row sits where the card's acceptance puts it; the host stages
         * the furthest it can be, as for every round. */
        m.hist_pos   = serial_shared_ ? head_max : hs;
        m.dev        = e.produces_token;
        m.dev_tok    = (int32_t)(base + (vstart - ctx0));
        m.dev_out    = e.dev_out;
        m.lead       = (int32_t)lead;
        m.base_pos   = head_max;
        m.draft_idx  = can_draft ? n_draft_rows : -1;
        serial_.push_back(m);

        if (can_draft) emit_draft_row(out[n_draft_rows++], m.seq, m.slot, m.card);
    }
    /* The deepest chain a step with a drafting row allows, after the cuts above and the engine's own
     * (--draft-depth-max), for /stats `draft_ceiling`. */
    if (n_draft_rows > 0) m_.draft_ceiling = *rounds;
    return n_draft_rows;
}

const RadBatch* Scheduler::serial_batch(int round, int step, BatchBuilder::BuildFault* fault) {
    /* RADIANCE_DEBUG_STAGE, below. Read before the lock so the timer covers the wait for it. */
    static const bool stg = std::getenv("RADIANCE_DEBUG_STAGE") != nullptr;
    const auto t_stage0 = stg ? std::chrono::steady_clock::now()
                              : std::chrono::steady_clock::time_point{};
    std::lock_guard<std::mutex> lk(mu_);
    if (fault) *fault = BatchBuilder::BuildFault{};
    if (round < 0 || serial_.empty()) return nullptr;
    /* Round 1 has no pass of its own: the history pass carries it (RadBatch::draft_out_ids). */
    if (round == 1) return nullptr;

    /* Negative is the history pass; positive is draft round r. The sign is what the plugin reads
     * to decide whether the pass ends in the lm_head (rad_runtime.h). */
    init_draft_plan(serial_plan_, round == 0 ? -1 : round, /*tok_shift=*/1,
                    cfg_.n_spec > 0 ? cfg_.n_spec : 0, serial_.size());

    /* Drafting sequences first, in draft order, then history-only ones. Every round's rows are
     * the drafting sequences in that order, and at depth 1 the history pass is the group's last
     * pass, so its first rows are where the advance that takes the last proposal (ADV_TAKE)
     * reads them. */
    for (int part = 0; part < 2; ++part)
    for (size_t i = 0; i < serial_.size(); ++i) {
        const SerialSeq& m = serial_[i];
        if ((m.draft_idx >= 0) != (part == 0)) continue;
        if (round == 0 && m.hist_n <= 0) continue;      /* nothing owed for this sequence */
        if (round > 0 && m.draft_idx < 0) continue;     /* history only: no token to propose */
        const Request* rq = serial_req(m);
        /* Unreachable while reap() defers on block_holds(); if it happens the round is skipped,
         * costing one step's draft. */
        if (!rq) return nullptr;

        /* A round's position is the card's; the host stages the furthest it can be, which every
         * host-side ceiling reads. History positions are exact. A head with no cache of its own
         * does not step forward, so neither does its ceiling. */
        const int32_t ctx_len = (int32_t)(round == 0 ? m.hist_pos
                                                     : m.base_pos + (serial_shared_ ? 0 : round - 1));
        StepEntry e = make_draft_entry(rq, m.seq, m.slot, m.card, round == 0 ? m.hist_n : 1, ctx_len);
        e.conv_cursor    = 0;
        e.draft          = nullptr;
        e.n_draft        = 0;
        e.is_prefill     = false;
        e.produces_token = round > 0;
        e.hidden_row     = round == 0 ? m.hist_row : -1;
        e.draft_out      = round == 0 && m.draft_idx >= 0;
        e.dev            = m.dev;
        e.dev_tok        = m.dev_tok;
        e.dev_out        = m.dev_out;
        e.dev_aux        = round == 0 ? m.lead : 0;
        serial_plan_.e.push_back(e);
        serial_plan_.n_tok += e.n_tokens;
    }
    if (serial_plan_.e.empty()) return nullptr;

    /* RADIANCE_DEBUG_STAGE: splits a draft pass's host staging into the plan loop above and
     * `builder_.build`, reporting the average of each. Both are small next to issuing the pass
     * (engine_draft.cpp has that split). Off by default; two clock reads when on. */
    if (!stg) return builder_.build(serial_plan_, *kv_, step, fault);

    static double acc_plan = 0.0, acc_build = 0.0;
    static long   n_calls = 0;
    const auto t1 = std::chrono::steady_clock::now();
    const RadBatch* b = builder_.build(serial_plan_, *kv_, step, fault);
    const auto t2 = std::chrono::steady_clock::now();
    acc_plan  += std::chrono::duration<double, std::micro>(t1 - t_stage0).count();
    acc_build += std::chrono::duration<double, std::micro>(t2 - t1).count();
    if (++n_calls % 400 == 0)
        RAD_INFO("stage: %ld draft batches; plan %.1f us, build %.1f us a call",
                 n_calls, acc_plan / (double)n_calls, acc_build / (double)n_calls);
    return b;
}

/* The watermark moves to what actually ran, read off the committed sequence: the history pass
 * wrote the head's K and V at n_computed - 1 from the trunk's hidden state and the committed
 * token, so the history is exact up to n_computed. Rounds past it write speculatively and are not
 * counted; redoing them next step costs one head pass over a few tokens. A history-only row is
 * exact up to where its history reached: n_computed if it covered the verified positions, its
 * host-known end otherwise. */
void Scheduler::serial_end(int rounds_done) {
    std::lock_guard<std::mutex> lk(mu_);
    for (const SerialSeq& m : serial_) {
        SchedReq* sp = draft_slot_locked(m.slot, m.seq, /*need_running=*/false);
        if (!sp) continue;
        const int64_t filled = m.dev ? sp->req->n_computed : m.hist_pos + m.hist_n;
        const bool counts = m.dev ? (rounds_done >= 1 || m.draft_idx < 0) : true;
        if (counts && filled > sp->draft_filled) sp->draft_filled = filled;
    }
    /* The snapshot ends here: every pass naming these rows is built, and keeping them would keep
     * deferring the release of a request cancelled or reaped while the rounds ran. */
    serial_.clear();
}

/* ------------------------------------------------------------------- the block drafter */
/* Which sequences the drafter runs over after the step just committed, and which of them may
 * also propose. Called while plan() still describes that step, because the context pass mirrors
 * it exactly, rejected suffix included: the drafter reads hidden states positionally from its
 * own buffer, so batch row i must be buffer row i. The rejected positions lie in [n_computed,
 * n_computed + the trunk step's block), which a query pass overwrites before anything reads them.
 * The ensure() below covers n_computed + `block`; with the block the trunk step verified that
 * reaches its end. A short block (rad_drafter_short_block) after a long one does not: rejected
 * rows past it fall on pages the commit's rollback freed, whose slot is -1, and every kv_store
 * drops a negative slot. That rule is what keeps such a step from writing into another
 * sequence's pages.
 *
 * On the card the step has not committed yet. The step began at n_computed (a row issued ahead
 * was staged at its furthest reach; it really continued from the committed end, as commit()
 * reads it), and the anchor lands somewhere in [that + n_tokens - n_spec, that + n_tokens]
 * depending on acceptance: the gates take the end that binds them, the query rows the furthest. */
int Scheduler::block_begin(int block, int depth, int window, int32_t mask, BlockRow* out, int max,
                           bool on_card) {
    std::lock_guard<std::mutex> lk(mu_);
    block_.clear();
    block_skip_ = false;
    block_len_ = 0;
    block_depth_ = 0;
    block_win_ = 0;
    if (block < 2 || depth <= 0 || depth > block || !out || max <= 0) return 0;
    block_len_   = (int32_t)block;
    block_depth_ = (int32_t)depth;
    block_win_   = window > 0 ? (int32_t)window : 0;
    block_mask_.assign((size_t)(block - 1), mask);

    /* Not the drafter's declared `depth`: whether the draft policy wants any tokens this step
     * (0 when it has backed off, or depth 0 holds D at 0: then the context pass runs alone). */
    bool may_draft = draft_.head_runs();
    /* --draft-max-lanes: above K decoding sequences the drafter sits this step out, which is the
     * existing no-draft path (the same as a controller that has backed off): no query pass, no
     * set_draft, no expect_draft, so the step issued ahead verifies nothing and every sequence
     * takes the plain target step. The load is the sequences this step decodes and that may
     * speculate (not a mid-prefill chunk, not a request that cannot speculate), so an admission
     * still prefilling does not switch drafting off. Nothing is rolled back here: a draft already
     * published was verified by the step just run and its rejected suffix was rolled back by that
     * commit. The context pass below still runs for every row by default, so each sequence's
     * drafter KV stays whole ([draft_lo, draft_hi) keeps growing) and drafting resumes at once, with
     * no hole and no refill, when the load falls back to K.
     *
     * A gated step also skips that context pass when every entry of its plan is a decode row and the
     * drafter's reads are windowed (its own window, or a window group only its layers read) and it
     * is no tree: then no pass of the drafter's runs, which saves its whole cost at a load past K.
     * block_end() invalidates each sequence's drafter range at the committed end instead of moving
     * draft_hi over positions nothing wrote, so the reach guard holds every proposal back until the
     * sequence has decoded a whole window past that point, and the ungated context passes that
     * follow fill from the committed end forward with no hole. A full-attention drafter cannot take
     * this path (it has no window to slide past the point, so its floor would stop it for good), a
     * tree restages its accepted path from the card, and a prefill row has hidden states no later
     * pass can rebuild: those keep the pass and draft_hi as before. */
    int64_t gate_load = 0;
    bool gated = false;
    if (cfg_.draft_max_lanes > 0) {
        for (const StepEntry& e : plan_.e) {
            /* a mid-prompt chunk produces no token and is not counted */
            if (!e.produces_token) continue;
            const SchedReq* gp = draft_slot_locked(e.slot, e.seq);
            if (gp && gp->req->may_speculate) ++gate_load;
        }
        gated = gate_load > cfg_.draft_max_lanes;
        if (gated && may_draft) {
            may_draft = false;
            ++m_.draft_gated_steps;
        }
        if (gated != draft_gate_off_) {
            draft_gate_off_ = gated;
            ++gate_flips_;
            if (gate_flips_ <= 8 || (gate_flips_ & 63) == 0)
                RAD_INFO("--draft-max-lanes %lld: %lld decoding sequence(s), drafting %s "
                         "(%lld transition(s) so far)",
                         (long long)cfg_.draft_max_lanes, (long long)gate_load,
                         gated ? "off (plain target steps)" : "on again", (long long)gate_flips_);
        }
    }
    /* The query pass is `block` tokens per drafting sequence, and the builder's staging arrays
     * are sized at max_tok. Unlike a decode step it can put more rows than sequences in a batch,
     * which on a small token budget would overrun h_tok. Under --prefill-span a step of several
     * sequences is bounded by the shared budget instead (RadBuildCtx::max_mixed_tok), which is
     * max_tok without a span. */
    const int64_t mixed = geo_.shared_tok > 0 ? geo_.shared_tok : cfg_.max_tok;
    if ((int64_t)max * block > mixed) max = (int)(mixed / block);
    if (max <= 0) return 0;

    /* The zero-draft step (see the gate above): no context rows are built, so block_context()
     * answers null and block_end() invalidates the ranges after commit. Every entry must be a
     * decode row, and the drafter must have a window to slide past the skipped positions. */
    if (gated && !tree_ && (window > 0 || draft_local_window_ > 0) && !plan_.e.empty()) {
        block_skip_ = true;
        for (const StepEntry& e : plan_.e)
            if (e.is_prefill || !e.produces_token) {
                block_skip_ = false;
                break;
            }
    }

    int n_draft_rows = 0;
    for (size_t i = 0; i < plan_.e.size(); ++i) {
        const StepEntry& e = plan_.e[i];

        BlockSeq d{};
        d.seq      = e.seq;
        d.slot     = e.slot;
        d.card     = e.card;
        d.ctx_len  = e.ctx_len;
        d.n_tokens = e.n_tokens;
        d.n_spec   = e.produces_token && !e.is_prefill ? e.n_spec : 0;

        /* Every entry of the trunk step gets a row, in order, running or not: the context pass's
         * row i must be the trunk's row i, so leaving out a sequence the commit just finished
         * would shift every later one onto its neighbour's hidden states. It stays as a
         * placeholder (BlockSeq::mirror). */
        SchedReq* sp = draft_slot_locked(e.slot, e.seq);
        if (!sp) {
            d.mirror = true;
            block_.push_back(d);
            continue;
        }
        SchedReq& s = *sp;
        Request& r = *s.req;
        if (on_card && e.dev) d.ctx_len = (int32_t)r.n_computed;
        /* The anchor's position, the sequence's committed end: lowest and highest it can be. */
        const int64_t next_lo = on_card ? (int64_t)d.ctx_len + e.n_tokens - e.n_spec : r.n_computed;
        const int64_t next_hi = on_card ? (int64_t)d.ctx_len + e.n_tokens : r.n_computed;
        d.base_pos = next_hi;
        d.dev      = on_card;

        const bool can_spec = draft_spec_eligible(r);
        const bool have_tok = on_card ? e.produces_token && can_spec
                                      : e.produces_token && can_spec && !r.output.empty() && r.n_computed >= 1;
        const int64_t lo = draft_floor(s, (int64_t)d.ctx_len);
        const int64_t reach_win = window > 0 ? (int64_t)window : draft_local_window_;
        const bool reach = lo <= 0 ? true
                                   : (reach_win > 0 && next_lo - reach_win + 1 >= lo);

        /* --draft-min-accept: a sequence the drafter has stopped for proposes only when its probe
         * is due. The context pass above still covers it, so no hole opens. */
        const bool probe_due = s.spec_off && (int64_t)r.output.size() >= s.probe_at;
        const bool acc_off = cfg_.draft_min_accept > 0 && s.spec_off && !probe_due;
        const bool ok_room = n_draft_rows < max;
        const bool ok_ctx  = draft_ctx_fits(next_hi + block);
        const bool ok_kv   = ok_room && ok_ctx && !acc_off &&
                             kv_->ensure_from(r.id, next_hi + block, r.n_computed) >= 0;
        static const bool dbg = [] { const char* v = std::getenv("RADIANCE_DEBUG_DRAFT");
                                     return v && *v && *v != '0'; }();
        if (dbg) {
            static int64_t n_call = 0, n_depth = 0, n_tok = 0, n_reach = 0, n_room = 0, n_acc = 0, n_kv = 0, n_ok = 0;
            ++n_call;
            if (!may_draft)      ++n_depth;
            else if (!have_tok)  ++n_tok;
            else if (!reach)     ++n_reach;
            else if (!ok_room)   ++n_room;
            else if (acc_off)    ++n_acc;
            else if (!ok_kv)     ++n_kv;
            else                 ++n_ok;
            if ((n_call % 256) == 0)
                RAD_INFO("draft gates over %lld asks: ok %lld | declined depth %lld tok %lld "
                         "reach %lld room %lld acc %lld kv %lld  (window %d, floor %lld, ctx_len %lld)",
                         (long long)n_call, (long long)n_ok, (long long)n_depth, (long long)n_tok,
                         (long long)n_reach, (long long)n_room, (long long)n_acc, (long long)n_kv,
                         window, (long long)lo, (long long)e.ctx_len);
        }
        if (may_draft && have_tok && reach && ok_room && ok_ctx && acc_off) ++m_.draft_acc_gated_steps;
        if (may_draft && have_tok && !reach) ++m_.draft_reach_declined_steps;
        if (may_draft && have_tok && reach && ok_kv) {
            if (probe_due) { s.probing = true; s.probe_at = (int64_t)r.output.size() + s.probe_gap; }
            d.can_draft = true;
            emit_draft_row(out[n_draft_rows++], d.seq, d.slot, d.card);
        }
        block_.push_back(d);
    }
    return n_draft_rows;
}

int Scheduler::decoded_seqs() const {
    std::lock_guard<std::mutex> lk(mu_);
    int n = 0;
    for (const StepEntry& e : plan_.e)
        if (e.produces_token && draft_slot_locked(e.slot)) ++n;
    return n;
}

const Request* Scheduler::block_req(const BlockSeq& d) const { return live_req(d.slot, d.seq); }
const Request* Scheduler::serial_req(const SerialSeq& m) const { return live_req(m.slot, m.seq); }

void Scheduler::skip_ckpt_commit_locked(uint64_t seq, int64_t pos) {
    for (const auto& k : ckpt_skip_)
        if (k.first == seq && k.second == pos) return;      /* marked already: one entry */
    ckpt_skip_.emplace_back(seq, pos);
}

bool Scheduler::take_ckpt_skip(uint64_t seq, int64_t pos) {
    for (size_t k = 0; k < ckpt_skip_.size(); ++k)
        if (ckpt_skip_[k].first == seq && ckpt_skip_[k].second == pos) {
            ckpt_skip_.erase(ckpt_skip_.begin() + (std::ptrdiff_t)k);
            return true;
        }
    return false;
}

void Scheduler::skip_ckpt_commit(uint64_t seq, int64_t pos) {
    std::lock_guard<std::mutex> lk(mu_);
    skip_ckpt_commit_locked(seq, pos);
}

void Scheduler::retire_ckpt_slot(int32_t slot) {
    std::lock_guard<std::mutex> lk(mu_);
    if (pc_) pc_->retire_ckpt_slot(slot);
}

const RadBatch* Scheduler::block_context(int step, BatchBuilder::BuildFault* fault) {
    std::lock_guard<std::mutex> lk(mu_);
    if (fault) *fault = BatchBuilder::BuildFault{};
    if (block_.empty() || block_skip_) return nullptr;

    /* On long multi-chunk prefills without --checkpoint-draft-window, a mid-prompt chunk whose end
     * lies more than (window + 64) tokens before the next position the drafter's window is read at
     * will have 100% of its drafter KV pages recycled by trim_window before anything reads them.
     * That position is the prompt's end or, where the drafter's window rides in the checkpoint
     * slots anyway (ckpt_draft_win_), the next checkpoint: its snapshot copies the window behind
     * it, and one saved with no context pass is not committed. */
    if (!cfg_.checkpoint_draft_window && block_win_ > 0) {
        bool all_evicted = true;
        for (const BlockSeq& d : block_) {
            if (d.mirror) continue;
            const Request* rq = block_req(d);
            if (!rq || d.can_draft) { all_evicted = false; break; }
            const int64_t end_pos = (int64_t)d.ctx_len + d.n_tokens;
            int64_t read_at = (int64_t)rq->prompt.size();
            if (ckpt_draft_win_ || kv_->drafter_window_snapshot()) {
                /* The next interval boundary, where every chunk stops, the prompt's tail and the
                 * request's own checkpoint (plan_chunk). One inside this chunk counts too. */
                if (geo_.window_periodic)
                    read_at = std::min(read_at, align_up(end_pos, geo_.checkpoint_interval));
                for (const int64_t at : { tail_checkpoint((int64_t)rq->prompt.size()),
                                          rq->checkpoint_at / geo_.quantum * geo_.quantum })
                    if (at > d.ctx_len) read_at = std::min(read_at, at);
            }
            if (read_at - end_pos < (int64_t)block_win_ + 64) { all_evicted = false; break; }
        }
        if (all_evicted) {
            block_skip_ = true;
            return nullptr;
        }
    }

    /* Carry the verify's n_spec so kv_pass_view keeps streamed KV groups on the ring view
     * rather than staging and wiping residency maps on every verify step. */
    int32_t max_spec = 0;
    for (const BlockSeq& d : block_) max_spec = std::max(max_spec, d.n_spec);
    init_draft_plan(block_plan_, /*draft_pass=*/-1, /*tok_shift=*/0, /*n_spec=*/max_spec, block_.size());

    for (const BlockSeq& d : block_) {
        const Request* rq = block_req(d);
        /* Unreachable for a live row while reap() defers on block_holds(); if it happens the pass
         * is skipped, costing one step's draft. A placeholder row may have lost its Request
         * before block_begin (the server reaps a finished request as soon as its sink is done)
         * and needs none: this pass reads no token ids and the builder stages it as padding. */
        if (!rq && !d.mirror) return nullptr;
        StepEntry e = make_draft_entry(rq, d.seq, d.slot, d.card, d.n_tokens, d.ctx_len);
        /* A tree verify's rows are restaged on the card from its accepted path (ADV_CTXTREE):
         * only that path is context, each node at its committed position. Not a placeholder,
         * whose blocks may already be free. */
        if (tree_ && d.dev && !d.mirror && d.n_spec > 0 && d.n_tokens == 1 + d.n_spec) {
            e.dev     = true;
            e.dev_tok = (int32_t)block_plan_.n_tok;
            e.dev_out = -1;
            e.dev_aux = 0;
        }
        block_plan_.e.push_back(e);
        block_plan_.n_tok += e.n_tokens;
    }
    if (block_plan_.e.empty()) return nullptr;
    return builder_.build(block_plan_, *kv_, step, fault);
}

const RadBatch* Scheduler::block_query(int step, BatchBuilder::BuildFault* fault) {
    std::lock_guard<std::mutex> lk(mu_);
    if (fault) *fault = BatchBuilder::BuildFault{};
    if (block_.empty() || block_len_ < 2 || block_depth_ <= 0) return nullptr;
    const int32_t block = block_len_, steps = block - 1, depth = block_depth_;

    init_draft_plan(block_plan_, /*draft_pass=*/1, /*tok_shift=*/0, /*n_spec=*/steps, block_.size());

    int32_t row = 0;
    for (const BlockSeq& d : block_) {
        if (!d.can_draft) continue;
        const Request* rq = block_req(d);
        if (!rq) return nullptr;   /* see block_context */
        StepEntry e = make_draft_entry(rq, d.seq, d.slot, d.card, block, (int32_t)d.base_pos);
        /* token_at() walks prompt ++ output ++ draft: index base_pos is the token the sampler just
         * chose (the anchor) and everything past it falls into the mask array. */
        e.draft      = block_mask_.data();
        e.n_draft    = steps;
        e.hidden_row = row + block - depth;
        e.hidden_n   = depth;
        /* On the card the anchor, its position and every mask come from the card (ADV_BLOCK),
         * which reads the mask id here; the host staged them at the furthest position. */
        if (d.dev) {
            e.dev     = true;
            e.dev_out = -1;
            e.dev_aux = block_mask_.empty() ? 0 : block_mask_[0];
        }
        block_plan_.e.push_back(e);
        block_plan_.n_tok += block;
        row += block;
    }
    if (block_plan_.e.empty()) return nullptr;
    return builder_.build(block_plan_, *kv_, step, fault);
}

void Scheduler::block_cancel() {
    std::lock_guard<std::mutex> lk(mu_);
    block_.clear();
    block_skip_ = false;
}

void Scheduler::serial_cancel() {
    std::lock_guard<std::mutex> lk(mu_);
    serial_.clear();
}

/* The filled range moves over what the context pass wrote. The query pass's K and V are
 * speculative and not counted; the next step's context pass rewrites them from the trunk's real
 * hidden states.
 *
 * On a step the gate skipped (block_skip_) nothing was written, so the range is invalidated at the
 * committed end instead: draft_lo = draft_hi = n_computed. The positions between the old draft_hi
 * and that end hold no drafter K or V, and moving draft_hi over them would let a later pass read
 * pages nobody wrote. With the floor there, block_begin's reach guard declines until the sequence
 * has decoded a whole window past it, by which point the ungated context passes have filled the
 * range forward from the committed end. */
void Scheduler::block_end() {
    std::lock_guard<std::mutex> lk(mu_);
    const bool skipped = block_skip_;
    block_skip_ = false;
    for (const BlockSeq& d : block_) {
        if (d.mirror) continue;                /* finished; it has no draft cache to track */
        SchedReq* sp = draft_slot_locked(d.slot, d.seq, /*need_running=*/false);
        if (!sp) continue;
        if (skipped) {
            sp->draft_lo = sp->draft_hi = sp->req->n_computed;
            continue;
        }
        if (sp->draft_hi == 0 && sp->draft_lo == 0) sp->draft_lo = draft_floor(*sp, d.ctx_len);
        const int64_t hi = (int64_t)d.ctx_len + d.n_tokens;
        if (hi > sp->draft_hi) sp->draft_hi = hi;
    }
    /* The snapshot ends here: both passes are built, and keeping the rows would keep deferring
     * the release of a request cancelled or reaped while the passes ran. */
    block_.clear();
}

bool Scheduler::draft_range(uint64_t seq, int64_t* lo, int64_t* hi) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& up : reqs_) {
        if (!up || !up->req || up->req->id != seq) continue;
        if (lo) *lo = up->draft_lo;
        if (hi) *hi = up->draft_hi;
        return true;
    }
    return false;
}

bool Scheduler::block_context_skipped() const {
    std::lock_guard<std::mutex> lk(mu_);
    return block_skip_;
}

int32_t Scheduler::conv_window() const {
    int32_t W = 1;
    for (const KVGroupInfo& g : prog_->kv_groups)
        if (g.decl.kind == RAD_KV_CONV && g.decl.conv_width > 0)
            W = (int32_t)conv_window_entries(g.decl, cfg_.n_spec);
    return W;
}

/* ------------------------------------------------------------------ metrics */
/* The running encoder pass's time so far, added at read (take_encodes). */
static SchedMetrics with_encode_in_flight(SchedMetrics m) {
    if (m.encode_started_ns) m.encode_ns += (int64_t)rad_mono_ns() - m.encode_started_ns;
    return m;
}

/* The running step's phase and age, read from the atomics the engine thread keeps. */
static void with_open_step(SchedMetrics& m, int phase, int64_t start_ns) {
    m.step_open_phase = phase;
    m.step_open_ns = phase >= 0 ? std::max<int64_t>(0, (int64_t)rad_mono_ns() - start_ns) : 0;
}

SchedMetrics Scheduler::metrics() const {
    std::lock_guard<std::mutex> lk(mu_);
    SchedMetrics m = with_encode_in_flight(metrics_locked());
    const int phase = open_phase_.load(std::memory_order_acquire);
    with_open_step(m, phase, open_start_ns_.load(std::memory_order_relaxed));
    return m;
}

void Scheduler::publish(bool idle) {
    const int64_t now = mono_us();
    if (idle && now - pub_at_us_ < 20000) return;
    /* The request table is the expensive half of the copy: a walk of reqs_ with a block-table
     * lookup per group per request, a prefix-cache probe and a sort, under mu_. A busy step used
     * to rebuild it every step, a few us at 8-16 requests (audit D-17), for observers that poll
     * at dashboard rates: it is rebuilt at most every 20 ms now, while the metrics copy beside it,
     * which is a handful of counters, still goes with every step. So /metrics' counters and the
     * delta a phase's measurement takes never lose a step to a skipped publication. */
    const bool table = now - pub_tbl_us_ >= 20000;
    {
        std::lock_guard<std::mutex> lk(mu_);
        scratch_m_ = metrics_locked();
        if (table) {
            scratch_reqs_.resize(reqs_.size() + recent_done_.size());
            scratch_reqs_.resize(
                (size_t)requests_locked(scratch_reqs_.data(), (int)scratch_reqs_.size()));
        }
    }
    if (!pub_mu_.try_lock()) return;
    pub_m_ = scratch_m_;
    if (table) pub_reqs_.swap(scratch_reqs_);
    pub_mu_.unlock();
    pub_at_us_ = now;
    if (table) pub_tbl_us_ = now;
}

/* publish() with pub_mu_ already held by the caller, so it cannot be skipped (take_encodes). */
void Scheduler::publish_held() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        scratch_m_ = metrics_locked();
        scratch_reqs_.resize(reqs_.size() + recent_done_.size());
        scratch_reqs_.resize((size_t)requests_locked(scratch_reqs_.data(), (int)scratch_reqs_.size()));
    }
    pub_m_ = scratch_m_;
    pub_reqs_.swap(scratch_reqs_);
    pub_at_us_ = mono_us();
}

SchedMetrics Scheduler::observed_metrics() const {
    SchedMetrics m;
    {
        std::lock_guard<std::mutex> lk(pub_mu_);
        m = with_encode_in_flight(pub_m_);
    }
    const int phase = open_phase_.load(std::memory_order_acquire);
    const int64_t start_ns = open_start_ns_.load(std::memory_order_relaxed);
    with_open_step(m, phase, start_ns);
    {
        std::lock_guard<std::mutex> lk(tps_mu_);
        const auto open_start = phase >= 0 && start_ns > 0
            ? std::chrono::steady_clock::time_point(std::chrono::steady_clock::duration(start_ns))
            : std::chrono::steady_clock::time_point{};
        read_tps_locked(&m.prefill_tps, &m.decode_tps, phase >= 0, open_start,
                        std::chrono::steady_clock::now());
    }
    return m;
}

int Scheduler::observed_requests(ReqStat* out, int max) const {
    std::lock_guard<std::mutex> lk(pub_mu_);
    const int n = std::min(max, (int)pub_reqs_.size());
    std::copy(pub_reqs_.begin(), pub_reqs_.begin() + n, out);
    return n;
}

SchedMetrics Scheduler::metrics_locked() const {
    SchedMetrics m = m_;
    m.step = step_;
    m.running = (int64_t)running_.size();
    for (int32_t slot : running_)
        if (slot >= 0 && slot < (int32_t)reqs_.size() && reqs_[(size_t)slot] && reqs_[(size_t)slot]->req) {
            const int32_t sl = reqs_[(size_t)slot]->req->lora_slot;
            if (sl >= 0 && sl < SchedMetrics::MAX_LORA_SLOTS) ++m.loras[sl].running;
        }
    m.queue_depth = (int64_t)waiting_.size();
    m.restoring = n_restoring_;
    m.preempted_waiting = 0;
    /* Items asked for and not yet encoded, the ones being encoded now among them. */
    m.encode_pending = (int64_t)enc_want_.size() + enc_active_;
    m.encode_started_ns = enc_started_ns_;
    for (int32_t slot : waiting_)
        if (reqs_[(size_t)slot]->req->state == ReqState::Preempted) ++m.preempted_waiting;
    m.aged_waiting = 0;
    m.oldest_wait_ms = 0;
    {
        const int64_t now = mono_us();
        for (int32_t slot : waiting_) {
            const SchedReq& s = *reqs_[(size_t)slot];
            if (s.aged) ++m.aged_waiting;
            m.oldest_wait_ms = std::max<int64_t>(m.oldest_wait_ms, (now - s.wait_since_us()) / 1000);
        }
    }

    const bool open = step_start_.time_since_epoch().count() != 0;
    {
        std::lock_guard<std::mutex> lk(tps_mu_);
        read_tps_locked(&m.prefill_tps, &m.decode_tps, open, step_start_,
                        std::chrono::steady_clock::now());
    }

    const std::vector<KVGroupInfo>& gs = prog_->kv_groups;
    m.n_kv_groups = (int)gs.size();
    if (m.n_kv_groups > RAD_SCHED_MAX_KV_GROUPS) m.n_kv_groups = RAD_SCHED_MAX_KV_GROUPS;
    for (int i = 0; i < m.n_kv_groups; ++i) {
        /* Against the carve and what is held of it, not the live mark. An elastic pool grows
         * back on demand, so a released block is neither occupied nor unavailable; counting it
         * would make an idle server read nearly full and turn the pool's own arbitration into
         * apparent workload pressure for anything watching kv_util. */
        const int64_t tot = kv_->total_blocks(i);
        const int64_t fr  = tot - kv_->held_blocks(i);
        m.kv[i].name = gs[(size_t)i].name.c_str();
        m.kv[i].blocks_total = tot;
        m.kv[i].blocks_free = fr;
        m.kv[i].utilisation = tot > 0 ? (float)(1.0 - (double)fr / (double)tot) : 0.0f;
        m.kv[i].block_tokens = kv_->block_tokens(i);
        m.kv[i].window       = gs[(size_t)i].decl.kind == RAD_KV_WINDOW;
        m.kv[i].bytes_total  = kv_->pool_bytes(i);
        m.kv[i].bytes_used   = kv_->pool_bytes_used(i);
        m.kv[i].bytes_carved = kv_->pool_bytes_carved(i);
    }
    /* Zero on a server whose groups are all resident. */
    m.kv_resident_blocks = kv_->stream_resident_blocks();
    m.kv_stream_misses   = kv_->stream_misses();
    m.kv_stream_bytes_in = kv_->stream_bytes_in();

    if (pc_) { m.prefix_evictions = pc_->evictions();
               m.prefix_ckpt_evictions = pc_->ckpt_evictions();
               const IPrefixCache::CkptCounts cc = pc_->ckpt_counts();
               m.prefix_ckpt_retired = cc.retired;
               m.prefix_ckpt_lru = cc.lru;
               m.prefix_ckpt_refused = cc.refused;
               m.prefix_expired = pc_->expired();
               m.prefix_ckpt_expired = pc_->ckpt_expired();
               m.prefix_released = pc_->released();
               m.prefix_ckpt_released = pc_->ckpt_released();
               for (int f = 0; f < kDropFroms; ++f)
                   for (int w = 0; w < kDropWhys; ++w)
                       m.kv_dropped[f][w] = pc_->dropped(f, w) * pc_->entry_tokens();
               m.prefix_ckpt_dead = pc_->ckpt_dead();
               m.prefix_held_tokens = pc_->held_tokens(); }
    /* What the cache served, not what it advertised: a hit the admission could only resume below
     * is a prefill, and hit_cut_tokens counts exactly that difference. */
    const int64_t served = m.attn_cached_tokens > m.hit_cut_tokens
        ? m.attn_cached_tokens - m.hit_cut_tokens : 0;
    m.attn_hit_rate = m.prompt_tokens
        ? (float)((double)served / (double)m.prompt_tokens) : 0.0f;
    m.linear_hit_rate = m.prompt_tokens
        ? (float)((double)m.linear_cached_tokens / (double)m.prompt_tokens) : 0.0f;
    m.draft_acceptance = draft_.acceptance();
    if (cfg_.draft_min_accept > 0)
        for (int32_t slot : running_)
            if (reqs_[(size_t)slot]->spec_off) ++m.draft_spec_off_seqs;
    m.draft_depth = draft_.next_depth();
    /* The loop bound is the array's extent, not RAD_SCHED_MAX_SPEC: the values are equal, but gcc
     * cannot prove the boundary index safe through the inlined accessors (which guard with
     * `j < RAD_SCHED_MAX_SPEC ? reach_[j] : 0`) and warns. */
    const int kPos = (int)(sizeof m.draft_pos_reached / sizeof m.draft_pos_reached[0]);
    m.draft_depth_seen = draft_.depth_seen();
    if (m.draft_depth_seen > kPos) m.draft_depth_seen = kPos;
    for (int j = 0; j < m.draft_depth_seen && j < kPos; ++j) {
        m.draft_pos_reached [j] = draft_.reached(j);
        m.draft_pos_accepted[j] = draft_.hits(j);
    }
    m.lookup_proposals   = lookup_.proposed();
    m.lookup_held        = lookup_.held_count();
    m.lookup_held_drafts = lookup_.held_drafts();
    m.lookup_held_hits   = lookup_.held_hits();
    m.draft_zero_cycles  = draft_.zero_cycles();
    m.draft_probe_cycles = draft_.probe_cycles();
    m.draft_zero_moves   = draft_.zero_moves();
    m.hybrid_lookup      = hybrid_lookup_;
    m.hybrid_head        = hybrid_head_;
    m.hybrid_unahead     = hybrid_unahead_;
    if (draft_.adaptive()) {
        m.draft_adaptive = true;
        /* Over the running sequences whose estimate has started; one that has not drafted yet
         * has no window to report. */
        int64_t sum = 0, n = 0;
        for (int32_t slot : running_) {
            const SchedReq& s = *reqs_[(size_t)slot];
            if (s.adapt.depth <= 0) continue;
            /* The window it drafts into: its stop under the step's head depth. */
            sum += draft_.window_of(s.adapt);
            ++n;
        }
        m.draft_depth_adaptive = n ? (float)((double)sum / (double)n) : 0.0f;
        const int kDepth = (int)(sizeof m.draft_verify_depth / sizeof m.draft_verify_depth[0]);
        for (int d = 0; d < kDepth; ++d) m.draft_verify_depth[d] = draft_.verified_at(d);
    }
    return m;
}

}  /* namespace rad */
