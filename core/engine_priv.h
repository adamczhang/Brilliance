/* engine_priv.h -- shared by the Engine's translation units only.
 *
 * `Engine` is one class split across several files by phase, which share little: bring-up runs
 * once and touches every subsystem, the step loop runs constantly and touches a few, the drafters
 * are extra passes, and the probe is debug-only. The public surface in engine.h is unchanged.
 *
 * `Engine::Rank` is defined here, not in engine.h, because it names every subsystem's concrete
 * type; engine.h is included by main.cpp and the tools, which then need only a forward
 * declaration.
 */
#pragma once
#include "engine.h"

#include "mem/pools.h"
#include "mem/disk_tower.h"
#include "mem/kv.h"
#include "mem/prefix.h"
#include "mem/kvtier.h"
#include "runtime/tierexec.h"
#include "build/rad_build.h"
#include "lora/declare.h"
#include "place/heat.h"
#include "place/planner.h"
#include "place/mover.h"
#include "place/stager.h"
#include "place/xstats.h"
#include "runtime/ctx.h"
#include "sample/sampler.h"
#include "sched/advance.h"

namespace rad {

int64_t meminfo_bytes(const char* key);
int64_t relay_scratch_bound(int tp);
int expert_tier_admission(const Config& cfg, int64_t pins, int64_t ram_store,
                          int64_t relay_scratch, const char* when,
                          std::string* why_out = nullptr, int64_t* cap_out = nullptr,
                          int64_t* avail_out = nullptr, const std::string& context = {},
                          int64_t tier_pins = -1,    /* Engine::prefix_tier_pins(); -1: cfg's */
                          StartAllowance* start = nullptr);   /* device/before_start.h; null: Available now alone */

/* Brilliance (ppcdraft-041): the most the loader pins at once beside the pools -- PinRing's ring,
 * the sweep's ring and eight staging windows of at most kSweepWindowMax (static_asserted against
 * them below, where they are defined). */
constexpr int64_t kLoaderPinBound = (1ll << 30) + (1ll << 30) + 8 * ((128ll << 20) + (2 << 12));


/* ================================================================== per-rank state */
/* One tensor-parallel rank's state; see Engine::ranks_. */
struct Engine::Rank {
    int       index = 0;
    int       device = 0;
    Program   program;          /* declare runs once per rank: dimensions are already divided */
    /* Runtime LoRA: this rank's sites (core/lora/lora.h), the loader's map from an adapter's
     * modules to this rank's slot bytes. Empty with LoRA off. */
    std::map<rad_weight, std::vector<uint16_t>> lora_base_weights;
    std::vector<lora::Site> lora_sites;
    Plan      plan;
    DiskTower disk_tower;       /* metadata only, bound for one encoder pass at a time */
    Pools     pools;
    Mover     mover;
    uint64_t  xp_pool_epoch = 0;
    /* The policy half of tiered placement, bound to the plan at bring-up and off unless the plan
     * is dynamic. `heat_seen[l]` is the last step whose layer-l histogram was credited: a
     * histogram stays in its bank until the next report overwrites it, and must not be counted
     * twice. */
    HeatEngine       heat;
    std::vector<int> heat_seen;
    /* One sweep's histograms, found before any is credited; kept so a sweep allocates nothing. */
    struct HeatRow { int layer; int bank; const int32_t* h; };
    std::vector<HeatRow> heat_rows;
    /* Credited histograms, and layer sweeps that found nothing new. A histogram is skipped
     * either because its copy has not landed (the host ran ahead and the sample was lost) or
     * because its bank holds an already-credited step (the layer did not route). Counting these
     * apart keeps a placement engine starved of evidence from looking like idle layers. */
    uint64_t heat_credited = 0, heat_idle = 0;
    KVManager kv;
    PrefixCache prefix;
    /* Idle session tiers (spec 7.3). Rank 0 owns the policy and session index, since a
     * conversation is not sharded; the transfer is per rank, since each holds its own shard of
     * every KV block. Both are inert unless --prefix-cache-mib sizes the host tier. */
    IdleTiers tiers;
    TierExec  tierx;
    /* The activation arena's smaller levels, smallest step first (Engine::probe_arena_levels). */
    std::vector<ArenaLevel> arena_levels;
    /* Per Ctx level (0 is the full plan): the bytes at the top of this rank's arena that level
     * leaves to the expert slab. */
    std::vector<int64_t>    arena_lent;
    /* Where the prefill stager's ring is at the span's shared level, from the arena's base; -1
     * without that level. */
    int64_t                 arena_low_off = -1;
    /* Expert flex (docs/MULTIMODEL.md §6.7): address space for the slab slots the fleet may lend,
     * one slot for every expert in the pinned pool, backed from the top as the loan grows. */
    VMem                    xflex;
    /* Prefill stager (core/place/stager.h): copies the next routed layer's pooled experts into the
     * top of this rank's arena while a full-plan step runs the layer before. */
    PrefillStager stager;
    /* File stager (core/place/stager.h): reads a routed layer's file-tier experts from the
     * container into one of the mover's two file buffers before the layer's first expert op, on
     * every pass. With both stagers in use, the chain hands each the passes it armed for. */
    FileStager  fstager;
    LayerStager lstager;
    StagerChain stagers;
    Ctx       ctx;
    Sampler   sampler;          /* one per rank: each samples its own vocab shard (spec §9) */
    /* Scored rows' logits (Request::token_scores), this rank's vocabulary shard, copied into pinned
     * memory ahead of the sampler. Grown to the most rows a step has scored. */
    float*    score_host = nullptr;
    int64_t   score_rows_cap = 0;
    rad_buf   tok_buf = 0;      /* where the chain writes the sampled ids */
    /* CAST think_exit single-token logit bias (op `sample_logit_bias`): declared beside the
     * sampler so GPU ranks dispatch to libgeneric and host ranks to libref with zero sync.
     * Double-buffered pinned staging avoids races with issue_ahead. */
    rad_op    op_think_exit_bias = 0;
    rad_buf   buf_te_cols = 0;
    rad_buf   buf_te_boosts = 0;
    int32_t*  te_cols_stage[2] = {};
    float*    te_boosts_stage[2] = {};
    int       te_stage_wr = 0;
    int64_t   te_rows_cap = 0;
    /* The card's step state (sched/advance.h): one StepSlot per scheduler slot, and the sorted
     * end-of-generation ids acceptance stops at. Every rank keeps its own and computes the same
     * values from the same sampled ids. */
    StepSlot* step_slots = nullptr;
    int32_t*  eog = nullptr;
    int32_t   n_eog = 0;

    /* `ctx` is destroyed before `mover`, and when sharing the compute stream the mover issues on
     * the context's stream: detach it while that stream still exists. Engine teardown has already
     * done this before ctx.shutdown(); a rank dropped elsewhere (a rebuild, a failed bring-up)
     * has not. */
    ~Rank() {
        if (mover.detach_compute() < 0)
            fatal("rank %d: refusing to free memory after the mover's copies did not drain: %s",
                  index, rad_dev_last_error());
    }
};

/* The tiers' work in flight (Engine::tier_tick): one copy batch and at most one async host-tier
 * restore per rank's transfer stream at a time. Each rank's result is kept until all ranks have
 * one, so a landed rank is not polled again and a failure is not lost. `restore`, `restore_done`,
 * `restore_completed_ids`, and writes to `restore_active` are serialized under the scheduler mutex
 * so cancellation from HTTP threads and completion polling on the step loop cannot race. */
/* Brilliance, PPC-1: what this rank holds of each block of a cache entry, by group, and the slot
 * layout that follows from every rank's (Engine::ppc_tier_layout). */
struct PpcTier {
    PpcTier() = default;
    explicit PpcTier(const KVManager& kv) {
        const std::vector<int32_t> cg = prefix_entry_groups(kv);
        shares = TierExec::group_shares(kv, cg);
        for (int32_t g : cg) names.push_back(kv.plan(g)->name);
    }
    std::vector<TierExec::GroupShare> shares;
    std::vector<std::string> names;
    TierExec::SlotLayout layout;
    int64_t own_bytes(int rank) const {
        return layout.rep_bytes + layout.own_bytes[(size_t)rank];
    }
};

struct TierPump {
    std::vector<TierJob> copy;
    std::vector<int>     copy_st;    /* per rank of the job: 0 in flight, 1 landed, negative failed */
    int64_t              max_copy = 0;
    int                  slow_budget = 0;   /* capacity drops one plan may make */

    struct PendingRestore {
        uint64_t              req_id = 0;
        uint64_t              t0_ns = 0;
        RestoreResult         plan_res = RestoreResult::Whole;
        bool                  cancelled = false;
        std::vector<TierJob>  jobs;
        std::vector<char>     enqueued_ok;
        std::vector<int>      rank_st;   /* per rank of the job: 0 in flight, 1 landed, negative failed */
        std::vector<uint64_t> waiters;   /* secondary warm requests parked behind this restore */
    };
    std::atomic<bool>                            restore_active{false};
    PendingRestore                               restore;
    std::unordered_map<uint64_t, RestoreResult>  restore_done;
    std::vector<uint64_t>                        restore_completed_ids;
};

/* The buffer probe (engine_probe.cpp): the buffers RADIANCE_DUMP_BUF names, at -vv only. The step
 * loop dumps after a trunk step, and each drafter after its own passes, since a drafter's buffers
 * still hold the previous step's values when the step loop dumps. */
void dump_buffers(Ctx& ctx, int step, const char* phase = "");

/* Load-time --shard-trunk / --shard-attn auto trade decision (engine_bringup.cpp). */
struct ShardDecision {
    int on = 0;
    std::string why;
};
/* Brilliance: under --deterministic the auto trade is weighed as if nothing drafted (one row, no
 * drafter veto), so a drafter changes no sharding choice and drafting on and off sum the trunk in
 * the same order (ERNIE-5.5 with DSpark, 2026-12-06: 0 of 10 golden prompts identical otherwise). */
ShardDecision eval_shard_decision(const char* flag, int32_t ok, int sh_world, int mode,
                                  int64_t bytes, int64_t ar_bytes, int32_t ar_hops,
                                  int64_t mem_bw, const char* bw_src, bool peer, int n_spec,
                                  bool deterministic = false);

/* Brilliance: the host memory KL mode pins beside the pools for each step's logits
 * (engine_kld.cpp: max-num-batched-tokens rows of every rank's vocabulary columns, f32, which add
 * up to the whole vocabulary once). Zero outside KL mode. The pin plan counts it with the other
 * late pins, so a table placed in host memory (the token embedding) cannot take the room the load's
 * own staging needs: on 2026-12-06 an ERNIE-5.5 --kld-record run at four cards pinned the embedding
 * (1.54 GiB) into the room the 2 GiB prefix tier leaves in KL mode, the 1.54 GiB logits buffer
 * came on top, and the load ran out of pinned staging windows (1.38 GiB of the cap left for them;
 * a serving load of the same profile had 2.46 GiB and loaded). */
inline int64_t kld_logits_pin_bytes(bool kld_mode, int64_t max_tok, int64_t n_vocab) {
    return kld_mode && max_tok > 0 && n_vocab > 0 ? max_tok * n_vocab * (int64_t)sizeof(float) : 0;
}

/* Brilliance: a token embedding left to its default stays on the card in KL mode. An offline
 * scoring run gains nothing from freeing its VRAM, and its pinned logits buffer already takes the
 * room the table would; pinned, it left the load's staging short (above). A placement named on the
 * command line or in the profile is kept. */
inline bool kld_keeps_embedding_on_card(bool kld_mode, bool placement_asked) {
    return kld_mode && !placement_asked;
}

/* Multi-engine TP>=2 step serialization (engine.cpp): two TP>=2 engines sharing GPUs can deadlock
 * in an AB-BA CU-occupancy cycle when both enter cross-GPU spin-wait all-reduce kernels on opposite
 * cards simultaneously. Active only while two or more unparked TP>=2 engines share a card. */
struct CardGate;
void tp_gate_add(const std::vector<int>& cards);
void tp_gate_remove(const std::vector<int>& cards);
bool tp_gate_contended(const std::vector<int>& cards);
bool tp_step_lock_held();
struct TpGateActive {
    std::vector<int> cards;
    explicit TpGateActive(std::vector<int> c) : cards(std::move(c)) { tp_gate_add(cards); }
    ~TpGateActive() { tp_gate_remove(cards); }
};
struct TpStepLock {
    std::vector<CardGate*> gates;
    TpStepLock(const std::vector<int>& cards, bool acquire);
    TpStepLock(const TpStepLock&) = delete;
    TpStepLock& operator=(const TpStepLock&) = delete;
    ~TpStepLock();
};
/* Pause active GPU steps (both TP=1 and TP>=2) around KFD page-table remaps and VMem/host-pin
 * map/unmap operations (park/unpark vmem_swap, vmem_decommit, dev_settle_maps, host-pinned
 * alloc/free, engine bring-up / teardown, live promotion, flex unback) so KFD never sends
 * REMOVE_QUEUE/UNMAP_QUEUES to MES while GPU kernels are actively executing (which triggers
 * gfx1201 CWSR wave preemption / MES REMOVE_QUEUE timeouts / GPU faults). Strict FIFO ticket
 * locking in CardGate ensures fair turn-taking without starving TP=1, TP>=2, or VMem remaps. */
struct TpCardPause {
    std::vector<int> cards;
    std::vector<CardGate*> gates;
    bool counted = false;   /* Brilliance: holds a level of the thread's pause depth */
    explicit TpCardPause(const std::vector<int>& c);
    TpCardPause(const TpCardPause&) = delete;
    TpCardPause& operator=(const TpCardPause&) = delete;
    ~TpCardPause();
};

struct GenSampling;
/* Shared bring-up and runtime helpers used across engine*.cpp. */
int sync_dev_events(const std::vector<RadEvent>& ev, const std::vector<int>& dev);
int64_t lockable_bytes(int64_t still, int64_t margin, std::string* limit);
int     declare_ring_windows(KVManager& kv, const Program& prog);
std::string request_overrides(const Config& c);
SamplingParams resolve_sampling_defaults(const RadModelMeta& meta, bool container,
                                         const Config& cfg, GenSampling* stated = nullptr,
                                         std::string* source = nullptr);

}  /* namespace rad */
