/* plan_capture.h -- Brilliance Runtime (BRT) W2 T3, private: what a Windows --plan-only start
 * records for its optional plan report, and the pure assembly of that report.
 *
 * The engine (core/engine_bringup.cpp, Windows only, --plan-only only, a figures destination set)
 * fills one PlanCapture as bring-up runs, from the values bring-up itself reads and decides on:
 *
 *   requested   the plan settings Engine::start was given, copied at its entry before bring-up
 *               changes cfg_ (SettingsFacts: the reported settings only, no credential). The
 *               identity strings and Config::given text are not kept: the report takes the
 *               identity and each source from the effective settings
 *   interval    system-clock Unix ms just before the per-card reading of other processes' VRAM in
 *               Engine::plan, and just after each host admission's readings (the last one wins).
 *               Never hb::Snapshot::taken_ns, a steady clock
 *   cards       each rank's PCI address as the other-processes reading asked for it, its integrated
 *               flag from start()'s device identity (or unified memory), its own card's dedicated
 *               VRAM as the VRAM budget read it (kept before a PPC job folds its facts into the
 *               least card's), and the total other processes held (vram_others_read_) only
 *               where that reading is known; never a process name or a holder list. No new
 *               device or runtime call is made for any of them
 *   fit         --max-num-seqs, --max-model-len and --weights-disk-tier before and after the one
 *               fit_busy_card call, and the store fit_expert_ram set (its own source,
 *               kFitRamSource). The notice text is never parsed
 *   host        each expert_tier_admission's own inputs, as it read them (one os::mem_info, one
 *               device_pin_snapshot and the planning cap made from it, process_host_pins) and its
 *               verdict, with the stage it ran for. The last call is the plan-only decision
 *   pins        bring-up's host activation arenas, its checkpoint slot and the checkpoint store it
 *               sized from it, and the pins the plan makes later that the host admission does not
 *               charge. The arenas are recorded as Arena::init pins them, each rank's high-water mark
 *               rounded up to RAD_ALIGN_UNIT on its own (capture_activation_pins), and the late pins
 *               move with them; bring-up's own sizing keeps the raw sum. The candidate's
 *               checkpoint figure is those pins less the arenas, known only where proved
 *               (capture_checkpoint_pins); one slot is never the total. And
 *               whether KV streaming is possible (kv_streaming_possible): the KV-stream host mirror
 *               configure_kv pins then has no figure, so the report lists it unknown
 *               (capture_kv_mirror) and its pins a lower bound, never a 0 or an estimate.
 *               Driver host staging is likewise unknown for any pass-driven rank
 *   checkpoint  (W2 G1) the typed facts the store is sized from, read with the pins: the count as
 *               given (auto or N), whether it lives on disk, the prefix cache, a PPC job, the ranks
 *               and how many of them measured their slot shard, and the handoff pool and KL
 *               buffer as planned. They feed checkpoint_reservation_bound; the report never reads
 *               them directly. capture_checkpoint_pins checks for a disabled or measured store
 *               and verifies a zero against the late pin components (W2 G3)
 *
 * producer_report builds the engine's view the way the plan figures were built (ProducerSide:
 * borrowed for the call) and plan_capture_report turns the capture, that view and the final status
 * into plan_report_json's inputs and calls it. It reads no clock, machine, device or file. Unknown
 * readings stay unknown with a reason; agreement comes only from compare(). compare()'s reference is
 * the last host admission itself (reference_recorded on recorded_admission(last)): its stage, its
 * charges, its readings and the planning cap it was handed; a call that was not recorded is never
 * reconstructed, and a doubt about the match makes it not comparable. A capture whose last admission
 * does not give its own verdict on its own inputs writes no report (inconsistent). A capture that cannot
 * state the engine's final verdict (no host admission, a verdict decided by another check, a
 * refusal without its hb code) writes no report: PlanReport::ok false with capture-incomplete,
 * and the legacy figures are written unchanged.
 *
 * Pure and header-only (it is included by core/engine_bringup.cpp and by brt_plan_test). */
#pragma once

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "brt/plan_report.h"

namespace brl::brt {

/* One rank's plan as values (an EnginePlan), read after the engine's final decision. */
struct PlanTierFacts {
    std::int64_t n[5] = {0, 0, 0, 0, 0}, b[5] = {0, 0, 0, 0, 0};
};
struct RankPlanFacts {
    int           rank = -1, world_size = 0;
    std::int64_t  ram_budget = 0, ram_bytes = 0;
    PlanTierFacts tiers;
    PlanTierFacts expert_tiers() const { return tiers; }
};

/* A rank the planner ran for and that the plan figures record as planned: its own plan's values. */
template <EnginePlan P>
RankPlanFacts rank_plan_facts(const P& p) {
    RankPlanFacts f;
    f.rank = static_cast<int>(p.rank);
    f.world_size = static_cast<int>(p.world_size);
    f.ram_budget = static_cast<std::int64_t>(p.ram_budget);
    f.ram_bytes = static_cast<std::int64_t>(p.ram_bytes);
    const auto t = p.expert_tiers();
    for (int i = 0; i < 5; ++i) {
        f.tiers.b[i] = static_cast<std::int64_t>(t.b[i]);
        f.tiers.n[i] = static_cast<std::int64_t>(t.n[i]);
    }
    return f;
}

/* A rank refused before its plan (the plan figures' planned false). It carries no tier figures: the
 * report prints its experts as null with not-planned and never reads these zeros. `ram_share` is the
 * rank's own expert-ram-mib in bytes (rank_cfg_), the budget its planner would have been given; it
 * only satisfies engine_inputs' check that a plan's budget is its rank's, and the report prints the
 * share of an unplanned rank as null too. */
inline RankPlanFacts unplanned_rank_facts(int rank, int world, std::int64_t ram_share) {
    RankPlanFacts f;
    f.rank = rank;
    f.world_size = world;
    f.ram_budget = ram_share;
    return f;
}

/* One expert_tier_admission: what it read and what it decided. */
struct HostReading {
    bool              taken = false;
    VerdictStage      stage = VerdictStage::BeforeThePools;
    std::int64_t      ram_total = -1, avail = -1, commit_avail = -1;   /* one os::mem_info; -1 unreadable.
                                          * avail as the check used it: with what the start had taken of its
                                          * own allowance by then (core/device/before_start.h) */
    rad::hb::Snapshot pins;            /* the device_pin_snapshot the planning cap was made from */
    rad::hb::Cap      cap{};           /* hb::planning_cap(pins) */
    std::int64_t      pin_cap = -1;    /* HostAdmitIn::pin_cap: hb::to_legacy_cap(cap.bytes) */
    std::int64_t      pinned_now = 0, pins_new = 0, ram_store = 0, relay_scratch = 0, misc = 0, floor = 0;
    bool              ok = false;
    std::string       why;             /* host_admit's refusal text; "" when admitted */
};

/* One rank's card as Engine::plan read it. */
struct CardReading {
    int          rank = -1;
    std::string  bdf;                  /* dev_pci_address, as the VRAM-holders reading asked for it */
    bool         integrated_known = false;
    bool         integrated = false;   /* identify_devices' dev_integrated, or unified memory */
    std::int64_t vram = -1;            /* RadDeviceProps::vram_bytes; <= 0 not read */
    bool         others_known = false; /* VramHolders::known */
    std::int64_t others = 0;           /* vram_holders_total, only when known */
};

/* The busy-card fit, before and after its one call. */
struct FitReading {
    bool         ran = false;
    std::int64_t seqs_before = 0, seqs_after = 0, ctx_before = 0, ctx_after = 0;
    bool         disk_before = false, disk_after = false;
    bool         store_set = false;     /* fit_expert_ram set the store (fit_ram_store true after it) */
    std::int64_t store_mib = 0;         /* the --expert-ram-mib it set */
    bool         store_dropped = false; /* drop_fit_expert_ram removed that store for the file tier */
};

/* Desktop shows a fit notice of at most this many characters and withholds a longer one
 * (dashboard.py FIT_NOTICE, dashboard.js plainText). */
inline constexpr std::size_t kFitNoticeDesktopMax = 240;

/* The plan report's notice for a fit whose RAM store was dropped for the file tier, when the
 * engine's own notice is longer than Desktop shows. */
inline constexpr char kFitDiskFallbackNotice[] =
    "Other programs are using GPU memory. The plan could not reserve RAM for experts. "
    "Reading them from disk can make responses much slower.";

/* The fit's RAM store, set by its own call, was dropped and the plan reads those experts from
 * the file tier the fit turned on, with no store left: typed facts only, never the notice. */
inline bool fit_store_dropped_for_disk(const FitReading& f, const SettingsFacts& effective, bool fit_store_now) {
    return f.ran && f.store_set && f.store_dropped && !fit_store_now && effective.expert_ram_mib == 0 &&
           f.disk_after && effective.weights_disk_tier;
}

struct PlanCapture {
    std::string   profile_label;    /* estimate profile file name, never its directory */
    bool          estimate = false;     /* radiance --estimate-gpu-memory (Config::plan_estimate_bus) */
    int           selected_bus = -1;    /* the bus the estimate names; -1 for --plan-only */
    bool          requested_known = false;
    SettingsFacts requested;
    std::int64_t  from_unix_ms = -1, to_unix_ms = -1;
    bool          cards_read = false;
    std::vector<CardReading> cards;
    FitReading    fit;
    bool          pins_read = false;
    /* uncharged_pins: pins sized by bring-up after the tables that the host admission does not
     * charge (the checkpoint store, the host activation arenas, a prefill end's handoff pool, the KL
     * logits buffer). checkpoint_slot is one slot (every rank's shard), never the store;
     * checkpoint_store is the store bring-up sized from it, and checkpoint_store_fixed says it is the
     * store configure_kv pins (none, or a count given outside a PPC job). host_arenas is the ranks'
     * host activation arenas as they are pinned, each rounded up to RAD_ALIGN_UNIT, and
     * uncharged_pins carries them so (capture_activation_pins). */
    std::int64_t  checkpoint_slot = 0, host_arenas = 0, uncharged_pins = 0;
    std::int64_t  checkpoint_store = 0;
    bool          checkpoint_store_fixed = false;
    bool          device_budget = false;   /* the plan figures carry each rank's VRAM budgets */
    HostReading   last;                    /* the last host admission */
    /* BRT W2 G1: the facts bring-up sized the checkpoint store from, read beside the pins above
     * (Windows --plan-only only). Read by checkpoint_bound_inputs, and by capture_checkpoint_pins
     * to check the store, probes and late pin components (W2 G3). */
    bool          checkpoint_facts_read = false;
    std::int64_t  checkpoint_slots_given = 0;  /* --checkpoint-slots as the plan saw it: < 0 auto, else N */
    bool          checkpoint_on_disk = false;  /* --checkpoint-dir given */
    bool          prefix_cache = false;        /* the prefix cache on when the store was sized */
    bool          ppc_job = false;             /* this process is one rank of a PPC job */
    std::int64_t  ranks = 0;                   /* ranks in this process */
    std::int64_t  checkpoint_probed = 0;       /* ranks whose probe planned their slot shard */
    std::int64_t  handoff_pins = -1;           /* a prefill end's handoff pool as planned; -1 not read */
    std::int64_t  kl_pins = -1;                /* the KL logits buffer as planned; -1 not read */
    /* BRT W2 (arena14 C1): KV streaming is possible for this plan (kv_streaming_possible on
     * cfg_), so configure_kv may pin the KV-stream host mirror, which no figure here sizes. Read
     * with the pins above (pins_read covers it); only the state is kept, never a size. */
    bool          kv_stream_possible = false;
    bool          generator_staging_unrecorded = false;
};

/* Program::is_pass_driven covers the six driver branches of Engine::plan. Their device
 * staging says nothing about the full host allocation (inputs plus outputs). Keep this
 * independent of measured batch pins, the checkpoint lump and the device budget. */
template <class Ranks>
void capture_generator_staging(PlanCapture& c, const Ranks& ranks) {
    c.generator_staging_unrecorded = std::any_of(ranks.begin(), ranks.end(), [](const auto& rank) {
        return rank->program.is_pass_driven();
    });
}

/* Whether a plan's settings make KV streaming possible: --kv-resident still set after declare()
 * (which turns it off for an architecture with no streamed path), or a probe that streamed
 * (kv_streams, set by kvstream_cap_probe). A superset of the plans that stream: a ring that turns
 * out to cover the context is counted too, so the answer never says "no mirror" for a plan that
 * pins one. Satisfied by rad::Config; only these two members are read. */
template <class C>
concept KvStreamSettings = requires(const C& c) {
    { c.kv_resident } -> std::convertible_to<std::int64_t>;
    { c.kv_streams } -> std::convertible_to<bool>;
};
template <KvStreamSettings C>
bool kv_streaming_possible(const C& cfg) {
    return static_cast<std::int64_t>(cfg.kv_resident) > 0 || static_cast<bool>(cfg.kv_streams);
}

/* The KV-stream host mirror's state as the capture records it: Unrecorded where KV streaming is
 * possible, and also where the pins were not read (whether it streams is then not known either);
 * NoStream only where the capture read that it is not possible. Never a size. */
inline KvMirror capture_kv_mirror(const PlanCapture& c) {
    return (!c.pins_read || c.kv_stream_possible) ? KvMirror::Unrecorded : KvMirror::NoStream;
}

/* The hb reason code inside host_admit's refusal, read against hb::refusal's own text for each
 * reason of the closed set; "" when the text is none of them. */
inline std::string host_refusal_code(const std::string& why) {
    using R = rad::hb::Reason;
    for (const R r : {R::ProcPinCap, R::PinOverride, R::JobPinLimit, R::HostFloor, R::Commit, R::JobObject,
                      R::PhysicalNow, R::UnknownRam, R::UnknownBudget, R::NoDevices}) {
        const std::string head = rad::hb::refusal(r, "");
        if (why.size() >= head.size() && why.compare(0, head.size(), head) == 0) return rad::hb::reason_code(r);
    }
    return "";
}

/* The resource an hb refusal code names; NotRecorded for a code that names none. */
inline LimitingResource limiting_resource(const std::string& code) {
    if (code == "host-floor" || code == "unknown-ram") return LimitingResource::HostRam;
    if (code == "proc-cap" || code == "pin-override" || code == "unknown-budget") return LimitingResource::PinCap;
    if (code == "commit") return LimitingResource::Commit;
    if (code == "job-object") return LimitingResource::JobObject;
    return LimitingResource::NotRecorded;
}

/* One rank's own card as the VRAM budget read it: RadDeviceProps::vram_bytes and unified, from this
 * process's facts before ppc_fold_facts folds the job's into the least card's (capacity the least,
 * unified only where every card is). The rank and address stay as read; unified memory marks the
 * card integrated, and a card that is not unified keeps the flag identify_devices gave it. */
inline void record_card_budget(CardReading& c, std::int64_t vram_bytes, bool unified) {
    c.vram = vram_bytes;
    if (unified) {
        c.integrated_known = true;
        c.integrated = true;
    }
}

/* The candidate's checkpoint figure (PlanInputs::checkpoint_pins): the pins bring-up makes after the
 * tables that the host admission does not charge, less the activation arenas (their own figure) --
 * the checkpoint store, a prefill end's handoff pool and the KL logits buffer. Known only where
 * proved: none at all (a known 0), or the checkpoint store alone at a fixed count, sized with the
 * settings the busy-card fit left. Anything else (an auto or PPC-agreed store, a handoff pool or KL
 * buffer, a store sized before the fit changed the context or sequences, figures not read or not
 * consistent) is not recorded: the candidate lists it unknown and its pin charge is a lower bound.
 * One slot is never taken for the total, and nothing is estimated.
 *
 * W2 G3: a rank whose probe failed adds nothing to the slot, so a store that may be on reads as 0
 * (or as fewer ranks' shards) while configure_kv still pins every rank's. A known 0 therefore needs
 * the G1 facts read and either the store off by them (the prefix cache off, or a count of 0) or every
 * rank of this process probed; a fixed store needs every rank probed. Facts not read, no rank, or a
 * probe count that is not the ranks' leaves the figure unknown, never a 0 or a part. */
inline PinFigure capture_checkpoint_pins(const PlanCapture& c) {
    if (!c.pins_read || c.host_arenas < 0 || c.checkpoint_store < 0 || c.uncharged_pins < c.host_arenas) return {};
    const bool probed = c.checkpoint_facts_read && c.ranks > 0 && c.checkpoint_probed == c.ranks;
    const bool off = c.checkpoint_facts_read && (!c.prefix_cache || c.checkpoint_slots_given == 0);
    const std::int64_t late = c.uncharged_pins - c.host_arenas;
    if (late == 0) {
        /* A zero lump cannot erase a store or another late pin. With the store enabled,
         * every shard must have been probed and the resulting slot must be empty. */
        if (c.checkpoint_store != 0 || c.handoff_pins != 0 || c.kl_pins != 0) return {};
        return off || (probed && c.checkpoint_slot == 0) ? PinFigure{true, 0} : PinFigure{};
    }
    const FitReading& f = c.fit;
    const bool resized = f.ran && (f.ctx_after != f.ctx_before || f.seqs_after != f.seqs_before);
    if (probed && c.checkpoint_store_fixed && late == c.checkpoint_store && !resized) return {true, late};
    return {};
}

/* ---- BRT W2 (arena14 H1): the host activation arenas as they are pinned ------------------------
 *
 * Bring-up sums each rank's arena_host_bytes, the unrounded high-water mark of its RAD_DOMAIN_HOST
 * buffers, into host_arenas, and that raw sum stays bring-up's own (host_late and everything sized
 * from it are unchanged). Ctx::bind_arena pins a rank's host arena only where its mark is positive,
 * through Arena::init(mark, 0, RAD_MEM_HOST_MAPPED), which allocates align_up(mark, RAD_ALIGN_UNIT)
 * and no scratch (core/runtime/ctx.cpp bind_arena, core/runtime/arena.cpp). The raw sum is therefore
 * under the pins by up to 4095 bytes a rank. The capture records instead what is pinned: each rank's
 * mark rounded up on its own (a zero mark is a zero: no arena is allocated), summed with a check.
 * The uncharged lump moves by the same bytes, so the late pins less the arenas -- the checkpoint
 * store, a handoff pool, the KL buffer -- are exactly the figures they were. */

/* RAD_ALIGN_UNIT (abi/rad_format.h); kept here so this header stays pure, and brt_plan_test and
 * the capture in engine_bringup.cpp static_assert the two agree. */
inline constexpr std::int64_t kHostArenaAlignUnit = 4096;

/* One rank's host arena as Arena::init pins it, from its high-water mark: 0 for 0, else the mark
 * rounded up to the unit. -1 (never a size) for a negative mark or one whose rounding passes int64. */
inline std::int64_t host_arena_pin_bytes(std::int64_t high_water) {
    constexpr std::int64_t u = kHostArenaAlignUnit;
    if (high_water < 0 || high_water > INT64_MAX - (u - 1)) return -1;
    return (high_water + (u - 1)) / u * u;
}

/* Records host_arenas and uncharged_pins from each rank's high-water mark as the plan loop read it
 * (one a rank, `ranks` of them), bring-up's raw sum of those marks and its raw lump (host_late less
 * the batch staging: the checkpoint store, the raw arenas, a handoff pool, the KL buffer). Returns
 * true having recorded the rounded arenas and the lump less the raw arenas plus the rounded ones.
 * Fails closed, returning false with pins_read false and both figures -1, so the candidate lists the
 * pins unknown and its charge a lower bound -- never a measured 0: no rank, a rank's mark not read,
 * a negative mark, a mark or sum past int64, marks that do not add up to bring-up's raw sum, or a
 * lump smaller than the raw arenas. Nothing else in the capture is touched. */
inline bool capture_activation_pins(PlanCapture& c, const std::vector<std::int64_t>& rank_high_water,
                                    std::int64_t ranks, std::int64_t raw_arenas, std::int64_t raw_uncharged) {
    auto fail = [&c] {
        c.pins_read = false;
        c.host_arenas = -1;
        c.uncharged_pins = -1;
        return false;
    };
    if (ranks <= 0 || rank_high_water.size() != static_cast<std::size_t>(ranks)) return fail();
    if (raw_arenas < 0 || raw_uncharged < raw_arenas) return fail();
    std::int64_t raw = 0, pinned = 0;
    for (const std::int64_t mark : rank_high_water) {
        const std::int64_t bytes = host_arena_pin_bytes(mark);
        if (bytes < 0 || raw > INT64_MAX - mark || pinned > INT64_MAX - bytes) return fail();
        raw += mark;
        pinned += bytes;
    }
    if (raw != raw_arenas) return fail();
    const std::int64_t other = raw_uncharged - raw_arenas;
    if (other > INT64_MAX - pinned) return fail();
    c.host_arenas = pinned;
    c.uncharged_pins = other + pinned;
    return true;
}

/* ---- BRT W2 G1: the checkpoint store's reservation bound --------------------------------------
 *
 * A separate, pure, checked helper. capture_checkpoint_pins above (exact or unknown), the plan
 * report built from it, its lower-bound refusal and every legacy figure are unchanged, and nothing
 * here feeds them. It answers one question for one process on one card: at most how many bytes of
 * pinned host memory can configure_kv's in-RAM checkpoint store take, given the slot bring-up
 * measured and the machine's physical RAM. The answer is one of three:
 *
 *   Exact       --checkpoint-slots N in RAM: configure_kv pins slot x N exactly (HostArena::open
 *               pins floor(cap/slot) x slot of cap = slot x N), or refuses the start and pins
 *               nothing; no store (none to snapshot, no prefix cache, N = 0) is an exact 0
 *   UpperBound  --checkpoint-slots auto in RAM: a ceiling, never the store. The count is resolved
 *               after the load from live readings (Engine::size_checkpoint_store), so the store can
 *               be anything from 0 up to the bound
 *   Unknown     everything else, with a reason; bytes and cap_slots are -1, never a 0 that reads as
 *               a grant
 *
 * The auto proof. Engine::size_checkpoint_store calls checkpoint_slots_auto (core/mem/prefix.cpp)
 * with share S = MemTotal / 8 (os::mem_info's total on Windows), so with W = checkpoint_slots_want,
 * F = kCheckpointSlotsFloor (8) and the live room R read after the load:
 *
 *     slots = min( g(W), floor(R/slot) ),   g(W) = min(W, max(floor(S/slot), min(W, F)))
 *
 * R only lowers the count, and g is non-decreasing in W (min and max of non-decreasing terms), so
 * for any proved ceiling W' >= W:  slots <= g(W') <= max(floor(S/slot), F). With no ceiling the
 * second bound applies. cap_slots is that count and bytes is cap_slots x slot, so bytes <= max(S,
 * F x slot); when floor(S/slot) >= F the bound is at most S itself.
 *
 * What the bound assumes, each held by an input that is otherwise Unknown:
 *   A1  the slot configure_kv sums equals the slot the plan measured: every rank's probe planned
 *       its shard (slot_measured) with the calls configure_kv makes, and the busy-card fit changed
 *       neither the context nor the sequences (settings_unchanged). Nothing here proves the slot
 *       is the same under a changed context or sequence count, so a change is Unknown
 *   A2  the MemTotal the sizing reads is ram_total: the machine's physical RAM, read by the same
 *       os::mem_info. If that reading fails the share becomes the live room and no prior bound
 *       holds -- so the binding must cap the count, not only reserve the bytes. The cap is
 *       floor(bytes / slot_live) (checkpoint_live_slot_cap), slot_live being the slot configure_kv
 *       pins (every rank's r->kv.checkpoint_bytes() summed), never cap_slots: cap_slots is counted
 *       in the planned slot, and a larger live slot times cap_slots passes bytes
 *   A3  one process, one rank, no PPC job (a PPC job agrees the least count across ranks)
 *   A4  an in-RAM store and nothing else late: no handoff pool, no KL logits buffer, no disk store
 *
 * The bound is a reservation ceiling for W3's open, computed there again from that open's own
 * capture: a dry plan's figure is never a live grant, and an upper bound is never a realized
 * amount (realize the exact slot x count after the store opens, release the rest). */

/* rad::kCheckpointSlotsFloor (core/mem/prefix.h), the auto store's floor under the share; kept here
 * so this header stays pure, and brt_plan_test static_asserts the two agree. */
inline constexpr std::int64_t kCheckpointBoundFloorSlots = 8;
/* The overflow cap bring-up sizes the planned store under (engine_bringup.cpp ck_cap): a planned
 * store at or past it was capped, so its count is not the store's. */
inline constexpr std::int64_t kCheckpointPlanCap = INT64_MAX / 8;

enum class CheckpointStoreMode { Unread, None, FixedRam, AutoRam, FixedDisk, AutoDisk };
enum class CheckpointBoundKind { Unknown, Exact, UpperBound };

/* The typed inputs, each read, never inferred: */
struct CheckpointBoundInputs {
    CheckpointStoreMode mode = CheckpointStoreMode::Unread;
    bool         consistent = false;           /* the facts agree with each other and with the plan's store */
    bool         one_process_one_card = false; /* A3 */
    bool         slot_measured = false;        /* A1: every rank's probe planned its shard */
    bool         settings_unchanged = false;   /* A1: the fit changed neither context nor sequences */
    std::int64_t slot = -1;                    /* one slot, every rank's shard, bytes */
    std::int64_t count = -1;                   /* FixedRam: N */
    std::int64_t ram_total = -1;               /* A2: physical RAM, bytes; <= 0 not read */
    std::int64_t want_ceiling = -1;            /* a proved ceiling on checkpoint_slots_want; -1 none */
    std::int64_t other_late = -1;              /* A4: handoff pool + KL buffer as planned; -1 not read */
};

struct CheckpointBound {
    CheckpointBoundKind kind = CheckpointBoundKind::Unknown;
    std::int64_t bytes = -1;       /* Exact: the store; UpperBound: its ceiling; Unknown: -1 */
    std::int64_t cap_slots = -1;   /* the most slots the store can hold under this answer; Unknown: -1 */
    std::string  why = "not-read"; /* Unknown: the reason code; "" otherwise */
};

/* The bound from typed inputs. Reason codes: not-read, inconsistent, not-one-process-one-card,
 * slot-not-measured, settings-changed, other-late-pins, disk-store, ram-total-unread, invalid,
 * overflow. */
inline CheckpointBound checkpoint_reservation_bound(const CheckpointBoundInputs& in) {
    using M = CheckpointStoreMode;
    auto unknown = [](const char* why) {
        CheckpointBound b;
        b.why = why;
        return b;
    };
    auto known = [](CheckpointBoundKind kind, std::int64_t slots, std::int64_t bytes) {
        CheckpointBound b;
        b.kind = kind;
        b.cap_slots = slots;
        b.bytes = bytes;
        b.why.clear();
        return b;
    };
    if (in.mode == M::Unread || in.other_late < 0) return unknown("not-read");
    if (!in.consistent) return unknown("inconsistent");
    if (!in.one_process_one_card) return unknown("not-one-process-one-card");
    if (!in.slot_measured) return unknown("slot-not-measured");
    if (!in.settings_unchanged) return unknown("settings-changed");
    if (in.other_late != 0) return unknown("other-late-pins");
    if (in.mode == M::FixedDisk || in.mode == M::AutoDisk) return unknown("disk-store");
    if (in.mode == M::None) return known(CheckpointBoundKind::Exact, 0, 0);
    if (in.slot <= 0) return unknown("invalid");
    if (in.mode == M::FixedRam) {
        if (in.count <= 0) return unknown("invalid");
        /* slot x N below the plan's overflow cap: the planned store was not capped, and the
         * product is defined. */
        if (in.count > (kCheckpointPlanCap - 1) / in.slot) return unknown("overflow");
        return known(CheckpointBoundKind::Exact, in.count, in.count * in.slot);
    }
    if (in.mode != M::AutoRam) return unknown("invalid");
    if (in.ram_total <= 0) return unknown("ram-total-unread");
    if (in.want_ceiling == 0 || in.want_ceiling < -1) return unknown("invalid");
    const std::int64_t share = (in.ram_total / 8) / in.slot;   /* floor(S/slot), S as the sizing takes it */
    const std::int64_t f = kCheckpointBoundFloorSlots;
    std::int64_t cap = std::max(share, f);
    if (in.want_ceiling > 0) cap = std::min(in.want_ceiling, std::max(share, std::min(in.want_ceiling, f)));
    if (cap > INT64_MAX / in.slot) return unknown("overflow");
    return known(CheckpointBoundKind::UpperBound, cap, cap * in.slot);
}

/* The inputs from a Windows --plan-only capture: its own facts and the last host admission's
 * physical RAM reading. `want_ceiling` is a proved ceiling on checkpoint_slots_want where the
 * caller has one; the capture records none. The capture's lump must hold together: the late pins
 * less the arenas are the planned store plus the handoff pool and KL buffer, and the planned store
 * is the one bring-up sizes for the mode (8 slots under auto, N slots for a count; a disk store is
 * Unknown whatever its figure). */
inline CheckpointBoundInputs checkpoint_bound_inputs(const PlanCapture& c, std::int64_t want_ceiling = -1) {
    using M = CheckpointStoreMode;
    CheckpointBoundInputs in;
    if (!c.pins_read || !c.checkpoint_facts_read) return in;
    in.slot = c.checkpoint_slot;
    in.count = c.checkpoint_slots_given >= 0 ? c.checkpoint_slots_given : -1;
    in.ram_total = c.last.taken ? c.last.ram_total : -1;
    in.want_ceiling = want_ceiling;
    in.one_process_one_card = !c.ppc_job && c.ranks == 1;
    in.slot_measured = c.ranks > 0 && c.checkpoint_probed == c.ranks && c.checkpoint_slot >= 0;
    const FitReading& f = c.fit;
    in.settings_unchanged = !(f.ran && (f.ctx_after != f.ctx_before || f.seqs_after != f.seqs_before));
    if (c.handoff_pins >= 0 && c.kl_pins >= 0 && c.handoff_pins <= INT64_MAX - c.kl_pins)
        in.other_late = c.handoff_pins + c.kl_pins;
    if (!c.prefix_cache || c.checkpoint_slot <= 0 || c.checkpoint_slots_given == 0)
        in.mode = M::None;
    else if (c.checkpoint_on_disk)
        in.mode = c.checkpoint_slots_given < 0 ? M::AutoDisk : M::FixedDisk;
    else
        in.mode = c.checkpoint_slots_given < 0 ? M::AutoRam : M::FixedRam;
    std::int64_t planned = -1;
    const std::int64_t s = c.checkpoint_slot;
    if (in.mode == M::None) planned = 0;
    else if (in.mode == M::FixedRam) planned = in.count > kCheckpointPlanCap / s ? kCheckpointPlanCap : s * in.count;
    else if (in.mode == M::AutoRam)
        planned = kCheckpointBoundFloorSlots > kCheckpointPlanCap / s ? kCheckpointPlanCap : s * kCheckpointBoundFloorSlots;
    else planned = c.checkpoint_store;   /* the staging ring; not recomputed, refused as disk-store */
    in.consistent = c.host_arenas >= 0 && c.checkpoint_store >= 0 && in.other_late >= 0 &&
                    c.uncharged_pins >= c.host_arenas && c.checkpoint_store == planned &&
                    c.uncharged_pins - c.host_arenas - c.checkpoint_store == in.other_late;
    return in;
}

/* "" when the capture states the engine's final plan-only verdict, else why not. `admitted` is the
 * figures' own verdict (plan_figures_write: RAD_E_CANCELLED and plan_admitted_). */
inline std::string capture_gap(const PlanCapture& c, bool admitted) {
    if (!c.last.taken) return "no host admission was read";
    if (admitted && !(c.last.ok && c.last.stage == VerdictStage::FromThePlans))
        return "the admitted verdict is not the host admission's from the plans";
    if (!admitted && c.last.ok) return "the refusal came from a check other than the host admission";
    if (!admitted && host_refusal_code(c.last.why).empty()) return "the host admission's refusal names no hb code";
    return "";
}

namespace detail {
inline Fact bytes_fact(std::int64_t v, const char* reason) {
    return v >= 0 ? Fact{true, v, ""} : Fact{false, 0, reason};
}
inline Fact hb_fact(const rad::hb::Bytes& b, const char* unknown_reason) {
    if (b.state == rad::hb::State::Known) return {true, b.v, ""};
    return {false, 0, b.state == rad::hb::State::Unbounded ? "unbounded" : unknown_reason};
}
}  // namespace detail

/* The snapshot the last host admission decided on, with the capture's interval and cards. */
inline SnapshotFacts snapshot_facts(const PlanCapture& c) {
    SnapshotFacts s;
    s.times_known = c.from_unix_ms >= 0 && c.to_unix_ms >= 0;
    if (s.times_known) {
        s.from_unix_ms = c.from_unix_ms;
        s.to_unix_ms = c.to_unix_ms;
    }
    const HostReading& h = c.last;
    s.ram_total = detail::bytes_fact(h.ram_total, "os-memory-query-failed");
    s.ram_available = detail::bytes_fact(h.avail, "os-memory-query-failed");
    s.visible_cards = {true, static_cast<std::int64_t>(h.pins.visible < 0 ? 0 : h.pins.visible), ""};
    s.shared_budget = detail::hb_fact(h.pins.shared_budget, "unknown-budget");
    if (h.pin_cap >= 0) {
        s.proc_pin_cap = {true, h.pin_cap, ""};
    } else {
        const std::string code = rad::hb::reason_code(h.cap.reason);
        s.proc_pin_cap = {false, 0,
                          h.cap.bytes.state == rad::hb::State::Unbounded ? "unbounded"
                          : (code == "unknown-budget" || code == "no-devices") ? code
                                                                               : "unknown-budget"};
    }
    for (const CardReading& r : c.cards) {
        SnapshotCard k;
        k.rank = r.rank;
        k.bdf = r.bdf;
        k.integrated = r.integrated_known ? BoolFact{true, r.integrated, ""} : BoolFact{false, false, "card-not-read"};
        k.vram = r.vram > 0 ? Fact{true, r.vram, ""} : Fact{false, 0, "vram-not-read"};
        k.other_processes = r.others_known && r.others >= 0 ? Fact{true, r.others, ""}
                                                            : Fact{false, 0, "gpu-process-counters-unavailable"};
        k.vram_free = {false, 0, "vram-not-read"};
        s.cards.push_back(std::move(k));
    }
    return s;
}

/* The settings the fit changed that still hold the fit's value: only a key its one call changed,
 * and --expert-ram-mib only while the store it set is still the effective one (fit_ram_store). */
inline std::vector<std::string> fit_keys(const FitReading& f, const SettingsFacts& effective, bool fit_store_now) {
    std::vector<std::string> keys;
    if (f.ran) {
        if (f.ctx_after != f.ctx_before && effective.max_ctx == f.ctx_after) keys.emplace_back("--max-model-len");
        if (f.seqs_after != f.seqs_before && effective.max_seqs == f.seqs_after) keys.emplace_back("--max-num-seqs");
        if (f.store_set && fit_store_now && effective.expert_ram_mib == f.store_mib) keys.emplace_back("--expert-ram-mib");
        if (f.disk_after != f.disk_before && effective.weights_disk_tier == f.disk_after)
            keys.emplace_back("--weights-disk-tier");
    }
    return keys;
}

/* The engine's own verdict, from the last host admission. */
inline EngineVerdict engine_verdict(const PlanCapture& c, bool admitted, const std::string& refusal,
                                    const std::string& notice, const SettingsFacts& effective, bool fit_store_now) {
    EngineVerdict v;
    v.command = c.estimate ? ReportCommand::EstimateGpuMemory : ReportCommand::PlanOnly;
    v.ok = admitted;
    v.stage = c.last.stage;
    if (!admitted) {
        v.code = host_refusal_code(c.last.why);
        v.text = refusal;
        v.limiting = limiting_resource(v.code);
    }
    const HostReading& h = c.last;
    v.charges.known = h.taken;
    v.charges.pinned = h.pins_new;
    v.charges.pageable = h.ram_store + h.relay_scratch;
    v.charges.misc = h.misc;
    v.charges.floor = h.floor;
    /* The host prefix tier can pin even with no checkpoint slots. Its RAM is already
     * in misc, outside both pins_new and the late lump. The capture cannot prove that
     * the tier will open. Keep the admission's charges and mark only the pin subtotal. */
    const bool prefix_may_pin = c.prefix_cache && effective.prefix_cache_mib > 0;
    v.charges.pins_lower_bound = prefix_may_pin || !capture_checkpoint_pins(c).known || c.uncharged_pins > 0 ||
                                  capture_kv_mirror(c) == KvMirror::Unrecorded || c.generator_staging_unrecorded;
    const FitReading& f = c.fit;
    for (const auto& key : fit_keys(f, effective, fit_store_now)) {
        if (key == "--max-model-len") v.fit_changes.push_back({key, f.ctx_before, f.ctx_after});
        if (key == "--max-num-seqs") v.fit_changes.push_back({key, f.seqs_before, f.seqs_after});
        if (key == "--weights-disk-tier") v.fit_changes.push_back({key, f.disk_before, f.disk_after});
        if (key == "--expert-ram-mib") v.fit_changes.push_back({key, 0, f.store_mib});
    }
    // A notice can describe multiple settings. Withhold it if any limit was subsequently replaced.
    if (f.ran && effective.max_ctx == f.ctx_after && effective.max_seqs == f.seqs_after &&
        effective.weights_disk_tier == f.disk_after) {
        v.fit_notice = notice;
        /* The store's drop appends to the fit's notice, past what Desktop shows; an admitted plan
         * that reads from disk keeps its warning. Only the length is read, never the text. */
        if (admitted && notice.size() > kFitNoticeDesktopMax &&
            fit_store_dropped_for_disk(f, effective, fit_store_now))
            v.fit_notice = kFitDiskFallbackNotice;
    }
    return v;
}

/* The machine the last host admission decided on, as a ledger Capacity: its RAM and commit
 * readings and the pin snapshot its cap came from; the job object unbounded, as host_admit sets
 * it (the job-object check is admit_pool_commit's, a separate reference). No card room was read. */
inline Capacity admission_capacity(const HostReading& h, std::uint64_t epoch) {
    Capacity cap;
    cap.machine = h.pins;
    cap.machine.ram_total = rad::hb::reading(h.ram_total);
    cap.machine.ram_avail = rad::hb::reading(h.avail);
    cap.machine.commit_avail = rad::hb::reading(h.commit_avail);
    cap.machine.job_object = rad::hb::Bytes::unbounded();
    cap.machine.process_commit = -1;
    cap.engine_pinned = h.pinned_now;
    cap.lib_pinned = 0;
    cap.epoch = epoch;
    return cap;
}

/* The last host admission as the dry plan's typed record of it (plan.h RecordedAdmission). */
inline RecordedAdmission recorded_admission(const HostReading& h) {
    RecordedAdmission a;
    a.taken = h.taken;
    a.from_the_plans = h.stage == VerdictStage::FromThePlans;
    a.avail = h.avail;
    a.commit_avail = h.commit_avail;
    a.cap = h.cap;
    a.pin_cap = h.pin_cap;
    a.pinned_now = h.pinned_now;
    a.pins = h.pins_new;
    a.ram_store = h.ram_store;
    a.relay_scratch = h.relay_scratch;
    a.misc = h.misc;
    a.floor = h.floor;
    a.ok = h.ok;
    a.why = h.why;
    return a;
}

/* The report for one plan-only process. `view` is the engine's (effective settings, every rank of
 * this process with its plan facts, the recorded figures or null); `admitted`, `refusal` and
 * `notice` are what plan_figures_write writes (plan_fig_.admitted, plan_fig_.refusal) and
 * vram_fit_notice_. */
template <EngineSettings C>
PlanReport plan_capture_report(const PlanCapture& c, const EngineView<C, RankPlanFacts>& view, bool admitted,
                               const std::string& refusal, const std::string& notice, bool fit_store_now,
                               bool host_device, std::int64_t captured_unix_ms) {
    if (const std::string gap = capture_gap(c, admitted); !gap.empty()) {
        PlanReport r;
        r.code = "capture-incomplete";
        r.text = gap;
        return r;
    }
    EngineFacts facts = engine_facts(view);
    facts.has_requested = c.requested_known;
    facts.same_settings = false;
    if (c.requested_known) facts.requested = c.requested;
    const EngineInputs in = engine_inputs(facts);
    const Ledger ledger;
    const Capacity cap = admission_capacity(c.last, ledger.epoch());
    const DryPlan candidate = dry_preflight(ledger, in, cap);
    /* The reference is the engine's own recorded admission, the one that made the plan-only verdict
     * (capture_gap holds that), evaluated at its own stage on its own inputs and planning cap. Not
     * production_reference's plan-only path: that is the first call's formula, and on a verdict
     * from the plans it would be read on the second call's readings. Every plan-only start runs the
     * host admission whatever the device, so host_device does not choose the path here. */
    (void)host_device;
    ReferenceVerdict ref;
    const ReferenceVerdict* reference = nullptr;
    if (in.ok) {
        std::string inconsistent;
        ref = reference_recorded(in.view(), recorded_admission(c.last), cap, {}, &inconsistent);
        if (!inconsistent.empty()) {
            PlanReport r;
            r.code = "inconsistent";
            r.text = "the last host admission's inputs do not give its recorded verdict";
            return r;
        }
        reference = &ref;
    }
    return plan_report_json(facts, candidate, reference, snapshot_facts(c),
                            engine_verdict(c, admitted, refusal, notice, facts.effective, fit_store_now),
                            captured_unix_ms);
}


/* What Engine::plan_report_attach hands over, borrowed for the call: the effective settings (cfg_),
 * each rank of this process with its own settings (rank_cfg_[i]) and plan (ranks_[i]->plan), the
 * plan figures after plan_figures_write set their verdict (plan_fig_), the process's shared pins,
 * the fit's notice and whether the fit's RAM store is still the effective one (fit_ram_store). */
template <EngineSettings C, EnginePlan P>
struct ProducerSide {
    const C*                      effective = nullptr;
    std::vector<int>              rank_index;      /* Rank::index */
    std::vector<const C*>         rank_settings;
    std::vector<const P*>         plans;
    const rad::ppc::PlanFigures*  figures = nullptr;
    std::int64_t                  tower_pins = 0, staging_pins = 0;
    std::string                   notice;
    bool                          fit_store_now = false;
    bool                          host_device = false;
};

/* The engine's report: the view built the way the figures were (a rank the figures record as not
 * planned is handed over as not planned, with no tier figures), then plan_capture_report. Such a
 * rank's RAM-store share is written 0 in the figures, which the conversion would read as a plan made
 * before the fit; the recorded figures are then held back from the conversion and their checks
 * against the verdict and the snapshot are made here instead. */
template <EngineSettings C, EnginePlan P>
PlanReport producer_report(const PlanCapture& c, const ProducerSide<C, P>& e, std::int64_t captured_unix_ms) {
    PlanReport out;
    out.code = "capture-incomplete";
    const rad::ppc::PlanFigures* fig = e.figures;
    const std::size_t n = e.plans.size();
    if (!e.effective || !fig || n == 0 || e.rank_index.size() != n || e.rank_settings.size() != n ||
        fig->ranks.size() != n) {
        out.text = "the ranks, their settings and plans, and the plan figures do not match";
        return out;
    }
    std::vector<RankPlanFacts> plans(n);
    EngineView<C, RankPlanFacts> view;
    view.effective = e.effective;
    view.profile = c.profile_label;
    bool unplanned = false;
    for (std::size_t i = 0; i < n; ++i) {
        const rad::ppc::RankFigures& rf = fig->ranks[i];
        const C* rs = e.rank_settings[i];
        if (!rs || (rf.planned && !e.plans[i])) {
            out.text = "a rank has no settings, or a planned rank no plan";
            return out;
        }
        if (rf.planned) {
            plans[i] = rank_plan_facts(*e.plans[i]);
        } else {
            const std::int64_t mib = static_cast<std::int64_t>(rs->expert_ram_mib);
            if (mib < 0 || mib > (INT64_MAX >> 20)) {
                out.code = "invalid";
                out.text = "a rank's expert-ram-mib is negative or passes int64 in bytes";
                return out;
            }
            plans[i] = unplanned_rank_facts(e.rank_index[i], static_cast<int>(e.effective->tp), mib << 20);
            unplanned = true;
        }
        EngineRank<C, RankPlanFacts> r;
        r.rank = e.rank_index[i];
        r.planned = rf.planned;
        r.settings = rs;
        r.plan = &plans[i];
        for (const CardReading& k : c.cards)
            if (k.rank == r.rank) r.bdf = k.bdf;
        r.selected_bus = c.selected_bus;
        if (c.device_budget)
            r.device = {true, rf.arena_and_scratch_bytes, rf.batch_and_tier_staging_bytes, rf.expert_prefetch_bytes};
        view.ranks.push_back(std::move(r));
    }
    view.tower_pins = e.tower_pins;
    view.staging_pins = e.staging_pins;
    view.generator_staging_unrecorded = c.generator_staging_unrecorded;
    view.relay_scratch = c.last.relay_scratch;   /* exactly what the last admission charged */
    view.recorded = unplanned ? nullptr : fig;
    if (c.pins_read) {
        view.checkpoint_pins = capture_checkpoint_pins(c);
        view.activation_pins = {true, c.host_arenas};
    }
    view.kv_mirror = capture_kv_mirror(c);
    if (unplanned && c.last.taken &&
        (fig->avail != c.last.avail || fig->proc_cap != c.last.pin_cap ||
         (!fig->admitted && fig->refusal.find(c.last.why) == std::string::npos))) {
        out.code = "inconsistent";
        out.text = "the recorded plan figures are not the last host admission's";
        return out;
    }
    return plan_capture_report(c, view, fig->admitted, fig->refusal, e.notice, e.fit_store_now, e.host_device,
                               captured_unix_ms);
}

/* ---- BRT W2 G1: the link from the bound to a grant (cross14.md section 4, P1-1) ----------------
 *
 * Private and pure, for W3's open only. Nothing in the engine, dry_plan, to_request, the plan report
 * or the producer calls it, and PlanCapture is filled under --plan-only alone, so until W3 fills the
 * same facts on the live path it is fed by host tests only. It turns the one request the ledger
 * refuses for want of the automatic store's figure into one it can grant with that store charged
 * as a tagged upper bound (ledger.h, CHECKPOINT BOUND), and does nothing else.
 *
 * It takes no figure on trust. The bound is computed again here from the capture's own typed facts
 * (checkpoint_bound_inputs with no want ceiling: the capture records none, so it is -1 always). A
 * byte count, a CheckpointBound, a want, a dry plan or a plan report is never an input. The request
 * is built again by to_request from `in`, the PlanInputs made from the same capture. Nothing the
 * caller holds changes: `c` and `in` are only read, and a refusal returns no request at all (ok
 * false, an empty Request, a reason code), so a failed conversion has no effect and the original
 * dry plan and report are never touched.
 *
 * One case only is tagged: one process with one rank and the automatic in-RAM store (an UpperBound
 * above 0), with exactly checkpoint_pins missing from the request and every other figure recorded.
 * Refused, with `why`, in this order:
 *   kv-stream-unknown  `kv` is not stated (LinkKvStream::Unknown, its value-initialized default, or
 *                      a value outside the enum). A streamed KV group's host mirror is in no plan
 *                      figure (cross14 P2-5, arena14 C1), so its absence is confirmed, never assumed
 *   kv-stream          the caller, capture or inputs indicate a possible uncharged mirror
 *   stale-reading      the capture's last host admission is not its final one (not taken, or not
 *                      the admission from the plans), or its reading interval is not known and ordered
 *   bound-unknown      the bound is Unknown (its own reason in `bound.why`)
 *   not-auto-ram       the bound is Exact (a fixed count, or no store) or not above 0: an exact store
 *                      reaches the request as a known checkpoint_pins, and is never tagged as well
 *   double-charge      the store is already in the pins (the request's checkpoint figure is known,
 *                      or the capture's is), or the rank already carries a tagged bound
 *   inconsistent       the request's arena figure is not the capture's
 *   request-refused    to_request refused the inputs (`text`: its code and text)
 *   not-single-rank    the request is not exactly one rank
 *   not-only-checkpoint-missing  the capture lacks generator staging or the request is not a
 *                                lower bound for checkpoint_pins alone
 *   overflow           the rank's pins and the bound pass int64
 *   inconsistent       the ordinary charges disagree with the final host admission
 *   other-missing      tagged, the request would still be incomplete (incomplete_request: a rank's
 *                      committed VRAM not recorded)
 * When every check holds it copies the request and makes exactly three changes: the rank's
 * checkpoint_pin_bound = bound.bytes, "checkpoint_pins" out of pins_unrecorded, and
 * pins_lower_bound false.
 *
 * The W3 caller, for the record (not implemented here): dry_plan on the open's own fresh capture;
 * this link on that capture and those inputs, with `kv` from the capture's KV-stream fact; then
 * Host::admit_live(sid, tag.request, src, plan.generation); the engine caps the automatic count at
 * checkpoint_live_slot_cap(tag.bound.bytes, slot_live), which only lowers it; after the store opens
 * (or the decision to open none), Host::reconcile_checkpoint_bound with Known(the store's cap_bytes,
 * or 0) under event "checkpoint-store"; a refused reconcile fails the start, then rolls it back. */

/* Whether any KV group of this process streams (a host mirror no plan figure carries). Unknown is
 * the default and is never read as Absent. */
enum class LinkKvStream : std::uint8_t { Unknown = 0, Absent, Present };

struct CheckpointBoundTag {
    bool            ok = false;
    std::string     why = "not-tagged";   /* "" when tagged, else the reason code above */
    std::string     text;                 /* request-refused: to_request's code and text */
    CheckpointBound bound;                /* the bound computed from the capture, whatever the verdict */
    Request         request;              /* the tagged copy when ok; an empty Request otherwise */
};

inline CheckpointBoundTag tag_checkpoint_bound(const PlanCapture& c, const PlanInputs& in, LinkKvStream kv) {
    CheckpointBoundTag t;
    const auto refuse = [&t](const char* why) {
        t.why = why;
        return t;
    };
    const CheckpointBoundInputs facts = checkpoint_bound_inputs(c);   /* want -1: none is proved */
    t.bound = checkpoint_reservation_bound(facts);
    if (kv == LinkKvStream::Present || c.kv_stream_possible || in.kv_mirror != KvMirror::NoStream)
        return refuse("kv-stream");
    if (kv != LinkKvStream::Absent || !c.pins_read) return refuse("kv-stream-unknown");
    if (!c.last.taken || c.last.stage != VerdictStage::FromThePlans || c.from_unix_ms < 0 ||
        c.to_unix_ms < c.from_unix_ms)
        return refuse("stale-reading");
    if (t.bound.kind == CheckpointBoundKind::Unknown) return refuse("bound-unknown");
    if (t.bound.kind != CheckpointBoundKind::UpperBound || t.bound.bytes <= 0 ||
        facts.mode != CheckpointStoreMode::AutoRam)
        return refuse("not-auto-ram");
    if (in.checkpoint_pins.known || capture_checkpoint_pins(c).known) return refuse("double-charge");
    if (in.activation_pins.known && in.activation_pins.bytes != c.host_arenas) return refuse("inconsistent");
    DryPlan built;
    if (!to_request(in, &built)) {
        t.text = built.code + ": " + built.text;
        return refuse("request-refused");
    }
    Request req = std::move(built.request);
    if (req.ranks.size() != 1) return refuse("not-single-rank");
    if (c.generator_staging_unrecorded || !req.pins_lower_bound ||
        req.pins_unrecorded != std::vector<std::string>{"checkpoint_pins"})
        return refuse("not-only-checkpoint-missing");
    RankNeed& rank = req.ranks.front();
    if (rank.checkpoint_pin_bound != 0) return refuse("double-charge");
    if (rank.pinned > INT64_MAX - t.bound.bytes) return refuse("overflow");
    /* Match the four charges of reference_recorded at FromThePlans. The candidate
     * moves the prefix tier from misc to pins, adds arenas and may reserve more
     * than the allocated store. Compare the original components, before tagging.
     * to_request checked nonnegative inputs. Guard subtraction to avoid overflow. */
    const HostReading& h = c.last;
    const auto& f = *in.figures;
    if (h.pins_new < f.pins || h.pins_new - f.pins != in.staging_pins ||
        h.misc < rank.misc || h.misc - rank.misc != f.prefix_tier ||
        h.ram_store != built.store_planned || h.relay_scratch != in.relay_scratch)
        return refuse("inconsistent");
    rank.checkpoint_pin_bound = t.bound.bytes;
    req.pins_unrecorded.clear();
    req.pins_lower_bound = false;
    if (incomplete_request(req, nullptr)) return refuse("other-missing");
    t.ok = true;
    t.why.clear();
    t.request = std::move(req);
    return t;
}

/* The most store slots the binding may open under a granted bound: floor(bound_bytes / slot_live),
 * slot_live being the slot configure_kv pins (every rank's r->kv.checkpoint_bytes() summed), never
 * the planned slot. CheckpointBound::cap_slots is counted in the planned slot; with a larger live
 * slot, cap_slots x slot_live passes the bound and the reconcile refuses only after the store is
 * pinned (cross14 P2-3: a 600 MiB planned slot and a 3 GiB share give 8 x 600 MiB = 5,033,164,800
 * bytes; a 700 MiB live slot gives 6 here, where 8 x 700 MiB = 5,872,025,600 bytes would pass it).
 * It only lowers the engine's own count: the store opens at the smaller of the two. -1 when either
 * figure is not a size (bound_bytes < 0, slot_live <= 0): no cap is derived from it. */
inline std::int64_t checkpoint_live_slot_cap(std::int64_t bound_bytes, std::int64_t slot_live) {
    if (bound_bytes < 0 || slot_live <= 0) return -1;
    return bound_bytes / slot_live;
}

}  // namespace brl::brt
