/* plan.h -- Brilliance Runtime (BRT) W2: the dry plan, from the engine's own plan figures.
 *
 * A typed adapter from
 * what the engine already computes before it pins anything -- the --plan-only figures
 * (core/ppc/advise.h, PlanFigures and its RankFigures, filled by Engine bring-up) and the rank to
 * card selection -- to a ledger Request, and the ledger's plan() on a captured Capacity. A dry
 * plan reserves nothing and grants nothing: only Ledger::reserve() (in a host, Host::admit_live)
 * admits, on a fresh reading.
 *
 * WHAT IS CHARGED, ONCE. The figures carry budgets and, inside them, where the routed experts
 * landed. Only the budgets are charged; the per-tier expert bytes are reported, never added:
 *
 *   pinned    each rank's pinned pool (RankFigures::pool_budget), plus the pins made once a process
 *             (PlanFigures::pins less the ranks' pools: the shared vision towers), the shared
 *             batch staging (the engine's late_step_host_bytes_), the prefix cache's host tier
 *             (PlanFigures::prefix_tier), and the checkpoint slots' and host activation arenas'
 *             pins when recorded (PlanInputs::checkpoint_pins, activation_pins), on the first
 *             rank's line. Each once: the prefix tier is pinned (MEMORY-MANAGEMENT 3.1), so it
 *             counts against the pin cap, the PPC job's pin room and the job object, and is not
 *             misc. A checkpoint or arena figure not recorded is listed unknown and the pin charge
 *             is a lower bound (DryPlan::pins_lower_bound); the verdict is never wider for it. The
 *             flag travels in the Request (Request::pins_lower_bound), so the dry plan still
 *             decides on the pins it has, and Ledger::reserve and Host::admit_live (and the
 *             test-only snapshot grant, HostTestAccess) refuse the request (incomplete-request).
 *             Recorded as a known 0 is not a lower bound. The KV-stream host mirror has no figure
 *             at all: where KV streaming is possible (PlanInputs::kv_mirror Unrecorded) it is listed
 *             unknown (kv_mirror_pins) and the pin charge is a lower bound the same way, with no
 *             bytes charged or inferred for it. The same applies to generator_staging_pins:
 *             driver host inputs and outputs are unmeasured, separate from batch staging
 *   pageable  each rank's share of the RAM store (RankFigures::ram_budget), the rest of the store
 *             and the relayout inputs, on the first rank's line. The store is charged once, at the
 *             largest of three totals: its budget (PlanFigures::ram_store, the engine's admission
 *             "before the pools"), the ranks' shares, and the store the ranks' plans allocate (the
 *             sum of PlanInputs::store, each rank's Plan::ram_bytes, what the admission "from the
 *             plans" charges). So neither of the engine's two admissions is undercharged, and the
 *             planned store is never added on top of its budget
 *   misc      the loader and system allowance (kHostMiscAllowance), on the first rank's line
 *   vram      each rank's weights pool, KV budget, arena and scratch, batch and tier staging and
 *             expert prefetch, on its selected card -- when the figures recorded them (one card,
 *             on a device) or the rank's PlanInputs::vram entry records them (a recorded 0
 *             included); otherwise the rank's VRAM is listed unknown (vram-figures-not-recorded),
 *             never read as 0, and the request carries it (RankNeed::vram_committed_known false,
 *             DryPlan::vram_unrecorded): the dry plan decides the rest with no card checked for
 *             that rank, and Ledger::reserve, the test snapshot grant and Host::admit_live refuse the
 *             request (incomplete-request), the live path before any reading. This holds for every
 *             rank of a multi-rank plan: one unrecorded rank refuses the whole grant
 *   pools     each rank's weights pool and KV budget as a commit charge (Kind::VramPools), the
 *             figure admit_pool_commit charges against a Windows job object when the pools are
 *             hipMalloc memory: the rank's PlanInputs::vram_pools entry, else the recorded
 *             weights_pool_bytes + kv_budget_bytes. Not the card's room. Not recorded, it is listed
 *             unknown, and the ledger refuses it under a binding job object unless the capacity
 *             says the pools are virtual memory
 *
 *   tiers     routed-expert bytes on VRAM, the pinned pool, the RAM store, the drive and the
 *             mapping (RankFigures::vram/pool/ram/drive/mapped) are inside the weights pool, the
 *             pinned pool and the RAM store already: reported per rank, charged nowhere
 *
 * THE STORE'S SIZE IS NOT ITS EXPERTS. RankFigures::ram is Plan::expert_tiers().b[2]: the payload of
 * the routed experts the store holds (expert >= 0), unaligned. What the plan allocates, and what the
 * engine's second admission charges, is Plan::ram_bytes (Planner::hold_in_ram): every held
 * conditional unit of a layer, routed expert or not, each rounded up to RAD_ALIGN_UNIT. The two are
 * kept apart: TierCost::tier_ram and DryPlan::store_experts report the payload, TierCost::store_bytes
 * and DryPlan::store_planned the allocation. The allocation comes only from PlanInputs::store, never
 * from the figures (whose wire form, plan_figures_json, does not carry it). A planned rank without
 * one is refused `store-unknown` before the ledger is asked, and reference_from_plans() is not
 * comparable: an unrecorded size is never read as 0 or as the payload. Read each rank's size after
 * bring-up's admission "from the plans" returns: under the busy-card fallback a refused store is
 * declined there (drop_fit_expert_ram sets Plan::ram_bytes to 0) and the front rank's
 * RankFigures::ram is folded into the drive, so the size and the figures then say the same thing.
 *
 * THE REFERENCES. reference() is today's decision on the same inputs: the engine's own host
 * admission (core/place/host_admit.h, host_admit, as expert_tier_admission builds it) on the same
 * snapshot, with the same planning cap. reference_from_plans() is the engine's second call, with the
 * store the ranks planned in place of its budget. Both set the job object unbounded, as host_admit
 * does, and charge the prefix tier as misc, as expert_tier_admission does: they are kept exactly as
 * the engine calls them. But the engine makes those calls only on some starts (engine_bringup.cpp,
 * `if (expert_tiers || cfg_.plan_only)`): reference() is the decision of a --plan-only run and of a
 * start with expert tiers, never of a dense production start. production_reference() is the
 * production start's own host-memory decision, by path (THE PRODUCTION PATH, below).
 * reference_job() is the engine's job-object check (core/engine_bringup.cpp
 * admit_pool_commit, win/os/job_limit.h job_limit_verdict): the binding limit, this process's
 * private commit, every rank's pools when they are hipMalloc memory, and the pins (pools, towers,
 * batch staging and prefix tier). compare() puts a reference and the candidate side by side and
 * names any difference; brt_plan_test holds them equal on dense and MoE spill snapshots.
 *
 * KNOWN DIFFERENCES, each one-sided: the candidate never admits what a comparable reference refuses.
 *   vram        the candidate checks committed VRAM per card; no reference has a VRAM admission.
 *               A card the dry plan cannot verify (no card selected, a reading missing, Unknown,
 *               Unbounded, negative or given twice) is listed unknown as cards[pci-bus:N].vram_free
 *               or cards[unidentified].vram_free with the ledger's reason, and the rest is decided;
 *               reserve() refuses committed VRAM on any such card
 *   job object  the host references set it unbounded, so a candidate job-object refusal differs
 *               from them by design. Against reference_job the candidate agrees when the capacity's
 *               pool backing is the engine's; with PoolBacking::Unknown it charges the pools as
 *               hipMalloc (the stricter verdict). It also charges what the process already holds
 *               and has not allocated (other sessions' pools and pins), and refuses pools not
 *               recorded; the reference sees one start alone. The PPC job's pin room has no
 *               reference here (the PINS agreement, hb::admit_job)
 *   prefix tier the candidate charges it as pinned, host_admit as misc: the same host RAM and
 *               commit, so the floor and commit verdicts agree, but the candidate's pin cap holds it
 *               too and may refuse [proc-cap] where the reference admits (or name proc-cap where
 *               both refuse and the reference names the floor). reference_job charges it as pins,
 *               as the candidate does
 *   other pins  recorded checkpoint slots and host activation arenas are charged as pins; no
 *               reference has them. Nor has any the KV-stream mirror: where it is unrecorded the
 *               verdict is the same as without it, and only the grant refuses (incomplete-request)
 *   library     none left: both charge a kernel library's pins in full (the ledger keeps the live
 *               pin path's 2 GiB allowance only as a second, never wider, verdict)
 *   unbounded   an unbounded RAM or commit reading, or figures past int64, have no reference form:
 *               reference() says not comparable instead of guessing
 *   store       the candidate charges the largest of the store's budget, the ranks' shares and the
 *               allocated store; each reference charges one of them. Without every rank's allocated
 *               size the candidate refuses and the second reference is not comparable
 *   allowance   the candidate charges the loader and system allowance (kHostMiscAllowance, 8 GiB)
 *               beside the 6 GiB floor on every plan, dense or not. reference() charges the same,
 *               but production charges it only where it runs expert_tier_admission (expert tiers,
 *               or --plan-only). A dense production start makes no host-RAM admission of its peak at
 *               all: at most the batch staging's lockable_room (staging only), else nothing. So on a
 *               dense load the candidate is stricter than production by the allowance, the floor and
 *               the pins and RAM it charges: with nothing else to charge, it refuses [host-floor]
 *               below 14 GiB Available (13 GiB refuses), where production starts the load with no
 *               check. Kept on purpose -- no guard is relaxed to match an absent check -- and said
 *               by production_reference() and compare(), never shown as production admitting
 *   vram unrec. committed VRAM not recorded for a rank (no device figures: every rank of a
 *               multi-card or host-device start) is never read as 0: the dry plan lists it and the
 *               grant refuses it (incomplete-request). No reference reads VRAM, so this is
 *               one-sided too: production starts such a load with no VRAM admission
 *
 * THE PRODUCTION PATH (production_reference). Which host-memory check a real start makes, from
 * engine_bringup.cpp, on the same snapshot:
 *   host-admission  --plan-only, or expert tiers (--weights-file-relayout, --expert-ram-mib > 0):
 *                   expert_tier_admission "before the pools" (reference()); a start that loads
 *                   (not --plan-only) with expert tiers runs it again "from the plans"
 *                   (reference_from_plans()), and both must admit. Expert tiers are read from the
 *                   inputs: PlanInputs::relay_scratch > 0, which the engine sets exactly then
 *   staging-only    a dense start, not --plan-only, on a device, with batch staging pins: the
 *                   staging's lockable_room before the pools -- Available less the pools and towers
 *                   still to pin (PlanFigures::pins) and the floor must hold the staging, and the
 *                   planning cap less every live pin and the pools must hold it. Nothing else: no
 *                   allowance, no prefix tier, no commit check
 *   none            a dense start, not --plan-only, with no batch staging or on the host device:
 *                   no host-memory check of the load. The verdict is `checked` false: neither an
 *                   admission nor a refusal, and compare() says so
 * Every path also runs the job-object check (reference_job), and Fleet keeps its own 8 GiB load
 * floor outside the engine; neither is part of production_reference. A busy-card fit whose store
 * the first admission declined (drop_fit_expert_ram) is a dense start afterwards: give the figures
 * read after that decision, as engine_inputs requires.
 *
 * FROM THE ENGINE'S OWN TYPES (engine_inputs, below). PlanInputs borrows its figures and the engine
 * fills them only under --plan-only, so a production caller converts what it already holds instead:
 * the settings as launched and as resolved (rad::Config), each rank's own settings and plan
 * (rank_cfg_[i], ranks_[i]->plan, a rad::Plan), the card each rank's device sits on, and the
 * process's shared pins. engine_inputs builds the figures the way bring-up builds plan_fig_, checks
 * the inputs against each other, and returns an owning EngineInputs whose view() is the PlanInputs.
 * This header does not include rad_core.h or place/planner.h (brl_brt has no core or abi include
 * path): the view is a template over the two types, constrained to the members it reads, and every
 * decision is made in plan.cpp on plain values.
 *
 *   settings   requested (as launched, before any fit) against effective (after the busy-card fit
 *              and its drop), for each setting the plan reads, with the source the effective
 *              Config::given names. Credentials and paths are never read: the identity is the
 *              model's file name or repository id, its revision, the served name and a profile label
 *   cards      each rank's PCI address, as dev_pci_address returns it ("0000:03:00.0"), read
 *              strictly: another form, another PCI domain or no address leaves the card unknown
 *              (-1, with the reason), never guessed. Two ranks on one bus are refused, and so is a
 *              bus that differs from the one the launcher selected
 *   store      each rank's Plan::ram_bytes, read after the second admission's fit decision. A plan
 *              whose ram_budget is not its rank's expert-ram-mib was read before that decision
 *              (or another rank's) and is refused, never charged
 *   recorded   under --plan-only, the engine's own plan_fig_ is compared field by field with what
 *              the view builds; any difference is refused. Its VRAM budgets are taken when the view
 *              has none of its own
 *   pools      each rank's vram_weights_mib + vram_kv_mib from its own settings, on every layout,
 *              as admit_pool_commit reads rank_cfg_
 *   pins       the full checkpoint store and other late pins, separate from activation arenas
 *              as supplied by the view. Missing figures stay unknown. The KV-stream mirror's state
 *              (EngineView::kv_mirror) is carried as given, a value outside KvMirror refused
 *   vram       each rank whose DeviceFigures are known gets a recorded committed-VRAM entry (the
 *              sum of its settings' weights pool and KV budget and its device figures), so a rank
 *              of a multi-card layout, or one that commits nothing, is recorded, a 0 included. A
 *              rank without them stays not recorded unless the engine's recorded figures carry it
 *
 * Pure: no lock, clock, OS call, HIP or file. Used by Windows plan-only reporting.
 */
#pragma once

#include <concepts>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "brt/ledger.h"
#include "os/job_limit.h"
#include "../../core/ppc/advise.h"

namespace brl::brt {

/* A layout: one process for every card ("one") or one rank process of a job ("ppc"), the model's
 * tensor-parallel width, and the ranks this process holds. */
struct Layout {
    std::string shape;
    int         world = 0;
    int         ranks = 0;
};

/* The selection: which card (PCI bus, pci-bus:N) each rank of this process runs on. */
struct SelectedRank {
    int rank = 0;
    int card = -1;   /* -1: not selected or not read */
};

/* One rank's RAM store as its plan allocates it: Plan::ram_bytes, read from the rank's own plan
 * (ranks_[i]->plan) beside the figures. `known` false, or no entry for the rank, means not recorded;
 * `bytes` then means nothing. A dense plan records `known` with 0 bytes. */
struct StoreSize {
    int          rank = 0;
    bool         known = false;
    std::int64_t bytes = 0;
};

/* One rank's card pools as a commit charge: its weights pool and KV budget (rank_cfg_[i]
 * vram_weights_mib + vram_kv_mib, in bytes), what admit_pool_commit charges against a job object.
 * `known` false, or no entry, falls back to the recorded figures, else not recorded. A known entry
 * must equal the recorded weights pool and KV budget; with no weights pool recorded, it must be at
 * least the recorded KV budget (invalid otherwise). */
struct VramPools {
    int          rank = 0;
    bool         known = false;
    std::int64_t bytes = 0;
};

/* One rank's committed VRAM on its card when the figures do not record it (RankFigures carry VRAM
 * budgets only on one card, on a device): the sum of its weights pool, KV budget, arena and
 * scratch, batch and tier staging and expert prefetch, as bring-up's device figures give them.
 * `known` true with 0 bytes is a recorded zero (the rank commits no VRAM: no card is asked for it);
 * `known` false, or no entry for the rank, is not recorded, never read as 0. When the figures do
 * record the rank's VRAM, a known entry must say the same total. An unknown entry carries zero
 * bytes. A total must cover any recorded components and card pools. */
struct VramFigure {
    int          rank = 0;
    bool         known = false;
    std::int64_t bytes = 0;
};

/* A process's pins the figures do not carry. `known` false means not recorded (listed unknown, the
 * pin charge then a lower bound); known with 0 bytes means none. */
struct PinFigure {
    bool         known = false;
    std::int64_t bytes = 0;
};

/* The KV-stream host mirror (--kv-resident; arena14 C1). configure_kv pins it after the plan, for
 * every streamed group on every rank (KVStreamStore::alloc, sized with the settings after the fit),
 * and no plan figure sizes it. So it is a state, never a size: no byte count is carried, and none
 * can be inferred or read as a recorded 0.
 *   NoStream    KV streaming is not possible for this plan (--kv-resident off, or turned off for an
 *               architecture with no streamed path): configure_kv pins no mirror. What a plan
 *               without KV streaming says, and the default
 *   Unrecorded  KV streaming is possible: a mirror may be pinned and its size is not recorded. Listed
 *               unknown (kv_mirror_pins, pin-not-recorded), the pin charge a lower bound
 *               (DryPlan::pins_lower_bound) and named in Request::pins_unrecorded, so Ledger::reserve
 *               and Host::admit_live refuse the request (incomplete-request). The checkpoint and arena
 *               figures are unaffected: complete ones stay complete, and only the mirror is unknown
 * Any other value is refused (invalid). */
enum class KvMirror { NoStream, Unrecorded };

struct PlanInputs {
    const rad::ppc::PlanFigures* figures = nullptr;   /* the engine's plan figures (plan_fig_) */
    Layout                       requested;           /* what the launch asked for; ranks 0: any */
    std::vector<SelectedRank>    cards;
    std::int64_t staging_pins = 0;    /* shared batch staging pins (late_step_host_bytes_) */
    std::int64_t relay_scratch = 0;   /* relay_scratch_bound(tp) with expert tiers, else 0 */
    std::vector<StoreSize> store;     /* each rank's allocated RAM store; not in the figures' wire form */
    std::vector<VramPools> vram_pools;   /* each rank's card pools; recorded figures carry them on one card */
    std::vector<VramFigure> vram;     /* each rank's committed VRAM where the figures carry none */
    PinFigure    checkpoint_pins;     /* complete checkpoint store and other late pins outside the arenas
                                       * (excludes the KV-stream mirror and driver staging) */
    PinFigure    activation_pins;     /* the ranks' host activation arenas (bring-up's host_arenas) */
    KvMirror     kv_mirror = KvMirror::NoStream;   /* the KV-stream host mirror: never sized */
    bool         generator_staging_unrecorded = false;   /* host pins outside staging_pins */
};

/* One rank's costs: what is charged, by kind, and the routed-expert bytes by tier, uncharged.
 * `store_bytes` is the rank's allocated RAM store (PlanInputs::store) when `store_known`; tier_ram is
 * the routed-expert payload inside it. Neither is charged on this line: the store is charged once,
 * as DryPlan::store_charged. */
struct TierCost {
    int          rank = 0;
    int          card = -1;
    std::int64_t pinned = 0, pageable = 0, misc = 0, vram_committed = 0;
    std::int64_t tier_vram = 0, tier_pool = 0, tier_ram = 0, tier_drive = 0, tier_mapped = 0;
    bool         vram_known = false;
    std::int64_t store_bytes = 0;
    bool         store_known = false;
    std::int64_t vram_pools = 0;   /* the card pools' commit charge (RankNeed::vram_pools) */
    bool         vram_pools_known = false;
};

struct Unknown {
    std::string field;
    std::string reason;
};

/* The dry plan. `ok` and `code`/`text` are the candidate's verdict: the adapter's own refusals
 * (no-figures, not-planned, layout-mismatch, invalid, overflow, store-unknown) before the ledger is
 * asked, else the ledger's plan() codes. `generation` and `epoch` are the ledger's at planning: hand `generation`
 * to reserve() so a plan older than the ledger is revalidated. */
struct DryPlan {
    bool                  ok = false;
    std::string           code;
    std::string           text;
    Layout                requested;
    Layout                effective;
    bool                  layout_changed = false;   /* effective shape or rank count differs */
    std::vector<TierCost> tiers;
    std::int64_t          process_pins = 0;   /* pins made once a process, on the first line */
    std::int64_t          store_budget = 0;    /* PlanFigures::ram_store */
    std::int64_t          store_planned = 0;   /* the sum of PlanInputs::store (allocated), when known */
    bool                  store_planned_known = false;   /* every rank's allocation recorded */
    std::int64_t          store_experts = 0;   /* the sum of RankFigures::ram (expert payload), reported */
    std::int64_t          store_charged = 0;   /* the largest of budget, shares and planned, once */
    bool                  pins_lower_bound = false;   /* a checkpoint, arena, KV-stream mirror or
                                                       * generator staging pin was not recorded;
                                                       * carried as request.pins_lower_bound (with
                                                       * request.pins_unrecorded), so the plan still
                                                       * decides but reserve() refuses the request */
    std::vector<int>      vram_unrecorded;    /* ranks whose committed VRAM is not recorded, in the
                                               * figures' order; carried per rank as
                                               * RankNeed::vram_committed_known false, so the plan
                                               * still decides (no card checked for them) but
                                               * reserve() and admit_live() refuse the request */
    Request               request;
    Admission             admission;          /* the ledger's plan(); id is always 0 */
    std::uint64_t         generation = 0;
    std::uint64_t         epoch = 0;
    std::vector<Unknown>  unknowns;
};

/* The figures to a Request, with the per-rank costs and the unknowns. False, with plan->code and
 * plan->text, when the figures cannot be charged; nothing is asked of the ledger then. */
bool to_request(const PlanInputs& in, DryPlan* plan);

/* to_request, then Ledger::plan on `snapshot`. Reserves nothing: the ledger's generation, epoch and
 * totals are the same after the call. */
DryPlan dry_plan(const Ledger& ledger, SessionId session, const PlanInputs& in, const Capacity& snapshot,
                 const rad::hb::Policy& policy = {});

/* The dry preflight: to_request, then Ledger::preflight on `snapshot` -- dry_plan as an Open session
 * of `ledger` would get it, with no session. For an estimate shown before any load (Desktop, the
 * launcher, the advisor), so that it leaves no session record behind: the ledger's sessions,
 * reservations, generation, epoch and totals are the same after the call. It grants nothing; its
 * request is granted only through an Open session (Host::admit_live). */
DryPlan dry_preflight(const Ledger& ledger, const PlanInputs& in, const Capacity& snapshot,
                      const rad::hb::Policy& policy = {});

/* Today's decision on the same inputs and snapshot (place/host_admit.h). `code` is the hb reason
 * code of a refusal ("" when admitted); `comparable` is false, with `why`, when the inputs hold
 * something the reference cannot express (an unbounded RAM or commit reading, a negative figure, or
 * a sum past int64, which host_admit would wrap). Every live pin is the reference's pinned_now. */
struct ReferenceVerdict {
    bool         comparable = true;
    bool         ok = false;
    std::string  code;
    std::string  why;
    std::int64_t peak = 0;
    /* false: the path decided makes no host-memory check of this load (production_reference's
     * "none"). `ok` is then false and `code` "": it neither admitted nor refused anything, and
     * compare() never counts it as either. True for every other verdict. */
    bool         checked = true;
    std::string  path;   /* production_reference: "host-admission", "staging-only" or "none"; "" otherwise */
};
ReferenceVerdict reference(const PlanInputs& in, const Capacity& snapshot, const rad::hb::Policy& policy = {});
/* The engine's second admission, "from the plans" (engine_bringup.cpp admit_tiers, engine_load.cpp
 * before the RAM store): the same, with the store the ranks' plans allocate (the sum of
 * PlanInputs::store, Plan::ram_bytes) in place of the store's budget. Not comparable when any
 * rank's allocation is not recorded, negative, or the sum passes int64. */
ReferenceVerdict reference_from_plans(const PlanInputs& in, const Capacity& snapshot,
                                      const rad::hb::Policy& policy = {});
/* The engine's job-object check (engine_bringup.cpp admit_pool_commit): job_limit_verdict(limit,
 * snapshot.machine.process_commit, vram, pins, vram_charged), with `vram` every rank's pools
 * (PlanInputs::vram_pools, else the recorded figures) and `pins` the figures' pools and towers, the
 * batch staging and the prefix tier. `vram_charged` is the engine's !VMem::supported(). Not
 * comparable when the snapshot's job object is not `limit`'s binding one, when the snapshot's pool
 * backing is known and says otherwise than `vram_charged`, when charged pools are not recorded, or
 * when a figure is negative or a sum passes int64. `peak` is what the start commits: pins, and the
 * pools when charged. */
ReferenceVerdict reference_job(const PlanInputs& in, const rad::JobMemoryLimit& limit, const Capacity& snapshot,
                               bool vram_charged);

/* How the start being compared was launched, beyond what the inputs say (THE PRODUCTION PATH). */
struct ProductionStart {
    bool plan_only = false;     /* --plan-only: the host admission runs whatever the layout */
    bool host_device = false;   /* device_is_host(): a dense start skips the staging check */
};

/* The production start's own host-memory decision on the same inputs and snapshot, by the path
 * engine_bringup.cpp takes (THE PRODUCTION PATH): `path` names it. host-admission is reference(),
 * and for a loading start with expert tiers also reference_from_plans() (the first refusal, else
 * admitted; not comparable when either is). staging-only is lockable_room's two checks for the
 * batch staging, with hb's refusal codes (host-floor, unknown-ram, the planning cap's reason).
 * none is `checked` false. Not comparable on an unbounded RAM reading, a negative figure, a sum
 * past int64, or a RAM store without the relayout scratch (inputs that cannot say which path the
 * engine takes). */
ReferenceVerdict production_reference(const PlanInputs& in, const ProductionStart& start, const Capacity& snapshot,
                                      const rad::hb::Policy& policy = {});

/* One host admission as the engine ran it (engine_bringup.cpp expert_tier_admission, traced on
 * Windows under --plan-only with a plan report): host_admit's inputs as that call read and charged
 * them, the planning cap it was handed, its verdict, and which of the engine's two calls it was.
 * Copied from the engine's own trace (plan_capture.h HostReading), never rebuilt from the figures. */
struct RecordedAdmission {
    bool          taken = false;
    bool          from_the_plans = false;   /* admit_tiers(..., "from the plans"); else "before the pools" */
    std::int64_t  avail = -1, commit_avail = -1;   /* the os::mem_info it read; -1 unreadable */
    rad::hb::Cap  cap{};                    /* hb::planning_cap on its device_pin_snapshot */
    std::int64_t  pin_cap = -1;             /* HostAdmitIn::pin_cap: hb::to_legacy_cap(cap.bytes) */
    std::int64_t  pinned_now = 0, pins = 0, ram_store = 0, relay_scratch = 0, misc = 0, floor = 0;
    bool          ok = false;
    std::string   why;                      /* host_admit's refusal text; "" when admitted */
};

/* The reference for a real --plan-only capture: the engine's recorded host admission -- whichever
 * call made the plan-only decision, the early refusal "before the pools", the final call "from the
 * plans", or either one's retry after the busy-card fit's store was dropped -- with host_admit
 * evaluated again on that call's own inputs and its own planning cap. Never the first call's formula
 * on a later call's readings: a call that was not recorded is not reconstructed. `path` is
 * "host-admission".
 *
 * Comparable with a candidate planned from `in` on `snapshot` only when the recorded call charged
 * exactly what `in` charges at that call's stage, and decided on `snapshot`:
 *   pins       f.pins + staging_pins;  misc  kHostMiscAllowance + f.prefix_tier
 *   relayout   in.relay_scratch
 *   store      before the pools the figures' budget (f.ram_store); from the plans the sum of the
 *              ranks' allocated store (PlanInputs::store, every rank recorded). Bring-up charges
 *              what its placement holds before the pools too, so an early refusal of a placement
 *              under its budget is not comparable here; its candidate was refused already, no rank
 *              being recorded as planned
 *   readings   the snapshot's Available and commit, its live pins (engine plus library), its planning
 *              cap under `policy` (bytes and reason) and the policy's floor
 * Anything else, a negative figure or a sum past int64 is not comparable, with `why`, and compare()
 * then never agrees. When `inconsistent` is given it is set (and the verdict is not comparable) if
 * host_admit on the recorded inputs does not give the recorded verdict and refusal text: the trace is
 * not what decided. */
ReferenceVerdict reference_recorded(const PlanInputs& in, const RecordedAdmission& admission,
                                    const Capacity& snapshot, const rad::hb::Policy& policy = {},
                                    std::string* inconsistent = nullptr);

/* Reference against candidate: `agree` when both admit or both refuse for the same code. A
 * reference that made no check (`checked` false) never agrees: the difference says the reference
 * made no host-memory check and what the candidate decided, never that the reference admitted. */
struct Comparison {
    bool        agree = false;
    std::string reference_code;
    std::string candidate_code;
    std::string difference;   /* "" when they agree */
    bool        reference_checked = true;   /* the reference's `checked` */
};
Comparison compare(const ReferenceVerdict& ref, const DryPlan& cand);

/* ------------------------------------------------------------------ from the engine's own types */

/* What the view needs of a settings type: satisfied by rad::Config. Only these members are read. */
template <class C>
concept EngineSettings = requires(const C& c, const std::string& key) {
    { c.tp } -> std::convertible_to<int>;
    { c.ppc_rank } -> std::convertible_to<int>;
    { c.process_per_card } -> std::convertible_to<bool>;
    { c.max_ctx } -> std::convertible_to<std::int64_t>;
    { c.max_seqs } -> std::convertible_to<std::int64_t>;
    { c.host_pool_total_mib() } -> std::convertible_to<std::int64_t>;
    { c.expert_ram_mib } -> std::convertible_to<std::int64_t>;
    { c.prefix_cache_mib } -> std::convertible_to<std::int64_t>;
    { c.vram_weights_mib } -> std::convertible_to<std::int64_t>;
    { c.vram_kv_mib } -> std::convertible_to<std::int64_t>;
    { c.weights_disk_tier } -> std::convertible_to<bool>;
    { c.weights_file_relayout } -> std::convertible_to<bool>;
    { c.model } -> std::convertible_to<std::string>;
    { c.model_revision } -> std::convertible_to<std::string>;
    { c.served_model_name } -> std::convertible_to<std::string>;
    { c.given.find(key) != c.given.end() } -> std::convertible_to<bool>;
    { c.given.find(key)->second } -> std::convertible_to<std::string>;
};

/* What the view needs of a plan type: satisfied by rad::Plan (expert_tiers: VRAM [0], pinned pool
 * [1], RAM store [2], drive [3], mapping [4]). */
template <class P>
concept EnginePlan = requires(const P& p) {
    { p.rank } -> std::convertible_to<int>;
    { p.world_size } -> std::convertible_to<int>;
    { p.ram_budget } -> std::convertible_to<std::int64_t>;
    { p.ram_bytes } -> std::convertible_to<std::int64_t>;
    { p.expert_tiers().b[0] } -> std::convertible_to<std::int64_t>;
    { p.expert_tiers().n[0] } -> std::convertible_to<std::int64_t>;
};

/* A rank's VRAM budgets beyond its settings, which only bring-up knows: the arena with its scratch
 * (arena_plan_bytes), and the batch and tier staging and expert prefetch (VramFacts). `known` false
 * leaves the rank's VRAM unknown unless recorded figures carry it. */
struct DeviceFigures {
    bool         known = false;
    std::int64_t arena_and_scratch = 0, batch_and_tier_staging = 0, expert_prefetch = 0;
};

/* One rank, borrowed: its own settings and plan must outlive the engine_inputs call, nothing after. */
template <class C, class P>
struct EngineRank {
    int           rank = -1;            /* Rank::index: the global rank */
    bool          planned = false;      /* the planner ran for it and returned >= 0 */
    const C*      settings = nullptr;   /* rank_cfg_[i], after the re-split and the fit */
    const P*      plan = nullptr;       /* ranks_[i]->plan, read after the admission "from the plans" */
    std::string   bdf;                  /* dev_pci_address(Rank::device); "" not read */
    int           selected_bus = -1;    /* the bus the launcher selected for it (pci-bus:N); -1 none */
    DeviceFigures device;
};

/* The engine, borrowed for the call. `requested` is a copy of the settings taken before bring-up
 * changes any (null, or the same object as `effective`, says the change cannot be seen). */
template <class C, class P>
struct EngineView {
    const C*                       requested = nullptr;
    const C*                       effective = nullptr;   /* cfg_ */
    std::vector<EngineRank<C, P>>  ranks;
    std::int64_t tower_pins = 0;       /* tower_pin_ */
    std::int64_t staging_pins = 0;     /* late_step_host_bytes_ */
    std::int64_t relay_scratch = 0;    /* relay_scratch_bound(tp) with expert tiers, else 0 */
    std::string  profile;              /* a label for the profile (its file name); no directory kept */
    const rad::ppc::PlanFigures* recorded = nullptr;   /* plan_fig_ under --plan-only, else null */
    PinFigure    checkpoint_pins;      /* complete late pins outside the arenas, if known */
    PinFigure    activation_pins;      /* bring-up's host_arenas; not given: not recorded */
    KvMirror     kv_mirror = KvMirror::NoStream;   /* Unrecorded where KV streaming is possible */
    bool         generator_staging_unrecorded = false;
};

/* One plan-relevant setting, by its option spelling: as launched, as resolved, and where the
 * resolved value came from (Config::given; "" for a default or a value resolved at startup). */
struct Setting {
    std::string key, requested, effective, source;
    bool        changed = false;
};

/* Who is being planned, with no credential and no directory. */
struct Identity {
    std::string model;         /* the .rad's file name, or the repository id */
    std::string revision;      /* --model-revision */
    std::string served_name;   /* --served-model-name */
    std::string profile;       /* EngineView::profile, its last path component */
};

/* The view as plain values (engine_facts copies them out; nothing here borrows). */
struct SettingsFacts {
    int          tp = 0, ppc_rank = -1;
    bool         process_per_card = false, weights_disk_tier = false, weights_file_relayout = false;
    std::int64_t max_ctx = 0, max_seqs = 0, host_pool_total_mib = 0, expert_ram_mib = 0;
    std::int64_t prefix_cache_mib = 0, vram_weights_mib = 0, vram_kv_mib = 0;
    std::string  model, revision, served_name;
    std::vector<std::pair<std::string, std::string>> given;   /* the reported keys only */
};
struct RankFacts {
    int           rank = -1;
    bool          planned = false, has_settings = false, has_plan = false;
    SettingsFacts settings;
    int           plan_rank = -1, plan_world = 0;
    std::int64_t  ram_budget = 0, ram_bytes = 0;
    std::int64_t  tier_bytes[5] = {0, 0, 0, 0, 0}, tier_units[5] = {0, 0, 0, 0, 0};
    std::string   bdf;
    int           selected_bus = -1;
    DeviceFigures device;
};
struct EngineFacts {
    bool          has_requested = false, has_effective = false, same_settings = false;
    SettingsFacts requested, effective;
    std::vector<RankFacts> ranks;
    std::int64_t  tower_pins = 0, staging_pins = 0, relay_scratch = 0;
    std::string   profile;
    const rad::ppc::PlanFigures* recorded = nullptr;   /* still borrowed: read inside engine_inputs */
    PinFigure     checkpoint_pins, activation_pins;
    KvMirror      kv_mirror = KvMirror::NoStream;
    bool          generator_staging_unrecorded = false;
};

/* The option spellings the settings list reports, in order. */
inline constexpr const char* kPlanSettingKeys[] = {
    "--tp", "--process-per-card", "--max-model-len", "--max-num-seqs", "--host-pool-mib",
    "--expert-ram-mib", "--weights-disk-tier", "--weights-file-relayout", "--prefix-cache-mib",
    "--vram-weights-mib", "--vram-kv-mib"};

/* The conversion's result, owning everything PlanInputs borrows. `ok` false with `code`:
 *   bad-view        a missing settings or plan, or no rank
 *   inconsistent    the inputs disagree with each other (named in `text`): a rank set that is not
 *                   the layout's, a plan of another rank or width, a plan read before the fit
 *                   decision, a store past its budget or below its experts, the relayout scratch
 *                   without the file tier (or the tier without it), a card other than the selected
 *                   one, recorded figures that differ
 *   card-duplicate  two ranks read the same PCI bus
 *   invalid         a negative figure;  overflow  a MiB setting or sum past int64
 * `figures`, `cards`, `store` and `vram_pools` are filled as far as the checks got. */
struct EngineInputs {
    bool                       ok = false;
    std::string                code, text;
    Identity                   identity;
    std::vector<Setting>       settings;
    rad::ppc::PlanFigures      figures;
    Layout                     requested;
    std::vector<SelectedRank>  cards;
    std::vector<StoreSize>     store;
    std::int64_t               staging_pins = 0, relay_scratch = 0;
    std::vector<VramPools>     vram_pools;
    std::vector<VramFigure>    vram;   /* the ranks whose DeviceFigures are known */
    PinFigure                  checkpoint_pins, activation_pins;
    KvMirror                   kv_mirror = KvMirror::NoStream;
    std::vector<Unknown>       unknowns;
    bool                       generator_staging_unrecorded = false;

    /* The PlanInputs, borrowing this object's figures: valid while this object lives unchanged.
     * A copy has its own figures; take the copy's view(), never keep an earlier one. */
    PlanInputs view() const &;
    PlanInputs view() const && = delete;
};

/* True when `in` borrows `owner`'s figures (and so lives no longer than `owner`). */
bool bound(const PlanInputs& in, const EngineInputs& owner);

/* PCI address to bus, strictly: "dddd:bb:dd.f" in hex, domain 0. `reason` names why not:
 * card-not-read (""), card-address-unparsed, card-domain-not-zero. */
struct CardRead {
    int         bus = -1;
    std::string reason;
};
CardRead read_card(const std::string& bdf);

/* The model's name without its directory (a repository id "org/name" is kept whole). */
std::string model_label(const std::string& model);

/* The decision, on plain values. */
EngineInputs engine_inputs(const EngineFacts& facts);

namespace detail {
template <EngineSettings C>
SettingsFacts settings_facts(const C& c) {
    SettingsFacts s;
    s.tp = static_cast<int>(c.tp);
    s.ppc_rank = static_cast<int>(c.ppc_rank);
    s.process_per_card = static_cast<bool>(c.process_per_card);
    s.weights_disk_tier = static_cast<bool>(c.weights_disk_tier);
    s.weights_file_relayout = static_cast<bool>(c.weights_file_relayout);
    s.max_ctx = static_cast<std::int64_t>(c.max_ctx);
    s.max_seqs = static_cast<std::int64_t>(c.max_seqs);
    s.host_pool_total_mib = static_cast<std::int64_t>(c.host_pool_total_mib());
    s.expert_ram_mib = static_cast<std::int64_t>(c.expert_ram_mib);
    s.prefix_cache_mib = static_cast<std::int64_t>(c.prefix_cache_mib);
    s.vram_weights_mib = static_cast<std::int64_t>(c.vram_weights_mib);
    s.vram_kv_mib = static_cast<std::int64_t>(c.vram_kv_mib);
    s.model = c.model;
    s.revision = c.model_revision;
    s.served_name = c.served_model_name;
    for (const char* key : kPlanSettingKeys) {
        const std::string k(key);
        const auto it = c.given.find(k);
        if (it != c.given.end()) s.given.emplace_back(k, std::string(it->second));
    }
    return s;
}
}  // namespace detail

/* The view as values. Reads each borrowed object once; keeps only `recorded` borrowed. */
template <EngineSettings C, EnginePlan P>
EngineFacts engine_facts(const EngineView<C, P>& v) {
    EngineFacts f;
    f.has_effective = v.effective != nullptr;
    f.has_requested = v.requested != nullptr;
    f.same_settings = v.requested != nullptr && v.requested == v.effective;
    if (v.effective) f.effective = detail::settings_facts(*v.effective);
    if (v.requested) f.requested = detail::settings_facts(*v.requested);
    for (const auto& r : v.ranks) {
        RankFacts rf;
        rf.rank = r.rank;
        rf.planned = r.planned;
        rf.bdf = r.bdf;
        rf.selected_bus = r.selected_bus;
        rf.device = r.device;
        rf.has_settings = r.settings != nullptr;
        if (r.settings) rf.settings = detail::settings_facts(*r.settings);
        rf.has_plan = r.plan != nullptr;
        if (r.plan) {
            const P& p = *r.plan;
            rf.plan_rank = static_cast<int>(p.rank);
            rf.plan_world = static_cast<int>(p.world_size);
            rf.ram_budget = static_cast<std::int64_t>(p.ram_budget);
            rf.ram_bytes = static_cast<std::int64_t>(p.ram_bytes);
            const auto t = p.expert_tiers();
            for (int i = 0; i < 5; ++i) {
                rf.tier_bytes[i] = static_cast<std::int64_t>(t.b[i]);
                rf.tier_units[i] = static_cast<std::int64_t>(t.n[i]);
            }
        }
        f.ranks.push_back(std::move(rf));
    }
    f.tower_pins = v.tower_pins;
    f.staging_pins = v.staging_pins;
    f.relay_scratch = v.relay_scratch;
    f.profile = v.profile;
    f.recorded = v.recorded;
    f.checkpoint_pins = v.checkpoint_pins;
    f.activation_pins = v.activation_pins;
    f.kv_mirror = v.kv_mirror;
    f.generator_staging_unrecorded = v.generator_staging_unrecorded;
    return f;
}

template <EngineSettings C, EnginePlan P>
EngineInputs engine_inputs(const EngineView<C, P>& v) {
    return engine_inputs(engine_facts(v));
}

/* engine_inputs' refusal as the plan's (nothing asked of the ledger), else dry_plan on its view
 * with the conversion's unknowns first. */
DryPlan dry_plan(const Ledger& ledger, SessionId session, const EngineInputs& in, const Capacity& snapshot,
                 const rad::hb::Policy& policy = {});

/* The same, as dry_preflight: no session, nothing recorded, nothing granted. */
DryPlan dry_preflight(const Ledger& ledger, const EngineInputs& in, const Capacity& snapshot,
                      const rad::hb::Policy& policy = {});

}  // namespace brl::brt
