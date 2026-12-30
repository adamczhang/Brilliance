/* engine_bringup.cpp -- everything the Engine does once, in order: devices, the container's
 * metadata, the plugins, declare, the placement plan, the weights, the KV pools, the rank threads
 * and the vocabulary. Each numbered section is one component doing its own job.
 *
 * Separate from engine.cpp (the hot step loop), with which it shares only the Engine's fields.
 */
#include "engine_priv.h"
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
#include "brt/rank_engine.h"
#endif
#include <dlfcn.h>
#include "rad_internal.h"
/* The expert-split grammar and the routed-expert kernels' contract on a per-rank count
 * (rad_expert_split_kernel_refusal): a split no kernel can serve is refused at startup, not at the
 * first request. Shared by the core and the architecture plugins as an ABI header. */
#include <rad_expert_split.h>
#include "engine_hostmem.h"
#include "place/host_admit.h"
#include "place/ngram_auto.h"
#include "gpu_family.h"
#include "hf_model.h"
#include "kld.h"
#include "gen/driver.h"
#include "gen/audio_driver.h"
#include "gen/video_driver.h"
#include "gen/restoration_driver.h"
#include "gen/shape_driver.h"
#include "gen/filter_driver.h"

#include "build/startup.h"
#include "format/tunecache.h"
#include "build/rad_build.h"
#include "device/device.h"
#include "ppc/auto.h"
#include "ppc/job.h"
#include "ppc/refusals.h"   /* Brilliance: what process-per-card refuses */
#if defined(_WIN32)
#include "device/pin_snapshot.h"
#include "os/provider_home.h"
#include "brt/ppc_rank_win32.h"
#include "brt/load_reservation_win32.h"
#include "brt/startup_log_win32.h"
#if defined(BRL_BRT_PPC_CONSUME)
#include "brt/ppc_consume_win32.h"
#include "brt/ppc_sample_win32.h"
#include "brt/ppc_rank_device_win32.h"
#include "os/os.h"
#endif
#include "brt/device_snapshot.h"
#include "brt/card_placement.h"
#include "brt/card_store.h"
#include "brt/card_split.h"
#include "brt/card_attempt_monitor.h"
#include "brt/card_request.h"
#include "brt/card_extras.h"
#include <optional>
#include "os/host_budget.h"
#include "brt/plan_capture.h"   /* Brilliance (BRT W2 T3): the --plan-only plan report's capture */
#endif
#include "device/aql.h"
#include "format/radfile.h"
#include "format/rope_override.h"
#include "format/table_copy.h"
#include "format/table_share.h"
#include "format/table_warm.h"
#include "rad_plugin.h"
#include "mem/vram_budget.h"
#include "mem/vram_fit.h"
#include "kvstream/bringup.h"
#include "kvstream/plan.h"
#include "mm/media.h"
#include "runtime/arena.h"
#include "runtime/kvbind.h"
#include "runtime/xprefetch.h"
#include "sample/gbnf.h"
#include "sched/scheduler.h"
#include "text/token_view.h"
#include "text/tokenizer.h"

#include <sys/resource.h>
#include <sys/statvfs.h>
#include <sys/stat.h>
#include <cerrno>
#include <unistd.h>
#if defined(_WIN32)
#include "device/transport.h"
#endif

#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <map>
#include <set>
#include <functional>
#include <utility>
#include <vector>
#include <thread>
#include <atomic>
#include <exception>
#include <memory>
#include <mutex>
#include <system_error>
#include <chrono>

#if defined(_WIN32) && defined(BRL_BRT_THREADED)
#include "brt/rank_entry.h"
#include "brt/rank_images.h"
#include "os/os.h"
#if !defined(RAD_HAVE_HIP) || !RAD_HAVE_HIP
#error BRL_BRT_THREADED requires the native HIP host
#endif
namespace brl::brt {
namespace {
std::mutex thread_launch_mu;
std::vector<std::string> thread_order;
rank_inputs::Owner* thread_inputs = nullptr;
bool thread_consumed = false;
}
bool arm_threaded(std::vector<std::string> order, rank_inputs::Owner* inputs) {
    std::lock_guard lock(thread_launch_mu);
    auto* host = process_host();
    if (!host || host->state() != State::Running || host->open_sessions() ||
        !attempt_monitor::installed() || attempt_monitor::failed() ||
        thread_consumed || !thread_order.empty() || (order.size() != 2 && order.size() != 4)) return false;
    for (const auto& bdf : order)
        if (read_card(bdf).bus < 0 || bdf[8] > '1') return false;
    if (inputs && (!rank_inputs::detail::pair(order) || !inputs->intact())) return false;
    thread_inputs = inputs;
    thread_order = std::move(order);
    return true;
}
}  // namespace brl::brt
#endif

namespace rad {

#if defined(_WIN32)
/* Private start_card only. Cumulative on its synchronous caller thread, so
 * a second pass cannot erase the first. No engine state or callbacks. */
namespace card_observation {
thread_local unsigned starts, declarations, plans, queue_pairs, fits, placements, final_reads, conversions;
thread_local unsigned configures, loads;
}

static constexpr int64_t kCardPrefixMiB = brl::brt::CardPrefix::cap / kMiB;

// Prefix-only additions to private admission. pending includes the fixed
// store, rounded activation arena, batch, full cap and TP1 index, once each.
struct CardPrefixBudget {
    int64_t pending = 0, pageable = 0, device = 0;
};

/* W3. Only start_card supplies this object. The selection and original settings
 * belong to the attempt even if declaration or the busy-card fit changes cfg_. */
struct Engine::CardAttempt {
    brl::brt::CardPlacementSink& sink;
    const Config requested;
    const int selected_device, selected_bus;
    const std::string selected_bdf;
    const std::optional<int64_t> routed_weights_ceiling_mib;
    const bool allow_qwen_prefix;
    CardPrefixBudget prefix;
    int device = -1;
    std::string bdf;
    bool pipeline = false;
    bool tower_discount = false;

    CardAttempt(brl::brt::CardPlacementSink& s, const Config& c)
        : sink(s), requested(c), selected_device(s.selected_device), selected_bus(s.selected_bus),
          selected_bdf(s.selected_bdf), routed_weights_ceiling_mib(s.routed_weights_ceiling_mib),
          allow_qwen_prefix(s.allow_qwen_prefix) {}
};

static bool card_pool_sizes(const Config& c) {
    constexpr int64_t limit = INT64_MAX / kMiB;
    return c.host_pool_mib >= 0 && c.embedding_host_mib >= 0 &&
           c.host_pool_mib <= limit - c.embedding_host_mib &&
           c.expert_ram_mib >= 0 && c.expert_ram_mib <= limit &&
           c.vram_weights_mib >= 0 && c.vram_weights_mib <= limit &&
           c.vram_kv_mib >= 0 && c.vram_kv_mib <= limit - c.vram_weights_mib &&
           c.prefix_cache_mib >= 0 && c.prefix_cache_mib <= limit &&
           c.host_headroom_mib >= 0 && c.host_headroom_mib <= limit;
}

// Compare both layouts with the actual executor before any pools. CardPrefix
// validates group indices, sizes and layer counts. Rebuild the two expansions
// because an all-paged entry can change both the batch and the restore chain.
static bool card_prefix_sizes(const KVManager& probe, const brl::brt::CardPrefix& prefix) {
    using P = brl::brt::CardPrefix;
    using brl::brt::detail::extra_add;
    using brl::brt::detail::extra_product;
    // kRing is private. Scale each index column to one pool unit so slab
    // rounding cannot hide a different depth. One stage, one copy, four restores.
    constexpr int64_t unit = RAD_ALIGN_POOL;
    static_assert(unit % sizeof(int32_t) == 0);
    constexpr int groups = static_cast<int>(unit / sizeof(int32_t));
    if (TierExec::device_bytes(1, groups, {1, 1, 1}) != 6 * unit)
        return false;
    int64_t stage = 0, index = 0;
    for (bool windows : {false, true}) {
        auto include = [windows](const KVGroupPlan& g) {
            return g.paged() && (windows || g.kind != RAD_KV_WINDOW);
        };
        P::Transfer t;
        t.block = 1;
        for (const auto& g : probe.plans()) {
            if (!include(g)) continue;
            if (g.block_size <= 0) return false;
            const auto factor = g.block_size / std::gcd(t.block, g.block_size);
            if (t.block > P::context / factor) return false;
            t.block *= factor;
        }
        for (const auto& g : probe.plans()) {
            if (!include(g)) continue;
            const auto copies = t.block / g.block_size;
            int64_t bytes;
            if (!extra_product(bytes, {copies, g.bytes_per_block}) || !extra_add(t.entry, bytes) ||
                !extra_add(t.count, copies)) return false;
        }
        if (t.entry <= 0 || t.entry > P::cap || t.count <= 0 || t.count > INT32_MAX) return false;
        const auto s = TierExec::sizes(t.entry, P::context, t.block, false);
        t.batch = s.max_batch;
        t.copy = s.max_copy;
        t.chain = s.max_chain;
        int64_t columns;
        if (t.batch != std::clamp<int64_t>((16LL << 20) / t.entry, 64, 4096) ||
            t.copy != 4 * t.batch || t.chain != (P::context - 1) / t.block + 2 ||
            !extra_product(columns, {4, t.chain}) || !extra_add(columns, t.copy) ||
            t.count > INT32_MAX / columns ||
            !extra_product(t.index, {t.count, columns, sizeof(int32_t)}) ||
            !extra_product(t.stage, {t.batch, t.entry})) return false;
        // At most INT32_MAX indices and 4096 entries of at most 2048 MiB.
        t.device = TierExec::device_bytes(t.entry, static_cast<int>(t.count), s);
        if (t.device != align_up(t.stage, unit) + align_up(t.index, unit) ||
            (!windows && t != prefix.live())) return false;
        stage = std::max(stage, t.stage);
        index = std::max(index, t.index);
    }
    return stage == prefix.stage_limit() && index == prefix.index_limit() &&
           prefix.device_limit() == align_up(stage, unit) + align_up(index, unit);
}
#endif




/* ================================================================== the miss report */
/* What did not resolve, in three classes reported differently:
 *
 *   - A device miss no host kernel stands in for is a hole (Program::device_holes). A request can
 *     land in it, so the engine refuses to start; each gets its own line with the geometry and
 *     refusing constraint.
 *   - A device miss a host kernel stands in for is not a hole: the planner runs the op on the host
 *     with its weights in the container's mapping (how `embed_lookup_q` serves a table too large
 *     for VRAM). An op with no weights has nothing to place, and one whose buffers are in the
 *     card's arena cannot be read from the host, so on a card its host kernel cannot stand in
 *     (paged attention reads a VRAM cache; an image filter's convolutions read its arena).
 *   - A host miss only removes one placement option and is normal for a GPU library: one line for
 *     all of them.
 *
 * Printed alike, host misses would bury a real device hole in thousands of lines. */
namespace {

struct MissReport {
    std::vector<std::string> device;   /* one line each; the engine does not start */
    std::string              host;     /* one line, or empty */
    /* Device misses covered by a host kernel (Tier::Mapped weights); informational. */
    std::string              host_only;
    /* A hole is an all-reduce declared on the lossy wire (`exact` 0, from --tp-wire;
     * rad_builder.h). The exact wire may be served at that world size, so the refusal names the
     * flag. */
    bool                     lossy_wire = false;

    bool operator==(const MissReport& o) const {
        return device == o.device && host == o.host && host_only == o.host_only &&
               lossy_wire == o.lossy_wire;
    }
};

MissReport miss_report(const Program& p, bool host_backend) {
    MissReport r;
    std::vector<std::string>              host_ops;    /* in first-seen order */
    std::map<std::string, std::string>    host_spans;  /* op -> "M <= 64, M in (64, 512]" */

    const std::vector<const Program::Miss*> holes = p.device_holes(host_backend);
    std::set<std::pair<int32_t, std::string>> no_host;   /* (instance, band) with no host kernel */
    for (const Program::Miss& m : p.misses)
        if (m.domain == RAD_DOMAIN_HOST) no_host.emplace(m.index, m.span);
    for (const Program::Miss* m : holes) {
        long long exact = 1;
        if (m->index > 0 && (size_t)m->index < p.ops.size() &&
            p.ops[(size_t)m->index].base.get_i("exact", &exact) && exact == 0)
            r.lossy_wire = true;
        r.device.push_back(m->line());
        if (!no_host.count(std::make_pair(m->index, m->span))) {
            const bool weightless = m->index > 0 && (size_t)m->index < p.ops.size() &&
                                    p.ops[(size_t)m->index].weights.empty();
            r.device.back() += weightless
                ? " (its host kernel cannot stand in: the op has no weights for the planner to "
                  "place on the host)"
                : " (its host kernel cannot stand in: the op reads or writes buffers in the "
                  "card's memory, which the host cannot reach)";
        }
    }

    std::vector<std::string> host_only_ops;
    for (const Program::Miss& m : p.misses) {
        if (m.domain != RAD_DOMAIN_HOST) {
            if (std::find(holes.begin(), holes.end(), &m) == holes.end() &&
                std::find(host_only_ops.begin(), host_only_ops.end(), m.op) ==
                    host_only_ops.end()) host_only_ops.push_back(m.op);
            continue;
        }
        auto it = host_spans.find(m.op);
        if (it == host_spans.end()) {
            host_ops.push_back(m.op);
            host_spans.emplace(m.op, m.span);
        } else if (it->second.find(m.span) == std::string::npos) {
            it->second += ", " + m.span;
        }
    }
    if (!host_only_ops.empty()) {
        std::string names;
        for (size_t i = 0; i < host_only_ops.size(); ++i)
            names += (i ? ", " : "") + host_only_ops[i];
        r.host_only = fmt("host-only ops: %s resolved a host kernel and no device one, so the "
                          "planner places %s arithmetic on the host and its weights in the "
                          "container's mapping. Not a hole.",
                          names.c_str(), host_only_ops.size() == 1 ? "that op's" : "those ops'");
    }
    if (host_ops.empty()) return r;

    /* Op names, not bands (--debug-graph has those), up to 16. Whole-model host execution needs
     * every op covered, so the names are actionable; past 16 the list stops being useful. */
    std::string names;
    const size_t k_named = 16;
    for (size_t i = 0; i < host_ops.size() && i < k_named; ++i)
        names += (i ? ", " : "") + host_ops[i];
    if (host_ops.size() > k_named)
        names += fmt(", and %zu more", host_ops.size() - k_named);

    r.host = fmt("host-site execution: %zu of %zu declared ops have no host kernel (%s). Their "
                 "weights may still be tiered to host or SSD -- only the arithmetic is pinned to "
                 "the device. --debug-graph lists the bands.",
                 host_ops.size(), p.ops.size() - 1, names.c_str());
    return r;
}

}  /* namespace */

/* ================================================================== 1. devices */
/* The GPU family a gfx target name belongs to (gpu_family.h, shared with the fleet): chips of one
 * family share the instruction set, so one engine's ranks may span gfx1200 and gfx1201. */

/* Enumerate usable devices for an engine or fleet.
 *
 * When `all_arches` is true (fleet discovery), every readable device across architectures —
 * including integrated GPUs on APU+dGPU machines — is returned so the fleet can allow explicit
 * pinning (`models.NAME.cards`) onto an iGPU while keeping automatic placement on discrete cards
 * whenever discrete cards exist.
 *
 * When `all_arches` is false (one engine), all ranks of an engine must share one GPU family
 * (gfx_family): chips of one family share the instruction set, so a rank set may span gfx1200 and
 * gfx1201 (a 9060 XT beside a 9070 XT), each rank running the code objects built for its own card.
 * Integrated GPUs are skipped beside discrete cards unless `prefer` explicitly names an iGPU
 * (pinned via `models.NAME.cards` or `ROCR_VISIBLE_DEVICES`). Otherwise `prefer` selects its
 * family when listed, else the first kept discrete card's family. ROCR_VISIBLE_DEVICES /
 * HIP_VISIBLE_DEVICES control what the runtime exposes.
 *
 * `names` receives every device's product name by index ("" if unreadable), for
 * Engine::identify_devices, so the properties are read only once. */
static int usable_devices(std::vector<int>* out, std::string* inventory, std::string* note,
                          std::vector<std::string>* names, int prefer = -1,
                          bool all_arches = false, bool allow_explicit_igpu = false) {
    const int n = rad_dev_count();
    if (n <= 0) return RAD_E_DEVICE;
    names->assign((size_t)n, std::string());

    struct D { int i; std::string arch, fam; bool igpu; };
    std::vector<D> all;
    bool any_discrete = false;
    std::string inv;
    for (int i = 0; i < n; ++i) {
        RadDeviceProps p{};
        if (rad_dev_props(i, &p) < 0) continue;
        (*names)[(size_t)i] = p.name;
        const bool igpu = dev_integrated(i);
        inv += fmt("%s%d:%s%s", i ? " " : "", i, p.arch, igpu ? "(integrated)" : "");
        all.push_back({ i, p.arch, gfx_family(p.arch), igpu });
        any_discrete |= !igpu;
    }

    /* The first taken device's family (or exact arch, for a name with no known family); all ranks
     * must share it. `prefer`, when it names a device the first rule keeps, chooses the family. */
    std::string want;              /* the family every taken device has when !all_arches */
    bool allow_igpu = all_arches || !any_discrete || allow_explicit_igpu;
    if (!all_arches && prefer >= 0) {
        for (const D& d : all) {
            if (d.i == prefer) {
                want = d.fam.empty() ? d.arch : d.fam;
                if (d.igpu) allow_igpu = true;
                break;
            }
        }
    }
    std::string use, skip;
    std::vector<std::string> taken_arch;
    for (const D& d : all) {
        const std::string key = d.fam.empty() ? d.arch : d.fam;
        const bool take = (allow_igpu || !d.igpu) &&
                          (all_arches || want.empty() || want == key);
        if (take && !all_arches && want.empty()) want = key;
        std::string& into = take ? use : skip;
        into += fmt("%s%d:%s", into.empty() ? "" : " ", d.i, d.arch.c_str());
        if (take) {
            out->push_back(d.i);
            if (!all_arches &&
                std::find(taken_arch.begin(), taken_arch.end(), d.arch) == taken_arch.end())
                taken_arch.push_back(d.arch);
        }
    }
    *inventory = fmt("%s backend, %d device(s) [%s]", device_backend_name(), n, inv.c_str());

    /* The backend already printed the inventory (core/device/dispatch.cpp); note only devices
     * skipped by the filter, and a mixed-architecture set the filter accepted. */
    if (skip.empty()) {
        *note = std::string();
    } else {
        *note = fmt("using %zu of %d [%s], ignoring [%s]: integrated graphics beside a discrete "
                    "card, or a different GPU family from the %s, and a rank placed on one would "
                    "have no kernels behind it there. A process serves one family; the first card "
                    "`cards` lists chooses it, and ROCR_VISIBLE_DEVICES chooses the devices "
                    "explicitly",
                    out->size(), n, use.c_str(), skip.c_str(),
                    prefer >= 0 ? "first card listed" : "first card used");
    }
    if (taken_arch.size() > 1) {
        std::string arches;
        for (const std::string& a : taken_arch) arches += (arches.empty() ? "" : ", ") + a;
        if (!note->empty()) *note += ". ";
        *note += fmt("mixing architectures [%s]: one GPU family, and each rank runs the code "
                     "objects built for its own card, but a collective step waits for the "
                     "slowest card", arches.c_str());
    }
    return out->empty() ? RAD_E_DEVICE : RAD_OK;
}

int Engine::usable_cards(std::vector<int>* out, int prefer, bool all_arches) {
    std::string inventory, note;
    std::vector<std::string> names;
    out->clear();
    return usable_devices(out, &inventory, &note, &names, prefer, all_arches);
}

/* A /proc/meminfo field ("MemTotal", "MemAvailable") in bytes, or -1 when absent. */
int64_t meminfo_bytes(const char* key) {
#if defined(_WIN32)
    /* Brilliance: no /proc on Windows; the same two figures from the system (os::mem_info: physical
     * RAM, and what can be allocated without paging), so the host-memory rooms below measure
     * something instead of finding no limit at all. */
    const os::MemInfo m = os::mem_info();
    if (std::strcmp(key, "MemTotal") == 0) return m.total;
    if (std::strcmp(key, "MemAvailable") == 0) return m.avail;
    return -1;
#endif
    std::ifstream f("/proc/meminfo");
    const std::string want = std::string(key) + ": %lld kB";
    std::string line;
    long long kb = 0;
    while (std::getline(f, line))
        if (std::sscanf(line.c_str(), want.c_str(), &kb) == 1) return (int64_t)kb * 1024;
    return -1;
}

static int64_t process_host_pins() {
    int64_t pinned = 0, mapped = 0;
    rad_dev_alloc_totals(RAD_MEM_HOST_PINNED, &pinned, nullptr);
    rad_dev_alloc_totals(RAD_MEM_HOST_MAPPED, &mapped, nullptr);
    return pinned + mapped;
}

#if defined(_WIN32)
static hb::Cap current_planning_cap() {
    return hb::planning_cap(device_pin_snapshot());
}

/* Brilliance (BRT W2 T3): the system clock in Unix ms, for the plan report's observation interval
 * only (never a steady clock, never compared with one). */
static int64_t plan_report_unix_ms() {
    return (int64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
}
using HostAdmitTrace = brl::brt::HostReading;
#else
struct HostAdmitTrace {};
#endif

/* The amdgpu driver's cap on the memory every process together pins: RAM less 1/64 and 1.5 GiB
 * (half of RAM less 1/64 below 3 GiB), unless amdgpu.no_system_mem_limit lifts it;
 * ttm.pages_limit does not apply. -1 when lifted (`*lifted` set) or MemTotal is unreadable. */
static int64_t amdgpu_pin_cap(bool* lifted) {
#if defined(_WIN32)
    /* Brilliance: Windows' counterpart is per process -- what the native HIP backend lets this
     * process pin for its cards (device.h, rad_dev_pin_limit) -- and the callers already subtract
     * what the process has pinned. The load pins its staging windows (eight of 64 MiB) and
     * bring-up its small buffers after the choices this feeds, so a GiB of the limit is kept for
     * them, as the fleet keeps one when it reserves a model's host memory (fleet.cpp). -1 on a
     * backend with no limit. A limit of 0, or one under that GiB, is 0: NO ROOM, never "no limit"
     * (core/device/pin_cap.h). Read as no limit, it let a plan with pinned pools pass the host
     * admission and the load then fail at its first pin (the architecture review, 2026-12-13);
     * every caller here tests cap >= 0. */
    const auto room = current_planning_cap().bytes;
    *lifted = room.state == hb::State::Unbounded;
    return hb::to_legacy_cap(room);
#endif
    {
        std::ifstream f("/sys/module/amdgpu/parameters/no_system_mem_limit");
        std::string v;
        *lifted = (f >> v) && (v == "Y" || v == "1");
    }
    const int64_t total = meminfo_bytes("MemTotal");
    if (*lifted || total <= 0) return -1;
    const int64_t reserve = (int64_t)3 << 29;
    const int64_t cap = total - (total >> 6);
    return cap < 2 * reserve ? cap >> 1 : cap - reserve;
}

/* Explain a refused pool allocation from the machine's current state.
 *
 * A card pool refused after the budget was measured (once, before any rank allocates) usually
 * lost the memory to another process. A host pool is pinned, once per rank, and counts against
 * amdgpu_pin_cap. */
static bool report_pool_refusal(int rank, int device, const Pools& pools, const Config& cfg) {
    const bool card = !pools.weights().ok() || !pools.kv().ok();
    const bool host = !pools.host_pinned().ok() || !pools.host_readonly().ok();
    bool vram_shortfall = card;
    if (card) {
        RadDeviceProps p{};
#if defined(_WIN32)
        /* Brilliance (issue #1): on Windows a card pool is also refused when the card has room,
         * by commit (WDDM charges VRAM to it) or by a job object's memory limit on commit. Which
         * one is told from the card's free memory against what the refused pools wanted. There is
         * no rocm-smi here; the startup lines name who held the card when the budget read it. */
        int64_t wanted = 0;
        for (const Pool* pool : {&pools.weights(), &pools.kv()})
            for (const Shortfall& f : pool->shortfalls()) wanted += f.wanted;
        if (rad_dev_props(device, &p) == RAD_OK) {
            const JobMemoryLimit job = os::job_memory_limit();
            const os::MemInfo mi = os::mem_info();
            if (p.vram_free >= wanted && wanted > 0) {
                vram_shortfall = false;
                const std::string note = job_limit_note(job);
                RAD_ERR("card %d has %s of %s free now, room for the %s refused, so the card is not "
                        "what refused it. %s",
                        device, humanb(p.vram_free).c_str(), humanb(p.vram_bytes).c_str(),
                        humanb(wanted).c_str(),
                        !note.empty() ? note.c_str()
                        : fmt("WDDM charges VRAM to commit: %s of commit is available (RAM + page "
                              "file, %s in all); a larger page file raises it",
                              humanb(mi.commit_avail).c_str(), humanb(mi.commit_limit).c_str()).c_str());
            } else {
                RAD_ERR("card %d has %s of %s free now. Its budget was measured before any rank "
                        "allocated, so memory gone since then went to another process or to an "
                        "allocation the budget does not count; the startup line `card %d ... "
                        "other processes` named who held it then. A card that also drives a "
                        "display needs a larger memory.gpu-headroom-mib",
                        device, humanb(p.vram_free).c_str(), humanb(p.vram_bytes).c_str(), device);
            }
        }
#else
        if (rad_dev_props(device, &p) == RAD_OK)
            RAD_ERR("card %d has %s of %s free now. Its budget was measured before any rank "
                    "allocated, so memory gone since then is another process's; rocm-smi "
                    "--showpids names it", device, humanb(p.vram_free).c_str(),
                    humanb(p.vram_bytes).c_str());
#endif
    }
    if (host) {
        const int64_t held = process_host_pins();
        const int64_t avail = meminfo_bytes("MemAvailable");
        bool lifted = false;
        const int64_t cap = amdgpu_pin_cap(&lifted);
        /* With room under both limits the refusal is not about size; do not advise shrinking. */
        const int64_t pool = cfg.host_pool_total_mib() * 1024 * 1024;
        std::string tables, advice = "Lower --host-pool-mib";
        if (cfg.embedding_host_mib) {
            tables += fmt(" and the token embedding's %lld MiB", (long long)cfg.embedding_host_mib);
            advice += ", keep the embedding on the card with --embedding-placement vram";
        }
#if defined(_WIN32)
        const auto want = int64_t{cfg.tp} * pool;
        const auto room = lifted ? hb::Bytes::unbounded() : hb::reading(cap);
        const bool fits = hb::fits(room, held, 0, want) && hb::fits(hb::reading(avail), 0, 0, want);
        RAD_ERR("host: --host-pool-mib %lld%s needs %s of pinned host memory for %d rank(s); "
                "before rank %d's pool this process held %s of its %s planning cap; %s of RAM is available. %s",
                (long long)(cfg.host_pool_mib * cfg.tp), tables.c_str(), humanb(want).c_str(), cfg.tp,
                rank, humanb(held).c_str(), lifted ? "unbounded" : cap < 0 ? "unknown" : humanb(cap).c_str(),
                avail < 0 ? "an unknown amount" : humanb(avail).c_str(),
                fits ? "The pools fit under both; see the device error above" : advice.c_str());
#else
        const int64_t want = (int64_t)cfg.tp * pool + held;
        const bool fits = avail >= 0 && want <= avail && (lifted || (cap >= 0 && want <= cap));
        RAD_ERR("host: --host-pool-mib %lld%s is %d rank(s)' pools together, %s pinned; this "
                "process had taken %s of pinned host memory before rank %d's pool. The amdgpu "
                "driver caps what every process together pins at %s, and %s of RAM is available. %s",
                (long long)(cfg.host_pool_mib * cfg.tp), tables.c_str(), cfg.tp, humanb((int64_t)cfg.tp * pool).c_str(),
                humanb(held).c_str(), rank,
                lifted    ? "no limit (amdgpu.no_system_mem_limit)"
                : cap >= 0 ? fmt("%s (RAM less 1/64 and 1.5 GiB)", humanb(cap).c_str()).c_str()
                          : "an unknown limit (MemTotal unreadable)",
                avail >= 0 ? humanb(avail).c_str() : "an unknown amount",
                fits ? "The pools fit under both, so the refusal is not one of size; the reason "
                       "the device gave is above"
                     : advice.c_str());
#endif
    }
    return vram_shortfall;
}

/* ------------------------------------------------------------------ locked host memory */
int64_t Engine::host_margin_bytes() const {
    const int64_t broker = broker_ ? broker_->host_margin() : fleet_margin_;
#if defined(_WIN32)
    return hb::load_floor(host_headroom_bytes(), broker);
#else
    return std::max(host_headroom_bytes(), broker);
#endif
}

#if defined(_WIN32)
int64_t Engine::pending_kv_pins(int64_t slot, int64_t slots) const {
    if (slot < 0 || slot > INT64_MAX - (DirectFile::alignment() - 1)) return -1;
    int64_t arenas = 0;
    for (const auto& r : ranks_) {
        const auto bytes = brl::brt::host_arena_pin_bytes(arena_host_bytes(r->program));
        if (bytes < 0 || bytes > INT64_MAX - arenas) return -1;
        arenas += bytes;
    }
    const int64_t prefix = cfg_.prefix_cache ? prefix_tier_pins() : 0;
    int64_t handoff = 0;
    if (prefix && cfg_.handoff_pool_mib > 0) {
        handoff = cfg_.handoff_pool_mib << 20;
        const int64_t parcels = ParcelPool::parcels_for(cfg_.max_seqs);
        if (slot > (INT64_MAX - handoff) / parcels) return -1;
        handoff += slot * parcels;
    }
    const hb::KvPins pins{late_step_host_bytes_, prefix, arenas, handoff,
                          kld_logits_pin_bytes(cfg_.kld(), cfg_.max_tok, meta_.n_vocab)};
    const int64_t ring = cfg_.checkpoint_dir.empty() || !slots ? 0 :
        CheckpointStore::staging_bytes_for(slot, (int)cfg_.checkpoint_staging_slots);
    return pins.pending(slot, cfg_.prefix_cache ? slots : 0, ring);
}
#endif

/* The margin (--host-headroom-mib, Engine::host_headroom_bytes): host memory left free beside a
 * table locked whole -- the process's unpooled allocations, the load's staging windows, and the
 * page cache holding the container's hot pages. Without it the kernel reclaims the files the
 * engine reads, then the OOM killer runs. It is dead RAM by design; a host that can reclaim
 * cheaply trades it for pool, cache or slots. */

/* See engine_hostmem.h. */
bool lockable_room(int64_t need, int64_t still, int64_t margin, bool mlocks,
                   std::string* why, const std::vector<HostPart>* parts) {
    /* Brilliance: what `still` is made of, when the caller says. */
    const std::string made_of = parts ? host_parts_text(*parts) : std::string();
    const std::string of = made_of.empty() ? std::string() : " (" + made_of + ")";
    long long locked_kb = 0;
    unsigned long long caps = 0;
    {
        std::ifstream f("/proc/self/status");
        std::string line;
        while (std::getline(f, line)) {
            (void)std::sscanf(line.c_str(), "VmLck: %lld", &locked_kb);
            (void)std::sscanf(line.c_str(), "CapEff: %llx", &caps);
        }
    }
    struct rlimit rl {};
    if (mlocks && !((caps >> 14) & 1) && ::getrlimit(RLIMIT_MEMLOCK, &rl) == 0 &&
        rl.rlim_cur != RLIM_INFINITY && (int64_t)rl.rlim_cur < locked_kb * 1024 + need) {
        *why = fmt("RLIMIT_MEMLOCK allows %s locked and the copy locks %s (Docker: --ulimit "
                   "memlock=-1; systemd: LimitMEMLOCK=infinity)", humanb((int64_t)rl.rlim_cur).c_str(),
                   humanb(need).c_str());
        return false;
    }
    if (const int64_t avail = meminfo_bytes("MemAvailable");
        host_mem_short(avail, still, margin, need)) {
#if defined(_WIN32)
        if (avail < 0) {
            *why = hb::refusal(hb::Reason::UnknownRam, "available physical memory cannot be read");
            return false;
        }
#endif
        *why = fmt("%s of memory is available, %s more is still to be allocated %s, and this "
                   "wants %s with %s to spare (--host-headroom-mib)",
                   humanb(avail).c_str(), humanb(still).c_str(),
                   made_of.empty() ? "(the pinned host pools, the prefix cache's host tier, the "
                                     "checkpoint slots and the host activation arenas)"
                                   : ("(" + made_of + ")").c_str(),
                   humanb(need).c_str(), humanb(margin).c_str());
        return false;
    }
#if defined(_WIN32)
    /* Brilliance: a copy the card reads is pinned for the card, and on Windows that counts against
     * the per-process pin limit (rad_dev_pin_limit): past it the pin succeeds and the next GPU
     * operation hangs, so the backend refuses it -- at load, after `auto` chose it here. Asked here
     * too, through amdgpu_pin_cap's Windows branch (which keeps a GiB for the load's own pins), so
     * `auto` picks what will be made. A locked copy only the host reads (`mlocks`) is not pinned
     * for a card and is not charged. */
    if (!mlocks) {
        const auto plan = current_planning_cap();
        if (plan.bytes.state == hb::State::Unknown) {
            *why = hb::refusal(plan.reason, "cannot verify the pin limit for the visible devices");
            return false;
        }
        if (plan.bytes.state == hb::State::Known) {
            const auto cap = plan.bytes.v;
            const int64_t held = process_host_pins();
            if (pin_cap_short(cap, held, still, need)) {
                *why = fmt("Windows lets this process pin %s for its cards (the shared-memory budget "
                           "over the devices it sees, less a GiB kept for the load's staging "
                           "windows); it holds %s, %s more is still to be pinned%s, and this "
                           "wants %s",
                           humanb(cap).c_str(), humanb(held).c_str(),
                           humanb(still).c_str(), of.c_str(), humanb(need).c_str());
                *why = hb::refusal(plan.reason, *why);
                return false;
            }
        }
    }
#endif
    bool fits = true;
    memory_cgroups([&](const std::string& dir, int64_t room) {
        if (room - still - margin >= need) return true;
        *why = fmt("the memory cgroup at %s leaves %s, %s more is still to be allocated%s, "
                   "and this wants %s with %s to spare (--host-headroom-mib)", dir.c_str(),
                   humanb(room).c_str(), humanb(still).c_str(), of.c_str(), humanb(need).c_str(),
                   humanb(margin).c_str());
        fits = false;
        return false;
    });
    return fits;
}

/* The most lockable_room(need, still, margin, false) admits, and in `limit` the bound that
 * decides it. INT64_MAX when no limit can be read. */
int64_t lockable_bytes(int64_t still, int64_t margin, std::string* limit) {
#if defined(_WIN32)
    const auto available = hb::reading(meminfo_bytes("MemAvailable"));
    if (available.state == hb::State::Unknown) {
        *limit = hb::refusal(hb::Reason::UnknownRam, "available physical memory cannot be read");
        return 0;
    }
    *limit = fmt("%s of memory available, less %s still to be allocated and %s to spare",
                 humanb(available.v).c_str(), humanb(still).c_str(), humanb(margin).c_str());
    return hb::less(hb::less(available, still), margin).v;
#else
    int64_t most = INT64_MAX;
    *limit = "no readable memory limit";
    if (const int64_t avail = meminfo_bytes("MemAvailable"); avail >= 0) {
        most = avail - still - margin;
        *limit = fmt("%s of memory available, less %s still to be allocated and %s to spare",
                     humanb(avail).c_str(), humanb(still).c_str(), humanb(margin).c_str());
    }
    memory_cgroups([&](const std::string& dir, int64_t room) {
        if (room - still - margin < most) {
            most = room - still - margin;
            *limit = fmt("the memory cgroup at %s, which leaves %s, less %s still to be allocated "
                         "and %s to spare", dir.c_str(), humanb(room).c_str(),
                         humanb(still).c_str(), humanb(margin).c_str());
        }
        return true;
    });
    return std::max<int64_t>(most, 0);
#endif
}

/* The copy is table_copy_make's (core/format/table_copy.h), or for a card, table_copy_fill into
 * pinned memory every card maps (rad_dev_alloc RAD_MEM_HOST_MAPPED, locked in pieces). With
 * --ngram-placement ram=DIR the pinned memory is a file in DIR mapped shared (core/format/
 * table_share.h): this engine fills it or, if another engine did, checks samples of it against the
 * container, and pins it either way. Only a table of kTableShareMin or more is shared: the gather's
 * scale is an n-gram weight too, since it moves with the table between gather sites, and as a file
 * its two bytes would cost the 2 MiB header and a 2 MiB page. One copy per container address,
 * shared by every rank; freed in ~Engine.
 *
 * The read is not waited for here: the four Engram tables are 59 GiB, and one after the other they
 * took 42 s of a 66 s startup. Each fill is started as its table is met, so it reads beside the
 * tables before it and beside the container pass, and join_table_fills waits for them all once that
 * pass is done (B-01). The memory is reserved here, so the pointer is known, and a copy another
 * engine filled is only checked: there is nothing to read. */
int Engine::copy_table(const uint8_t* src, int64_t n, int64_t foff, bool card, void** out,
                       std::string* why) {
    for (const auto& c : table_copy_of_)
        if (c.first == src) { *out = c.second; return RAD_OK; }
    PendingTable p;
    int rc = reserve_table(src, n, foff, card, &p, why);
    /* Brilliance, one process per card: every rank has its table or none has, since they all read it
     * from one place or all fall back together. Nothing is read into a shared copy before this. */
    if (ppc_) {
        bool all = rc == RAD_OK;
        const int agreed = ppc_agree_all_true("ngram.copy", &all);
        if (rc == RAD_OK && (agreed != RAD_OK || !all)) {
            release_table(&p);
            *why = "another card's process could not hold it";
            rc = agreed != RAD_OK ? agreed : RAD_E_NOMEM;
        }
    }
    if (rc != RAD_OK) return rc;
    if (p.filled) {
        card_copies_.push_back(p.base);
        table_shares_.push_back(p.share);
        table_copy_of_.push_back({ src, p.base });
        *out = p.base;
        return RAD_OK;
    }
    if (!p.once || !ppc_follower()) {
        const int started = p.fill.start(*file_, src, n, foff, static_cast<uint8_t*>(p.base));
        if (started != RAD_OK) {
            /* No reader runs, so the memory is still this call's to release, as a failed copy's is. */
            *why = fmt("starting the read of %s: %s", humanb(n).c_str(), rad_strerror(started));
            release_table(&p);
            return started;
        }
    }
    *out = p.base;
    table_copy_of_.push_back({ src, p.base });
    pending_tables_.push_back(std::move(p));
    return RAD_OK;
}

void Engine::release_table(PendingTable* p) {
    if (p->base && !p->locked) {
        TpCardPause pause({});
        rad_dev_free(p->base, RAD_MEM_HOST_MAPPED);
    }
    if (p->shared) table_share_close(&p->share);
    else if (p->locked) table_copy_free(&p->copy);
    p->base = nullptr;
}

/* Brilliance: a table worth one section for a whole process-per-card job: the grain a section is mapped
 * at. A smaller one (a two-byte scale) is a private copy in each process. */
constexpr int64_t kJobTableMin = 64 << 10;

int Engine::reserve_table(const uint8_t* src, int64_t n, int64_t foff, bool card, PendingTable* out,
                          std::string* why) {
    /* Brilliance: auto chose the copy at plan time; other processes may have taken memory since
     * (11-22: two servers started in the same second, and this one pinned its table with about
     * 12 GiB available). Measured again now, after the pools: below the floor auto's caller reads
     * the table from the container instead (place/ngram_auto.h). */
    if (cfg_.ngram_placement == TablePlacement::Auto) {
        const int64_t avail = meminfo_bytes("MemAvailable");
        const int64_t margin = ngram_auto_margin(host_margin_bytes());
        /* A job's ranks measure before any of them takes the copy, which they hold once. */
        const bool low = host_mem_short(avail, 0, margin, n);
        bool room = !low;
        RAD_TRY(ppc_agree_all_true("ngram.room", &room));
        if (!room && !low) {
            *why = "another card's process found too little memory available";
            return RAD_E_NOMEM;
        }
        if (low) {
            *why = fmt("%s of memory is available now, and the copy wants %s with %s to spare; "
                       "other processes took memory after the plan chose it",
                       humanb(avail).c_str(), humanb(n).c_str(), humanb(margin).c_str());
            return RAD_E_NOMEM;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto since = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    void* base = nullptr;
    PendingTable& p = *out;
    p.src = src;
    p.bytes = n;
    if (card && !cfg_.ngram_share_dir.empty() && n >= kTableShareMin) {
        const std::string id = table_share_id(file_->path(), foff, n);
        if (id.empty()) {
            *why = fmt("the container %s cannot be stat'ed, which names the shared table",
                       file_->path());
            return RAD_E_IO;
        }
        TableShare s;
        int rc = table_share_open(cfg_.ngram_share_dir, id, n, &s, why);
        if (rc != RAD_OK) return rc;
        {
            TpCardPause pause({});
            base = rad_dev_map_file(s.fd, kTableShareHeader, n);
        }
        if (!base) {
            *why = fmt("pinning %s of %s: %s", humanb(n).c_str(), s.path.c_str(),
                       rad_dev_last_error());
            table_share_close(&s);
            return RAD_E_NOMEM;
        }
        if (!s.filler) {
            rc = table_copy_check(src, n, static_cast<const uint8_t*>(base), why);
            if (rc == RAD_OK) {
                p.shared = p.filled = true;
                p.share = s;
                p.base = base;
                RAD_INFO("placement: n-gram table in pinned memory the cards read, %s in shared "
                         "file %s, reused (probes match) in %.1f s%s", humanb(n).c_str(),
                         s.path.c_str(), since(), at_now().c_str());
                return RAD_OK;
            }
            *why = fmt("the shared file %s does not match the container (%s)", s.path.c_str(),
                       why->c_str());
            {
                TpCardPause pause({});
                rad_dev_free(base, RAD_MEM_HOST_MAPPED);
            }
            table_share_close(&s);
            return rc;
        }
        p.shared = true;
        p.share = s;
        p.id = id;
        p.line = fmt("n-gram table in pinned memory the cards read, %s in shared file %s",
                     humanb(n).c_str(), s.path.c_str());
        /* Brilliance: a job's other ranks wait in table_share_open until this file is ready, and this
         * rank then waits for them (copy_table), so it is filled here and not beside the pass. */
        if (ppc_) {
            rc = p.fill.start(*file_, src, n, foff, static_cast<uint8_t*>(base));
            if (rc == RAD_OK) rc = p.fill.wait(why);
            if (rc == RAD_OK) rc = table_share_mark_ready(&p.share, n, id, why);
            p.base = base;
            if (rc != RAD_OK) {
                release_table(&p);
                return rc;
            }
            p.filled = true;
            RAD_INFO("placement: %s, filled in %.1f s%s", p.line.c_str(), p.fill.seconds(),
                     at_now().c_str());
        }
    } else if (ppc_ && n >= kJobTableMin) {
        /* Brilliance, one process per card: the copy is one section the job's processes map, so host
         * memory holds it once, as it does in one process. Rank 0 fills it (copy_table). Windows
         * charges a section a card reads to the pin limit of every process that registers it. */
        const std::string name =
            ppc::object_name(ppc_->job(), "table" + std::to_string(table_copy_of_.size()));
        if (card) {
            TpCardPause pause({});
            base = rad_dev_map_shared(name.c_str(), n, nullptr);
            if (!base) {
                *why = fmt("pinning %s in a section the job shares: %s", humanb(n).c_str(),
                           rad_dev_last_error());
                return RAD_E_NOMEM;
            }
        } else {
            const int rc = table_copy_reserve_named(name, n, &p.copy, why);
            if (rc != RAD_OK) return rc;
            base = p.copy.base;
            p.locked = true;
        }
        p.once = true;
        p.line = fmt("n-gram table copied into %s memory, %s held once for the job's %d processes",
                     card ? "pinned" : "locked", humanb(n).c_str(), cfg_.tp);
    } else if (card) {
        {
            TpCardPause pause({});
            base = rad_dev_alloc(n, RAD_MEM_HOST_MAPPED);
        }
        if (!base) {
            *why = fmt("pinning %s: %s", humanb(n).c_str(), rad_dev_last_error());
            return RAD_E_NOMEM;
        }
        p.line = fmt("n-gram table copied into pinned memory the cards read, %s",
                     humanb(n).c_str());
    } else {
        TableCopy tc;
        const int rc = table_copy_reserve(n, &tc, why);
        if (rc != RAD_OK) return rc;
        base = tc.base;
        p.copy = tc;
        p.locked = true;
        p.line = fmt("n-gram table copied into locked memory, %s", humanb(n).c_str());
    }
    p.base = base;
    return RAD_OK;
}

/* B-01: waits for the fills copy_table started, once the container pass has read beside them. Each
 * table keeps its placement line with the read's own length added, and the copy is published only
 * once its bytes are there and check out: a fill that failed releases its memory and the load
 * fails, auto placement included (a pin the machine declined fails before the read starts, where
 * auto still falls back to the disk; what fails here is the container's read). */
int Engine::join_table_fills(bool agree) {
    if (pending_tables_.empty()) return RAD_OK;
    int bad = RAD_OK;
    std::string bwhy;
    for (PendingTable& p : pending_tables_) {
        std::string why;
        const bool reads = !p.once || !ppc_follower();
        int rc = reads ? p.fill.wait(&why) : RAD_OK;
        if (rc == RAD_OK && p.shared) rc = table_share_mark_ready(&p.share, p.bytes, p.id, &why);
        /* Brilliance: rank 0 has filled the job's one copy; each other rank checks what it maps. */
        if (p.once && agree) {
            bool ok = rc == RAD_OK;
            const int agreed = ppc_agree_all_true("ngram.filled", &ok);
            if (rc == RAD_OK && (agreed != RAD_OK || !ok)) {
                rc = agreed != RAD_OK ? agreed : RAD_E_IO;
                why = "rank 0 could not fill it";
            }
            if (rc == RAD_OK && !reads)
                rc = table_copy_check(p.src, p.bytes, static_cast<const uint8_t*>(p.base), &why);
        }
        if (rc != RAD_OK) {
            release_table(&p);
            if (bad == RAD_OK) {
                bad = rc;
                bwhy = fmt("%s: %s", p.line.c_str(), why.c_str());
            }
            continue;
        }
        if (p.shared) {
            card_copies_.push_back(p.base);
            table_shares_.push_back(p.share);
        } else if (p.locked) {
            table_copies_.push_back(p.copy);
        } else {
            card_copies_.push_back(p.base);
        }
        if (reads)
            RAD_INFO("placement: %s, filled beside the container pass in %.1f s%s", p.line.c_str(),
                     p.fill.seconds(), at_now().c_str());
        else
            RAD_INFO("placement: %s, filled by rank 0%s", p.line.c_str(), at_now().c_str());
    }
    pending_tables_.clear();
    if (bad != RAD_OK) {
        RAD_ERR("an n-gram table's read beside the container pass failed: %s", bwhy.c_str());
        return bad;
    }
    return RAD_OK;
}

const RadFile* Engine::tower_source(const Program& prog, const std::vector<rad_weight>& ws) const {
    if (!file_) return nullptr;
    /* Brilliance: a weight the sidecar or the external weights file stands in for (side_entry:
     * side_ or ext_) is not read from the container, so the towers cannot be named by it. */
    for (rad_weight w : ws) {
        const RadFile* from = nullptr;
        if (side_entry(prog.weights[w].source, &from)) return nullptr;
    }
    return file_.get();
}

int Engine::tower_need(const std::vector<WeightFootprint>& wfs, TablePlacement emb,
                       int64_t* need) {
    *need = 0;
    std::set<std::string> seen;
    for (size_t i = 0; i < ranks_.size() && i < wfs.size(); ++i) {
        const Rank& r = *ranks_[i];
        const std::vector<rad_weight> ws = tower_pin_weights(wfs[i], emb);
        std::vector<TowerLayout> lays;
        std::string why;
        if (const int st = tower_layouts(r.program, ws, tower_source(r.program, ws), cfg_.tp,
                                         r.index, &lays, &why);
            st != RAD_OK) {
            RAD_ERR("--vision-tower-placement ram: rank %d: %s", r.index, why.c_str());
            return st;
        }
        for (const TowerLayout& l : lays)
            if (l.id.empty() || (seen.insert(l.id).second && !tower_share_held(l.id)))
#if defined(_WIN32)
            {
                if (card_attempt_ && (l.bytes < 0 || l.bytes > INT64_MAX - ((2LL << 20) - 1) ||
                                      *need > INT64_MAX - align_up(l.bytes, (int64_t)2 << 20)))
                    return RAD_E_INVAL;
                *need += align_up(l.bytes, (int64_t)2 << 20);
            } else if (card_attempt_) {
                card_attempt_->tower_discount = true;
            }
#else
                *need += align_up(l.bytes, (int64_t)2 << 20);
#endif
    }
    return RAD_OK;
}

/* Every rank's towers, each distinct allocation held once and in id order: an engine waits for
 * another's fill only of an id past every one it fills itself, so two engines loading at once
 * cannot each wait for the other. The container bytes an allocation is made from are hashed
 * before it is looked up, so one of another content is never read. */
int Engine::hold_towers(std::vector<std::map<rad_weight, std::pair<uint8_t*, bool>>>* at) {
    at->assign(ranks_.size(), {});
    /* A distinct allocation, and each rank that reads it with its own weights' places in it: the
     * same id lays the same weights out alike, whatever their handles in each rank's program. */
    struct Want {
        TowerLayout lay;
        std::vector<std::pair<size_t, std::vector<std::pair<rad_weight, int64_t>>>> ranks;
    };
    std::vector<Want> wants;
    for (size_t i = 0; i < ranks_.size(); ++i) {
        const Rank& r = *ranks_[i];
        WeightFootprint f;
        weight_footprint(r.program, &f, TablePlacement::Vram, TablePlacement::Disk,
                         device_is_host(), file_ != nullptr);
        const std::vector<rad_weight> ws = tower_pin_weights(f, cfg_.embedding_resolved);
        std::vector<TowerLayout> lays;
        std::string why;
        if (const int st = tower_layouts(r.program, ws, tower_source(r.program, ws), cfg_.tp,
                                         r.index, &lays, &why);
            st != RAD_OK) {
            RAD_ERR("--vision-tower-placement ram: rank %d: %s", r.index, why.c_str());
            return st;
        }
        for (TowerLayout& l : lays) {
            auto same = std::find_if(wants.begin(), wants.end(), [&](const Want& w) {
                return !l.id.empty() && w.lay.id == l.id;
            });
            if (same == wants.end()) {
                wants.push_back(Want{ l, {} });
                same = wants.end() - 1;
            }
            same->ranks.push_back({ i, std::move(l.at) });
        }
    }
    std::sort(wants.begin(), wants.end(),
              [](const Want& a, const Want& b) { return a.lay.id < b.lay.id; });
    for (Want& w : wants) {
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t digest = w.lay.id.empty() ? 0 : tower_digest(w.lay.planes);
        const double hashed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!tower_share_held(w.lay.id, digest)) {
            if (tower_share_held(w.lay.id))
                RAD_WARN("--vision-tower-placement ram: another model of this process holds encoder "
                         "towers laid out like these and made of other bytes, so this one pins its "
                         "own (%s)", humanb(w.lay.bytes).c_str());
            std::string room;
            if (!lockable_room(align_up(w.lay.bytes, (int64_t)2 << 20), 0, host_margin_bytes(),
                               false, &room)) {
                RAD_ERR("--vision-tower-placement ram: the encoder towers (%s) cannot be pinned: "
                        "%s", humanb(w.lay.bytes).c_str(), room.c_str());
                return RAD_E_NOMEM;
            }
        }
        TowerHold h;
        std::string why;
        if (const int st = tower_share_acquire(w.lay.id, digest, w.lay.bytes, &h, &why);
            st != RAD_OK) {
            RAD_ERR("--vision-tower-placement ram: the encoder towers: %s", why.c_str());
            return st;
        }
#if defined(_WIN32)
        // The map and log below can allocate. Until vector insertion the
        // engine has no record from which to withdraw an unfinished fill.
        struct PendingTower {
            TowerHold* hold;
            ~PendingTower() { if (hold) tower_share_release(hold); }
        } pending{&h};
#endif
        int64_t planes = 0;
        for (const auto& p : w.lay.planes) planes += p.second;
        const std::string how =
            w.lay.id.empty() ? std::string("this engine's own (not all read from the container)")
            : fmt("%s (%s of planes hashed in %.1f s)",
                  h.fill ? "filled by this load" : "already held by another model of this process",
                  humanb(planes).c_str(), hashed);
        RAD_INFO("placement: encoder towers, %s pinned for %zu rank(s), %s",
                 humanb(h.bytes).c_str(), w.ranks.size(), how.c_str());
        /* Ranks that share it read it; the first fills it where this load does. */
        for (size_t k = 0; k < w.ranks.size(); ++k)
            for (const auto& [wt, off] : w.ranks[k].second)
                (*at)[w.ranks[k].first][wt] = { h.base + off, h.fill && k == 0 };
        std::lock_guard<std::mutex> lk(towers_mu_);
        towers_.push_back(h);
#if defined(_WIN32)
        pending.hold = nullptr;
#endif
    }
    return RAD_OK;
}

void Engine::withdraw_tower_fills() {
    std::lock_guard<std::mutex> lk(towers_mu_);
    for (auto it = towers_.begin(); it != towers_.end();) {
        if (!it->fill) { ++it; continue; }
        tower_share_release(&*it);
        it = towers_.erase(it);
    }
}

/* --ngram-placement disk=DIR: the container's [src, src + n) at file offset `foff` read from its own
 * file, DIR/ngram-<id>.bin (the table's bytes and nothing else, the id table_share_id's: the
 * container's path, size and mtime and the table's place in it). The first start fills it from the
 * container through a temporary name and renames it, so a file under the real name is complete; a
 * later start checks samples of it against the container. Mapped read-only in place of the
 * container's range, which is all the disk gather needs: it finds the file behind the mapping and
 * reads it directly (libavx avx_ngram.cpp, table_file). */
int Engine::table_file_map(const uint8_t* src, int64_t n, int64_t foff, void** out,
                           std::string* why) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string id = table_share_id(file_->path(), foff, n);
    if (id.empty()) {
        *why = fmt("the container %s cannot be stat'ed, which names the table's file", file_->path());
        return RAD_E_IO;
    }
    const std::string& dir = cfg_.ngram_disk_dir;
    const std::string path = dir + (dir.back() == '/' ? "" : "/") + "ngram-" + id + ".bin";
    TableCopy c;
    bool filled = false;
    const int rc = table_file_open(*file_, src, n, foff, path, &c, &filled, why);
    if (rc != RAD_OK) return rc;
    table_files_.push_back(c);
    RAD_INFO("placement: n-gram table read from %s (%s%s, %.1f s%s)", path.c_str(), humanb(n).c_str(),
             filled ? ", filled from the container" : "",
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
             at_now().c_str());
    *out = c.base;
    return RAD_OK;
}

/* When --ngram-placement auto chose a pinned copy for a card and it could not be made, move the
 * gather to the host. Every rank's n-gram weights take the host site, in both the WeightInfo
 * Ctx::init reads and the plan, so the gather and its scale move together; a copy already
 * published is host memory the host gather can read. False when no host kernel gathers the
 * table. */
bool Engine::ngram_gather_to_host() {
    for (auto& r : ranks_) {
        WeightFootprint f;
        weight_footprint(r->program, &f, TablePlacement::Vram, TablePlacement::Disk,
                         device_is_host(), file_ != nullptr);
        if (!f.ngram_host) return false;
    }
    for (auto& r : ranks_)
        for (size_t i = 1; i < r->program.weights.size(); ++i) {
            if (!is_ngram_table(r->program, (rad_weight)i)) continue;
            WeightInfo& w = r->program.weights[i];
            w.site = Site::Host;
            if (w.host_ptr) {
                w.ptr = w.host_ptr;
                r->mover.publish_mapped((rad_weight)i, w.ptr);
            }
            if (i < r->plan.weight.size()) r->plan.weight[i].site = Site::Host;
        }
    return true;
}

/* Brilliance: the E line for a table `opt` ram pins in host memory (`table`, `noun` for short)
 * when the host has no room for it. When what is still to be pinned does not fit even without
 * the table (`rest_fits` false), the table only asked last: the setting that sized the largest
 * part took the room, so the line leads with that setting and its fix. Otherwise it is the
 * table's own line. Either way `why` lists the parts (lockable_room). */
static void log_table_room_refusal(const char* opt, const std::string& table, const char* noun,
                                   const std::string& why, const std::vector<HostPart>& parts,
                                   bool rest_fits) {
    const HostPart* big = rest_fits ? nullptr : host_parts_largest(parts);
    if (!big) {
        RAD_ERR("%s ram: %s cannot be held in host memory: %s. Use vram.", opt, table.c_str(),
                why.c_str());
        return;
    }
    RAD_ERR("%s%s%s (%s) is the largest part of what is still to be pinned, and with it host "
            "memory has no room for %s that %s ram asks for: %s. Even without %s what is still "
            "to be pinned does not fit, so %s vram alone would not be enough%s%s.",
            big->setting.c_str(), big->setting.empty() ? "" : ": ", big->what.c_str(),
            humanb(big->bytes).c_str(), table.c_str(), opt, why.c_str(), noun, opt,
            big->fix.empty() ? "" : ": ", big->fix.c_str());
}

/* Resolve the lookup-table placements (--embedding-placement, --vision-tower-placement,
 * --ngram-placement) once for every rank before the card is split, into Config for the planner
 * and the load phase.
 *
 * Embedding: Ram (default) pins it in its own host memory beside --host-pool-mib
 * (Config::embedding_host_mib); the card reads its M rows per step over the link, freeing VRAM for
 * KV and experts. If impossible (an output head tied to the table reads it whole every step, or
 * the host lacks memory) the default falls back to the card with a reason, while an explicit `ram`
 * stops the server. There is no disk tier: the lookup writes device-domain activations.
 *
 * Encoder towers: Vram by default; Ram pins them outside every pool, once a process for every rank
 * and model that holds the same (mem/tower_share.h), read over the link once per image.
 * Brilliance: the default moves them to Ram when the card cannot hold them beside a KV pool and the
 * host can pin them; a named placement is kept.
 *
 * N-gram table: Vram where a device kernel gathers it and it fits; Ram as a copy (pinned for the
 * device kernel, or locked for the host gather); Disk in the container, read by the host gather.
 * Each tier is refused where no kernel reads it. Auto takes the first that fits, in that order.
 * The card test: the fixed weights plus a KV pool for one --max-model-len sequence (`kv_floor`).
 * The RAM test: lockable_room after the pools still to be allocated. Brilliance: auto's RAM test
 * keeps max(6 GiB, --host-headroom-mib) free, and on Windows a table larger than a quarter of RAM
 * is read from the file even where it would fit (place/ngram_auto.h, ngram_auto_choose). */
StartupStatus Engine::resolve_table_placement(const std::vector<VramFacts>& facts,
                                              const std::vector<int64_t>& emb_bytes,
                                              const std::vector<WeightFootprint>& wfs, int64_t kv_floor,
                                              int64_t ngram_bytes, bool ngram_device, bool ngram_host,
                                              int64_t host_late) {
    const int64_t MiB = (int64_t)1 << 20;
    int64_t emb_max = 0;
    for (int64_t b : emb_bytes) emb_max = std::max(emb_max, b);

    TablePlacement emb = cfg_.embedding_placement;
    const bool emb_asked = cfg_.embedding_placement_given;
    std::string emb_why;
    /* Host memory the table would pin (each rank its shard) after the pools and the prefix cache's
     * host tier still to be allocated; no memlock check, since card-read pins are not charged. */
    int64_t table_margin = 0;
#if defined(_WIN32)
    if (card_attempt_) {
        // TP1. host_late already includes the index and arena padding on Qwen4.
        if (ranks_.size() != 1 || !card_pool_sizes(cfg_) ||
            !brl::brt::card_bytes_fit({cfg_.host_pool_mib * MiB, cfg_.prefix_cache_mib * MiB,
                                       host_late, emb_max, MiB - 1}) ||
            !brl::brt::card_bytes_fit({ngram_bytes, (2LL << 20) - 1})) return RAD_E_INVAL;
        if (card_attempt_->allow_qwen_prefix) {
            table_margin = std::max(host_margin_bytes(), kHostRamFloor);
            if (!brl::brt::detail::extra_add(table_margin, card_attempt_->prefix.pageable))
                return RAD_E_INVAL;
        }
    }
#endif
    auto table_headroom = [&] { return table_margin ? table_margin : host_margin_bytes(); };
    const int64_t emb_pin = (int64_t)ranks_.size() * align_up(emb_max, (int64_t)MiB);
    const int64_t pools_still = (int64_t)ranks_.size() * cfg_.host_pool_mib * MiB +
                                prefix_tier_pins() + host_late;
    /* What the encoder towers will pin that this process does not hold yet (tower_need), once
     * they are placed in host memory; 0 on the card. */
    int64_t tw_pin = 0;
    /* Brilliance: what the pools still to be allocated are made of, for the refusals below; the
     * tables placed so far join them as they are placed. */
    auto still_parts = [&](bool with_emb, bool with_tower) {
        std::vector<HostPart> p;
        p.push_back({ "the prefix cache's host tier",
                      fmt("--prefix-cache-mib %lld", (long long)cfg_.prefix_cache_mib),
                      "lower --prefix-cache-mib", prefix_tier_pins() });
        p.push_back({ "the pinned host pools",
                      fmt("--host-pool-mib %lld a rank on %d rank(s)",
                          (long long)cfg_.host_pool_mib, cfg_.tp),
                      "lower --host-pool-mib", (int64_t)ranks_.size() * cfg_.host_pool_mib * MiB });
        if (with_emb)
            p.push_back({ "the token embedding", "--embedding-placement ram",
                          "set --embedding-placement vram",
                          (int64_t)ranks_.size() * cfg_.embedding_host_mib * MiB });
        if (with_tower)
            p.push_back({ "the encoder towers", "--vision-tower-placement ram",
                          "set --vision-tower-placement vram", tw_pin });
        p.push_back({ "the checkpoint store, host arenas, batch staging, handoff and KL logits", "", "",
                      host_late });
        return p;
    };
    const std::vector<HostPart> pools_parts = still_parts(false, false);
    std::string emb_room_why;
    auto emb_room = [&]() {
        return lockable_room(emb_pin, pools_still, table_headroom(), false, &emb_room_why,
                             &pools_parts);
    };
    if (emb_max == 0) {
        if (emb == TablePlacement::Ram && emb_asked) {
            RAD_ERR("--embedding-placement ram: this model has no token embedding table that only "
                    "a token gather (embed_lookup, embed_tq, embed_exl3i, embed_lookup_ggml) reads. "
                    "An output head tied to the table reads it too, and would stream it over the "
                    "link every step.");
            return RAD_E_INVAL;
        }
        emb = TablePlacement::Vram;
        emb_why = "no table only a token gather reads (an output head tied to it reads it too, "
                  "whole, every step)";
    } else if (emb == TablePlacement::Ram && kld_keeps_embedding_on_card(cfg_.kld(), emb_asked)) {
        emb = TablePlacement::Vram;
        emb_why = fmt("KL mode: its pinned logits buffer (%s) takes the host room the table would, "
                      "and the load's staging needs the rest",
                      humanb(kld_logits_pin_bytes(true, cfg_.max_tok, meta_.n_vocab)).c_str());
    } else if (emb == TablePlacement::Ram) {
        if (!emb_room()) {
            /* In a fleet the claim left it out already (Engine::plan): on the card it would come
             * out of the cache's floor. */
            if (emb_asked || in_fleet_) {
                std::string rest_why;
                log_table_room_refusal(
                    "--embedding-placement",
                    fmt("the token embedding (%s a rank, pinned on every rank)",
                        humanb(emb_max).c_str()),
                    "the embedding", emb_room_why, pools_parts,
                    lockable_room(0, pools_still, table_headroom(), false, &rest_why));
                return RAD_E_NOMEM;
            }
            emb = TablePlacement::Vram;
            emb_why = "the host cannot pin it: " + emb_room_why;
        } else {
            emb_why = emb_asked ? "as asked"
                                : "pinned in host memory and read over the link in place, so its "
                                  "VRAM goes to the KV cache and the experts";
        }
    } else {
        emb_why = emb_on_card_why_.empty() ? "as asked" : emb_on_card_why_;
    }
    /* Brilliance, one process per card: each rank measured its own process's room; the embedding goes
     * where every rank can hold it, or the ranks would split their cards differently. */
    if (ppc_) {
        bool ram = emb == TablePlacement::Ram;
        RAD_TRY(ppc_agree_all_true("plan.embedding_ram", &ram));
        if (emb == TablePlacement::Ram && !ram) {
            emb = TablePlacement::Vram;
            emb_why = "another card's process cannot pin its shard";
        }
    }
    cfg_.embedding_resolved = emb;
    cfg_.embedding_host_mib = emb == TablePlacement::Ram ? align_up(emb_max, MiB) / MiB : 0;

    /* Encoder towers: ram pins at startup, disk pins only for an encoder pass. A rank
     * reads the tower weights every rank holds whole and its share of those tensor parallelism
     * cuts, and the pin is what the process does not hold yet (tower_need). Decided before the
     * n-gram table, whose tests need the final statics and the memory still to be pinned. A
     * rank's tower bytes leave out the lookup tables the embedding pins (tower_pin_bytes); the
     * card test below and the split in Engine::plan read that figure. */
    std::vector<int64_t> tower_bytes;
    for (const WeightFootprint& wf : wfs) tower_bytes.push_back(tower_pin_bytes(wf, emb));
    int64_t tower_max = 0;
    for (int64_t b : tower_bytes) tower_max = std::max(tower_max, b);
    TablePlacement tw = cfg_.tower_placement;
    if (tw == TablePlacement::Disk) {
#if defined(_WIN32)
        if (tower_max <= 0 || wfs.size() != 1 || wfs.front().tower_lookup ||
            !wfs.front().routed || !meta_.arch_id || std::strcmp(meta_.arch_id, "qwen4exp") ||
            ranks_[0]->program.encoder_name != "vision" ||
            !(ranks_[0]->program.encoder.modalities & RAD_MM_IMAGE) ||
            ranks_[0]->program.audio_encoder.modalities) {
            RAD_ERR("--vision-tower-placement disk needs a Qwen4 MoE vision tower with media enabled");
            return RAD_E_UNSUPPORTED;
        }
        Rank& rank = *ranks_.front();
        RAD_TRY(rank.disk_tower.plan(rank.program, *file_, wfs.front().tower_weights));
        RAD_INFO("vision disk: %zu weights, no persistent tower pins, %s temporary pins per pass",
                 rank.disk_tower.slots.size(), humanb(rank.disk_tower.pins).c_str());
#else
        return RAD_E_UNSUPPORTED;
#endif
    }
    /* Brilliance: towers left to their default go to host memory when the card cannot hold them
     * beside a KV pool for one --max-model-len sequence (at least a MiB: the pools refuse an empty
     * one), and the host can pin them. LTX-2.5's Gemma text encoder (14 GiB) and its DiT fill a
     * 32 GB card with nothing left for the cache, so a profile with only `model:` stopped at
     * start (2026-11-20); upstream's GUIDE has its users name `vision-tower-placement: ram`. A
     * placement the operator named is kept, and in a fleet the claim was sized before this (with
     * the towers where they were asked), so there the resolver's refusal names the flag instead. */
    std::string tw_why;
    if (tw == TablePlacement::Vram && !cfg_.tower_placement_given && tower_max > 0 && !in_fleet_) {
        std::vector<VramFacts> with = facts;
        int64_t fixed = 0;
        for (size_t i = 0; i < with.size(); ++i) {
            if (emb == TablePlacement::Ram) with[i].statics -= emb_bytes[i];
            fixed = std::max(fixed, with[i].statics);
        }
        VramBudget tb;
        const int tst = vram_budget_trial(cfg_, with, &tb);
        const int64_t kv_need = std::max<int64_t>(kv_floor, MiB);
        /* The trial refuses an empty KV share itself (RAD_E_NOMEM, its split still filled in),
         * which is exactly the case this moves the towers for. A card the fixed costs overrun
         * before any weight (claimable <= 0) is not helped by moving them. */
        const bool judged = (tst == RAD_OK || tst == RAD_E_NOMEM) && tb.claimable > 0;
        const bool over = judged && fixed >= tb.claimable;
        const bool no_kv = judged && !over && tb.kv < kv_need;
        if (over || no_kv) {
            const std::string card_why =
                over ? fmt("on the card the fixed weights want %s of the %s it can give, which "
                           "leaves the KV cache nothing", humanb(fixed).c_str(),
                           humanb(tb.claimable).c_str())
                     : fmt("on the card they leave the KV pool %s, short of the %s it needs",
                           humanb(tb.kv).c_str(), humanb(kv_need).c_str());
            std::string why;
            /* What the towers would pin that this process does not hold yet (tower_need): a
             * tower another model of the process holds, or every rank's whole copy, once. */
            int64_t pin = 0;
            const bool laid = tower_need(wfs, emb, &pin) == RAD_OK;
            if (!laid) why = "the towers could not be laid out to be pinned (the error above)";
            const int64_t tower_still = pools_still + (int64_t)ranks_.size() * cfg_.embedding_host_mib * MiB;
            const std::vector<HostPart> parts = still_parts(true, false);
            if (laid && lockable_room(pin, tower_still, table_headroom(), false, &why, &parts)) {
                tw = TablePlacement::Ram;
                tw_pin = pin;
                tw_why = card_why + ", so they are pinned in host memory and read over the link "
                                    "once a request (set --vision-tower-placement vram to keep "
                                    "them on the card)";
            } else {
                /* Kept on the card: the resolver then refuses with the split and the fix. */
                RAD_WARN("placement: the encoder towers (%s a rank) stay on the card: %s, and the "
                         "host cannot pin them: %s", humanb(tower_max).c_str(), card_why.c_str(),
                         why.c_str());
            }
        }
    }
    if (tw == TablePlacement::Ram && tw_why.empty()) {
        if (tower_max == 0) {
            if (cfg_.mm_max_patches == 0)
                RAD_ERR("--vision-tower-placement ram: --mm-max-patches 0 asked for no media, so "
                        "this server declares no encoder tower to place");
            else
                RAD_ERR("--vision-tower-placement ram: this model has no encoder tower (no weight "
                        "its architecture reads once per request)");
            return RAD_E_INVAL;
        }
        std::string why;
        RAD_TRY(tower_need(wfs, emb, &tw_pin));
        const int64_t tower_still = pools_still + (int64_t)ranks_.size() * cfg_.embedding_host_mib * MiB;
        const std::vector<HostPart> parts = still_parts(true, false);
        if (!lockable_room(tw_pin, tower_still, table_headroom(), false, &why, &parts)) {
            std::string rest_why;
            log_table_room_refusal(
                "--vision-tower-placement",
                fmt("the encoder towers (%s a rank, %s to pin: each copy once a process)",
                    humanb(tower_max).c_str(), humanb(tw_pin).c_str()),
                "the towers", why, parts,
                lockable_room(0, tower_still, table_headroom(), false, &rest_why));
            return RAD_E_NOMEM;
        }
    }
    if (ppc_) {   /* the same rule for the towers, which a rank may have moved to host memory itself */
        bool ram = tw == TablePlacement::Ram;
        RAD_TRY(ppc_agree_all_true("plan.tower_ram", &ram));
        if (tw == TablePlacement::Ram && !ram) {
            RAD_WARN("placement: the encoder towers stay on the card: another card's process cannot "
                     "pin them");
            tw = TablePlacement::Vram;
        }
    }
    cfg_.tower_resolved = tw;
    tower_pin_ = tw == TablePlacement::Ram ? tw_pin : 0;
    if (tw == TablePlacement::Disk) {
        /* Advisory only: the read happens when an image arrives, and a request that finds the
         * room missing fails by name while text serving goes on. */
        std::string why;
        if (!lockable_room(ranks_.front()->disk_tower.pins, 0, host_margin_bytes(), false, &why))
            RAD_WARN("--vision-tower-placement disk: the encoder towers (%s) will not fit in host "
                     "memory for an encode on this host today: %s. A picture will be refused with "
                     "RAD_E_NOMEM until room is back.", humanb(tower_max).c_str(), why.c_str());
    }

    TablePlacement ng = cfg_.ngram_placement;
    std::string ng_why;
    /* The fastest tier with room: the card (every rank holds the whole table), then a RAM copy,
     * then the container. */
#if defined(_WIN32)
    if (card_attempt_ && (!card_pool_sizes(cfg_) ||
        !brl::brt::card_bytes_fit({pools_still, cfg_.embedding_host_mib * MiB, tw_pin})))
        return RAD_E_INVAL;
#endif
    const int64_t still = (int64_t)ranks_.size() * cfg_.host_pool_total_mib() * MiB +
                          prefix_tier_pins() + host_late + tw_pin;
    int64_t need = align_up(ngram_bytes, (int64_t)2 << 20);
    const char* copy = ngram_device ? "a pinned copy the card reads" : "a locked copy";
    /* ram=DIR: the copy is a file other engines map too. One already complete costs this engine
     * no host memory for the table; a weight under kTableShareMin beside it (the scale) is a
     * private copy either way. */
    std::string share_note;
    if (!cfg_.ngram_share_dir.empty() && ngram_bytes > 0) {
        if (!ngram_device) {
            RAD_ERR("--ngram-placement ram=%s: only the pinned copy a card reads is shared, and no "
                    "loaded kernel plugin reads an n-gram table on a card (embed_lookup_q has host "
                    "kernels only), so the host gather would read a private locked copy. Use ram "
                    "or disk.", cfg_.ngram_share_dir.c_str());
            return RAD_E_INVAL;
        }
        share_note = fmt("a file in %s that other engines share", cfg_.ngram_share_dir.c_str());
        if (file_ && !ranks_.empty()) {
            const Program& prog = ranks_.front()->program;
            int64_t ready_bytes = 0;
            for (size_t i = 1; i < prog.weights.size(); ++i) {
                const WeightInfo& w = prog.weights[i];
                if (!is_ngram_table(prog, (rad_weight)i) || w.n_sel < 1) continue;
                const RadFileEntry* e = file_->find(w.source);
                if (!e) continue;
                const RadFilePlane& p0 = file_->plane(*e, w.sel[0]);
                if ((int64_t)p0.bytes < kTableShareMin) continue;
                const std::string id =
                    table_share_id(file_->path(), (int64_t)p0.offset, (int64_t)p0.bytes);
                if (table_share_is_ready(cfg_.ngram_share_dir, id, (int64_t)p0.bytes))
                    ready_bytes += (int64_t)p0.bytes;
            }
            if (ready_bytes > 0) {
                need = align_up(std::max<int64_t>(ngram_bytes - ready_bytes, 0),
                                (int64_t)2 << 20);
                share_note = fmt("complete shared file(s) in %s already hold %.2f GiB of it, which "
                                 "takes no memory of this engine's own for the table",
                                 cfg_.ngram_share_dir.c_str(),
                                 (double)ready_bytes / (double)(1ull << 30));
            }
        }
    }
    auto card_holds = [&](std::string* why) {
        std::vector<VramFacts> with = facts;
        int64_t fixed = 0;
        for (size_t i = 0; i < with.size(); ++i) {
            VramFacts& f = with[i];
            f.statics += ngram_bytes;
            if (emb == TablePlacement::Ram) f.statics -= emb_bytes[i];
            if (tw == TablePlacement::Ram || tw == TablePlacement::Disk) f.statics -= tower_bytes[i];
            fixed = std::max(fixed, f.statics);
        }
        /* Use `fixed`, not the trial's statics: the split clamps those to the card and would
         * stream every expert, so the trial alone cannot report a misfit. */
        VramBudget tb;
        const int st = vram_budget_trial(cfg_, with, &tb);
        const bool over = st == RAD_OK && fixed >= tb.claimable;
        /* The experts must keep a tier: when the cache lends, those the host pool cannot hold
         * have only the card. */
        const bool starved = st == RAD_OK && tb.lends && tb.expert_ceiling > 0 &&
                             tb.experts < tb.expert_floor;
        if (st == RAD_OK && !over && !starved && tb.kv >= kv_floor)
            return true;
        if (st != RAD_OK)
            *why = "the card cannot hold the other weights with it";
        else if (over)
            *why = fmt("with it the fixed weights want %s of a card that has %s to give",
                       humanb(fixed).c_str(), humanb(tb.claimable).c_str());
        else if (starved)
            *why = fmt("with it on the card the experts get %s, short of the %s the pinned host "
                       "pool cannot hold", humanb(tb.experts).c_str(),
                       humanb(tb.expert_floor).c_str());
        else
            *why = fmt("with it on the card the KV pool is %s, short of the %s one "
                       "--max-model-len sequence needs", humanb(tb.kv).c_str(),
                       humanb(kv_floor).c_str());
        return false;
    };
    if (ngram_bytes == 0) {
        if (ng != TablePlacement::Auto)
            RAD_WARN("--ngram-placement %s: this model has no n-gram table, so there is nothing to "
                     "place", table_placement_name(ng));
        ng = TablePlacement::Disk;
    } else if (ng == TablePlacement::Vram) {
        std::string why;
        if (!ngram_device) {
            RAD_ERR("--ngram-placement vram: no loaded kernel plugin reads an n-gram table on a "
                    "card (embed_lookup_q has host kernels only), so it is read from host memory "
                    "or the container: ram or disk");
            return RAD_E_INVAL;
        }
        if (!card_holds(&why)) {
            RAD_ERR("--ngram-placement vram: the n-gram table (%s, all of it on every card) does "
                    "not fit: %s. Use ram, disk or auto.", humanb(ngram_bytes).c_str(),
                    why.c_str());
            return {RAD_E_NOMEM, true};
        }
        ng_why = "as asked";
    } else if (ng == TablePlacement::Disk) {
        if (!ngram_host) {
            RAD_ERR("--ngram-placement disk: no loaded kernel plugin gathers an n-gram table on "
                    "the host, which is what reads it from the container. Use vram, ram or auto.");
            return RAD_E_INVAL;
        }
        ng_why = "as asked";
    } else {
        std::string card_why, ram_why;
        bool card = ng == TablePlacement::Auto && ngram_device && card_holds(&card_why);
        /* Brilliance, one process per card: each rank measures its own process, and all of them take
         * one tier. */
        if (ppc_) {
            const bool mine = card;
            RAD_TRY(ppc_agree_all_true("plan.ngram_card", &card));
            if (mine && !card) card_why = "another card cannot hold it";
        }
        const std::vector<HostPart> parts = still_parts(true, true);
        /* Brilliance: auto keeps the host floor beside the copy (place/ngram_auto.h); an explicit
         * ram keeps the configured headroom. */
        const int64_t margin = ng == TablePlacement::Auto ? ngram_auto_margin(host_margin_bytes())
                                                          : host_margin_bytes();
        bool room = !card && lockable_room(need, still, margin, !ngram_device, &ram_why, &parts);
        if (ppc_) {
            const bool mine = room;
            RAD_TRY(ppc_agree_all_true("plan.ngram_room", &room));
            if (mine && !room) ram_why = "another card's process has no room for it";
        }
#if defined(_WIN32)
        const bool file_preferred = true;
#else
        const bool file_preferred = false;
#endif
        const int64_t total = meminfo_bytes("MemTotal");
        NgramAutoIn ain;
        ain.device = ngram_device;
        ain.host = ngram_host;
        ain.card_holds = card;
        ain.ram_room = room;
        ain.file_preferred = file_preferred;
        ain.need = need;
        ain.total = total;
        const NgramAutoTier at = ngram_auto_choose(ain);
        if (ng == TablePlacement::Ram) {
            if (!room) {
                RAD_ERR("--ngram-placement ram: the n-gram table (%s) cannot be held in memory as "
                        "%s: %s", humanb(ngram_bytes).c_str(), copy, ram_why.c_str());
                return RAD_E_NOMEM;
            }
            ng_why = share_note.empty() ? std::string("as asked") : "as asked, as " + share_note;
        } else if (at == NgramAutoTier::Vram) {
            ng = TablePlacement::Vram;
            ng_why = "the card holds it beside the other weights and a KV pool for one "
                     "--max-model-len sequence";
        } else if (at == NgramAutoTier::Ram) {
            ng = TablePlacement::Ram;
            ng_why = fmt("%sthe memory%s and the cgroups allow %s with %s to spare",
                         ngram_device ? (card_why + "; ").c_str() : "",
                         ngram_device ? "" : ", the memlock limit", copy, humanb(margin).c_str());
        } else if (at == NgramAutoTier::Disk && room) {
            /* Brilliance: Windows, a copy that would fit but would lock more than a quarter of
             * RAM; the prefetched file read serves cold prefill at the warm speed. */
            ng = TablePlacement::Disk;
            ng_why = fmt("%s%s would fit, but it would lock %s, more than a quarter of the %s of "
                         "RAM, for the process's life; the rows are read from the file, which "
                         "the gather prefetches (set ngram-placement: ram to pin it anyway)",
                         ngram_device ? (card_why + "; ").c_str() : "", copy,
                         humanb(need).c_str(), humanb(total).c_str());
        } else if (at == NgramAutoTier::Disk) {
            ng = TablePlacement::Disk;
            ng_why = fmt("%s%s does not fit beside the %s auto keeps free (the larger of 6 GiB "
                         "and --host-headroom-mib): %s",
                         ngram_device ? (card_why + "; ").c_str() : "", copy,
                         humanb(margin).c_str(), ram_why.c_str());
        } else {
            RAD_ERR("--ngram-placement auto: the n-gram table (%s) has nowhere to go: %s; %s does "
                    "not fit (%s); and no loaded kernel plugin gathers it on the host, which is "
                    "what reads it from the container", humanb(ngram_bytes).c_str(),
                    card_why.c_str(), copy, ram_why.c_str());
            return {RAD_E_NOMEM, ngram_device && !card};
        }
    }
    cfg_.ngram_resolved = ng;
    ngram_ram_bytes_ = ngram_bytes > 0 && ng == TablePlacement::Ram ? need : 0;
    ngram_ram_pins_ = ngram_bytes > 0 && ng == TablePlacement::Ram && ngram_device
                          ? align_up(ngram_bytes, (int64_t)2 << 20) : 0;

    if (emb_max > 0)
        RAD_INFO("placement: token embedding (%s a rank) %s%s: %s", humanb(emb_max).c_str(),
                 table_placement_name(emb), emb_asked ? "" : " (default)", emb_why.c_str());
    if (ngram_bytes > 0)
        RAD_INFO("placement: n-gram table (%s) %s%s: %s", humanb(ngram_bytes).c_str(),
                 table_placement_name(ng),
                 cfg_.ngram_placement == TablePlacement::Auto ? " (auto)" : "", ng_why.c_str());
    decide("--embedding-placement", table_placement_name(emb),
           emb_max > 0 ? fmt("the table is %s a rank: %s", humanb(emb_max).c_str(), emb_why.c_str())
                       : emb_why);
    if (tower_max > 0)
        RAD_INFO("placement: encoder towers (%s a rank) %s%s", humanb(tower_max).c_str(),
                 table_placement_name(tw),
                 !tw_why.empty()            ? (" (default): " + tw_why).c_str()
                 : tw == TablePlacement::Disk ? ": read from the local container per encoder pass"
                 : tw == TablePlacement::Ram ? ": pinned in host memory once for every rank and "
                                               "model that holds them, accessed over the link during encoding"
                                             : " (default)");
    decide("--vision-tower-placement", tower_max > 0 ? table_placement_name(tw) : "n/a",
           tower_max == 0 ? std::string("this server declares no encoder tower")
           : tw == TablePlacement::Disk ? "read on demand, pinned only during an encoder pass"
           : tw == TablePlacement::Ram
               ? fmt("the towers are %s a rank, %s of them not yet pinned in this process%s",
                     humanb(tower_max).c_str(), humanb(tw_pin).c_str(),
                     tw_why.empty() ? "" : (": " + tw_why).c_str())
               : fmt("the towers are %s a rank", humanb(tower_max).c_str()));
    has_ngram_ = ngram_bytes > 0;
    decide("--ngram-placement", ngram_bytes > 0 ? table_placement_name(ng) : "n/a",
           ngram_bytes > 0 ? fmt("the table is %s: %s", humanb(ngram_bytes).c_str(), ng_why.c_str())
                           : std::string("this model has no n-gram table"));
    return RAD_OK;
}

/* ================================================================== 2. metadata */
/* The model's metadata only: architecture id, dimensions, quantisation, vocab. Which weights exist
 * is the architecture plugin's answer at declare, not the container's. */
namespace {

/* A container is a file starting with the magic; anything else (a checkpoint directory, a
 * .safetensors, an index, a .gguf) is a checkpoint. A .rad path is always opened as a container,
 * so its reader reports what is wrong with it. */
bool is_container(const std::string& path) {
    if (path.size() > 4 && path.compare(path.size() - 4, 4, ".rad") == 0) return true;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint32_t magic = 0;
    const bool got = std::fread(&magic, 4, 1, f) == 1;
    std::fclose(f);
    return got && magic == RAD_MAGIC;
}

}  /* namespace */

WeightSourceFn Engine::sources() const {
    /* --weight-sidecar: a sidecar's entry answers before the container's of the same name.
     * Brilliance: side_ (a replacing sidecar or the drafter) first, then ext_ (an extension
     * sidecar), then the container; the names of the three never overlap except where a
     * replacing sidecar stands in for the container's. */
    if (file_ && (side_ || ext_)) {
        const WeightSourceFn main = rad_container_sources(*file_);
        const WeightSourceFn side = side_ ? rad_container_sources(*side_) : WeightSourceFn{};
        const WeightSourceFn ext = ext_ ? rad_container_sources(*ext_) : WeightSourceFn{};
        return [side, ext, main](const std::string& name, const Program& prog, WeightSource* out) {
            if (side) {
                const int st = side(name, prog, out);
                if (st != RAD_E_NOTFOUND) return st;
            }
            if (ext) {
                const int st = ext(name, prog, out);
                if (st != RAD_E_NOTFOUND) return st;
            }
            return main(name, prog, out);
        };
    }
    if (file_) return rad_container_sources(*file_);
    return ckpt_src_ ? ckpt_src_->fn() : WeightSourceFn{};
}

/* Brilliance: see engine.h. side_ before ext_, the order sources() answers in. */
const RadFileEntry* Engine::side_entry(const std::string& name, const RadFile** from) const {
    *from = nullptr;
    for (const RadFile* f : { side_.get(), ext_.get() }) {
        if (!f) continue;
        if (const RadFileEntry* e = f->find(name)) {
            *from = f;
            return e;
        }
    }
    return nullptr;
}

/* --weight-sidecar FILE, a container rad-sidecar wrote from the model's container: each of its
 * entries stands in for the container's entry of the same name -- the same logical rank and shape,
 * any encoding (a bf16 linear as llama.cpp's q8_0, say) -- so declare sees the sidecar's encoding
 * (rad_weight_encoding) and the load reads the sidecar's planes. Numbers are chosen offline, by the
 * quantiser rad-sidecar runs (abi/rad_abi.h: a lossy step is the quantiser's job), and served as
 * stored. Refused at open: a file that is not a container, a sidecar written from a container of
 * another size or architecture, an entry the container does not hold or holds at another rank or
 * shape, a routed expert's entry (experts sit at a fixed stride the container's own expert
 * directory addresses). Empty (the default): no second file, the container answers alone.
 * A sidecar that states sidecar.added_entries (rad-sidecar --add) also serves entries the container
 * lacks, as weights a plugin declares beyond it; one that replaces nothing is not bound to the
 * container's size.
 *
 * Brilliance: an extension sidecar (`sidecar.kind` = extension; rad-sidecar --mmproj writes one
 * from llama.cpp's mmproj) adds what the container lacks instead: every entry is a name the
 * container does not hold (a vision tower's `v.*`), and its metadata (vision_config.*,
 * processor.*, radiance.encoder, ...) joins the model's, refused where it would change a value the
 * container states. The text container stays as it is (Mistral Medium 3.5's 78 GB). */
int Engine::open_weight_sidecar() {
    /* Brilliance: an extension sidecar has a slot of its own (ext_) and serves beside a drafter;
     * a replacing sidecar shares side_ with the drafter and is refused beside one, below, once
     * the file says which it is. */
    ext_.reset();
    if (!side_is_drafter_) side_.reset();
    if (cfg_.weight_sidecar.empty()) return RAD_OK;
    const char* path = cfg_.weight_sidecar.c_str();
    if (!file_) {
        RAD_ERR("--weight-sidecar %s: a sidecar replaces entries of a .rad container, and %s is a "
                "checkpoint", path, cfg_.model.c_str());
        return RAD_E_INVAL;
    }
    /* Brilliance: a sidecar that is not on disk is said so in one line (a file of its own, easy to leave
     * behind), as a missing draft-model is. */
    if (struct stat st{}; ::stat(path, &st) != 0 && (errno == ENOENT || errno == ENOTDIR)) {
        RAD_ERR("--weight-sidecar %s: the model's weight sidecar is not there. It is a file of its own: "
                "run \"Brilliance Server.cmd\" <profile> -Fetch for the sidecar declared with "
                "'# brilliance-fetch-sidecar:', give another copy (-Sidecar FILE), or serve "
                "without it (-Sidecar off, or remove weight-sidecar:)", path);
        return RAD_E_IO;
    }
    auto side = std::make_unique<RadFile>();
    RAD_TRY(side->open(path));
    int64_t of_bytes = -1, adds = 0;
    const bool bound = side->get_i("sidecar.container_bytes", &of_bytes) && of_bytes == file_->size();
    side->get_i("sidecar.added_entries", &adds);
    const std::string a_side = side->str(side->header().arch_id), a_main = file_->str(file_->header().arch_id);
    if (a_side != a_main) {
        RAD_ERR("--weight-sidecar %s: its architecture is '%s', the container's '%s'", path,
                a_side.c_str(), a_main.c_str());
        return RAD_E_FORMAT;
    }
    if (side->entry_count() <= 0) {
        RAD_ERR("--weight-sidecar %s holds no entries", path);
        return RAD_E_FORMAT;
    }
    const bool extension = !std::strcmp(side->get_s("sidecar.kind", ""), "extension");
    if (extension) return open_extension_sidecar(std::move(side));
    if (side_is_drafter_) {
        RAD_ERR("--weight-sidecar %s replaces entries of %s, and --draft-model %s is served from the "
                "same second container slot; give one (an extension sidecar, such as a picture tower "
                "rad-sidecar --mmproj writes, serves beside a drafter)", path, cfg_.model.c_str(),
                cfg_.draft_model.c_str());
        return RAD_E_INVAL;
    }
    int64_t bytes = 0, replaced = 0, added = 0, added_bytes = 0, n_replaced = 0;
    std::map<std::string, int> forms;
    for (int64_t i = 0; i < side->entry_count(); ++i) {
        const RadFileEntry& s = side->entry(i);
        const std::string name = side->str(s.name);
        const RadFileEntry* m = file_->find(name);
        if (!m && adds > 0) {
            if (s.expert >= 0 || !rad_enc_valid(&side->encoding(s))) {
                RAD_ERR("--weight-sidecar %s: added '%s' is an expert's or carries a malformed encoding", path,
                        name.c_str());
                return RAD_E_FORMAT;
            }
            ++added;
            added_bytes += (int64_t)s.bytes;
            continue;
        }
        if (!m) {
            RAD_ERR("--weight-sidecar %s: '%s' is not an entry of %s", path, name.c_str(), cfg_.model.c_str());
            return RAD_E_NOTFOUND;
        }
        if (!bound) {
            RAD_ERR("--weight-sidecar %s: it was written from a container of %lld bytes, and %s holds %lld; "
                    "a sidecar serves only the container rad-sidecar read", path, (long long)of_bytes,
                    cfg_.model.c_str(), (long long)file_->size());
            return RAD_E_FORMAT;
        }
        ++n_replaced;
        bool same = s.rank == m->rank;
        for (uint32_t k = 0; same && k < s.rank && k < RAD_MAX_RANK; ++k) same = s.shape[k] == m->shape[k];
        if (!same) {
            RAD_ERR("--weight-sidecar %s: '%s' is a rank-%u weight there and a rank-%u one of another "
                    "shape in the container; a sidecar re-encodes a weight, it does not reshape it", path,
                    name.c_str(), (unsigned)s.rank, (unsigned)m->rank);
            return RAD_E_SHAPE;
        }
        if (s.expert >= 0 || m->expert >= 0) {
            RAD_ERR("--weight-sidecar %s: '%s' is a routed expert's weight, which the container's expert "
                    "directory addresses at a fixed stride; a sidecar replaces only other weights", path,
                    name.c_str());
            return RAD_E_INVAL;
        }
        if (!rad_enc_valid(&side->encoding(s))) {
            RAD_ERR("--weight-sidecar %s: '%s' carries a malformed encoding", path, name.c_str());
            return RAD_E_FORMAT;
        }
        char e[160];
        rad_enc_format(&side->encoding(s), e, sizeof e);
        ++forms[e];
        bytes += (int64_t)s.bytes;
        replaced += (int64_t)m->bytes;
    }
    std::string fl;
    for (const auto& [f, n] : forms) fl += fmt("%s%d x %s", fl.empty() ? "" : ", ", n, f.c_str());
    RAD_INFO("weight sidecar: %lld entries, %s in place of the container's %s, read from %s "
             "(--weight-sidecar): %s", (long long)n_replaced, humanb(bytes).c_str(),
             humanb(replaced).c_str(), path, fl.c_str());
    if (added)
        RAD_INFO("weight sidecar: %lld entries the container lacks, %s, added (sidecar.added_entries)",
                 (long long)added, humanb(added_bytes).c_str());
    side_ = std::move(side);
    return RAD_OK;
}

/* Brilliance: an extension sidecar (see open_weight_sidecar): its entries are new names, its
 * metadata joins the model's. */
int Engine::open_extension_sidecar(std::unique_ptr<RadFile> side) {
    const char* path = cfg_.weight_sidecar.c_str();
    int64_t bytes = 0;
    for (int64_t i = 0; i < side->entry_count(); ++i) {
        const RadFileEntry& s = side->entry(i);
        const std::string name = side->str(s.name);
        if (file_->find(name)) {
            RAD_ERR("--weight-sidecar %s: '%s' is already an entry of %s; an extension sidecar adds "
                    "weights the container lacks and replaces none", path, name.c_str(),
                    cfg_.model.c_str());
            return RAD_E_INVAL;
        }
        /* Brilliance: beside a drafter (side_), the tower and the head never resolve to each other's
         * weights: no name of one is a name of the other. */
        if (side_is_drafter_ && side_ && side_->find(name)) {
            RAD_ERR("--weight-sidecar %s: '%s' is an entry of the draft model %s too; an extension "
                    "sidecar served beside a drafter shares no weight name with it", path,
                    name.c_str(), cfg_.draft_model.c_str());
            return RAD_E_INVAL;
        }
        if (s.expert >= 0) {
            RAD_ERR("--weight-sidecar %s: '%s' is a routed expert's weight; an extension sidecar "
                    "adds only other weights", path, name.c_str());
            return RAD_E_INVAL;
        }
        if (!rad_enc_valid(&side->encoding(s))) {
            RAD_ERR("--weight-sidecar %s: '%s' carries a malformed encoding", path, name.c_str());
            return RAD_E_FORMAT;
        }
        bytes += (int64_t)s.bytes;
    }
    /* The metadata: every key but the sidecar's own bookkeeping, added where the container has
     * none and refused where it states another value. */
    int64_t added = 0;
    for (int64_t i = 0; i < side->meta_count(); ++i) {
        const RadFileKV& kv = side->meta_at(i);
        const std::string key = side->str(kv.key);
        if (key.rfind("sidecar.", 0) == 0) continue;
        /* Brilliance: the drafter's configuration is its own file's; an extension beside it adds
         * nothing under `draft.` or `drafter.`. */
        if (side_is_drafter_ && (key.rfind("draft.", 0) == 0 || key.rfind("drafter.", 0) == 0)) {
            RAD_ERR("--weight-sidecar %s: its metadata '%s' is a drafter's key, and the draft model %s "
                    "states the drafter; an extension sidecar served beside a drafter adds none",
                    path, key.c_str(), cfg_.draft_model.c_str());
            return RAD_E_INVAL;
        }
        std::string val;
        switch (kv.type) {
            case RAD_P_INT:  val = fmt("%lld", (long long)kv.v.i); break;
            case RAD_KV_F64: val = fmt("%.17g", kv.v.f); break;
            default:         val = side->str(kv.v.s); break;
        }
        bool have = false;
        for (size_t k = 0; k < meta_kv_k_.size(); ++k) {
            if (meta_kv_k_[k] != key) continue;
            have = true;
            if (meta_kv_v_[k] != val) {
                RAD_ERR("--weight-sidecar %s: metadata '%s' is '%s' there and '%s' in %s; an "
                        "extension sidecar adds metadata and changes none", path, key.c_str(),
                        val.c_str(), meta_kv_v_[k].c_str(), cfg_.model.c_str());
                return RAD_E_INVAL;
            }
        }
        if (have) continue;
        meta_kv_k_.push_back(key);
        meta_kv_v_.push_back(val);
        ++added;
    }
    meta_kv_kp_.clear(); meta_kv_vp_.clear();
    for (auto& s : meta_kv_k_) meta_kv_kp_.push_back(s.c_str());
    for (auto& s : meta_kv_v_) meta_kv_vp_.push_back(s.c_str());
    meta_.n_kv   = (int)meta_kv_kp_.size();
    meta_.kv_key = meta_kv_kp_.data();
    meta_.kv_val = meta_kv_vp_.data();
    RAD_INFO("weight sidecar (extension): %lld entries, %s added to %s, and %lld metadata keys, "
             "read from %s (--weight-sidecar)%s", (long long)side->entry_count(),
             humanb(bytes).c_str(), cfg_.model.c_str(), (long long)added, path,
             side_is_drafter_ ? ", beside the draft model" : "");
    ext_ = std::move(side);   /* Brilliance: its own slot (ext_), so a drafter keeps side_ */
    return RAD_OK;
}

/* --draft-model FILE, a drafter container rad-drafter wrote for this model: an EAGLE head's weights,
 * none of them a name the model container holds (the head's layers numbered after the trunk's), and its configuration under
 * `draft.` (with `drafter.target_*` naming the model it was made for). Its keys join the model's
 * metadata, so the architecture plugin sees the same `draft.` block a merged drafter
 * (rad-convert --draft-model) carries; its entries answer the weight sources first, as a
 * weight sidecar's do (sources()), and are loaded into pools like a sidecar's. The model
 * container is not changed. Refused at open: a file that is not a container, another
 * architecture or width or vocabulary, an entry the model holds, a routed
 * expert, a key outside `draft.` / `drafter.`, and a model container that already carries a
 * drafter. Called from read_metadata with the model's keys read and before the rotary is applied,
 * so a drafter's YaRN keys are seen like a merged one's. */
int Engine::open_draft_model() {
    side_is_drafter_ = false;
    if (cfg_.draft_model.empty()) return RAD_OK;
    const char* path = cfg_.draft_model.c_str();
    /* Brilliance: a drafter that is not on disk is said so in one line, with how to get it or how
     * to go without it, rather than the reader's bare "No such file" (a separate drafter is a
     * download of its own, and is easy to leave behind). Never served without it silently. */
    if (struct stat st{}; ::stat(path, &st) != 0 && (errno == ENOENT || errno == ENOTDIR)) {
        RAD_ERR("--draft-model %s: the model's drafter (speculative decoding) is not there. It is a "
                "file of its own. Run \"Brilliance Server.cmd\" <profile> -Fetch for the companion a profile "
                "declares with '# brilliance-fetch-draft:', or serve without it (-Draft off, "
                "BRILLIANCE_MODEL_DRAFT=off, or remove draft-model: and set num-speculative-tokens: 0)",
                path);
        return RAD_E_IO;
    }
    auto d = std::make_unique<RadFile>();
    RAD_TRY(d->open(path));
    const std::string a_d = d->str(d->header().arch_id), a_m = file_->str(file_->header().arch_id);
    if (a_d != a_m) {
        RAD_ERR("--draft-model %s: its architecture is '%s', the model's '%s'", path, a_d.c_str(),
                a_m.c_str());
        return RAD_E_FORMAT;
    }
    int64_t te = -1, tv = -1;
    if (!d->get_i("drafter.target_n_embd", &te) || !d->get_i("drafter.target_n_vocab", &tv)) {
        RAD_ERR("--draft-model %s names no target (drafter.target_n_embd / drafter.target_n_vocab): "
                "rad-drafter writes them; a model container is passed as --model", path);
        return RAD_E_FORMAT;
    }
    if (te != meta_.n_embd || tv != meta_.n_vocab) {
        RAD_ERR("--draft-model %s was made for a model %lld wide over %lld tokens, and %s is %lld "
                "wide over %lld", path, (long long)te, (long long)tv, cfg_.model.c_str(),
                (long long)meta_.n_embd, (long long)meta_.n_vocab);
        return RAD_E_FORMAT;
    }
    for (const auto& k : meta_kv_k_)
        if (k.rfind("draft.", 0) == 0) {
            RAD_ERR("--draft-model %s: %s already carries a drafter (its `%s` key); serve that one, "
                    "or a container without it", path, cfg_.model.c_str(), k.c_str());
            return RAD_E_INVAL;
        }
    if (d->entry_count() <= 0) {
        RAD_ERR("--draft-model %s holds no entries", path);
        return RAD_E_FORMAT;
    }
    int64_t bytes = 0;
    for (int64_t i = 0; i < d->entry_count(); ++i) {
        const RadFileEntry& e = d->entry(i);
        const std::string name = d->str(e.name);
        if (file_->find(name)) {
            RAD_ERR("--draft-model %s: '%s' is an entry of %s too; a drafter container adds its "
                    "head's weights and replaces none of the model's", path, name.c_str(),
                    cfg_.model.c_str());
            return RAD_E_FORMAT;
        }
        if (e.expert >= 0) {
            RAD_ERR("--draft-model %s: '%s' is a routed expert's weight, which a drafter container "
                    "does not carry", path, name.c_str());
            return RAD_E_INVAL;
        }
        if (!rad_enc_valid(&d->encoding(e))) {
            RAD_ERR("--draft-model %s: '%s' carries a malformed encoding", path, name.c_str());
            return RAD_E_FORMAT;
        }
        bytes += (int64_t)e.bytes;
    }
    int64_t n_keys = 0;
    for (int64_t i = 0; i < d->meta_count(); ++i) {
        const RadFileKV& kv = d->meta_at(i);
        const std::string k = d->str(kv.key);
        if (k.rfind("draft.", 0) != 0 && k.rfind("drafter.", 0) != 0) {
            RAD_ERR("--draft-model %s: its key '%s' is outside `draft.` and `drafter.`", path,
                    k.c_str());
            return RAD_E_FORMAT;
        }
        meta_kv_k_.push_back(k);
        switch (kv.type) {
            case RAD_P_INT:  meta_kv_v_.push_back(fmt("%lld", (long long)kv.v.i)); break;
            case RAD_KV_F64: meta_kv_v_.push_back(fmt("%.17g", kv.v.f)); break;
            default:         meta_kv_v_.push_back(d->str(kv.v.s)); break;
        }
        ++n_keys;
    }
    RAD_INFO("draft model: %lld entries, %s, and %lld keys from %s (--draft-model), served beside %s",
             (long long)d->entry_count(), humanb(bytes).c_str(), (long long)n_keys, path,
             cfg_.model.c_str());
    side_ = std::move(d);
    side_is_drafter_ = true;
    return RAD_OK;
}

int Engine::read_metadata() {
#if defined(_WIN32)
    // A private cold open cannot inspect magic through a separate path-based read.
    if (card_attempt_ && (cfg_.model.size() <= 4 || !cfg_.model.ends_with(".rad"))) return RAD_E_UNSUPPORTED;
#endif
    if (!is_container(cfg_.model)) {
#if defined(_WIN32)
        if (card_attempt_) return RAD_E_UNSUPPORTED;
#endif
        if (!cfg_.draft_model.empty()) {
            RAD_ERR("--draft-model %s: a drafter container is served beside a .rad container, and "
                    "%s is a checkpoint", cfg_.draft_model.c_str(), cfg_.model.c_str());
            return RAD_E_INVAL;
        }
        RAD_TRY(read_checkpoint_metadata());
        return open_weight_sidecar();   /* --weight-sidecar: refused for a checkpoint; nothing when empty */
    }
    file_ = std::make_unique<RadFile>();
#if defined(_WIN32)
#if defined(BRL_BRT_THREADED)
    if (threaded_) {
        if (brl::brt::ppc_rank::active || card_attempt_) return RAD_E_STATE;
        RAD_TRY(file_->open_checked(cfg_.model.c_str(), threaded_.get(), brl::brt::RankEngine::main_file,
                                    &threaded_->reader));
    } else
#endif
    if (auto* launch = brl::brt::ppc_rank::active.get()) {
        RAD_TRY(file_->open_checked(cfg_.model.c_str(), launch, brl::brt::ppc_rank::check_model,
                                   &launch->mapping));
    } else if (card_attempt_) {
        RAD_TRY(file_->open_checked(cfg_.model.c_str(), &card_attempt_->sink,
                                   brl::brt::CardPlacementSink::check_main,
                                   &card_attempt_->sink.main_receipt()));
    } else
#endif
    {
        RAD_TRY(file_->open(cfg_.model.c_str()));
    }

    return read_container_metadata(*file_);
}

int Engine::read_container_metadata(const RadFile& container) {
    const RadFileHeader& h = container.header();
#if defined(_WIN32)
    // A raw invocation may name no provider kernels. Refine only an implicit
    // stock default, never a launcher's choice or the fleet's shared home.
    if (!cfg_.given.count("--radiance-home") && cfg_.radiance_home == os::default_home())
        cfg_.radiance_home = os::provider_home(cfg_.radiance_home, cfg_.kernel_hierarchy,
                                                os::container_provider(container));
#endif
    meta_ = RadModelMeta{};
    meta_.arch_id = container.str(h.arch_id);
    meta_.name    = container.str(h.model_name);
    meta_.quant   = container.str(h.quant);
    // Dyluhn's Hy4.1 keeps its BF16 source descriptor. Only its packed Engram
    // encoding selects the KTQ architecture. Leave older Hy4 EXL3 and INT4 alone.
    if (meta_.arch_id && !std::strcmp(meta_.arch_id, "hyv4flash") && meta_.quant && !*meta_.quant) {
        const auto* table = container.find("blk.1.engram_table.weight");
        if (table && !std::strcmp(container.encoding(*table).scheme, "ktq_eblock"))
            meta_.quant = "ktq";
    }

    auto geti = [&](const char* k, int64_t d) { int64_t v = d; container.get_i(k, &v); return v; };
    auto getf = [&](const char* k, double d) { double v = d; container.get_f(k, &v); return (float)v; };

    /* Keys are RadModelMeta's field names, which rad-convert writes (normalising safetensors or
     * GGUF input) and rad-kbench and rad-tune read. GGUF spellings (`block_count`, ...) are not a
     * fallback: a file lacking these keys was not written by rad-convert and is refused below. */
    meta_.n_layers        = geti("n_layers", 0);
    meta_.n_embd          = geti("n_embd", 0);
    meta_.n_head          = geti("n_head", 0);
    meta_.n_head_kv       = geti("n_head_kv", 0);
    /* Read head_dim, never derive it: it need not equal n_embd/n_head (docs/ARCHITECTURES.md). */
    meta_.head_dim        = geti("head_dim", 0);
    meta_.n_ff            = geti("n_ff", 0);
    meta_.n_vocab         = geti("n_vocab", 0);
    meta_.n_ctx_train     = geti("n_ctx_train", 0);
    meta_.n_expert        = geti("n_expert", 0);
    meta_.n_expert_used   = geti("n_expert_used", 0);
    meta_.n_expert_shared = geti("n_expert_shared", 0);
    /* A configured expert-split whose per-rank count no routed-expert kernel accepts is refused
     * here, at startup, naming the rank, its count and the rule -- not on the first request, where
     * a rank that refuses mid-step leaves its peers waiting in the all-reduce (a 2-rank world hung
     * until the 60 s watchdog exited: 506,6 gave rank 1 six experts against top_k 10, and
     * moe_gemm_mxfp4a8 refuses `top > ne`). A list that does not parse is the block's own refusal
     * at declare (the block names it); this adds the kernel's floor, which the block does not
     * check. It runs before load_plugins(), so whether this model's architecture plugin honours
     * RadBuildCtx::expert_split is not known here; the check therefore applies to every model
     * with routed experts (n_expert > 0), whether or not its plugin reads the key. */
    if (meta_.n_expert > 0 && !cfg_.expert_split.empty()) {
        const std::string why = rad_expert_split_kernel_refusal(
            meta_.n_expert, cfg_.tp, meta_.n_expert_used, 2, cfg_.expert_split.c_str(),
            kRadExpertLimitsGroupedGemm);
        if (!why.empty()) {
            RAD_ERR("%s: %s", cfg_.model.c_str(), why.c_str());
            return RAD_E_INVAL;
        }
    }
    meta_.rms_eps         = getf("rms_eps", 1e-6);
    meta_.rope_theta      = getf("rope_theta", 10000.0);
    /* 1 (abi/rad_builder.h): rotary scaling and its type come from the free-form keys. A
     * `rope_scale` key (the factor alone) is not read. */
    meta_.rope_scale      = 1.0f;

    /* Refuse a container with no dimensions here, by name, rather than at declare. */
    if (meta_.n_layers <= 0 || meta_.n_embd <= 0 || meta_.n_head <= 0 || meta_.n_vocab <= 0) {
        RAD_ERR("%s carries no model dimensions (n_layers=%lld n_embd=%lld n_head=%lld "
                "n_vocab=%lld). A .rad written by rad-convert always does; rad-info prints what "
                "this one holds.", cfg_.model.c_str(), (long long)meta_.n_layers,
                (long long)meta_.n_embd, (long long)meta_.n_head, (long long)meta_.n_vocab);
        return RAD_E_FORMAT;
    }

    /* All other keys verbatim for the plugin. The vectors own the storage; RadModelMeta holds
     * bare pointers. */
    meta_kv_k_.clear(); meta_kv_v_.clear();
    for (int64_t i = 0; i < container.meta_count(); ++i) {
        const RadFileKV& kv = container.meta_at(i);
        meta_kv_k_.push_back(container.str(kv.key));
        switch (kv.type) {
            case RAD_P_INT:  meta_kv_v_.push_back(fmt("%lld", (long long)kv.v.i)); break;
            case RAD_KV_F64: meta_kv_v_.push_back(fmt("%.17g", kv.v.f)); break;
            default:         meta_kv_v_.push_back(container.str(kv.v.s)); break;
        }
    }
    RAD_TRY(open_draft_model());   /* --draft-model: its keys join these; nothing when empty */
    RAD_TRY(apply_rope_scaling());
    meta_kv_kp_.clear(); meta_kv_vp_.clear();
    for (auto& s : meta_kv_k_) meta_kv_kp_.push_back(s.c_str());
    for (auto& s : meta_kv_v_) meta_kv_vp_.push_back(s.c_str());
    meta_.n_kv    = (int)meta_kv_kp_.size();
    meta_.kv_key  = meta_kv_kp_.data();
    meta_.kv_val  = meta_kv_vp_.data();

    RAD_INFO("model: %s  arch=%s  quant=%s  %lld layers  %lld ctx",
             meta_.name && *meta_.name ? meta_.name : "(unnamed)",
             meta_.arch_id, meta_.quant && *meta_.quant ? meta_.quant : "bf16",
             (long long)meta_.n_layers, (long long)meta_.n_ctx_train);
    return open_weight_sidecar();   /* --weight-sidecar; empty = RAD_OK, nothing opened */
}

/* A checkpoint served directly (spec §4.3): config.json or the GGUF header is the metadata, read
 * as rad-convert reads it, and its tensors are the weights. Only encodings served as stored are
 * answered (CheckpointSources); weights needing quantisation are refused after declare. */
int Engine::read_checkpoint_metadata() {
    ckpt_ = std::make_unique<Checkpoint>();
    RAD_TRY(ckpt_->open(cfg_.model));
    ckpt_src_ = std::make_unique<CheckpointSources>(*ckpt_);
    const MetaOwn& mo = ckpt_->meta();
    meta_ = mo.m;
    if (!meta_.name || !*meta_.name) meta_.name = meta_.arch_id;
    if (meta_.n_layers <= 0 || meta_.n_embd <= 0 || meta_.n_head <= 0 || meta_.n_vocab <= 0) {
        RAD_ERR("%s: the checkpoint's configuration states no model dimensions (n_layers=%lld "
                "n_embd=%lld n_head=%lld n_vocab=%lld)", cfg_.model.c_str(),
                (long long)meta_.n_layers, (long long)meta_.n_embd, (long long)meta_.n_head,
                (long long)meta_.n_vocab);
        return RAD_E_FORMAT;
    }
    if (meta_.n_expert > 0 && !cfg_.expert_split.empty()) {
        const std::string why = rad_expert_split_kernel_refusal(
            meta_.n_expert, cfg_.tp, meta_.n_expert_used, 2, cfg_.expert_split.c_str(),
            kRadExpertLimitsGroupedGemm);
        if (!why.empty()) {
            RAD_ERR("%s: %s", cfg_.model.c_str(), why.c_str());
            return RAD_E_INVAL;
        }
    }
    meta_kv_k_ = mo.keys;
    meta_kv_v_ = mo.vals;
    RAD_TRY(apply_rope_scaling());
    meta_kv_kp_.clear(); meta_kv_vp_.clear();
    for (auto& k : meta_kv_k_) meta_kv_kp_.push_back(k.c_str());
    for (auto& v : meta_kv_v_) meta_kv_vp_.push_back(v.c_str());
    meta_.n_kv    = (int)meta_kv_kp_.size();
    meta_.kv_key  = meta_kv_kp_.data();
    meta_.kv_val  = meta_kv_vp_.data();
    RAD_INFO("model: %s  arch=%s  quant=%s  %lld layers  %lld ctx  (checkpoint, %zu tensors, "
             "served as it stands)", meta_.name, meta_.arch_id,
             meta_.quant && *meta_.quant ? meta_.quant : "bf16", (long long)meta_.n_layers,
             (long long)meta_.n_ctx_train, ckpt_->tensors().size());
    return RAD_OK;
}

/* --rope-scaling (format/rope_override.h): write YaRN into the container's rotary keys at load,
 * where the architecture's reader takes them, so a container serves past its trained context
 * without reconversion. A drafter gets the same factor over its own trained length. Then log the
 * rotary and warn if the context exceeds its reach. */
int Engine::apply_rope_scaling() {
    RopeSpec spec;
    if (!rope_spec_parse(cfg_.rope_scaling.c_str(), &spec)) {
        RAD_ERR("--rope-scaling '%s': yarn:FACTOR (above 1) with an optional :ORIG, or none",
                cfg_.rope_scaling.c_str());
        return RAD_E_INVAL;
    }
    if (spec.kind != RopeSpec::Keep) {
        std::string why;
        if (!rope_override_group(meta_kv_k_, meta_kv_v_, spec, "", meta_.n_ctx_train, &why)) {
            RAD_ERR("--rope-scaling %s: %s", cfg_.rope_scaling.c_str(), why.c_str());
            return RAD_E_INVAL;
        }
        RopeKeys kv{ meta_kv_k_, meta_kv_v_ };
        if (kv.any_prefix("draft.")) {
            int64_t dtrain = meta_.n_ctx_train;
            if (const std::string* t = kv.get("draft.max_position_embeddings"))
                dtrain = std::atoll(t->c_str());
            if (!rope_override_group(meta_kv_k_, meta_kv_v_, spec, "draft.", dtrain, &why)) {
                RAD_ERR("--rope-scaling %s: %s", cfg_.rope_scaling.c_str(), why.c_str());
                return RAD_E_INVAL;
            }
        }
    }

    const RopeResolved r = rope_resolve(meta_kv_k_, meta_kv_v_, "");
    const long long want = cfg_.max_ctx > 0 ? (long long)cfg_.max_ctx : (long long)meta_.n_ctx_train;
    if (r.type == "yarn" && r.factor > 1.0) {
        const long long reach = (long long)(r.orig * r.factor);
        RAD_INFO("rope: YaRN factor %g over %lld trained positions -- the rotary reaches %lld; "
                 "--max-model-len %lld%s", r.factor, (long long)r.orig, reach, want,
                 spec.kind == RopeSpec::Yarn ? " (--rope-scaling)" : " (the container's own)");
        if (want > reach)
            RAD_WARN("--max-model-len %lld is past the %lld positions YaRN factor %g covers; "
                     "positions beyond them are extrapolated", want, reach, r.factor);
    } else if (meta_.n_ctx_train > 0 && want > meta_.n_ctx_train &&
               !(r.type == "linear" && r.factor > 1.0)) {
        RAD_WARN("--max-model-len %lld is past the %lld positions the model was trained on and "
                 "nothing scales its rotary, so positions beyond them are extrapolated; a model "
                 "card's YaRN extension is --rope-scaling yarn:FACTOR (docs/YARN.md)", want,
                 (long long)meta_.n_ctx_train);
    }
    return RAD_OK;
}

/* ================================================================== 3 + 4. plugins, declare */
int Engine::load_plugins() {
    int s = rad_tools_load_plugins(cfg_.radiance_home, cfg_.kernel_hierarchy,
                                   meta_.arch_id, meta_.quant ? meta_.quant : "", &plugins_,
                                   ckpt_ && ckpt_->imports() != Checkpoint::Import::None,
                                   /*load_tune=*/device_is_host());
    if (s < 0) {
        /* rad_tools_load_plugins already logged why. A checkpoint whose quantisation the import
         * refused keeps the tool's descriptor, which no plugin claims; the refusal is the reason. */
        if (ckpt_ && !ckpt_->import_refusal().empty() && plugins_.arch_plugin.empty())
            RAD_ERR("quantisation '%s' cannot be imported: %s", meta_.quant ? meta_.quant : "",
                    ckpt_->import_refusal().c_str());
        RAD_ERR("the plugins under %s did not load (above)", cfg_.radiance_home.c_str());
        return s;
    }

    reg_ = rad_tools_registry().share();
    plugins_.registry = reg_.get();
    {
        int base = 0;
        RAD_TRY(rad_engine_claim(plugins_.arch_plugin, cfg_.tp, &base));
        slot_base_ = base;
#if defined(_WIN32)
        if (meta_.arch_id && !std::strcmp(meta_.arch_id, "nemosand"))
            reg_->set_sand_file(cfg_.model);
#endif
        reg_->set_declare_only(cfg_.debug_graph && device_is_host());
#if defined(_WIN32)
        if (const auto* card = card_attempt_) {
            RadDeviceProps props{};
            if (!brl::brt::attempt_monitor::installed() || cfg_.tp != 1 || card->device < 0 ||
                dev_pci_address(card->device) != card->bdf ||
                rad_dev_props(card->device, &props) != RAD_OK || props.device_id != card->device ||
                props.unified || props.n_cu <= 0 || brl::brt::attempt_monitor::failed())
                return RAD_E_DEVICE;
            reg_->set_attempt_wgps(props.n_cu);
        }
#endif
        /* Brilliance: a session's group is the job's, the same in every process whatever slots each
         * has free, and never used again, so a later load meets no earlier load's mailboxes. */
        reg_->set_tp_group(ppc_session_id() ? 4096ll * ppc_session_id() : base);
        RAD_TRY(ppc_agree_files());
        /* Brilliance (ppcfast-041): a job's rank fails its declare at the first refused instance. */
        reg_->set_init_fail_fast(cfg_.ppc_rank >= 0);
#if defined(_WIN32)
        if (card_attempt_ || threaded_) reg_->set_init_fail_fast(true);
#endif
    }
    /* This model's plugin options (rad_abi.h): checked against what the loaded plugins declare
     * (the fleet has done so from the file, before loading; an engine started on its own has not),
     * each plugin getting its own. An architecture plugin reads them from the meta, a kernel's
     * init from its parameters (Registry::init_instance). */
    {
        std::vector<PluginOptionSchema> declared;
        for (const Plugin& pl : reg_->plugins()) declared.push_back({ pl.name, pl.options });
        /* A plugin the file names that this machine does not load (it declined the card at open)
         * passed the fleet's check, which reads declarations without opening anything; it has
         * nothing here to receive its options, so they are set aside rather than refused. */
        PluginOptionSettings mine;
        for (const auto& [plugin, keys] : cfg_.plugin_options) {
            if (reg_->plugin(plugin)) mine[plugin] = keys;
            else RAD_WARN("plugin-options for '%s' are not applied: that plugin is not loaded here",
                          plugin.c_str());
        }
        auto resolved = std::make_shared<ResolvedPluginOptions>();
        RAD_TRY(resolve_plugin_options(declared, mine, resolved.get()));
        for (const std::string& l : describe_plugin_options(*resolved))
            RAD_INFO("plugin options: %s", l.c_str());
        reg_->set_plugin_options(resolved);
        plugin_options_ = resolved;
        const Geometry* own = resolved->params(plugins_.arch_plugin);
        meta_.options   = own ? own->params() : nullptr;
        meta_.n_options = own ? own->n_params() : 0;
    }
    /* Whether this engine serves bounded all-reduce scratch is the model's answer, not a key: the
     * block that builds the rows knows whether its pool is worth bounding
     * (RadArchProbe::ar_slots_bounded), and a model that says nothing - every model whose rows have
     * no window loop, and every plugin predating the field - is served the whole-message slots it has
     * always been served. Per engine, like the group above: two models on one box answer differently,
     * and a row that cannot window still declines on its own whatever its model asked for. */
    RadArchProbe probe{};
    (void)rad_tools_probe(plugins_, meta_, &probe, cfg_.image_gen_max_pixels,
                          cfg_.image_gen_max_refs);
    reg_->set_ar_windowed(probe.ar_slots_bounded ? 1 : 0);
    if (probe.ar_slots_bounded)
        RAD_INFO("ar scratch: bounded slots, a wider message through them in windows (this model asks)");
    /* The kernel library's card-to-card count, where it keeps one (Ctx::LinkTraffic). */
#if defined(_WIN32)
    Ctx::set_traffic_source(transport::View()->traffic);
#else
    Ctx::set_traffic_source(nullptr);
    for (const Plugin& pl : reg_->plugins()) {
        void* f = pl.handle ? dlsym(pl.handle, "r4d_ar_traffic_rank") : nullptr;
        if (f) { Ctx::set_traffic_source(reinterpret_cast<Ctx::TrafficFn>(f)); break; }
    }
    /* Parked all-reduce scratch reclamation hooks (optional; all three required). */
    ar_park_fn_ = nullptr;
    ar_parked_bytes_fn_ = nullptr;
    ar_restore_fn_ = nullptr;
    for (const Plugin& pl : reg_->plugins()) {
        if (!pl.handle) continue;
        void* fp = dlsym(pl.handle, "r4d_ar_park");
        void* fb = dlsym(pl.handle, "r4d_ar_parked_bytes");
        void* fr = dlsym(pl.handle, "r4d_ar_restore");
        if (fp && fb && fr) {
            ar_park_fn_         = reinterpret_cast<long long (*)(long long)>(fp);
            ar_parked_bytes_fn_ = reinterpret_cast<long long (*)(long long, int)>(fb);
            ar_restore_fn_      = reinterpret_cast<int (*)(long long)>(fr);
            break;
        }
    }
#endif
    const Plugin* ap = reg_->plugin(plugins_.arch_plugin);
    arch_step_ = ap ? ap->arch_step : nullptr;
    arch_pass_key_ = ap ? ap->arch_pass_key : nullptr;
    return RAD_OK;
}

/* The metadata a declare sees (core/build/declare_meta.h): meta_ itself, unless --draft-hybrid-max
 * widened the verify window past the head, when a copy also states the head's depth
 * (RAD_META_DRAFT_HEAD_SPEC, read by rad_head_spec()). meta_ is never changed. */
const RadModelMeta& Engine::declare_meta() {
    const bool widened = cfg_.draft_hybrid && !cfg_.draft_suffix && cfg_.n_spec_head > 0 &&
                         cfg_.n_spec_head < cfg_.n_spec;
    if (!widened) return meta_;
    /* Built once and kept: every rank's Program (and a later probe declare) holds pointers into
     * it, so it is never rebuilt under them. */
    const std::string head = std::to_string(cfg_.n_spec_head);
    if (decl_meta_.k.empty() || decl_meta_.v.back() != head)
        return declare_meta_with(meta_, RAD_META_DRAFT_HEAD_SPEC, head, &decl_meta_);
    return decl_meta_.meta;
}

RadBuildCtx Engine::build_ctx(int rank, int64_t max_tok) const {
    RadBuildCtx bc{};
    bc.rank       = rank;
    bc.slot_base  = slot_base_;
    bc.world_size = cfg_.tp;
    bc.max_tok    = max_tok;
    bc.max_seqs   = cfg_.max_seqs;
    bc.max_ctx    = cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;
    bc.max_spec   = cfg_.n_spec;
    /* Preserve the legacy SDK oracle flag. Qwen3.5 and Qwen4 omit their DFlash2
     * drafters for both ordinary prompt lookup and the verify-cost harness. */
    bc.draft_head_off = cfg_.spec_ngram <= 0 ? 0 : cfg_.debug_draft_oracle.empty() ? 1 : 2;
    bc.expert_split = cfg_.expert_split.empty() ? nullptr : cfg_.expert_split.c_str();
    bc.dspark_walk = cfg_.dspark_walk ? 1 : 0;
    bc.draft_tree = draft_tree_ ? 1 : 0;
    bc.trunk_shard = trunk_shard_;
    bc.attn_shard = attn_shard_;
    bc.tp_wire_lossy = cfg_.tp_wire_exact ? 0 : 1;
    /* The engine always states the KV dtype. RAD_DT_INVALID (zero) remains valid in the ABI for
     * other callers and means the plugin's default. */
    bc.kv_dtype = cfg_.kv_cache_dtype == "i8" ? RAD_I8
                : cfg_.kv_cache_dtype == "i4r" ? RAD_I4R
                : cfg_.kv_cache_dtype == "i6r" ? RAD_I6R
                : cfg_.kv_cache_dtype == "fp8" ? RAD_F8E4M3 : RAD_BF16;
    bc.tp_attn_rows = cfg_.tp_attn_rows;
    bc.weight_prefetch_off = cfg_.weight_prefetch ? 0 : 1;
    bc.calib_dir      = cfg_.calib_dir.empty() ? nullptr : cfg_.calib_dir.c_str();
    bc.calib_layer_lo = cfg_.calib_layer_lo;
    bc.calib_layer_hi = cfg_.calib_layer_hi;
    bc.calib_tokens   = calib_ ? calib_->n_tokens() : calib_tokens_;
    bc.gen_max_pixels = cfg_.image_gen_max_pixels;
    bc.gen_max_frames = cfg_.video_gen_max_frames;
    bc.gen_max_steps  = cfg_.video_gen_max_steps;
    bc.gen_max_refs   = cfg_.image_gen_max_refs;
    bc.state_dtype = cfg_.state_cache_dtype == "f16" ? RAD_F16 : 0;
    bc.draft_coupling = (cfg_.draft_coupling && !pipe_is_first_stage()) ? 1 : 0;  // PP2XTP2: hugypufy
    bc.tp_wire_min_bytes = cfg_.tp_wire_min_kb * 1024;
    bc.expert_file_tier = cfg_.weights_disk_tier ? 1 : 0;
    bc.scope      = "";
    bc.max_enc_patches = cfg_.mm_max_patches > 0 ? cfg_.mm_max_patches : 0;
    bc.max_audio_frames = cfg_.mm_audio_frames > 0 ? cfg_.mm_audio_frames : 0;
    /* A row at every token of the step plus the sampler's one row per sequence before them
     * (core/kld.h); KL mode has no speculation. */
    bc.max_out_rows = cfg_.kld() ? max_tok + cfg_.max_seqs : 0;
    /* Under --prefill-span every step but a lone prefill is planned at the shared budget
     * (Scheduler::step), so a wider step is one sequence; 0 without a span. */
    bc.max_mixed_tok = prefill_span_enabled(cfg_) ? std::min(max_tok, prefill_shared_tok(cfg_)) : 0;
    /* --prefill-span-pass step: the routed block's pass is the whole spanned step where the plugin
     * runs such a step serially. */
    bc.span_pass_step = prefill_span_enabled(cfg_) && cfg_.prefill_span_step ? 1 : 0;
    /* --kv-resident in tokens, raised to kStreamFloorTokens as kvstream_ring_shape raises it: the
     * arch declares kv_resolve's ring depth from this, and the kernel refuses a carve deeper than
     * the declared table. */
    bc.kv_resident_blocks = cfg_.kv_resident > 0 && cfg_.kv_resident < kStreamFloorTokens
                                ? kStreamFloorTokens
                                : cfg_.kv_resident;
    /* --kv-host-tokens, only under a ring: the id space kv_resolve declares as `blocks`, which must
     * be the residency map's length (KVStreamStore::context_blocks, kvstream_id_blocks). */
    bc.kv_host_tokens = cfg_.kv_resident > 0 ? cfg_.kv_host_tokens : 0;
    /* A streamed-only op is declared only when the architecture streams and the flag asks
     * (kvstream_op_gated). */
    bc.kv_stream_ok = arch_probe_.kv_stream_ok;
    /* S-02: the trunk layers, from the first, whose persistent state a chunk's sub-step carries to
     * the next — the whole trunk when a sliced pass can happen at all (--chunk-slices asks and the
     * plugin reports it can run the trunk over a layer range). 0 says the builder declares no such
     * set, so a slice has nothing to resume from and no chunk is sliced on this model. */
    bc.layer_slices = cfg_.chunk_slices != 0 && cfg_.slice_layers_ok
                          ? (int32_t) meta_.n_layers : 0;
    /* The control vector, when one is loaded: this rank's view, or null. A plugin reads it at
     * declare only (the direction table never changes); the per-request switch rides the derived
     * mask, not this struct. */
    if (cvec_.loaded() && rank >= 0 && rank < (int) cvec_views_.size() &&
        (cvec_views_[(size_t) rank].dir || cvec_views_[(size_t) rank].tgate_tbl))
        bc.cvec = &cvec_views_[(size_t) rank];
    return bc;
}

int Engine::cvec_slots_bringup(const std::string& file, const std::string& tried) {
    const std::string arch = meta_.arch_id ? meta_.arch_id : "";
    const int n = cfg_.control_vector_slots;
    if (!CvecSlots::fits(n, meta_.n_layers, meta_.n_embd)) {
        RAD_ERR("--control-vector-slots %d: a table of %d x %lld x %lld elements is past what a "
                "row's int32 switch can address", n, n, (long long)meta_.n_layers,
                (long long)meta_.n_embd);
        return RAD_E_INVAL;
    }
    /* No file is required unless the default is to start on; one that is found must load, and
     * fills slot 0. */
    if (file.empty() && cfg_.control_vector == "on") {
        RAD_ERR("--control-vector on with --control-vector-slots: no control vector found for the "
                "slot '%s' (looked at %s); provide the file, or start with --control-vector off and "
                "turn the default on after uploading '%s'", kCvecDefaultSlot, tried.c_str(),
                kCvecDefaultSlot);
        return RAD_E_NOTFOUND;
    }
    ControlVector cv;
    std::string why;
    if (!file.empty() &&
        control_vector_load(file, arch, meta_.n_embd, meta_.n_layers, &cv, &why) != RAD_OK) {
        RAD_ERR("--control-vector-slots: %s", why.c_str());
        return RAD_E_INVAL;
    }
    if (!file.empty() && (cv.is_cast() || cv.has_token_gates() || cv.per_stream || cv.rank > 1)) {
        RAD_ERR("--control-vector-slots: %s: CAST, per-stream, and multi-rank packages are not "
                "supported with --control-vector-slots", file.c_str());
        return RAD_E_UNSUPPORTED;
    }
    /* The whole table, each layer above 0 declared with the found file's scale where it steers and
     * 1 elsewhere: what a slot holds is folded into its rows against these
     * (control_vector_fold), and an empty slot's rows are zero. */
    std::vector<float> base = control_vector_base_scales(cv);
    if (base.empty()) {
        base.assign((size_t)meta_.n_layers, 1.0f);
        base[0] = 0.0f;
    }
    auto slots = std::make_unique<CvecSlots>(n, arch, meta_.n_embd, meta_.n_layers, base);
    ControlVector table;
    table.n_embd = meta_.n_embd;
    table.n_layers = meta_.n_layers;
    table.first = 1;
    table.last = (int)meta_.n_layers - 1;
    table.scales = base;
    table.dir.assign((size_t)n * (size_t)slots->block_elems(), 0.0f);
    if (!file.empty()) {
        std::vector<float> rows;
        int rc = control_vector_fold(cv, &rows, &why, &base);
        if (rc == RAD_OK) rc = slots->seed(kCvecDefaultSlot, cv, &why);
        if (rc != RAD_OK) {
            RAD_ERR("--control-vector-slots: %s: %s", file.c_str(), why.c_str());
            return RAD_E_INVAL;
        }
        std::copy(rows.begin(), rows.end(), table.dir.begin());
        table.n_dirs = cv.n_dirs;
        table.path = file;
    }
    cvec_ = std::move(table);
    cvec_slots_ = std::move(slots);
    return RAD_OK;
}

/* Timed 256 MiB D2D copy for load-time sharding decisions (driver clock reads idle). The best of
 * kTimed copies: an idle card's memory clock ramps over the first few, and one copy finishes
 * before it does. A headless 7900 XTX idling at 96 MHz times 315, then 382, then 703 GB/s on
 * three back-to-back copies; the display card, already at its top state, times ~717 on each. */
static int64_t measure_mem_bw(int device) {
    TpCardPause pause({ device });
    const int64_t bytes = 256LL << 20;
    if (rad_dev_set(device) < 0) return 0;
    void* src = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
    void* dst = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
    RadStream s = 0;
    RadEvent e0 = 0, e1 = 0;
    int64_t bw = 0;
    /* The two events' timestamps need CP profiling, which is off by default; on just for this copy. */
    const bool was_profiling = aql::profiling_enabled();
    aql::set_profiling_enabled(true);
    if (src && dst && rad_stream_create(&s, 0) >= 0 && rad_event_create(&e0) >= 0 &&
        rad_event_create(&e1) >= 0) {
        rad_memcpy_async(dst, src, bytes, s);       /* fault the pages in before timing them */
        if (rad_stream_sync(s) >= 0) {
            constexpr int kTimed = 5;
            for (int i = 0; i < kTimed; ++i) {
                rad_event_record(e0, s);
                rad_memcpy_async(dst, src, bytes, s);
                rad_event_record(e1, s);
                float ms = 0.f;
                if (rad_event_sync(e1) < 0 || rad_event_elapsed_ms(e0, e1, &ms) < 0 || ms <= 0.f)
                    break;
                const int64_t b = (int64_t)(2.0 * (double)bytes * 1000.0 / (double)ms);
                if (b > bw) bw = b;
            }
        }
    }
    if (e1) rad_event_destroy(e1);
    if (e0) rad_event_destroy(e0);
    if (s) rad_stream_destroy(s);
    aql::set_profiling_enabled(was_profiling);
    if (dst) rad_dev_free(dst, RAD_MEM_DEVICE);
    if (src) rad_dev_free(src, RAD_MEM_DEVICE);
    return bw;
}
ShardDecision eval_shard_decision(const char* flag, int32_t ok, int sh_world, int mode,
                                  int64_t bytes, int64_t ar_bytes, int32_t ar_hops,
                                  int64_t mem_bw, const char* bw_src, bool peer, int n_spec,
                                  bool deterministic) {
    /* Brilliance: under --deterministic the trade ignores the drafter (engine_priv.h). */
    const bool spec_ignored = deterministic && n_spec > 0;
    if (deterministic) n_spec = 0;
    const int64_t wire = (peer ? 40LL : 7LL) * 1000000000LL; /* bytes a second */
    const int64_t hop_ns = peer ? 4000LL : 29000LL;
    const int64_t rows = n_spec > 0 ? 1LL + n_spec : 1LL;
    const int64_t saved =
        ok && sh_world > 1 && mem_bw > 0 && bytes > 0
            ? (int64_t)((double)bytes * (double)(sh_world - 1) / (double)sh_world * 1e9 /
                        (double)mem_bw)
            : 0;
    const int64_t cost =
        ok && sh_world > 1
            ? (int64_t)((double)ar_hops * (double)hop_ns +
                        (double)rows * (double)ar_bytes * 1e9 / (double)wire)
            : 0;
    /* Pinned host-bounce speculation measured slower with sharding due to verify barriers and
     * 7 GB/s host copies; over P2P (4 us/hop, 40 GB/s), weigh verify collectives against saved
     * step reads directly. */
    const bool drafter_veto = !peer && n_spec > 0;
    const bool on = ok && sh_world > 1 &&
                    (mode > 0 || (mode == 0 && !drafter_veto && saved > 0 && saved >= cost));
    const std::string why =
        !ok            ? fmt("this model's plugin declares no %s", flag + 2)
        : sh_world < 2 ? "one rank: there is nothing to shard across"
        : mode > 0     ? fmt("%s on", flag)
        : mode < 0     ? fmt("%s off", flag)
        : drafter_veto
                       ? "the deployment drafts a step over pinned host memory: the shard saves "
                         "weight reads once a step whatever a step verifies, and pays a "
                         "collective per layer whose payload grows with the rows it verifies and "
                         "whose handshake is one more point where the ranks wait for the busiest "
                         "of them -- measured as a loss with a drafter loaded"
        : mem_bw <= 0  ? "the backend reports no memory bandwidth for these cards, so "
                         "the saving cannot be weighed against the collective"
        : fmt("the shard leaves this rank %lld ns of weight reads a step against the %lld ns "
              "of all-reduce it adds: %d collective%s a step (%lld row%s) over %s, on cards of "
              "%.0f GB/s local bandwidth (%s)",
              (long long)saved, (long long)cost, (int)ar_hops, ar_hops > 1 ? "s" : "",
              (long long)rows, rows > 1 ? "s" : "", peer ? "peer access" : "pinned host memory",
              mem_bw / 1000000000.0, bw_src);
    if (spec_ignored && mode == 0 && ok && sh_world > 1)
        return { on ? 1 : 0,
                 why + " (weighed as without a drafter: under --deterministic a drafter changes no "
                       "sharding choice, so drafting on and off sum the trunk in the same order)" };
    return { on ? 1 : 0, why };
}

/* The cache types a refused --kv-cache-dtype fp8 may name instead, of bf16 and i8: "bf16", "bf16 or
 * i8", or "" when neither declares (the start would then fail for another reason). No probe field
 * says which a plugin serves, but its declare does: it refuses a RadBuildCtx::kv_dtype it cannot
 * hold. So each is tried on a builder that is thrown away and initialises no kernel, and counts
 * only if the plugin declared a cache of that type and every op has a kernel. The rotated i6r and
 * i4r caches are asked for by name and are not offered here. Only for a start that is refused: the
 * plugin's own state for this slot is the trial's afterwards. */
static std::string kv_dtypes_served(const LoadedPlugins& lp, const RadModelMeta& meta,
                                    RadBuildCtx ctx, const WeightSourceFn& sources) {
    Registry& reg = lp.registry ? *lp.registry : rad_tools_registry();
    const Plugin* ap = reg.plugin(lp.arch_plugin);
    if (!ap || !ap->arch_declare) return {};
    ctx.max_spec = std::max(ctx.max_spec, 0);   /* auto (-1) is not resolved yet */
    std::string served;
    for (const auto& [dtype, name] : { std::pair<uint32_t, const char*>{ RAD_BF16, "bf16" },
                                       { RAD_I8, "i8 (the 8-bit cache: int8 K and V, a scale each "
                                                 "per token and head)" } }) {
        ctx.kv_dtype = (int32_t)dtype;
        Builder b(reg, meta, ctx);
        if (sources) b.set_sources(sources);
        b.set_instances(false);
        if (ap->arch_declare(&b, &meta, &ctx) < 0 || b.finish() < 0 || b.status() < 0) continue;
        const Program& p = b.program();
        const bool held = std::any_of(p.kv_groups.begin() + 1, p.kv_groups.end(),
                                      [&](const KVGroupInfo& g) { return g.decl.dtype == dtype; });
        if (!held || !p.device_holes(device_is_host()).empty()) continue;
        served += (served.empty() ? "" : " or ") + std::string(name);
    }
    return served;
}

int Engine::declare() {
    /* An architecture that declares no streamed ops cannot stream, so with --kv-resident set on one
     * the flag is turned off here, with the decision named, before anything is planned for it. */
    [[maybe_unused]] const int arch_status =
        rad_tools_probe(plugins_, meta_, &arch_probe_, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
#if defined(_WIN32)
    if (card_attempt_ && (arch_status != RAD_OK || arch_probe_.gen_rows > 0)) return RAD_E_UNSUPPORTED;
#endif
    if (cfg_.kv_resident > 0 && arch_probe_.kv_stream_ok == 0) {
        cfg_.kv_resident = 0;
        decide("--kv-resident", "0",
               std::string("architecture '") + (meta_.arch_id ? meta_.arch_id : "?") +
                   "' has no streamed KV path");
    }
    /* S-02: the plugin reports whether its step's trunk can be stopped between two layers and
     * resumed from a persistent set (RadArchProbe::slice_layers_ok). --chunk-slices asks for
     * slicing; the report is what decides it, so it lands in the scheduler's cfg (the flow
     * RadArchProbe::ckpt_snap_ok takes), and the builder is told to declare the set
     * (RadBuildCtx::layer_slices, build_ctx) only when a sliced pass can happen. A model that does
     * not report it plans m = 1 and the scheduler says why. */
    cfg_.slice_layers_ok = arch_probe_.slice_layers_ok != 0;
    RAD_TRY(lora_targets());
    /* KL mode measures the trunk (core/kld.h): a drafter writes no scored rows and a prefix hit
     * would skip positions the reference holds, so both are off, and an explicit depth is refused
     * rather than ignored. The tower stays off the card unless --mm-max-patches is given: a corpus
     * with pictures (core/kld.h) needs it. */
    if (cfg_.kld()) {
        if (cfg_.n_spec > 0) {
            RAD_ERR("--num-speculative-tokens %d: the KL mode scores the trunk's own rows and "
                    "drafts nothing; leave it at auto or 0", cfg_.n_spec);
            return RAD_E_INVAL;
        }
        cfg_.n_spec = 0;
        cfg_.prefix_cache = false;
        if (cfg_.mm_max_patches < 0) cfg_.mm_max_patches = 0;
        decide("--num-speculative-tokens", "0", "the KL mode scores the trunk's own rows");
        prefix_off_why_ =
            "the KL mode: a prefix hit would start a document past positions the reference holds";
        decide("--no-prefix-cache", "prefix caching off", prefix_off_why_);
    }
    /* --calib-corpus: every token of the corpus through prefill exactly once, so no prefix hit
     * skips any and no drafter adds rows. Load it before declaration so a plugin knows its size
     * and can opt into a separate, proposal-free history pass (RAD_DRAFT_HISTORY). */
    if (cfg_.calib()) {
        if (cfg_.n_spec > 0) {
            RAD_ERR("--num-speculative-tokens %d: a calibration run drafts nothing; leave it at "
                    "auto or 0", cfg_.n_spec);
            return RAD_E_INVAL;
        }
        cfg_.n_spec = 0;
        cfg_.prefix_cache = false;
        if (cfg_.mm_max_patches < 0) cfg_.mm_max_patches = 0;
        decide("--num-speculative-tokens", "0", "a calibration run does not propose draft tokens");
        prefix_off_why_ = "a calibration run: a prefix hit would skip tokens the statistics must count";
        decide("--no-prefix-cache", "prefix caching off", prefix_off_why_);
        calib_ = std::make_unique<Kld>();
        RAD_TRY(calib_->load(cfg_.calib_corpus, vocab_));
        RAD_INFO("calib: %zu documents, %lld tokens from %s", calib_->n_docs(),
                 (long long)calib_->n_tokens(), cfg_.calib_corpus.c_str());
    }
    /* --kld-record beside --calib-dir: the reference's run records the statistics too, over the
     * KL corpus, whose size the plugins are told here; run_kld then feeds the documents so that
     * none is preempted. */
    if (!cfg_.kld_record.empty() && !cfg_.calib_dir.empty()) {
        Kld count;
        RAD_TRY(count.load(cfg_.kld_corpus, vocab_));
        calib_tokens_ = count.n_tokens();
        RAD_INFO("calib: recorded beside the reference, %zu documents, %lld tokens from %s",
                 count.n_docs(), (long long)calib_tokens_, cfg_.kld_corpus.c_str());
    }
    /* An image generator sizes the step itself (RadArchProbe::gen_rows): a denoise pass carries all
     * of an image's latent rows (twice with guidance), and a conditioning pass encodes every
     * reference picture of a request. Operator-given values are kept. No drafting (no tokens) and
     * no prefix cache (a conditioning is read only by its own request). */
    {
        RadArchProbe pb{};
        const int prc = rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels,
                                        cfg_.image_gen_max_refs, cfg_.video_gen_max_frames,
                                        cfg_.video_gen_max_steps);
        if (prc < 0 && (cfg_.image_gen_max_pixels > 0 || cfg_.image_gen_max_refs > 0 ||
                        cfg_.video_gen_max_frames > 0 || cfg_.video_gen_max_steps > 0))
            return prc;
        /* A single-pass model's longest request is one step (RadArchProbe::step_rows). */
        if (pb.step_rows > cfg_.max_tok && !cfg_.given.count("--max-num-batched-tokens")) {
            cfg_.max_tok = pb.step_rows;
            decide("--max-num-batched-tokens", std::to_string(cfg_.max_tok),
                   "a single-pass model: its longest request is one step");
        }
        if (pb.gen_rows > 0 && pb.gen_audio) {
            if (!cfg_.given.count("--max-num-batched-tokens")) {
                cfg_.max_tok = pb.gen_rows;
                decide("--max-num-batched-tokens", std::to_string(cfg_.max_tok),
                       "an audio generator: a window's denoising step, both branches, and a "
                       "prompt chunk of half as many rows a branch");
            }
            if (!cfg_.given.count("--max-num-seqs")) {
                cfg_.max_seqs = 8;
                decide("--max-num-seqs", "8", "an audio generator: four requests at once, two "
                       "branches each");
            }
            if (!cfg_.given.count("--max-model-len") && cfg_.max_ctx == 0) {
                cfg_.max_ctx = pb.gen_ctx > 0 ? pb.gen_ctx : pb.gen_rows;
                decide("--max-model-len", std::to_string(cfg_.max_ctx),
                       "an audio generator: the longest prompt and every frame of the longest "
                       "piece");
            }
            if (cfg_.mm_max_patches < 0) cfg_.mm_max_patches = 0;
            if (cfg_.n_spec < 0) cfg_.n_spec = 0;
            cfg_.prefix_cache = false;
        } else if (pb.gen_rows > 0 && pb.gen_filter) {
            if (!cfg_.given.count("--max-num-batched-tokens")) {
                cfg_.max_tok = pb.gen_rows;
                decide("--max-num-batched-tokens", std::to_string(cfg_.max_tok),
                       "an image filter: a tile's pixels");
            }
            if (!cfg_.given.count("--max-num-seqs")) {
                cfg_.max_seqs = 1;
                decide("--max-num-seqs", "1", "an image filter: a pass is one tile of one picture");
            }
            if (!cfg_.given.count("--max-model-len") && cfg_.max_ctx == 0) {
                cfg_.max_ctx = pb.gen_rows;
                decide("--max-model-len", std::to_string(cfg_.max_ctx), "an image filter: a tile's pixels");
            }
            if (cfg_.mm_max_patches < 0) cfg_.mm_max_patches = 0;
            if (cfg_.n_spec < 0) cfg_.n_spec = 0;
            cfg_.prefix_cache = false;
        } else if (pb.gen_rows > 0 && pb.gen_shape) {
            if (!cfg_.given.count("--max-num-batched-tokens")) {
                cfg_.max_tok = pb.gen_rows;
                decide("--max-num-batched-tokens", std::to_string(cfg_.max_tok),
                       "a shape generator: a denoising step's two branches or a query pass's "
                       "points, whichever is more");
            }
            if (!cfg_.given.count("--max-num-seqs")) {
                cfg_.max_seqs = 1;
                decide("--max-num-seqs", "1", "a shape generator: a pass is one request's");
            }
            if (!cfg_.given.count("--max-model-len") && cfg_.max_ctx == 0) {
                cfg_.max_ctx = pb.gen_rows;
                decide("--max-model-len", std::to_string(cfg_.max_ctx),
                       "a shape generator: a pass's rows");
            }
            if (cfg_.mm_max_patches < 0) cfg_.mm_max_patches = 0;
            if (cfg_.n_spec < 0) cfg_.n_spec = 0;
            cfg_.prefix_cache = false;
        } else if (pb.gen_rows > 0 && pb.gen_video) {
            if (!cfg_.given.count("--max-num-batched-tokens")) {
                cfg_.max_tok = pb.gen_rows;
                decide("--max-num-batched-tokens", std::to_string(cfg_.max_tok),
                       cfg_.video_gen_max_frames > 0
                           ? "a video generator: a denoising step carries the prompt, the "
                             "soundtrack and every patch of the largest video the "
                             "--video-gen-max-frames bound allows"
                           : "a video generator: a denoising step carries the prompt, the "
                             "soundtrack and every patch of the largest, longest video");
            }
            if (!cfg_.given.count("--max-num-seqs")) {
                cfg_.max_seqs = 1;
                decide("--max-num-seqs", "1", "a video generator: a pass is one request's");
            }
            if (!cfg_.given.count("--max-model-len") && cfg_.max_ctx == 0) {
                cfg_.max_ctx = pb.gen_rows;
                decide("--max-model-len", std::to_string(cfg_.max_ctx),
                       "a video generator: a step's rows");
            }
            /* A video generator with a vision tower takes a pass of its patches, the size its
             * plugin states. */
            if (cfg_.mm_max_patches < 0 && pb.gen_patches > 0) {
                cfg_.mm_max_patches = pb.gen_patches;
                decide("--mm-max-patches", std::to_string(cfg_.mm_max_patches),
                       "a video generator: every reference media patch of one conditioning, "
                       "the pass size the plugin states");
            }
            if (cfg_.n_spec < 0) cfg_.n_spec = 0;
            cfg_.prefix_cache = false;
        } else if (pb.gen_rows > 0) {
            if (!cfg_.given.count("--max-num-batched-tokens")) {
                cfg_.max_tok = pb.gen_rows;
                decide("--max-num-batched-tokens", std::to_string(cfg_.max_tok),
                       "an image generator: a denoise pass carries the largest image's latent "
                       "rows twice (with guidance)");
            }
            if (!cfg_.given.count("--max-num-seqs")) {
                cfg_.max_seqs = 16;
                decide("--max-num-seqs", "16", "an image generator: images in one pass");
            }
            if (!cfg_.given.count("--max-model-len") && cfg_.max_ctx == 0) {
                cfg_.max_ctx = pb.gen_rows;
                decide("--max-model-len", std::to_string(cfg_.max_ctx),
                       "an image generator: the longest conditioning, a prompt and its pictures, "
                       "as the generator's rows");
            }
            if (cfg_.mm_max_patches < 0 && pb.gen_patches > 0) {
                cfg_.mm_max_patches = pb.gen_patches;
                decide("--mm-max-patches", std::to_string(cfg_.mm_max_patches),
                       "an image generator: every reference picture of a request at once");
            }
            if (cfg_.n_spec < 0) cfg_.n_spec = 0;
            cfg_.prefix_cache = false;
        }
    }
    /* An E4M3 cache is one plugin's (RadArchProbe::kv_fp8_ok). A plugin that does not say it
     * serves one would declare a cache no attention kernel reads, so the flag is refused with the
     * caches this plugin does serve (issue #48: i8 was named to a plugin that refuses it). */
    if (cfg_.kv_cache_dtype == "fp8") {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        if (!pb.kv_fp8_ok) {
            const std::string served = kv_dtypes_served(
                plugins_, declare_meta(), build_ctx(ranks_[0]->index, cfg_.max_tok), sources());
            RAD_ERR("--kv-cache-dtype fp8: the '%s' plugin does not serve an E4M3 cache for this "
                    "model%s%s", plugins_.arch_plugin.c_str(), served.empty() ? "" : "; use ",
                    served.c_str());
            return RAD_E_UNSUPPORTED;
        }
    }
    /* The row split is a graph only the plugin can declare, and it splits over ranks. A plugin
     * that does not say it serves it (RadArchProbe::tp_attn_rows_ok), or a single rank, would
     * serve the head split under a name that promised the other, so the flag is refused rather
     * than ignored. */
    if (cfg_.tp_attn_rows) {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        if (!pb.tp_attn_rows_ok) {
            RAD_ERR("--tp-attn-split rows: the '%s' plugin does not split attention by rows for "
                    "this model (heads does)", plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        if (cfg_.tp < 2) {
            RAD_ERR("--tp-attn-split rows splits a prefill's attention over tensor-parallel ranks, "
                    "and --tp %d has none to split over (heads does)", cfg_.tp);
            return RAD_E_INVAL;
        }
        RAD_WARN("attention: a prefill-sized step splits by rows over the %d ranks "
                 "(--tp-attn-split rows): every card holds the attention's projections at full "
                 "width, and the result is not bit-identical to the head split", cfg_.tp);
    }
    /* Likewise an f16 recurrent state: a plugin that does not say it declares one would keep f32
     * under a flag that promised half the state memory. */
    if (cfg_.state_cache_dtype == "f16") {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        if (!pb.state_f16_ok) {
            RAD_ERR("--state-cache-dtype f16: the '%s' plugin does not declare its recurrent state "
                    "at f16 for this model (f32 does)", plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        RAD_INFO("recurrent state cache: f16 (--state-cache-dtype), half the state memory; lossy, "
                 "the generated text differs from f32");
    }
    /* Resolved here, not at argument parsing: the plugin states its drafter's depth, and it is
     * selected only once the container is open. Every consumer of `n_spec` (buffer sizing, kernel
     * bands, the scheduler's window) runs after this. rad_arch_probe is the core's only source of
     * drafter configuration. */
    if (cfg_.n_spec < 0) {
        RadArchProbe pb{};
        [[maybe_unused]] const int probe_status =
            rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
#if defined(_WIN32)
        // Only the private observation needs proof of a stable, positive auto depth.
        if (card_attempt_ && (probe_status != RAD_OK || pb.draft_depth <= 0 ||
                              pb.draft_depth != arch_probe_.draft_depth))
            return RAD_E_UNSUPPORTED;
#endif
        cfg_.n_spec = pb.draft_depth > 0 ? pb.draft_depth : 0;
        if (cfg_.n_spec > 0)
            RAD_INFO("speculation: depth %d, this drafter's own operating point "
                     "(--num-speculative-tokens N overrides it)", cfg_.n_spec);
        else
            RAD_INFO("speculation: off -- this container carries no draft head");
        decide("--num-speculative-tokens", std::to_string(cfg_.n_spec),
               cfg_.n_spec > 0 ? "the depth the drafter in this container states as its operating point"
                               : "this container carries no draft head");
    }
    /* Chained launches pay where a step's kernels have chained forms and cost where a chained
     * kernel sits between plain ones, which take the barrier bit on both sides of it. On two
     * R9700 Qwen3.8-27B's IQ8R step went from 32.1 to 22.0 ms without a drafter and from 36.5 to
     * 26.5 with DFlash2, Gemma 4 31B's int8 step from 35.8 to 27.6 and from 42.1 to 31.2 with its
     * assistant head, a Qwen3.8-Flash-Next pass under its draft head gained 10%; on 4x R9700 the
     * 26B-A4B with DFlash gained 1%; the routed Qwen3.6-35B-A3B, whose grouped GEMMs have no
     * chained form, lost 1 to 2%. So they are on only where the model's plugin measured a gain
     * (RadArchProbe::chain_pays): while its drafter decodes speculatively (RAD_CHAIN_SPEC), or
     * with and without one (RAD_CHAIN_ALWAYS). */
    {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        const bool always = pb.chain_pays == RAD_CHAIN_ALWAYS;
        const bool pays = always || (cfg_.n_spec > 0 && pb.chain_pays != RAD_CHAIN_NONE);
        /* Their packets go without the packet processor's acquire where every row that can chain
         * acquires in the kernel for all it reads (RadKernelChainFn saying 2): one row that does
         * not, from any library this engine loaded, keeps the acquire on all of them, since a
         * queue's packets are not told apart by library. */
        bool fenced = pays;
        for (const KernelRow& row : reg_->rows())
            if (row.info && reg_->row_runs_on_device(row) && row.chain && !row.chain_fenced)
                fenced = false;
        /* Off means off: told that chains pay, the row resolver would still hand `chain` to every
         * row that has a chained form, and those run slower than the plain ones for nothing. */
        const bool env_off = aql::chain_env_off();
        const char* blocked = aql::chain_blocked_why();
        rad_dev_chain_infer(pays && !env_off && !blocked ? (fenced ? 2 : 1) : 0);
        const bool on = rad_dev_chain_enabled() != 0 && !env_off && !blocked;
        const char* why = on      ? (always ? "the model's plugin measured a gain with them"
                                            : "the model's plugin measured a gain with its "
                                              "speculative drafter")
                          : !pays ? "no drafter whose plugin measured a gain with them decodes "
                                    "speculatively"
                          : env_off ? "disabled by RADIANCE_AQL_CHAIN=0"
                          : blocked ? blocked
                                    : "the device backend does not chain";
        RAD_INFO("chained launches: %s -- %s%s", on ? "on" : "off", why,
                 !on ? ""
                 : rad_dev_chain_unfenced() ? "; their packets take no acquire from the packet processor"
                                            : "; their packets keep the packet processor's acquire "
                                              "(a row that chains does not acquire for its scalar "
                                              "loads itself)");
        decide("chained launches", on ? "on" : "off", why);
    }
    /* --shard-trunk / --shard-attn auto trade: weigh saved weight reads against added collectives. */
    {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels,
                              cfg_.image_gen_max_refs);
        const int world = cfg_.tp > 1 ? cfg_.tp : 1;
        int attn_world = world;
        if (pb.attn_shard_groups > 0)
            while (attn_world > 1 && pb.attn_shard_groups % attn_world) --attn_world;
        const bool peer = p2p_measured_ >= 0 ? p2p_measured_ == 1 : cfg_.p2p != RAD_P2P_OFF;
        const bool weigh = (peer || cfg_.n_spec == 0 || cfg_.deterministic) &&
                           ((pb.trunk_shard_ok && world > 1 && cfg_.shard_trunk == 0) ||
                            (pb.attn_shard_ok && attn_world > 1 && cfg_.shard_attn == 0));
        const std::vector<int> cards = rank_devices();
        int64_t mem_bw = 0;                 /* the slowest card in the group's local bandwidth */
        const char* bw_src = "";
        for (int r : cards) {
            /* Measured first: the driver's rated clock is what the memory is clocked at when it
             * is idle, which on the cards this was tried on reads some six times under what a
             * decode step gets out of them. */
            const int64_t measured = weigh ? measure_mem_bw(r) : 0;
            RadDeviceProps p{};
            const int64_t rated = rad_dev_props(r, &p) < 0 ? 0 : p.mem_bw_bytes_per_s;
            const int64_t bw = measured > 0 ? measured : rated;
            if (bw <= 0) continue;
            if (mem_bw == 0 || bw < mem_bw) {
                mem_bw = bw;
                bw_src = measured > 0 ? "measured by a copy"
                                      : "rated from the driver's memory clock";
            }
        }
        /* measure_mem_bw selects each card in turn; leave the thread on the first rank's. */
        if (!cards.empty()) (void)rad_dev_set(cards[0]);
        /* Brilliance, PPC-1 (ppcdraft-041): a job's rank sees only its own card, so its copy
         * measures that card alone, and two ranks could weigh the trade differently and declare
         * different programs: different collectives, met at every one of them by a peer that never
         * comes (the eniga TP2 start of 2026-12-06). The job weighs the slowest card's figure, as
         * one process does over all its cards, and every rank must reach the same answer. */
        if (ppc_) {
            int64_t bw_all = mem_bw > 0 ? mem_bw : INT64_MAX;
            RAD_TRY(ppc_agree_min("plan.shard_bw", &bw_all));
            if (bw_all != INT64_MAX && bw_all != mem_bw) {
                mem_bw = bw_all;
                bw_src = "the job's slowest card, measured by a copy on each rank";
            }
        }
        auto eval_shard = [&](const char* flag, int32_t ok, int sh_world, int mode,
                              int64_t bytes, int64_t ar_bytes, int32_t ar_hops) {
            const ShardDecision d = eval_shard_decision(flag, ok, sh_world, mode, bytes, ar_bytes,
                                                        ar_hops, mem_bw, bw_src, peer, cfg_.n_spec,
                                                        cfg_.deterministic);
            decide(flag, d.on ? "on" : "off", d.why.c_str());
            return d.on;
        };
        trunk_shard_ = eval_shard("--shard-trunk", pb.trunk_shard_ok, world, cfg_.shard_trunk,
                                  pb.shard_bytes, pb.shard_ar_bytes, pb.shard_ar_hops);
        attn_shard_  = eval_shard("--shard-attn", pb.attn_shard_ok, attn_world, cfg_.shard_attn,
                                  pb.attn_shard_bytes, pb.attn_shard_ar_bytes,
                                  pb.attn_shard_ar_hops);
        /* The same inputs give the same answer; this makes sure of it before anything is declared
         * on the strength of it. */
        if (ppc_) {
            const uint64_t mine = (trunk_shard_ ? 1u : 0u) | (attn_shard_ ? 2u : 0u);
            int who = -1;
            if (ppc_->agree_equal("plan.shard", mine, &who) < 0) {
                RAD_ERR("process-per-card: rank %d split the trunk or the attention differently "
                        "from rank 0 (this rank: --shard-trunk %s, --shard-attn %s); every rank must "
                        "declare the same program; pin shard-trunk and shard-attn (on or off)", who,
                        trunk_shard_ ? "on" : "off", attn_shard_ ? "on" : "off");
                return RAD_E_STATE;
            }
        }
    }
    /* Trees: a block drafter's proposals verified as a tree, where the model's plugin measured a
     * gain with one (RadArchProbe::tree_pays; the Gemma 4 31B with DFlash2: +7% single-stream
     * decode, +6-9% aggregate at 1-16 users on 4x R9700) and the drafter decodes speculatively.
     * A tree changes no token, only how many drafts land a step. */
    {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        /* A tree is verified only behind a step issued ahead (step_loop). The KL mode, which issues
         * none, drafts nothing either (n_spec is 0 there by now), so this never runs under it. */
        draft_tree_ = cfg_.n_spec > 0 && pb.tree_pays != 0;
        ckpt_snap_ok_ = pb.ckpt_snap_ok != 0;
        /* The checkpoint stage (KVManager::ckpt_stage), planned before any KV plan is made, where
         * a tail snapshot can be taken inside the last chunk: the plugin cuts its step for it and
         * a hit resumes at the nearest snapshot (the exact grid snapshots where a chunk starts). */
        cfg_.ckpt_stage = ckpt_snap_ok_ && !cfg_.prefix_exact;
        if (draft_tree_) {
            const char* why = "the model's plugin measured a gain with them";
            RAD_INFO("draft trees: asked -- %s", why);
            decide("draft trees", "asked", why);
        }
    }
    /* --draft-suffix: SuffixDecoding's selector (core/sched/suffix.h). A suffix step verifies up to
     * `draft_suffix_max` rows of the sequence's own history while the head still drafts its own
     * `n_spec` rounds, so the verify window every consumer of `n_spec` sees (buffers, rings, the
     * scheduler's window) becomes the larger of the two and the head's rounds are kept apart in
     * `n_spec_head`. A drafter's chain (a serial head's, or a block drafter's whose window is its
     * block): not a tree. It works with the fixed chain, with --draft-depth adaptive (whose depth
     * stays within the head's rounds or the block) and with the traversal verify (a suffix row
     * binds no coupled state, so it is a leaf of the walk); the block verify decides a head chain
     * as a whole and is refused. */
    cfg_.n_spec_head = 0;
    if (cfg_.draft_suffix) {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        const char* bad = nullptr;
        if (cfg_.n_spec <= 0)                         bad = "speculation is off (this container carries no draft head)";
        else if (draft_tree_)                         bad = "it needs a drafter's chain, not a block drafter's tree";
        else if (cfg_.draft_window == DraftWindow::Adaptive)
                                                      bad = "it needs the fixed window (--draft-window fixed)";
        else if (cfg_.draft_verify_block)             bad = "it cannot be combined with --draft-verify block "
                                                            "(a suffix chain is no block; --draft-verify token | traversal)";
        if (bad) {
            RAD_ERR("--draft-suffix on: %s", bad);
            return RAD_E_UNSUPPORTED;
        }
        /* A block drafter (DFlash2): its pass and its buffers are declared for the block the
         * verify window names (num-speculative-tokens picks it), so the window stays the block's
         * and a suffix chain is cut to it. Its context pass mirrors every row the trunk verified,
         * so a suffix step leaves no hole in its cache. */
        if (pb.draft_depth_fixed && cfg_.draft_suffix_max > cfg_.n_spec) {
            RAD_WARN("--draft-suffix-max %d: a block drafter's verify window is its block, %d draft(s); "
                     "a suffix step verifies at most that many", cfg_.draft_suffix_max, cfg_.n_spec);
            cfg_.draft_suffix_max = cfg_.n_spec;
        }
        const int window = std::max(cfg_.n_spec, cfg_.draft_suffix_max);
        if (window > (int)RAD_SCHED_MAX_SPEC) {
            RAD_ERR("--draft-suffix-max %d is past the largest verify window (%d)", cfg_.draft_suffix_max,
                    (int)RAD_SCHED_MAX_SPEC);
            return RAD_E_INVAL;
        }
        cfg_.n_spec_head = cfg_.n_spec;
        cfg_.n_spec      = window;
        RAD_INFO("draft suffix: on -- a host-built step verifies up to %d row(s) of the sequence's own "
                 "history when its last %d token(s) recur (path score >= %.2f); the head drafts %d "
                 "round(s), the verify window is %d", cfg_.draft_suffix_max, cfg_.draft_suffix_min_match,
                 (double)cfg_.draft_suffix_min_score, cfg_.n_spec_head, window);
        decide("draft suffix", "on", "--draft-suffix on");
    }
    /* --draft-hybrid-max N (draft-042b): the hybrid's prompt-lookup copy may verify up to N drafts,
     * past the head's own depth. As --draft-suffix does for a serial head, the verify window every
     * consumer of `n_spec` sees becomes N, and the head keeps its depth in `n_spec_head`; a block
     * drafter (DFlash2) keeps its trained block through the metadata key RAD_META_DRAFT_HEAD_SPEC
     * (Engine::declare_meta, rad_head_spec), which the
     * plugin must honour (checked after declare). A chain only, and the fixed window: the
     * adaptive window and the draft-depth rule choose a head's depth, not a copy's. */
    if (cfg_.draft_hybrid_max > 0 && cfg_.n_spec > 0 && cfg_.draft_hybrid_max > cfg_.n_spec) {
        const char* bad = nullptr;
        if (!cfg_.draft_hybrid)                            bad = "it widens --draft-hybrid's copies; turn --draft-hybrid on";
        else if (cfg_.draft_suffix)                        bad = "it cannot be combined with --draft-suffix (both widen the window)";
        else if (draft_tree_)                              bad = "it needs a drafter's chain, not a tree";
        else if (cfg_.draft_window == DraftWindow::Adaptive) bad = "it needs the fixed window (--draft-window fixed)";
        else if (cfg_.draft_depth_adaptive)                bad = "it cannot be combined with --draft-depth adaptive";
        else if (cfg_.spec_ngram > 0)                      bad = "prompt lookup alone (--spec-ngram) has no head to keep apart";
        if (bad) {
            RAD_ERR("--draft-hybrid-max %d: %s", cfg_.draft_hybrid_max, bad);
            return RAD_E_UNSUPPORTED;
        }
        cfg_.n_spec_head = cfg_.n_spec;
        cfg_.n_spec      = cfg_.draft_hybrid_max;
        RAD_INFO("draft hybrid max: a prompt-lookup copy verifies up to %d draft(s); the head drafts %d, "
                 "the verify window is %d row(s)", cfg_.n_spec, cfg_.n_spec_head, cfg_.n_spec + 1);
        decide("draft hybrid max", std::to_string(cfg_.n_spec), "--draft-hybrid-max");
    } else if (cfg_.draft_hybrid_max > 0 && cfg_.n_spec > 0 && cfg_.draft_hybrid_max < cfg_.n_spec) {
        RAD_WARN("--draft-hybrid-max %d is under the head's depth %d; the copies stay at the head's depth",
                 cfg_.draft_hybrid_max, cfg_.n_spec);
    }
    /* The vision encoder's pass size. A container records its tower in `radiance.encoder` (written
     * when the tower's weights went in); a checkpoint served directly has one if it has a
     * vision_config. 16384 patches is a 2048 x 2048 image; the reference processor allows 16x that
     * area, which would need 16x the activation memory on every card. */
    const bool explicit_text_only = cfg_.mm_max_patches == 0;
    if (cfg_.mm_max_patches < 0) {
        const char* enc = rad_meta_gets(&meta_, "radiance.encoder", "");
        /* A checkpoint's vision_config states a tower as a flat patch_size, or (Unlimited-OCR's
         * DeepEncoder) only the per-width tables under a `vision_config.image_size`. */
        const bool tower = rad_meta_geti(&meta_, "vision_config.patch_size", 0) > 0 ||
                           rad_meta_geti(&meta_, "vision_config.image_size", 0) > 0;
        cfg_.mm_max_patches = (enc && *enc) || (!file_ && tower) ? 16384 : 0;
        /* A build with no media decoder (RAD_WITH_FFMPEG) refuses every media part, so a tower it
         * loaded could never run a pass: it would only hold card memory the routed experts are
         * short of. Qwen3.8-Flash-Next at tp 2 on two R9700: 857 MiB a rank, about 800 expert
         * units a rank that the routed GEMMs then read from the pinned pool over the link instead
         * of from the card. An explicit --mm-max-patches still loads the tower. */
        const bool undecodable = cfg_.mm_max_patches > 0 && !mm::decoder_available();
        if (undecodable) cfg_.mm_max_patches = 0;
        /* Whole output rows a pass: the plugin's merge, when it states one. */
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        if (cfg_.mm_max_patches > 0 && pb.enc_merge > 1)
            cfg_.mm_max_patches -= cfg_.mm_max_patches % pb.enc_merge;
        if (undecodable)
            RAD_INFO("media: off -- the model carries a vision tower, but this build has no media "
                     "decoder (RAD_WITH_FFMPEG) and would refuse every media part, so the tower "
                     "is not loaded and its card memory goes to the experts and the cache; "
                     "--mm-max-patches N loads it all the same");
        else if (cfg_.mm_max_patches == 0 && tower)
            RAD_INFO("media: off -- the checkpoint has a vision tower but this container was "
                     "converted without its weights; convert again to serve images and video");
        decide("--mm-max-patches", std::to_string(cfg_.mm_max_patches),
               cfg_.mm_max_patches > 0
                   ? "the model carries a vision tower: 16384 patches is a 2048 x 2048 image, the "
                     "largest one encoder pass takes"
               : undecodable ? "the model carries a vision tower, but this build has no media "
                               "decoder to feed it"
               : tower ? "the checkpoint has a vision tower but this container was converted "
                         "without its weights"
                       : "the model carries no vision tower");
    }
    /* The audio encoder's pass: the plugin's longest clip, when the model file carries an audio
     * encoder (`radiance.encoder` names one) and the deployment is not text-only. Disabled when
     * --mm-max-patches 0 was requested explicitly or no media decoder is compiled in, while
     * keeping audio-only models (no vision tower) enabled when a decoder is available. */
    if (cfg_.mm_audio_frames < 0) {
        const char* enc = rad_meta_gets(&meta_, "radiance.encoder", "");
        const bool named = enc && std::strstr(enc, "audio") != nullptr;
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        const bool text_only = explicit_text_only || !mm::decoder_available();
        cfg_.mm_audio_frames = !text_only && pb.audio_frames > 0 && (named || !file_)
                                   ? pb.audio_frames : 0;
    }

    /* --prefill-interleave not given: auto:0.25, decode-only steps for a quarter of a chunk
     * step's time while prompts prefill beside decoding sequences. Not where the schedule must
     * not follow timing (--deterministic) or nothing decodes beside a prefill (a generator's
     * passes, KL mode's scoring); an explicit N or auto[:SHARE] is kept as given. */
    if (!cfg_.prefill_interleave_set) {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        const char* none = pb.gen_rows > 0 ? "a generator: its passes carry no decode rows"
                         : cfg_.kld() ? "KL mode scores documents and decodes nothing" : nullptr;
        if (none || cfg_.deterministic) {
            decide("--prefill-interleave", "0", none ? none : "--deterministic keeps a "
                   "timing-independent schedule (--prefill-interleave N or auto overrides it)");
        } else {
            cfg_.prefill_interleave = -1;
            cfg_.prefill_interleave_share = 0.25;
            decide("--prefill-interleave", "auto:0.25", "decode-only steps for a quarter of a "
                   "chunk step's time while prompts prefill beside decoding sequences");
        }
    }

    /* Control vectors are resolved before any rank declares, because the plugin reads the
     * direction table from RadBuildCtx. Only `--control-vector off|on` loads one; without it
     * nothing is looked for and the graph declares no projection op. An explicit
     * `--control-vector-file` names the file instead of discovery, and a named file that does
     * not load is refused rather than fallen back from. With the feature on, a plugin that does
     * not apply control vectors (RadArchProbe::control_vector_ok), no file found, or a file that
     * does not fit this model is refused: the operator asked for the feature. The operation's
     * parameters come from the package's own JSON. The flag's value is the request default. */
    if (cfg_.control_vector == "disabled") {
        RAD_INFO("control vectors: not loaded (no --control-vector); a request that asks for one is "
                 "refused");
    } else {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        if (!pb.control_vector_ok) {
            RAD_ERR("--control-vector %s: the '%s' plugin does not apply control vectors for this "
                    "model", cfg_.control_vector.c_str(), plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        const std::string arch = meta_.arch_id ? meta_.arch_id : "";
        if (arch == "hyv4flash" && cfg_.control_vector_slots > 0) {
            RAD_ERR("--control-vector-slots: Hy4 supports static Project and Add vectors only");
            return RAD_E_UNSUPPORTED;
        }
        std::string proj_path, tried;
        if (!cfg_.control_vector_file.empty()) {
            proj_path = cfg_.control_vector_file;
        } else {
            /* Keyed by the model's structural identity from the container header. Checks local
             * paths, $RADIANCE_HOME/vectors/, and the persistent HF vector cache first; if not
             * cached yet, fetches StillDeadcode/radiance-vectors once via hfget.sh and retries.
             * One process a card: the leader looks first, so a fetch happens once and the followers
             * find the vector in the cache. */
            bool looked = false;
            if (ppc_follower()) RAD_TRY(ppc_agree_any("cvec.looked", &looked));
            const std::string vec_cache = hf_vectors_cache_dir(cfg_);
            (void) control_vector_discover(cfg_.model, arch, cfg_.radiance_home, &proj_path,
                                           &tried, meta_.n_embd, meta_.n_layers, vec_cache);
            if (proj_path.empty() && !vec_cache.empty()) {
                std::string fetched;
                if (hf_fetch_vectors(cfg_, &fetched) && !fetched.empty()) {
                    (void) control_vector_discover(cfg_.model, arch, cfg_.radiance_home,
                                                   &proj_path, &tried, meta_.n_embd,
                                                   meta_.n_layers, fetched);
                }
            }
            if (ppc_leader()) RAD_TRY(ppc_agree_any("cvec.looked", &looked));
        }
        std::string why;
        if (pb.control_vector_glp && cfg_.control_vector_slots > 0) {
            /* Slots fold a strength into the rows and take additive and llama.cpp files, none of
             * which a GLP fold site applies. */
            RAD_ERR("--control-vector-slots: the '%s' plugin applies GLP fold-site files, which "
                    "load only through --control-vector", plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        if (cfg_.control_vector_slots > 0) {
            /* A table of slots, uploaded to while serving. */
            RAD_TRY(cvec_slots_bringup(proj_path, tried));
        } else if (proj_path.empty()) {
            RAD_ERR("--control-vector %s: no control vector found for this model (looked at %s)",
                    cfg_.control_vector.c_str(), tried.c_str());
            return RAD_E_NOTFOUND;
        } else if (control_vector_load(proj_path, arch, meta_.n_embd, meta_.n_layers, &cvec_,
                                       &why, {}, pb.control_vector_glp, meta_.name) != RAD_OK) {
            RAD_ERR("--control-vector %s: %s", cfg_.control_vector.c_str(), why.c_str());
            cvec_ = ControlVector{};
            return RAD_E_INVAL;
        }
        if (arch == "hyv4flash" && (cvec_.mode == CvecMode::Cast || cvec_.has_token_gates() ||
                                   cvec_.has_think_exit())) {
            RAD_ERR("--control-vector: Hy4 supports static Project and Add only; CAST, token "
                    "gates and think-exit steering are unavailable");
            cvec_ = ControlVector{};
            return RAD_E_UNSUPPORTED;
        }
    }
    if (cvec_.loaded()) {
        /* By global index: a job's rank process holds one rank. */
        cvec_views_.assign((size_t)ranks_.back()->index + 1, RadControlVector{});
        /* With slots each request carries its slot's salt (Request::cvec_salt). */
        cvec_salt_ = cvec_slots_ ? 0 : control_vector_salt(cvec_);
        if (ppc_) {
            int who = -1;
            if (ppc_->agree_equal("cvec.table", control_vector_salt(cvec_), &who) < 0) {
                RAD_ERR("process-per-card: rank %d loaded another control vector than rank 0", who);
                return RAD_E_STATE;
            }
        }
        /* The request default; --kld-record / --kld-ref score documents with it, as they serve no
         * request that could carry the field. */
        const bool default_on = cfg_.control_vector == "on";
        cvec_default_.store(default_on);
        if (cvec_.is_cast() || cvec_.has_token_gates()) {
            cvec_set_cast_mode(&cvec_cast_, true, cvec_.cast_think_after, cvec_.is_cast(),
                               control_vector_cast_trace_enabled(),
                               cvec_.cast_skip_answer_on_tools);
        } else {
            cvec_set_cast_mode(&cvec_cast_, false);
        }
        if (cvec_slots_) {
            const bool filled = cvec_slots_->has(kCvecDefaultSlot);
            RAD_INFO("control vectors: %d slots of %lld x %lld; slot '%s' %s%s -- default %s",
                     cvec_slots_->size(), (long long) cvec_.n_layers, (long long) cvec_.n_embd,
                     kCvecDefaultSlot, filled ? "holds " : "is empty",
                     filled ? cvec_.path.c_str() : " (upload one: POST /admin/control-vectors)",
                     default_on ? "ON" : "off");
            decide("control vectors", std::to_string(cvec_slots_->size()) + " slots",
                   "--control-vector-slots; uploads last until the model is unloaded");
        } else {
            RAD_INFO("control vectors: %s: %lld directions of %lld, layers %d..%d, scale %.3f -- "
                     "default %s%s",
                     cvec_.path.c_str(), (long long) cvec_.n_dirs,
                     (long long) cvec_.n_embd, cvec_.first, cvec_.last, (double) cvec_.user_scale,
                     default_on ? "ON" : "off",
                     default_on ? " (--control-vector on; a request can still say false)"
                                : " until a request asks for it (the dashboard's switch, or a request's "
                                  "`control_vector` field)");
            if (meta_.arch_id && std::strcmp(meta_.arch_id, "hyv4flash") == 0)
                decide("Hy4 prefill", "serial", "a static control vector is loaded");
            decide("control vectors", cvec_.path,
                   "found beside the container, in its directory, or in $RADIANCE_HOME/vectors; "
                   "requests opt in");
        }
    } else {
        cvec_default_.store(false);
        cvec_set_cast_mode(&cvec_cast_, false);
    }

    /* --expert-profile, read before the declare: the planner ranks residency by it, and a plugin
     * may derive its expert-parallel split from it (rad_expert_profile), which every rank must
     * see alike. */
    RAD_TRY(expert_profile_load());
    /* Brilliance: automatic persistent expert history, read before declare so every rank ranks
     * identically; the learned profile stays separate from the plugin's declared profile. */
    RAD_TRY(expert_history_init());

    /* Declare once per rank (rank and world_size in RadBuildCtx; the plugin declares dimensions
     * already divided, spec §9), every rank concurrently on its own thread. Concurrency is
     * required: kernel init() runs during declare, and a collective's init is a rendezvous
     * (libr4d's all-reduce publishes its peer scratch pointer and waits for every other rank), so
     * a serial loop times out. Registry::select() and init_instance() share a mutex for this. Each
     * thread binds its device first, because the current device is thread-local and the init
     * allocates on it. */
    std::vector<int>         st(ranks_.size(), RAD_OK);
    std::vector<std::thread> th;
    th.reserve(ranks_.size());
    for (auto& rp : ranks_) {
        Rank* r = rp.get();
        /* By position: a job's rank process holds one rank whose index is not 0. */
        const size_t pos = th.size();
        th.emplace_back([this, r, &st, pos] {
            EngineScope es(owner_, cfg_.served_model_name.c_str());
            rad_deterministic_set(cfg_.deterministic ? 1 : 0);
            const int ri = r->index;
            LogRank lr(ri);
            if (rad_dev_set(r->device) < 0) {
                RAD_ERR("rank %d: could not bind device %d to declare on", ri, r->device);
                st[pos] = RAD_E_DEVICE;
                return;
            }
            /* This rank's copy of the control vector's directions, on the device the thread has
             * just bound. Uploaded outside the program's arena: it is not a weight (it is not in
             * the container) and not an activation (it lives for the deployment). */
            if (cvec_.loaded()) {
                const float* d = control_vector_upload(cvec_, ri);
                if (!d) {
                    st[pos] = RAD_E_DEVICE;
                    return;
                }
                cvec_views_[(size_t)ri] = control_vector_view(cvec_, d);
            }
            const RadBuildCtx bc = build_ctx(ri, cfg_.max_tok);
            LoraDeclare ld;
            ld.cfg = &cfg_.lora;
            ld.targets = lora_targets_;
            ld.sites_out = &r->lora_sites;
            st[pos] = rad_tools_declare(plugins_, declare_meta(), bc, &r->program,
                                               [this, ri](RadBuilder* bb, int64_t lw) {
                                                   return declare_sampler(ri, bb, lw);
                                               },
                                               nullptr, sources(), true,
                                               cfg_.lora.enabled() ? &ld : nullptr,
                                               &expert_profile_);
        });
    }
    /* A message is a step's bf16 residual rows, so the floor is a row count: a decode step has
     * sequences x (1 + speculative depth) rows. */
    if (cfg_.tp > 1 && !cfg_.tp_wire_exact) {
        const int64_t row_bytes = meta_.n_embd > 0 ? meta_.n_embd * 2 : 1;
        const int64_t exact_rows = (cfg_.tp_wire_min_kb * 1024 + row_bytes - 1) / row_bytes - 1;
        RAD_WARN("tp wire: LOSSY (--tp-wire wht6) at %lld KiB a message and above. A cross-rank "
                 "all-reduce of that size carries a quantised payload instead of bf16 (libr4d's "
                 "is Walsh-Hadamard-rotated 6-bit at two ranks and tiered int8 at three and "
                 "four), so this process does not compute the same function the exact wire does. "
                 "Steps of at most %lld rows are exact: single-sequence decode, and a "
                 "decode step until sequences x (1 + speculative depth) passes that; prefill and "
                 "a busy decode step are lossy. --tp-wire-min-kb moves the floor.",
                 (long long)cfg_.tp_wire_min_kb, (long long)exact_rows);
    }

    for (auto& t : th) t.join();

    /* Transient OOM during kernel init (e.g. a collective scratch allocation beside another model
     * loading on the same cards) must surface as RAD_E_NOMEM before miss_report turns the refused
     * band into a permanent RAD_E_UNSUPPORTED, and must win over a peer's cascaded RAD_E_STATE. */
    for (size_t i = 0; i < st.size(); ++i) if (st[i] == RAD_E_NOMEM) return RAD_E_NOMEM;

    /* Declare always completes and reports the full miss list (spec §1 step 4), after the join and
     * in rank order so lists do not interleave. Printed once when all ranks agree (the normal
     * case); a rank that differs gets its own report. */
    {
        std::vector<MissReport> rep;
        for (auto& r : ranks_) rep.push_back(miss_report(r->program, device_is_host()));
        bool same = true;
        for (size_t i = 1; i < rep.size(); ++i) if (!(rep[i] == rep[0])) same = false;

        for (size_t i = 0; i < rep.size(); ++i) {
            if (same && i > 0) break;
            const std::string who = same && rep.size() > 1 ? fmt("all %zu ranks", rep.size())
                                                           : fmt("rank %d", ranks_[i]->index);
            if (!rep[i].device.empty()) {
                RAD_ERR("%s: %zu device band(s) resolved to no kernel -- a request that lands in "
                        "one of them cannot run:", who.c_str(), rep[i].device.size());
                for (const std::string& l : rep[i].device) RAD_ERR("    %s", l.c_str());
            }
            if (!rep[i].host_only.empty()) RAD_INFO("%s", rep[i].host_only.c_str());
            if (!rep[i].host.empty()) RAD_INFO("%s", rep[i].host.c_str());
        }
        /* A hole refuses startup: the bands come from this run's limits, so a request can land in
         * one, and that step would fail at issue and stop the engine. --debug-graph serves nothing,
         * so it continues to print the graph and reports the holes in its exit status
         * (Engine::dump). */
        for (const MissReport& m : rep)
            if (!m.device.empty() && !cfg_.debug_graph) {
                if (m.lossy_wire)
                    RAD_ERR("the band(s) above include the lossy wire --tp-wire wht6 asks for, "
                            "which the loaded kernel libraries do not implement at --tp %d; "
                            "--tp-wire exact asks for the exact one", cfg_.tp);
                RAD_ERR("not starting: the kernel libraries loaded have no kernel for the device "
                        "band(s) above, and this model needs them");
                return RAD_E_UNSUPPORTED;
            }
    }
    /* With control-vector slots one launch serves rows with different directions, which a kernel
     * must advertise. Additive steering (single-vector or slots) requires RAD_KERNEL_CAP_CVEC_ADD;
     * project-only setups without additive vectors remain compatible with older kernels. */
    if (cvec_slots_) {
        bool add_ok = true;
        std::string add_why;
        for (auto& r : ranks_) {
            r->program.cvec_slots = true;
            std::string why;
            if (control_vector_check_kernels(r->program, &why,
                                             RAD_KERNEL_CAP_CVEC_ROW_OFFSET) != RAD_OK) {
                RAD_ERR("--control-vector-slots %d: rank %d: %s", cfg_.control_vector_slots,
                        r->index, why.c_str());
                return RAD_E_UNSUPPORTED;
            }
            if (add_ok &&
                control_vector_check_kernels(r->program, &add_why,
                                             RAD_KERNEL_CAP_CVEC_ADD) != RAD_OK) {
                add_ok = false;
            }
        }
        cvec_slots_->set_allow_add(add_ok);
        int first = 0, last = 0;
        float strength = 0.0f;
        std::string source;
        CvecMode def_mode = CvecMode::Project;
        if (!add_ok &&
            cvec_slots_->info(kCvecDefaultSlot, &first, &last, &strength, &source, &def_mode) &&
            def_mode == CvecMode::Add) {
            RAD_ERR("--control-vector-slots %d: startup additive vector: %s",
                    cfg_.control_vector_slots, add_why.c_str());
            return RAD_E_UNSUPPORTED;
        }
    } else if (cvec_.loaded() && cvec_.mode == CvecMode::Add) {
        for (auto& r : ranks_) {
            std::string why;
            if (control_vector_check_kernels(r->program, &why, RAD_KERNEL_CAP_CVEC_ADD) != RAD_OK) {
                RAD_ERR("--control-vector %s: rank %d: %s", cfg_.control_vector.c_str(),
                        r->index, why.c_str());
                return RAD_E_UNSUPPORTED;
            }
        }
    }
    /* Checkpoint weights that cannot be served as stored cannot be loaded; name them all with the
     * remedy. */
    if (ckpt_src_) {
        const std::vector<std::string> no = ckpt_src_->refused();
        if (!no.empty()) {
            RAD_ERR("%zu weight(s) of %s are not in a form the engine serves as it stands -- "
                    "nothing is quantised at load. Convert the checkpoint to a container with a "
                    "recipe that says what they become (rad-convert --recipe):", no.size(),
                    cfg_.model.c_str());
            for (size_t i = 0; i < no.size() && i < 16; ++i) RAD_ERR("    %s", no[i].c_str());
            if (no.size() > 16) RAD_ERR("    ... and %zu more", no.size() - 16);
            return RAD_E_UNSUPPORTED;
        }
    }
    /* The first failing rank in position order names the failure, except that a rank's out of
     * memory goes ahead of a peer's state error: in one process a collective's peers leave its
     * rendezvous with RAD_E_STATE when one rank's build fails (libr4d/r4d_ar_entry.hip), and the
     * out of memory is the cause, whichever rank it was on. */
    int first = RAD_OK;
    bool nomem = false;
    for (size_t i = 0; i < st.size(); ++i) {
        if (st[i] < 0 && first == RAD_OK) first = st[i];
        if (st[i] == RAD_E_NOMEM) nomem = true;
    }
    if (first == RAD_E_STATE && nomem) return RAD_E_NOMEM;
    if (first < 0) return first;
    RAD_INFO("declare: %zu ops, %zu weights, %zu buffers, %zu KV groups",
             ranks_[0]->program.ops.size() - 1, ranks_[0]->program.weights.size() - 1,
             ranks_[0]->program.buffers.size() - 1, ranks_[0]->program.kv_groups.size());

    /* The draft head is exactly what the plugin declared (rad_declare_drafter). The core never
     * infers one from weight names or metadata, so third-party drafters need no core changes. */
    const Program& p0 = ranks_[0]->program;
    drafter_       = p0.drafter;
    drafter_name_  = p0.drafter_name;
    drafter_.name  = drafter_name_.c_str();
    const bool calib_history = drafter_.kind == RAD_DRAFT_HISTORY;
    if (calib_history && !cfg_.calib()) {
        RAD_ERR("'%s' history calibration requires --calib-corpus; it cannot run with "
                "--kld-record", drafter_.name);
        return RAD_E_UNSUPPORTED;
    }
    if (cfg_.n_spec <= 0 && !calib_history) drafter_ = RadDrafterDecl{};
    /* A tree drafter (rad_drafter_tree): its parents plane rides with the proposal. */
    tree_         = drafter_.kind == RAD_DRAFT_BLOCK && drafter_.depth > 0 && p0.drafter_tree;
    tree_parents_ = tree_ ? p0.drafter_parents : 0;
    /* --draft-suffix on a block drafter: its block is the verify window it was declared for, so a
     * window widened past num-speculative-tokens would have run a different block. */
    if (cfg_.draft_suffix && drafter_.kind == RAD_DRAFT_BLOCK && cfg_.n_spec_head > 0 &&
        cfg_.n_spec != cfg_.n_spec_head) {
        RAD_ERR("--draft-suffix on: '%s' is a block drafter, whose block is the verify window; "
                "--draft-suffix-max %d is past its %d draft(s) (set it to at most "
                "num-speculative-tokens)", drafter_.name, cfg_.draft_suffix_max, cfg_.n_spec_head);
        return RAD_E_UNSUPPORTED;
    }
    /* --draft-hybrid-max widened the window past the head: the drafter the plugin declared must be
     * the head's depth. A plugin that sizes its block from max_spec alone (built before
     * the metadata key RAD_META_DRAFT_HEAD_SPEC) would run a block the drafter was not trained at. */
    if (cfg_.draft_hybrid && cfg_.n_spec_head > 0 && cfg_.n_spec_head < cfg_.n_spec &&
        !cfg_.draft_suffix && drafter_.kind != RAD_DRAFT_NONE &&
        (int)drafter_.depth != cfg_.n_spec_head) {
        RAD_ERR("--draft-hybrid-max %d: '%s' declared %d draft(s), not the head's %d -- this "
                "architecture plugin sizes its drafter from the verify window "
                "(it does not read " RAD_META_DRAFT_HEAD_SPEC "); serve it without --draft-hybrid-max",
                cfg_.n_spec, drafter_.name, (int)drafter_.depth, cfg_.n_spec_head);
        return RAD_E_UNSUPPORTED;
    }
    if (cfg_.draft_suffix && drafter_.kind == RAD_DRAFT_BLOCK && tree_) {
        RAD_ERR("--draft-suffix on: '%s' proposes a tree; the suffix selector replaces a chain "
                "(--draft-tree off)", drafter_.name);
        return RAD_E_UNSUPPORTED;
    }
    /* --draft-short-from auto: a chain keeps its own block, a tree runs its short block from two
     * decoding sequences on. Its nodes are verify rows every drafting sequence pays for, which a
     * wide tree's extra nodes repay at one sequence and not at many. */
    short_from_    = cfg_.draft_short_from >= 0 ? cfg_.draft_short_from : (tree_ ? 2 : 0);
    drafter_short_ = drafter_.kind == RAD_DRAFT_BLOCK && short_from_ > 0
                   ? p0.drafter_short_block : 0;
    if (cfg_.draft_short_from > 0 && drafter_.kind == RAD_DRAFT_NONE)
        RAD_WARN("--draft-short-from %lld: this deployment runs no drafter, so there is no block "
                 "to shorten", (long long)cfg_.draft_short_from);
    else if (cfg_.draft_short_from > 0 && !drafter_short_)
        RAD_WARN("--draft-short-from %lld: '%s' %s", (long long)cfg_.draft_short_from,
                 drafter_name_.c_str(),
                 drafter_.kind == RAD_DRAFT_BLOCK ? "declares no shorter block, so it keeps its own"
                                                  : "is a serial head, which proposes no block");
    if (drafter_short_ && tree_)
        RAD_INFO("speculation: from %lld decoding sequences on, '%s' runs its short block of %lld "
                 "row(s), a tree of %lld node(s) over it", (long long)short_from_,
                 drafter_name_.c_str(), (long long)drafter_short_,
                 (long long)std::min<int64_t>(drafter_.depth, drafter_short_ - 1));
    else if (drafter_short_)
        RAD_INFO("speculation: from %lld decoding sequences on, '%s' runs its short block of %lld "
                 "row(s), %lld token(s)", (long long)short_from_,
                 drafter_name_.c_str(),
                 (long long)drafter_short_,
                 (long long)(drafter_short_ - ((drafter_.block > 0 ? drafter_.block
                                                                   : drafter_.depth + 1) -
                                               drafter_.depth)));
    if (tree_)
        RAD_INFO("speculation: '%s' proposes a tree of %d node(s); each verify follows the deepest "
                 "path the target agrees with, and that path's K and V move into place",
                 drafter_.name, drafter_.depth);
    if (cfg_.spec_ngram > 0 && drafter_.kind != RAD_DRAFT_NONE) {
        RAD_ERR("--spec-ngram drafts by prompt lookup alone, and this container declares the draft "
                "head '%s'; serve it with --num-speculative-tokens N, where prompt lookup fills in "
                "for the sequences the head declines", drafter_.name);
        return RAD_E_INVAL;
    }
    if (calib_history) {
        RAD_INFO("calib: '%s' history only; no draft proposals", drafter_.name);
    } else if (drafter_.kind != RAD_DRAFT_NONE) {
        /* A zero proposal handle means the sampler's token buffer: the head's logits go through
         * the ordinary sampler chain. */
        RAD_INFO("speculation: %s",
                 drafter_.kind == RAD_DRAFT_BLOCK
                 ? fmt("'%s' proposes %d token(s) in ONE block pass over %lld row(s) (mask id %d, "
                       "window %lld); prompt lookup fills in for any sequence it declines",
                       drafter_.name, drafter_.depth, (long long)drafter_.block,
                       (int)drafter_.mask_token, (long long)drafter_.window).c_str()
                 : fmt("'%s' drafts %d token(s) a step in %d serial pass(es); prompt lookup fills "
                       "in for any sequence it declines",
                       drafter_.name, drafter_.depth, drafter_.depth).c_str());
    } else if (cfg_.n_spec > 0 && cfg_.spec_ngram > 0) {
        /* --spec-ngram leaves the head out (RadBuildCtx::draft_head_off); the probe still names the
         * container's head, by its stated depth, though nothing declared it. */
        RAD_INFO("speculation: prompt lookup only (--spec-ngram %d) -- %s", cfg_.spec_ngram,
                 arch_probe_.draft_depth > 0
                 ? "the container's draft head is left out: not declared, loaded or placed"
                 : "this container declares no draft head");
    } else if (cfg_.n_spec > 0) {
        RAD_INFO("speculation: prompt lookup only -- this container declares no draft head");
    }
    const uint64_t t_lv = rad_mono_ns();
    probe_arena_levels();
    phase_done("arena levels", t_lv);
    return RAD_OK;
}

/* The mebibyte between a level's highest buffer and the memory above it, which is lent or holds
 * the stager's ring: what a kernel writes past the rows it was given lands there rather than in
 * an expert's weights. */
static constexpr int64_t kArenaGuard = 1ll << 20;

/* Brilliance, host test builds only (core/CMakeLists.txt): RAD_E2E_ARENA_BIND_FAIL=<rank> has that
 * rank's first arena level refuse to bind, which no tiny model does by itself (ppc_parity_test). */
static bool arena_test_fail(int rank) {
#ifdef RAD_ENABLE_RANK_STOP_TEST_HOOK
    const char* v = std::getenv("RAD_E2E_ARENA_BIND_FAIL");
    return v && *v && std::atoi(v) == rank;
#else
    (void)rank;
    return false;
#endif
}

/* The activation arena's smaller levels, sized by the plugin itself.
 *
 * Activations are declared for the largest step, but a decode step uses a few dozen of a prefill
 * chunk's rows, leaving most of the arena idle. The plugin declares again at smaller step sizes
 * (RadBuildCtx::shape_probe), since only its shape rules know how each buffer scales; each answer
 * with the same buffers and fewer rows becomes a level: same fixed region, transients packed lower,
 * the arena above them free while steps stay that small.
 *
 * The smallest level is at least 256 rows. A tiled kernel may write padding rows of its last tile;
 * the real size is a multiple of every tile, and levels keep that property so padding never
 * reaches the next buffer or past the level's end. Each level is 4x the one below, up to the chunk.
 *
 * Under --prefill-span there is one level more, at the shared budget (prefill_shared_tok). The
 * full plan is sized for a spanned step, which only a prefill alone in its step takes; every other
 * step is at most the shared size, and at this level the span's extra rows are lent.
 *
 * A refused level is simply dropped. */
void Engine::probe_arena_levels() {
    for (auto& r : ranks_) r->arena_levels.clear();
    RadArchProbe pb{};
    (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
    if (!pb.shape_probe_ok) {
        RAD_INFO("activation arena: not lent -- the '%s' plugin does not declare at a smaller step "
                 "size (RadArchProbe::shape_probe_ok)", plugins_.arch_plugin.c_str());
        return;
    }
    int64_t lo = 1;
    const int64_t per_seq = std::max<int64_t>(1 + std::max(cfg_.n_spec, 0), drafter_.block);
    const int64_t rows_min = cfg_.max_seqs * per_seq;
    while (lo < rows_min) lo <<= 1;
    lo = std::max<int64_t>(lo, 256);
    arena_span_rows_ = 0;
    const int64_t span_rows = prefill_span_enabled(cfg_) ? prefill_shared_tok(cfg_) : 0;
    const int64_t ladder_cap = span_rows > 0 ? std::min(span_rows, cfg_.max_tok) : cfg_.max_tok;
    std::vector<int64_t> want;
    for (int64_t R = lo; R < ladder_cap; R *= 4) want.push_back(R);
    if (span_rows >= lo && span_rows < cfg_.max_tok &&
        std::find(want.begin(), want.end(), span_rows) == want.end()) {
        want.push_back(span_rows);
        std::sort(want.begin(), want.end());
    }

    /* One sizing declare per (level, rank), all in parallel: they select and initialise nothing,
     * so they share no state. */
    const size_t nl = want.size(), nr = ranks_.size();
    std::vector<ArenaLevel>  got(nl * nr);
    std::vector<std::string> why(nl * nr);
    std::vector<char>        ok(nl * nr, 0);
    {
        std::vector<std::thread> th;
        th.reserve(nl * nr);
        for (size_t l = 0; l < nl; ++l)
            for (size_t i = 0; i < nr; ++i)
                th.emplace_back([this, &want, &got, &why, &ok, l, i, nr] {
                    EngineScope es(owner_, cfg_.served_model_name.c_str());
                    rad_deterministic_set(cfg_.deterministic ? 1 : 0);
                    Rank& r = *ranks_[i];
                    LogRank lr(r.index);
                    const size_t k = l * nr + i;
                    if (rad_dev_set(r.device) < 0) {
                        why[k] = fmt("could not bind device %d", r.device);
                        return;
                    }
                    RadBuildCtx bc = build_ctx(r.index, want[l]);
                    bc.shape_probe = 1;
                    Program probe;
                    LoraDeclare ld;
                    ld.cfg = &cfg_.lora;
                    ld.targets = lora_targets_;
                    const int st = rad_tools_declare(plugins_, declare_meta(), bc, &probe,
                                                     [this, &r](RadBuilder* bb, int64_t lw) {
                                                         return declare_sampler(r.index, bb, lw,
                                                                                true);
                                                     },
                                                     &r.program, sources(), true,
                                                     cfg_.lora.enabled() ? &ld : nullptr,
                                                     &expert_profile_);
                    if (st < 0) why[k] = fmt("the sizing declare failed: %s", rad_strerror(st));
                    else if (plan_level(r.program, probe, want[l], &got[k], &why[k]) >= 0)
                        ok[k] = 1;
                });
        for (auto& t : th) t.join();
    }

    std::string said;
    for (size_t l = 0; l < nl; ++l) {
        const int64_t R = want[l];
        size_t bad = nr;
        for (size_t i = 0; i < nr && bad == nr; ++i) if (!ok[l * nr + i]) bad = i;
        if (bad < nr) {
            RAD_WARN("activation arena: no level for %lld-token steps on rank %d -- %s",
                     (long long)R, ranks_[bad]->index, why[l * nr + bad].c_str());
        }
        /* Brilliance, PPC-1 (ppc4-engine): a level only where every process's rank has it (the
         * agreement runs for every level, in the same order everywhere). */
        if (ppc_) {
            bool all = bad == nr;
            if (ppc_agree_all_true("arena.level", &all) < 0) all = false;
            if (!all && bad == nr)
                RAD_WARN("activation arena: no level for %lld-token steps: another rank has none",
                         (long long)R);
            if (!all) continue;
        }
        if (bad < nr) continue;
        for (size_t i = 0; i < nr; ++i)
            ranks_[i]->arena_levels.push_back(std::move(got[l * nr + i]));
        if (R == span_rows) arena_span_rows_ = R;
        said += fmt("%s%lld tokens use %s", said.empty() ? "" : ", ", (long long)R,
                    humanb(ranks_[0]->arena_levels.back().end).c_str());
    }
    if (!said.empty())
        RAD_INFO("activation arena: %s of %s (the fixed region is %s); the rest is lent to the "
                 "expert slab while the steps are that small", said.c_str(),
                 humanb(ranks_[0]->program.arena_bytes).c_str(),
                 humanb(ranks_[0]->program.arena_fixed_bytes).c_str());
}

/* ================================================================== 5. plan */

/* R-SWA: a RAD_KV_RING group names its ring's W in the declaration (`window`). Tell the manager
 * before it plans, so the group is planned for per-sequence windows: sized for the whole context
 * plus one ring a sequence (the ring in the fixed costs), never capped at the declare-time
 * window, never snapshotted. Every plan (each sizing probe and the real manager) goes through
 * here, so they all plan the same bytes. */
int declare_ring_windows(KVManager& kv, const Program& prog) {
    for (size_t g = 1; g < prog.kv_groups.size(); ++g) {
        const RadKVGroupDecl& d = prog.kv_groups[g].decl;
        if (d.kind != RAD_KV_RING) continue;
        RAD_TRY(kv.declare_runtime_window((int32_t)g, d.window));
    }
    return RAD_OK;
}

/* A process-per-card rank runs this admission for its own rank and the job's (ppc_admit) for all
 * of them: both keep the same host-RAM floor. */
static_assert(ppc::kDefaultFloor == kHostRamFloor,
              "the PPC job's floor (ppc/job.h) and the engine's (place/host_admit.h) differ");

/* Brilliance: the host admission for the routed-expert file and RAM tiers (place/host_admit.h),
 * measured now. `ram_store` is every rank's RAM store; `pins` every rank's pinned pool. Logs the
 * verdict either way and returns RAD_E_NOMEM on a refusal. */
/* The admission itself. `trace` (Windows, --plan-only with a plan report only; null otherwise)
 * receives the inputs exactly as read here and the verdict; it changes nothing decided. */
static int expert_tier_admission_traced(const Config& cfg, int64_t pins, int64_t ram_store,
                                        int64_t relay_scratch, const char* when,
                                        std::string* why_out, int64_t* cap_out, int64_t* avail_out,
                                        HostAdmitTrace* trace, const std::string& context = {},
                                        int64_t tier_pins = -1, StartAllowance* start = nullptr) {
    HostAdmitIn in;
#if defined(_WIN32)
    const os::MemInfo m = os::mem_info();
    in.avail = m.avail;
    in.commit_avail = m.commit_avail;
    /* current_planning_cap(), with its snapshot kept for the trace: the same one reading. */
    const hb::Snapshot pin_inputs = device_pin_snapshot();
    const auto cap = hb::planning_cap(pin_inputs);
    in.pin_cap = hb::to_legacy_cap(cap.bytes);
#else
    (void)trace;
    in.avail = meminfo_bytes("MemAvailable");
    bool lifted = false;
    in.pin_cap = amdgpu_pin_cap(&lifted);
#endif
    in.pinned_now = process_host_pins();
    in.pins = pins;
    in.ram_store = ram_store;
    in.relay_scratch = relay_scratch;
    in.misc = kHostMiscAllowance + (tier_pins >= 0 ? tier_pins : cfg.prefix_cache_mib * ((int64_t)1 << 20));
    if (start) in.taken = start->at_check(in.avail, in.pinned_now, kHostMiscAllowance, rad_mono_ns());
    const int64_t usable = in.avail < 0 ? in.avail : in.avail + in.taken;   /* what the check goes by */
#if defined(_WIN32)
    const HostAdmitOut o = host_admit(in, cap);
    if (trace) {
        trace->taken = true;
        trace->ram_total = m.total;
        trace->avail = usable;
        trace->commit_avail = in.commit_avail;
        trace->pins = pin_inputs;
        trace->cap = cap;
        trace->pin_cap = in.pin_cap;
        trace->pinned_now = in.pinned_now;
        trace->pins_new = in.pins;
        trace->ram_store = in.ram_store;
        trace->relay_scratch = in.relay_scratch;
        trace->misc = in.misc;
        trace->floor = in.floor;
        trace->ok = o.ok;
        try {
            trace->why = o.ok ? std::string() : o.why;
        } catch (...) {
            trace->taken = false;   /* the refusal's code cannot be kept: no report */
        }
    }
#else
    const HostAdmitOut o = host_admit(in);
#endif
    if (cap_out) *cap_out = in.pin_cap;
    if (avail_out) *avail_out = usable;
    if (start && start->before.avail >= 0)
        RAD_INFO("host admission (%s): %s available now, %s before this start; it has taken %s of its %s "
                 "loader and system allowance, which is not subtracted twice%s", when,
                 host_admit_gib(in.avail).c_str(), host_admit_gib(start->before.avail).c_str(),
                 host_admit_gib(in.taken).c_str(), host_admit_gib(kHostMiscAllowance).c_str(),
                 in.taken || start->before.fresh(rad_mono_ns()) >= 0
                     ? "" : " (the earlier reading is too old to count)");
    if (!o.ok) {
        if (why_out) *why_out = std::string("host admission (") + when + "): " + o.why;
        // The optional store's caller reports a single disk fallback, not a failed load.
        if (fit_ram_store(cfg)) return RAD_E_NOMEM;
        /* `context`: the other processes' VRAM on the serving cards (vram_others_host_note), named
         * beside the refusal, not as a figure in it. */
        RAD_ERR("host admission (%s): refused: %s. Nothing was allocated for it.%s%s", when,
                o.why.c_str(), context.empty() ? "" : " ", context.c_str());
        return RAD_E_NOMEM;
    }
    RAD_INFO("host admission (%s): admitted: peak %s (pinned pools %s, expert RAM %s, relayout "
             "inputs %s, loader and system %s) of %s available leaves %s, floor %s; pins %s held "
             "+ %s to come of a %s cap", when, host_admit_gib(o.peak).c_str(),
             host_admit_gib(in.pins).c_str(), host_admit_gib(in.ram_store).c_str(),
             host_admit_gib(in.relay_scratch).c_str(), host_admit_gib(in.misc).c_str(),
             host_admit_gib(usable).c_str(), host_admit_gib(o.left).c_str(),
             host_admit_gib(in.floor).c_str(), host_admit_gib(in.pinned_now).c_str(),
             host_admit_gib(in.pins).c_str(),
             in.pin_cap >= 0 ? host_admit_gib(in.pin_cap).c_str() : "no");
    return RAD_OK;
}

int expert_tier_admission(const Config& cfg, int64_t pins, int64_t ram_store,
                          int64_t relay_scratch, const char* when,
                          std::string* why_out, int64_t* cap_out, int64_t* avail_out,
                          const std::string& context, int64_t tier_pins, StartAllowance* start) {
    return expert_tier_admission_traced(cfg, pins, ram_store, relay_scratch, when, why_out, cap_out,
                                        avail_out, nullptr, context, tier_pins, start);
}

std::string Engine::vram_others_host_context() const {
    if (vram_others_read_.empty()) return "";
    std::vector<int> cards;
    std::vector<std::string> bdfs;
    for (const auto& r : ranks_) {
        cards.push_back(r->device);
        bdfs.push_back(dev_pci_address(r->device));
    }
    return vram_others_host_note(cards, bdfs, vram_others_read_);
}

/* The relayout threads' inputs at most, every rank's: a thread's input never exceeds one read
 * window (the planner's bound on a relaid weight's planes). */
int64_t relay_scratch_bound(int tp) {
    const unsigned hw = std::thread::hardware_concurrency();
    const int64_t threads = std::max(1u, std::min(8u, hw / 2));
    return (int64_t)std::max(tp, 1) * threads * RAD_PLACE_FILE_WINDOW_BYTES;
}

#if defined(_WIN32)
// Additional private guard. Use the same host policy before pools and again
// after loading, with only the outstanding costs at each point. This neither
// changes the replay capture nor replaces the owner's live admission.
static int card_prefix_room(const CardPrefixBudget& p, int64_t floor, int64_t pools, int64_t vram,
                            int64_t pageable, int64_t misc) {
    if (p.pending <= 0 || p.pageable <= 0 || p.device <= 0 || floor < 0 ||
        !brl::brt::card_bytes_fit({pools, p.pending, pageable, p.pageable, misc, floor}) ||
        !brl::brt::card_bytes_fit({vram, p.device, pageable, p.pageable, misc})) return RAD_E_INVAL;
    const auto mem = os::mem_info();
    hb::Snapshot machine;
    machine.ram_avail = hb::reading(mem.avail);
    machine.commit_avail = hb::reading(mem.commit_avail);
    /* Unknown when Windows did not answer: the check below then refuses (job_limit.h). */
    machine.job_object = job_limit_room(os::job_memory_limit());
    if (machine.job_object.state != hb::State::Unbounded) machine.process_commit = os::process_commit();
    hb::Charges claim;
    claim.count_staging = false;  // planning_cap has already withheld the staging reserve
    int64_t pinned = 0, mapped = 0;
    rad_dev_alloc_totals(RAD_MEM_HOST_PINNED, &pinned, nullptr);
    rad_dev_alloc_totals(RAD_MEM_HOST_MAPPED, &mapped, nullptr);
    if (!brl::brt::card_bytes_fit({pinned, mapped})) return RAD_E_INVAL;
    claim.pinned_now = pinned + mapped;
    claim.pins_new = pools + p.pending;
    claim.pageable_new = pageable + p.pageable;
    claim.misc = misc;
    // As in private ledger admission, hb takes this debit only from the job.
    claim.vram_commit = vram + p.device + claim.pageable_new + misc;
    hb::Policy policy;
    policy.floor = std::max(floor, kHostRamFloor);
    const auto cap = current_planning_cap();
    if (cap.bytes.state != hb::State::Known) return RAD_E_STATE;
    const auto verdict = hb::admit_capped(machine, claim, cap, policy);
    if (!verdict.ok) {
        RAD_ERR("W3 prefix: %s", hb::refusal(verdict.why, verdict.text).c_str());
        return RAD_E_NOMEM;
    }
    return RAD_OK;
}

/* Brilliance (issue #1): a Windows job object's memory limit caps commit, and WDDM charges
 * hipMalloc VRAM to commit, so a plan past it would see a card pool refused as out of memory
 * with room on the card. Checked from the budgets before any pool, every start and
 * --plan-only alike. */
static int admit_pool_commit(const Config& cfg, const std::vector<Config>& rank_configs,
                             int64_t pool_pins, int64_t pending) {
    const JobMemoryLimit job = os::job_memory_limit();
    if (job.unknown) {   /* an unread limit is not "no limit": job_limit_verdict refuses */
        const JobLimitVerdict verdict = job_limit_verdict(job, os::process_commit(), 0, 0);
        RAD_ERR("host: %s. Nothing was allocated for it.", verdict.message.c_str());
        if (cfg.plan_only) RAD_ERR("--plan-only: stopped before loading: the job object's "
                                    "memory limit could not be read");
        return RAD_E_NOMEM;
    }
    if (job.binding() >= 0) {
        const int64_t MiB = (int64_t)1 << 20;
        if (!brl::brt::card_bytes_fit({pool_pins, pending})) return RAD_E_INVAL;
        const int64_t pins = pool_pins + pending;
        int64_t vram = 0;
        for (const Config& rank : rank_configs)
            vram += (rank.vram_weights_mib + rank.vram_kv_mib) * MiB;
        /* Measured (win/os/job_limit.h): hipMalloc pools are charged to commit, HIP
         * virtual-memory ones are not; with more than one card visible every pool is a
         * hipMalloc. */
        const auto now = os::process_commit();
        if (!brl::brt::card_bytes_fit({now, vram, pins})) return RAD_E_INVAL;
        const JobLimitVerdict verdict =
            job_limit_verdict(job, now, vram, pins, !VMem::supported());
        if (verdict.refuse) {
            RAD_ERR("host: %s. Nothing was allocated for it.", verdict.message.c_str());
            if (cfg.plan_only) RAD_ERR("--plan-only: stopped before loading: the job object's "
                                        "memory limit refused the budgets");
            return RAD_E_NOMEM;
        }
        RAD_INFO("host: %s", verdict.message.c_str());
    }
    return RAD_OK;
}

/* Unknown table policy stops card_extras before it sizes anything. Keep the
 * individual declared requests visible without manufacturing a policy or
 * returning a usable CardExtras. A failed group contributes no figures. */
static void report_card_components(const brl::brt::CardExtraFacts& f) {
    namespace sizes = brl::brt::detail;
    const auto& p = f.pass.program;
    const auto& c = f.pass.effective;
    brl::brt::CardExtraPins h;
    int64_t rows = 0;
    const bool tables = sizes::extra_tables(p, h.weight_tables);
    const bool routes = sizes::extra_routes(p, f.pass.plan, h, rows);
    const bool draft = sizes::extra_draft(p, c, h);
    const bool lazy = f.sampler && sizes::extra_lazy(p, c, *f.sampler, f.tokens, h);
    const bool slots = sizes::extra_product(h.step_slots, {c.max_seqs, sizeof(StepSlot)});
    auto device = [](const char* kind, int64_t bytes) {
        if (bytes > 0)
            RAD_INFO("W3 declared device item kind=%s raw_bytes=%lld", kind, (long long)bytes);
    };
    if (tables) {
        RAD_INFO("W3 declared pins weight_tables=%lld", (long long)h.weight_tables);
        device("WeightTables", h.weight_tables);
    } else {
        RAD_WARN("W3 declared tables unavailable: invalid or overflowing operand runs");
    }
    if (routes) {
        RAD_INFO("W3 declared pins route_banks=%lld file_routes=%lld",
                 (long long)h.route_banks, (long long)h.file_routes);
        device("RouteRows", rows);
    } else {
        RAD_WARN("W3 declared routing unavailable: invalid routing geometry or arena table");
    }
    if (draft) {
        RAD_INFO("W3 declared pins couple_draw=%lld couple_readback=%lld depth_readback=%lld",
                 (long long)h.couple_draw, (long long)h.couple_readback, (long long)h.depth_readback);
    } else {
        RAD_WARN("W3 declared draft unavailable: unsupported draft or invalid coupling planes");
    }
    if (lazy) {
        RAD_INFO("W3 lazy pin bounds score_bound=%lld token_bound=%lld group_counters=%lld",
                 (long long)h.score_bound, (long long)h.token_bound, (long long)h.group_counters);
    } else {
        RAD_WARN("W3 lazy bounds unavailable: invalid sampler, token, scoring or group geometry");
    }
    // step_state_init allocates one slot array on each side and a separate
    // device request for the unique EOG IDs, even for a known empty list.
    if (slots) {
        RAD_INFO("W3 declared pins step_slots=%lld", (long long)h.step_slots);
        device("StepSlots", h.step_slots);
    } else {
        RAD_WARN("W3 declared step slots unavailable: invalid or overflowing count");
    }
    if (tables && routes && draft && lazy && slots) {
        int64_t subtotal = 0;
        bool fits = true;
        for (auto pin : {h.weight_tables, h.route_banks, h.file_routes, h.step_slots, h.couple_draw,
                         h.couple_readback, h.depth_readback, h.score_bound, h.token_bound, h.group_counters})
            fits = fits && sizes::extra_add(subtotal, pin);
        if (fits) RAD_INFO("W3 declared and lazy pins subtotal_bytes=%lld", (long long)subtotal);
        else RAD_WARN("W3 declared and lazy pin subtotal overflow");
    }
    if (!f.eog || f.eog->size() > INT32_MAX ||
        std::any_of(f.eog->begin(), f.eog->end(), [&](int32_t id) { return id < 0 || id >= p.meta.n_vocab; })) {
        RAD_WARN("W3 declared EOG unavailable: missing vocabulary, oversized list or invalid ID");
        return;
    }
    auto ids = *f.eog;
    std::sort(ids.begin(), ids.end());
    const auto count = std::unique(ids.begin(), ids.end()) - ids.begin();
    device("Eog", std::max<int64_t>(1, count) * (int64_t)sizeof(int32_t));
}
#endif

StartupStatus Engine::plan() {
    RAD_TRY(plan_draft_coupling());
    if (cfg_.tower_placement == TablePlacement::Disk) {
#if defined(_WIN32)
        const char* stage = std::getenv("RADIANCE_PIPE_STAGE");
        if (cfg_.tp != 1 || ranks_.size() != 1 || device_is_host() || broker_ || ppc_ ||
            cfg_.process_per_card || threaded_ || card_attempt_ || cfg_.placement != "expert_tiered" ||
            !file_ || side_ || ext_ || !cfg_.model.ends_with(".rad") || !file_->local_fixed_disk() ||
            cfg_.lora.enabled() || cfg_.pipe_remote_drafter || (stage && *stage)) {
            RAD_ERR("--vision-tower-placement disk requires one Windows GPU, one model, "
                    "expert_tiered and one local .rad without adapters or sidecars");
            return RAD_E_UNSUPPORTED;
        }
#else
        return RAD_E_UNSUPPORTED;
#endif
    }
#if defined(_WIN32)
#if defined(BRL_BRT_THREADED)
    std::optional<brl::brt::CardProbeShape> thread_shape;
    if (threaded_) {
        if (stop_requested_.load() || brl::brt::attempt_monitor::failed()) return RAD_E_CANCELLED;
        if (ranks_.size() != threaded_->bdfs.size() || !card_pool_sizes(cfg_) || !vocab_ ||
            brl::brt::kv_streaming_possible(cfg_)) return RAD_E_UNSUPPORTED;
        thread_shape.emplace(cfg_);
        for (const auto& r : ranks_)
            if (!brl::brt::detail::card_arena_sized(r->program) || r->program.is_pass_driven())
                return RAD_E_UNSUPPORTED;
    }
#endif
    std::optional<brl::brt::CardPlanPass> pass;
    std::optional<brl::brt::CardFinalReading> final_read;
    std::optional<bool> card_xp;
    brl::brt::FitReading card_fit;
    int64_t card_room_hold = 0;
    int64_t pending_pins = 0;
    std::optional<brl::brt::CardStoreGeometry> planned_store;
    bool drafter_snapshot_planned = false;
    if (auto* card = card_attempt_) {
        ++card_observation::plans;
        if (ranks_.size() != 1 || !ranks_[0] || !file_ || plan_cap_ || broker_ || ppc_ ||
            device_is_host() || !brl::brt::detail::card_settings_supported(cfg_, card->allow_qwen_prefix) ||
            !card_pool_sizes(cfg_) || cfg_.max_ctx <= 0 || cfg_.max_seqs <= 0 ||
            cfg_.max_tok <= 0 || cfg_.n_spec < 0 ||
            cfg_.max_seqs > INT64_MAX / cfg_.max_ctx) return RAD_E_STATE;
        const Rank& r = *ranks_[0];
        if (r.index != 0 || r.device != card->device || r.program.is_pass_driven() ||
            !r.program.logits_buf || r.program.pooled_buf || r.program.ctx.shape_probe ||
            !brl::brt::detail::card_arena_sized(r.program)) return RAD_E_UNSUPPORTED;
        pass.emplace(card->requested, cfg_, r.program, r.plan);
        pass->path = brl::brt::CardPlanPass::Path{device_is_host(), ppc_ != nullptr,
                                                  card->pipeline, broker_ != nullptr};
        pass->ranks = static_cast<int>(ranks_.size());
        pass->rank = r.index;
        pass->device = r.device;
        pass->selected_bus = card->selected_bus;
        pass->identified_device = card->device;
        pass->identified_bdf = card->bdf;
    }
#endif
    /* The budget is resolved once, for every rank, before any rank allocates. vram_budget_resolve
     * folds the smallest capacity with the largest program so one split fits every card, and
     * writes it into Config; per-rank resolution would let rank 1 measure a card rank 0 already
     * filled.
     *
     * All inputs exist by now: declare() has run (buffer plan, KV groups), and every kernel init
     * has run, so code objects are resident and free VRAM is the steady-state reading. */
    std::vector<VramFacts> facts;
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
    int64_t threaded_batch_room = 0;
#endif
    bool try_fit_ram = false;
    {
        facts.reserve(ranks_.size());
        vram_fit_notice_.clear();
        vram_hidden_.assign(ranks_.size(), 0);
        late_step_bytes_ = late_lazy_bytes_ = late_step_host_bytes_ = 0;
        /* Brilliance: every other process's use of each card, read beside the budget's own reading
         * of it (mem/vram_others.h). The budget counts it as already held; the line names who holds
         * it, and the settle check below names any that take more before the engine serves. */
        {
            std::vector<int> cards;
            std::vector<std::string> bdfs;
            std::vector<int64_t> reserves;
            std::vector<bool> named;
            for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                auto& r = ranks_[ri];
                cards.push_back(r->device);
                bdfs.push_back(dev_pci_address(r->device));
                reserves.push_back(vram_budget_headroom_mib(cfg_, ri));
                named.push_back(cfg_.card_headroom_mib.count(r->device) != 0);
            }
#if defined(_WIN32)
            if (pass) {
                pass->card.rank = pass->rank;
                pass->card.bdf = bdfs.front();
                if (pass->card.bdf != pass->identified_bdf) return RAD_E_DEVICE;
                pass->from_unix_ms = plan_report_unix_ms();
            }
            /* BRT W2 T3: the plan report's observation interval opens before the first reading. */
            if (plan_cap_) {
                plan_cap_->from_unix_ms = plan_report_unix_ms();
                plan_cap_->to_unix_ms = -1;
                plan_cap_->cards_read = false;
                plan_cap_->cards.clear();
                plan_cap_->last = {};
            }
#endif
            vram_others_read_ = read_vram_holders(bdfs);
#if defined(_WIN32)
            /* BRT W2 T3: each rank's card by the address just read for it; the rest below. */
            if (plan_cap_) {
                try {
                    for (size_t ri = 0; ri < ranks_.size() && ri < bdfs.size(); ++ri) {
                        brl::brt::CardReading c;
                        c.rank = ranks_[ri]->index;
                        c.bdf = bdfs[ri];
                        plan_cap_->cards.push_back(std::move(c));
                    }
                } catch (...) {
                    plan_cap_.reset();   /* optional: the report is left out, nothing else changes */
                }
            }
#endif
            const std::string seen = vram_holders_report(cards, bdfs, vram_others_read_, reserves, named);
            if (!seen.empty()) RAD_INFO("device: %s", seen.c_str());
        }
        /* The lookup tables' sizes: per rank where sharded (the embedding; the towers are read
         * from `wfs`), once where not (the n-gram table, read by every rank from one mapping). */
        std::vector<int64_t> emb_bytes;
        std::vector<WeightFootprint> wfs;
        int64_t ngram_bytes = 0, kv_floor = 0;
        /* One checkpoint slot (every rank's shard) and the ranks' host activation arenas: pinned
         * after the tables are placed, outside every pool. */
        int64_t ck_slot = 0, host_arenas = 0;
#if defined(_WIN32)
        int64_t ck_probed = 0;
        const char* ck_kind = nullptr;
        /* BRT W2 (arena14 H1): each rank's host arena high-water mark, read as host_arenas reads it
         * (capture only; host_arenas itself stays the raw sum). */
        std::vector<int64_t> arena_marks;
        static_assert(brl::brt::kHostArenaAlignUnit == static_cast<int64_t>(RAD_ALIGN_UNIT),
                      "the capture rounds the host arenas as Arena::init does");
#endif
        bool ngram_device = false, ngram_host = false;
        PpcTier tier;   /* PPC-1: this rank's share of the prefix tier, from the probe */
        const int64_t ctx = cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;
        for (auto& r : ranks_) {
            RAD_TRY(rad_dev_set(r->device));
            VramFacts f{};
            /* One hardware queue's VRAM, measured as the difference between creating the first and
             * the second queue (the runtime's one-time setup lands on the first, and is charged to
             * `already held`). The compute stream, the mover's and a second lane are created after
             * this reading, and the driver backs each with VRAM beyond its ring. */
            {
                RadStream q[2] = { nullptr, nullptr };
                RadDeviceProps a{}, b{};
#if defined(_WIN32)
                bool measured = false;
#endif
                if (rad_stream_create(&q[0], 0) >= 0 && rad_dev_props(r->device, &a) >= 0 &&
                    rad_stream_create(&q[1], 0) >= 0 && rad_dev_props(r->device, &b) >= 0)
#if defined(_WIN32)
                {
                    measured = (!pass && !threaded_) || (q[0] && q[1] && a.vram_bytes > 0 && a.vram_bytes == b.vram_bytes &&
                                         a.vram_free >= 0 && b.vram_free >= 0 && a.vram_free <= a.vram_bytes &&
                                         b.vram_free <= b.vram_bytes);
                    if (measured) f.queue_bytes = std::max<int64_t>(a.vram_free - b.vram_free, 0);
                }
#else
                    f.queue_bytes = std::max<int64_t>(a.vram_free - b.vram_free, 0);
#endif
                for (RadStream s : q) if (s) rad_stream_destroy(s);
#if defined(_WIN32)
                if ((pass || threaded_) && brl::brt::attempt_monitor::failed()) return RAD_E_DEVICE;
                if (pass && measured) ++card_observation::queue_pairs;
                if ((pass || threaded_) && !measured) return RAD_E_DEVICE;
#endif
            }
            f.n_queues = 2 + (r->program.scratch_regions > 1 ? 1 : 0);
            f.queue_scratch = 0;   /* set below, once props are read */
            /* The weights' cost, split into the fixed floor and the elastic plane
             * (weight_footprint in core/place/planner.h). Per rank, so already this card's share
             * under TP. */
            WeightFootprint wf;
            weight_footprint(r->program, &wf, TablePlacement::Vram, TablePlacement::Disk,
                             device_is_host(), file_ != nullptr);
            /* The expert prefetch's stream, ring and buffers, when it can run: experts in a pinned
             * pool, one rank, not --deterministic, and a spare DMA engine (asked before the free
             * reading below, so its queue is already counted there). */
            const bool xp_candidate = wf.routed && wf.expert_unit_max > 0 && !cfg_.deterministic &&
                cfg_.tp == 1 && (cfg_.placement == "auto" || cfg_.placement == "expert_tiered");
            bool query_xp = xp_candidate;
#if defined(_WIN32)
            // Record capability even when this rank needs no prefetch bytes.
            // Ask just once: a backend can create a queue on query.
            if (pass) query_xp = true;
#endif
            const bool xp_supported = query_xp && rad_xp_supported(r->device);
#if defined(_WIN32)
            if (pass) card_xp = xp_supported;
#endif
            if (xp_candidate && xp_supported) {
                /* Routed layers counted as Ctx::bind_routing does, including a head past the trunk. */
                int64_t nl = r->program.meta.n_layers;
                for (const WeightInfo& w : r->program.weights)
                    if (w.decl.group.expert >= 0) nl = std::max(nl, (int64_t)w.decl.group.layer + 1);
                f.n_queues += 1;
                f.prefetch = xp_device_bytes(wf.expert_unit_max, nl);
            }
            RadDeviceProps props{};
#if defined(_WIN32)
            const int props_status = rad_dev_props(r->device, &props);
            if (cfg_.tower_placement == TablePlacement::Disk &&
                (props_status != RAD_OK || props.is_host_backend || props.unified || props.vram_bytes <= 0)) {
                RAD_ERR("--vision-tower-placement disk requires a verified discrete Windows GPU");
                return RAD_E_UNSUPPORTED;
            }
            if ((pass || threaded_) && (props_status != RAD_OK || props.unified || props.vram_bytes <= 0 ||
                         props.vram_free < 0 || props.vram_free > props.vram_bytes)) return RAD_E_DEVICE;
            if (pass) pass->planning_props = props;
#else
            rad_dev_props(r->device, &props);
#endif
            f.queue_scratch = rad_dev_resident_scratch_bytes(&props);
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
            if (threaded_ && (f.queue_bytes < 0 || f.queue_bytes > INT64_MAX / f.n_queues ||
                              f.queue_scratch < 0 || f.queue_scratch > INT64_MAX - f.queue_bytes * f.n_queues))
                return RAD_E_INVAL;
#endif
            if (cfg_.adaptive_vram_mib) {
#if defined(_WIN32) && defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
                if (props_status != RAD_OK || props.is_host_backend || props.unified || broker_ ||
                    ppc_ || threaded_ || card_attempt_ || cfg_.process_per_card || pipe_role() ||
                    cfg_.vram_claim || ranks_.size() != 1 || cfg_.tp != 1 || !wf.routed ||
                    cfg_.placement != "expert_tiered" || !VMem::supported() ||
                    dev_desktop_room(r->device, props.vram_bytes) < 0) {
                    RAD_ERR("--adaptive-vram-mib needs one standalone discrete Windows GPU with "
                            "HIP virtual memory, DXGI counters and --placement expert_tiered");
                    return RAD_E_UNSUPPORTED;
                }
                desktop_capacity_ = props.vram_bytes;
#else
                RAD_ERR("--adaptive-vram-mib requires the Windows HIP backend");
                return RAD_E_UNSUPPORTED;
#endif
            }
            f.capacity = props.vram_bytes;
            f.free     = props.vram_free;
            /* Brilliance (issue #22): where Windows' counters show the card's free reading left
             * other processes out (a card that drives the display), the budget counts what they
             * hold as already held too (mem/vram_others.h, vram_held_call). */
            {
                const size_t ri = facts.size();
                const VramHeldCall held = vram_held_call(
                    props.vram_bytes, props.vram_free,
                    ri < vram_others_read_.size() ? vram_others_read_[ri] : VramHolders{});
                /* And the first process of a launch that changed its shape (ppc/job.h, kEnvStayed). */
                int64_t& stayed = vram_stayed_ = 0;
                if (const char* s = ppc_ ? std::getenv(ppc::kEnvStayed) : nullptr)
                    for (const StayedCard& c : stayed_parse(s))
                        if (c.bdf == dev_pci_address(r->device)) {
                            stayed = stayed_unseen(c, held);
                            RAD_INFO("device: card %d: this launch's first process keeps %s of it; the budget counts "
                                     "that %s", r->device, humanb(c.held).c_str(),
                                     stayed ? "on top of the free reading" : "in what is already held");
                        }
                f.others_hidden = held.hidden + stayed;
                f.free = std::max<int64_t>(props.vram_free - f.others_hidden, 0);
                if (vram_hidden_.size() <= ri) vram_hidden_.resize(ri + 1, 0);
                vram_hidden_[ri] = f.others_hidden;
                if (!held.why.empty())
                    RAD_INFO("device: card %d already held: %s", r->device, held.why.c_str());
            }
            /* Unified memory: the pinned host pool is the same RAM as the card, so the
             * budget charges it against the one ledger. */
            f.unified     = props.unified != 0;
            const bool need_kv_host = !cfg_.prefix_cache_save.empty() || cfg_.handoff_pool_mib > 0;
            const int64_t kv_host_mib = need_kv_host ? cfg_.prefix_cache_mib : 0;
            f.host_pinned = f.unified ? (cfg_.host_pool_mib + kv_host_mib) * ((int64_t)1 << 20) : 0;
            /* On integrated graphics an eighth of host memory stays the host's, on top of the free
             * figure's own bound (core/device/hip.cpp), so the OS is not driven to reclaim and
             * kill. */
            if (dev_integrated(r->device)) {
                const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
                if (pages > 0 && page > 0) f.host_reserve = (int64_t)pages * page / 8;
            }
            arena_plan_bytes(r->program, nullptr, &f.arena);
            f.statics = wf.statics;
            f.experts = wf.experts;
            f.expert_spare = wf.expert_spare;
            /* This rank's routed experts under --expert-split, and the least a routed-expert
             * kernel accepts (2, or the model's top_k: the grouped MXFP4 GEMM refuses top_k >
             * n_expert). The per-card report names the smaller card's count and suggests the most
             * it could hold; both stay 0 for an even split, whose division is the block's. */
            if (wf.routed && meta_.n_expert > 0) {
                int64_t ne = 0, ne_base = 0;
                bool given = false;
                const bool ok = rad_expert_split(
                    meta_.n_expert, cfg_.tp, r->index, 2,
                    cfg_.expert_split.empty() ? nullptr : cfg_.expert_split.c_str(),
                    &ne, &ne_base, &given);
                /* A configured list's count, not an even split's: the even division is the
                 * block's own, and the core would be guessing at it. */
                if (ok && given) f.expert_count = ne;
                f.expert_least = std::max<int64_t>(2, meta_.n_expert_used);
            }
            wfs.push_back(wf);
            /* The cache lends where units move and the pool can return blocks in place. */
            f.lends = VMem::supported() && !cfg_.deterministic &&
                      (cfg_.placement == "auto" || cfg_.placement == "expert_tiered");
            emb_bytes.push_back(wf.embedding);
            ngram_bytes = std::max(ngram_bytes, wf.ngram);
            ngram_device = ngram_device || wf.ngram_device;
            ngram_host = ngram_host || wf.ngram_host;
            /* The staging region is sized only where the arena lends its top: without smaller
             * levels nothing returns it to the slab at decode, and a deterministic plan moves
             * nothing. Brilliance (ppc-stager): --prefill-stage on sizes it on a static plan too,
             * where it is kept, not lent (core/place/stager.h). */
            if (prefill_stage_sized(cfg_, !r->arena_levels.empty()))
                f.expert_layer_max = wf.expert_layer_max;
            /* A throwaway manager: plan_groups is configure()'s pure-arithmetic half and touches no
             * memory, and the real pool does not exist yet. */
            KVManager probe;
            const int64_t arena_mark = arena_host_bytes(r->program);
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
            if (threaded_ && (arena_mark < 0 || arena_mark > INT64_MAX - host_arenas ||
                              props.device_id != r->device || props.n_cu <= 0 ||
                              facts.size() >= vram_others_read_.size() || !vram_others_read_[facts.size()].known))
                return RAD_E_DEVICE;
#endif
#if defined(_WIN32)
            if (arena_mark < 0 || arena_mark > INT64_MAX - host_arenas) return RAD_E_INVAL;
#endif
            host_arenas += arena_mark;
#if defined(_WIN32)
            if (plan_cap_) arena_marks.push_back(arena_mark);
            const bool snapshot = drafter_window_snap(r->program);
            probe.set_drafter_window_snapshot(snapshot);
            if (pass) pass->drafter_snap = snapshot;
#else
            probe.set_drafter_window_snapshot(drafter_window_snap(r->program));
#endif
            if (declare_ring_windows(probe, r->program) == RAD_OK &&
                probe.plan_groups(r->program.kv_groups, cfg_) == RAD_OK) {
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
                if (threaded_) {
                    auto& shard = threaded_->geometry[facts.size()];
                    shard = brl::brt::CardStoreGeometry::read(probe, snapshot);
                    if (!shard || shard->slot > INT64_MAX - ck_slot) return RAD_E_INVAL;
                }
#endif
#if defined(_WIN32)
                if (probe.checkpoint_bytes() < 0 || probe.checkpoint_bytes() > INT64_MAX - ck_slot)
                    return RAD_E_INVAL;
#endif
                ck_slot += probe.checkpoint_bytes();
#if defined(_WIN32)
                if (!ck_probed) ck_kind = checkpoint_kind(probe);
                ++ck_probed;
                if (pass) {
                    if (ck_slot < 0) return RAD_E_INVAL;
                    drafter_snapshot_planned = probe.drafter_window_snapshot();
                    // Keep the original TP1 probe, including a valid empty window list.
                    planned_store = brl::brt::CardStoreGeometry::read(probe, snapshot);
                    if (!planned_store || planned_store->slot != ck_slot ||
                        planned_store->snapped != drafter_snapshot_planned) return RAD_E_STATE;
                }
#endif
                /* The budget must see the streamed plan before it sizes the pool: a streamed group's
                 * ceiling is max(ring, one layer of its context), not its whole cache
                 * (docs/KV-STREAMING.md §4.1). */
                RAD_TRY(kvstream_cap_probe(probe, cfg_, r->program, ctx));
                /* Brilliance, PPC-1: a rank that holds nothing of the streamed group plans no ring; the
                 * group streams on the others all the same. */
                if (cfg_.kv_resident > 0) RAD_TRY(ppc_agree_any("plan.kv_streams", &cfg_.kv_streams));
                /* No prefix-cache entry holding a streamed group can be demoted (its mirror is its only
                 * cold copy), so the host tier would be pinned and never used: turned off before
                 * the tables and the checkpoint store are sized. */
                if (const int64_t off = kvstream_prefix_host_off(cfg_)) {
                    RAD_INFO("a streamed KV group has no host cache: --prefix-cache-mib %lld is off, "
                             "since no entry holding the group could be demoted",
                             (long long)off);
                }
                f.kv_ceiling = probe.ceiling(ctx);
                f.kv_fixed   = probe.fixed_bytes();
                /* One --max-model-len sequence's pool, as the inverse of the real plan: its
                 * recurrent and conv slots stay allocated with one request active, which a
                 * separate one-sequence plan would leave out. */
                const int64_t MiB = 1ll << 20;
                /* A generator's one request holds every branch at once, each up to the whole
                 * length (guided speech holds two pieces for the whole piece, so nothing in flight
                 * waits for KV). Cap at max_seqs * ctx (what f.kv_ceiling covers) so max-num-seqs 1
                 * does not ask pool_mib_for_tokens for 2 * ctx inside a 1 * ctx ceiling and drop
                 * kv_one to 0. */
                int64_t one =
                    r->program.is_audio_generator() ? ctx * (r->program.audio_gen.branches == 1 ? 1 : 2)
                    : r->program.is_generator()     ? ctx * 2
                                                    : ctx;
                const int64_t cap_tok = (int64_t)cfg_.max_seqs * ctx;
                if (cap_tok > 0 && one > cap_tok) one = cap_tok;
                const int64_t cap_mib =
                    f.kv_ceiling > 0 ? (f.kv_ceiling + MiB - 1) / MiB : (f.capacity / MiB);
                const int64_t floor_tok = one > 0 ? one : std::max<int64_t>(cfg_.max_tok, 1);
                int64_t need = probe.pool_mib_for_tokens(floor_tok, cap_mib);
                if (need < 0 && floor_tok > 1) need = probe.pool_mib_for_tokens(1, cap_mib);
                if (need >= 0) f.kv_one = need * MiB;
                /* Even if pool_mib_for_tokens fails, vram_kv must still cover fixed per-sequence
                 * recurrent/conv state so configure_kv() never fails on fixed costs in fleet mode. */
                const int64_t fixed_up = ((f.kv_fixed + MiB - 1) / MiB) * MiB;
                if (f.kv_one < fixed_up) f.kv_one = fixed_up;
                kv_floor = std::max(kv_floor, f.kv_one);
            }
#if defined(_WIN32)
            if (threaded_ && (ck_probed != static_cast<int64_t>(facts.size() + 1) ||
                              probe.stream_cost().groups != 0)) return RAD_E_STATE;
            if (pass && (ck_probed != 1 || probe.stream_cost().groups != 0 ||
                         brl::brt::kv_streaming_possible(cfg_))) return RAD_E_STATE;
            if (pass && card_attempt_->allow_qwen_prefix) {
                const bool expect_window = !brl::brt::detail::card_mtp_prefix(cfg_);
                if (snapshot != expect_window || drafter_snapshot_planned != expect_window || ck_slot <= 0 ||
                    ctx != brl::brt::CardPrefix::context || cfg_.prefix_cache_mib != kCardPrefixMiB ||
                    probe.plans().size() != r->program.kv_groups.size()) return RAD_E_STATE;
                pass->prefix = brl::brt::CardPrefix::read(probe);
                if (!pass->prefix || !card_prefix_sizes(probe, *pass->prefix)) return RAD_E_STATE;
            }
#endif
            /* The step batch's device staging, reserved by the scheduler after this split: block
             * tables for max_seqs sequences at max_ctx, media staging for max_tok encoder rows.
             * State-index widths come from the probe, as the scheduler takes them from the
             * configured manager. */
            KVGeom kg = KVGeom::of(r->program.kv_groups);
            for (size_t i = 0; i < kg.g.size(); ++i) {
                const int64_t w = probe.state_index_width((int32_t)i);
                if (w > 0) kg.g[i].sidx_width = w;
            }
            int64_t step_host = 0;
            BatchBuilder::DeviceRegions* regions = nullptr;
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
            BatchBuilder::DeviceRegions requests{};
            if (threaded_) regions = &requests;
#endif
            f.staging = r->program.is_generator()       ? gen::Driver::device_bytes(r->program)
                      : r->program.is_audio_generator() ? gen::AudioDriver::device_bytes(r->program)
                      : r->program.is_video_generator() ? gen::VideoDriver::device_bytes(r->program)
                      : r->program.is_image_filter() ? gen::FilterDriver::device_bytes(r->program)
                      : r->program.is_shape_generator() ? gen::ShapeDriver::device_bytes(r->program)
                      : r->program.is_restoration()    ? gen::RestorationDriver::device_bytes(r->program, rad_tools_encode_geom(plugins_))
                                                        : BatchBuilder::device_layout(r->program, cfg_, kg, &step_host, regions);
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
            if (threaded_) {
                const auto room = brl::brt::thread_budget::batch_room(requests, f.staging);
                if (!room) return RAD_E_INVAL;
                // The shared builder uses the same geometry on every card.
                // Keep the largest per-layout room, even if raw sizes tie.
                threaded_batch_room = std::max(threaded_batch_room, *room);
            }
#endif
            if (f.staging < 0) return RAD_E_INVAL;
            /* Under one process per card every process pins a host slab of the generator's staging
             * size: the leader's driver its own, a follower the replica's (core/gen/replica.h). */
            if (ppc_ && r->program.is_pass_driven()) step_host = std::max(step_host, f.staging);
#if defined(_WIN32)
            if ((pass || threaded_) && (step_host <= 0 || !f.staging || f.prefetch < 0)) return RAD_E_INVAL;
#endif
            late_step_bytes_ = std::max(late_step_bytes_, f.staging);
            late_step_host_bytes_ = std::max(late_step_host_bytes_, step_host);
            int64_t lazy = r->program.scratch_regions > 1 ? f.queue_bytes : 0;
            /* The KV tiers' copy staging, allocated by TierExec::configure at bringup, before the
             * budget is checked against the card (Brilliance, issue #4: it was built on the first
             * copy out, and counted in `lazy`, kept free for later). The cached groups are
             * settled later, so every paged group is counted (an upper bound), each with the
             * blocks an entry at the lcm of their block sizes holds (PrefixCache::entry_groups). */
#if defined(_WIN32)
            if (pass && pass->prefix) {
                if (!brl::brt::detail::extra_add(f.staging, pass->prefix->device_limit()))
                    return RAD_E_INVAL;
            } else
#endif
            if (cfg_.prefix_cache_mib > 0) {
                int64_t entry = 0, bs = 0;
                int ng = 0;
                for (size_t g = 0; g < r->program.kv_groups.size(); ++g) {
                    const KVGroupPlan* p = probe.plan((int32_t)g);
                    if (!p || !p->paged() || p->bytes_per_block <= 0 || p->block_size <= 0) continue;
                    bs = bs > 0 ? std::lcm<int64_t>(bs, p->block_size) : p->block_size;
                }
                for (size_t g = 0; g < r->program.kv_groups.size() && bs > 0; ++g) {
                    const KVGroupPlan* p = probe.plan((int32_t)g);
                    if (!p || !p->paged() || p->bytes_per_block <= 0 || p->block_size <= 0) continue;
                    entry += p->bytes_per_block * (bs / p->block_size);
                    ng += (int)(bs / p->block_size);
                }
                const int64_t tier = TierExec::device_bytes(
                    entry, ng, TierExec::sizes(entry, ctx, bs, cfg_.handoff_pool_mib > 0));
                f.staging += tier;
                if (!cfg_.prefill_model.empty() && cfg_.handoff_p2p_mib > 0) {
                    f.staging += cfg_.handoff_p2p_mib << 20;
                    if (cfg_.handoff_p2p_mib >= 16 && probe.checkpoint_bytes() > 0) {
                        const int64_t sb = probe.checkpoint_bytes();
                        const int64_t nsnap = std::min<int64_t>(4, std::max<int64_t>(2, (128LL << 20) / sb));
                        f.staging += nsnap * sb;
                    }
                }
            }
            late_lazy_bytes_ = std::max(late_lazy_bytes_, lazy);
            if (ppc_ && cfg_.prefix_cache_mib > 0) tier = PpcTier(probe);
            facts.push_back(f);
        }
#if defined(_WIN32)
        /* BRT W2 T3: each rank's own card as the budget read it above (no new reading), kept before
         * ppc_job_facts below makes facts[0] the job's fold (the least card's capacity, unified only
         * where every card is). The integrated flag from start()'s identify_devices (dev_ids_), or
         * unified memory; the card's dedicated VRAM; what other processes held, where known. */
        auto record_budget = [&](brl::brt::CardReading& c, size_t ri) {
            const int device = ranks_[ri]->device;
            for (const DevId& id : dev_ids_)
                if (id.device == device && id.bdf == c.bdf) {
                    c.integrated_known = true;
                    c.integrated = id.integrated;
                }
            brl::brt::record_card_budget(c, facts[ri].capacity, facts[ri].unified);
            if (ri < vram_others_read_.size() && vram_others_read_[ri].known) {
                c.others_known = true;
                c.others = vram_holders_total(vram_others_read_[ri], facts[ri].capacity);
            }
        };
        if (pass) {
            record_budget(pass->card, 0);
            if (!pass->card.integrated_known || pass->card.integrated ||
                facts[0].host_reserve || facts[0].host_pinned) return RAD_E_DEVICE;
        }
        if (plan_cap_) {
            for (size_t ri = 0; ri < plan_cap_->cards.size() && ri < ranks_.size() && ri < facts.size(); ++ri)
                record_budget(plan_cap_->cards[ri], ri);
            plan_cap_->cards_read = plan_cap_->cards.size() == ranks_.size();
        }
#endif
        /* Brilliance, PPC-1 (ppc4-engine): this process measured its own card; the scalars every
         * rank contributes to are agreed (audit WP2-WP4), and its facts join the job's at the split. */
        if (ppc_) {
            RAD_TRY(ppc_agree_max("plan.kv_floor", &kv_floor));
            RAD_TRY(ppc_agree_max("plan.ngram", &ngram_bytes));
            RAD_TRY(ppc_agree_any("plan.ngram_device", &ngram_device));
            RAD_TRY(ppc_agree_any("plan.ngram_host", &ngram_host));
            RAD_TRY(ppc_agree_max("plan.late_step", &late_step_bytes_));
            RAD_TRY(ppc_agree_max("plan.late_lazy", &late_lazy_bytes_));
            /* One process's pins: its own shard of a checkpoint slot and its own arenas. */
            if (cfg_.prefix_cache_mib > 0) {
                RAD_TRY(ppc_tier_layout(&tier));
                if (tier.layout.slot_bytes > 0)
                    prefix_tier_pins_ = (cfg_.prefix_cache_mib << 20) / tier.layout.slot_bytes *
                                        tier.own_bytes(cfg_.ppc_rank);
            }
        }
        /* The pinned host pool is the experts' other home, less the file tier's staging, which
         * Planner::plan takes first. A host-placed embedding has its own room
         * (Config::embedding_host_mib). With --weights-disk-tier on, routed experts past VRAM and
         * the host pool stream from the container a layer at a time, so VRAM needs at most the
         * file stager's two layer buffers (file_stage_vram), not every spilling expert. */
        for (size_t i = 0; i < facts.size(); ++i) {
            int64_t room = cfg_.host_pool_mib * ((int64_t)1 << 20);
            if (cfg_.weights_disk_tier)
                room -= file_stage_reserve(wfs[i].layer_unit_max, wfs[i].routed);
            const int64_t eff_room = std::max<int64_t>(room, 0);
            facts[i].expert_floor = cfg_.weights_disk_tier
                                        ? expert_vram_floor_disk(wfs[i], eff_room)
                                        : expert_vram_floor(wfs[i], eff_room);
        }
#if defined(_WIN32)
        pending_pins = pending_kv_pins(ck_slot, std::max<int64_t>(0, cfg_.checkpoint_slots));
        if (pending_pins < 0) {
            // An explicit in-memory store can overflow before configure_kv gets to report it.
            if (cfg_.prefix_cache && cfg_.checkpoint_dir.empty() && ck_slot > 0 &&
                cfg_.checkpoint_slots > INT64_MAX / ck_slot)
                return refuse_pinned_checkpoints(cfg_.checkpoint_slots, ck_slot, ck_kind,
                                                 false, "no host has");
            RAD_ERR("Windows host pin budget overflow while planning KV and checkpoint storage");
            return RAD_E_INVAL;
        }
        if ((cfg_.plan_only || ppc::one_check.room.load() >= 0) && !ppc_ && cfg_.tp > 1) {
            /* For process-per-card: auto (ppc/choose.h): the snapshots as many as they would be with
             * room for them, which size_checkpoint_store lowers in a process that is short of it. */
            int64_t slots = cfg_.checkpoint_slots;
            ChunkGeometry geo;
            if (slots < 0 && chunk_geometry_resolve(ranks_[0]->program, cfg_, &geo) >= 0) {
                const int64_t total = meminfo_bytes("MemTotal");
                slots = checkpoint_slots_auto(*make_checkpoint_policy(cfg_.checkpoint_policy, geo.checkpoint_interval),
                                              cfg_.max_seqs, cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train,
                                              geo.checkpoint_interval, ck_slot, std::max<int64_t>(total, 0) / 8,
                                              INT64_MAX).slots;
            }
            plan_fig_.kv_pins = slots < 0 ? -1 : pending_kv_pins(ck_slot, slots);
        }
#endif
        /* Capped well below overflow, so the sums it joins stay defined: a store that large is
         * refused by name in configure_kv. Under --checkpoint-slots auto the store is sized in
         * configure_kv from the memory the tables leave, and the tables leave room for the fewest
         * slots auto resolves to. */
        const int64_t ck_n =
            cfg_.checkpoint_slots < 0 ? kCheckpointSlotsFloor : cfg_.checkpoint_slots;
        const int64_t ck_cap = INT64_MAX / 8;
        const int64_t ck_store =
            !cfg_.prefix_cache || ck_slot <= 0 || ck_n == 0 ? 0
            : !cfg_.checkpoint_dir.empty()
                ? std::min(CheckpointStore::staging_bytes_for(ck_slot, (int)cfg_.checkpoint_staging_slots), ck_cap)
            : ck_n > ck_cap / ck_slot ? ck_cap : ck_slot * ck_n;
        /* A prefill end's handoff pool is pinned in configure_kv too: its blocks, and a snapshot
         * for each parcel it may have out (docs/DISAGG.md). */
        const int64_t handoff_host =
            cfg_.handoff_pool_mib > 0 && cfg_.prefix_cache && cfg_.prefix_cache_mib > 0
                ? (cfg_.handoff_pool_mib << 20) +
                      ParcelPool::parcels_for(cfg_.max_seqs) * std::min(ck_slot, ck_cap / 4096)
                : 0;
#if defined(_WIN32)
#if defined(BRL_BRT_THREADED)
        if (threaded_) {
            const auto cost = brl::brt::thread_budget::store(ck_slot, cfg_.checkpoint_slots,
                cfg_.prefix_cache, meminfo_bytes("MemTotal"), kCheckpointSlotsFloor);
            if (!cost || ck_store == ck_cap || handoff_host ||
                !brl::brt::card_bytes_fit({cost->limit, host_arenas, late_step_host_bytes_}))
                return RAD_E_INVAL;
            threaded_->store = *cost;
        }
#endif
        const auto* prefix = pass && pass->prefix ? &*pass->prefix : nullptr;
        const int64_t arena_pins = prefix ? brl::brt::host_arena_pin_bytes(host_arenas) : host_arenas;
        if (pass && (ck_store == ck_cap || !card_pool_sizes(cfg_) ||
                     (prefix && (cfg_.prefix_cache_mib != kCardPrefixMiB || ck_n != 32 || !ck_store)) ||
                     !brl::brt::card_bytes_fit({ck_store, arena_pins, handoff_host, late_step_host_bytes_,
                                                kld_logits_pin_bytes(cfg_.kld(), cfg_.max_tok, meta_.n_vocab),
                                                cfg_.prefix_cache_mib * kMiB,
                                                prefix ? prefix->live().index : 0})))
            return RAD_E_INVAL;
#endif
        int64_t host_late = ck_store + host_arenas + handoff_host + late_step_host_bytes_ +
                            kld_logits_pin_bytes(cfg_.kld(), cfg_.max_tok, meta_.n_vocab);
#if defined(_WIN32)
        if (pass) {
            pass->probed = ck_probed;
            pass->slot = ck_slot;
            pass->store = ck_store;
            pass->raw_arenas = host_arenas;
            pass->host_late = host_late;
            pass->staging = late_step_host_bytes_;
            pass->step_device = late_step_bytes_;
            pass->handoff = handoff_host;
            pass->kl = kld_logits_pin_bytes(cfg_.kld(), cfg_.max_tok, meta_.n_vocab);
            if (prefix) {
                // Record the unmodified W2 inputs above. The downstream table
                // and fit checks add the configured cap separately.
                host_late += (arena_pins - host_arenas) + prefix->live().index;
                card_attempt_->prefix = {host_late + brl::brt::CardPrefix::cap,
                                         prefix->pageable(), prefix->device_limit()};
            }
        }
        /* BRT W2 T3: the pins made after the tables that the host admission does not charge (it
         * charges the pools, the towers and the batch staging), as bring-up sized them just above
         * (the cards were kept before the PPC fold). One checkpoint slot is never the store: the
         * store bring-up sized is recorded, and whether configure_kv pins that same store -- none,
         * or a count given on the command line outside a PPC job. Under --checkpoint-slots auto
         * the count is resolved later from the host's memory, and a PPC job takes the least count
         * any rank resolved, so the figure is not the store then (nor the overflow cap, which
         * configure_kv refuses by name). */
        if (plan_cap_) {
            plan_cap_->pins_read = true;
            plan_cap_->checkpoint_slot = ck_slot;
            plan_cap_->checkpoint_store = ck_store;
            plan_cap_->checkpoint_store_fixed =
                ck_store == 0 || (cfg_.checkpoint_slots >= 0 && !ppc_ && ck_store < ck_cap);
            /* BRT W2 (arena14 H1): the arenas as Arena::init pins them, each rank's mark rounded up
             * to RAD_ALIGN_UNIT, and the lump moved by the same bytes, so the late pins less the
             * arenas stay as sized above. host_late keeps the raw sum. A mark not read, negative or
             * past int64 leaves the pins not read, never a 0. */
            brl::brt::capture_activation_pins(*plan_cap_, arena_marks, (int64_t)ranks_.size(), host_arenas,
                                              host_late - late_step_host_bytes_);
            /* BRT W2 G1: the typed facts the store above was sized from, for
             * checkpoint_reservation_bound only (no new reading; the report does not read them). */
            plan_cap_->checkpoint_facts_read = true;
            plan_cap_->checkpoint_slots_given = cfg_.checkpoint_slots;
            plan_cap_->checkpoint_on_disk = !cfg_.checkpoint_dir.empty();
            plan_cap_->prefix_cache = cfg_.prefix_cache;
            plan_cap_->ppc_job = ppc_ != nullptr;
            plan_cap_->ranks = (int64_t)ranks_.size();
            plan_cap_->checkpoint_probed = ck_probed;
            plan_cap_->handoff_pins = handoff_host;
            plan_cap_->kl_pins = kld_logits_pin_bytes(cfg_.kld(), cfg_.max_tok, meta_.n_vocab);
            /* BRT W2 (arena14 C1): configure_kv pins the KV-stream host mirror later, sized with
             * the settings after the fit, and nothing above sizes it. Only whether KV streaming is
             * possible is recorded (--kv-resident still on after declare(), or a probe above that
             * streamed), never a size: the report lists the mirror unknown, not a 0. */
            plan_cap_->kv_stream_possible = brl::brt::kv_streaming_possible(cfg_);
            /* Only BatchBuilder reports step_host. Driver device_bytes omits the host outputs. */
            brl::brt::capture_generator_staging(*plan_cap_, ranks_);
        }
#endif
        /* The direction table was allocated in declare(); it is not part of the program, and
         * claiming its bytes back keeps a deployment that offers a vector planning against the
         * same card as one that does not (VramFacts::held_out). */
        const int64_t cvec_bytes = control_vector_device_bytes(cvec_);
        for (VramFacts& f : facts) f.held_out = cvec_bytes;
        /* In a fleet of several models the fleet grants this engine its part of each card
         * (fleet/broker.h); everything after splits the grant as it would the card. The free
         * reading is taken again after the grant, since making room changed it. */
        /* Brilliance: KL mode keeps a default embedding on the card (kld_keeps_embedding_on_card),
         * decided before the fleet's VRAM ask, which leaves a host-placed table out of the card. */
        if (cfg_.embedding_placement == TablePlacement::Ram &&
            kld_keeps_embedding_on_card(cfg_.kld(), cfg_.embedding_placement_given)) {
            cfg_.embedding_placement = TablePlacement::Vram;
            emb_on_card_why_ = fmt("KL mode: its pinned logits buffer (%s) takes the host room the "
                                   "table would, and the load's staging needs the rest",
                                   humanb(kld_logits_pin_bytes(true, cfg_.max_tok,
                                                               meta_.n_vocab)).c_str());
        }
        /* Brilliance, PPC-1: only the leader's process has the fleet. Every rank gives what it pins and
         * takes, the leader asks for all of them, and its answer is every rank's. */
        in_fleet_ = broker_ != nullptr;
        RAD_TRY(ppc_agree_any("fleet.broker", &in_fleet_));
        if (in_fleet_) {
            /* The tables in host memory and what startup pins beside them are settled before the
             * ask, which leaves those tables out: a load counts on this room while it waits for its
             * VRAM, perhaps for minutes, and a table moved to the card after the grant would come
             * out of the cache's floor. An embedding left to its default goes to the card when the
             * host cannot hold it; a placement asked for is refused. */
            const int64_t late = prefix_tier_pins() + host_late;
            const TablePlacement emb_first = cfg_.embedding_placement;
            /* The towers pin what this process does not hold yet, which depends on whether the
             * embedding takes their lookup tables. */
            int64_t tw_pin[2] = { 0, 0 };
            if (cfg_.tower_placement == TablePlacement::Ram) {
                RAD_TRY(tower_need(wfs, TablePlacement::Vram, &tw_pin[0]));
                RAD_TRY(tower_need(wfs, TablePlacement::Ram, &tw_pin[1]));
            }
            int64_t pins[2] = { host_late + tw_pin[0], host_late + tw_pin[1] };
            for (size_t i = 0; i < wfs.size(); ++i) pins[1] += emb_bytes[i];
            RAD_TRY(ppc_agree_sum("fleet.pins", &pins[0]));
            RAD_TRY(ppc_agree_sum("fleet.pins_emb", &pins[1]));
            /* The prefix cache's host tier is the model's, not a rank's. */
            auto pin_for = [&](bool emb) { return late - host_late + pins[emb ? 1 : 0]; };
            const bool emb_wanted = emb_first == TablePlacement::Ram;
            /* What each rank asks its card for, and what its tables in host memory take off that, with
             * the embedding on the card or beside them. A job's ranks give theirs here: `facts` is this
             * process's own until ppc_job_facts below. */
            // Each PPC process can probe only its own program. Include both possible
            // embedding placements in the ask if the broker may still move it to VRAM.
            struct RankAsk {
                VramFacts facts;
                int64_t off_card[2];
                int64_t spill_floor;
                int64_t floor[2] = {-1, -1};
            };
            const bool probe_floor = !ngram_bytes &&
                (cfg_.placement == "auto" || cfg_.placement == "layer_offload");
            std::string floor_why;
            auto placement_floor = [&](size_t i, bool ram) -> int64_t {
                Config floor_cfg = cfg_;
                floor_cfg.embedding_resolved = ram ? TablePlacement::Ram : TablePlacement::Vram;
                floor_cfg.embedding_host_mib = ram ? align_up(emb_bytes[i], kMiB) / kMiB : 0;
                floor_cfg.tower_resolved = cfg_.tower_placement;
                PlannerInput pin{};
                pin.program    = &ranks_[i]->program;
                pin.config     = &floor_cfg;
                pin.rank       = ranks_[i]->index;
                pin.world_size = cfg_.tp;
                pin.container  = file_ != nullptr;
                pin.file_relayout = file_ != nullptr;
                pin.host_backend = device_is_host();
                pin.quiet      = true;
                Planner fp(pin);
                int64_t fl = 0;
                return fp.placement_vram_floor(floor_cfg, &fl, &floor_why) < 0 ? -1 : fl;
            };
            std::vector<RankAsk> rows;
            for (size_t i = 0; i < facts.size(); ++i) {
                RankAsk a{ facts[i], { 0, emb_bytes[i] }, wfs[i].spill_floor };
                if (probe_floor && !wfs[i].routed) {
                    a.floor[emb_wanted ? 1 : 0] = placement_floor(i, emb_wanted);
                    if (emb_wanted && !cfg_.embedding_placement_given)
                        a.floor[0] = placement_floor(i, false);
                }
                if (cfg_.tower_placement == TablePlacement::Ram ||
                    cfg_.tower_placement == TablePlacement::Disk) {
                    a.off_card[0] += tower_pin_bytes(wfs[i], TablePlacement::Vram);
                    a.off_card[1] += tower_pin_bytes(wfs[i], TablePlacement::Ram);
                }
                rows.push_back(a);
            }
            if (ppc_) {
                const RankAsk mine = rows[0];
                rows.assign((size_t)cfg_.tp, mine);
                RAD_TRY(ppc_->agree_all("fleet.asks", &mine, (int64_t)sizeof mine, rows.data()));
            }
            /* The embedding moved to the card; the claim; the cache's reserve; the host margin. */
            int64_t word[4] = { 0, 0, 0, 0 };
            if (!broker_) {
                RAD_TRY(ppc_fleet_word(word, 4));
                fleet_margin_ = word[3];
                if (word[0]) {
                    cfg_.embedding_placement = TablePlacement::Vram;
                    emb_on_card_why_ = "the host cannot pin it beside what the fleet holds";
                }
            } else {
            if (!broker_->host_room(pin_for(emb_wanted))) {
                if (emb_wanted && !cfg_.embedding_placement_given && broker_->host_room(pin_for(false))) {
                    word[0] = 1;
                    cfg_.embedding_placement = TablePlacement::Vram;
                    emb_on_card_why_ = "the host cannot pin it beside what the fleet holds";
                } else if (emb_wanted || cfg_.tower_placement == TablePlacement::Ram) {
                    RAD_ERR("model %s: the tables placed in host memory cannot be pinned beside what "
                            "the fleet holds", cfg_.served_model_name.c_str());
                    return RAD_E_NOMEM;
                }
            }
            VramAsk ask;
            ask.cards = rank_devices();
            /* The tables that will sit in host memory (resolve_table_placement, after the grant)
             * are no part of what the card must hold. Asked for, a model whose encoder towers are
             * pinned could not load beside anything, its claim being larger than the card. */
            std::vector<VramFacts> on_card;
            const bool emb_ram = cfg_.embedding_placement == TablePlacement::Ram;
            for (const RankAsk& a : rows) {
                on_card.push_back(a.facts);
                on_card.back().statics -= a.off_card[emb_ram ? 1 : 0];
            }
            vram_budget_need(on_card, &ask.need, &ask.want);
            // Only reduce the dense-model claim when every rank proved its floor.
            bool floor_eligible = probe_floor, floor_ok = true;
            int64_t statics_max = 0, floor_max = 0;
            for (size_t i = 0; i < rows.size(); ++i) {
                const int64_t fl = rows[i].floor[emb_ram ? 1 : 0];
                if (on_card[i].experts > 0) floor_eligible = false;
                if (fl < 0) floor_ok = false;
                floor_max = std::max(floor_max, fl);
                statics_max = std::max(statics_max, on_card[i].statics);
            }
            if (floor_eligible && floor_ok) {
                /* A floor at or above the static bytes (all_vram fits) leaves the ask unchanged;
                 * the clamp keeps whole-MiB ceilings from nudging models that did not spill. */
                floor_max = std::min(floor_max, statics_max);
                if (floor_max < statics_max) {
                    ask.need = ask.need - statics_max + floor_max;
                    RAD_INFO("model %s: fleet ask uses placement floor %s per card in place of "
                             "static weights %s (placement offloads the difference)",
                             cfg_.served_model_name.c_str(), humanb(floor_max).c_str(),
                             humanb(statics_max).c_str());
                }
            } else if (floor_eligible && !floor_ok) {
                RAD_WARN("model %s: placement floor probe failed (%s); fleet asks full static "
                         "weights", cfg_.served_model_name.c_str(),
                         floor_why.empty() ? "unknown" : floor_why.c_str());
            }
            for (const VramFacts& f : on_card) {
                ask.kv_fixed = std::max(ask.kv_fixed, f.kv_fixed);
                ask.kv_ceiling = std::max(ask.kv_ceiling, f.kv_ceiling);
                ask.kv_one = std::max(ask.kv_one, f.kv_one);
                ask.experts = std::max(ask.experts, f.experts);
                ask.expert_floor = std::max(ask.expert_floor, f.expert_floor);
            }
            /* Any KV-less program -- a video or image generator in the joint layout, which is what
             * sets it today -- under an explicit --placement layer_offload has no weights that must
             * be resident: the planner streams the tail of the layers the grant does not hold
             * (assign_layer_offload). Its ask is not a hard floor -- spill_floor is the on-card
             * minimum that still has to fit (model-level weights + staging ring), and the fleet may
             * cap the claim to the card's usable VRAM (fleet.cpp). An LLM (kv_one > 0) or a model
             * with experts never sets it. */
            if (cfg_.placement == "layer_offload") {
                for (size_t i = 0; i < on_card.size(); ++i) {
                    if (on_card[i].kv_one > 0 || on_card[i].kv_ceiling > 0 || on_card[i].experts > 0)
                        continue;
                    int64_t rneed = 0, rwant = 0;
                    const std::vector<VramFacts> one = { on_card[i] };
                    vram_budget_need(one, &rneed, &rwant);
                    const int64_t wf_floor = std::min(rows[i].spill_floor, on_card[i].statics);
                    const int64_t rspill = rneed - on_card[i].statics + wf_floor;
                    ask.spill_floor = std::max(ask.spill_floor, rspill);
                }
            }
            ask.max_tokens = (int64_t)cfg_.max_seqs * ctx;
            int64_t grant = 0;
            std::string why;
            bool vram_shortfall = false;
            if (const int st = broker_->grant(ask, &grant, &why, &vram_shortfall); st < 0) {
                RAD_ERR("model %s: the fleet has no room for it: %s", cfg_.served_model_name.c_str(),
                        why.c_str());
                return {st, vram_shortfall};
            }
            /* All that was counted on still has to be there. */
            if (!broker_->host_pools_room()) {
                RAD_ERR("model %s: the host memory it counted on cannot be pinned beside what the "
                        "fleet holds", cfg_.served_model_name.c_str());
                return RAD_E_NOMEM;
            }
            word[1] = grant;
            decide("vram claim", humanb(grant),
                   fmt("granted by the fleet: needs %s, could use %s", humanb(ask.need).c_str(),
                       humanb(ask.want).c_str()));
            /* Flex: the cache reserves address space for the most it may grow to and backs only
             * the claim's share now (docs/MULTIMODEL.md §6). Not for a cache that lends its idle
             * blocks to an expert slab, which already moves its own backing. */
            bool lends_any = false;
            for (const VramFacts& f : on_card) lends_any = lends_any || (f.lends && f.experts > 0);
            /* Not under one process per card, whose cards have no elastic memory (Engine::park). */
            const int64_t fmax = ppc_ ? 0 : broker_->flex_kv_max_tokens();
            if (fmax != 0 && !lends_any && VMem::supported() && ask.max_tokens > 0 &&
                ask.kv_ceiling > ask.kv_fixed) {
                const int64_t t = fmax < 0 ? ask.max_tokens : std::min(fmax, ask.max_tokens);
                word[2] = ask.kv_fixed +
                          (int64_t)((double)(ask.kv_ceiling - ask.kv_fixed) * (double)t /
                                    (double)ask.max_tokens) +
                          ((int64_t)64 << 20);
                decide("kv flex", humanb(word[2]),
                       fmt("the cache may grow to %lld tokens into memory no model holds",
                           (long long)t));
            }
            word[3] = broker_->host_margin();
            RAD_TRY(ppc_fleet_word(word, 4));
            }
            cfg_.vram_claim = word[1];
            if (word[2]) cfg_.kv_reserve = word[2];
            for (size_t i = 0; i < facts.size(); ++i) {
                RadDeviceProps props{};
                if (rad_dev_props(ranks_[i]->device, &props) >= 0)
                    facts[i].free = std::max<int64_t>(
                        props.vram_free - (i < vram_hidden_.size() ? vram_hidden_[i] : 0), 0);
            }
        }
        /* Brilliance: KL mode's pinned logits buffer is a late pin too (kld_logits_pin_bytes). */
        std::vector<VramFacts> table_facts = facts;
        RAD_TRY(ppc_job_facts(&table_facts, nullptr));
        const auto tables = resolve_table_placement(table_facts, emb_bytes, wfs, kv_floor, ngram_bytes,
                                                    ngram_device, ngram_host, host_late);
        if (tables.code < 0) return tables;
#if defined(_WIN32)
        if (pass && (!card_pool_sizes(cfg_) || cfg_.ngram_resolved == TablePlacement::Ram ||
                     (cfg_.tower_resolved == TablePlacement::Ram && card_attempt_->tower_discount)))
            return RAD_E_UNSUPPORTED;
#endif
        /* --draft-expert-placement host: the drafter's experts are pinned in the host pool before
         * the strategy runs, so they leave the elastic plane the card must hold and the pool must
         * have room for them on top of the trunk's spill. The pool grows here, before the split,
         * so a drafter fits beside a trunk that already fills the card. */
        if (cfg_.draft_expert_placement == "host") {
            const int64_t MiB = (int64_t)1 << 20;
            int64_t draft_max = 0;
            for (const WeightFootprint& wf : wfs) draft_max = std::max(draft_max, wf.draft_experts);
            if (draft_max == 0 && cfg_.draft_expert_placement_given) {
                RAD_ERR("--draft-expert-placement host: this model declares no draft head with "
                        "routed experts");
                return RAD_E_INVAL;
            }
            if (draft_max > 0) {
                /* The pool grows by the drafter's bytes, and each rank's floor is recomputed
                 * against that room with the drafter out of the plane the card places. */
#if defined(_WIN32)
                if (pass && !brl::brt::card_bytes_fit({cfg_.host_pool_total_mib() * MiB, draft_max, MiB - 1,
                                                       host_late, cfg_.prefix_cache_mib * MiB, tower_pin_}))
                    return RAD_E_INVAL;
#endif
                const int64_t add = align_up(draft_max, MiB) / MiB;
                cfg_.host_pool_mib += add;
                for (size_t i = 0; i < facts.size(); ++i) {
                    int64_t room = cfg_.host_pool_mib * MiB;
                    if (cfg_.weights_disk_tier)
                        room -= file_stage_reserve(wfs[i].layer_unit_max, wfs[i].routed);
                    const int64_t eff_room =
                        std::max<int64_t>(room - align_up(wfs[i].draft_experts, MiB), 0);
                    facts[i].expert_floor =
                        cfg_.weights_disk_tier
                            ? expert_vram_floor_draft_hosted_disk(wfs[i], eff_room)
                            : expert_vram_floor_draft_hosted(wfs[i], eff_room);
                    facts[i].experts = std::max<int64_t>(wfs[i].experts - wfs[i].draft_experts, 0);
                }
                RAD_INFO("placement: --draft-expert-placement host pins %s of drafter experts a "
                         "rank in the host pool; --host-pool-mib grows by %lld to hold them, and "
                         "the card places only the trunk's experts",
                         humanb(draft_max).c_str(), (long long)add);
            }
        } else if (cfg_.draft_expert_placement == "vram") {
            int64_t draft_max = 0;
            for (const WeightFootprint& wf : wfs) draft_max = std::max(draft_max, wf.draft_experts);
            if (draft_max == 0 && cfg_.draft_expert_placement_given) {
                RAD_ERR("--draft-expert-placement vram: this model declares no draft head with "
                        "routed experts");
                return RAD_E_INVAL;
            }
            if (draft_max > 0) {
                for (size_t i = 0; i < facts.size(); ++i)
                    facts[i].expert_floor = std::max(facts[i].expert_floor,
                                                     wfs[i].draft_experts + wfs[i].expert_spare);
                RAD_INFO("placement: --draft-expert-placement vram reserves at least %s of VRAM a "
                         "rank so all drafter experts stay permanently resident on the card",
                         humanb(draft_max).c_str());
            }
        }
        /* The n-gram table was counted off the card; on it, every rank holds the whole table. */
        if (cfg_.ngram_resolved == TablePlacement::Vram)
            for (VramFacts& f : facts) f.statics += ngram_bytes;
        if (cfg_.embedding_resolved == TablePlacement::Ram)
            for (size_t i = 0; i < facts.size(); ++i) facts[i].statics -= emb_bytes[i];
        if (cfg_.tower_resolved == TablePlacement::Ram || cfg_.tower_resolved == TablePlacement::Disk)
            for (size_t i = 0; i < facts.size(); ++i)
                facts[i].statics -= tower_pin_bytes(wfs[i], cfg_.embedding_resolved);
#if defined(_WIN32)
        if (cfg_.tower_resolved == TablePlacement::Ram && meta_.arch_id &&
            std::strcmp(meta_.arch_id, "museglimmer") == 0 && !device_is_host()) {
            for (auto& fact : facts)
                if (!brl::brt::detail::extra_add(fact.staging, vision_window_bytes))
                    return RAD_E_INVAL;
        }
#endif
        if (facts.size() == 1 && !broker_ && !ppc_ && !device_is_host() && !vram_others_read_.empty() &&
            !ranks_.front()->program.is_generator() && !ranks_.front()->program.is_audio_generator()) {
            const auto& program = ranks_.front()->program;
            auto size_cache = [&](const Config& trial, VramFacts& candidate) {
                KVManager probe;
                probe.set_drafter_window_snapshot(drafter_window_snap(program));
                if (declare_ring_windows(probe, program) < 0 ||
                    probe.plan_groups(program.kv_groups, trial) < 0) return false;
                candidate.kv_fixed = probe.fixed_bytes();
                candidate.kv_ceiling = probe.ceiling(trial.max_ctx);
                const int64_t need = probe.pool_mib_for_tokens(
                    trial.max_ctx, (candidate.kv_ceiling + kMiB - 1) / kMiB);
                if (need <= 0) return false;
                candidate.kv_one = need * kMiB;
                return true;
            };
            const std::string arch = meta_.arch_id ? meta_.arch_id : "";
            const bool disk_safe = file_ && (arch == "qwen4exp" || arch == "inkling2");
#if defined(_WIN32)
            if (pass && wfs.front().routed && (arch == "inkling2" || arch == "qwen4exp")) {
                auto& f = facts.front();
                const auto& w = wfs.front();
                const bool corrected = brl::brt::detail::card_resident_ceiling(cfg_, f, w.experts, w.expert_spare);
                // 16g has no RAM store or disk expert tier. Price slab rounding
                // and supplemental buffers before fitting the KV and mover ring.
                // The actual slabs replace this temporary hold at admission.
                if (arch == "qwen4exp" && cfg_.placement == "expert_tiered" &&
                    cfg_.gpu_memory_mib == 14336 && cfg_.host_pool_mib == 8960 &&
                    !cfg_.expert_ram_mib && !cfg_.weights_disk_tier && !cfg_.weights_file_relayout) {
                    card_room_hold = 32 * kMiB;
                    if (!brl::brt::detail::extra_add(f.staging, card_room_hold)) return RAD_E_INVAL;
                }
                RAD_INFO("W3 fit adjusted=%d payload=%lld spare=%lld floor=%lld ceiling=%lld hold=%lld",
                         int(corrected), (long long)w.experts, (long long)w.expert_spare,
                         (long long)f.expert_floor, (long long)f.experts, (long long)card_room_hold);
            }
            /* BRT W2 T3: what this one call changes, read around it (never from its notice). */
            brl::brt::FitReading fit_read;
            if (pass) ++card_observation::fits;
            fit_read.ran = true;
            fit_read.seqs_before = cfg_.max_seqs;
            fit_read.ctx_before = cfg_.max_ctx;
            fit_read.disk_before = cfg_.weights_disk_tier;
#endif
            bool fit_shortfall = false;
            const int fit = fit_busy_card(cfg_, facts.front(), wfs.front(),
                                          vram_holders_total(vram_others_read_.front(), facts.front().capacity),
                                          disk_safe, size_cache, &vram_fit_notice_, &try_fit_ram,
                                          &fit_shortfall);
#if defined(_WIN32)
            if (plan_cap_ || pass) {
                fit_read.seqs_after = cfg_.max_seqs;
                fit_read.ctx_after = cfg_.max_ctx;
                fit_read.disk_after = cfg_.weights_disk_tier;
                if (plan_cap_) plan_cap_->fit = fit_read;
                if (pass) card_fit = fit_read;
            }
#endif
            if (fit < 0) {
                RAD_ERR("%s", vram_fit_notice_.c_str());
                return {fit, fit_shortfall};
            }
#if defined(_WIN32)
            if (pass && !card_pool_sizes(cfg_)) return RAD_E_INVAL;
            if (pass && pass->probe != brl::brt::CardProbeShape(cfg_)) {
                RAD_ERR("W3 placement: the fit changed KV or batch geometry after sizing");
                return RAD_E_UNSUPPORTED;
            }
#endif
            if (!vram_fit_notice_.empty()) {
                std::string why;
#if defined(_WIN32)
                if (pass && !brl::brt::card_bytes_fit({cfg_.host_pool_total_mib() * kMiB, host_late,
                                                       cfg_.prefix_cache_mib * kMiB, tower_pin_}))
                    return RAD_E_INVAL;
#endif
                const int64_t later = host_late + prefix_tier_pins() + tower_pin_ + ngram_new_pins();
                int64_t load_margin = std::max(kHostRamFloor + hb::Policy{}.staging_reserve, host_headroom_bytes()) +
                                      ngram_new_locked();
#if defined(_WIN32)
                if (prefix && !brl::brt::detail::extra_add(load_margin, prefix->pageable())) return RAD_E_INVAL;
#endif
                if (!lockable_room(cfg_.host_pool_total_mib() * kMiB, later,
                                   load_margin, false, &why)) {
                    RAD_ERR("The smaller GPU layout still needs more system memory: %s. "
                            "Close memory-heavy programs and retry.", why.c_str());
                    return RAD_E_NOMEM;
                }
                cfg_.host_headroom_mib = std::max(kHostRamFloor / kMiB, cfg_.host_headroom_mib);
                if (!try_fit_ram) RAD_WARN("%s", vram_fit_notice_.c_str());
            }
        }
#if defined(_WIN32)
        if (pass && (!card_fit.ran || !card_pool_sizes(cfg_))) return RAD_E_STATE;
#endif
        /* PPC-1: every process resolves the split from the same facts: the job's fold, or in an uneven
         * world every rank's, which the re-splits below then read as one process does. `job` holds
         * then: `facts`, `wfs` and `rank_cfg_` are over the job's ranks to the end of this block. */
        RAD_TRY(ppc_job_facts(&facts, &wfs));
        const bool job = facts.size() != ranks_.size();
        const size_t own = job ? (size_t)cfg_.ppc_rank : 0;   /* ranks_[i] is rank own + i */
        VramBudget vb;
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
        // DS1214 has separate device tables, routes and rounded HIP allocations
        // beyond the ordinary split. Reserve two read windows of space while
        // choosing expert residency. Price the actual spans against the
        // original readings below, without spending the driver's headroom.
        if (threaded_ && threaded_->inputs) {
            auto sizing = facts;
            constexpr int64_t extra = 64 * kMiB;
            for (auto& f : sizing)
                if (!brl::brt::detail::extra_add(f.staging, extra)) return RAD_E_INVAL;
            RAD_INFO("threaded placement: keeping 64 MiB per rank for tables and allocation rounding");
            if (const int st = vram_budget_resolve(cfg_, sizing, &vb); st < 0) return {st, true};
        } else
#endif
        if (const int st = vram_budget_resolve(cfg_, facts, &vb); st < 0) return {st, true};
#if defined(_WIN32)
        if (card_room_hold) {
            if (!pass || facts.size() != 1 || facts.front().staging < card_room_hold ||
                vb.experts < facts.front().expert_floor || vb.kv < facts.front().kv_ceiling)
                return RAD_E_NOMEM;
            facts.front().staging -= card_room_hold;
        }
        if (card_attempt_ && card_attempt_->routed_weights_ceiling_mib) {
            const auto& requested = card_attempt_->requested;
            const auto limit = *card_attempt_->routed_weights_ceiling_mib;
            if (!pass || facts.size() != 1 || wfs.size() != 1 || !wfs.front().routed ||
                try_fit_ram || !vram_fit_notice_.empty() || !card_pool_sizes(cfg_) ||
                requested.max_ctx != cfg_.max_ctx || requested.max_seqs != cfg_.max_seqs ||
                requested.gpu_memory_mib != cfg_.gpu_memory_mib ||
                requested.host_pool_mib != cfg_.host_pool_mib ||
                requested.expert_ram_mib != cfg_.expert_ram_mib ||
                requested.placement != cfg_.placement || cfg_.deterministic ||
                !cfg_.weights_disk_tier || !cfg_.weights_file_relayout) return RAD_E_UNSUPPORTED;
            const auto split = brl::brt::detail::card_split(cfg_, facts.front(), vb, limit);
            if (!split) {
                RAD_ERR("W3 routed split refused: need a binding ceiling and an expert-funded ring "
                        "with full KV coverage");
                return RAD_E_UNSUPPORTED;
            }
            vb.report = fmt("W3 routed planning only: ceiling=%lld MiB weights=%lld->%lld MiB "
                            "ring=%lld->%lld bytes withheld=%lld bytes KV=%lld MiB grant=none",
                            (long long)limit, (long long)cfg_.vram_weights_mib,
                            (long long)split->weights_mib, (long long)vb.stage,
                            (long long)split->stage, (long long)split->withheld,
                            (long long)cfg_.vram_kv_mib);
            if (card_attempt_->sink.split_evidence) return RAD_E_STATE;
            card_attempt_->sink.split_evidence = brl::brt::CardPlacementSink::SplitEvidence{
                cfg_.vram_weights_mib, vb.stage, split->weights_mib, split->stage, split->withheld,
                cfg_.vram_kv_mib};
            cfg_.vram_weights_mib = split->weights_mib;
            vb.weights = split->weights;
            vb.experts = split->experts;
            vb.stage = split->stage;
            vb.unusable = split->withheld;
        }
#endif
        xflex_claimed_ = vb.experts;
        if (!vb.report.empty()) RAD_INFO("%s", vb.report.c_str());
        decide("vram split",
               fmt("weights %s (experts %s of it), KV cache %s, a card", humanb(vb.weights).c_str(),
                   humanb(vb.experts).c_str(), humanb(vb.kv).c_str()),
               vb.report);
        /* The staging region the budget took from the experts, placed above every planned buffer:
         * the arena top that smaller levels lend. */
        if (vb.stage > 0)
            for (auto& r : ranks_) {
                int64_t dev = 0;
                arena_plan_bytes(r->program, &dev, nullptr);
#if defined(_WIN32)
                if (pass && !brl::brt::card_bytes_fit({dev, RAD_ALIGN_UNIT - 1, vb.stage}))
                    return RAD_E_INVAL;
#endif
                r->program.arena_stage_off   = align_up(dev, RAD_ALIGN_UNIT);
                r->program.arena_stage_bytes = vb.stage;
                r->program.arena_bytes       = r->program.arena_stage_off + vb.stage;
            }

        /* ---- uneven worlds: each rank's own pools for the common token count ------------------
         *
         * The split above is the dearest rank's, applied to every card, and one block table serves
         * every rank (configure_kv caps each at the smallest paged token count). A rank whose cache
         * costs less per token (an attention-zero rank) would page only part of the common KV pool
         * while its extra experts sit in host memory. Such a rank gets a KV pool that pages exactly
         * the common token count, and the difference goes to its weights pool, up to all of its
         * weights resident. The token count, carve, loan and dearer ranks' pools are unchanged.
         *
         * Only expert_tiered re-splits: under `auto` a grown rank could pick all_vram while its
         * peers spill, and one strategy per world keeps the movers alike. A cache that does not
         * lend (--deterministic, or no virtual memory management) is still re-split, since its
         * unpaged bytes would otherwise be wasted. When all ranks cost the same, rank_cfg_ equals
         * cfg_. A qualifying rank that is not re-split is logged once with the reason. */
        rank_cfg_.assign(facts.size(), cfg_);
        kv_planned_tokens_ = 0;
        /* kMiB is shared in core/rad_internal.h. */
        /* Each card sized by its own memory (core/mem/vram_budget.cpp): on cards of different
         * capacity under an uneven --expert-split, the larger card's surplus is already in its own
         * weights pool, so it keeps more experts resident. The cache stays common. This subsume the
         * arena and named-headroom re-splits below (per_card used each card's own arena and
         * headroom), so those are skipped; the cheaper-rank KV re-split still layers on top, since
         * it only shrinks this rank's cache and frees more for its weights. */
        const bool per_card = !vb.per_card.empty();
        if (per_card) {
            for (size_t i = 0; i < facts.size() && i < vb.per_card.size(); ++i) {
                const RankBudget& rb = vb.per_card[i];
                rank_cfg_[i].vram_weights_mib = rb.weights_mib;
                rank_cfg_[i].vram_kv_mib      = rb.kv_mib;
                RAD_INFO("vram: %s %d sized by its own memory: weights %lld MiB (the common split "
                         "gave %lld), kv %lld MiB (common); %s of its experts resident%s",
                         job ? "the card of rank" : "card", job ? (int)i : ranks_[i]->device,
                         (long long)rb.weights_mib,
                         (long long)cfg_.vram_weights_mib, (long long)rb.kv_mib,
                         humanb(rb.experts).c_str(),
                         rb.expert_off > 0
                             ? fmt(", %s off the card", humanb(rb.expert_off).c_str()).c_str()
                             : ", all of them");
            }
        }
        int64_t kv_max = 0;
        for (const VramFacts& f : facts) kv_max = std::max(kv_max, f.kv_ceiling);
        std::vector<size_t> cheaper;
        for (size_t i = 0; i < facts.size(); ++i)
            if (facts[i].kv_ceiling < kv_max) cheaper.push_back(i);
        /* Why no cheaper rank is re-split, where the reason holds for the whole world. */
        std::string kept;
        std::vector<std::unique_ptr<KVManager>> probes(ranks_.size());
        int64_t T = -1;
        if (cheaper.empty()) {
            /* Every rank's cache costs the same per token: there is nothing to re-split. */
        } else if (cfg_.placement != "expert_tiered") {
            kept = fmt("--placement %s keeps one split for every card; only expert_tiered re-splits",
                       cfg_.placement.c_str());
        } else {
            /* The token count configure_kv will settle on: the least paged token count over ranks in
             * the common pool, from the same plan and bytes (nothing reserves from a KV pool before
             * its carve). */
            for (size_t i = 0; i < ranks_.size(); ++i) {
                probes[i] = std::make_unique<KVManager>();
                probes[i]->set_drafter_window_snapshot(drafter_window_snap(ranks_[i]->program));
                if (declare_ring_windows(*probes[i], ranks_[i]->program) != RAD_OK ||
                    probes[i]->plan_groups(ranks_[i]->program.kv_groups, cfg_) != RAD_OK) {
                    kept = fmt("rank %d's KV groups did not plan", ranks_[i]->index);
                    break;
                }
                const int64_t t = probes[i]->paged_tokens(cfg_.vram_kv_mib * kMiB);
                if (t == KVManager::kUnboundedTokens) continue;
                if (T < 0 || t < T) T = t;
            }
            if (job) {
                bool failed = !kept.empty();
                RAD_TRY(ppc_agree_any("plan.kv_groups", &failed));
                if (failed && kept.empty()) kept = "another rank's KV groups did not plan";
                int64_t t = T < 0 ? INT64_MAX : T;
                RAD_TRY(ppc_agree_min("plan.kv_tokens", &t));
                T = t == INT64_MAX ? -1 : t;
            }
            if (kept.empty() && T <= 0)
                kept = "no rank's cache pages a bounded token count in the common pool";
        }
        /* Exact, no margin: paged_split is monotone in the budget, so the least whole MiB that
         * pages T here pages at least T in configure_kv (same plan, same arithmetic). The
         * pool's alignment is already among the plan's fixed costs. */
        std::vector<int64_t> kv_need(facts.size(), -1);
        if (!cheaper.empty() && kept.empty()) {
            for (size_t i = 0; i < ranks_.size(); ++i)
                kv_need[own + i] = probes[i]->pool_mib_for_tokens(T, cfg_.vram_kv_mib);
            if (job) {
                const int64_t mine = kv_need[own];
                RAD_TRY(ppc_->agree_all("plan.kv_need", &mine, (int64_t)sizeof mine, kv_need.data()));
            }
        }
        for (size_t i : cheaper) {
            const std::string costs =
                fmt("kv: rank %d's cache costs %s at the worst case where its dearest peer's costs "
                    "%s", (int)i, humanb(facts[i].kv_ceiling).c_str(),
                    humanb(kv_max).c_str());
            if (!kept.empty()) {
                RAD_INFO("%s; its pools stay the common split: %s", costs.c_str(), kept.c_str());
                continue;
            }
            const int64_t need = kv_need[i];
            if (need < 0) {
                RAD_INFO("%s; its pools stay the common split: it does not page the common %lld "
                         "tokens in the common %lld MiB", costs.c_str(), (long long)T,
                         (long long)cfg_.vram_kv_mib);
                continue;
            }
            const int64_t cap = facts[i].statics + expert_vram_floor(wfs[i], 0);
            const int64_t from_mib = rank_cfg_[i].vram_weights_mib;
            const RankSplit rs =
                vram_budget_rank_split(from_mib, cfg_.vram_kv_mib, need, cap);
            if (!rs.resplit) {
                RAD_INFO("%s; its pools stay the common split: it needs all %lld MiB of the common "
                         "pool to page the common %lld tokens", costs.c_str(),
                         (long long)cfg_.vram_kv_mib, (long long)T);
                continue;
            }
            rank_cfg_[i].vram_kv_mib      = rs.kv_mib;
            rank_cfg_[i].vram_weights_mib = rs.weights_mib;
            kv_planned_tokens_ = T;
            RAD_INFO("%s, so its KV pool pages the common %lld tokens in %lld MiB instead of %lld; "
                     "its weights pool grows %lld -> %lld MiB (every weight resident wants %s)%s",
                     costs.c_str(), (long long)T, (long long)rs.kv_mib, (long long)cfg_.vram_kv_mib,
                     (long long)from_mib, (long long)rs.weights_mib,
                     humanb(cap).c_str(),
                     rs.unusable_mib > 0
                         ? fmt(", and %lld MiB stay unclaimed", (long long)rs.unusable_mib).c_str()
                         : "");
        }
        /* A named card's larger reserve determines the common TP split. Other cards may spend
         * their additional room on experts without changing the KV coverage shared by all ranks. */
        const bool named_card = job ? facts[0].reserve >= 0
                                    : !cfg_.card_headroom_mib.empty() || ppc_card_spare_mib_ > 0;
        if (!per_card && !in_fleet_ && named_card && cfg_.placement == "expert_tiered") {
            for (size_t i = 0; i < facts.size(); ++i) {
                /* A rank process has the job's folded facts, and its own spare from the fold; in an
                 * uneven world, every rank's facts, each with its reserve. */
                VramFacts fold;
                const int64_t spare = job  ? vram_budget_fold_reserves(cfg_, facts, i, &fold)
                                    : ppc_ ? ppc_card_spare_mib_
                                           : vram_budget_rank_spare_mib(cfg_, facts, i);
                const int64_t cap = (facts[i].statics + expert_vram_floor(wfs[i], 0)) / kMiB;
                const int64_t add = std::min(spare,
                    std::max<int64_t>(cap - rank_cfg_[i].vram_weights_mib, 0));
                if (add <= 0) continue;
                rank_cfg_[i].vram_weights_mib += add;
                RAD_INFO("%s %d uses %lld MiB of room above its own headroom for resident experts",
                         job ? "the card of rank" : "card", job ? (int)i : ranks_[i]->device,
                         (long long)add);
            }
        }
        /* What each rank's host pool must hold: every weight resident, less its weights pool. */
        auto overflow_mib = [&]() {
            std::vector<int64_t> over(facts.size(), 0);
            for (size_t i = 0; i < facts.size(); ++i) {
                /* Copyless-resident model: every MOVABLE expert keeps a host copy for life,
                 * so the rank's host demand is the WHOLE expert plane. Statics stay resident
                 * in VRAM (not copied), and the host copy is IN ADDITION to the VRAM working
                 * set -- so unlike the classic overflow we must NOT subtract vram_weights
                 * here. Subtracting it caps `over` at (plane - vram) forever, which is why a
                 * larger --host-pool-mib never helped: the per-rank share is min(over, pool)
                 * and over was pinned below the plane. */
                const int64_t host_need = cfg_.copyless_residents
                                              ? wfs[i].experts
                                              : facts[i].statics + expert_vram_floor(wfs[i], 0);
                int64_t diff = std::max<int64_t>(0, host_need - (cfg_.copyless_residents ? 0 : rank_cfg_[i].vram_weights_mib * kMiB));
                if (diff > 0 && cfg_.weights_disk_tier)
                    diff += file_stage_reserve(wfs[i].layer_unit_max, wfs[i].routed);
                over[i] = (diff + kMiB - 1) / kMiB;
            }
            return over;
        };
        /* A rank whose activation arena is smaller than the dearest rank's (an attention-zero rank
         * plans no attention buffers) was charged the larger one by the common split. The
         * difference is program arithmetic, not a reading, and goes to its weights pool, up to all
         * of its weights resident: the same move as the KV re-split above. */
        for (size_t i = 0; i < facts.size() && !per_card && cfg_.placement == "expert_tiered"; ++i) {
            const int64_t saved = std::max<int64_t>(vb.arena - facts[i].arena, 0) / kMiB;
            const int64_t cap =
                (facts[i].statics + expert_vram_floor(wfs[i], 0) + kMiB - 1) / kMiB;
            const int64_t add = std::min(saved,
                std::max<int64_t>(cap - rank_cfg_[i].vram_weights_mib, 0));
            if (add <= 0) continue;
            RAD_INFO("arena: rank %d's activation arena is %s where the dearest rank's is %s, so "
                     "its weights pool grows %lld -> %lld MiB (every weight resident wants %lld "
                     "MiB)", (int)i, humanb(facts[i].arena).c_str(),
                     humanb(vb.arena).c_str(), (long long)rank_cfg_[i].vram_weights_mib,
                     (long long)(rank_cfg_[i].vram_weights_mib + add), (long long)cap);
            rank_cfg_[i].vram_weights_mib += add;
        }
        /* ---- uneven worlds: each rank's own prefill staging ring ------------------------------
         *
         * Not reached by a world whose lending cache pays for the common ring (vram_budget.cpp).
         * The common split sized none (VramBudget::stage_per_rank): its floor was the dearest
         * rank's against an even share of the host pool, which the block below re-splits by
         * overflow. Here each rank sizes its ring against its own final weights pool. A rank with
         * every expert on the card needs none; one that leaves experts off pays for its ring with
         * expert residency, whose experts join its overflow, while the model's host pool has room
         * for them after every rank's overflow (the split below then gives each rank exactly its
         * own). The ring sits at the arena's top and is lent back to the slab at decode, as in an
         * even world. */
        std::vector<int64_t> rank_stage(facts.size(), 0);
        if (vb.stage_per_rank) {
            const std::vector<int64_t> over = overflow_mib();
            int64_t room = cfg_.host_pool_mib * (int64_t)facts.size();
            for (int64_t o : over) room -= o;
            std::string rows;
            for (size_t i = 0; i < facts.size(); ++i) {
                const int64_t r_on =
                    std::max<int64_t>(rank_cfg_[i].vram_weights_mib * kMiB - facts[i].statics, 0);
                const int64_t r_lend = facts[i].lends
                    ? std::max<int64_t>(0, rank_cfg_[i].vram_kv_mib * kMiB - facts[i].kv_one) : 0;
                const int64_t r_off = std::max<int64_t>(0, facts[i].experts - (r_on + r_lend));
                const bool r_heavy = facts[i].experts > 0 && r_off * 3 > facts[i].experts * 2 &&
                                     cfg_.max_tok <= 2048;
                const RankStage st = r_heavy
                    ? RankStage{ .stage = 0, .weights_mib = rank_cfg_[i].vram_weights_mib,
                                 .pool_mib = 0, .off_card = r_off, .no_room = false }
                    : vram_budget_rank_stage(
                          rank_cfg_[i].vram_weights_mib, facts[i].statics, facts[i].experts,
                          facts[i].expert_layer_max, std::max<int64_t>(room, 0));
                if (r_heavy && facts[i].expert_layer_max > 0) {
                    RAD_INFO("prefill ring: rank %d skipped (%s of %s experts off-card on "
                             "single-pass prefill; zero-copy streaming keeps the ring VRAM in "
                             "resident experts)",
                             (int)i, humanb(r_off).c_str(),
                             humanb(facts[i].experts).c_str());
                } else if (st.stage > 0) {
                    RAD_INFO("prefill ring: rank %d leaves %s of its experts off the card, so its "
                             "ring is two buffers of %s, out of its experts: its weights pool "
                             "%lld -> %lld MiB, and its host pool holds %lld MiB more (%lld MiB of "
                             "the model's --host-pool-mib left after it)",
                             (int)i, humanb(st.off_card).c_str(),
                             humanb(st.stage / 2).c_str(), (long long)rank_cfg_[i].vram_weights_mib,
                             (long long)st.weights_mib, (long long)st.pool_mib,
                             (long long)(room - st.pool_mib));
                    rank_cfg_[i].vram_weights_mib = st.weights_mib;
                    rank_stage[i] = st.stage;
                    room -= st.pool_mib;
                } else if (st.no_room) {
                    RAD_INFO("prefill ring: rank %d leaves %s of its experts off the card but gets "
                             "no ring: the host pool has %lld MiB left after every rank's overflow, "
                             "too little for the experts the ring would displace; a larger "
                             "--host-pool-mib makes room", (int)i,
                             humanb(st.off_card).c_str(), (long long)std::max<int64_t>(room, 0));
                } else if (facts[i].expert_layer_max > 0) {
                    RAD_INFO("prefill ring: rank %d holds every expert on the card and needs none",
                             (int)i);
                }
                rows += fmt("%srank %d %s", i ? ", " : "", (int)i,
                            r_heavy ? "none (heavy spill)"
                            : st.stage > 0 ? humanb(st.stage).c_str()
                            : st.no_room ? "none (no host-pool room)" : "none (all resident)");
            }
            decide("prefill staging", rows,
                   "an uneven world: each rank's ring is sized against its own pools, out of its "
                   "own experts, which the host pool then holds");
        }
        /* Overflow-proportional host-pool re-split: when ranks hold unequal expert counts or
         * per-card VRAM, move host-pool room from ranks whose weights fit in VRAM to peers that
         * overflow. Any leftover budget inside --host-pool-mib funds spare donor pool slots so
         * initial-VRAM experts can demote while loans occupy VRAM without starving the pool. */
        if (facts.size() > 1 && cfg_.host_pool_mib > 0 && cfg_.placement == "expert_tiered") {
            const std::vector<int64_t> over = overflow_mib();
            const int64_t total_host = cfg_.host_pool_mib * (int64_t)facts.size();
            std::vector<int64_t> split;
            if (vram_budget_host_pool_split(over, total_host, &split)) {
                std::vector<int64_t> donor_cap(facts.size(), 0);
                for (size_t i = 0; i < facts.size(); ++i) {
                    if (over[i] <= 0) continue;
                    const int64_t stat_mib = (facts[i].statics + kMiB - 1) / kMiB;
                    donor_cap[i] = std::max<int64_t>(0, rank_cfg_[i].vram_weights_mib - stat_mib);
                }
                const int64_t spare_added =
                    vram_budget_host_pool_headroom(over, donor_cap, total_host, &split);
                std::string msg;
                for (size_t i = 0; i < facts.size(); ++i) {
                    rank_cfg_[i].host_pool_mib = split[i];
                    if (split[i] == 0 && over[i] == 0) rank_cfg_[i].weights_disk_tier = false;
                    msg += fmt("%srank %zu %lld MiB", i ? ", " : "", i, (long long)split[i]);
                }
                RAD_INFO("host pool: re-split by per-rank overflow (%s%s)", msg.c_str(),
                         spare_added > 0 ? fmt(", +%lld MiB donor headroom",
                                               (long long)spare_added).c_str()
                                         : "");
            }
        }
        /* Each rank's own ring, above every planned buffer, as the common one is placed above. */
        for (size_t i = 0; i < ranks_.size(); ++i) {
            const int64_t stage = rank_stage[own + i];
            if (stage <= 0) continue;
            auto& r = ranks_[i];
            int64_t dev = 0;
            arena_plan_bytes(r->program, &dev, nullptr);
#if defined(_WIN32)
            if (pass && !brl::brt::card_bytes_fit({dev, RAD_ALIGN_UNIT - 1, stage}))
                return RAD_E_INVAL;
#endif
            r->program.arena_stage_off   = align_up(dev, RAD_ALIGN_UNIT);
            r->program.arena_stage_bytes = stage;
            r->program.arena_bytes       = r->program.arena_stage_off + stage;
        }
        if (job) {   /* from here on, this process's own rank again */
            rank_cfg_ = std::vector<Config>{ rank_cfg_[own] };
            facts = std::vector<VramFacts>{ facts[own] };
            wfs = std::vector<WeightFootprint>{ wfs[own] };
        }
    }

    /* Brilliance, a test knob: BRILLIANCE_DEBUG_WEIGHTS_MIB lowers every rank's weights pool to N
     * MiB after the budget is resolved, so a model that fits the card can be made to spill its
     * routed experts to the pool and the file tier (an equivalence test of those tiers against the
     * resident placement). The pools and the planner both read the lowered split. It only ever
     * lowers, and says so. */
    if (const char* e = std::getenv("BRILLIANCE_DEBUG_WEIGHTS_MIB"); e && *e) {
        const long long cap = std::atoll(e);
        for (size_t i = 0; i < rank_cfg_.size(); ++i)
            if (cap > 0 && rank_cfg_[i].vram_weights_mib > cap) {
                RAD_WARN("BRILLIANCE_DEBUG_WEIGHTS_MIB: rank %zu's weights pool lowered from %lld to "
                         "%lld MiB (a test knob)", i, (long long)rank_cfg_[i].vram_weights_mib, cap);
                rank_cfg_[i].vram_weights_mib = cap;
            }
    }

#if defined(_WIN32)
    if (pass && (rank_cfg_.size() != 1 || facts.size() != 1 || !card_pool_sizes(rank_cfg_[0]) ||
                 rank_cfg_[0].vram_weights_mib != cfg_.vram_weights_mib ||
                 !brl::brt::detail::card_arena_sized(pass->program))) return RAD_E_STATE;
#endif
    /* Brilliance: check that a learned ranking still fits before allocating any pool. */
    expert_history_validate();
    auto plan_rank = [&](size_t ri) -> int {
        auto& r = ranks_[ri];
        const Config& rc = rank_cfg_[ri];
        /* Under TP the placement unit is a weight shard, so each rank plans against its own
         * card's budget (spec §5.3), the split its pools were given. */
        PlannerInput in{};
        in.program    = &r->program;
        in.config     = &rc;
        in.rank       = r->index;
        in.world_size = cfg_.tp;
        if (file_ && file_->header().prof_count) {
            in.profile   = file_->profile();
            in.n_profile = (int64_t)file_->header().prof_count;
        }
        /* --expert-profile replaces the container's activation profile, which is prefill-heavy
         * while decode-hot experts differ (--expert-pin-top keeps them resident). Loaded once,
         * before the declare (expert_profile_load), so every rank ranks the same way. */
        if (!expert_profile_.empty()) {
            in.profile   = expert_profile_.data();
            in.n_profile = (int64_t)expert_profile_.size();
        }
        /* Both profiles number experts as the model does, and the planner keys a unit by its
         * group expert, the rank's own index: under expert parallelism rank r's expert e is the
         * model's base + e, or whatever the plugin's split made it. The container's directory
         * names each unit's expert (as for --expert-stats), so the entries are renumbered into
         * this rank's indices, and the experts it does not hold are dropped. */
        std::vector<RadFileProfile> local_profile;
        if (in.profile && in.n_profile > 0 && file_) {
            const int rc = profile_to_local(r->program, in.profile, in.n_profile, &local_profile);
            if (rc == RAD_OK) {
                in.profile   = local_profile.data();
                in.n_profile = (int64_t)local_profile.size();
            }
        }
        in.container = file_ != nullptr;
        in.file_relayout = file_ != nullptr;
        in.host_backend = device_is_host();
        /* The learned history profile is a separate PlannerInput used only for the initial
         * dynamic tiered residency. profile_to_local already numbers it in this rank's indices.
         * If the resulting plan does not fit, fall back to the container/explicit profile. */
        std::vector<RadFileProfile> learned_local;
        const bool try_history = history_active_ && !learned_expert_profile_.empty() &&
                                 expert_profile_.empty() && file_;
        if (try_history &&
            profile_to_local(r->program, learned_expert_profile_.data(),
                             (int64_t)learned_expert_profile_.size(), &learned_local) == RAD_OK &&
            !learned_local.empty()) {
            PlannerInput hin = in;
            hin.profile   = learned_local.data();
            hin.n_profile = (int64_t)learned_local.size();
            Planner planner(hin);
#if defined(_WIN32)
            if (card_attempt_) ++card_observation::placements;
#endif
            if (planner.plan(&r->plan) >= 0 && r->plan.fits()) return RAD_OK;
        }
        Planner planner(in);
#if defined(_WIN32)
        if (card_attempt_) ++card_observation::placements;
#endif
        return planner.plan(&r->plan);
    };

    bool placed_early = false;   /* every rank is planned already: the loop below plans none */
    // Only the busy-card fallback needs the exact file tier before host admission. Planning
    // uses the final rank budgets and the declared program, never an allocated pool.
    if (try_fit_ram) {
        auto& r = ranks_.front();
#if defined(_WIN32)
        std::optional<LogRank> log;
        if (pass) {
            log.emplace(r->index);
            RAD_TRY(rad_dev_set(r->device));
        }
#endif
        const int s = plan_rank(0);
        if (s < 0) {
            fputs(r->plan.report(r->program).c_str(), stderr);
            return {s, r->plan.vram_shortfall};
        }
        placed_early = true;
#if defined(_WIN32)
        if (pass && !brl::brt::card_bytes_fit({r->plan.disk_bytes, kMiB - 1})) return RAD_E_INVAL;
#endif
        fit_expert_ram(cfg_, rank_cfg_.front(), r->plan);
#if defined(_WIN32)
        if (pass && fit_ram_store(cfg_)) {
            card_fit.store_set = true;
            card_fit.store_mib = cfg_.expert_ram_mib;
        }
        if (plan_cap_ && fit_ram_store(cfg_)) {   /* the store this fit set, by its own source */
            plan_cap_->fit.store_set = true;
            plan_cap_->fit.store_mib = cfg_.expert_ram_mib;
        }
#endif
    }

    /* Brilliance: with routed experts kept off the cards by the file or RAM tier, the host must
     * hold every rank's pinned pool, the RAM store and the relayout inputs beside 6 GiB free
     * (kHostRamFloor).
     * Checked before any pool is pinned, from the pools' budgets and what the placement puts in the
     * RAM store, and again from the plans before the store is filled (load_weights). */
    int64_t store_to_hold = cfg_.expert_ram_mib * kMiB;   /* what a job's rank posts for its store */
    bool expert_tiers = cfg_.weights_file_relayout || cfg_.expert_ram_mib > 0;
    if (expert_tiers && !cfg_.weights_disk_tier) {
        RAD_ERR("%s reads routed experts through the file tier, which --weights-disk-tier turns on",
                cfg_.expert_ram_mib > 0 ? "--expert-ram-mib" : "--weights-file-relayout");
        return RAD_E_INVAL;
    }
#if defined(_WIN32)
#if defined(BRL_BRT_THREADED)
    if (threaded_) {
        auto* const images = brl::brt::rank_images::active.load();
        const auto refuse = [](const char* what) {
            RAD_ERR("W5 placement refused: %s", what);
            return RAD_E_UNSUPPORTED;
        };
        if (expert_tiers || threaded_->inputs || images) {
            if (!expert_tiers || !threaded_->inputs || !images) return refuse("missing protected expert inputs");
            if (!threaded_->inputs->consumed()) return refuse("input guards were not consumed");
            if (!threaded_->inputs->matches(cfg_, threaded_->bdfs)) return refuse("effective layout changed");
            if (!images->bound()) return refuse("unbound images");
            if (cfg_.ngram_resolved != TablePlacement::Disk || !has_ngram_ || fit_ram_store(cfg_))
                return refuse("need disk n-grams and a fixed expert store");
        }
        if (tower_pin_) return refuse("unaccounted host encoder tower");
        if (pass || try_fit_ram || cfg_.ngram_resolved == TablePlacement::Ram)
            return refuse("unsupported plan or table mode");
        if (rank_cfg_.size() != ranks_.size() || facts.size() != ranks_.size() ||
            !thread_shape || *thread_shape != brl::brt::CardProbeShape(cfg_))
            return refuse("rank count or probe shape changed");
        int64_t total = 0;
        for (const auto& c : rank_cfg_)
            if (!card_pool_sizes(c) || *thread_shape != brl::brt::CardProbeShape(c) ||
                !brl::brt::detail::extra_add(total, c.host_pool_total_mib() * kMiB)) return RAD_E_INVAL;
        if (!brl::brt::card_bytes_fit({total, late_step_host_bytes_, kHostMiscAllowance, kHostRamFloor}))
            return RAD_E_INVAL;
    }
#endif
    const auto* df2 = pass && pass->prefix ? &card_attempt_->prefix : nullptr;
    if (pass && (!card_pool_sizes(cfg_) || !card_pool_sizes(rank_cfg_[0]) ||
                 (df2 && (cfg_.prefix_cache_mib != kCardPrefixMiB ||
                          rank_cfg_[0].prefix_cache_mib != kCardPrefixMiB)) ||
                 !brl::brt::card_bytes_fit({rank_cfg_[0].host_pool_total_mib() * kMiB, tower_pin_,
                                            df2 ? df2->pending : late_step_host_bytes_}))) return RAD_E_INVAL;
#endif
    int64_t pool_pins = 0;
    for (const Config& rank : rank_cfg_) pool_pins += rank.host_pool_total_mib() * kMiB;
    /* Brilliance: the encoder towers under --vision-tower-placement ram are pinned outside the
     * pools, once a process (mem/tower_share.h); what this process does not hold yet is counted
     * here once, where each rank's pool used to hold its own copy. */
    pool_pins += tower_pin_;
    /* And the n-gram table's RAM copy, which the load makes after this check: pinned where a card reads
     * it, else locked memory beside the relayout inputs. A job counts it in ppc_admit, once. */
    if (!ppc_) pool_pins += ngram_new_pins();
    const int64_t table_locked = ppc_ ? 0 : ngram_new_locked();
    if (late_step_host_bytes_ > INT64_MAX - pool_pins) return RAD_E_INVAL;
    if (!ppc_ && cfg_.tp > 1) {
        /* process-per-card: auto chose this process by figures of before; these are exact, and nothing is
         * pinned yet. Past the room main.cpp takes the other shape and says both figures. A table `auto`
         * put in RAM is there because there was room, and is no reason for that. */
        plan_fig_.spare_pins = cfg_.ngram_placement == TablePlacement::Auto ? ngram_new_pins() : 0;
        if (!cfg_.plan_only && !ppc::one_check.holds(pool_pins, plan_fig_.kv_pins, plan_fig_.spare_pins))
            return RAD_E_NOMEM;
    }
    const int64_t planned_pins = pool_pins + late_step_host_bytes_;
#if defined(_WIN32)
    // The legacy host check adds the store and relay, then pins and misc.
    // Check the largest store first. A failed sum is never a disk fallback.
    // Keep planned_pins unchanged for W2 replay.
    if (pass && !brl::brt::card_bytes_fit({pool_pins, df2 ? df2->pending : late_step_host_bytes_,
                                            cfg_.expert_ram_mib * kMiB, df2 ? df2->pageable : 0,
                                            expert_tiers ? relay_scratch_bound(cfg_.tp) : 0,
                                            kHostMiscAllowance, kHostRamFloor})) return RAD_E_INVAL;
#endif
    auto admit_tiers = [&](int64_t ram, const char* when) {
        auto admit = [&](int64_t store) {
#if defined(_WIN32)
            /* BRT W2 T3: the inputs and verdict of each call, the last one kept, and the
             * observation interval closed after its readings. */
            HostAdmitTrace trace;
            const bool from_plans = std::strcmp(when, "from the plans") == 0;
            HostAdmitTrace* traced = plan_cap_ || (pass && from_plans) ? &trace : nullptr;
#else
            HostAdmitTrace* traced = nullptr;
#endif
            const int rc = expert_tier_admission_traced(cfg_, planned_pins, store,
                                                        (expert_tiers ? relay_scratch_bound(cfg_.tp) : 0) + table_locked,
                                                        when, &plan_fig_.refusal, &plan_fig_.proc_cap,
                                                        &plan_fig_.avail, traced, vram_others_host_context(),
                                                        prefix_tier_pins(), ppc_ ? nullptr : &start_allowance_);
#if defined(_WIN32)
            if (traced) {
                trace.stage = from_plans ? brl::brt::VerdictStage::FromThePlans
                                         : brl::brt::VerdictStage::BeforeThePools;
                if (pass) {
                    ++card_observation::final_reads;
                    final_read.emplace(brl::brt::CardFinalReading{*pass, std::move(trace), plan_report_unix_ms()});
                } else {
                    plan_cap_->last = std::move(trace);
                    plan_cap_->to_unix_ms = plan_report_unix_ms();
                }
            }
#endif
            return rc;
        };
        const int rc = admit(ram);
#if defined(_WIN32)
        if (pass && final_read && !final_read->host.taken) return int(RAD_E_STATE);
#endif
        if (rc >= 0 || !drop_fit_expert_ram(cfg_, rank_cfg_.front(), ranks_.front()->plan, vram_fit_notice_))
            return rc;
#if defined(_WIN32)
        if (pass) card_fit.store_dropped = true;
        if (plan_cap_) plan_cap_->fit.store_dropped = true;   /* BRT: the fit's store, dropped here */
#endif
        RAD_WARN("%s", vram_fit_notice_.c_str());
        plan_fig_.ram_store = 0;
        plan_fig_.refusal.clear();
        expert_tiers = cfg_.weights_file_relayout;
#if defined(_WIN32)
        if (pass) return admit(0);   // even a disk-only fallback needs a real zero-store verdict
#endif
        return expert_tiers || cfg_.plan_only ? admit(0) : int(RAD_OK);
    };
    /* A table in RAM is checked here too, tiers or not, as a job always checks: the room test that placed
     * it (resolve_table_placement) leaves out the loader's allowance. */
    const bool table_in_ram = !ppc_ && ngram_ram_bytes_ > 0;
    if (table_in_ram)
        RAD_INFO("host admission: the n-gram table's copy, %s, is counted with %s: %s in all",
                 humanb(ngram_ram_bytes_).c_str(),
                 ngram_ram_pins_ ? "the pinned pools" : "the relayout inputs (locked, not pinned for a card)",
                 humanb(ngram_ram_pins_ ? pool_pins : (expert_tiers ? relay_scratch_bound(cfg_.tp) : 0) + table_locked)
                     .c_str());
    if (expert_tiers || cfg_.plan_only || table_in_ram
#if defined(_WIN32)
        || threaded_
#endif
    ) {
        /* This process's ranks (all of them in one process; one in a job's rank process, whose
         * job-wide check is the PINS agreement below). */
        const int nl = (int)ranks_.size();
        int64_t ram;
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
        if (threaded_) {
            const auto store = brl::brt::thread_budget::planned_store(nl, cfg_.expert_ram_mib,
                planned_pins, expert_tiers ? relay_scratch_bound(cfg_.tp) : 0,
                cfg_.prefix_cache_mib, cfg_.host_headroom_mib);
            if (!store) return RAD_E_INVAL;
            ram = *store;
        } else
#endif
        {
            ram = (int64_t)nl * cfg_.expert_ram_mib * ((int64_t)1 << 20);
        }
        if (cfg_.plan_only) {
            /* Brilliance (ppc6): the advisor's figures, whatever the verdict. */
            plan_fig_.shape = ppc_ ? "ppc" : "one";
            plan_fig_.world = cfg_.tp;
            plan_fig_.pins = pool_pins;
            RAD_INFO("host plan: %lld pool bytes + %lld shared batch staging bytes",
                     (long long)pool_pins, (long long)late_step_host_bytes_);
            plan_fig_.prefix_tier = prefix_tier_pins();
            plan_fig_.ram_store = ram;
            const bool device_budget = cfg_.tp == 1 && !device_is_host();
#if defined(_WIN32)
            if (plan_cap_) plan_cap_->device_budget = device_budget;
#endif
            if (device_budget) {
                plan_fig_.max_model_len = cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;
                plan_fig_.max_num_seqs = cfg_.max_seqs;
            }
            plan_fig_.ranks.clear();
            for (size_t i = 0; i < ranks_.size(); ++i) {
                const auto& r = *ranks_[i];
                const auto& c = rank_cfg_[i];
                ppc::RankFigures rf;
                rf.rank = r.index;
                rf.pool_budget = c.host_pool_total_mib() * kMiB;
                if (device_budget) {
                    rf.bdf = dev_pci_address(r.device);
                    rf.integrated = dev_integrated(r.device) || facts[i].unified;
                    rf.weights_pool_bytes = c.vram_weights_mib * kMiB;
                    rf.kv_budget_bytes = c.vram_kv_mib * kMiB;
                    // The final arena already includes the prefill staging ring, when declared.
                    rf.arena_and_scratch_bytes = arena_plan_bytes(r.program, nullptr, nullptr);
                    rf.batch_and_tier_staging_bytes = facts[i].staging;
                    rf.expert_prefetch_bytes = facts[i].prefetch;
                }
                plan_fig_.ranks.push_back(rf);
            }
        }
        /* Brilliance: --expert-ram-mib is a ceiling. Placement needs only the declared program and
         * each rank's final budgets, so it runs here, and the store is charged at the bytes it will
         * allocate (Plan::ram_bytes), not at a budget the cards and the pinned pool may leave empty.
         * Not where a fit placed already, nor on the private one-card and paired starts, which keep
         * the order their own checks prove. */
        bool place_first = cfg_.expert_ram_mib > 0 && !placed_early;
#if defined(_WIN32)
        place_first = place_first && !pass;
#if defined(BRL_BRT_THREADED)
        place_first = place_first && !threaded_;
#endif
#endif
        if (place_first) {
            int64_t held = 0;
            for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                auto& r = ranks_[ri];
                LogRank lr(r->index);
                const int s = plan_rank(ri);
                if (s < 0) {
                    fputs(r->plan.report(r->program).c_str(), stderr);
                    return {s, r->plan.vram_shortfall};
                }
                held += r->plan.ram_bytes;
            }
            placed_early = true;
            RAD_INFO("host admission: the placement holds %s of experts in RAM, of the %s "
                     "--expert-ram-mib allows%s", humanb(held).c_str(), humanb(ram).c_str(),
                     ppc_ ? " this rank" : "");
            ram = store_to_hold = held;
        }
        const int rc = admit_tiers(ram, "before the pools");
        if (rc < 0) {
            if (cfg_.plan_only) RAD_ERR("--plan-only: stopped before loading: the host admission "
                                        "refused the budgets");
            return rc;
        }
    }

    if (try_fit_ram && fit_ram_store(cfg_)) RAD_WARN("%s", vram_fit_notice_.c_str());

    /* Brilliance, PPC-1 (ppc4-engine): the job's admission (PINS, core/ppc/job.h) before any
     * pool is pinned: every rank posts its plan and every rank reaches the same verdict. */
    if (ppc_) {
        /* Brilliance (ppcdraft-041): the loader's own pins (its upload ring, its sweep ring and
         * the sweep's staging windows) are made while every pool is already pinned. Planned here,
         * an over-large pool is refused before anything is pinned; unplanned, the job ledger
         * refused the staging windows mid-load (2026-12-06, ERNIE with DSpark at a 79 GiB pool:
         * 6.97 GiB of the job limit left beside the pools, "the upload ... failed: device error"). */
#if defined(_WIN32)
        // Each process posts its own shard. Loader rings and checkpoint
        // storage peak at different phases of the load.
        const int64_t later = pending_pins;
#else
        const int64_t later = late_step_host_bytes_;
#endif
        RAD_TRY(ppc_admit(pool_pins, std::max(kLoaderPinBound, later),
                          store_to_hold,
                          expert_tiers ? relay_scratch_bound(1) : 0));
#if defined(_WIN32)
        if (!device_is_host()) {
            // The existing job-object limit can be unbounded even when Windows
            // has no backing left for a shared staging section (error 1455).
            // The RAM floor and per-process pin limits remain separate.
            const auto& r = rank_cfg_.front();
            const int64_t cards = VMem::supported() ? 0 :
                (r.vram_weights_mib + r.vram_kv_mib) * kMiB;
            const ppc::LoadCommit mine{ppc_->rank() == 0 ? ppc::system_commit_available() : -1,
                                       pool_pins, std::max(kLoaderPinBound, later), cards,
                                       store_to_hold, ppc_->rank() == 0 ? ngram_ram_bytes_ : 0};
            std::vector<ppc::LoadCommit> all((size_t)ppc_->world());
            RAD_TRY(ppc_->agree_all("plan.load_commit", &mine, sizeof mine, all.data()));
            std::string detail;
            if (!ppc::load_commit_fits(all, detail)) {
                plan_fig_.refusal = detail;
                plan_fig_.job_ok = false;
                plan_fig_.job_why = detail;
                RAD_ERR("process-per-card: %s. Stopped before allocating the pools.", detail.c_str());
                return RAD_E_NOMEM;
            }
            if (ppc_->rank() == 0) RAD_INFO("process-per-card: %s", detail.c_str());
        }
#endif
    }
    /* B-03: every rank's pinned host pool is allocated inside the configure below; the phase
     * runs from the first rank's configure to the loop's end. */
    const uint64_t t_pin = rad_mono_ns();
#if defined(_WIN32)
    if (!cfg_.plan_only) {
        RAD_INFO("startup: preparing memory pools");
        (void)brl::brt::flush_startup_log();
    }
    if (df2) {
        const auto& rank = rank_cfg_.front();
        const int64_t vram = (rank.vram_weights_mib + rank.vram_kv_mib) * kMiB;
        int64_t pages = cfg_.expert_ram_mib * kMiB;
        if (expert_tiers && !brl::brt::detail::extra_add(pages, relay_scratch_bound(cfg_.tp)))
            return RAD_E_INVAL;
        RAD_TRY(card_prefix_room(*df2, host_headroom_bytes(), pool_pins, vram, pages, kHostMiscAllowance));
    }
    // Loader staging and the final KV layout have separate peaks. Check
    // the latter even for a dense model with no expert tiers or batch pins.
    const int64_t pending = df2 ? df2->pending : pending_pins;
    if (!device_is_host()) {
        std::string why;
        if (!lockable_room(pending, pool_pins, host_margin_bytes() + table_locked, false, &why)) {
            plan_fig_.refusal = "host pools and pending KV allocations: " + why;
            RAD_ERR("step batch staging: refused before the pools: %s", plan_fig_.refusal.c_str());
            return RAD_E_NOMEM;
        }
    }
    if (const int status = admit_pool_commit(cfg_, rank_cfg_, pool_pins, pending);
        status != RAD_OK)
        return status;
#if defined(BRL_BRT_THREADED)
    // Only the protected DS1214 pair can reach expert pricing. Both final
    // plans are required. Never retry a pair as ordinary ranks.
    if (threaded_ && cfg_.tp == 2 && expert_tiers) {
        namespace rt = brl::brt;
        auto& t = *threaded_;
        if (ranks_.size() != 2 || !cfg_.weights_file_relayout || cfg_.expert_ram_mib <= 0 ||
            fit_ram_store(cfg_)) return RAD_E_UNSUPPORTED;
        if (!ranks_[0] || !ranks_[1] || !thread_shape || !vocab_ || !file_ || !file_->is_open() ||
            !t.reader.ready() || !file_->check_main(&t, rt::RankEngine::main_file)) return RAD_E_STATE;
        const auto& ids = vocab_->eog();
        if (ids.size() > INT32_MAX || std::any_of(ids.begin(), ids.end(), [&](auto id) {
                return id < 0 || id >= meta_.n_vocab;
            })) return RAD_E_INVAL;
        int64_t ram = 0;
        for (size_t i = 0; i < ranks_.size(); ++i) {
            if (stop_requested_.load() || rt::attempt_monitor::failed()) return RAD_E_CANCELLED;
            auto& r = *ranks_[i];
            const auto& c = rank_cfg_[i];
            LogRank log(r.index);
            RAD_TRY(rad_dev_set(r.device));
            const int rc = plan_rank(i);
            if (rc < 0) return {rc, r.plan.vram_shortfall};
            if (r.index != static_cast<int>(i) || c.host_headroom_mib != cfg_.host_headroom_mib ||
                c.expert_ram_mib != cfg_.expert_ram_mib || r.plan.ram_bytes > c.expert_ram_mib * kMiB ||
                !rt::detail::extra_add(ram, r.plan.ram_bytes) || r.plan.disk_bytes < 0 ||
                (!r.plan.ram_bytes && !r.plan.disk_bytes)) return RAD_E_UNSUPPORTED;
            RAD_TRY(plan_check_weights_pool(r.plan, c.vram_weights_mib * kMiB));
        }
        placed_early = true;
        if (!rt::card_bytes_fit({planned_pins, ram, relay_scratch_bound(cfg_.tp),
                                 kHostMiscAllowance, kHostRamFloor})) return RAD_E_INVAL;
        RAD_TRY(admit_tiers(ram, "from the plans"));
        hb::Policy policy;
        policy.floor = std::max(policy.floor, host_headroom_bytes());
        auto* const images = rt::rank_images::active.load();
        if (!t.inputs || !t.inputs->consumed() || !t.inputs->matches(cfg_, t.bdfs) ||
            !images || !images->bound() || side_ || ext_ || ckpt_ || !reg_ || plugins_.registry != reg_.get() ||
            stop_requested_.load() || !file_->check_main(&t, rt::RankEngine::main_file) ||
            !t.admit_pages(ranks_, rank_cfg_, facts, *thread_shape, *file_, ids,
                           cfg_, plugins_, has_ngram_,
                           threaded_batch_room, late_step_host_bytes_, policy, stop_requested_) ||
            !t.hold.page_plan()) {
            RAD_ERR("W5 protected pair admission refused before pool allocation");
            return RAD_E_STATE;
        }
    } else if (threaded_) {
        namespace rt = brl::brt;
        auto& t = *threaded_;
        rt::Request request;
        request.what = "private threaded engine";
        request.ranks.resize(ranks_.size());
        std::vector<rt::RankProbe::Final> final;
        rt::card_loader::scratch_detail::Largest outputs;
        int64_t weights = 0, ram = 0;
        const auto& ids = vocab_->eog();
        if (ids.size() > INT32_MAX || std::any_of(ids.begin(), ids.end(), [&](auto id) {
                return id < 0 || id >= meta_.n_vocab;
            })) return RAD_E_INVAL;
        const auto eog = std::max<int64_t>(1, static_cast<int64_t>(ids.size())) * 4;
        for (size_t i = 0; i < ranks_.size(); ++i) {
            auto& r = *ranks_[i];
            LogRank log(r.index);
            RAD_TRY(rad_dev_set(r.device));
            const int rc = plan_rank(i);
            if (rc < 0) return {rc, r.plan.vram_shortfall};
            int64_t reserve = 0;
            if (r.index != static_cast<int>(i) || !rt::detail::extra_add(ram, r.plan.ram_bytes) ||
                rank_cfg_[i].host_headroom_mib != cfg_.host_headroom_mib ||
                !t.price(r, rank_cfg_[i], facts[i], threaded_batch_room, eog,
                         request.ranks[i], reserve, outputs, weights)) {
                RAD_ERR("W5 rank %zu has incomplete or unsupported placement", i);
                return RAD_E_UNSUPPORTED;
            }
            final.push_back({{r.index, r.device, dev_pci_address(r.device)}, reserve});
        }
        placed_early = true;
        RAD_TRY(admit_tiers(ram, "from the plans"));
        if (!outputs.sum(rt::card_loader::worker_limit, t.loader.scratch.output)) return RAD_E_INVAL;
        t.loader.tracking = rt::card_loader::scratch_detail::pages(
            weights * static_cast<int64_t>(sizeof(rt::card_loader::Buffer)));
        const auto peak = t.loader.peak();
        auto& shared = request.ranks.front();
        if (!peak || (weights && !t.loader.tracking) ||
            !rt::detail::extra_add(shared.pinned, late_step_host_bytes_) ||
            !rt::detail::extra_add(shared.pinned, peak->new_pins())) return RAD_E_INVAL;
        shared.misc = kHostMiscAllowance;
        shared.pageable = peak->new_pageable;
        if (t.store.tagged) shared.checkpoint_pin_bound = t.store.limit;
        else if (!rt::detail::extra_add(shared.pinned, t.store.limit)) return RAD_E_INVAL;
        hb::Policy policy;
        policy.floor = std::max(policy.floor, host_headroom_bytes());
        if (stop_requested_.load() || !file_->check_main(&t, rt::RankEngine::main_file) ||
            !t.admit(request, final, policy)) return RAD_E_STATE;
    }
#endif
#endif

    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        auto& r = ranks_[ri];
        /* This rank's own split: cfg_ field for field unless the block above re-split it. */
        const Config& rc = rank_cfg_[ri];
        LogRank lr(r->index);
        /* This thread runs every rank's setup in turn, and rad_dev_alloc uses the current device,
         * so bind the rank's device before allocating anything for it. */
        RAD_TRY(rad_dev_set(r->device));
        RadDeviceProps props{};
#if defined(_WIN32)
        const int props_status = rad_dev_props(r->device, &props);
#if defined(BRL_BRT_THREADED)
        const auto pins_before = threaded_ ? threaded_->pins() : 0;
        if (threaded_ && (stop_requested_.load() || !threaded_->running() || pins_before < 0 ||
                          !threaded_->hold.matches(ri, r->index, r->device) || props_status != RAD_OK ||
                          props.unified || props.device_id != r->device || props.vram_bytes != facts[ri].capacity ||
                          dev_pci_address(r->device) != threaded_->bdfs[ri])) return RAD_E_DEVICE;
#endif
        if (pass) {
            if (props_status != RAD_OK || props.unified || props.vram_bytes != facts[ri].capacity ||
                r->device != pass->device || r->index != pass->rank) return RAD_E_DEVICE;
            if (!placed_early) {
                const int s = plan_rank(ri);
                if (s < 0) {
                    fputs(r->plan.report(r->program).c_str(), stderr);
                    return {s, r->plan.vram_shortfall};
                }
                placed_early = true;
            }
            if (card_attempt_->routed_weights_ceiling_mib &&
                (!r->plan.dynamic || r->plan.strategy != Strategy::ExpertTiered ||
                 rc.vram_weights_mib > *card_attempt_->routed_weights_ceiling_mib ||
                 r->program.arena_stage_bytes <= 0)) return RAD_E_UNSUPPORTED;
            RAD_TRY(plan_check_weights_pool(r->plan, rc.vram_weights_mib * kMiB));
            if (r->plan.ram_bytes < 0 || r->plan.ram_bytes > rc.expert_ram_mib * kMiB)
                return RAD_E_STATE;
            // Additional dense guard. The fallback mutates both the store and
            // the plan, so read the final settings, plan and relay only after it.
            RAD_TRY(admit_tiers(r->plan.ram_bytes, "from the plans"));
            if (!final_read || !final_read->host.taken || !final_read->host.ok) return RAD_E_STATE;
            const brl::brt::CardPlacement placed{
                *pass, rc, facts[ri], card_fit, placed_early, drafter_window_snap(r->program),
                tower_pin_, expert_tiers ? relay_scratch_bound(cfg_.tp) : 0, {}};
            ++card_observation::conversions;
            const auto base = brl::brt::card_base_request(placed, *final_read);
            if (!base.needs_coverage_and_admission) {
                RAD_ERR("W3 placement [%s]: %s", base.code.c_str(), base.text.c_str());
                return RAD_E_STATE;
            }
            // Mirror the later ct_open and oracle_open gates, without creating
            // a context. A possible CPU tail is enough to exclude this path:
            // actual pool ranges and worker eligibility are still unknown.
            const char* tail = std::getenv("RADIANCE_CPU_TAIL");
            const bool tail_requested = tail && std::atoi(tail) > 0;
            const auto nonempty = [](const char* name) {
                const char* value = std::getenv(name);
                return value && *value;
            };
            const bool diagnostics = nonempty("RADIANCE_OP_REPEAT") || nonempty("RADIANCE_OP_ORACLE");
            // Ctx::resolve_weight_table can still allocate on an undeclared
            // miss. No refusal or incremental admission hook exists there.
            const brl::brt::CardExtraFacts extra{
                *pass, &r->sampler.config(), r->tok_buf, vocab_ ? &vocab_->eog() : nullptr,
                tail_requested && !cfg_.deterministic, card_xp, diagnostics, brl::brt::CardTableMiss::Unknown};
            const auto result = brl::brt::card_extras(placed, *final_read, extra);
            RAD_INFO("W3 sampler n_vocab=%lld n_vocab_local=%lld token_handle=%u eog_read=%d eog_entries=%zu",
                     (long long)extra.sampler->n_vocab, (long long)extra.sampler->n_vocab_local,
                     (unsigned)extra.tokens, (int)(extra.eog != nullptr), extra.eog ? extra.eog->size() : size_t{0});
            RAD_INFO("W3 observation base=ok grant=none cpu_tail_requested=%d cpu_tail_possible=%d "
                     "xp_supported=%d prefetch_bytes=%lld op_diagnostics=%d profile_ops=%d table_miss=unknown",
                     (int)tail_requested, (int)*extra.cpu_tail, card_xp ? (int)*card_xp : -1,
                     (long long)placed.facts.prefetch, (int)diagnostics, (int)cfg_.profile_ops);
            if (!result.sizes) {
                RAD_WARN("W3 extras refused [%s]: %s. Table misses are unguarded. "
                         "Declared components only, no coverage or grant.",
                         result.code.c_str(), result.text.c_str());
                report_card_components(extra);
            }
            card_attempt_->sink.observe_extras(placed, *final_read, extra, result);
            // Publish once, after the final placement and before the sink can bind a store.
            if (card_attempt_->sink.planned_store || !planned_store ||
                planned_store->slot != base.needs_coverage_and_admission->slot ||
                placed.drafter_snap != planned_store->requested) return RAD_E_STATE;
            card_attempt_->sink.planned_store =
                std::make_shared<const brl::brt::CardStoreGeometry>(std::move(*planned_store));
            // Only the private dense test owns a live reservation. Observers stop here.
            const int status = card_attempt_->sink.before_pools(
                *base.needs_coverage_and_admission, placed, *final_read, *file_, drafter_snapshot_planned);
            if (status < 0) return status;
            if (status != RAD_OK || expert_tiers || cfg_.tp != 1 || cfg_.plan_only ||
                !card_attempt_->sink.dense_load_granted()) return RAD_E_UNSUPPORTED;
        }
#else
        rad_dev_props(r->device, &props);
#endif

        /* Every pool is budgeted explicitly, with no profiling pass or utilisation fraction
         * (spec §6). Pools refuses by name and amount rather than shrinking anything.
         * Brilliance: --plan-only plans against the same split without allocating it. */
        if (!cfg_.plan_only) {
            int s;
            {
                TpCardPause pause({ r->device });
#if defined(_WIN32)
                if (card_attempt_) ++card_observation::configures;
                /* William (win-host) found that Windows could back a large activation arena
                 * with system RAM when allocated after the pools. Reserve this rank's final
                 * layout, including the staging ring, first. The private paths account for
                 * pool allocations alone at this point and keep their original order. */
                if (!threaded_ && !card_attempt_)
                    RAD_TRY(r->ctx.reserve_arena(r->program, r->index, r->device));
#endif
                s = r->pools.configure(rc, props.vram_bytes);
            }
            RAD_INFO("pools:\n%s", r->pools.fit_report().c_str());
            if (s < 0) {
                const bool vram = report_pool_refusal(r->index, r->device, r->pools, rc);
                return {s, vram};
            }
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
            if (threaded_) {
                auto& t = *threaded_;
                const auto host = rc.host_pool_noncoherent && rc.deterministic
                    ? 0 : rc.host_pool_total_mib() * kMiB;
                const auto now = t.pins();
                if (!t.running() || !r->pools.configured() || r->pools.kv().elastic() ||
                    !r->pools.weights().base() || !r->pools.kv().base() ||
                    r->pools.weights().bytes() != rc.vram_weights_mib * kMiB ||
                    r->pools.kv().bytes() != rc.vram_kv_mib * kMiB ||
                    dev_owner_bytes(owner_, r->device) - t.before[ri] != t.pools[ri] ||
                    now < pins_before || now - pins_before != host ||
                    !t.hold.backed(ri, t.pools[ri], host)) return RAD_E_STATE;
            }
#endif
        }

        const int s = placed_early ? RAD_OK : plan_rank(ri);
        if (cfg_.debug_placement || cfg_.plan_only || s < 0)
            fputs(r->plan.report(r->program).c_str(), stderr);
        if (s < 0) return {s, r->plan.vram_shortfall};
        /* Brilliance: where this rank's routed experts are, tier by tier. */
        RAD_INFO("%s", r->plan.tier_line().c_str());
        if (cfg_.plan_only && ri < plan_fig_.ranks.size()) {
            const Plan::ExpertTiers t = r->plan.expert_tiers();
            ppc::RankFigures& rf = plan_fig_.ranks[ri];
            rf.planned = true;
            rf.vram = t.b[0];
            rf.pool = t.b[1];
            rf.ram = t.b[2];
            rf.drive = t.b[3];
            rf.mapped = t.b[4];
            rf.units_vram = t.n[0];
            rf.units_off = t.n[1] + t.n[2] + t.n[3] + t.n[4];
            rf.ram_budget = r->plan.ram_budget;
            rf.pool_budget = rc.host_pool_total_mib() * ((int64_t)1 << 20);
        }
        /* The planner's slab must match the weights pool the mover fills. */
        if (!cfg_.plan_only) RAD_TRY(plan_check_weights_pool(r->plan, r->pools.weights().bytes()));
        if (r->index == 0) {
            decide("--placement", strategy_name(r->plan.strategy),
                   r->plan.strategy_why.empty() ? std::string("as asked") : r->plan.strategy_why);
            /* Brilliance (rc-fixes): the RAM store apart from the disk (Plan::weights_by_tier). */
            decide("weights by tier", r->plan.weights_by_tier() + " (rank 0)",
                   r->plan.forced_host_used > 0
                       ? fmt("the host pool holds the %s the placement flags put there (the token "
                             "embedding, the encoder towers, the drafter's experts) beside the "
                             "weights placed in it",
                             humanb(r->plan.forced_host_used).c_str())
                       : std::string());
        }
        /* Every rank allocates its share of --host-pool-mib whole, so a re-split rank whose
         * weights all fit its grown pool still holds an empty host pool; log it. */
        if (rc.vram_kv_mib < cfg_.vram_kv_mib && rc.host_pool_mib > 0 &&
            r->plan.totals.bytes[(int)Tier::HostPinned] == 0)
            RAD_INFO("kv: rank %d's weights all fit its grown weights pool, so its pinned host pool "
                     "holds no weights; its %lld MiB stay allocated, as configured", r->index,
                     (long long)rc.host_pool_mib);
    }
    phase_done("host pool pin", t_pin);
    /* Brilliance: --plan-only stops here, every rank planned and nothing allocated or read. The
     * admission is run again from the plans, as load_weights runs it before filling the store. */
    if (cfg_.plan_only) {
        int64_t ram = 0;
        for (const auto& r : ranks_) ram += r->plan.ram_bytes;
        const int rc = admit_tiers(ram, "from the plans");
        if (try_fit_ram && ram && !cfg_.expert_ram_mib) {
            auto& rf = plan_fig_.ranks.front();
            rf.drive += rf.ram;
            rf.ram = rf.ram_budget = 0;
            RAD_INFO("%s", ranks_.front()->plan.tier_line().c_str());
        }
        /* Brilliance (rc-fixes): an admitted plan is the mode's success, so its verdict is an I
         * line and the fleet exits 0 (plan_only_admitted); a refused one is an E line, said beside
         * the admission's reason above, and the start fails as before. */
        plan_admitted_ = rc >= 0;
        if (plan_admitted_) RAD_INFO("--plan-only: stopped before loading (admitted)");
        else                RAD_ERR("--plan-only: stopped before loading (refused)");
        return RAD_E_CANCELLED;
    }
#if defined(_WIN32)
    /* Brilliance (the rule since 2026-11-19): the two-rank and four-rank host mailboxes' data
     * slots are non-coherent by default, for any model, and their flags coherent;
     * BRILLIANCE_MAILBOX_MEM overrides. libr4d picks the type when it builds them, at declare; this
     * names the choice in one line, with placement's counts beside it, before any weight load or
     * launch (r4d_win_mailbox_default, r4d_ar_entry.hip). Until 2026-11-19 the two-rank slots were
     * non-coherent only when a routed expert sat off the cards, and this call moved them. */
    if (cfg_.tp == 2 || cfg_.tp == 4) {
        bool spill = false;
        long long n_vram = 0, n_experts = 0;
        for (const auto& r : ranks_) {
            long long v = 0, e = 0;
            for (const MoveUnit& mu : r->plan.units) {
                if (mu.access != RAD_ACCESS_CONDITIONAL) continue;   /* routed experts only */
                ++e;
                if (mu.tier == Tier::VRAM) ++v;
            }
            /* Counts from rank 0, or from the first rank that spills. */
            if (r->index == 0 || (v < e && !spill)) { n_vram = v; n_experts = e; }
            if (v < e) spill = true;
        }
        const transport::View hooks;
        for (const auto fn : hooks->defaults)
            (void)fn((long long)slot_base_, spill ? 1 : 0, n_vram, n_experts);
    }
#endif
    return RAD_OK;
}

/* ================================================================== 6b. KV pools */
/* The block manager owns all KV group memory (paged attention caches, GDN recurrent states, conv
 * windows), so one owner decides what a sequence holds and a freed state slot is never handed out
 * while still in use (spec §7.2).
 *
 * Runs after load, since it takes what the weight pool left, and before Ctx::init, which would
 * otherwise resolve every RAD_OPK_KV operand to null. */
/* --checkpoint-slots auto, resolved into cfg_.checkpoint_slots once a slot's size is known
 * (checkpoint_slots_auto in core/mem/prefix.h). The store is pinned for the life of the process,
 * so it takes at most an eighth of host memory, leaving the rest to the page cache a model's
 * mapped tables read through and to the host's other work. It is pinned before the host
 * activation arenas and the prefix cache's host tier, so their bytes count as still to come;
 * on a card the amdgpu pin cap bounds it too. */
int Engine::size_checkpoint_store(int64_t slot, const char* what, const std::string& stored) {
    if (slot <= 0 || !cfg_.prefix_cache) {
        cfg_.checkpoint_slots = 0;
        decide("--checkpoint-slots", "0",
               slot <= 0 ? "the model keeps no linear or sliding-window state to snapshot"
                         : "prefix caching is off (--no-prefix-cache)");
        return RAD_OK;
    }
    const int64_t ctx = cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;
    const int64_t interval = geo_.checkpoint_interval;
    const std::unique_ptr<CheckpointPolicy> pol =
        make_checkpoint_policy(cfg_.checkpoint_policy, interval);

#if defined(_WIN32)
    const int64_t still = pending_kv_pins(slot, 0);
    if (still < 0) return RAD_E_INVAL;
    const int64_t asked = host_margin_bytes();
#else
    int64_t still = prefix_tier_pins() + late_step_host_bytes_;
    for (const auto& r : ranks_) still += arena_host_bytes(r->program);
    {
        /* KV-stream mirrors and a prefill end's handoff pool are pinned after this store; count
         * them now so choosing auto checkpoint slots cannot reserve away their headroom. */
        KVStreamHostUse stream_host;
        for (const auto& r : ranks_) kvstream_host_add(&stream_host, r->kv);
        still += stream_host.sum.host_bytes;
        if (cfg_.handoff_pool_mib > 0) still += (int64_t)cfg_.handoff_pool_mib << 20;
    }
    const int64_t asked = host_headroom_bytes();
#endif
    /* The fewest snapshots the store means to hold, in bytes: the count below which prefix reuse
     * is not worth the pinning. It is what the reserve below must not decide away, and it scales
     * with the model's own state -- any hybrid's linear layers, any KV encoding's mirror -- since
     * it is measured from this rank's slot and the host's own spare memory. */
    const int64_t floor_slots =
        std::min<int64_t>(checkpoint_slots_want(*pol, cfg_.max_seqs, ctx, interval),
                          kCheckpointSlotsFloor);
    const int64_t margin = asked;
    std::string limit, gave_way;
    /* What the host can pin with `marg` held free: spare memory (MemAvailable and every memory
     * cgroup), then the driver's own pin cap. Both are the host's own measurement, so a wider
     * mirror, a bigger pool or a larger slot never needs a second rule here. */
    auto room_with = [&](int64_t marg, std::string* why) {
        int64_t r = lockable_bytes(still, marg, why);
        if (!device_is_host()) {
#if defined(_WIN32)
            const auto plan = current_planning_cap();
            const int64_t held = process_host_pins();
            const auto room = hb::less(hb::less(plan.bytes, held), still);
            if (room.state == hb::State::Unknown) {
                *why = hb::refusal(plan.reason, "cannot verify room for the checkpoint pins");
                return int64_t{0};
            }
            if (room.state == hb::State::Known && room.v < r) {
                *why = fmt("the Windows pin cap of %s, of which this process holds %s and still pins %s",
                           humanb(plan.bytes.v).c_str(), humanb(held).c_str(), humanb(still).c_str());
                r = room.v;
            }
#else
            bool lifted = false;
            if (const int64_t cap = amdgpu_pin_cap(&lifted); cap >= 0) {
                int64_t pinned = 0, mapped = 0;
                rad_dev_alloc_totals(RAD_MEM_HOST_PINNED, &pinned, nullptr);
                rad_dev_alloc_totals(RAD_MEM_HOST_MAPPED, &mapped, nullptr);
                const int64_t left = std::max<int64_t>(cap - pinned - mapped - still, 0);
                if (left < r) {
                    r = left;
                    *why = fmt("the amdgpu driver's pin cap of %s, of which this process holds %s "
                               "and still pins %s", humanb(cap).c_str(),
                               humanb(pinned + mapped).c_str(), humanb(still).c_str());
                }
            }
#endif
        }
        return r;
    };
    int64_t room = room_with(margin, &limit);
    if (!cfg_.checkpoint_dir.empty()) {
        /* Disk-backed checkpoint store: only the pinned staging ring counts against
         * lockable_bytes / amdgpu_pin_cap; the N slots themselves live in the sparse backing file
         * on disk. */
        const int64_t stage_bytes =
            CheckpointStore::staging_bytes_for(slot, (int)cfg_.checkpoint_staging_slots);
#if !defined(_WIN32)
        if (const int64_t keep = host_reserve_for_floor(stage_bytes, room, margin); keep < margin) {
            const int64_t wider = room_with(keep, &limit);
            gave_way = fmt("; the host reserve gave back %s of its %s for the %d-slot staging ring, "
                           "holding %s", humanb(margin - keep).c_str(), humanb(asked).c_str(),
                           (int)cfg_.checkpoint_staging_slots, humanb(keep).c_str());
            room = wider;
        }
#endif
        if (room < stage_bytes) {
            cfg_.checkpoint_slots = 0;
            decide("--checkpoint-slots", "0",
                   fmt("the host cannot pin the %s staging ring for --checkpoint-dir %s: %s%s",
                       humanb(stage_bytes).c_str(), cfg_.checkpoint_dir.c_str(),
                       limit.c_str(), gave_way.c_str()));
            RAD_WARN("checkpoint slots: the host cannot pin the %s staging ring for "
                     "--checkpoint-dir %s: %s%s. Every prefix hit on this model prefills from the "
                     "start.", humanb(stage_bytes).c_str(), cfg_.checkpoint_dir.c_str(),
                     limit.c_str(), gave_way.c_str());
            return RAD_OK;
        }
        const int64_t want = checkpoint_slots_want(*pol, cfg_.max_seqs, ctx, interval);
        const int64_t stride = align_up(slot, DirectFile::alignment());
        int64_t chosen = want;
        if (stride > 0 && chosen > INT64_MAX / stride) chosen = INT64_MAX / stride;
        std::string bound;
        struct statvfs stv{};
        if (::statvfs(cfg_.checkpoint_dir.c_str(), &stv) == 0 && stv.f_frsize > 0) {
            const uint64_t avail = (uint64_t)stv.f_bavail > UINT64_MAX / (uint64_t)stv.f_frsize
                                       ? UINT64_MAX
                                       : (uint64_t)stv.f_bavail * (uint64_t)stv.f_frsize;
            const int64_t half_avail = (int64_t)std::min<uint64_t>(avail / 2, (uint64_t)INT64_MAX);
            const int64_t disk_cap = stride > 0 ? half_avail / stride : 0;
            if (disk_cap < chosen) {
                chosen = disk_cap;
                bound = fmt("; %lld wanted, held to half of free disk space in %s (%s)",
                            (long long)want, cfg_.checkpoint_dir.c_str(),
                            humanb(half_avail).c_str());
            }
        }
        cfg_.checkpoint_slots = chosen;
        const int64_t per_seq = pol->held(ctx, interval) + 1;
        const std::string need =
            fmt("%lld a sequence for --max-num-seqs %lld: %s keeps %lld for a %lld-token session "
                "at a %lld-token interval, and one more for a running turn", (long long)per_seq,
                (long long)cfg_.max_seqs, pol->name(), (long long)(per_seq - 1), (long long)ctx,
                (long long)interval);
        decide("--checkpoint-slots", std::to_string(chosen), need + bound + gave_way);
        if (chosen == 0) {
            RAD_WARN("checkpoint slots: --checkpoint-dir %s has no room for one %s snapshot of %s",
                     cfg_.checkpoint_dir.c_str(), what, humanb(stride).c_str());
            return RAD_OK;
        }
        RAD_INFO("checkpoint slots: auto: %lld %s snapshot(s) of %s in %s (%s on disk, %s pinned "
                 "staging); %s%s%s", (long long)chosen, what, humanb(slot).c_str(),
                 cfg_.checkpoint_dir.c_str(), humanb(stride * chosen).c_str(),
                 humanb(stage_bytes).c_str(), need.c_str(), bound.c_str(), gave_way.c_str());
        return RAD_OK;
    }
#if !defined(_WIN32)
    const int64_t floor_bytes =
        slot > INT64_MAX / std::max<int64_t>(floor_slots, 1) ? INT64_MAX : floor_slots * slot;
    if (const int64_t keep = host_reserve_for_floor(floor_bytes, room, margin); keep < margin) {
        /* The host has the bytes, but the reserve stood between them and a store that works.
         * Take back exactly the shortfall and say so; a host that cannot pin the floor even
         * then still gets the honest warning below. */
        const int64_t wider = room_with(keep, &limit);
        gave_way = fmt("; the host reserve gave back %s of its %s for the floor of %lld "
                       "snapshot(s), holding %s", humanb(margin - keep).c_str(),
                       humanb(asked).c_str(), (long long)floor_slots, humanb(keep).c_str());
        room = wider;
    }
#endif
    const int64_t total = meminfo_bytes("MemTotal");
    const int64_t share = total > 0 ? total / 8 : room;
    const CheckpointSlots c = checkpoint_slots_auto(*pol, cfg_.max_seqs, ctx, interval, slot,
                                                    share, room);
    cfg_.checkpoint_slots = c.slots;

    const std::string need =
        fmt("%lld a sequence for --max-num-seqs %lld: %s keeps %lld for a %lld-token session at "
            "a %lld-token interval, and one more for a running turn", (long long)c.per_seq,
            (long long)cfg_.max_seqs, pol->name(), (long long)(c.per_seq - 1), (long long)ctx,
            (long long)interval);
    std::string bound;
    if (c.bound == CheckpointSlots::Bound::Share)
        bound = fmt("; %lld wanted, held to an eighth of host memory (%s); --checkpoint-slots N "
                    "sets more", (long long)c.want, humanb(share).c_str());
    else if (c.bound == CheckpointSlots::Bound::Room)
        bound = fmt("; %lld wanted, held to what the host can pin: %s", (long long)c.want,
                    limit.c_str());
#if defined(_WIN32)
    // A private grant can still reduce a positive choice. Only the caller
    // knows the final count after checking it against the live slot size.
    if (card_store_ && c.slots > 0) return RAD_OK;
#endif
    decide("--checkpoint-slots", std::to_string(c.slots), need + bound + gave_way);
    if (c.slots == 0) {
        RAD_WARN("checkpoint slots: the host cannot pin one %s snapshot of %s: %s%s. Every prefix "
                 "hit on this model prefills from the start. Free host memory, or lower "
                 "--host-pool-mib, --prefix-cache-mib or --host-headroom-mib", what,
                 humanb(slot).c_str(), limit.c_str(), gave_way.c_str());
        return RAD_OK;
    }
    const std::string line =
        fmt("checkpoint slots: auto: %lld %s snapshot(s) of %s in pinned host memory (%s), none of "
            "it on the card%s; %s%s%s", (long long)c.slots, what, humanb(slot).c_str(),
            humanb(slot * c.slots).c_str(), stored.c_str(), need.c_str(), bound.c_str(),
            gave_way.c_str());
    if (c.slots < floor_slots || c.bound == CheckpointSlots::Bound::Room) RAD_WARN("%s", line.c_str());
    else RAD_INFO("%s", line.c_str());
    return RAD_OK;
}


/* ================================================================== start */
/* Engines of one process start side by side (docs/MULTIMODEL.md §8), but the first steps share
 * process-wide state: the plugin set's first load, kernel selection and instance init against the
 * shared registry, the fleet's grant. Those run one engine at a time; the weight load, the long
 * part, runs beside other engines'. */
static std::mutex g_bringup_mu;

void Engine::seal_base_weights() {
    /* Base weights remain reconstructible from their container when not merged in place.
     * In-place --lora-merge mutates weights directly and must not be sealed or container-refilled,
     * since live unpark promotion and sealed host copies assume immutable base weight bytes. */
    if (cfg_.lora.merge != LoraConfig::kMergeOff) return;
    for (auto& r : ranks_)
        if (char* base = static_cast<char*>(r->pools.weights().base())) {
            dev_page_seal(base);
            if (file_) dev_page_refilled(base);
        }
}

/* B-03: the bring-up's phase lines; startup_begin_ns_ is the `at` clock. */
void Engine::phase_done(const char* what, uint64_t since_ns) const {
    RAD_INFO("%s", startup_phase(what, since_ns, startup_begin_ns_, rad_mono_ns()).c_str());
#if defined(_WIN32)
    (void)brl::brt::flush_startup_log();
#endif
}

std::string Engine::at_now() const { return startup_at(startup_begin_ns_, rad_mono_ns()); }

#if defined(_WIN32)
/* Private entry only. A later binding must hold the provisional engine owner
 * before calling, including through link probing and sampler declaration. */
int Engine::start_card(brl::brt::CardPlacementSink& sink) {
    ++card_observation::starts;
    static brl::brt::detail::CardSplitProcess process;
    if (!process.enter(sink.routed_weights_ceiling_mib.has_value())) return RAD_E_STATE;
    if (card_attempt_ || !ranks_.empty() || cards_claimed_ || plan_cap_) return RAD_E_STATE;
    CardAttempt attempt(sink, cfg_);
    if (attempt.routed_weights_ceiling_mib) {
        const char* debug = std::getenv("BRILLIANCE_DEBUG_WEIGHTS_MIB");
        if (*attempt.routed_weights_ceiling_mib <= 0 || attempt.selected_device < 0 ||
            attempt.selected_bdf.empty() || (debug && *debug) ||
            !brl::brt::detail::card_split_controls(attempt.requested)) return RAD_E_UNSUPPORTED;
    }
    struct Clear {
        Engine& e;
        ~Clear() { e.card_attempt_ = nullptr; }
    } clear{*this};
    card_attempt_ = &attempt;
    const int rc = start_impl();
    /* Exclude weights-only starts. Bind this session before serve() initializes
     * the scheduler and starts producers, as for the private trial. */
    if (rc == RAD_OK && card_store_) sched_.enable_independent_completions();
    return rc;
}

int Engine::start() {
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
    namespace rt = brl::brt;
    {
        std::lock_guard lock(rt::thread_launch_mu);
        if (rt::thread_consumed) {
            RAD_ERR("W5 launch consumed. Another engine requires a fresh process");
            return RAD_E_STATE;
        }
        if (!rt::thread_order.empty()) {
            rt::thread_consumed = true;  // no in-process retry, including early failure
            auto* host = rt::process_host();
            auto* const images = rt::rank_images::active.load();
            const bool paired = rt::thread_inputs && images &&
                rt::thread_inputs->matches(cfg_, rt::thread_order) && images->prepared(cfg_.radiance_home);
            if ((rt::thread_inputs || images) && !paired) return RAD_E_STATE;
            if (!host || host->state() != rt::State::Running || host->open_sessions() ||
                !host->view()->reservations.empty() || !rt::attempt_monitor::installed() ||
                rt::attempt_monitor::failed() || !ranks_.empty() || owner_ <= 0 || cards_claimed_ ||
                card_attempt_ || card_store_ || card_run_ || plan_cap_ || threaded_ || ppc_ || broker_ ||
                cfg_.tp != static_cast<int>(rt::thread_order.size()) || cfg_.process_per_card ||
                cfg_.ppc_rank != -1 || cfg_.plan_only || cfg_.plan_estimate_bus != -1 ||
                cfg_.pipe_remote_drafter || cfg_.vram_claim || cfg_.kv_reserve ||
                cfg_.debug_graph || cfg_.kld() || cfg_.calib() || cfg_.diagnose_mode() ||
                cfg_.autodiagnose_mode() || cfg_.profile_ops || !cfg_.model.ends_with(".rad") ||
                !cfg_.weight_sidecar.empty() || !cfg_.draft_model.empty() || cfg_.copyless_residents ||
                cfg_.handoff_pool_mib || cfg_.handoff_p2p_mib || !cfg_.prefill_model.empty() ||
                cfg_.kv_host_tokens || cfg_.prefix_cache_mib || !cfg_.prefix_cache_save.empty() ||
                cfg_.kv_resident || cfg_.kv_streams || !cfg_.checkpoint_dir.empty() ||
                cfg_.lora.enabled() || !cfg_.ngram_share_dir.empty() || cfg_.control_vector_slots ||
                cfg_.control_vector != "disabled" || !cfg_.control_vector_file.empty() ||
                cfg_.max_ctx <= 0 || cfg_.max_seqs <= 0 || cfg_.max_tok <= 0 ||
                cfg_.max_seqs > INT64_MAX / cfg_.max_ctx || cfg_.checkpoint_interval < 0 ||
                cfg_.checkpoint_slots < -1 || cfg_.n_spec < -1 || !card_pool_sizes(cfg_) ||
                (!paired && (cfg_.expert_ram_mib || cfg_.weights_file_relayout || cfg_.weights_disk_tier)) ||
                cfg_.gpu_headroom_mib < 0 ||
                cfg_.gpu_headroom_mib > INT64_MAX / kMiB || cfg_.gpu_memory_mib < 0 ||
                std::getenv("RADIANCE_PIPE_STAGE") || std::getenv("RADIANCE_OP_ORACLE") ||
                std::getenv("RADIANCE_OP_REPEAT") || std::getenv("RADIANCE_CPU_TAIL") ||
                std::getenv("BRILLIANCE_DEBUG_WEIGHTS_MIB") || std::getenv(ppc::kEnvRank) ||
                std::getenv("BRILLIANCE_PPC_SEAM") ||
                !rt::threaded_proof::process_lifecycle().verify_before_admit_live(
                    static_cast<int>(rt::thread_order.size())).ok() ||
                device_is_host() ||
                VMem::supported() || !rt::RankEngine::empty()) {
                RAD_ERR("W5 requires an isolated, ordinary HIP threaded text load with verified job containment");
                return RAD_E_UNSUPPORTED;
            }
            for (const auto& item : cfg_.card_headroom_mib)
                if (item.second < 0 || item.second > INT64_MAX / kMiB) return RAD_E_INVAL;
            if (rt::thread_inputs && (!rt::thread_inputs->intact() ||
                                      !rt::rank_inputs::detail::layout(cfg_))) return RAD_E_STATE;
            threaded_ = std::make_shared<rt::RankEngine>(*host, owner_, std::move(rt::thread_order));
            threaded_->inputs = std::exchange(rt::thread_inputs, nullptr);
        }
    }
    if (threaded_) {
        if (!threaded_->hold.provision() || !threaded_->file.acquire(os::widen(cfg_.model)))
            return RAD_E_STATE;
        const int status = start_impl();
        if (status != RAD_OK) return status;
        if (stop_requested_.load() || !threaded_->check_usage() || !threaded_->hold.start())
            return RAD_E_CANCELLED;
        threaded_->ready = true;
        sched_.enable_independent_completions();
        return RAD_OK;
    }
#endif
    return card_attempt_ ? RAD_E_STATE : start_impl();
}

int Engine::start_impl() {
#else
int Engine::start() {
#endif
    EngineScope es(owner_, cfg_.served_model_name.c_str());
#if defined(_WIN32)
    // Private proof drivers already own their sessions. Normal product starts,
    // including partial opens and PPC workers, keep one per Engine.
    if (!threaded_ && !card_attempt_ && !runtime_session_.open(owner_)) return RAD_E_STATE;
    /* Brilliance (BRT W2 T3): a --plan-only start that writes plan figures keeps the plan settings
     * it was given, before bring-up resolves or fits any of them, for its optional plan report.
     * Only the reported settings are kept: no identity string, no Config::given text, no
     * credential (the report takes the identity and the sources from the effective settings). */
    plan_cap_.reset();
    if (card_attempt_) {
        if (!brl::brt::detail::card_settings_supported(cfg_, card_attempt_->allow_qwen_prefix) ||
            (card_attempt_->allow_qwen_prefix &&
             cfg_.n_spec != (brl::brt::detail::card_mtp_prefix(cfg_) ? 2 : -1)) || cfg_.debug_graph ||
            cfg_.devices.size() > 1 || ppc_ || broker_ || cfg_.calib() || cfg_.diagnose_mode() ||
            cfg_.autodiagnose_mode() || cfg_.kv_host_tokens || !cfg_.prefix_cache_save.empty() ||
            cfg_.max_tok <= 0 || cfg_.n_spec < -1 || cfg_.checkpoint_interval < 0 ||
            cfg_.ngram_placement == TablePlacement::Ram || card_attempt_->selected_device < -1 ||
            (!cfg_.devices.empty() && (cfg_.devices.front() < 0 ||
                (card_attempt_->selected_device >= 0 && cfg_.devices.front() != card_attempt_->selected_device))) ||
            cfg_.checkpoint_slots < -1 || cfg_.copyless_residents || !cfg_.weight_sidecar.empty() ||
            !cfg_.draft_model.empty() || fit_ram_store(cfg_) || cfg_.max_ctx <= 0 ||
            cfg_.max_seqs <= 0 || cfg_.max_seqs > INT64_MAX / cfg_.max_ctx ||
            !card_pool_sizes(cfg_) || device_is_host() ||
            card_attempt_->selected_bus < 0 || card_attempt_->selected_bus > 255) {
            RAD_ERR("W3 placement requires an isolated one-card text engine with supported tiers");
            return RAD_E_UNSUPPORTED;
        }
    } else if (cfg_.plan_only) {
        const char* figures = std::getenv(ppc::kEnvPlanFigures);
        if (figures && *figures) {
            try {   /* optional: a failure here only leaves the report out */
                auto cap = std::make_shared<brl::brt::PlanCapture>();
                cap->estimate = cfg_.plan_estimate_bus >= 0;
                cap->selected_bus = cfg_.plan_estimate_bus;
                cap->profile_label = cfg_.plan_profile_label;
                cap->requested = brl::brt::detail::settings_facts(cfg_);
                cap->requested.model.clear();
                cap->requested.revision.clear();
                cap->requested.served_name.clear();
                cap->requested.given.clear();
                cap->requested_known = true;
                plan_cap_ = std::move(cap);
            } catch (...) {
                plan_cap_.reset();
            }
        }
    }
#endif
    /* Brilliance (0.4.2): the 2xTP2 pipeline prototype's refusals that need nothing loaded, before
     * anything is (Engine::pipe_role repeats them and opens the link once serving). */
    {  // PP2XTP2: Brilliance
        const char* st = std::getenv("RADIANCE_PIPE_STAGE");
        const char* rq = std::getenv("RADIANCE_PIPE_REQUIRED");
        const char* pc = std::getenv("BRILLIANCE_PPC");
#if defined(_WIN32)
        if (card_attempt_) {
            card_attempt_->pipeline = st || (rq && *rq && std::strcmp(rq, "0") != 0);
            if (card_attempt_->pipeline || (pc && *pc && std::strcmp(pc, "0") != 0))
                return RAD_E_UNSUPPORTED;
        }
#endif
        if ((!st || !*st) && rq && *rq && std::strcmp(rq, "0") != 0) {
            RAD_ERR("pipeline prototype: this profile is a pipeline's (RADIANCE_PIPE_REQUIRED) and no "
                    "stage was given. Start both stages with the Brilliance pipeline command (see SERVER.md)");
            return RAD_E_INVAL;
        }
        if (st && *st && ((pc && std::strcmp(pc, "1") == 0) || cfg_.process_per_card || cfg_.chunk_slices != 0 ||
                          cfg_.prefix_cache_mib > 0)) {
            /* prefix-cache-mib: a host-tier restore finishes on its own clock (Scheduler's
             * poll_restores), so the two stages could admit the restored request at different
             * steps, and the last stage's step would then differ from the first's plan. */
            RAD_ERR("pipeline prototype: RADIANCE_PIPE_STAGE=%s is refused with %s", st,
                    cfg_.chunk_slices != 0     ? "--chunk-slices"
                    : cfg_.prefix_cache_mib > 0 ? "prefix-cache-mib (the host tier's restores finish on each stage's own clock)"
                                                : ppc::refusal(ppc::Refuse::PipelineStart).text);
            return RAD_E_INVAL;
        }
    }
    std::unique_lock<std::mutex> bringup(g_bringup_mu);
    bringup_lk_ = &bringup;
    struct Forget { std::unique_lock<std::mutex>*& p; ~Forget() { p = nullptr; } } forget{ bringup_lk_ };
    startup_begin_ns_ = rad_mono_ns();
#if defined(_WIN32)
    RAD_INFO("startup: checking devices");
    (void)brl::brt::flush_startup_log();
#endif
    std::vector<int> devs;
    std::string inventory;
    std::string devnote;
    /* Rank tags on log lines from here on (see LogRank). Never clear once enabled in a
     * multi-model fleet so a TP1 model load does not drop rank tags from a running TP>1 model. */
    if (cfg_.tp > 1) log_rank_tags(true);

    std::vector<std::string> dev_names;
    bool allow_explicit_igpu = false;
    for (int d : cfg_.devices)
        if (dev_integrated(d)) allow_explicit_igpu = true;
    int s = usable_devices(&devs, &inventory, &devnote, &dev_names,
                           cfg_.devices.empty() ? -1 : cfg_.devices.front(),
                           false, allow_explicit_igpu);
    /* Before any refusal, so a failed startup's report still identifies the cards. */
    identify_devices(dev_names);
    if (!devnote.empty()) RAD_WARN("device: %s", devnote.c_str());
    devnote_ = devnote;
    if (s < 0) { RAD_ERR("no usable device"); return s; }

    if (!cfg_.devices.empty()) {
        /* The fleet's choice, rank i on devices[i]; each must be a usable card. */
        for (int d : cfg_.devices)
            if (std::find(devs.begin(), devs.end(), d) == devs.end()) {
                RAD_ERR("card %d is not usable here [%s]", d, inventory.c_str());
                return RAD_E_DEVICE;
            }
        devs = cfg_.devices;
    }
    /* Brilliance, PPC-1 (ppc4-engine): a job's rank process holds one rank on the one card it
     * sees (the supervisor set HIP_VISIBLE_DEVICES), and meets the other ranks at the job's
     * agreements (core/ppc/ctl.h). */
    const bool ppc_child_ = cfg_.ppc_rank >= 0;
    if (ppc_child_) RAD_TRY(ppc_link_start());
    /* Taken by the first engine to start, whether or not it runs a host check: after it, the reading
     * would count this engine's memory as the next one's allowance. */
    if (ppc::Ctl* job = ppc::link_ctl()) {
        const BeforeStart before = job->rank() == 0 ? job->ledger_take_before() : BeforeStart{};
        if (ppc_) start_allowance_.before = before;
    } else {
        start_allowance_.before = process_before_start.take();
    }
#if defined(_WIN32)
    // Hold across planning AND allocation, including the part after bringup.unlock().
    // A second server must see this load's real footprint in Windows Available.
    brl::brt::LoadReservation load;
    if (!cfg_.plan_only && !cfg_.debug_graph && !device_is_host()) {
        DWORD error = ppc_follower() ? ERROR_SUCCESS : load.claim();
        bool granted = error == ERROR_SUCCESS;
        RAD_TRY(ppc_agree_all_true("host.load.claim", &granted));
        if (granted && ppc_) {
            if (ppc_follower()) error = load.join();
            granted = error == ERROR_SUCCESS;
            RAD_TRY(ppc_agree_all_true("host.load.join", &granted));
        }
        if (!granted) {
            if (error == ERROR_ALREADY_EXISTS)
                RAD_ERR("host admission: another Brilliance process is loading a model. "
                        "Retry after that load finishes so Windows can report its RAM use.");
            else if (error == ERROR_ACCESS_DENIED)
                RAD_ERR("host admission: another Brilliance load is in progress under a different Windows "
                        "account, and this account may not wait on its startup reservation "
                        "(Global\\Brilliance.HostLoad.v1). Retry after that load finishes. If no other "
                        "Brilliance is running, another program holds that name.");
            else if (error)
                RAD_ERR("host admission: cannot reserve Windows model startup (error %lu). "
                        "Check for a competing load or access restrictions.", error);
            else
                RAD_ERR("host admission: another PPC rank could not reserve model startup");
            return RAD_E_STATE;
        }
    }
#endif
    const int n_local = ppc_child_ ? 1 : cfg_.tp;
    if ((int)devs.size() < n_local) {
        RAD_ERR("--tp %d needs %d devices of one GPU family; %zu are usable [%s]",
                cfg_.tp, n_local, devs.size(), inventory.c_str());
        return RAD_E_DEVICE;
    }
    pair_ranks_with_links(&devs);
    /* The machine before the model: a refusal here costs a second, after the load it costs the
     * load. */
#if defined(_WIN32)
    if (auto* card = card_attempt_) {
        const int device = devs.front();
        const auto it = std::find_if(dev_ids_.begin(), dev_ids_.end(),
                                     [device](const DevId& id) { return id.device == device; });
        if (it == dev_ids_.end() || it->integrated || device_is_host()) return RAD_E_DEVICE;
        const int bus = brl::brt::read_card(it->bdf).bus;
        if (bus < 0 || it->bdf[8] > '1' ||
            !brl::brt::card_selection_matches(card->selected_device, card->selected_bus, card->selected_bdf,
                                             device, bus, it->bdf)) return RAD_E_DEVICE;
        for (const auto& id : dev_ids_)
            if (id.device != device && brl::brt::read_card(id.bdf).bus == bus) return RAD_E_DEVICE;
        card->device = device;
        card->bdf = it->bdf;
    }
#endif
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
    if (threaded_) {
        std::vector<brl::brt::RankSession::Binding> selected;
        if (n_local != static_cast<int>(threaded_->bdfs.size()) || ppc_child_ ||
            (cfg_.devices.empty() && !cfg_.card_headroom_mib.empty())) return RAD_E_STATE;
        for (int i = 0; i < n_local; ++i) {
            const auto& bdf = threaded_->bdfs[i];
            int hits = 0;
            for (const auto& id : dev_ids_) {
                if (id.device != devs[i]) continue;
                if (id.integrated || id.bdf != bdf || ++hits != 1) return RAD_E_DEVICE;
            }
            if (hits != 1 || dev_pci_address(devs[i]) != bdf) return RAD_E_DEVICE;
            selected.push_back({i, devs[i], bdf});
            threaded_->devices[i] = devs[i];
        }
        brl::brt::NativeRankDevices native;
        std::string why;
        threaded_->frozen = brl::brt::RankProbe::freeze(native, selected, &why);
        if (!threaded_->frozen) {
            RAD_ERR("W5 rank identity: %s", why.c_str());
            return RAD_E_DEVICE;
        }
    }
#endif
    RAD_TRY(check_configuration(devs));

    RAD_TRY(read_metadata());
#if defined(_WIN32)
#if defined(BRL_BRT_THREADED)
    if (threaded_ && (!file_ || side_ || ext_ || !threaded_->reader.ready())) return RAD_E_UNSUPPORTED;
#endif
    if (card_attempt_ && (!file_ || side_ || ext_)) return RAD_E_UNSUPPORTED;
#endif
    if (cfg_.max_ctx == 0)
        decide("--max-model-len", std::to_string(meta_.n_ctx_train),
               "the model's training context (--max-model-len 0)");
    /* The vocabulary and the plugins are independent reads of what read_metadata set up (the
     * container's sections or the checkpoint's fields, meta_, cfg_), and each is seconds of file
     * and CPU work: vocab runs on its own thread while the plugin libraries dlopen here, joined
     * before declare, the first step that needs both. A vocab failure is the one reported; an
     * exception crosses back unchanged. */
    int              vocab_st = RAD_OK;
    std::exception_ptr vocab_ex;
    std::thread      vocab_thread;
    bool             vocab_threaded = false;
    try {
        vocab_thread = std::thread([&] {
            EngineScope es(owner_, cfg_.served_model_name.c_str());
            try {
                vocab_st = load_vocab();
            } catch (...) {
                vocab_ex = std::current_exception();
            }
        });
        vocab_threaded = true;
    } catch (const std::system_error&) {
        vocab_st = load_vocab();
    }
    /* The plugin set is loaded once per process; on the host backend no GPU code runs at all.
     * On a GPU backend, every engine binds its own shared Registry to its first card below so
     * engines on different GPU architectures filter device rows independently. */
    if (rad_tools_registry().plugins().empty()) {
        rad_tools_registry().set_code_device(devs[0]);
        /* --debug-graph only declares and prints: no kernel launches, so on the host backend (fake ranks,
         * RADIANCE_HOST_DEVICES) the device rows stay in selection and the table shows what a card would
         * resolve to (a real-geometry declare checked without the cards: tools/hy4flash_ready.py A6). */
        rad_tools_registry().set_no_device_code(device_is_host() && !cfg_.debug_graph);
    }
    int plugins_st = RAD_OK;
    try {
        plugins_st = load_plugins();
    } catch (...) {
        if (vocab_threaded) vocab_thread.join();
        throw;
    }
    if (vocab_threaded) vocab_thread.join();
    if (vocab_ex) std::rethrow_exception(vocab_ex);
    if (vocab_st < 0) return vocab_st;
    if (plugins_st < 0) return plugins_st;
    if (!device_is_host()) {
        const size_t n_ranks = std::min<size_t>((size_t)std::max(cfg_.tp, 1), devs.size());
        reg_->set_code_devices(std::vector<int>(devs.begin(), devs.begin() + (ptrdiff_t)n_ranks));
        const std::string key = rad_machine_key_for(devs[0]);
        const std::string rel = TuneCache::rel_path(key);
        const std::string tune = rad_home_file(cfg_.radiance_home, rel);
        const std::string tune_home = tune.substr(0, tune.size() - rel.size() - 1);
        const int n_tuned = reg_->load_tune(tune_home, key);
        if (n_tuned > 0)
            RAD_INFO("tune cache (card %d): %d row(s) from %s", devs[0], n_tuned, tune.c_str());
    }
    RAD_TRY(demote_call_delimiters());
    {
        /* The loaded libraries in selection order: as --kernels named them, or every library in
         * the home. */
        std::string libs;
        for (const PluginId& p : plugins_.kernels)
            libs += (libs.empty() ? "" : ",") + p.name + (p.version.empty() ? "" : "@" + p.version);
        decide("--kernels", libs.empty() ? "none" : libs,
               cfg_.kernel_hierarchy.empty()
                   ? "every kernel library under --radiance-home, in the loader's order (a reference "
                     "implementation last); architecture plugin " + plugins_.arch_plugin +
                         (plugins_.arch_version.empty() ? "" : "@" + plugins_.arch_version)
                   : "the libraries named, in that order; architecture plugin " + plugins_.arch_plugin +
                         (plugins_.arch_version.empty() ? "" : "@" + plugins_.arch_version));
    }

    ranks_.clear();
    for (int i = 0; i < n_local; ++i) {
        auto r = std::make_unique<Rank>();
        r->index  = ppc_child_ ? cfg_.ppc_rank : i;
        r->device = devs[(size_t)i];
        ranks_.push_back(std::move(r));
    }
    /* A single-rank engine can occupy wave slots on one of a peer engine's collective cards.
     * Claim every engine's cards before it creates any work on them. The backend records the
     * claim before draining outstanding work, so teardown also releases it on a drain failure. */
    cards_claimed_ = true;
    const int cs = rad_dev_cards_claim(devs.data(), n_local, 1);
    if (cs < 0) {
        RAD_ERR("device: the ranks' cards could not be claimed: %s", rad_strerror(cs));
        return cs;
    }

    /* Peer access, measured before selection. Kernels that touch another card's memory constrain
     * device.p2p (rad_types.h); if any pair of the ranks' cards cannot reach each other, they are
     * not selected and a host-memory variant takes the op (or declare names the constraint),
     * rather than an all-reduce faulting or hanging. Every ordered pair is checked, since access is
     * granted one way at a time. --p2p off forces it off; --p2p on refuses to start without it. */
    {
        long long p2p = 1;
        std::string blocked;
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
        if (threaded_) {
            std::vector<int> ordered;
            for (const auto& r : ranks_) {
                if (!r || r->index != static_cast<int>(ordered.size()) || r->device != devs[ordered.size()])
                    return RAD_E_DEVICE;
                ordered.push_back(r->device);
            }
            const auto binding = brl::brt::bind_rank_transport(cfg_, ordered, threaded_->bdfs, dev_ids_,
                                                               dev_pci_address, dev_peer_access);
            if (binding.status != RAD_OK) {
                RAD_ERR("W5 transport: %s", binding.why.c_str());
                return binding.status;
            }
            p2p = binding.p2p;
            blocked = binding.blocked;
        } else
#endif
        for (int i = 0; i < n_local; ++i)
            for (int j = 0; j < n_local; ++j) {
                if (i == j) continue;
                const int a = dev_peer_access(devs[i], devs[j]);
                if (a < 0) {
                    RAD_ERR("device: could not ask whether card %d can reach card %d's memory: %s",
                            devs[i], devs[j], rad_dev_last_error());
                    return a;
                }
                if (a == 0) {
                    p2p = 0;
                    blocked += fmt("%s%d->%d", blocked.empty() ? "" : ", ", devs[i], devs[j]);
                }
            }
        if (cfg_.tp > 1 && cfg_.p2p == RAD_P2P_ON && !p2p) {
            RAD_ERR("device: --p2p on, but the driver reports no peer-to-peer access between cards "
                    "%s. IOMMU settings and the PCIe topology decide this, not radiance; --p2p auto "
                    "serves through host memory instead", blocked.c_str());
            return RAD_E_UNSUPPORTED;
        }
        /* A rank process cannot reach another process's card: host-memory collectives only. */
        if (ppc_child_ && cfg_.p2p == RAD_P2P_ON) {
            RAD_ERR("process-per-card: %s", ppc::refusal(ppc::Refuse::P2pCards).text);
            return RAD_E_UNSUPPORTED;
        }
        const bool forced_off = cfg_.p2p == RAD_P2P_OFF || ppc_child_;
        if (forced_off) p2p = 0;
        reg_->set_device_fact(RAD_FACT_P2P, p2p);
        p2p_measured_ = (int)p2p;
        p2p_blocked_ = blocked;
        if (cfg_.tp > 1)
            decide("--p2p", p2p ? "peer to peer" : "through pinned host memory",
                   p2p ? "the driver reports every pair of the ranks' cards can reach the other's memory"
                   : ppc_child_ ? "one process per card: no process can reach another's card, so none was asked"
                   : forced_off ? "--p2p off"
                                : "the driver reports no peer access between cards " + blocked);
        else
            decide("--p2p", "n/a", "one rank: no collective crosses a card");
        if (cfg_.tp > 1) {
            if (p2p) RAD_INFO("device: the %d cards reach each other's memory directly (peer to "
                              "peer)", cfg_.tp);
            else if (ppc_child_)
                RAD_INFO("device: one process per card: the collectives exchange through pinned host "
                         "memory; whether the driver would let the cards reach each other directly was "
                         "not asked, as each process sees one card");
            else if (forced_off)
                RAD_INFO("device: --p2p off: the collectives exchange through pinned host memory%s",
                         blocked.empty() ? " although the driver reports peer-to-peer access"
                                         : "");
            else RAD_WARN("device: no peer-to-peer access between cards %s. The collectives "
                          "exchange through pinned host memory instead, and a kernel that needs "
                          "peer access (device.p2p == 1) is not selected; if nothing else "
                          "implements its op, startup stops below naming it. IOMMU settings and "
                          "the PCIe topology decide this, not radiance", blocked.c_str());
        }
    }

    /* Brilliance: each rank's card, as this process sees it. A rank process says its own, so the
     * lines of a process-per-card job and of one process can be compared. */
    {
        std::string held;
        for (const auto& r : ranks_)
            if (const std::string a = dev_pci_address(r->device); a.size() > 7)
                held += fmt("%srank %d holds PCI bus %ld (%s)", held.empty() ? "" : ", ", r->index,
                            std::strtol(a.c_str() + a.find(':') + 1, nullptr, 16), a.c_str());
        if (!held.empty()) RAD_INFO("device: %s", held.c_str());
    }

    /* Brilliance (0.4.0, GitHub #5): the cards' host links, before anything is placed on them. */
#if defined(_WIN32)
    // The private planning observer never measures transfer speed. In
    // particular it must not issue speculative copies before declaration.
    if (!card_attempt_ && !threaded_)
#endif
    {
        RAD_TRY(link_probe_run());
    }

    /* Brilliance (issue #22): a start that runs out of VRAM on cards other processes use names
     * them and what to do, beside the failing allocation's own message. Declare precedes the budget
     * reading, so take a fresh reading only if it fails with out of memory. */
    auto others_on_nomem = [&](StartupStatus status, bool declaring = false) {
        const int st = status.code;
        if (st != RAD_E_NOMEM || !status.vram_shortfall || (!declaring && vram_others_read_.empty()))
            return st;
        std::vector<int> cards;
        std::vector<std::string> bdfs;
        for (auto& rr : ranks_) {
            cards.push_back(rr->device);
            bdfs.push_back(dev_pci_address(rr->device));
        }
        const std::string hint = declaring
            ? vram_others_nomem_hint(status, cards, bdfs, read_vram_holders(bdfs))
            : vram_others_nomem_hint(status, cards, bdfs, vram_others_read_);
        if (!hint.empty()) RAD_ERR("%s", hint.c_str());
        return st;
    };
    {
        const uint64_t t = rad_mono_ns();
#if defined(_WIN32)
        if (card_attempt_) ++card_observation::declarations;
#endif
        const int ds = declare();
        RAD_TRY(others_on_nomem({ds, ds == RAD_E_NOMEM}, /*declaring=*/true));
        phase_done("declare", t);
    }
    /* Brilliance, PPC-1 (ppc4-engine): the same program and kernels on every rank (CO8). */
    RAD_TRY(ppc_agree_program());
    RAD_TRY(rows_open());

    /* --debug-graph stops here: everything it prints is known after declare, and it must work on
     * a machine where the model does not fit. */
    if (cfg_.debug_graph) return RAD_OK;

    /* Before anything is placed or loaded, so serving at reference speed is refused up front. */
    RAD_TRY(rad_gate_reference_kernels(ranks_[0]->program, cfg_.accept_reference_kernels, "serve"));
    {
        /* Selection summary for the report: op bands served per library, and the attention rows by
         * name (the family whose choice varies with card, head width and context). */
        std::map<std::string, int> by_lib;
        std::set<std::string> attn;
        for (const OpInfo& op : ranks_[0]->program.ops)
            for (const Band& b : op.bands)
                for (int dm = 0; dm < RAD_N_DOMAINS; ++dm) {
                    const KernelRow* row = b.dom[dm].row;
                    if (!row || !row->info) continue;
                    ++by_lib[row->plugin + (dm == RAD_DOMAIN_HOST ? " (host)" : "")];
                    if (row->info->family && !std::strcmp(row->info->family, "attn"))
                        attn.insert(op.op + " -> " + row->info->name);
                }
        std::string libs, rows;
        for (const auto& [lib, n] : by_lib) libs += fmt("%s%s %d", libs.empty() ? "" : ", ", lib.c_str(), n);
        for (const std::string& a : attn) rows += (rows.empty() ? "" : "\n") + a;
        decide("kernel selection", libs.empty() ? "none" : libs + " op bands",
               rows.empty() ? std::string() : "attention:\n" + rows);
    }
    {
        /* The vocab projection's row per M band (device domain), and the rows registered for it
         * that no band selected, so an opt-in row that is registered but inactive (the WMMA row's
         * priority sits below the scalar row's by default) is visible rather than implied. */
        std::set<const KernelRow*> used;
        std::string bands_s;
        for (const OpInfo& op : ranks_[0]->program.ops) {
            if (op.op != "logits_gemm") continue;
            for (const Band& b : op.bands) {
                /* Labelled by declared op index: a drafter head's logits_gemm is its own op. */
                const KernelRow* row = b.dom[RAD_DOMAIN_DEVICE].row;
                bands_s += fmt("%s%s (op #%d) -> %s", bands_s.empty() ? "" : "\n", b.span.c_str(), (int)op.index,
                               row && row->info ? fmt("%s (%s, prio %d)", row->info->name,
                                                      row->plugin.c_str(), row->info->priority).c_str()
                                                : "none");
                if (row) used.insert(row);
            }
        }
        std::string idle;
        if (const auto* rows = reg_->rows_for("logits_gemm"))
            for (const KernelRow* r : *rows)
                if (r->info && !used.count(r) && !bands_s.empty() &&
                    r->info->domain == RAD_DOMAIN_DEVICE && reg_->row_runs_on_device(*r)) {
                    /* Only flag the opt-in as inactive where it lost on priority to a scalar row. */
                    bool wmma = false;
                    if (std::strstr(r->info->name, "wmma"))
                        for (const KernelRow* o : *rows)
                            if (o && o->info && o != r && used.count(o) && o->info->domain == RAD_DOMAIN_DEVICE &&
                                !std::strstr(o->info->name, "wmma") && r->info->priority < o->info->priority)
                                wmma = true;
                    idle += fmt("%s%s (prio %d)%s", idle.empty() ? "" : ", ", r->info->name,
                                r->info->priority, wmma ? " [WMMA opt-in: INACTIVE]" : "");
                }
        if (!bands_s.empty()) {
            RAD_INFO("logits_gemm rows by M band:\n%s%s%s", bands_s.c_str(),
                     idle.empty() ? "" : "\n  registered but not selected: ", idle.c_str());
        }
    }

    {
        const uint64_t t = rad_mono_ns();
        const StartupStatus ps = plan();
        /* Brilliance (ppc6): a --plan-only start leaves the advisor its figures, admitted or not. */
        if (cfg_.plan_only) plan_figures_write(ps.code);
        RAD_TRY(others_on_nomem(ps));
#if defined(_WIN32)
        if (card_attempt_ && !card_attempt_->sink.dense_load_granted()) return RAD_E_STATE;
#endif
        phase_done("plan", t);
    }
    bringup.unlock();
#if defined(_WIN32)
#if defined(BRL_BRT_THREADED)
    if (threaded_ && (stop_requested_.load() || !threaded_->check_usage())) return RAD_E_CANCELLED;
#endif
    if (card_attempt_) ++card_observation::loads;
#endif
    /* Pause active GPU steps around load_weights(), configure_kv(), seed_host_copies(), and
     * step_state_init() so fresh model bring-up's host-pinned KFD maps/unmaps and GPU upload
     * blits never collide with or CWSR-preempt a co-resident model's active compute kernels. */
    {
        const uint64_t t = rad_mono_ns();
        {
            TpCardPause pause(rank_devices());
            RAD_TRY(others_on_nomem(load_weights()));
        }
        phase_done("weights", t);
    }
    // The width of an all-gather must agree even on heterogeneous devices,
    // held by this process or by the job's others.
    bool narrow = true;
    for (const auto& r : ranks_) narrow = narrow && r->sampler.has_compact_traversal();
    if (cfg_.draft_verify_traversal) RAD_TRY(ppc_agree_all_true("sampler.narrow", &narrow));
    if (!narrow)
        for (auto& r : ranks_) r->sampler.disable_compact_traversal();
#if defined(_WIN32)
    if (card_attempt_) {
        if (!card_attempt_->sink.dense_load_granted()) return RAD_E_STATE;
        if (!card_store_) return card_run_ ? RAD_E_STATE : RAD_OK;  // isolated weights only
        // The fixed store bypasses auto sizing. Recheck all remaining pins
        // and metadata before configure_kv, with pools now in the live counts.
        if (card_attempt_->allow_qwen_prefix)
            RAD_TRY(card_prefix_room(card_attempt_->prefix, host_headroom_bytes(), 0, 0, 0, 0));
    }
#endif
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
    if (threaded_ && (stop_requested_.load() || !threaded_->check_usage() ||
                      !file_->check_main(threaded_.get(), brl::brt::RankEngine::main_file)))
        return RAD_E_CANCELLED;
    if (threaded_) {
        const auto peak = threaded_->loader.peak();
        if (!peak || !threaded_->hold.loader_done(peak->new_pageable)) return RAD_E_STATE;
        threaded_->pin_limit -= peak->new_pins();
    }
#endif
    {
        const uint64_t t = rad_mono_ns();
        {
            TpCardPause pause(rank_devices());
            RAD_TRY(others_on_nomem(configure_kv()));
        }
        phase_done("kv", t);
    }
    /* B-03: the per-rank context init, the stagers, the lending and step_state_init below. */
    const uint64_t t_ctx = rad_mono_ns();

    bool stage_logged = false;
    for (auto& r : ranks_) {
        LogRank lr(r->index);
        RAD_TRY(rad_dev_set(r->device));   /* allocates on the current device; see plan() */
        CtxDesc d{};
#if defined(_WIN32)
        d.stage_vision = cfg_.tower_resolved == TablePlacement::Ram && meta_.arch_id &&
                         std::strcmp(meta_.arch_id, "museglimmer") == 0;
#endif
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
        const auto context_pins = threaded_ ? threaded_->pins() : 0;
#endif
        d.program     = &r->program;
        d.rank        = r->index;
        d.slot        = slot_base_ + r->index;
        d.world_size  = cfg_.tp;
        d.device      = r->device;
#if defined(_WIN32)
#if defined(BRL_BRT_THREADED)
        if (threaded_) {
            if (stop_requested_.load() || !threaded_->running() ||
                !threaded_->hold.matches(r->index, r->index, r->device)) return RAD_E_CANCELLED;
            d.card_tables = threaded_->tables[r->index].get();
            if (!d.card_tables) return RAD_E_STATE;
        }
#endif
        if (card_attempt_) {
            if (!card_attempt_->sink.dense_load_granted() || !card_attempt_->sink.declared_tables)
                return RAD_E_STATE;
            d.card_tables = card_attempt_->sink.declared_tables.get();
        }
#endif
        /* PP2XTP2 (hugypufy): The pipeline-parallel prototype (RADIANCE_PIPE_STAGE, arch/common/rad_pipe_relay.h)
         * copies and waits from inside the architecture's step, so its passes are issued live:
         * a recorded pass is replayed without one. */
        if (std::getenv("RADIANCE_PIPE_STAGE")) d.record_passes = false;
        /* Null for all-in-VRAM: the mover never runs and lookup uses WeightInfo::ptr. */
        d.residency   = r->plan.strategy == Strategy::AllVram ? nullptr : r->mover.residency();
        d.arch_step   = arch_step_;
        d.arch_pass_key = arch_pass_key_;
        d.profile_ops = cfg_.profile_ops;
        bind_kv_pools(r->program, [&](int32_t g) { return r->kv.plan(g); }, &d.kv);
        d.registry    = reg_.get();
        {
            TpCardPause pause({ r->device });
            RAD_TRY(r->ctx.init(d));
        }

        /* The mover orders every transfer against the kernels reading its slot via an event on the
         * compute stream (Mover::record_gate), which exists only after Ctx::init. Bound even for a
         * static plan, which may still stage file-tier weights on demand. */
        RAD_TRY(r->mover.bind_compute_stream(r->ctx.stream(), r->ctx.device()));
        r->mover.bind_lane1(r->ctx.lane1_slot());
        // configure_kv cannot predict whether the DMA address checks in
        // bind_compute_stream will succeed. When the mover retained its
        // maintenance stream, KV can use it without opening another queue.
        if (!r->mover.shares_compute_stream())
            r->tierx.borrow_transfer_stream(r->mover.transfer_stream(), r->ctx.stream(),
                                            *r->ctx.lane1_slot());

        /* Seed every resident movable unit's host copy from its slab, so its first demotion is a
         * copyless drop rather than a D2H (all movable experts have a pool slot). After load and
         * after the compute stream is bound, since the copy is ordered on a stream. */
        {
            TpCardPause pause({ r->device });
            RAD_TRY(r->mover.seed_host_copies());
        }

        /* The prefill stager, where the budget made room. Only a step larger than every smaller
         * arena level finds the region unlent, so that is the smallest pass it arms for. */
        if (r->program.arena_stage_bytes > 0 &&
            prefill_stage_armed(cfg_, r->plan.dynamic, !r->arena_levels.empty())) {
            /* The smallest pass is one past every level that lends the ring. The span's shared
             * level does not: it keeps its own place for it, right above its buffers and the
             * guard, wherever that is below the region at the top (stager.h). */
            int64_t top_level = 0;
            r->arena_low_off = -1;
            /* Brilliance (ppc-stager): a static plan binds no level and lends nothing, so every
             * step runs at the full plan and the region at the top is always the ring; the levels
             * only say from what step size staging pays (prefill_stage_static_rows). */
            const bool fixed = !r->plan.dynamic;
            if (fixed) {
                std::vector<int64_t> rows;
                for (const ArenaLevel& lv : r->arena_levels) rows.push_back(lv.rows);
                top_level = prefill_stage_static_rows(rows) - 1;
            } else {
                for (const ArenaLevel& lv : r->arena_levels) {
                    if (lv.rows != arena_span_rows_) { top_level = std::max(top_level, lv.rows); continue; }
                    const int64_t off = (lv.end + kArenaGuard + RAD_ALIGN_UNIT - 1) /
                                        RAD_ALIGN_UNIT * RAD_ALIGN_UNIT;
                    r->arena_low_off = std::min(off, r->program.arena_stage_off);
                }
            }
            char* const base = (char*)r->ctx.arena_base();
            RAD_TRY(r->stager.init(r->program, r->plan, &r->mover,
                                   base + r->program.arena_stage_off,
                                   r->arena_low_off >= 0 ? base + r->arena_low_off : nullptr,
                                   r->program.arena_stage_bytes, top_level + 1));
            /* A static plan's ring stays where it is: arena_on, which places it per step, runs
             * only where levels are lent. */
            if (fixed) r->stager.set_ring(r->stager.ring_full());
            /* Once, from the first rank with a ring (an uneven world's ranks size their own). */
            if (r->stager.enabled() && !stage_logged) {
                stage_logged = true;
                RAD_INFO("prefill staging: a %s ring at the top of the arena; a step of more "
                         "than %lld tokens copies the pooled experts of %zu routed layers onto "
                         "the card up to %d layers ahead of the layers that read them%s",
                         humanb(r->stager.ring_bytes()).c_str(), (long long)top_level,
                         r->stager.n_layers(), (int)PrefillStager::lead(),
                         fixed ? " (--prefill-stage on, a static plan: the ring is kept, not lent; "
                                 "output is bit-identical to reading them in place)"
                               : "");
            } else if (fixed && !r->stager.enabled() && r->index == 0) {
                RAD_INFO("prefill staging: --prefill-stage on, but no routed layer leaves a "
                         "pooled expert to stage; the GEMMs read in place as before");
            }
            /* Brilliance: BRILLIANCE_STAGE_MIN_TOKENS=<n> arms the stager for prompt steps of n
             * tokens and up, below the arming size above: such a step runs at the full plan
             * (Engine::arena_step), whose top is the ring, so its pooled experts are copied onto
             * the card instead of read across the link in place. A workaround for the TP2 hang
             * (win/SUPPORT.md, known issue 1); unset, nothing changes. */
            if (const char* v = std::getenv("BRILLIANCE_STAGE_MIN_TOKENS");
                v && *v && r->stager.enabled()) {
                const long long n = std::atoll(v);
                if (n > 0 && n <= top_level) {
                    stage_min_tok_ = n;
                    r->stager.set_arm_rows(n);
                    if (r->index == 0)
                        RAD_WARN("prefill staging: BRILLIANCE_STAGE_MIN_TOKENS=%lld: a prompt step "
                                 "of %lld tokens or more runs at the full plan and is staged (the "
                                 "default arms above %lld)", n, n, (long long)top_level);
                }
            }
        }
        /* The file stager, wherever a routed expert is on the file tier (static or dynamic plan;
         * such a unit has no other address). Routing-aware reads take this
         * rank's routing reports: the trigger runs after the layer's router on the same stream. */
        RAD_TRY(r->fstager.init(r->program, r->plan, &r->mover,
                                [](void* ud, int32_t layer, int64_t* n) -> const int32_t* {
                                    return ((Ctx*)ud)->route_counts_device(layer, n);
                                },
                                &r->ctx));
        if (r->fstager.enabled() && r->index == 0)
            RAD_INFO("file stager: it covers %zu routed layers (a pool-cached unit of one may "
                     "be read from the container); each pass reads a layer's (up to %s) into one "
                     "of two VRAM buffers before its first expert op, so every step is paced by the drive%s",
                     r->fstager.n_layers(), humanb(r->plan.file_layer_max).c_str(),
                     r->fstager.whole_rows() > 0
                         ? fmt("; a pass of %lld tokens or more reads its layers whole, each "
                               "while the card computes the one before",
                               (long long)r->fstager.whole_rows()).c_str()
                         : "");
        RAD_TRY(r->lstager.init(r->program, r->plan, &r->mover));
        if (r->lstager.enabled() && r->index == 0)
            RAD_INFO("layer stager: it stages %zu dense layer(s) through the two-slot VRAM ring",
                     r->lstager.n_layers());
        {
            OpStager* active[StagerChain::kMax] = {};
            int n_active = 0;
            if (r->stager.enabled())  active[n_active++] = &r->stager;
            if (r->fstager.enabled()) active[n_active++] = &r->fstager;
            if (r->lstager.enabled()) active[n_active++] = &r->lstager;
            if (n_active == 1) {
                r->ctx.set_stager(active[0]);
            } else if (n_active > 1) {
                r->stagers.set(active[0], active[1], active[2]);
                r->ctx.set_stager(&r->stagers);
            }
        }
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
        if (threaded_) {
            const auto now = threaded_->pins();
            if (context_pins < 0 || now < context_pins ||
                !threaded_->hold.context(r->index, now - context_pins)) return RAD_E_STATE;
        }
#endif
    }
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
    if (threaded_ && threaded_->mapped.active() &&
        (!file_ || !threaded_->check_mapping(brl::brt::RankEngine::MapStep::AfterContexts,
                                            ranks_, rank_cfg_, *file_, plugins_))) return RAD_E_STATE;
#endif
    /* Runtime LoRA: the startup adapters, copied into their slots now that every rank's pools
     * have an address and before any step can read them. */
    RAD_TRY(lora_start());

    /* ---- the loan: the cache's idle blocks, lent to the expert slab in place -----------------
     *
     * Here because it needs the cache's carve (the addresses) and the mover's compute stream
     * (which a recall drains). Every rank lends its own pool, same geometry on every card; only a
     * plan that moves units borrows. A strip is one layer's stripe of one lendable group, lent
     * from the top, since a group's top blocks are the top of every layer's stripe. */
    for (auto& r : ranks_) {
        if (!r->heat.enabled()) continue;
        RAD_TRY(rad_dev_set(r->device));
        std::vector<LoanStrip> strips;
        for (const KVGroupPlan& p : r->kv.plans()) {
            if (!r->kv.lendable(p.index) || !p.base) continue;
            const int64_t lbpb = p.layer_bytes_per_block(), stripe = p.layer_stride();
            for (int64_t L = 0; L < p.n_layers; ++L) {
                LoanStrip st;
                st.top = (char*)p.base + L * stripe + p.pool_blocks() * lbpb;
                st.bytes = p.pool_blocks() * lbpb;
                st.unit_bytes = lbpb;
                st.unit_tokens = p.block_size;
                strips.push_back(st);
            }
        }
        RAD_TRY(r->mover.lend_from(Mover::kLendKV, strips));
        if (r->mover.flex_capacity() > 0) lending_ = true;
    }
    /* Brilliance, PPC-1: lending is the job's, where any card's slab can borrow. */
    if (ppc_) RAD_TRY(ppc_agree_any("kv.lending", &lending_));
    /* The next-layer expert prefetch, where one rank's experts sit in a pinned pool for routed GEMMs
     * to read over the link (core/runtime/xprefetch.h). Its stream and ring are in the VRAM budget
     * (xp_device_bytes, Engine::plan). Off under --deterministic, and off over several ranks: there
     * each card keeps most of its experts, a copy saves little, and a pass with the prefetch's
     * stream beside it starts every ordered dispatch about 11 us later (Qwen3.8-Flash-Next at
     * --tp 2, one sequence: 724 ordered starts a pass, 20.5 ms a step against 10.1 without it; four
     * and eight sequences 5 % and 1 % slower with it). */
    if (!cfg_.deterministic && cfg_.tp == 1)
        for (auto& r : ranks_) {
            RAD_TRY(rad_dev_set(r->device));
            uint64_t lo[kXpMaxPools], hi[kXpMaxPools], st[kXpMaxPools];
            const int n = r->mover.pool_ranges(lo, hi, st, kXpMaxPools);
            if (n > 0) {
                r->ctx.xp_open(lo, hi, st, n);
                r->xp_pool_epoch = r->mover.pool_ranges_epoch();
            }
        }
    /* Expert streaming X1 (b): the mover's paced copies go out from the routed layers' marks
     * (Ctx::xp_mark), which recorded passes then carry. Not beside the TP1 prefetch, which rides
     * on the same dispatch. */
    for (auto& r : ranks_)
        if (r->mover.pacing() && r->heat.enabled() && !r->ctx.xp_on()) {
            Rank* rp = r.get();
            r->ctx.set_pace_hook([rp](RadStream cs) { return rp->mover.pace_mark(cs); });
            if (r->index == 0)
                RAD_INFO("expert streaming: promotion copies paced over the routed layers (%s)",
                         r->mover.pace_units() < 0 ? "spread over the pass"
                                                   : fmt("%d a layer", r->mover.pace_units()).c_str());
        }
    if (const char* e = std::getenv("RADIANCE_XS_EARLY_PUBLISH"); e && *e)
        xs_early_publish_ = std::atoi(e) != 0;
    if (!xs_early_publish_) RAD_INFO("expert streaming: landed promotions publish behind the pass (RADIANCE_XS_EARLY_PUBLISH=0)");
    /* The CPU tail (core/runtime/cputail.h): off unless RADIANCE_CPU_TAIL=1, and under
     * --deterministic, since its sums run in another order than the card's and which experts it
     * takes follows the residency. */
    if (const char* ct = getenv("RADIANCE_CPU_TAIL"); ct && atoi(ct) > 0) {
        if (cfg_.deterministic)
            RAD_WARN("RADIANCE_CPU_TAIL is ignored under --deterministic: the CPU tail's rows are "
                     "not bit-identical to the card's");
        else
            for (auto& r : ranks_) {
                RAD_TRY(rad_dev_set(r->device));
                uint64_t lo[kXpMaxPools], hi[kXpMaxPools];
                const int n = r->mover.pool_extents(lo, hi, kXpMaxPools);
                if (n > 0) r->ctx.ct_open(lo, hi, n);
            }
    }
    (void)rad_dev_set(ranks_[0]->device);

    /* The most the cache can hold: the whole carve, including lent blocks (a request reclaims them
     * in the same step). Tokens are the smallest over the full paged groups; a fixed-window group
     * bounds history, not capacity. A runtime-window (RAD_KV_RING) group does hold its sequences'
     * references, so it counts like a full group. /stats and /metrics report the same numbers
     * (kv_tokens_max, radiance:kv_cache_max_tokens). */
    {
        const KVManager& kv = ranks_[0]->kv;
        int64_t bytes = 0, state = 0, tokens = 0;
        /* What a token of context costs a card over every paged group (the attention cache at
         * --kv-cache-dtype plus any other paged group, such as an indexer's keys). */
        double per_tok = 0.0;
        for (const KVGroupPlan& p : kv.plans()) {
            bytes += kv.pool_bytes_carved(p.index);
            if (p.stateful()) state += kv.pool_bytes_carved(p.index);
            if (!p.paged() || (p.kind == RAD_KV_WINDOW && !p.runtime_win) || p.block_size <= 0)
                continue;
            per_tok += (double)p.bytes_per_block / (double)p.block_size;
            const int64_t t = p.n_blocks * p.block_size;
            if (tokens == 0 || t < tokens) tokens = t;
        }
        const int64_t mlen = cfg_.max_ctx > 0 ? cfg_.max_ctx : meta_.n_ctx_train;
        const int64_t lent = lending_ ? ranks_[0]->mover.flex_capacity() : 0;
        if (bytes > 0)
            decide("kv cache",
                   fmt("%s a card: %lld tokens, %.1f sessions at %lld", humanb(bytes).c_str(),
                       (long long)tokens, mlen > 0 ? (double)tokens / (double)mlen : 0.0,
                       (long long)mlen),
                   fmt("%s of it is per-sequence state; %s", humanb(state).c_str(),
                       lent > 0 ? fmt("up to %s is lent to the experts while no request holds it",
                                      humanb(lent).c_str()).c_str()
                                : "nothing is lent: it is all the cache's"));
        if (bytes > 0)
            RAD_INFO("kv: the cache can grow to %s a card -- %lld tokens of context, %.1f sessions at "
                     "%lld, %.2f KiB a token at kv-cache-dtype %s -- with every block it lends the "
                     "experts taken back; %s of that is per-sequence state, and %s",
                     humanb(bytes).c_str(), (long long)tokens,
                     mlen > 0 ? (double)tokens / (double)mlen : 0.0, (long long)mlen,
                     per_tok / 1024.0, cfg_.kv_cache_dtype.c_str(),
                     humanb(state).c_str(),
                     lent > 0 ? fmt("up to %s is lent to the experts while no request holds it",
                                    humanb(lent).c_str()).c_str()
                              : "nothing is lent: it is all the cache's");
    }

    /* ---- the top of the activation arena, lent while steps are small ----------------------
     *
     * One stretch per rank, from the arena top down to the smallest level's end plus a guard. Each
     * level lends everything above its end and guard, stated in bytes from the top. Ranks' plans
     * can differ, so each rank's amounts are its own.
     *
     * The guard (1 MiB) catches a kernel writing past its rows, which would otherwise corrupt a
     * resident expert's weights. */
    arena_rows_.clear();
    bool arena_lends = !ranks_.empty() && !ranks_[0]->arena_levels.empty() && ranks_[0]->heat.enabled();
    /* Brilliance, PPC-1: rank 0's answer is every rank's, as in one process. */
    if (ppc_) {
        const int64_t mine = arena_lends;
        std::vector<int64_t> all((size_t)cfg_.tp);
        RAD_TRY(ppc_->agree_all("arena.lends", &mine, (int64_t)sizeof mine, all.data()));
        arena_lends = all[0] != 0;
    }
    if (arena_lends) {
        int failed = -1;          /* the rank a level would not bind on */
        bool ok = true;
        for (auto& r : ranks_) {
            RAD_TRY(rad_dev_set(r->device));
            r->arena_lent.assign(1, 0);
            const Program& P = r->program;
            const int64_t top = P.arena_bytes;
            for (const ArenaLevel& lv : r->arena_levels) {
                if (arena_test_fail(r->index) || r->ctx.add_level(lv.rows, lv.offset, lv.decl) < 0) {
                    ok = false;
                    failed = r->index;
                    break;
                }
                /* The span's shared level keeps the stager's ring above its buffers: it lends
                 * what is above the ring. */
                const bool ring = lv.rows == arena_span_rows_ && r->arena_low_off >= 0 &&
                                  r->stager.enabled();
                const int64_t edge = ring
                    ? (r->arena_low_off + P.arena_stage_bytes + RAD_ALIGN_UNIT - 1) /
                          RAD_ALIGN_UNIT * RAD_ALIGN_UNIT
                    : (lv.end + kArenaGuard + RAD_ALIGN_UNIT - 1) / RAD_ALIGN_UNIT * RAD_ALIGN_UNIT;
                r->arena_lent.push_back(top > edge ? top - edge : 0);
            }
            if (!ok) break;
            int64_t most = 0;
            for (int64_t b : r->arena_lent) most = std::max(most, b);
            if (most <= 0) continue;
            LoanStrip st;
            st.top = (char*)r->ctx.arena_base() + top;
            st.bytes = most;
            st.unit_bytes = 1;
            st.unit_tokens = 1;
            RAD_TRY(r->mover.lend_from(Mover::kLendArena, { st }));
        }
        (void)rad_dev_set(ranks_[0]->device);
        /* Brilliance, PPC-1: a record names a level by its place in the table, so a level that would
         * not bind on one card is lent on none, and every rank's table must be the same. */
        if (ppc_) {
            int64_t who = failed;
            RAD_TRY(ppc_agree_max("arena.bound", &who));
            ok = who < 0;
            failed = (int)who;
            uint64_t h = ppc::fnv1a(&arena_span_rows_, sizeof arena_span_rows_);
            h = ppc::fnv1a(&cfg_.max_tok, sizeof cfg_.max_tok, h);
            for (const ArenaLevel& lv : ranks_[0]->arena_levels) h = ppc::fnv1a(&lv.rows, sizeof lv.rows, h);
            int other = -1;
            if (ppc_->agree_equal("arena.table", h, &other) < 0) {
                RAD_ERR("process-per-card: rank %d's activation arena has other levels than rank 0's",
                        other);
                return RAD_E_STATE;
            }
        }
        if (ok) {
            arena_rows_.push_back(cfg_.max_tok);
            for (const ArenaLevel& lv : ranks_[0]->arena_levels) arena_rows_.push_back(lv.rows);
            std::string lv;
            for (size_t k = 1; k < arena_rows_.size(); ++k)
                lv += fmt("%s%s while steps are at most %lld tokens",
                          k > 1 ? ", " : "", humanb(ranks_[0]->arena_lent[k]).c_str(),
                          (long long)arena_rows_[k]);
            RAD_INFO("activation arena: lends %s", lv.c_str());
        } else {
            RAD_WARN("activation arena: a level would not bind on rank %d; nothing is lent", failed);
            for (auto& r : ranks_) r->arena_lent.clear();
        }
    }
    /* ---- expert flex: the fleet's free VRAM, lent to the slab (docs/MULTIMODEL.md §6.7) -----
     *
     * In a fleet a tiered model's claim holds the experts the host pool cannot, and the rest are
     * read over the link wherever routing takes them. Memory no model holds can take them
     * instead. Each rank reserves address space for one slot per pooled expert (no VRAM) and lends
     * it from the top down, in bytes, as the step loop backs it (xflex_tick); the fleet takes it
     * back first when it needs room, which costs the slab an address change per unit. */
    xflex_cap_ = 0;
    const bool desktop = cfg_.adaptive_vram_mib > 0;
    if ((broker_ || desktop) && !ppc_ && VMem::supported() && !ranks_.empty() && ranks_[0]->heat.enabled()) {
        /* flex.experts.max-mib bounds the experts' VRAM on a card, the claim's share included;
         * a bound the claim already spends leaves no flex, and no bound (negative) leaves the
         * slab's own ceiling. */
        int64_t cap = desktop ? cfg_.adaptive_vram_mib * (1LL << 20) : broker_->flex_experts_max_bytes();
        if (!desktop && cap > 0) cap = std::max<int64_t>(cap - xflex_claimed_, 0);
        const int64_t g = VMem::granularity();
        if (cap != 0 && g > 0) {
            /* Reserve address space on every rank before registering any kLendFleet strip so a
             * failure on rank > 0 cannot leave a dangling strip on earlier ranks. */
            bool reserved_all = true;
            for (auto& r : ranks_) {
                RAD_TRY(rad_dev_set(r->device));
                const int64_t b = r->mover.lendable_bytes();
                if (b <= 0) { reserved_all = false; break; }
                if (const int st = r->xflex.reserve(align_up(b, g)); st < 0) {
                    RAD_WARN("expert flex: rank %d could not reserve %s of address space: %s (%s); "
                             "the slab keeps its claim", r->index, humanb(b).c_str(),
                             rad_strerror(st), rad_dev_last_error());
                    reserved_all = false;
                    break;
                }
            }
            int64_t ceil = reserved_all ? INT64_MAX : 0;
            if (reserved_all) {
                for (auto& r : ranks_) {
                    RAD_TRY(rad_dev_set(r->device));
                    LoanStrip st;
                    st.top = (char*)r->xflex.base() + r->xflex.size();
                    st.bytes = r->xflex.size();
                    st.unit_bytes = 1;
                    st.unit_tokens = 1;
                    RAD_TRY(r->mover.lend_from(Mover::kLendFleet, { st }));
                    ceil = std::min(ceil, std::min(align_up(r->mover.loan_ceiling(Mover::kLendFleet), g),
                                                   r->xflex.size()));
                }
            }
            if (ceil == INT64_MAX) ceil = 0;
            if (cap > 0) ceil = std::min(ceil, cap / g * g);
            xflex_cap_ = ceil;
            if (ceil > 0 && desktop) {
                // Leave the configured reserve, a minimum safety margin and first-use
                // allocations alone. Step staging already exists by the first poll.
                desktop_reserve_ = std::max(vram_budget_headroom_mib(cfg_, 0), Config{}.gpu_headroom_mib)
                                   * (1LL << 20) + late_lazy_bytes_;
                RAD_INFO("adaptive VRAM: up to %s of movable experts, keeping %s free, "
                         "watching DXGI and dedicated memory", humanb(ceil).c_str(),
                         humanb(desktop_reserve_).c_str());
            } else if (ceil > 0) {
                RAD_INFO("expert flex: the slab may grow by up to %s a card into memory no model of "
                         "the fleet holds, while the model is busy", humanb(ceil).c_str());
            } else {
                for (auto& r : ranks_) {
                    (void)rad_dev_set(r->device);
                    r->xflex.release();
                }
            }
            (void)rad_dev_set(ranks_[0]->device);
        }
        (void)rad_dev_set(ranks_[0]->device);
    }

    if (desktop && !xflex_cap_) {
        RAD_ERR("--adaptive-vram-mib needs movable experts with host copies and a usable "
                "virtual memory reservation. Disable the option for this placement.");
        return RAD_E_UNSUPPORTED;
    }

    /* Immediate recall: when a request needs more cache than is in hand, rank 0's cache calls this
     * from the scheduler between dispatches, with every rank thread parked. Each rank's slab is
     * drained to the affordable loan before the blocks are handed out, and the followers' marks
     * move at once (a tier restore on a follower uses the id rank 0 just chose). */
    if (lending_)
        ranks_[0]->kv.set_reclaim([this](int64_t tokens) -> int {
            if (ppc_) return ppc_take_back(tokens);
            int st = RAD_OK;
            for (auto& r : ranks_) {
                if (rad_dev_set(r->device) < 0) { st = RAD_E_DEVICE; break; }
                st = r->mover.reclaim(Mover::kLendKV, tokens, &r->heat);
                if (st < 0) break;
            }
            if (st >= 0)
                for (size_t i = 1; i < ranks_.size(); ++i) {
                    KVManager& f = ranks_[i]->kv;
                    if (tokens < f.loan_tokens()) (void)f.set_loan(tokens);
                }
            (void)rad_dev_set(ranks_[0]->device);
            return st;
        });

    /* Flex growth (docs/MULTIMODEL.md §6): a request short of blocks asks the fleet for memory no
     * model holds, backs the stripes on every rank, and the followers take the new mark. A
     * refusal is RAD_E_FULL, and the request waits as on a full cache. */
    if (!lending_ && broker_ && ranks_[0]->kv.flex())
        ranks_[0]->kv.set_fleet_reclaim([this](int64_t tokens, bool* waiting_for_fleet) -> int {
            KVManager& k0 = ranks_[0]->kv;
            const int64_t cur = k0.loan_tokens();
            if (tokens >= cur) return RAD_OK;
            /* At least a quarter GiB at a time, so a growing conversation asks rarely; when the
             * fleet cannot spare that, only what the request needs. */
            const int64_t tb = std::max<int64_t>(k0.flex_token_bytes(), 1);
            int64_t to = std::max<int64_t>(0, std::min(tokens, cur - ((int64_t)256 << 20) / tb));
            const std::vector<int> cards = rank_devices();
            if (tp_step_lock_held()) return RAD_E_FULL;
            if (!broker_->flex_grow(cards, (cur - to) * tb)) {
                to = tokens;
                if (!broker_->flex_grow(cards, (cur - to) * tb)) {
                    if (waiting_for_fleet) *waiting_for_fleet = true;
                    return RAD_E_FULL;
                }
            }
            struct Landed { VramBroker* b; ~Landed() { b->flex_done(); } } landed{ broker_ };
            TpCardPause pause(cards);
            for (auto& r : ranks_) {
                int status = rad_dev_set(r->device);
                if (status >= 0) status = r->kv.flex_back(cur, to);
                if (status < 0) {
                    for (auto& q : ranks_)
                        if (rad_dev_set(q->device) < 0 || q->kv.flex_unback_above(cur) < 0)
                            fatal("flex growth rollback failed; retained mappings cannot be reused");
                    (void)rad_dev_set(ranks_[0]->device);
                    return status;
                }
            }
            for (auto& r : ranks_) (void)r->kv.set_loan(to);
            (void)rad_dev_set(ranks_[0]->device);
            return RAD_OK;
        });

#if defined(_WIN32)
    {
        using brl::brt::BrtDeviceSnapshot;
        const auto size_text = [](int64_t n) {
            if (n < 0) return std::string("unknown");
            return n < 1024 ? humanb(n) : fmt("%s (%lld B)", humanb(n).c_str(), (long long)n);
        };
        using KvBacking = BrtDeviceSnapshot::KvBacking;
        BrtDeviceSnapshot::Process process;
        rad_dev_alloc_totals(RAD_MEM_DEVICE, &process.ordinary_live, &process.allocations_since_start);
        process.vmem_committed = rad_dev_vmem_committed();
        RAD_INFO("device allocations: process, all devices (non-atomic): ordinary live %s, "
                 "ordinary allocations since process start %s, VMem committed physical backing %s. "
                 "Direct hipMalloc calls by plugins and driver overhead are outside these counters.",
                 size_text(process.ordinary_live).c_str(),
                 process.allocations_since_start < 0 ? "unknown"
                                                     : std::to_string(process.allocations_since_start).c_str(),
                 size_text(process.vmem_committed).c_str());
        for (const auto& r : ranks_) {
            BrtDeviceSnapshot sample{process, {owner_, r->device}, {r->index}};
            if (owner_ > 0 && r->device >= 0)
                sample.card.tracked = dev_owner_bytes(owner_, r->device);
            if (r->pools.configured()) {
                sample.pools.weights_committed = r->pools.weights().committed();
                sample.pools.kv_committed = r->pools.kv().committed();
                sample.pools.backing = r->pools.kv().elastic() ? KvBacking::Elastic : KvBacking::Ordinary;
            }
            const auto sum = sample.checked_pools();
            RAD_INFO("device ownership: engine %d, device ordinal %d (non-atomic): "
                     "tracked ordinary and VMem %s, rank %d pools committed %s "
                     "(weights %s, %s KV %s). These readings overlap.",
                     sample.card.owner, sample.card.device,
                     sample.card.tracked == 0 ? "0 B (or no entry)" : size_text(sample.card.tracked).c_str(),
                     sample.pools.rank, sum.status == BrtDeviceSnapshot::Status::Known
                         ? size_text(sum.bytes).c_str() : sum.problem(),
                     size_text(sample.pools.weights_committed).c_str(),
                     sample.pools.kv_kind(), size_text(sample.pools.kv_committed).c_str());
        }
    }
#else
    /* What the core allocated, to compare with the card's usage; the difference is the driver's
     * context and code objects and any plugin's own hipMalloc. */
    {
        int64_t dev_bytes = 0, dev_count = 0;
        rad_dev_alloc_totals(RAD_MEM_DEVICE, &dev_bytes, &dev_count);
        int64_t pooled = 0;
        for (auto& r : ranks_)
            pooled += r->pools.weights().committed() + r->pools.kv().committed();
        RAD_INFO("device allocations: %lld totalling %s, of which %s is the two pools -- the rest "
                 "is the activation arena and the step staging. Anything on the card past this is "
                 "the driver or a kernel plugin's own hipMalloc, which this cannot see.",
                 (long long)dev_count, humanb(dev_bytes).c_str(), humanb(pooled).c_str());
    }
#endif

    {
        TpCardPause pause(rank_devices());
        RAD_TRY(step_state_init());
    }

    /* ---- the budget, checked against the card --------------------------------------------
     *
     * Everything is allocated now (pools, arena, step staging, grouped-GEMM weight tables), so the
     * card should have --gpu-headroom-mib plus what the budget kept for later.
     *
     * Too little means memory taken after the budget's reading (another process, a late driver
     * allocation). It comes out of the room a kernel's first launch needs for its code object and
     * scratch, and running out faults inside the HIP runtime.
     *
     * The warning tests the room (free less what is kept for later) against the engine's own
     * first-launch allowance (the flag's default), not free memory against the flag, which would
     * move both sides equally. A short card is warned with the flag value that fixes it.
     *
     * Extra free memory can reflect unused budget or where allocations were backed. Up to
     * 256 MiB of slack (MiB rounding, plugin workspaces) is silent. */
    const int64_t MiB = 1024 * 1024;
    const int64_t allowance = Config{}.gpu_headroom_mib * MiB;
    phase_done("contexts", t_ctx);
    const uint64_t t_settle = rad_mono_ns();
    /* Brilliance: other processes' use of the cards now, read once, at the first card that took
     * less than the budget kept (mem/vram_others.h), to compare with the budget's reading. */
    std::vector<VramHolders> others_now;
    bool others_read = false;
    const VramHolders unknown_holders;
    auto others = [&](size_t ri, bool now) -> const VramHolders& {
        if (!now) return ri < vram_others_read_.size() ? vram_others_read_[ri] : unknown_holders;
        if (!others_read) {
            std::vector<std::string> bdfs;
            for (auto& rr : ranks_) bdfs.push_back(dev_pci_address(rr->device));
            others_now = read_vram_holders(bdfs);
            others_read = true;
        }
        return ri < others_now.size() ? others_now[ri] : unknown_holders;
    };
    bool others_refused = false;
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        auto& r = ranks_[ri];
        const int64_t headroom = vram_budget_headroom_mib(cfg_, ri) * MiB;
        const bool named_headroom = cfg_.card_headroom_mib.count(r->device) != 0;
        const char* reserve_name = named_headroom ? "memory.card-headroom-mib" : "--gpu-headroom-mib";
        LogRank lr(r->index);
        RadDeviceProps props{};
        if (rad_dev_props(r->device, &props) < 0 || props.vram_bytes <= 0) continue;

        /* Both the headroom and the later allocations are still free here: serve() allocates
         * the step staging; the KV tiers' staging and a second lane are built on first use. */
        const int64_t late = late_step_bytes_ + late_lazy_bytes_;
        const int64_t want = headroom + late;
        /* Brilliance (issue #22): on a card whose free reading did not show other processes at the
         * budget read, it still does not: take what they hold beyond it now, read again, off it. */
        int64_t hidden_now = 0;
        if (ri < vram_hidden_.size() && vram_hidden_[ri] > 0) {
            hidden_now = std::max(vram_held_call(props.vram_bytes, props.vram_free, others(ri, true)).hidden,
                                  vram_stayed_);
            RAD_INFO("card %d: other processes hold %s beyond its free reading now (%s at the budget "
                     "read); the check below takes it off the free figure",
                     r->device, humanb(hidden_now).c_str(), humanb(vram_hidden_[ri]).c_str());
        }
        const int64_t got  = std::max<int64_t>(props.vram_free - hidden_now, 0);
        const int64_t room = got - late;
        const std::string asked =
            late > 0 ? fmt("%s (the %s %s and %s kept for the step staging and "
                           "for what is built on first use)", humanb(want).c_str(),
                           humanb(headroom).c_str(), reserve_name, humanb(late).c_str())
                     : fmt("%s %s", humanb(want).c_str(), reserve_name);
        if (room < allowance) {
            const int64_t raise_mib = (allowance - room + MiB - 1) / MiB;
            const int64_t need_head = vram_budget_headroom_mib(cfg_, ri) + raise_mib;
            /* Brilliance: short because another process took the room after the budget read the
             * card (a desktop app with its GPU set to this card, the 11-22 four-card start): stop
             * here naming it, not on the next allocation, which names nobody. */
            const VramSettleVerdict ov = vram_settle_verdict(r->device, dev_pci_address(r->device), room,
                                                             allowance, want - got, need_head,
                                                             others(ri, false), others(ri, true),
                                                             ranks_.size() > 1);
            if (ov.refuse) {
                RAD_ERR("%s", ov.message.c_str());
                others_refused = true;
                continue;
            }
            const std::string fix = vram_budget_settle_fix(cfg_, r->device, props.vram_bytes / MiB,
                                                           need_head, ppc_ ? (size_t)cfg_.tp : ranks_.size());
            RAD_WARN("card %d settled at %s free against %s, which leaves %s for a kernel's first "
                     "launch to load its code object and size its scratch in -- under the %s this "
                     "engine allows for its own. %s %s",
                     r->device, humanb(got).c_str(), asked.c_str(),
                     humanb(std::max<int64_t>(room, 0)).c_str(), humanb(allowance).c_str(),
                     got < want
                         ? fmt("%s of the headroom was taken after the budget read the card, by "
                               "another process on it or an allocation the budget does not "
                               "count.", humanb(want - got).c_str()).c_str()
                         : "",
                     fix.c_str());
        } else if (got < want) {
            /* Brilliance: who, when it was another process. */
            const std::vector<VramGrowth> grew = vram_holders_grown(others(ri, false), others(ri, true));
            std::string by;
            for (const VramGrowth& g : grew)
                by += fmt("%s%s (pid %u) +%s", by.empty() ? "; other processes took more since: " : ", ",
                          g.now.name.empty() ? "a process" : g.now.name.c_str(), (unsigned)g.now.pid,
                          humanb(g.grew).c_str());
            RAD_INFO("card %d settled at %s free against %s: %s of the headroom was taken after "
                     "the budget read the card, by another process on it or an allocation the "
                     "budget does not count, and %s is left for first launches%s",
                     r->device, humanb(got).c_str(), asked.c_str(), humanb(want - got).c_str(),
                     humanb(room).c_str(), by.c_str());
        } else if (!in_fleet_ && got > want + 256 * MiB) {
            /* Compare the measured excess with the planned split without attributing it all
             * to unused pool space. A free-memory reading cannot establish residency. */
            const int64_t unclaimed_mib =
                (cfg_.vram_weights_mib + cfg_.vram_kv_mib) -
                (rank_cfg_[ri].vram_weights_mib + rank_cfg_[ri].vram_kv_mib);
            const std::string split = unclaimed_mib > 0
                ? fmt(" Rank %d's pools use %lld MiB less than the common split.",
                      r->index, (long long)unclaimed_mib) : "";
            RAD_INFO("card %d settled at %s free against %s (%s extra).%s Compare with the "
                     "VRAM budget's unused space. Free memory alone cannot confirm that "
                     "allocations reside on the card.",
                     r->device, humanb(got).c_str(), asked.c_str(), humanb(got - want).c_str(),
                     split.c_str());
        } else
            RAD_INFO("card %d settled at %s free, against %s",
                     r->device, humanb(got).c_str(), asked.c_str());
    }
    if (others_refused) return RAD_E_NOMEM;
#if defined(_WIN32)
    if (!device_is_host()) {
        // The plan is an estimate. Check the actual Windows reading after
        // all ranks have backed their buffers, before accepting a request.
        int64_t available = meminfo_bytes("MemAvailable");
        RAD_TRY(ppc_agree_min("host.settle.available", &available));
        const int64_t margin = host_margin_bytes();
        if (!hb::fits(hb::reading(available), margin, 0, 0)) {
            const auto reason = available < 0 ? hb::Reason::UnknownRam : hb::Reason::HostFloor;
            RAD_ERR("host settlement: %s", hb::refusal(reason, available < 0
                ? "Windows Available RAM could not be read"
                : fmt("%s available after loading, %s required. Lower --host-pool-mib, "
                      "--prefix-cache-mib or --checkpoint-slots",
                      humanb(available).c_str(), humanb(margin).c_str())).c_str());
            return RAD_E_NOMEM;
        }
        RAD_INFO("host settled with %s of Windows Available RAM, %s required, %s pinned by this process",
                 humanb(available).c_str(), humanb(margin).c_str(), humanb(process_host_pins()).c_str());
    }
#endif
    phase_done("settle", t_settle);
    seal_base_weights();
    /* BRT M2: the private last-copy protection opt-in (place/protect_gate.h), once, now that the
     * model, the RAM store and the stagers are up and before the first request. Unasked, a no-op. */
    RAD_TRY(brt_mem_protect_start());
    /* Bringup done: everything this engine loads is loaded. From here the stuck-exit watchdog
     * treats a device that advances nothing as a hang; before here it treats it as a slow load
     * (device.h's dev_engine_ready). */
    dev_engine_ready.store(true, std::memory_order_release);
    phase_done("ready", startup_begin_ns_);
    return RAD_OK;
}

const Program& Engine::program() const { return ranks_[0]->program; }

/* ================================================================== the plan report */
/* Brilliance (BRT W2 T3): the optional plan report (win/brt/plan_report.h) beside a Windows
 * --plan-only start's plan figures. Called by plan_figures_write after it has set the figures'
 * verdict (admitted, refusal), so the report states that same verdict. It hands over only what
 * bring-up recorded (plan_cap_, plan_fig_, cfg_, rank_cfg_, each rank's plan, vram_fit_notice_)
 * and reads the system clock for captured_utc: no device, runtime or machine call. The view is
 * built in win/brt/plan_capture.h (producer_report). It sets plan_fig_.report or leaves it empty,
 * logs why when it is left out, and never changes another figure, the status or the exit. */
void Engine::plan_report_attach() {
    plan_fig_.report.clear();
#if defined(_WIN32)
    if (!plan_cap_ || !cfg_.plan_only) return;
    try {
        brl::brt::ProducerSide<Config, Plan> side;
        side.effective = &cfg_;
        for (size_t i = 0; i < ranks_.size(); ++i) {
            side.rank_index.push_back(ranks_[i]->index);
            side.rank_settings.push_back(i < rank_cfg_.size() ? &rank_cfg_[i] : nullptr);
            side.plans.push_back(&ranks_[i]->plan);
        }
        side.figures = &plan_fig_;
        /* All that is pinned once a process beside the pools (planned_pins). */
        side.tower_pins = tower_pin_ + (ppc_ ? 0 : ngram_new_pins());
        side.staging_pins = late_step_host_bytes_;
        side.notice = vram_fit_notice_;
        side.fit_store_now = fit_ram_store(cfg_);
        side.host_device = device_is_host();
        const brl::brt::PlanReport report = brl::brt::producer_report(*plan_cap_, side, plan_report_unix_ms());
        if (!report.ok) {
            RAD_INFO("plan report: not written [%s]: %s; the plan figures are written without it",
                     report.code.c_str(), report.text.c_str());
            return;
        }
        plan_fig_.report = report.json;
        if (!ppc::plan_figures_keeps_report(plan_fig_)) {
            plan_fig_.report.clear();
            RAD_WARN("plan report: not written: the report is not one JSON object; the plan figures "
                     "are written without it");
        }
    } catch (...) {
        plan_fig_.report.clear();
        RAD_WARN("plan report: not written: it could not be built; the plan figures are written without it");
    }
#endif
}

/* ================================================================== dump */
/* --debug-graph (spec §16); see Engine::dump in engine.h. */
/* ---- BRT M2: the private last-copy protection opt-in ------------------------------------------
 * BRT_TEST_MEM_PROTECT (place/protect_gate.h has the values) is read here once. Only a Windows,
 * one-process, one-card, non-pipeline engine with a dynamic routed-expert plan, a built RAM store,
 * the file stager and a fully backed layout turns the mover's protection on; anything else keeps
 * the reference policy and, when asked, says why. The start line is the arm's authoritative label:
 * only state=on candidate=1 is a candidate measurement, and state=no-deposits deposits_off=1
 * (candidate=0) is the separate deposits-disabled control. Nothing here runs per token. */
int Engine::brt_mem_protect_start() {
    brt_protect_ask_ = protect_ask_parse(std::getenv(kProtectEnv));
    if (brt_protect_ask_ == ProtectAsk::Unset) return RAD_OK;   /* the default: nothing at all */

    ProtectFacts f;
#if defined(_WIN32)
    f.windows = true;
#endif
    f.ppc = ppc_ != nullptr || ppc_child() || cfg_.process_per_card;
    f.pipeline = pipe_link_ != nullptr;
    f.ranks = (int)ranks_.size();
    f.tp = cfg_.tp;
    Rank* r = ranks_.size() == 1 ? ranks_.front().get() : nullptr;
    if (r) {
        f.dynamic = r->plan.dynamic;
        for (const MoveUnit& mu : r->plan.units)
            if (mu.expert >= 0) ++f.routed_units;
        f.ram_units = r->plan.ram_units;
        f.ram_bytes = r->plan.ram_bytes;
        f.file_stager = r->fstager.enabled();
        f.fully_backed = r->mover.fully_backed();
    }
    const ProtectGate g = protect_gate(f);
    int enable_rc = 0;
    const bool asked_on = brt_protect_ask_ == ProtectAsk::On || brt_protect_ask_ == ProtectAsk::Require;
    if (asked_on && g.eligible && r) enable_rc = r->mover.set_copy_protection(true);
    /* The separate no-deposits control: the same gate, its own mover mode, never the candidate. */
    if (brt_protect_ask_ == ProtectAsk::NoDeposits && g.eligible && r)
        enable_rc = r->mover.set_no_deposit_control(true);
    const ProtectDecision d = protect_decide(brt_protect_ask_, g, enable_rc, RAD_E_INVAL, RAD_E_STATE);
    brt_protect_state_ = d.state;
    brt_protect_why_ = d.why;
    if (r) {
        const MoverStats s = r->mover.stats();
        ProtectBase& b = brt_protect_base_;
        b.dispatches = s.dispatches; b.promotions = s.promotions; b.demotions = s.demotions;
        b.dropped = s.dropped; b.ssd_reads = s.ssd_reads; b.ssd_bytes = s.ssd_bytes;
        b.ssd_staging_bytes = s.ssd_staging_bytes; b.ssd_deposits = s.ssd_deposits;
        b.ssd_deposit_bytes = s.ssd_deposit_bytes; b.pool_evictions = s.pool_evictions;
        b.ram_weights = s.ram_weights; b.ram_bytes = s.ram_bytes;
    }
    const bool on = d.state == ProtectState::On;
    const std::string line = fmt(
        "brt-mem-protect: start state=%s candidate=%d ask=%s reason=%s windows=%d ppc=%d pipeline=%d "
        "ranks=%d tp=%d dynamic=%d routed_units=%lld ram_units=%lld ram_bytes=%lld file_stager=%d "
        "fully_backed=%d mover_on=%d deposits_off=%d trace=%d",
        protect_state_name(d.state), on ? 1 : 0, protect_ask_name(brt_protect_ask_), d.why,
        (int)f.windows, (int)f.ppc, (int)f.pipeline, f.ranks, f.tp, (int)f.dynamic,
        (long long)f.routed_units, (long long)f.ram_units, (long long)f.ram_bytes,
        (int)f.file_stager, (int)f.fully_backed, r && r->mover.copy_protection() ? 1 : 0,
        r && r->mover.no_deposit_control() ? 1 : 0, r && r->mover.residency_trace() ? 1 : 0);
    if (d.state == ProtectState::Refused) {
        if (d.stop)
            RAD_ERR("%s (%s rejected at startup)", line.c_str(), kProtectEnv);
        else
            RAD_WARN("%s (%s=1 selected the reference policy after refusal)", line.c_str(), kProtectEnv);
    } else {
        RAD_INFO("%s", line.c_str());
    }
    decide("brt mem protect", protect_state_name(d.state), d.why);
    return d.stop ? d.rc : RAD_OK;
}

/* The end line: the protection counters, the mover's traffic since the start line, and the M1
 * trace's totals when one is bound. Called from the destructor after the streams drain, so the
 * dispatch thread's plain counters are settled. Unasked, nothing. */
void Engine::brt_mem_protect_end() const {
    if (brt_protect_ask_ == ProtectAsk::Unset) return;
    const Rank* r = ranks_.size() == 1 ? ranks_.front().get() : nullptr;
    const bool on = brt_protect_state_ == ProtectState::On;
    if (!r) {
        RAD_INFO("brt-mem-protect: end state=%s candidate=%d reason=%s ranks=%zu (no single rank's "
                 "counters to report)", protect_state_name(brt_protect_state_), on ? 1 : 0,
                 brt_protect_why_, ranks_.size());
        return;
    }
    const Mover::ProtectCounters p = r->mover.protect_counters();
    const MoverStats s = r->mover.stats();
    const ProtectBase& b = brt_protect_base_;
    auto d = [](uint64_t now, uint64_t base) { return (unsigned long long)(now >= base ? now - base : 0); };
    std::string tr = "trace=0";
    if (const ResidencyTrace* t = r->mover.residency_trace()) {
        const XTotals x = t->totals();
        tr = fmt("trace=1 trace_file_reads=%llu trace_file_bytes=%llu trace_ram_copies=%llu "
                 "trace_ram_bytes=%llu trace_unexplained=%llu trace_lost_evidence=%llu "
                 "trace_dropped=%llu",
                 (unsigned long long)x.file_reads, (unsigned long long)x.file_bytes,
                 (unsigned long long)x.ram_copies, (unsigned long long)x.ram_bytes,
                 (unsigned long long)x.reads_by_cause[(size_t)XCause::Unexplained],
                 (unsigned long long)x.lost_evidence, (unsigned long long)x.dropped);
    }
    RAD_INFO("brt-mem-protect: end state=%s candidate=%d reason=%s mover_on=%d deposits_off=%d "
             "evictions_backed=%llu victims_refused=%llu deposits_to_buffer=%llu "
             "hot_drops_backed=%llu hot_drops_refused=%llu slab_drops_backed=%llu slab_drops_kept=%llu "
             "stage_ram_units=%llu stage_file_units=%llu deposits_withheld=%llu "
             "since_start: dispatches=%llu promotions=%llu demotions=%llu dropped=%llu "
             "ssd_reads=%llu ssd_bytes=%llu ssd_staging_bytes=%llu ssd_deposits=%llu "
             "ssd_deposit_bytes=%llu pool_evictions=%llu ram_weights=%llu ram_bytes=%llu %s",
             protect_state_name(brt_protect_state_), on ? 1 : 0, brt_protect_why_,
             r->mover.copy_protection() ? 1 : 0, r->mover.no_deposit_control() ? 1 : 0,
             (unsigned long long)p.evictions_backed, (unsigned long long)p.victims_refused,
             (unsigned long long)p.deposits_to_buffer, (unsigned long long)p.hot_drops_backed,
             (unsigned long long)p.hot_drops_refused, (unsigned long long)p.slab_drops_backed,
             (unsigned long long)p.slab_drops_kept, (unsigned long long)p.stage_ram_units,
             (unsigned long long)p.stage_file_units, (unsigned long long)p.deposits_withheld,
             d(s.dispatches, b.dispatches), d(s.promotions, b.promotions), d(s.demotions, b.demotions),
             d(s.dropped, b.dropped), d(s.ssd_reads, b.ssd_reads), d(s.ssd_bytes, b.ssd_bytes),
             d(s.ssd_staging_bytes, b.ssd_staging_bytes), d(s.ssd_deposits, b.ssd_deposits),
             d(s.ssd_deposit_bytes, b.ssd_deposit_bytes), d(s.pool_evictions, b.pool_evictions),
             d(s.ram_weights, b.ram_weights), d(s.ram_bytes, b.ram_bytes), tr.c_str());
}

int Engine::dump() {
    Program& p = ranks_[0]->program;
    fputs(dump_graph_str(p, nullptr).c_str(), stdout);
    if (cfg_.debug_selection) fputs(reg_->selection_table().c_str(), stdout);
    /* The exit code reports device holes by declare()'s rule (Program::device_holes). */
    for (auto& r : ranks_)
        if (!r->program.device_holes(device_is_host()).empty()) return RAD_E_NOKERNEL;
    return RAD_OK;
}

/* ================================================================== 6c. the vocabulary */

/* The vocabulary comes from the model source: the container's vocab section, a GGUF header, or
 * tokenizer.json beside a checkpoint. A missing one is refused here rather than at the first
 * request (spec §4.2, §12). */
static int read_container_vocab(const RadFile& container, const Config& cfg, VocabBuild& vb) {
    VocabSection vs = container.vocab();
    if (!vs) {
        RAD_ERR("%s carries no vocabulary section. A safetensors checkpoint has none of its "
                "own, so rad-convert needs --tokenizer tokenizer.json.", cfg.model.c_str());
        return RAD_E_FORMAT;
    }
    RAD_TRY(vocab_deserialize(container.base(), (uint64_t)container.size(), vs.h, vb));
    return RAD_OK;
}

int Engine::load_vocab() {
    RAD_TRY(read_vocab());
    return build_vocab_view();
}

/* load_vocab without the sampler's view and the grammar index (prompt_server). */
int Engine::read_vocab() {
    VocabBuild vb;
    if (file_) {
        RAD_TRY(read_container_vocab(*file_, cfg_, vb));
    } else if (meta_textless(rad_meta_gets(&meta_, "radiance.text", nullptr))) {
        vocab_textless(vb);
    } else if (ckpt_->is_gguf()) {
        /* GGUF names its pre-tokeniser; the chain is reconstructed from the name or refused (a
         * container converted with --tokenizer bakes in the declared one). */
        RAD_TRY(vocab_from_gguf(ckpt_->gguf(), vb));
    } else {
        /* With tokenizer_config.json and chat_template.jinja: beside config.json in a model
         * repository, in a diffusers pipeline's processor/ or tokenizer/ folder. */
        const std::string tj = ckpt_->tok_dir() + "/tokenizer.json";
        if (parse_tokenizer_json(tj.c_str(), vb,
                                 uses_qwen3_embedding_tokenizer(meta_) ||
                                 uses_modernbert_tokenizer(meta_)) < 0) {
            RAD_ERR("%s: no readable tokenizer.json in %s", cfg_.model.c_str(),
                    ckpt_->tok_dir().c_str());
            return RAD_E_FORMAT;
        }
    }

    /* The operator's template replaces the container's before anything reads it, so the chat
     * endpoint and the derived reply format agree. An unreadable or empty file is refused rather
     * than silently falling back. */
    if (!cfg_.override_chat_template.empty()) {
        std::string t;
#if defined(_WIN32)
#if defined(BRL_BRT_THREADED)
        if (threaded_ && threaded_->inputs) {
            if (!threaded_->inputs->chat(cfg_.override_chat_template, t)) return RAD_E_IO;
        } else
#endif
        if (brl::brt::ppc_rank::active) {
            if (!brl::brt::ppc_rank::read_template(cfg_.override_chat_template, t)) return RAD_E_IO;
        } else
#endif
        {
            std::ifstream f(cfg_.override_chat_template);
            if (!f) {
                RAD_ERR("--override-chat-template %s: cannot read the file",
                        cfg_.override_chat_template.c_str());
                return RAD_E_IO;
            }
            std::ostringstream ss;
            ss << f.rdbuf();
            t = ss.str();
        }
        /* Strip trailing newlines, as for a checkpoint's chat_template.jinja, so the same file
         * renders the same prompt either way. */
        while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) t.pop_back();
        if (t.find_first_not_of(" \t\r\n") == std::string::npos) {
            RAD_ERR("--override-chat-template %s: the file is empty",
                    cfg_.override_chat_template.c_str());
            return RAD_E_INVAL;
        }
        RAD_INFO("chat: template from %s (%zu bytes), in place of the container's%s",
                 cfg_.override_chat_template.c_str(), t.size(),
                 vb.chat_template.empty() ? ", which carries none" : "");
        vb.chat_template = std::move(t);
    }

    return install_vocab(vb, file_.get());
}

int Engine::install_vocab(VocabBuild& vb, const RadFile* container) {
    /* Brilliance: --override-add-bos replaces the container's add-BOS rule for raw prompts, before
     * the vocabulary loads, so the tokenizer, the chat template's BOS handling and the server
     * agree on it. A BOS the client already sent is never doubled (Tokenizer::encode). */
    if (cfg_.override_add_bos >= 0) {
        const bool was = vb.add_bos;
        std::string why;
        if (vocab_override_add_bos(vb, cfg_.override_add_bos, &why) < 0) {
            RAD_ERR("--override-add-bos %s: %s", cfg_.override_add_bos ? "true" : "false",
                    why.c_str());
            return RAD_E_INVAL;
        }
        RAD_INFO("tokenizer: raw prompts %s a BOS token (--override-add-bos; the container's "
                 "rule: %s)", vb.add_bos ? "get" : "get no", was ? "add one" : "add none");
    }

    /* The checkpoint's end-of-generation ids, flattened from generation_config.json into metadata
     * as a space-separated list or one id. */
    if (const char* ids = rad_meta_gets(&meta_, "generation.eos_token_id", nullptr)) {
        const char* q = ids;
        while (*q) {
            char* end = nullptr;
            const long v = std::strtol(q, &end, 10);
            if (end == q) break;
            if (v >= 0 && v <= INT32_MAX) vb.eos_ids.push_back((int32_t)v);
            q = end;
        }
    }

    auto v = std::make_shared<Vocab>();
    RAD_TRY(v->load(std::move(vb)));
    vocab_ = v;
    vocab_own_ = v;
    if (container && container->aux_vocab()) {
        VocabBuild ab;
        RAD_TRY(vocab_deserialize(container->base(), (uint64_t)container->size(), container->aux_vocab().h, ab));
        auto av = std::make_shared<Vocab>();
        RAD_TRY(av->load(std::move(ab)));
        aux_vocab_ = av;
        RAD_INFO("vocab: a second vocabulary of %d tokens", aux_vocab_->n_tokens());
    }

    RAD_INFO("vocab: %d tokens, bos=%d eos=%d%s", vocab_->n_tokens(), vocab_->bos(), vocab_->eos(),
             vocab_->chat_template().empty() ? ", no chat template" : "");
    return RAD_OK;
}

/* The sampler's view of the vocabulary and the grammar engine's index over it. The index sorts
 * end-of-generation ids apart from text, so both are built again when that set changes. */
int Engine::build_vocab_view() {
    auto view = std::make_unique<TokenView>();
    RAD_TRY(view->init(vocab_));
    vocab_view_ = std::move(view);
    gbnf_limits_configure(vocab_view_.get(), (size_t)cfg_.grammar_mask_mib << 20);

    /* Build the grammar engine's vocabulary index now rather than on the first grammar request
     * (nearly every tool-calling request has one), so admission pays only for its own grammar. */
    GbnfVocabInfo gi;
    const int gs = gbnf_prepare_vocab(vocab_view_.get(), &gi);
    if (gs < 0) {
        RAD_ERR("gbnf: the vocabulary index could not be built: %s", rad_strerror(gs));
        return gs;
    }
    RAD_INFO("gbnf: vocabulary index built in %.0f ms, %s", gi.build_ms,
             humanb((int64_t)gi.bytes).c_str());

    /* Brilliance (issue #26): --grammar-mask-limit. The limit is process-wide, so an engine only
     * raises it: in a fleet the largest a model configures applies. Above the default, this
     * vocabulary's program cache budget grows to twice the limit, so one grammar at the limit is
     * not evicted by the next small one (cache_trim unpins the least recently used past it). */
    static_assert(kGbnfMaskLimitDefaultMiB == 64 && kGbnfMaskLimitMaxMiB == 256,
                  "keep --grammar-mask-limit's range (config.cpp) and default (rad_core.h) in step");
    (void)gbnf_raise_mask_limit_mib(cfg_.grammar_mask_limit);   /* an atomic maximum */
    if (cfg_.grammar_mask_limit > kGbnfMaskLimitDefaultMiB) {
        const size_t want = (size_t)cfg_.grammar_mask_limit << 21;
        const GbnfCacheStats cs = gbnf_cache_stats(vocab_view_.get());
        if (want > cs.max_bytes)
            gbnf_cache_configure(vocab_view_.get(), cs.max_entries, want);
        RAD_INFO("gbnf: grammar-mask-limit %d MiB (program cache %s)", cfg_.grammar_mask_limit,
                 humanb((int64_t)std::max(want, cs.max_bytes)).c_str());
    }
    return RAD_OK;
}


}  /* namespace rad */

#if defined(_WIN32) && defined(BRL_BRT_PPC_CONSUME)
namespace brl::brt::ppc_sample {
namespace {
bool settings(rank::Inputs& env, wire::Digest& digest, const rad::Config* cfg) {
    const auto* host = process_host();
    if (!host || host->state() != State::Running || rank::active || !env.read() ||
        env.get(kRankRuntime) != "brt-3") return false;
    const auto selected = host->selection();
    if (!selected.error.empty() || selected.impl != Impl::Brilliance ||
        selected.source != "default") return false;

    // W6 allows an ordered pair of homes. DS's single-directory parser
    // cannot be used here. Freeze the full bounded block, never emit it.
    struct Block {
        wchar_t* p = GetEnvironmentStringsW();
        ~Block() { if (p) FreeEnvironmentStringsW(p); }
    } block;
    if (!block.p) return false;
    namespace id = ppc_identity::detail;
    id::Sha h;
    std::map<std::wstring, std::wstring_view> rows;
    std::size_t pos = 0;
    while (pos < id::kBlock && block.p[pos]) {
        const std::wstring_view line(block.p + pos);
        pos += line.size() + 1;
        if (pos >= id::kBlock || line.size() > 32767) return false;
        if (line.front() == L'=') continue;
        const auto split = line.find(L'=');
        if (!split || split == line.npos || split > 1024) return false;
        std::wstring key(line.substr(0, split));
        for (auto& ch : key)
            if (ch >= L'a' && ch <= L'z') ch = static_cast<wchar_t>(ch - L'a' + L'A');
        if (id::common(key) && !rows.emplace(key, line.substr(split + 1)).second) return false;
    }
    const auto home = rows.find(L"RADIANCE_HOME");
    const auto* crt = std::getenv("RADIANCE_HOME");
    if (home == rows.end() || !crt || !*crt || rad::os::widen(crt) != home->second ||
        (cfg && cfg->radiance_home != crt)) return false;
    h.wide({block.p, pos});
    return h.finish(digest);
}

// Check the two already mapped images even before the loader has produced
// its first stage. Later checkpoints also retain the full plugin census.
HMODULE runtime(ppc_images::Owner& files, const ppc_images::Observation& here) {
    namespace id = ppc_identity::detail;
    std::vector<ppc_images::detail::Module> modules;
    if (!ppc_images::detail::local_modules(modules)) return nullptr;
    HMODULE hip{};
    for (const auto& m : modules) {
        const auto leaf = id::leaf(m.path);
        if (!id::equal(leaf.substr(0, 8), L"amdhip64")) continue;
        if (hip || !id::equal(leaf, ppc_images::detail::adjacent[1])) return nullptr;
        hip = m.base;
    }
    const auto exe = here.bytes.size() - 1;  // identities validated the shape
    const auto dll = exe - std::size(ppc_images::detail::adjacent) + 1;
    return hip && files.mapped(exe, GetModuleHandleW(nullptr), here.bytes[exe]) &&
           files.mapped(dll, hip, here.bytes[dll]) ? hip : nullptr;
}
}  // namespace

bool Sampler::freeze(Assignment a) noexcept try {
    if (attempted_) { ready_ = false; return false; }
    attempted_ = true;
    unsigned ordinal{};
    if (device_reached() || !settings(initial_, environment_, nullptr) ||
        !detail::launch(initial_, a, ordinal))
        return false;
    assignment_ = a;
    ready_ = true;
    return true;
} catch (...) { return false; }

bool Sampler::sample(void* raw, const rad::Config& cfg, wire::RankFacts& out) noexcept try {
    out = {};
    if (!raw) return false;
    const auto& s = *static_cast<const Sampler*>(raw);
    if (!s.ready_ || !s.live_ || &s.live_->use.config != &cfg) return false;
    const auto& live = *s.live_;
    const auto& ctl = live.ctl;
    if (job::link_ctl() != &ctl || !ctl.on() || !ctl.header() || !ctl.ledger()) return false;
    const auto unchanged = [&] {
        rank::Inputs now;
        wire::Digest digest{};
        return settings(now, digest, &cfg) && now == s.initial_ && digest == s.environment_;
    };
    wire::RankFacts f;
    DWORD pid{};
    if (!unchanged() || !detail::policy(s.initial_, s.assignment_, cfg, ctl.layout().ring_bytes, f, pid) ||
        f.rank != ctl.rank() || f.world != ctl.world() || f.job.view() != ctl.job() ||
        !rank::parent_is(pid) || !rank::process(live.parent, pid, f.supervisor) ||
        !rank::process(GetCurrentProcess(), GetCurrentProcessId(), f.self.process) ||
        f.supervisor.created.get() > f.self.process.created.get()) return false;
    f.generation = ctl.header()->generation;
    f.group = rad::ppc_inspection_group();
    if (f.generation != s.assignment_.generation || f.group != 0 ||
        ctl.ledger()->floor.load() != static_cast<std::int64_t>(f.guards.floor.get())) return false;
    f.supervisor_alive = true;
    f.implementation = wire::kBrilliance;

    ppc_inputs::Evidence guarded;
    ppc_inputs::RankEvidence used;
    ppc_images::Observation here;
    if (!live.inputs.evidence(guarded) || !live.inputs.rank_evidence(live.use, guarded.binding, used) ||
        used.inputs != guarded || !live.files.evidence(here) ||
        !detail::identities(used, here, f) ||
        !std::equal(here.bytes.begin(), here.bytes.end(), live.approved.begin(), live.approved.end()))
        return false;
    const auto hip = runtime(live.files, here);
    if (!hip || rank::observe(f, hip) != wire::Error::Ok || !detail::card(s.assignment_, f))
        return false;
    const auto available = rad::os::mem_info().avail;
    if (available <= 0 || static_cast<std::uint64_t>(available) < f.guards.floor.get() ||
        !unchanged() || WaitForSingleObject(live.parent, 0) != WAIT_TIMEOUT) return false;
    f.settings_frozen = true;
    f.eligible = true;  // exact reclassified rank use, inspection only
    out = f;
    return true;
} catch (...) { out = {}; return false; }
}  // namespace brl::brt::ppc_sample

namespace brl::brt::ppc_consume {
std::optional<in::RankUse> Adapter::read(const in::Reader& reader,
        std::unique_ptr<rad::Engine>& fresh, int index, int& rc) {
    rc = RAD_E_STATE;
    if (fresh || !reader.file.is_open()) return {};
    auto config = detail::assign(reader.fleet, index);
    if (!config || config->model != reader.file.path()) return {};
    fresh = std::make_unique<rad::Engine>(std::move(*config));
    auto& e = *fresh;
    rad::EngineScope scope(e.owner_, e.cfg_.served_model_name.c_str());
    const auto& tables = reader.file;
    // No path-based open, parallel vocabulary worker, process-wide
    // grammar settings, plugin claim, device selection or declaration.
    rc = e.read_container_metadata(tables);
    if (rc != RAD_OK || e.side_ || e.ext_ || e.ckpt_ || e.file_)
        return {};
    rad::VocabBuild vb;
    rc = rad::read_container_vocab(tables, e.cfg_, vb);
    if (rc != RAD_OK) return {};
    const auto source = detail::apply_chat(reader, e.cfg_, vb);
    if (source == in::Source::Missing) return {};
    rc = e.install_vocab(vb, &tables);
    if (rc != RAD_OK || !e.vocab_) return {};
    if (!detail::copy_rows(reader, e.cfg_, e.meta_.n_layers, e.expert_profile_))
        return {};
    rc = e.validate_expert_profile(reader.trunk);
    if (rc != RAD_OK || !detail::tables_match(tables, e.meta_, e.expert_profile_))
        return {};

    return detail::observe(reader, e.cfg_, tables, e.meta_, e.expert_profile_, source, *e.vocab_);
}

// One attempt across both private entry points, including a rejected attempt.
static std::atomic_flag attempted = ATOMIC_FLAG_INIT;

Inspection Adapter::inspect(ppc_agreement::Rank& rank, rad::ppc::Ctl& ctl,
        const ppc_launch::Descriptor& descriptor, const ppc_agreement::Authority& authority,
        const std::string& build_root, std::span<const in::Digest> manifest,
        HANDLE supervisor, std::uint64_t seed,
        Sample sample, void* context) noexcept {
    namespace job = rad::ppc;
    using ppc_launch::Error;
    const auto fail = [&](ppc_launch::Result result, bool reported = false) -> Inspection {
        if (!reported && job::link_ctl() == &ctl && ctl.on()) ctl.startup_exception();
        rank.cancel();
        rank.inputs.refuse();
        return {result, {}};
    };
    // A fresh process per inspection, even after a failed first attempt.
    if (attempted.test_and_set()) {
        if (auto* refs = ppc_trace::detail::session) refs->result.failed = true;
        return fail({Error::Incomplete});
    }
    std::unique_lock<std::mutex> lock(rad::g_bringup_mu, std::defer_lock);
    std::unique_ptr<rad::Engine> engine;  // after fault publication, before unlock and owner finish
    try {
        const auto idle = [&] {
            return job::link_ctl() == &ctl && ctl.on() && ctl.header() && ctl.world() == 4 &&
                   ctl.rank() >= 0 && ctl.rank() < 4 && !ctl.aborted() && !ctl.stopped() &&
                   !job::link_abort_requested() && !job::link_stop_requested() &&
                   !job::link_leaving_requested() && !ppc_rank::active &&
                   !rad::transport::View{}->generation;
        };
        if (!lock.try_lock() || !sample || !supervisor || !idle() ||
            ctl.header()->rank[ctl.rank()].state.load() != job::kRankStarting)
            return fail({Error::Incomplete});
        const int index = ctl.rank();
        in::Digest generation{};
        in::Evidence before;
        if (!ppc_agreement::generation(descriptor, generation) || generation != authority.generation ||
            !rank.inputs.evidence(before) || before.family != authority.family ||
            before.binding == in::Digest{} || before.binding != authority.inputs ||
            before.binding != descriptor.ids.config) return fail({Error::Identity, index});
        if (const auto err = ppc_launch::matches_job(descriptor, ctl); err != Error::Ok)
            return fail({err, index});
        const auto reader = rank.inputs.reader();
        if (!reader || reader->fleet.models.size() != 1 ||
            !rank.inputs.inspection_rank(index, build_root, reader->fleet.models.front().cfg.radiance_home))
            return fail({Error::Identity, index});
        int status = RAD_E_STATE;
        const auto use = read(*reader, engine, index, status);
        if (!use || !idle()) return fail({Error::Identity, index, status});
        rad::EngineScope scope(engine->owner_, engine->cfg_.served_model_name.c_str());
        auto refresh = [&](ppc_launch::RankFacts& facts) {
            return sample(context, use->config, facts);
        };
        Inspection out;
        out.result = rank.agree(ctl, descriptor, authority, manifest, *use,
                                supervisor, refresh, seed);
        if (out.result.error != Error::Ok) return fail(out.result, true);
        if (!rank.inputs.rank_evidence(*use, before.binding, out.consumed) ||
            out.consumed.rank != index || out.consumed.inputs != before || !idle())
            return fail({Error::Identity, index});
        return out;
    } catch (...) {
        return fail({Error::Incomplete});
    }
}

namespace {
// The stage history is private storage produced once by collect(). Compare
// it with the original reference journal on every revalidation.
struct HeldProof : ppc_inspect::detail::Proof {
    const ppc_agreement::Cleanup& journal;
    bool observed(std::size_t i, const ppc_order::Stage& s) const noexcept {
        if (i >= journal.count || i >= journal.rows.size()) return false;
        const auto& row = journal.rows[i];
        using Phase = ppc_trace::detail::Phase;
        return row.handle == s.handle && row.status == 0 &&
               row.transferred == (s.outcome == ppc_order::Outcome::Registered) &&
               row.phase == (row.transferred ? Phase::Pending : Phase::Filter);
    }
};
}  // namespace

Selection Adapter::select(rad::ppc::Ctl& ctl, const ppc_launch::Descriptor& descriptor,
        const ppc_agreement::Authority& authority, const std::string& profile,
        const std::string& profiles_root, const std::string& build_root,
        std::span<const in::Digest> manifest, HANDLE supervisor, std::uint64_t seed,
        Sample sample, Visit visit, void* context) noexcept try {
    namespace ag = ppc_agreement;
    namespace tr = ppc_trace::detail;
    namespace job = rad::ppc;
    using ppc_launch::Error;
    using ppc_launch::Result;
    Selection out;
    const auto fault = [&] {
        if (job::link_ctl() == &ctl && ctl.on()) ctl.startup_exception();
    };
    if (attempted.test_and_set() || sample != &ppc_sample::Sampler::sample || !context ||
        !visit || !supervisor || tr::active || tr::session) {
        if (tr::session) tr::session->result.failed = true;
        fault();
        return out;
    }

    std::unique_lock<std::mutex> lock(rad::g_bringup_mu, std::defer_lock);
    in::Owner inputs;
    ppc_images::Owner files;
    ag::detail::Round round;
    std::unique_ptr<rad::Engine> engine;
    in::Evidence before;
    const int index = ctl.rank();
    const auto link_idle = [&] {
        return job::link_ctl() == &ctl && ctl.on() && ctl.header() && ctl.world() == 4 &&
               index >= 0 && index < 4 && ctl.rank() == index && !ctl.aborted() && !ctl.stopped() &&
               !job::link_abort_requested() && !job::link_stop_requested() &&
               !job::link_leaving_requested() && !ppc_rank::active &&
               !rad::transport::View{}->generation;
    };
    // Keep both the observer and the reference journal alive through the
    // last registry close, even when acquisition or agreement is refused.
    try {
        auto& sampler = *static_cast<ppc_sample::Sampler*>(context);
        if (!lock.try_lock() || !link_idle() || !sampler.ready_ || sampler.live_ ||
            ctl.header()->rank[index].state.load() != job::kRankStarting ||
            ppc_launch::matches_job(descriptor, ctl) != Error::Ok) {
            fault();
            out.owners = round.finish(files, inputs);
            return out;
        }
        auto& root = rad::rad_tools_registry();
        if (root.shared() || !root.plugins().empty() || !root.load_errors().empty()) {
            fault();
            out.owners = round.finish(files, inputs);
            return out;
        }
        tr::References refs(root.plugins());
        HeldProof proof{{inputs, files, before, authority.generation, index}, refs.result};
        refs.held = true;
        struct Reset { ~Reset() { tr::session = nullptr; } } reset;
        tr::session = &refs;

        const auto run = [&]() -> Result {
            in::Digest generation{};
            if (!ag::generation(descriptor, generation) || generation != authority.generation ||
                authority.inputs != descriptor.ids.config || !ag::detail::plugins(authority.family) ||
                !inputs.open(profile, profiles_root, build_root, index) ||
                !inputs.evidence(before) || before.binding != authority.inputs ||
                !ag::detail::exact(authority.family, before)) return {Error::Identity, index};
            const auto reader = inputs.reader();
            if (!reader || reader->fleet.models.size() != 1) return {Error::Identity, index};
            const auto& home = reader->fleet.models.front().cfg.radiance_home;
            if (!inputs.inspection_rank(index, build_root, home) ||
                !files.open(before.family, build_root, home, generation, before.binding) || !link_idle())
                return {Error::Identity, index};
            int status = RAD_E_STATE;
            const auto use = read(*reader, engine, index, status);
            if (!use || !link_idle() || engine->reg_ || engine->plugins_.registry)
                return {Error::Identity, index, status};
            rad::EngineScope scope(engine->owner_, engine->cfg_.served_model_name.c_str());

            struct Local {
                ppc_images::Owner& files;
                HeldProof& proof;
                tr::References& refs;
                rad::Registry& root;
                rad::Engine& e;
                const in::RankUse& use;
                const decltype(link_idle)& linked;
                HANDLE supervisor;
                ppc_sample::Sampler& sampler;
                const ppc_sample::Sampler::Live& checkpoint;
                Sample refresh;
                Visit callback;
                void* context;
                const ppc_order::Inventory* inventory{};
                ppc_order::Trace trace{};
                const rad::Registry* share{};

                const auto& selection_trace() const { return trace; }
                bool idle() const {
                    return linked() && tr::session == &refs && !tr::active && refs.held &&
                           !refs.draining && !refs.result.failed && !refs.result.mapping_failed;
                }
                bool sample(ppc_launch::RankFacts& facts) {
                    if (sampler.live_ || e.slot_base_ != -1) return false;
                    sampler.live_ = &checkpoint;
                    const bool ok = refresh(context, e.cfg_, facts);
                    sampler.live_ = nullptr;
                    return ok && idle() &&
                           ag::detail::process(GetCurrentProcess(), facts.self.process) &&
                           ag::detail::process(supervisor, facts.supervisor) &&
                           (!share || current());
                }
                bool current() const {
                    if (!idle() || !inventory || !share || share != e.reg_.get() ||
                        e.plugins_.registry != share || !root.shared() || !share->shared() ||
                        &share->plugins() != refs.owner || &root.plugins() != refs.owner ||
                        !root.load_errors().empty() || refs.result.count != trace.stages.size() ||
                        refs.result.count > tr::capacity) return false;
                    const auto& pick = e.plugins_;
                    const auto* chosen = share->plugin(pick.arch_plugin);
                    if (!chosen || chosen != root.plugin(pick.arch_plugin) ||
                        chosen->handle != trace.selected || chosen->version != pick.arch_version ||
                        pick.arch_plugin != trace.selected_name || pick.arch_id != trace.selected_id ||
                        pick.arch_quant != trace.selected_quant) return false;
                    std::size_t k = 0;
                    for (const auto& p : share->plugins()) {
                        if (p.kind != RAD_PLUGIN_KERNEL) continue;
                        if (k >= pick.kernels.size() || pick.kernels[k].name != p.name ||
                            pick.kernels[k].version != p.version) return false;
                        ++k;
                    }
                    if (!k || k != pick.kernels.size()) return false;
                    std::array<void*, tr::capacity> live{};
                    for (std::size_t i = 0; i < refs.result.count; ++i)
                        if (refs.result.rows[i].transferred) live[i] = refs.result.rows[i].handle;
                    // Extra live checks are independent of the exact open/close census.
                    return proof.modules({live.data(), refs.result.count}) &&
                           ppc_order::matches(proof.initial.family, *inventory, trace,
                                              share->plugins(), proof) && idle();
                }
                bool witness(const in::Digest& binding, in::RankEvidence& evidence) {
                    const auto reader = proof.inputs.reader();
                    if (!reader || !e.vocab_ || (share && !current())) return false;
                    const auto now = detail::observe(*reader, e.cfg_, reader->file, e.meta_,
                                                     e.expert_profile_, use.source, *e.vocab_);
                    return now && now->rows.data() == use.rows.data() &&
                           now->effective_chat.data() == use.effective_chat.data() &&
                           proof.inputs.rank_evidence(*now, binding, evidence) &&
                           evidence.inputs == proof.initial;
                }
                bool inspect(int rank, const ag::Authority& a, std::span<const in::Digest> approved,
                             ag::Cleanup& snapshot) {
                    if (!idle() || rank != proof.rank || a.generation != proof.generation ||
                        a.inputs != proof.initial.binding || a.family != proof.initial.family ||
                        inventory || share || root.shared() || !root.plugins().empty()) return false;
                    inventory = files.compare(a.files, approved);
                    if (!inventory || !proof.authenticate(a.family, *inventory)) return false;
                    auto load = [&](ppc_order::Trace& t) -> int {
                        auto& pick = e.plugins_;
                        const auto rc = rad::rad_tools_load_plugins(e.cfg_.radiance_home,
                            e.cfg_.kernel_hierarchy, e.meta_.arch_id, e.meta_.quant, &pick, false, false);
                        if (rc != RAD_OK) return rc;
                        const auto* chosen = root.plugin(pick.arch_plugin);
                        if (!chosen || pick.registry || chosen->version != pick.arch_version)
                            return RAD_E_STATE;
                        t.container_id = e.meta_.arch_id;
                        t.container_quant = e.meta_.quant;
                        t.selected_name = pick.arch_plugin;
                        t.selected_id = pick.arch_id;
                        t.selected_quant = pick.arch_quant;
                        t.selected = chosen->handle;
                        return RAD_OK;
                    };
                    refs.bind(proof, inventory->images.size());
                    refs.held = false;
                    const bool ok = ppc_trace::collect_registered(root, a.family, *inventory,
                                                                  proof, load, refs, &trace);
                    refs.held = true;
                    if (!ok || !idle()) return false;
                    refs.lend = &root;
                    e.reg_ = root.share();
                    if (refs.lend) return false;
                    share = e.plugins_.registry = e.reg_.get();
                    snapshot = refs.result;
                    return current();
                }
                Result visit() {
                    if (!idle() || !share || e.reg_.get() != share)
                        return {Error::Identity, proof.rank};
                    const auto* chosen = share->plugin(e.plugins_.arch_plugin);
                    if (!chosen) return {Error::Identity, proof.rank};
                    const Selected selected(e, *share, *chosen, use);
                    return callback(context, selected);
                }
            };
            // No borrow of caller manifest storage across the visitor.
            if (manifest.size() != ag::detail::plugins(before.family) +
                                   std::size(ppc_images::detail::adjacent) + 1)
                return {Error::Identity, index};
            const std::vector<in::Digest> pinned(manifest.begin(), manifest.end());
            const ppc_sample::Sampler::Live live{ctl, supervisor, inputs, files, *use, pinned};
            Local local{files, proof, refs, root, *engine, *use, link_idle, supervisor,
                        sampler, live, sample, visit, context};
            return round.run(ctl, local, descriptor, authority, pinned, seed);
        };
        try { out.result = run(); }
        catch (...) { out.result = {Error::Incomplete, index}; }
        if (out.result.error != Error::Ok) fault();
        refs.detach = engine ? engine->reg_.get() : nullptr;
        const bool attached = refs.detach != nullptr;
        engine.reset();
        out.detached = attached && !refs.detach && !root.shared() && &root.plugins() == refs.owner;
        refs.held = false;
        if (refs.expected && !root.shared() && &root.plugins() == refs.owner) {
            try {
                root.close();
                refs.result.finished = refs.draining && root.plugins().empty() && !root.shared();
            } catch (...) { refs.result.failed = true; }
        }
        out.cleanup = refs.result;
        out.settled = ag::detail::settled(round.cleanup(), out.cleanup);
        if (out.result.error == Error::Ok && (!out.detached || !out.settled || !link_idle())) {
            out.result = {Error::Incomplete, index};
            fault();
        }
    } catch (...) {
        out.result = {Error::Incomplete, index};
        fault();
    }
    out.owners = round.finish(files, inputs);
    if (out.result.error == Error::Ok && !out.complete()) {
        out.result = {Error::Incomplete, index};
        fault();
    }
    return out;
} catch (...) {
    // Construction of the local guards failed before any acquisition.
    if (rad::ppc::link_ctl() == &ctl && ctl.on()) ctl.startup_exception();
    return {};
}
}  // namespace brl::brt::ppc_consume
#endif
