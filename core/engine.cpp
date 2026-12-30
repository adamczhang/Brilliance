/* engine.cpp -- the step loop and the server: Engine construction, the per-rank threads, the
 * step loop and the server it runs under. Bring-up, the drafters and the buffer probe live in
 * their own files (engine_priv.h).
 */
#include "engine_priv.h"
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
#include "brt/rank_engine.h"
#endif
#if defined(_WIN32)
#include "brt/card_store.h"
#include "brt/copy_list.h"
#include "device/pin_snapshot.h"
#endif
#include "place/expert_memory.h"
#include "place/expert_history.h"
#include "mem/vram_budget.h"
#include "gen/driver.h"
#include "gen/audio_driver.h"
#include "gen/video_driver.h"
#include "gen/restoration_driver.h"
#include "gen/shape_driver.h"
#include "gen/filter_driver.h"
#include "gen/replica.h"
#include "kld.h"
#include "pipe_tokens.h"  // PP2XTP2: hugypufy
#include "mm/processor.h"

#include "build/startup.h"
#include "build/rad_build.h"
#include "device/device.h"
#include "format/radfile.h"
#include "gen_config.h"
#include "kvstream/bringup.h"
#include "kvstream/stage.h"
#include "place/rtrace.h"
#include "runtime/xprefetch.h"
#include "sample/accept.h"
#include "sched/scheduler.h"
#include "server/bridges.h"
#include "server/front.h"
#include "server/server.h"
#include "server/sink.h"
#include "text/tokenizer.h"
#include "util/stallwatch.h"
#include "util/stoplog.h"
#include "ppc/refusals.h"   /* Brilliance: what process-per-card refuses */
#if defined(_WIN32)
#include "os/os.h"   /* Brilliance: os::full_path, os::file_size_mtime (prefix_file_identity) */
#include "ppc/life.h"   /* Brilliance: ppc::save_stacks, for the pipeline prototype's watch */
#include <csignal>      /* PP2XTP2 (Brilliance): Brilliance: SIGTERM, the pipeline watch's stop (os::request_terminate) */
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <climits>
#include <cmath>
#include <algorithm>
#include <map>
#include <set>
#include <fstream>
#include <exception>
#include <functional>
#include <utility>
#include <vector>
#include <thread>

#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

namespace rad {

/* Fair FIFO per-card step/remap gate: every GPU step (TP=1 and TP>=2) and every TpCardPause
 * acquires its cards' gates exclusively in ascending card order. Serializing per-card GPU steps
 * prevents concurrent HSA compute/copy queues on the same card from triggering MES CWSR wave
 * preemption (which exposes gfx1201 CWSR state-restore hazards) and prevents refill_weights'
 * host-pinned KFD maps from colliding with co-resident kernels. Strict FIFO tickets prevent any
 * starvation between TP=1, TP>=2, and VMem remaps, while single-model workloads stay uncontended
 * (`waiting == 0`) and keep ahead-pipelining with zero per-step lock overhead. */
struct CardGate {
    std::mutex mu;
    std::condition_variable cv;
    uint64_t next_ticket = 0;
    uint64_t serving = 0;
    std::atomic<int> waiting{0};

    void lock() {
        std::unique_lock<std::mutex> lk(mu);
        const uint64_t my = next_ticket++;
        if (my != serving) {
            waiting.fetch_add(1, std::memory_order_release);
            cv.wait(lk, [&] { return my == serving; });
            waiting.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    void unlock() {
        std::lock_guard<std::mutex> lk(mu);
        ++serving;
        cv.notify_all();
    }
};

/* Owner ids for the device layer (engine_owner), one per engine; 0 is no engine. */
namespace {
std::atomic<int> g_next_owner{1};
std::mutex                                  g_tp_mu;
std::map<int, int>                          g_card_active;
std::map<int, int>                          g_tp_active;
std::map<int, int>                          g_tp_pause;
std::map<int, std::unique_ptr<CardGate>>    g_tp_card_gate;
thread_local int                            t_tp_step_lock_depth = 0;
thread_local int                            t_tp_pause_depth = 0;   /* Brilliance: see TpCardPause */

std::vector<int> sorted_unique_cards(const std::vector<int>& cards) {
    std::vector<int> sorted = cards;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    return sorted;
}
}

bool tp_step_lock_held() { return t_tp_step_lock_depth > 0; }

void tp_gate_add(const std::vector<int>& cards) {
    const std::vector<int> sorted = sorted_unique_cards(cards);
    if (sorted.empty()) return;
    const bool multi = sorted.size() > 1;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int c : sorted) {
        ++g_card_active[c];
        if (multi) ++g_tp_active[c];
        if (!g_tp_card_gate.count(c)) g_tp_card_gate[c] = std::make_unique<CardGate>();
    }
}

void tp_gate_remove(const std::vector<int>& cards) {
    const std::vector<int> sorted = sorted_unique_cards(cards);
    if (sorted.empty()) return;
    const bool multi = sorted.size() > 1;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int c : sorted) {
        auto cit = g_card_active.find(c);
        if (cit != g_card_active.end() && cit->second > 0) --cit->second;
        if (multi) {
            auto it = g_tp_active.find(c);
            if (it != g_tp_active.end() && it->second > 0) --it->second;
        }
    }
}

bool tp_gate_contended(const std::vector<int>& cards) {
    const std::vector<int> sorted = sorted_unique_cards(cards);
    if (sorted.empty()) return false;
    const bool multi = sorted.size() > 1;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int c : sorted) {
        if (multi) {
            auto it = g_tp_active.find(c);
            if (it != g_tp_active.end() && it->second > 1) return true;
        }
        auto pit = g_tp_pause.find(c);
        if (pit != g_tp_pause.end() && pit->second > 0) return true;
        auto git = g_tp_card_gate.find(c);
        if (git != g_tp_card_gate.end() && git->second &&
            git->second->waiting.load(std::memory_order_acquire) > 0)
            return true;
    }
    return false;
}

static std::vector<int> all_active_cards_locked() {
    std::vector<int> out;
    for (const auto& [card, cnt] : g_card_active)
        if (cnt > 0) out.push_back(card);
    return out;
}

TpStepLock::TpStepLock(const std::vector<int>& cards, bool acquire) {
    if (!acquire) return;
    const std::vector<int> sorted = sorted_unique_cards(cards);
    if (sorted.empty()) return;
    gates.reserve(sorted.size());
    {
        std::lock_guard<std::mutex> lk(g_tp_mu);
        for (int c : sorted) {
            auto& p = g_tp_card_gate[c];
            if (!p) p = std::make_unique<CardGate>();
            gates.push_back(p.get());
        }
    }
    for (CardGate* g : gates) g->lock();
    ++t_tp_step_lock_depth;
}

TpStepLock::~TpStepLock() {
    if (gates.empty()) return;
    for (size_t i = gates.size(); i-- > 0;) gates[i]->unlock();
    --t_tp_step_lock_depth;
}

TpCardPause::TpCardPause(const std::vector<int>& c) {
    if (t_tp_step_lock_depth > 0) {
        RAD_ERR("card gate: TpCardPause entered while holding TpStepLock on the same thread; "
                "skipping pause to avoid self-deadlock");
        return;
    }
    /* Brilliance: the gate is a ticket lock and not reentrant, and Radiance 2.12.1 nests pauses on
     * one thread: start() holds one around load_weights(), whose copy_table() takes its own around
     * the n-gram table's pin. With another model serving, the inner one would wait for the outer
     * for good. An outer pause that holds a card already covers the active cards, so an inner one
     * adds nothing. An outer one that found no active card holds nothing and is not counted: a
     * model may be serving by the time the inner one runs (upstream #1641). */
    if (t_tp_pause_depth > 0) return;
    /* Pause every active card in the process (not just `c`), because dev_settle_maps() and
     * pinned host alloc/free (hsa_amd_memory_lock_to_pool / unlock) modify KFD page tables and
     * flush TLBs across all cards in G().dev. Empty `c` explicitly requests pausing all active
     * cards. Always acquired in strictly ascending card order to match TpStepLock. */
    std::vector<int> targets;
    {
        std::lock_guard<std::mutex> lk(g_tp_mu);
        targets = all_active_cards_locked();
        if (!c.empty()) {
            targets.insert(targets.end(), c.begin(), c.end());
            std::sort(targets.begin(), targets.end());
            targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
        }
        for (int card : targets) {
            ++g_tp_pause[card];
            cards.push_back(card);
            auto& p = g_tp_card_gate[card];
            if (!p) p = std::make_unique<CardGate>();
            gates.push_back(p.get());
        }
    }
    for (CardGate* g : gates) g->lock();
    counted = !gates.empty();
    if (counted) ++t_tp_pause_depth;
}

TpCardPause::~TpCardPause() {
    if (counted) --t_tp_pause_depth;
    for (size_t i = gates.size(); i-- > 0;) gates[i]->unlock();
    gates.clear();
    if (cards.empty()) return;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int card : cards) {
        auto it = g_tp_pause.find(card);
        if (it != g_tp_pause.end() && it->second > 0) --it->second;
    }
}

int run_with_card_pause(const std::vector<int>& cards, const std::function<int()>& fn) {
    TpCardPause pause(cards);
    return fn ? fn() : RAD_OK;
}

int run_with_all_cards_pause(const std::function<int()>& fn) {
    TpCardPause pause({});
    return fn ? fn() : RAD_OK;
}

int run_with_step_lock(const std::vector<int>& cards, const std::function<int()>& fn) {
    TpStepLock lock(cards, true);
    return fn ? fn() : RAD_OK;
}

/* The operator's RADIANCE_* names, captured at construction for the diagnostics report. */
Engine::Engine(Config cfg)
    : cfg_(std::move(cfg)), owner_(g_next_owner.fetch_add(1)),
      env_set_(diag::env_names(environ, "RADIANCE_")) {}

/* Every rank's compute stream, the mover's transfer stream and the KV tiers' copy stream,
 * synchronised. A tier copy reads the KV pool long after the step that issued it, and nothing on
 * the compute stream waits for it, so memory leaving the card must wait for it here: a gather over
 * a range just unbacked is a GPU memory fault. The compute stream goes first because the copy is
 * ordered after it. */
int Engine::drain_streams() {
    drain_export_pump();
    drain_p2p_snaps();
    const int device = dev_current();
    int status = RAD_OK;
    for (auto& rank : ranks_) {
        auto check = [&](int rc, const char* stream) {
            if (rc >= 0) return;
            RAD_ERR("memory handoff: rank %d %s did not drain: %s (%s)", rank->index,
                    stream, rad_strerror(rc), rad_dev_last_error());
            if (status >= 0) status = rc;
        };
        /* First: when mover copies use the DMA queue, enqueue waits on the compute stream so its
         * quiesce below covers them too. */
        check(rank->mover.drain_dma(), "mover DMA copies");
        if (rank->ctx.stream()) check(rank->ctx.quiesce(), "compute streams");
        check(rank->mover.sync_transfers(), "expert transfers");
        check(rank->tierx.quiesce(), "KV transfer stream");
    }
    if (map_fence_pending_.load(std::memory_order_acquire)) {
        const int rc = dev_settle_maps();
        if (rc >= 0) map_fence_pending_.store(false, std::memory_order_release);
        else if (status >= 0) status = rc;
    }
    if (device >= 0 && rad_dev_set(device) < 0 && status >= 0) status = RAD_E_DEVICE;
    memory_fence_status_.store(status, std::memory_order_release);
    return status;
}

int Engine::drain_tier_streams() {
    const int device = dev_current();
    int status = RAD_OK;
    for (auto& rank : ranks_) {
        const int rc = rank->tierx.quiesce();
        if (rc < 0) {
            RAD_ERR("KV ownership handoff: rank %d transfer did not drain: %s", rank->index,
                    rad_strerror(rc));
            if (status >= 0) status = rc;
        }
    }
    if (const int rc = ppc_drain_tiers(); rc < 0 && status >= 0) status = rc;
    if (device >= 0 && rad_dev_set(device) < 0 && status >= 0) status = RAD_E_DEVICE;
    if (status < 0) memory_fence_status_.store(status, std::memory_order_release);
    return status;
}

int Engine::drain_restore_events() {
    const int device = dev_current();
    int status = RAD_OK;
    for (auto& rank : ranks_) {
        const int rc = rank->tierx.quiesce_restore();
        if (rc < 0) {
            RAD_ERR("KV handoff restore: rank %d restore event did not complete: %s", rank->index,
                    rad_strerror(rc));
            if (status >= 0) status = rc;
        }
    }
    if (device >= 0 && rad_dev_set(device) < 0 && status >= 0) status = RAD_E_DEVICE;
    if (status < 0) memory_fence_status_.store(status, std::memory_order_release);
    return status;
}

int Engine::report_tier_jobs(std::vector<TierJob>& jobs, const std::vector<char>& ok,
                             uint64_t now) {
    /* A failed restore may have written a follower's shard even when the leader failed first.
     * Shared block IDs cannot be recycled until every rank's transfer has stopped. */
    bool failed = ok.size() < jobs.size();
    for (char good : ok) failed = failed || !good;
    if (failed) RAD_TRY(drain_tier_streams());
    return ranks_[0]->tierx.report_pass(jobs, ok, now);
}

int Engine::prepare_unload() {
    if (!producers_stopped()) return RAD_E_STATE;
#if defined(_WIN32)
    // The final HTTP consumer can reap after the last step. No subsequent
    // scheduler commit will sweep it. Fence every stream before reclaiming.
    if ((card_store_ || threaded_) && sched_.has_deferred()) return release_deferred_quietly();
#endif
    return drain_streams();
}

int Engine::retry_memory_fence() {
    if (producers_stopped()) return prepare_unload();
    /* A parked loop sleeps in hold_point and cannot service a quiet callback. Refuse
     * promptly; unload can retry after an explicit producer shutdown. */
    if (parked_.load(std::memory_order_acquire)) return RAD_E_STATE;
    if (stopping_.load(std::memory_order_acquire) || !serving_.load(std::memory_order_acquire))
        return RAD_E_STATE;
    return run_quiet([] { return RAD_OK; });
}

int Engine::release_deferred_quietly() {
    RAD_TRY(drain_streams());
    sched_.release_deferred();
    return RAD_OK;
}

std::vector<int> Engine::rank_devices() const {
    std::vector<int> cards;
    cards.reserve(ranks_.size());
    for (auto& r : ranks_) cards.push_back(r->device);
    return cards;
}

/* The step loop's rest point for a park: idle, nothing issued that still runs. The streams are
 * drained before the loop answers, so the fleet may page the memory out at once. */
void Engine::hold_point(StallWatch* watch) {
    if (!hold_req_.load(std::memory_order_acquire)) return;
    if (hold_status_.load(std::memory_order_acquire) < 0) return;
    const int status = drain_streams();
    if (status < 0) {
        hold_status_.store(status, std::memory_order_release);
        hold_cv_.notify_all();
        return;
    }
    const std::vector<int> tp_cards = rank_devices();
    tp_gate_remove(tp_cards);
    hold_ack_.store(true, std::memory_order_release);
    /* Wake any run_quiet() caller so it does not wait for the duration of the park. */
    {
        std::lock_guard<std::mutex> qlk(quiet_mu_);
    }
    quiet_cv_.notify_all();
    /* A park lasts as long as the fleet keeps the model off its cards. The loop sleeps until the
     * hold clears or the engine stops, waking once a second besides to mark the step watch, so a
     * model parked for minutes is not reported as a step that stopped (and is not woken a thousand
     * times a second to look). */
    {
        std::unique_lock<std::mutex> lk(hold_mu_);
        while (hold_req_.load(std::memory_order_acquire) && !stopping_.load(std::memory_order_acquire)) {
            hold_cv_.wait_for(lk, std::chrono::seconds(1));
            if (watch) watch->progress();
        }
        lk.unlock();
        tp_gate_add(tp_cards);
    }
    hold_ack_.store(false, std::memory_order_release);
}

void Engine::hold_release() {
    {
        std::lock_guard<std::mutex> lk(hold_mu_);
        hold_req_.store(false, std::memory_order_release);
    }
    hold_cv_.notify_all();
}

void Engine::wake_hold() {
    { std::lock_guard<std::mutex> lk(hold_mu_); }
    hold_cv_.notify_all();
}

std::map<int, int64_t> Engine::parked_ar_bytes() const {
    std::map<int, int64_t> out;
    if (!ar_parked_bytes_fn_ || slot_base_ < 0) return out;
    for (int d : sorted_unique_cards(rank_devices())) {
        const long long b = ar_parked_bytes_fn_(slot_base_, d);
        if (b > 0) out[d] = b;
    }
    return out;
}

int Engine::park(int64_t drain_ms, const PageOut& req, PageResult* got, std::string* why) {
    using clk = std::chrono::steady_clock;
    const auto secs = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };
    const auto t0 = clk::now();
    auto page_out = [&] {
        TpCardPause pause(rank_devices());
        PageOut r = req;
        r.discard_elastic = true;
        return dev_page_out(owner_, r, got);
    };
    /* Already parked: more of it leaves. */
    if (parked_.load()) {
        EngineScope es(owner_, cfg_.served_model_name.c_str());
        const int rc = page_out();
        got->out_s = secs(t0, clk::now());
        if (rc < 0) {
            *why = std::string("paging out failed: ") + rad_dev_last_error();
            return rc;
        }
        return RAD_OK;
    }
    if (!VMem::supported() || ppc_) {
        /* Brilliance: Windows cards have none as soon as a process sees two of them, so a model over
         * several cards does not park in one process either; a job's rank processes follow that. */
        *why = "the card has no virtual memory manager, so nothing can leave it at the same address";
        return RAD_E_UNSUPPORTED;
    }
    SrvPin srv_pin = pin_srv();
    if (!front_ || !srv_pin) {
        *why = "the engine is not serving behind a front";
        return RAD_E_STATE;
    }
    server::Server* const srv = srv_pin.srv;
    const std::string& name = cfg_.served_model_name;
    auto reattach = [&] {
        if (!srv_is_closing() && !stop_requested_.load(std::memory_order_acquire) &&
            !front_->stopping() && loop_status_.load(std::memory_order_acquire) >= 0)
            front_->attach(name, front_aliases_copy(), srv);
    };
    if (!front_->detach(name, (int)std::min<int64_t>(drain_ms, INT32_MAX))) {
        RAD_WARN("model %s: responses still open after %lld ms; ending them to park",
                 name.c_str(), (long long)drain_ms);
        srv->end_streams(true);
        const bool gone = front_->detach(name, 60000);
        srv->end_streams(false);
        if (!gone) {
            *why = "responses still held a minute after they were ended";
            reattach();
            return RAD_E_STATE;
        }
    }
    hold_status_.store(RAD_OK, std::memory_order_release);
    hold_req_.store(true, std::memory_order_release);
    sched_.wake();
    for (int i = 0; i < 60000 && !hold_ack_.load(std::memory_order_acquire); ++i) {
        if (loop_status_.load(std::memory_order_acquire) < 0 ||
            hold_status_.load(std::memory_order_acquire) < 0 ||
            stop_requested_.load(std::memory_order_acquire) ||
            front_->stopping() || srv_is_closing()) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!hold_ack_.load(std::memory_order_acquire)) {
        hold_release();
        reattach();
        const int status = hold_status_.load(std::memory_order_acquire);
        *why = status < 0 ? "the device streams did not drain; memory remains resident"
                          : "the step loop did not come to rest";
        return status < 0 ? status : RAD_E_STATE;
    }
    const auto t1 = clk::now();
    EngineScope es(owner_, name.c_str());
    /* What need not be copied: the expert slab once its units are back at their host copies
     * (the heat engine fills it again after the restore), the KV cache once its index is reset
     * (nothing runs, so no block is live), and the activation arena above its fixed region:
     * transients live within one step, and the loop rests between steps. A unit still in a slot
     * the arena lent keeps the arena copied. */
    /* Reclaim can itself submit copies. Any failure aborts the handoff before paging or
     * discarding memory, and leaves the engine owned and charged for a fenced retry. */
    auto refuse = [&](int status, const char* operation, bool fence_failed = false) {
        /* Only a failed device fence leaves the step loop unable to trust stream ordering and
         * forces a fenced retry. Recall/slab/loan errors abort before paging or discarding any
         * memory and leave the resident model serving after reattach. */
        if (fence_failed) memory_fence_status_.store(status, std::memory_order_release);
        (void)xflex_settle();
        *why = std::string(operation) + "; memory remains owned";
        hold_release();
        reattach();
        return status;
    };
    std::vector<std::pair<const void*, int64_t>> spare;
    for (auto& r : ranks_) {
        if (rad_dev_set(r->device) < 0) return refuse(RAD_E_DEVICE, "selecting the park device failed");
        if (r->mover.flex_capacity() > 0) {
            for (int lender : {Mover::kLendKV, Mover::kLendArena, Mover::kLendFleet})
                if (const int rc = r->mover.reclaim(lender, 0, &r->heat); rc < 0)
                    return refuse(rc, "recalling expert slots failed");
        }
        /* A prompt chunk cut here left the next chunk's first layers staged in the arena's top,
         * which is discarded below. */
        r->stager.forget_ring();
        if (r->heat.enabled())
            if (const int rc = r->mover.drop_slab(&r->heat, &spare); rc < 0)
                return refuse(rc, "emptying the expert slab failed");
        const int64_t fixed = r->program.arena_fixed_bytes, top = r->ctx.arena_bytes();
        if (r->ctx.arena_base() && top > fixed && r->mover.loan_held(Mover::kLendArena) == 0)
            spare.push_back({ (const char*)r->ctx.arena_base() + fixed, top - fixed });
    }
    if (const int rc = drain_streams(); rc < 0)
        return refuse(rc, "post-recall device fence failed", true);
    int unback_rc = RAD_OK;
    const char* unback_op = nullptr;
    {
        TpCardPause pause(rank_devices());
        for (auto& r : ranks_) {
            if (rad_dev_set(r->device) < 0) {
                unback_rc = RAD_E_DEVICE;
                unback_op = "selecting the park device failed";
                break;
            }
            if (r->mover.loan_held(Mover::kLendFleet) == 0) {
                if (const int rc = r->mover.set_loan(Mover::kLendFleet, 0); rc < 0) {
                    unback_rc = rc;
                    unback_op = "withdrawing the expert loan failed";
                    break;
                }
                if (const int rc = r->xflex.decommit(0, r->xflex.size()); rc < 0) {
                    unback_rc = rc;
                    unback_op = "unbacking the expert loan failed";
                    break;
                }
            }
        }
        if (unback_rc >= 0 && !spare.empty()) dev_page_discard(owner_, spare);
    }
    if (unback_rc < 0) return refuse(unback_rc, unback_op);
    xflex_restore_.clear();
    (void)xflex_settle();
    if (cfg_.prefix_cache) {
        /* Finish any in-flight or waiting VRAM->host writebacks while the VRAM KV blocks are
         * still intact, then drop only VRAM residency so host-tiered entries and reachable
         * linear-state snapshots survive across park/unpark. */
        if (pump_ && !ranks_.empty() && ranks_[0]->tierx.enabled() &&
            rad_dev_set(ranks_[0]->device) >= 0) {
            const auto lk = sched_.hold();
            while ((!pump_->copy.empty() || ranks_[0]->tiers.writeback_waiting()) && flush_copies()) {}
        }
        (void)sched_.drop_vram_prefix_cache();
    }
    {
        std::string merge_err;
        if (const int mrc = merge_before_park(&merge_err); mrc < 0)
            return refuse(mrc, ("restoring merged LoRA base weights failed: " + merge_err).c_str());
    }
    const auto t2 = clk::now();
    const int rc = page_out();
    got->quiet_s = secs(t0, t1);
    got->slab_s = secs(t1, t2);
    got->out_s = secs(t2, clk::now());
    if (rc < 0) {
        /* Whatever left comes back, and the model serves as before. */
        *why = std::string("paging out failed: ") + rad_dev_last_error();
        if (page_back_in(nullptr) < 0)
            fatal("model %s: paging rollback failed; refusing to resume with missing weights or backing",
                  name.c_str());
        hold_release();
        reattach();
        return rc;
    }
    if (ar_park_fn_ && slot_base_ >= 0) {
        /* Recorded pass tapes bake raw AR scratch pointers into AQL argument blocks, so drop
         * them before freeing the scratch; they re-record with the restored pointers after unpark. */
        for (auto& rk : ranks_)
            if (rk) rk->ctx.drop_tapes();
        long long freed = 0;
        {
            TpCardPause pause(rank_devices());
            freed = ar_park_fn_(slot_base_);
        }
        if (freed > 0) {
            for (const auto& [d, b] : parked_ar_bytes())
                got->freed[d] += b;
            RAD_INFO("model %s: parked all-reduce scratch (%s freed)",
                     name.c_str(), humanb(freed).c_str());
        }
    }
    parked_.store(true, std::memory_order_release);
    return RAD_OK;
}

int64_t Engine::flex_bytes() const {
    const int64_t x = xflex_bytes_.load(std::memory_order_acquire);
    if (ranks_.empty() || !ranks_[0]->kv.flex()) return x;
    int64_t committed = 0;
    for (const auto& r : ranks_) committed = std::max(committed, r->pools.kv().committed());
    return x + std::max<int64_t>(committed - flex_floor_bytes_, 0);
}

int64_t Engine::flex_release(int64_t bytes, bool preempt, int64_t wait_ms, bool kv) {
    if (bytes <= 0 || ranks_.empty() || parked_.load()) return 0;
    const bool has_kv = kv && ranks_[0]->kv.flex();
    if (!has_kv && xflex_bytes_.load() <= 0) return 0;
    std::unique_lock<std::mutex> lk(flex_mu_);
    if (flex_pending_.load(std::memory_order_acquire)) return RAD_E_STATE;
    flex_want_ = bytes;
    flex_preempt_ = preempt;
    flex_kv_ = has_kv;
    /* One owner holds this handoff until completion or timeout. A service that was waiting
     * on the mutex must recheck pending before touching this or a subsequent request. */
    flex_got_ = 0;
    flex_done_ = false;
    flex_status_ = RAD_OK;
    flex_pending_.store(true, std::memory_order_release);
    sched_.wake();
    flex_cv_.wait_for(lk, std::chrono::milliseconds(wait_ms), [&] {
        return flex_done_ || stopping_.load(std::memory_order_acquire);
    });
    flex_pending_.store(false, std::memory_order_release);
    return flex_done_ && flex_status_ < 0 ? flex_status_ : std::max<int64_t>(flex_got_, 0);
}

/* On the step loop's thread, between steps with nothing issued ahead: the expert slab's fleet loan
 * first, then (unless only the experts' flex was asked for) the cache's free top, the prefix
 * cache and, with `flex_preempt_`, the running requests, until `flex_want_` bytes can go; then the
 * mark moves on every rank and the stripes above it are unbacked. */
void Engine::flex_service() {
    if (!flex_pending_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(flex_mu_);
    if (!flex_pending_.load(std::memory_order_acquire) || flex_done_) return;
    flex_status_ = drain_streams();
    if (flex_status_ < 0) {
        flex_done_ = true;
        flex_cv_.notify_all();
        return;
    }
    /* The experts' loan first: giving it back is an address change for each unit in it. */
    int64_t xgot = 0;
    {
        TpCardPause pause(rank_devices());
        xgot = xflex_give(flex_want_);
    }
    if (xgot < 0) {
        flex_status_ = (int)xgot;
        memory_fence_status_.store(flex_status_, std::memory_order_release);
        flex_done_ = true;
        flex_cv_.notify_all();
        return;
    }
    if (xgot >= flex_want_ || !flex_kv_) {
        flex_got_ = xgot;
        flex_done_ = true;
        flex_cv_.notify_all();
        return;
    }
    KVManager& k0 = ranks_[0]->kv;
    const int64_t tb = std::max<int64_t>(k0.flex_token_bytes(), 1);
    const int64_t want = (flex_want_ - xgot + tb - 1) / tb;
    const int64_t floor_loan = k0.flex_floor_loan();
    const int64_t cur = sched_.locked([&] { return k0.loan_tokens(); });
    /* spare_tokens() counts from the top of the carve, and a flex carve's top is the unbacked
     * reservation: what is free below the live mark is that less the loan. Never below the floor
     * the claim pays for. */
    auto room_locked = [&] {
        return std::max<int64_t>(std::min(k0.spare_tokens() - cur, floor_loan - cur), 0);
    };
    auto room = [&] { return sched_.locked(room_locked); };
    int64_t spare = room();
    /* What the floor lets go however empty the cache is. Past that, evicting or preempting costs
     * conversations and frees nothing the fleet can have. */
    const int64_t goal = std::min(want, std::max<int64_t>(floor_loan - cur, 0));
    if (spare < goal && cfg_.prefix_cache) {
        (void)sched_.evict_prefix_until([&] { return room_locked() >= goal; });
        spare = room();
    }
    if (spare < goal && flex_preempt_) {
        const int n = sched_.preempt_until([&] { return room_locked() >= goal; });
        if (sched_.has_deferred()) sched_.release_deferred();
        if (n > 0)
            RAD_INFO("flex: %d running request(s) go back to the queue so a higher-priority model "
                     "takes the cache", n);
        spare = room();
    }
    const int64_t take = std::min(goal, spare);
    int64_t before = 0;
    for (const auto& r : ranks_) before = std::max(before, r->pools.kv().committed());
    if (take > 0 && sched_.locked([&] { return k0.set_loan(cur + take); }) == RAD_OK) {
        for (size_t i = 1; i < ranks_.size(); ++i) (void)ranks_[i]->kv.set_loan(cur + take);
        TpCardPause pause(rank_devices());
        for (auto& r : ranks_) {
            (void)rad_dev_set(r->device);
            if (const int rc = r->kv.flex_unback_above(cur + take); rc < 0)
                RAD_WARN("flex: rank %d could not unback its cache above the new mark: %s (%s)",
                         r->index, rad_strerror(rc), rad_dev_last_error());
        }
        (void)rad_dev_set(ranks_[0]->device);
    }
    int64_t after = 0;
    for (const auto& r : ranks_) after = std::max(after, r->pools.kv().committed());
    flex_got_ = xgot + std::max<int64_t>(before - after, 0);
    RAD_INFO("flex: asked for %s, the cache could give %lld of %lld tokens, gave back %s",
             humanb(flex_want_).c_str(), (long long)take, (long long)want, humanb(flex_got_).c_str());
    flex_done_ = true;
    flex_cv_.notify_all();
}

/* The slab's backed bytes a card after a recall, the most any rank still has backed; also clears
 * what the slab asks the fleet for. */
int64_t Engine::xflex_settle() {
    int64_t left = 0;
    for (auto& r : ranks_) left = std::max(left, r->xflex.committed());
    xflex_bytes_.store(left, std::memory_order_release);
    xflex_want_.store(0, std::memory_order_release);
    return left;
}

/* On the step loop, every stream drained: the slab's units in the fleet's slots past the new loan
 * go back to their host copies (Mover::reclaim), and the granules they leave are unbacked. The
 * bytes given back on each card. The slab does not grow again for five seconds, so the model that
 * asked for the room gets it first. */
int64_t Engine::xflex_give(int64_t bytes) {
    const int64_t current = xflex_bytes_.load(std::memory_order_acquire);
    if (bytes <= 0 || current <= 0) return 0;
    const int64_t granule = std::max<int64_t>(VMem::granularity(), 1);
    const int64_t amount = bytes >= current ? current : align_up(bytes, granule);
    const int64_t target = std::max<int64_t>(current - amount, 0);
    std::vector<int64_t> keep(ranks_.size()), offer(ranks_.size());
    int64_t previous_usable = current;
    /* Physical backing can differ after a failed grow. A recall may reduce, never increase,
     * each rank's published capacity. Any still-held units remain physically backed. */
    for (size_t index = 0; index < ranks_.size(); ++index) {
        auto& rank = *ranks_[index];
        if (rad_dev_set(rank.device) < 0) return RAD_E_DEVICE;
        const int64_t suffix = rank.xflex.committed_suffix();
        const int64_t usable = std::min(rank.mover.loan_offered(Mover::kLendFleet), suffix);
        previous_usable = std::min(previous_usable, usable);
        offer[index] = std::min(target, usable);
        if (rank.mover.flex_capacity() > 0) {
            const int status = rank.mover.reclaim(Mover::kLendFleet, offer[index], &rank.heat);
            if (status < 0) return status;
        }
        const int64_t held = align_up(rank.mover.loan_held(Mover::kLendFleet), granule);
        if (held > suffix) return RAD_E_STATE;
        keep[index] = std::max(offer[index], held);
    }
    for (size_t index = 0; index < ranks_.size(); ++index)
        RAD_TRY(ranks_[index]->mover.set_loan(Mover::kLendFleet, offer[index]));
    int status = RAD_OK;
    for (size_t index = 0; index < ranks_.size(); ++index) {
        auto& rank = *ranks_[index];
        int rc = rad_dev_set(rank.device);
        if (rc >= 0) rc = rank.xflex.decommit(0, std::max<int64_t>(rank.xflex.size() - keep[index], 0));
        if (rc < 0) {
            RAD_WARN("expert flex: rank %d backing recall failed: %s (%s)", rank.index,
                     rad_strerror(rc), rad_dev_last_error());
            if (status >= 0) status = rc;
        }
    }
    (void)rad_dev_set(ranks_[0]->device);
    const int64_t remaining = xflex_settle();
    xflex_retry_ns_ = rad_mono_ns() + 5000000000ull;
    if (status < 0) return status;
    const int64_t released = std::max<int64_t>(current - remaining, 0);
    if (released > 0) xflex_restore_.recalled(previous_usable, *std::min_element(offer.begin(), offer.end()));
    if (released > 0)
        RAD_INFO("expert flex: the slab gave back %s a card, keeps %s", humanb(released).c_str(),
                 humanb(remaining).c_str());
    return released;
}

/* Full suffix commits are idempotent. In particular, a previous partial TP operation may have
 * left fewer pages on one rank than the fleet's conservative maximum reports. Never skip those
 * pages just because another rank still has them. A failed grow keeps its partial backing
 * charged and its old loans unchanged; rolling back the whole range could unmap live experts. */
int Engine::xflex_grow_to(int64_t bytes, ExpertMemoryOps& memory, const std::vector<int>& cards) {
    if (bytes <= 0 || memory.rank_count() != ranks_.size()) return RAD_E_INVAL;
    int64_t missing = 0;
    for (size_t rank = 0; rank < ranks_.size(); ++rank) {
        const VMem& range = memory.memory(rank);
        if (bytes > range.size()) return RAD_E_INVAL;
        missing = std::max(missing, bytes - range.committed_bytes(range.size() - bytes, bytes));
    }
    const bool granted = missing > 0;
    if (broker_) {
        if (granted && !broker_->flex_grow(cards, missing)) return RAD_E_FULL;
    } else if (!desktop_capacity_ || ranks_.size() != 1 || bytes > xflex_cap_) {
        return RAD_E_INVAL;
    }
    struct Reservation {
        VramBroker* broker;
        ~Reservation() { if (broker) broker->flex_done(); }
    } reservation{granted ? broker_ : nullptr};
    TpCardPause pause(cards);
    for (size_t rank = 0; rank < ranks_.size(); ++rank) {
        int status = memory.select(rank);
        if (status >= 0) {
            VMem& range = memory.memory(rank);
            status = memory.commit(rank, range.size() - bytes, bytes);
        }
        if (status < 0) {
            if (const int fence = memory.settle(); fence < 0) {
                map_fence_pending_.store(true, std::memory_order_release);
                memory_fence_status_.store(fence, std::memory_order_release);
            }
            xflex_settle();
            return status;
        }
    }
    /* A previous commit may have mapped its pages but failed the translation-settle step.
     * Even an entirely idempotent retry must complete that fence before exposing the pages. */
    const int settled = memory.settle();
    if (settled < 0) {
        map_fence_pending_.store(true, std::memory_order_release);
        memory_fence_status_.store(settled, std::memory_order_release);
        xflex_settle();
        return settled;
    }
    if (map_fence_pending_.load(std::memory_order_acquire) && drain_streams() < 0)
        return memory_fence_status();
    for (size_t rank = 0; rank < ranks_.size(); ++rank) {
        const VMem& range = memory.memory(rank);
        if (!range.is_committed(range.size() - bytes, bytes)) {
            xflex_settle();
            return RAD_E_STATE;
        }
    }
    for (auto& rank : ranks_) {
        if (rank->mover.loan_offered(Mover::kLendFleet) < bytes)
            RAD_TRY(rank->mover.set_loan(Mover::kLendFleet, bytes));
    }
    xflex_settle();
    return RAD_OK;
}

int Engine::xflex_grow(int64_t bytes) {
    struct RankMemory final : ExpertMemoryOps {
        std::vector<std::unique_ptr<Rank>>& ranks;
        explicit RankMemory(std::vector<std::unique_ptr<Rank>>& r) : ranks(r) {}
        size_t rank_count() const override { return ranks.size(); }
        VMem& memory(size_t rank) override { return ranks[rank]->xflex; }
        int select(size_t rank) override { return rad_dev_set(ranks[rank]->device); }
    } memory(ranks_);
    return xflex_grow_to(bytes, memory, rank_devices());
}

/* Poll on the step thread only. A negative target leaves the gate and streams alone.
 * No HIP calls for a steady-state reading. */
int64_t Engine::desktop_target() {
#if defined(_WIN32) && defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
    const uint64_t now = rad_mono_ns();
    if (now < desktop_poll_ns_) return -1;
    desktop_poll_ns_ = now + 250000000ull;
    const int64_t room = dev_desktop_room(ranks_[0]->device, desktop_capacity_);
    if (room < 0 && !desktop_blind_)
        RAD_WARN("adaptive VRAM: counters unavailable, returning movable backing");
    desktop_blind_ = room < 0;
    const int64_t cur = xflex_bytes_.load(std::memory_order_acquire);
    const int64_t target = desktop_expert_target(cur, xflex_cap_, VMem::granularity(),
                                                  room, desktop_reserve_, now >= xflex_retry_ns_);
    if (target != cur) return target;
#endif
    return -1;
}

/* Called with no outstanding batch or step lock. Pausing before releasing a step
 * lock would deadlock. Recheck growth after the drain, which can take a while. */
int Engine::desktop_resize(int64_t target) {
    const int64_t cur = xflex_bytes_.load(std::memory_order_acquire);
    if (target > cur) {
        desktop_poll_ns_ = 0;
        target = std::min(target, desktop_target());
        if (target < 0) return RAD_OK;
    }
    if (target > cur) {
        const int rc = xflex_grow(target);
        if (rc >= 0) {
            RAD_INFO("adaptive VRAM: backed %s of %s for movable experts",
                     humanb(target).c_str(), humanb(xflex_cap_).c_str());
            return RAD_OK;
        }
        // Losing a race to another allocation is recoverable. A device error or
        // failed translation fence is not. Only return newly mapped, unused pages.
        if (rc != RAD_E_NOMEM || map_fence_pending_.load(std::memory_order_acquire)) return rc;
        xflex_retry_ns_ = rad_mono_ns() + 5000000000ull;
        RAD_WARN("adaptive VRAM: no room to grow, keeping the existing loan");
        target = cur;
    }
    TpCardPause pause(rank_devices());
    const int64_t released = xflex_give(xflex_bytes_.load(std::memory_order_acquire) - target);
    if (released < 0) {
        memory_fence_status_.store((int)released, std::memory_order_release);
        return (int)released;
    }
    return RAD_OK;
}

/* Every tenth of a second on the step loop. While recently busy, or restoring backing a
 * peer's recall removed, the slab grows by up to a GiB into memory the fleet says no model
 * holds. Idle restoration stops at its previous watermark and never advertises eviction demand.
 * The slab grows again only once the units fill what it already has, leaving no more than the turnover slots and
 * half a step empty (an empty slot is VRAM nothing uses). A refusal is remembered, so the fleet
 * can make room for it (expert_flex_wanted), and asked again a second later; a backing that fails
 * waits five seconds. */
void Engine::xflex_tick(bool busy, const std::vector<int>& cards) {
    if (xflex_cap_ <= 0 || !broker_) return;
    const uint64_t now = rad_mono_ns();
    if (busy) xflex_busy_ns_ = now;
    if (now - xflex_ns_ < 100000000ull) return;
    xflex_ns_ = now;
    const int64_t cur = xflex_bytes_.load(std::memory_order_acquire);
    // Physical charge is the maximum across ranks. Only a settled suffix offered on
    // every rank is usable, and can satisfy an idle restoration watermark.
    int64_t usable = map_fence_pending_.load(std::memory_order_acquire) ? 0 : cur;
    for (const auto& rank : ranks_)
        usable = std::min({usable, rank->xflex.committed_suffix(),
                           rank->mover.loan_offered(Mover::kLendFleet)});
    const bool idle_restore = now - xflex_busy_ns_ > 5000000000ull;
    const int64_t restore_limit = xflex_restore_.limit(usable, xflex_cap_);
    const int64_t limit = idle_restore ? restore_limit : xflex_cap_;
    if (idle_restore) xflex_want_.store(0, std::memory_order_release);
    if (usable >= limit) {
        xflex_want_.store(0, std::memory_order_release);
        return;
    }
    if (now < xflex_retry_ns_ || (idle_restore && !xflex_restore_.ready(now))) return;
    const Mover& m0 = ranks_[0]->mover;
    const int64_t g = std::max<int64_t>(VMem::granularity(), 1);
    int64_t step = std::min<int64_t>(((int64_t)1 << 30) / g * g, limit - usable);
    if (usable == cur) {
        const int64_t spare = m0.flex_offered_bytes() - m0.flex_used_bytes() - m0.turnover_bytes();
        if (spare > step / 2) return;
        /* Fit the tail of the tightest card without remapping for every spare page. Only
         * size ordinary growth here: a repair can need fewer pages than its loan delta.
         * Room is a hint; flex_grow still reserves the exact bytes across all ranks. */
        const int64_t chunk = align_up(int64_t{128} << 20, g);
        if (step > chunk) {
            const int64_t room = broker_->flex_room(cards);
            if (room < step) {
                step = room / chunk * chunk;
                if (step > 0 && spare > step / 2) return;
            }
        }
    }
    struct RankMemory final : ExpertMemoryOps {
        std::vector<std::unique_ptr<Rank>>& ranks;
        explicit RankMemory(std::vector<std::unique_ptr<Rank>>& r) : ranks(r) {}
        size_t rank_count() const override { return ranks.size(); }
        VMem& memory(size_t rank) override { return ranks[rank]->xflex; }
        int select(size_t rank) override { return rad_dev_set(ranks[rank]->device); }
    } memory(ranks_);
    const int64_t to = usable + step;
    const int status = step > 0 ? xflex_grow_to(to, memory, cards) : RAD_E_FULL;
    (void)rad_dev_set(ranks_[0]->device);
    if (status < 0) {
        if (status == RAD_E_FULL) {
            xflex_want_.store(xflex_restore_.refused(now, idle_restore, xflex_cap_ - usable),
                              std::memory_order_release);
            if (!idle_restore) xflex_retry_ns_ = now + 1000000000ull;
        } else {
            xflex_want_.store(0, std::memory_order_release);
            xflex_retry_ns_ = now + 5000000000ull;
            RAD_WARN("expert flex: growing to %s a card failed: %s (%s)",
                     humanb(to).c_str(), rad_strerror(status), rad_dev_last_error());
        }
        return;
    }
    xflex_want_.store(0, std::memory_order_release);
    (void)xflex_restore_.limit(to, xflex_cap_);
    if (idle_restore && to >= restore_limit)
        RAD_INFO("expert flex: restored previous %s of backing a card while idle; "
                 "cached expert fill continues", humanb(to).c_str());
    if (to >= xflex_cap_ || cur == 0)
        RAD_INFO("expert flex: the slab grows into memory no model holds: %s a card of up to %s",
                 humanb(to).c_str(), humanb(xflex_cap_).c_str());
}

/* What the fleet could still grow the cache by, for admission, every tenth of a second. */
void Engine::flex_room_tick(uint64_t now_ns) {
    if (!broker_ || ranks_.empty() || !ranks_[0]->kv.flex()) return;
    if (now_ns - flex_room_ns_ < 100000000ull) return;
    flex_room_ns_ = now_ns;
    const int64_t tb = std::max<int64_t>(ranks_[0]->kv.flex_token_bytes(), 1);
    ranks_[0]->kv.set_flex_room(broker_->flex_room(rank_devices()) / tb);
}

int64_t Engine::release_host_spare() {
    if (!parked_.load() || ck_released_.load() || !ck_store_.enabled() || ck_store_.used_slots() > 0) return 0;
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    ck_slot_   = ck_store_.slot_bytes();
    ck_cap_    = ck_store_.cap_bytes();
    ck_slots_  = ck_store_.capacity();
    ck_pinned_ = ck_store_.pinned_bytes();
    {
        TpCardPause pause(rank_devices());
        ck_store_.close();
    }
    ck_released_.store(true, std::memory_order_release);
    return ck_pinned_;
}

int Engine::repin_host_spare(std::string* why) {
    if (!ck_released_.load()) return RAD_OK;
    const bool force_buffered = cfg_.checkpoint_io == "buffered";
    int rc = RAD_OK;
    {
        TpCardPause pause(rank_devices());
        rc = cfg_.checkpoint_dir.empty()
                 ? ck_store_.open(ck_slot_, ck_cap_)
                 : ck_store_.open_disk(cfg_.checkpoint_dir.c_str(), ck_slot_, ck_slots_,
                                       (int)cfg_.checkpoint_staging_slots,
                                       /*allow_buffered=*/true, force_buffered);
    }
    if (rc != RAD_OK) {
        *why = cfg_.checkpoint_dir.empty()
                   ? "the checkpoint slots' " + humanb(ck_pinned_) +
                         " of pinned host memory could not be pinned again: " + rad_strerror(rc)
                   : "the disk checkpoint store in " + cfg_.checkpoint_dir + " (" +
                         humanb(ck_pinned_) + " pinned staging) could not be reopened: " +
                         rad_strerror(rc);
        return rc;
    }
    ck_released_.store(false, std::memory_order_release);
    return RAD_OK;
}

int Engine::unpark(std::string* why) { return unpark_with(why, nullptr); }

int Engine::page_back_in(int64_t* left) {
    std::vector<PageSpan> refill;
    {
        TpCardPause pause(rank_devices());
        if (const int rc = dev_page_in_begin(owner_, left, &refill); rc < 0) return rc;
    }
    /* Hold the card gate across all active cards while refill_weights() pins host staging buffers
     * and issues async GPU copy blits, so neither its KFD host-pin lock/unlock nor its GPU copy
     * stream collides with a co-resident model's active compute kernels. */
    int frc = RAD_OK;
    {
        std::vector<int> hold_cards = rank_devices();
        {
            std::lock_guard<std::mutex> lk(g_tp_mu);
            const std::vector<int> active = all_active_cards_locked();
            hold_cards.insert(hold_cards.end(), active.begin(), active.end());
        }
        TpStepLock gpu_active(hold_cards, true);
        frc = refill_weights(refill, "restore", [this] { return dev_page_in_cleared(owner_); });
    }
    int erc = RAD_OK;
    std::string elastic_why;
    int irc = RAD_OK;
    {
        TpCardPause pause(rank_devices());
        /* Drain in-flight page-in copies and swap their mappings BEFORE committing elastic VMem
         * ranges and settling page tables on the same cards. */
        irc = dev_page_in_end(owner_);
        if (frc >= 0 && irc >= 0) {
            erc = dev_page_in_elastic(owner_);
            if (erc < 0) {
                const char* w = rad_dev_last_error();
                elastic_why = w && *w ? w : rad_strerror(erc);
            }
        }
    }
    if (frc < 0) {
        device_set_error("the weights paged back empty could not be read from the container again (%s)",
                         rad_strerror(frc));
        return frc;
    }
    if (irc < 0) return irc;
    if (erc < 0) {
        device_set_error("the KV cache and expert ranges could not be backed again: %s",
                         elastic_why.c_str());
        return erc;
    }
    /* The elastic KV pool was discarded on park and re-backed with fresh, uninitialised pages.
     * Re-initialise the kvstream residency maps and control counters carved out of it on every
     * rank (as configure_kv does at bring-up) and reset stream_prev_ so cumulative counter deltas
     * start from zero again. Hold TpStepLock across rank_devices() so async GPU memsets cannot
     * overlap concurrent KFD host pinning (repin_host_spare). */
    {
        TpStepLock gpu_active(rank_devices(), true);
        const int prev_dev = dev_current();
        for (auto& r : ranks_) {
            if (r->kv.stream_cost().groups <= 0) continue;
            if (rad_dev_set(r->device) < 0) {
                (void)rad_dev_set(prev_dev);
                device_set_error("selecting rank %d device for kvstream restore failed", r->index);
                return RAD_E_DEVICE;
            }
            if (const int krc = kvstream_fill(r->kv); krc < 0) {
                (void)rad_dev_set(prev_dev);
                device_set_error("kvstream maps on rank %d could not be re-initialised after restore: %s",
                                 r->index, rad_strerror(krc));
                return krc;
            }
        }
        (void)rad_dev_set(prev_dev);
    }
    stream_prev_.clear();
    stream_pending_past_ring_ = 0;
    return RAD_OK;
}

int Engine::unpark_live(std::string* why, int64_t* left) {
    *left = 0;
    return unpark_with(why, left);
}

/* unpark() with `left` null, unpark_live() otherwise: the memory comes back (whole, or live with
 * `left` bytes still in host memory), the step loop leaves its rest, and the front routes to the
 * model again. */
int Engine::unpark_with(std::string* why, int64_t* left) {
    if (!parked_.load()) return RAD_OK;
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    /* Restore parked all-reduce scratch before paging pools back in, releasing only enough VMem
     * spares on each affected card to satisfy hipExtMallocWithFlags / hipMalloc. Spares released
     * to the driver are wiped asynchronously, so retry briefly on RAD_E_NOMEM without holding
     * TpCardPause across sleeps. */
    bool ar_restored = false;
    if (ar_restore_fn_ && ar_parked_bytes_fn_ && slot_base_ >= 0) {
        const std::vector<int> devs = sorted_unique_cards(rank_devices());
        bool need_restore = false;
        for (int d : devs) {
            const long long need = ar_parked_bytes_fn_(slot_base_, d);
            if (need > 0) {
                (void)dev_vmem_trim_bytes(d, need + (128LL << 20));
                need_restore = true;
            }
        }
        if (need_restore) {
            int arc = RAD_OK;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
            for (;;) {
                {
                    TpCardPause pause(devs);
                    arc = ar_restore_fn_(slot_base_);
                }
                if (arc != RAD_E_NOMEM || std::chrono::steady_clock::now() >= deadline) break;
                for (int d : devs) {
                    const long long need = ar_parked_bytes_fn_(slot_base_, d);
                    if (need > 0) (void)dev_vmem_trim_bytes(d, need + (128LL << 20));
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            if (arc < 0) {
                *why = "restoring all-reduce scratch failed";
                return arc;
            }
            ar_restored = true;
        }
    }
    /* The snapshot store is pinned again beside the page-in (q27's 4 GiB takes 0.2-0.3 s), not
     * before it: neither waits on the other, and the step loop stays at rest until both are done.
     * On a failure of either the fleet unloads the model, so the order of the two is free. */
    std::string pin_why;
    int pin_rc = RAD_OK;
    std::thread pin;
    if (ck_released_.load())
        pin = std::thread([&] {
            EngineScope pes(owner_, cfg_.served_model_name.c_str());
            pin_rc = repin_host_spare(&pin_why);
        });
    const int prc = page_back_in(left);
    if (pin.joinable()) pin.join();
    if (prc < 0) {
        *why = std::string("paging in failed: ") + rad_dev_last_error();
        if (ar_restored && ar_park_fn_) {
            TpCardPause pause(rank_devices());
            (void)ar_park_fn_(slot_base_);
        }
        return prc;
    }
    if (pin_rc < 0) {
        *why = pin_why;
        if (ar_restored && ar_park_fn_) {
            TpCardPause pause(rank_devices());
            (void)ar_park_fn_(slot_base_);
        }
        return pin_rc;
    }
    parked_.store(false, std::memory_order_release);
    hold_release();
    while (hold_ack_.load(std::memory_order_acquire) && !stopping_.load())
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    if (SrvPin srv_pin = pin_srv()) {
        if (!stop_requested_.load(std::memory_order_acquire) && !front_->stopping() &&
            loop_status_.load(std::memory_order_acquire) >= 0)
            front_->attach(cfg_.served_model_name, front_aliases_copy(), srv_pin.srv);
    }
    return RAD_OK;
}

int Engine::run_quiet(const std::function<int()>& fn) {
    std::lock_guard<std::mutex> caller(quiet_call_mu_);
    std::unique_lock<std::mutex> lk(quiet_mu_);
    quiet_fn_ = &fn;
    quiet_done_ = false;
    quiet_pending_.store(true, std::memory_order_release);
    sched_.wake();
    /* Polled for a stop: the step loop may end without passing a step boundary again,
     * or park into hold_point() where quiet_service() does not run. */
    while (!quiet_cv_.wait_for(lk, std::chrono::milliseconds(50), [&] {
        return quiet_done_ || stopping_.load(std::memory_order_acquire) ||
               hold_ack_.load(std::memory_order_acquire) ||
               parked_.load(std::memory_order_acquire);
    })) {}
    quiet_pending_.store(false, std::memory_order_release);
    quiet_fn_ = nullptr;
    return quiet_done_ ? quiet_rc_ : RAD_E_STATE;
}

/* On the step loop's thread, with nothing issued ahead: every rank's streams drained (the compute
 * stream and the mover's, as for a park), then run_quiet's function. */
void Engine::quiet_service() {
    if (!quiet_pending_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(quiet_mu_);
    if (quiet_done_ || !quiet_fn_) return;
    const int dev = dev_current();
    quiet_rc_ = drain_streams();
    if (quiet_rc_ >= 0) {
        for (auto& rk : ranks_) rk->mover.flush_invalidations();
        TpCardPause pause(rank_devices());
        quiet_rc_ = (*quiet_fn_)();
    }
    (void)rad_dev_set(dev);
    quiet_done_ = true;
    quiet_cv_.notify_all();
}

int32_t* Engine::Readback::reserve(int64_t count) {
    if (count <= n) return p;
    if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    p = static_cast<int32_t*>(rad_dev_alloc(count * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED));
    n = p ? count : 0;
    return p;
}

Engine::Readback::~Readback() {
    if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
}

static void destroy_dev_events(const std::vector<RadEvent>& ev, const std::vector<int>& dev) {
    const int prev = dev_current();
    bool switched = false;
    for (size_t i = 0; i < ev.size(); ++i) {
        if (!ev[i]) continue;
        if (i < dev.size() && dev[i] >= 0) { (void)rad_dev_set(dev[i]); switched = true; }
        rad_event_destroy(ev[i]);
    }
    if (switched && prev >= 0) (void)rad_dev_set(prev);
}

int sync_dev_events(const std::vector<RadEvent>& ev, const std::vector<int>& dev) {
    const int prev = dev_current();
    bool switched = false;
    int st = RAD_OK;
    for (size_t i = 0; i < ev.size(); ++i) {
        if (!ev[i]) continue;
        if (i < dev.size() && dev[i] >= 0) { (void)rad_dev_set(dev[i]); switched = true; }
        const int es = rad_event_sync(ev[i]);
        if (es < 0 && st >= 0) st = es;
    }
    if (switched && prev >= 0) (void)rad_dev_set(prev);
    return st;
}

Engine::ExportEvents::~ExportEvents() { destroy_dev_events(ev, dev); }

Engine::P2PSnapPending::~P2PSnapPending() { destroy_dev_events(d2h_ev, d2h_dev); }

void Engine::poll_p2p_snaps_locked() {
    if (p2p_snap_pending_.empty()) return;
    const int prev = dev_current();
    bool switched = false;
    for (auto it = p2p_snap_pending_.begin(); it != p2p_snap_pending_.end(); ) {
        bool all_done = true;
        bool err = false;
        for (size_t i = 0; i < it->second.d2h_ev.size(); ++i) {
            if (!it->second.d2h_ev[i]) continue;
            if (i < it->second.d2h_dev.size() && it->second.d2h_dev[i] >= 0) {
                (void)rad_dev_set(it->second.d2h_dev[i]);
                switched = true;
            }
            const int q = rad_event_query(it->second.d2h_ev[i]);
            if (q == 0) { all_done = false; break; }
            if (q < 0) { err = true; break; }
        }
        if (err) {
            /* Fence all ranks before deciding whether either the destination ck_store_ slot or
             * the source P2P snapshot slot is safe to recycle. */
            const bool fenced = sync_dev_events(it->second.d2h_ev, it->second.d2h_dev) >= 0 &&
                                drain_tier_streams() >= 0;
            RAD_ERR("handoff: P2P snapshot D2H persistence failed on checkpoint slot %d; retiring "
                    "slot%s", it->first, fenced ? "" : " (keeping slot and parcel pinned)");
            if (!ranks_.empty()) ranks_[0]->prefix.retire_ckpt_slot(it->first, fenced);
            if (!fenced && it->second.parcel) {
                std::lock_guard<std::mutex> qlk(export_q_mu_);
                parcel_kept_.push_back(it->second.parcel);
            }
            it = p2p_snap_pending_.erase(it);
        } else if (all_done) {
            it = p2p_snap_pending_.erase(it);
        } else {
            ++it;
        }
    }
    if (switched && prev >= 0) (void)rad_dev_set(prev);
}

int Engine::fence_p2p_snap_locked(int32_t ck_slot) {
    auto it = p2p_snap_pending_.find(ck_slot);
    if (it == p2p_snap_pending_.end()) return RAD_OK;
    const int st = sync_dev_events(it->second.d2h_ev, it->second.d2h_dev);
    if (st < 0) {
        if (it->second.parcel) {
            std::lock_guard<std::mutex> qlk(export_q_mu_);
            parcel_kept_.push_back(it->second.parcel);
        }
        p2p_snap_pending_.erase(it);
        return st;
    }
    p2p_snap_pending_.erase(it);
    return RAD_OK;
}

void Engine::drain_p2p_snaps() {
    std::unordered_map<int32_t, P2PSnapPending> pending;
    {
        const auto lk = sched_.hold();
        pending.swap(p2p_snap_pending_);
    }
    for (auto& kv : pending) (void)sync_dev_events(kv.second.d2h_ev, kv.second.d2h_dev);
}

#if defined(_WIN32)
void link_probe_reuse_clear(long long group);
#endif

Engine::~Engine() {
    /* An exception can unwind the engine before the entry catch. Wake peers and our
     * own collective gates before waiting on streams. Preserve an earlier fault. */
    if (ppc_ && std::uncaught_exceptions() && ppc_->rank() == cfg_.ppc_rank && !ppc_->aborted())
        ppc_->startup_exception();
    /* The leader's load that never served: its followers wait in an agreement or for a record. An
     * admitted --plan-only is the ordered stop; anything else is this session's fault. */
    if (ppc_leader() && ppc_->home() && !ppc_->stopped() && !ppc_->aborted()) {
        if (plan_only_admitted()) ppc_->set_stop();
        else ppc_->set_abort(0, ppc::kAbortStartup);
    }
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
    if (threaded_ && threaded_->host.state() != brl::brt::State::Running)
        brl::brt::attempt_monitor::report("rank_host_stopped_before_teardown", RAD_E_STATE, true);
    if (threaded_ && threaded_->ready && !threaded_->hold.close())
        brl::brt::attempt_monitor::report("rank_close", RAD_E_STATE, true);
#endif
    /* The pipeline prototype's mirror thread waits on the plan relay and on parked requests:
     * it goes before anything it could touch does. */
    stopping_.store(true, std::memory_order_release);  // PP2XTP2: hugypufy
    pipe_cv_.notify_all();
    if (pipe_mirror_.joinable()) pipe_mirror_.join();
    /* Brilliance: the pipeline's watch and heartbeat, then this stage is done. */
    pipe_watch_stop_.store(true, std::memory_order_release);
    if (pipe_watch_.joinable()) pipe_watch_.join();
    if (pipe_beat_) pipe_beat_->stop();
    if (pipe_link_ && pipe_link_->ctl() &&
        pipe_link_->ctl()->st[pipe_link_->stage()].state.load(std::memory_order_acquire) != pipe::kStateFailed)
        pipe_link_->set_state(pipe::kStateDone);
    export_pump_stop();
    lora_follow_join();   /* it copies on the card: before the streams are drained */
    if (p2p_stream_sink_) p2p_stream_sink_->close();
    {
        std::lock_guard<std::mutex> lk(p2p_peers_mu_);
        for (auto& pr : p2p_arena_wakes_)
            if (auto a = pr.first.lock()) a->remove_wake(pr.second);
        p2p_arena_wakes_.clear();
    }
    /* A destructor cannot retain ownership for a retry. Do not unwind through allocations
     * the device might still use: the established device-fault policy is a process restart. */
    if (!producers_stopped() || drain_streams() < 0)
        fatal("model %s: refusing to free memory after a failed device fence; exiting for restart",
              cfg_.served_model_name.c_str());
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
    if (threaded_) {
        if (sched_.has_deferred()) sched_.release_deferred();
        threaded_->drained = rank_threads_.empty() && !sched_.has_deferred() && memory_fence_status() >= 0;
        if (threaded_->mapped.active() &&
            (!file_ || !threaded_->mapped.drain(*file_, threaded_->drained, threaded_->ready)))
            brl::brt::attempt_monitor::report("rank_mapping_drain", RAD_E_STATE, true);
        if (!threaded_->drained)
            brl::brt::attempt_monitor::report("rank_drain", RAD_E_STATE, true);
    }
#endif
    export_ev_pool_.clear();
    depth_log_stats("final");
    /* BRT M2: the opt-in's end counters, with the streams drained (nothing when unasked). */
    brt_mem_protect_end();
    /* Brilliance: what the fault poll on steps with no sampled row added to them (collect_step). */
    if (nowait_polls_ > 0)
        RAD_INFO("collective fault poll on steps with no sampled row (final): %lld poll(s), "
                 "mean %.2f us, max %.2f us", (long long)nowait_polls_,
                 (double)nowait_poll_ns_ / 1000.0 / (double)nowait_polls_,
                 (double)nowait_poll_max_ns_ / 1000.0);
    /* The control vector's per-rank direction copies. Uploaded at declare, outside any arena, so
     * nothing else frees them; each rank's copy is freed with that rank's device bound, since the
     * allocator is per device. */
    for (const auto& r : ranks_) {
        if (!r || (size_t) r->index >= cvec_views_.size()) continue;
        const float* d = cvec_views_[(size_t) r->index].dir;
        if (!d) continue;
        if (rad_dev_set(r->device) < 0) continue;
        rad_dev_free((void*) d, RAD_MEM_DEVICE);
        cvec_views_[(size_t) r->index].dir = nullptr;
    }
    cvec_views_.clear();
    merge_release();
    /* --profile-ops prints its final table here, the last point where the program still holds
     * the op table the rows name. */
    if (cfg_.profile_ops) for (auto& r : ranks_) r->ctx.dump_profile();
    if (stream_ctl_p_) rad_dev_free(stream_ctl_p_, RAD_MEM_HOST_PINNED);
    for (int k = 0; k < 2; ++k)
        if (tgate_pid_host_[k]) rad_dev_free(tgate_pid_host_[k], RAD_MEM_HOST_PINNED);
    for (float* p : kld_host_) if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    if (pooled_host_) rad_dev_free(pooled_host_, RAD_MEM_HOST_PINNED);
    kept_free();
    if (lora_follow_ev_) rad_event_destroy(lora_follow_ev_);
    for (auto& r : ranks_) {
        if (r->score_host) rad_dev_free(r->score_host, RAD_MEM_HOST_PINNED);
        for (int k = 0; k < 2; ++k) {
            if (r->te_cols_stage[k])   rad_dev_free(r->te_cols_stage[k], RAD_MEM_HOST_PINNED);
            if (r->te_boosts_stage[k]) rad_dev_free(r->te_boosts_stage[k], RAD_MEM_HOST_PINNED);
        }
    }
    /* Fixed placement can still stage experts. Keep the heat histogram specific to dynamic
     * plans, but report actual traffic for both. Include the rank even in an untagged log
     * so a bounded log tail can be read without the startup messages. */
    for (auto& r : ranks_) {
        const auto m = r->mover.stats();
        if (!r->heat.enabled() && !m.stage_layers && !m.ssd_layers && !m.ram_weights && !m.ssd_reads)
            continue;
        LogRank lr(r->index);
        if (r->heat.enabled()) {
            RAD_INFO("%s", r->heat.report().c_str());
            RAD_INFO("  routing evidence: %llu layer-histograms credited, %llu layer-sweeps found "
                     "nothing new, %llu dropped by a ring shallower than the run-ahead",
                     (unsigned long long)r->heat_credited, (unsigned long long)r->heat_idle,
                     (unsigned long long)r->ctx.route_dropped());
            RAD_INFO("%s", r->mover.report().c_str());
        }
        constexpr double gib = 1.0 / 1073741824.0;
        RAD_INFO("expert transfers: rank %d, %llu RAM weights (%.2f GiB), %llu file reads (%.2f GiB), "
                 "%.2f GiB prefill staged, %llu promotions, %.2f s waiting on windows",
                 r->index, (unsigned long long)m.ram_weights, m.ram_bytes * gib,
                 (unsigned long long)m.ssd_reads, m.ssd_bytes * gib, m.staged_bytes * gib,
                 (unsigned long long)m.promotions, (double)m.ssd_wait_ns * 1e-9);
    }
    /* Brilliance: the stop journal's view of every rank's streams before anything waits on them
     * (util/stoplog.h): a stream that has not drained within the bound is named, with its rank and
     * card, before the unbounded syncs below. Observation only; nothing waits longer than the
     * bound, and nothing here runs with the journal off. */
    const std::string sl_name = "model." + cfg_.served_model_name;
    if (stoplog::active()) stream_probe(sl_name);
    /* Drain the transfer streams before the contexts. Ctx::shutdown drains the compute streams
     * and frees the arena, but the mover's stream also copies into the arena (the prefill
     * stager's ring, lent slab slots) and would otherwise drain only later, with the mover. A fill
     * landing in a freed arena is a GPU memory fault. */
    {
        stoplog::Step st(sl_name + ".transfer_sync", stoplog::bound::kCtxShutdown);
        for (auto& r : ranks_) {
            if (RadStream s = r->mover.transfer_stream()) (void)rad_stream_sync(s);
            r->tierx.quiesce();
        }
    }
    const std::vector<int> teardown_cards = rank_devices();
    TpCardPause pause(teardown_cards);
    /* The step batch's staging, events and media buffers (BatchBuilder), freed BEFORE ctx.shutdown()
     * destroys the rank streams that BatchBuilder::free_media() may sync, and while the ranks' KV
     * managers the scheduler releases sequences into still exist. A process that unloads models
     * would otherwise keep every engine's. */
    {
        stoplog::Step st(sl_name + ".sched_fini", stoplog::bound::kRelease);
        /* The process-per-card follower owns a separate builder. Its last media
         * upload can still need a fence on the borrowed rank stream. */
        fbuild_.reset();
        sched_.fini();
    }
    /* Drain and close the checkpoint store before destroying rank streams/contexts so any
     * in-flight disk writes and RadEvents complete cleanly while the device layer is alive. */
#if defined(_WIN32)
    const auto before_store = card_store_ ? device_pin_counters().engine : 0;
    const auto store_bytes = card_store_ ? ck_store_.pinned_bytes() : 0;
#endif
    ck_store_.close();
#if defined(_WIN32)
    if (card_store_ && !card_store_->freed()) {
        const auto after = device_pin_counters().engine;
        const bool released = after >= 0 && before_store >= after && before_store - after == store_bytes;
        if (!card_store_->confirm_free(ck_store_, {producers_stopped() && memory_fence_status() >= 0, released}))
            RAD_ERR("W3 checkpoint retirement unconfirmed");
    }
#endif
    for (auto& r : ranks_) {
        stoplog::Step st(sl_name + ".rank" + std::to_string(r->index) + ".ctx_shutdown",
                         stoplog::bound::kCtxShutdown);
        /* The mover may still own DMA targeting the compute arena. */
        if (r->mover.detach_compute() < 0)
            fatal("rank %d: refusing to free memory after the mover's copies did not drain: %s",
                  r->index, rad_dev_last_error());
        r->ctx.shutdown();
    }
    /* STOP/leaving can precede a peer abort. Keep pulsing through rank joins, the
     * device fences and every context shutdown. Join before releasing any rank's
     * collective mailboxes or the plugin hooks used by the callback. */
    ppc_gate_watch_.stop();
    if (cards_claimed_) {
        stoplog::Step st(sl_name + ".cards_unclaim", stoplog::bound::kRelease);
        const std::vector<int> cards = rank_devices();
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
        if (threaded_) threaded_->claims_released =
            rad_dev_cards_claim(cards.data(), (int)cards.size(), 0) == RAD_OK;
        else
#endif
        (void)rad_dev_cards_claim(cards.data(), (int)cards.size(), 0);
        cards_claimed_ = false;
    }
    /* The streamed groups' host mirrors are pinned outside every pool; freed after the contexts,
     * since a pass reads them. Safe after a failed bring-up. */
    {
        stoplog::Step st(sl_name + ".kv_stream_free", stoplog::bound::kRelease);
        for (auto& r : ranks_) r->kv.free_stream(rad_device_allocator());
        step_state_fini();
    }
    {
        /* Each rank's program, pools, KV and op instances: the collectives' host mailboxes are
         * freed here, after every rank's streams were synced above. */
        stoplog::Step st(sl_name + ".ranks_free", stoplog::bound::kRelease);
        ranks_.clear();
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
        if (threaded_ && threaded_->mapped.active() &&
            (!file_ || !threaded_->mapped.detached(*file_, ranks_.empty())))
            brl::brt::attempt_monitor::report("rank_mapping_detach", RAD_E_STATE, true);
#endif
    }
    {
        stoplog::Step st(sl_name + ".host_tables_free", stoplog::bound::kRelease);
        for (TableCopy& c : table_copies_) table_copy_free(&c);
        table_copies_.clear();
        for (TableCopy& c : table_files_) ::munmap(c.base, c.bytes);
        table_files_.clear();
        for (void* p : card_copies_) rad_dev_free(p, RAD_MEM_HOST_MAPPED);
        card_copies_.clear();
        {
            std::lock_guard<std::mutex> lk(towers_mu_);
            for (TowerHold& h : towers_) tower_share_release(&h);
            towers_.clear();
        }
        for (TableShare& t : table_shares_) table_share_close(&t);
        table_shares_.clear();
    }
    {
        stoplog::Step st(sl_name + ".plugins_release", stoplog::bound::kRelease);
#if defined(_WIN32)
        /* Explicitly drop this tp4 engine's serialized link figures before libr4d can be retired:
         * a later engine on the same slot (or session) must not inherit them. */
        if (cfg_.tp == 4)
            link_probe_reuse_clear(ppc_session_id() ? 4096ll * ppc_session_id() : slot_base_);
#endif
        if (reg_) reg_->close();
        if (slot_base_ >= 0) rad_engine_release(plugins_.arch_plugin, slot_base_, cfg_.tp);
    }
}

/* Brilliance: each rank's compute stream, second lane and transfer stream, asked once whether they
 * have drained: an event recorded behind the queued work and polled, without a host wait, for at
 * most stoplog::bound::kStreamProbe per rank (util/stoplog.h). */
void Engine::stream_probe(const std::string& sl_name) {
    stoplog::Step all(sl_name + ".stream_probe",
                      stoplog::bound::kStreamProbe * (int64_t)std::max<size_t>(ranks_.size(), 1));
    int pending_total = 0;
    for (auto& r : ranks_) {
        if (!r) continue;
        if (rad_dev_set(r->device) < 0) {
            stoplog::note("stream.probe", "%s rank %d device %d: the device cannot be bound",
                          sl_name.c_str(), r->index, r->device);
            continue;
        }
        const struct { const char* what; RadStream s; } streams[] = {
            { "compute", r->ctx.stream() },
            { "lane1", r->ctx.lane1_stream() },
            { "transfer", r->mover.transfer_stream() },
        };
        const auto t0 = std::chrono::steady_clock::now();
        const auto until = t0 + std::chrono::milliseconds(stoplog::bound::kStreamProbe);
        for (const auto& x : streams) {
            if (!x.s) continue;
            RadEvent e = nullptr;
            if (rad_event_create(&e) < 0 || !e) {
                stoplog::note("stream.probe", "%s rank %d device %d %s: no event to probe with",
                              sl_name.c_str(), r->index, r->device, x.what);
                continue;
            }
            int q = rad_event_record(e, x.s);
            const auto s0 = std::chrono::steady_clock::now();
            if (q >= 0) {
                for (;;) {
                    q = rad_event_query(e);
                    if (q != 0 || std::chrono::steady_clock::now() >= until) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - s0).count();
            if (q == 0) ++pending_total;
            stoplog::note("stream.probe", "%s rank %d device %d %s: %s after %.1f ms",
                          sl_name.c_str(), r->index, r->device, x.what,
                          q == 1 ? "drained" : q == 0 ? "NOT DRAINED (work still queued or running)"
                                                      : "query failed (device error)", ms);
            rad_event_destroy(e);
        }
    }
    all.end(pending_total ? "some stream had not drained; the syncs below wait on it" : "every stream drained");
}

/* ================================================================== 7. serve */
/* The step loop, where every component meets. Threading per spec §1: HTTP threads feed a request
 * queue, one scheduler thread produces one step, and one thread per tensor-parallel rank owns one
 * device.
 *
 * The batch is shared by pointer and the handoff is a barrier (rank_barrier.h), entered twice per
 * step: to release the ranks against the batch, and to join them before the sampler's answer is
 * read. The scheduler thread takes part, so the width is tp + 1.
 */

int Engine::declare_sampler(int rank, RadBuilder* b, int64_t logits_width, bool sizing) {
    /* By global index: a job's rank process holds one rank, at position 0 (ppc4-engine). */
    Rank& r = rank_by_index(rank);
    /* A sizing declare uses a throwaway sampler: the chain must be in the Program so the buffer
     * list matches, but the rank's sampler keeps the real declare's handles. */
    Sampler scratch;
    Sampler& smp = sizing ? scratch : r.sampler;
    rad_buf scratch_tok = 0;
    rad_buf& tok = sizing ? scratch_tok : r.tok_buf;

    SamplerConfig sc{};
    sc.n_vocab       = meta_.n_vocab;
    /* This rank's vocabulary width, from the declared logits buffer (see rad_tools_declare).
     * meta_.n_vocab is the whole model's on every rank. */
    sc.n_vocab_local = logits_width > 0 ? logits_width : meta_.n_vocab;
    /* This rank's first vocabulary row, which the width cannot tell. The rule restates
     * arch/common/rad_arch.h's shard_begin rather than passing through the ABI, and is checked
     * against the declared width, so a plugin that shards differently is refused at startup
     * instead of sampling with the wrong ids. */
    sc.vocab_off = 0;
    if (sc.n_vocab_local < sc.n_vocab) {
        /* rad_arch.h vocab_per_rank: the even share when tp divides the vocabulary, otherwise
         * ceil(n / tp) rounded up to a 128-row block so a block-scaled head can be cut there; the
         * last rank is short. */
        const int64_t ceil_per = (sc.n_vocab + cfg_.tp - 1) / cfg_.tp;
        const int64_t per = (sc.n_vocab % cfg_.tp == 0) ? sc.n_vocab / cfg_.tp
                                                        : (ceil_per + 127) / 128 * 128;
        sc.vocab_off = per * rank;
        const int64_t want = std::min<int64_t>(per, sc.n_vocab - sc.vocab_off);
        if (sc.vocab_off >= sc.n_vocab || want != sc.n_vocab_local) {
            RAD_ERR("rank %d declared %lld logits columns of a %lld-token vocabulary at --tp %d; "
                    "the contiguous equal split this sampler assumes wants %lld. The plugin and "
                    "core/engine.cpp disagree about which rows this rank owns.",
                    rank, (long long)sc.n_vocab_local, (long long)sc.n_vocab, cfg_.tp,
                    (long long)want);
            return RAD_E_INVAL;
        }
    }
    sc.max_seqs      = cfg_.max_seqs;
    sc.max_spec      = cfg_.n_spec;
    /* The real step bound, not the sizing declare's level: the sampler's planes must be the same
     * buffers in every declare of the program (plan_level compares them), and a step can sample
     * no more rows than the real bound lets it carry tokens. */
    sc.max_tok       = cfg_.max_tok;
    sc.rank          = rank;
    sc.world_size    = cfg_.tp;
    const bool stage0_pipe = pipe_is_first_stage();  // PP2XTP2: hugypufy
    sc.draft_coupling = cfg_.draft_coupling && !stage0_pipe;
    sc.draft_verify_block = cfg_.draft_verify_block && !stage0_pipe;
    sc.draft_verify_traversal = cfg_.draft_verify_traversal && !stage0_pipe;
    RAD_TRY(smp.declare(b, sc));

    /* Where the chain writes the sampled ids. The engine declares it because rad-kbench drives the
     * same chain against its own buffer. PERSIST, since the step loop copies it back after the
     * step, when a transient's storage may belong to another buffer. One id per sampler row,
     * capped as the rows are (SamplerConfig::max_tok). */
    RadBufDecl d{};
    d.dtype    = RAD_I32;
    d.rank     = 1;
    d.shape[0] = cfg_.max_seqs * (cfg_.n_spec > 0 ? cfg_.n_spec + 1 : 1);
    if (cfg_.max_tok > 0)
        d.shape[0] = std::min<int64_t>(d.shape[0], std::max<int64_t>(cfg_.max_tok, cfg_.max_seqs));
    d.kind     = RAD_BUF_PERSIST;
    tok = rad_decl_buffer(b, "sampler.tokens", &d);
    if (!tok) return RAD_E_STATE;

    if (!cvec_.has_think_exit() && cfg_.control_vector_slots <= 0) return RAD_OK;

    /* CAST think_exit single-token logit bias (op `sample_logit_bias`): declared beside the
     * sampler when think-exit steering or slotted control vectors are active. */
    rad_op  scratch_te_op = 0;
    rad_buf scratch_te_cols = 0, scratch_te_boosts = 0;
    rad_op&  te_op     = sizing ? scratch_te_op     : r.op_think_exit_bias;
    rad_buf& te_cols   = sizing ? scratch_te_cols   : r.buf_te_cols;
    rad_buf& te_boosts = sizing ? scratch_te_boosts : r.buf_te_boosts;
    const int64_t te_rows = d.shape[0];
    RadParam tep[2] = {
        RadParam{ "M", RAD_P_RANGE, 1, te_rows, nullptr },
        RadParam{ "n_vocab", RAD_P_INT, (long long)sc.n_vocab_local, 0, nullptr },
    };
    te_op = rad_decl_op(b, "sample_logit_bias", tep, 2, nullptr, 0);
    RadBufDecl tdb{};
    tdb.dtype = RAD_I32; tdb.rank = 1; tdb.shape[0] = te_rows; tdb.kind = RAD_BUF_PERSIST;
    te_cols = rad_decl_buffer(b, "cast.think_exit_cols", &tdb);
    tdb.dtype = RAD_F32;
    te_boosts = rad_decl_buffer(b, "cast.think_exit_boosts", &tdb);
    if (!sizing) r.te_rows_cap = te_rows;
    return (te_cols && te_boosts) ? RAD_OK : RAD_E_STATE;
}

/* ------------------------------------------------------------------ the tiering seam
 *
 * The heat engine dispatches per step, not per layer: the mover relocates only between steps
 * (Ctx::run_step syncs the residency table once at its top), so a mid-step table edit would be
 * seen by some issues and not others.
 *
 * It runs once per step, after the step's forward pass is queued:
 *
 *   - After, so it runs under the pass instead of in front of it (ahead of a draft pass the
 *     device is idle). Its changes cannot reach the pass just issued: table edits apply at the
 *     next run_step, and a freed slot is quarantined behind an event recorded after this pass.
 *   - On the trunk pass only, since a swap rarely clears the hysteresis between passes of one
 *     step and each call ranks the whole movable set. Draft-pass histograms accumulate in the
 *     step's bank and are credited next step, weighted by pass count.
 *   - `begin_dispatch` only retires; the issue call below is the other half. Retiring without
 *     issuing stalls the mover (mover.h).
 *   - It credits the previous step's histograms, whose copies land asynchronously while that step
 *     runs (spec §5.5); `histogram_ready` says which have landed.
 *
 * On long prefill chunks the host runs many steps ahead of the card, so most histograms have not
 * landed and are skipped (about 2% credited with 2048-token chunks, nearly all at decode shapes).
 * The counters report this, and the link panel's expert-streaming share reads near zero for the
 * same reason.
 *
 * `heat_seen` prevents crediting a bank twice: a bank keeps its counts until the next report, so a
 * step where a layer did not route (a drafter pass) would re-credit the stale plane.
 */
/* Every landed histogram of a step before `before_step`, oldest first per layer, into
 * `r.heat_rows`; nothing is credited yet. */
void Engine::find_histograms(Rank& r, int before_step) {
    const int n_layer = r.ctx.n_route_layers();
    if ((int)r.heat_seen.size() != n_layer) r.heat_seen.assign((size_t)n_layer, -1);
    /* Find all histograms first, then credit them in order. Each is a card-written row in host
     * memory (every line a cache miss), and one credit is too little work to hide the next fetch.
     * Prefetching two rows ahead keeps 32 lines in flight, about what one core sustains. */
    int8_t landed[kRouteBanks];
    std::memset(landed, -1, sizeof landed);
    std::vector<Rank::HeatRow>& rows = r.heat_rows;
    rows.clear();
    for (int l = 0; l < n_layer; ++l) {
        /* Drain every landed histogram for the layer. The host runs this once per issued step,
         * possibly far ahead of the card, so several may have landed since the last visit, and the
         * newest is often still in flight. */
        int seen = r.heat_seen[(size_t)l];
        bool any = false;
        for (;;) {
            const int bank = r.ctx.next_histogram(l, seen, before_step, landed);
            if (bank < 0) break;
            const int32_t* h = r.ctx.last_histogram(l, bank);
            if (!h) break;
            rows.push_back({l, bank, h});
            seen = r.ctx.last_histogram_step(l, bank);
            any = true;
        }
        if (!any) ++r.heat_idle;
    }
}

/* --expert-stats: one found histogram into the rank's tally (place/xstats.h), from the same row
 * the heat engine reads. The caller holds the tally. */
static void xstats_credit(XsTally* xs, Ctx& ctx, int layer, int bank, const int32_t* h) {
    const RadRouting* rt = ctx.last_routing(layer);
    const int64_t n = rt ? std::min<int64_t>(rt->n_expert, ctx.route_n_expert()) : 0;
    xs->credit(layer, ctx.last_histogram_step(layer, bank), h, n,
               ctx.last_histogram_reports(layer, bank), rt ? rt->top_k : 0);
}

/* The drain alone, for the tally, where the heat engine is off or the engine is stopping
 * (`before_step` INT_MAX once the streams are drained). */
void Engine::xstats_drain(Rank& r, XsTally* xs, int before_step) {
    find_histograms(r, before_step);
    std::lock_guard<std::mutex> lk(xs->mutex());
    for (const Rank::HeatRow& hr : r.heat_rows) {
        xstats_credit(xs, r.ctx, hr.layer, hr.bank, hr.h);
        r.heat_seen[(size_t)hr.layer] = r.ctx.last_histogram_step(hr.layer, hr.bank);
        r.ctx.mark_credited(hr.layer, hr.bank);
        ++r.heat_credited;
    }
    xs->note_dropped(r.ctx.route_dropped());
}

void Engine::tiering_dispatch(Rank& r, int step, bool prefill) {
    XsTally* const xs = xstats_ ? xstats_->tally(r.index) : nullptr;
    if (!r.heat.enabled()) {
        if (xs) xstats_drain(r, xs, step);
        return;
    }

    r.mover.begin_dispatch(step, &r.heat);
    RouteTrace* const rt = r.index == 0 && rtrace_ && rtrace_->on() ? rtrace_.get() : nullptr;

    find_histograms(r, step);
    std::vector<Rank::HeatRow>& rows = r.heat_rows;
    const int32_t n_ex = (int32_t)r.ctx.route_n_expert();
    constexpr size_t kAhead = 2;
    std::unique_lock<std::mutex> xl;
    if (xs) xl = std::unique_lock<std::mutex>(xs->mutex());
    for (size_t i = 0; i < rows.size() && i < kAhead; ++i) r.heat.prefetch(rows[i].h, n_ex);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i + kAhead < rows.size()) r.heat.prefetch(rows[i + kAhead].h, n_ex);
        const Rank::HeatRow& hr = rows[i];
        /* A bank can hold several passes (a draft head reports once per pass into one bank), so
         * weight it by the report count, or the layer's experts are underpriced and drained. */
        const int reps = r.ctx.last_histogram_reports(hr.layer, hr.bank);
        if (rt) rt->row(step, r.ctx.last_histogram_step(hr.layer, hr.bank), hr.layer, reps, hr.h,
                        n_ex, r.heat);
        const bool pf = r.ctx.last_histogram_prefill(hr.layer, hr.bank);
        r.heat.observe(hr.layer, hr.h, n_ex, reps > 1 ? (float)reps : 1.0f, pf);
        /* The row is in cache now. */
        if (xs) xstats_credit(xs, r.ctx, hr.layer, hr.bank, hr.h);
        r.heat_seen[(size_t)hr.layer] = r.ctx.last_histogram_step(hr.layer, hr.bank);
        r.ctx.mark_credited(hr.layer, hr.bank);
        ++r.heat_credited;
    }
    if (xs) {
        xs->note_dropped(r.ctx.route_dropped());
        xl.unlock();
    }

    /* Swaps go behind every trunk pass, one the prefill stager armed included, so the residency
     * follows a long prompt's routing as it does when nothing is staged. They share the transfer
     * stream with the stager's copies, but each promotion is a unit the stager no longer copies
     * in later passes, so long prompts stay flat while follow-up turns on the cached context hit
     * VRAM more and run faster.
     *
     * Fill after the swaps: swaps are the policy's decisions, fills only use spare memory, and a
     * fill must not take a move record the next swap needs. The turnover slots stay free behind
     * a staged pass as behind any other, since its swaps use them.
     *
     * Rate-limit the full heat sweep + balance during steady decode (every 2 steps, or whenever a
     * histogram was observed on a warm-up boundary) so host scheduling does not scan thousands of
     * units and re-balance unchanged slabs on every decode token. */
    if (prefill || !rows.empty() || (step & 1) == 0) {
        std::vector<Swap> swaps;
        if ((prefill || (step & 1) == 0) && r.heat.step(&swaps) < 0) return;
        /* Brilliance (Hy4-flash port, X1 (b)): this step's promotion copies are held and sent from
         * the next pass's routed layers (Mover::pace_mark). Not behind a staged pass: the stager's
         * copies share the stream. */
        r.mover.pace_collect(!r.stager.staged());
        if (prefill || (step & 1) == 0) {
            /* What the turnover slots follow (MoverConfig::turnover_adaptive). */
            r.mover.swap_demand(swaps);
            for (const Swap& s : swaps) {
                /* Contract: every proposed unit is busy until `issue` takes it or `abandon`
                 * returns it; a dropped proposal stays busy forever. */
                if (r.mover.issue(s, &r.heat) < 0) r.heat.abandon(s);
            }
        }
        (void)r.mover.balance(&r.heat);
        r.mover.pace_collect(false);
        if (rt) rt->dispatch_end(step, (int)swaps.size(), r.heat, r.mover.stats());
    }
}

/* ------------------------------------------------------------------ expert history */

bool Engine::expert_history_eligible() const {
    if (!cfg_.expert_history || !cfg_.expert_profile.empty() || !cfg_.expert_stats.empty())
        return false;
    if (cfg_.deterministic || cfg_.expert_pin_top > 0.0f) return false;
    if (cfg_.plan_only || cfg_.debug_graph || cfg_.debug_selection) return false;
    if (cfg_.kld() || cfg_.calib() || cfg_.diagnose_mode() || cfg_.autodiagnose_mode())
        return false;
    if (cfg_.placement != "auto" && cfg_.placement != "expert_tiered") return false;
    if (device_is_host() || meta_.n_layers <= 0 || meta_.n_expert <= 0) return false;
    return true;
}

static uint64_t history_hash_bytes(uint64_t h, const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}

static uint64_t history_profile_hash(const std::vector<RadFileProfile>& p) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const RadFileProfile& r : p) {
        h = history_hash_bytes(h, &r.layer, sizeof r.layer);
        h = history_hash_bytes(h, &r.expert, sizeof r.expert);
        h = history_hash_bytes(h, &r.share, sizeof r.share);
    }
    const size_t n = p.size();
    return history_hash_bytes(h, &n, sizeof n);
}

static std::string history_part_path(const ExpertHistory& h, const std::string& job, int rank) {
    return h.path + "." + job + ".rank" + std::to_string(rank) + ".part";
}

static bool history_ensure_dir(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    if (slash == std::string::npos) return false;
    const std::string dir = path.substr(0, slash);
#if defined(_WIN32)
    return rad::os::make_dirs(dir, true) == 0;
#else
    std::string at;
    for (size_t i = 0; i <= dir.size(); ++i) {
        if (i < dir.size() && dir[i] != '/' && dir[i] != '\\') { at += dir[i]; continue; }
        if (!at.empty() && ::mkdir(at.c_str(), 0700) != 0 && errno != EEXIST) return false;
        if (i < dir.size()) at += '/';
    }
    return true;
#endif
}

/* Called once during declare(), after expert_profile_load() and while the PPC job is linked.
 * Never fails startup: a missing, corrupt, disagreed or unreadable history simply starts cold. */
int Engine::expert_history_init() {
    history_.reset();
    learned_expert_profile_.clear();
    history_active_ = false;
    const bool eligible = expert_history_eligible();
    std::unique_ptr<ExpertHistory> h;
    std::vector<RadFileProfile> learned;
    bool loaded = false;
    if (eligible) {
        const std::string base = prefix_file_base();
        if (!base.empty()) {
            const std::string identity = fmt("%s; arch %s; build %s", base.c_str(),
                                             meta_.arch_id ? meta_.arch_id : "", RAD_VERSION);
            h = std::make_unique<ExpertHistory>(
                expert_history_key(identity, meta_.n_layers, meta_.n_expert));
        }
        if (h && !h->path.empty()) {
            try { loaded = expert_history_load(*h, &learned); } catch (...) { loaded = false; }
        }
    }
    /* All ranks must agree on activation (key) and on the learned profile before planning or
     * any later collective; the cache can change between ranks' reads. */
    const bool active = eligible && h && !h->path.empty();
    uint64_t hash = history_hash_bytes(0xcbf29ce484222325ull, &active, sizeof active);
    if (active) hash = history_hash_bytes(hash, h->key.data(), h->key.size());
    if (loaded && !learned.empty()) hash ^= history_profile_hash(learned) * 2 + 1;
    if (ppc_) {
        int who = -1;
        if (ppc_->agree_equal("serve.expert_history", hash, &who) < 0) {
            RAD_WARN("expert history: ranks disagreed (rank %d); starting cold", who);
            return RAD_OK;   /* already reset: no rank may keep a divergent active bit */
        }
    }
    if (active) {
        history_ = std::move(h);
        history_active_ = true;
    }
    if (loaded && !learned.empty()) {
        learned_expert_profile_ = std::move(learned);
        RAD_INFO("expert history: loaded learned ranking (%zu shares across %d layers)",
                 learned_expert_profile_.size(), history_->layers);
    } else if (!active) {
        RAD_DEBUG("expert history: inactive; starting from the container profile");
    } else {
        RAD_DEBUG("expert history: no learned ranking; starting from the container profile");
    }
    return RAD_OK;
}

/* Before any pool is allocated, check that a plan ranked by the learned profile still fits.
 * A learned ranking that cannot fit must never break startup. */
void Engine::expert_history_validate() {
    if (!history_active_ || learned_expert_profile_.empty() || !file_) return;
    bool ok = true, offloaded = false;
    for (size_t ri = 0; ri < ranks_.size() && ok; ++ri) {
        const auto& r = ranks_[ri];
        PlannerInput in{};
        in.program       = &r->program;
        in.config        = &rank_cfg_[ri];
        in.rank          = r->index;
        in.world_size    = cfg_.tp;
        in.container     = true;
        in.file_relayout = true;
        in.host_backend  = device_is_host();
        std::vector<RadFileProfile> learned_local;
        if (profile_to_local(r->program, learned_expert_profile_.data(),
                             (int64_t)learned_expert_profile_.size(), &learned_local) == RAD_OK &&
            !learned_local.empty()) {
            in.profile   = learned_local.data();
            in.n_profile = (int64_t)learned_local.size();
        } else {
            ok = false;
            break;
        }
        Plan trial;
        Planner planner(in);
        if (planner.plan(&trial) < 0 || !trial.fits()) {
            ok = false;
            break;
        }
        for (const auto& mu : trial.units)
            if (mu.access == RAD_ACCESS_CONDITIONAL && mu.expert >= 0 && mu.tier != Tier::VRAM) {
                offloaded = true;
                break;
            }
    }
    if (ppc_) {
        (void)ppc_agree_all_true("serve.expert_history_fit", &ok);
        (void)ppc_agree_any("serve.expert_history_offload", &offloaded);
    }
    if (!ok || !offloaded) {
        learned_expert_profile_.clear();
        RAD_DEBUG("expert history: learned ranking unused (no fit or no offload); "
                  "using the container profile");
    }
}

/* Records one merged decode snapshot on a clean close, at most once. In PPC every counting
 * follower leaves its final part under the job's unique name; the leader keeps its own tally,
 * waits for all of them, and refuses to learn from an incomplete set. */
void Engine::expert_history_save() {
    if (!xstats_ || !history_ || !history_active_) return;
    const std::string job = ppc_ ? ppc_->job() : std::string();
    /* Only the leader removes parts; followers never touch other ranks' files. */
    auto remove_parts = [&]() {
        if (!ppc_leader()) return;
        for (int r = 0; r < cfg_.tp; ++r)
            if (r != cfg_.ppc_rank && xstats_->counts(r))
                (void)::unlink(history_part_path(*history_, job, r).c_str());
    };
    if (ppc_) {
        const int mine = cfg_.ppc_rank;
        if (mine > 0 && xstats_->counts(mine)) {
            if (xstats_->save_history_part(mine, history_part_path(*history_, job, mine), true) < 0)
                RAD_WARN("expert history: could not write this rank's final counts; skipping save");
        }
        if (!ppc_leader()) return;
        const uint64_t t0 = rad_mono_ns();
        for (int r = 0; r < cfg_.tp; ++r) {
            if (r == cfg_.ppc_rank || !xstats_->counts(r)) continue;
            const std::string part = history_part_path(*history_, job, r);
            for (;;) {
                struct stat st{};
                if (::stat(part.c_str(), &st) == 0) break;
                if (ppc_->aborted() || ppc_->header()->rank[r].state.load() >= ppc::kRankDone ||
                    rad_mono_ns() - t0 >= (uint64_t)kStatsWaitMs * 1000000ull)
                    break;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            if (!xstats_->load_history_part(r, part)) {
                RAD_WARN("expert history: incomplete final counts (rank %d); skipping save", r);
                remove_parts();
                return;
            }
        }
    }
    const XsSnapshot snap = xstats_->snapshot();
    remove_parts();
    if (snap.tokens[kXsDecode] < 32) return;   /* tiny sessions are ignored silently */
    bool saved = false;
    try { saved = expert_history_update(*history_, snap); } catch (...) { saved = false; }
    if (saved) RAD_INFO("expert history: saved learned ranking (%d layers, %d experts)",
                        history_->layers, history_->experts);
    else RAD_WARN("expert history: could not save learned ranking; skipping");
}

/* The map from each rank's expert slots to the model's expert ids: the container's directory entry
 * is the rank's unit with group expert e, and the container's directory entry for that unit's
 * weight names the expert in the model's numbering. A checkpoint served directly has no such entry
 * and the map falls back to rank order. */
int Engine::xstats_open() {
    const bool history_mode = cfg_.expert_stats.empty() && history_active_;
    if (cfg_.expert_stats.empty() && !history_mode) return RAD_OK;
    const int n_layer = ranks_[0]->ctx.n_route_layers();
    /* Decide offload and readiness on ALL ranks before ppc_gather_ids or any early return, so a
     * mixed all-fit/spilled PPC job cannot leave some ranks inside a collective. */
    bool offloaded = false;
    bool ready = history_mode && n_layer > 0;
    bool dir_ok = false;
    if (history_mode) {
        for (const auto& r : ranks_)
            for (const auto& mu : r->plan.units)
                if (mu.access == RAD_ACCESS_CONDITIONAL && mu.expert >= 0 && mu.tier != Tier::VRAM) {
                    offloaded = true;
                    break;
                }
        if (ppc_) (void)ppc_agree_any("serve.expert_history_offload", &offloaded);
        ready = ready && offloaded;
        if (ready && history_) dir_ok = history_ensure_dir(history_->path);
        ready = ready && dir_ok;
        uint64_t hash = history_hash_bytes(0xcbf29ce484222325ull, &ready, sizeof ready);
        if (ready && history_) hash = history_hash_bytes(hash, history_->key.data(),
                                                         history_->key.size());
        if (ppc_) {
            int who = -1;
            if (ppc_->agree_equal("serve.expert_history_open", hash, &who) < 0) {
                RAD_WARN("expert history: ranks disagreed (rank %d); skipping learning", who);
                return RAD_OK;
            }
        }
        if (!ready) {
            RAD_DEBUG("expert history: no routed offloaded experts or cache unavailable; "
                      "skipping learning");
            return RAD_OK;
        }
    } else if (n_layer <= 0) {
        RAD_WARN("--expert-stats: '%s' routes no experts; there is nothing to count and %s is not "
                 "written", meta_.name ? meta_.name : "the model", cfg_.expert_stats.c_str());
        return RAD_OK;
    }
    constexpr int32_t kUnset = INT32_MIN, kClash = -3;
    std::vector<std::vector<std::vector<int32_t>>> ids(ranks_.size());
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        const Program& P = ranks_[ri]->program;
        auto& layers = ids[ri];
        layers.assign((size_t)n_layer, {});
        for (size_t w = 1; w < P.weights.size(); ++w) {
            const WeightInfo& wi = P.weights[w];
            const int32_t l = wi.decl.group.layer, e = wi.decl.group.expert;
            if (l < 0 || l >= n_layer || e < 0) continue;
            std::vector<int32_t>& row = layers[(size_t)l];
            if ((size_t)e >= row.size()) row.resize((size_t)e + 1, kUnset);
            const RadFileEntry* fe = file_ ? file_->find(wi.source) : nullptr;
            const int32_t g = fe && fe->layer == l && fe->expert >= 0 ? fe->expert : -1;
            int32_t& at = row[(size_t)e];
            /* Every weight of one unit must name the same expert. */
            at = at == kUnset ? g : at == g ? at : kClash;
        }
        for (auto& row : layers)
            for (int32_t& v : row) if (v == kUnset || v < 0) v = -1;
    }
    if (ppc_) {
        /* What a job that ended badly left there must not be merged into this one. */
        if (ppc_follower()) {
            if (!cfg_.expert_stats.empty())
                (void)::unlink(xs_part_path(cfg_.expert_stats, cfg_.ppc_rank).c_str());
            if (history_mode && history_)
                (void)::unlink(history_part_path(*history_, ppc_->job(), cfg_.ppc_rank).c_str());
        }
        RAD_TRY(ppc_gather_ids(&ids));
    }
    std::vector<int32_t> n_model((size_t)n_layer, 0);
    for (int l = 0; l < n_layer && l < meta_.n_layers; ++l) n_model[(size_t)l] = (int32_t)meta_.n_expert;
    XsMap map;
    if (const int st = xs_map_build(ids, n_model, (int32_t)meta_.n_layers, &map); st < 0) {
        if (history_mode) {
            RAD_WARN("expert history: expert map unavailable; skipping learning");
            return RAD_OK;
        }
        return st;
    }

    XsSnapshot info;
    info.model = meta_.name ? meta_.name : "";
    info.arch = meta_.arch_id ? meta_.arch_id : "";
    info.container = cfg_.model;
    xstats_ = std::make_unique<ExpertStats>();
    const std::string stats_path = history_mode ? std::string() : cfg_.expert_stats;
    if (const int st = xstats_->init(stats_path, map, std::move(info), 30.0,
                                     ppc_ ? cfg_.ppc_rank : -1); st < 0) {
        if (history_mode) {
            RAD_WARN("expert history: stats tally unavailable; skipping learning");
            xstats_.reset();
            return RAD_OK;
        }
        RAD_ERR("--expert-stats: cannot write %s", cfg_.expert_stats.c_str());
        xstats_.reset();
        return st;
    }
    std::map<std::string, int> how;
    int32_t mx = 0;
    for (int l = 0; l < n_layer; ++l) {
        if (map.n_expert[(size_t)l] <= 0) continue;
        ++how[map.how[(size_t)l]];
        mx = std::max(mx, map.n_expert[(size_t)l]);
    }
    std::string hs;
    for (const auto& [k, v] : how) hs += fmt("%s%d by %s", hs.empty() ? "" : ", ", v, k.c_str());
    int counting = 0;
    for (int r = 0; r < map.n_rank; ++r) counting += xstats_->counts(r);
    if (history_mode) {
        RAD_INFO("expert history: counting decode steps on %d of %d rank%s for dynamic MoE",
                 counting, cfg_.tp, cfg_.tp == 1 ? "" : "s");
    } else {
        RAD_INFO("expert stats: %d routed layers (up to %d experts; ids %s), counted on %d of %d "
                 "rank%s, written to %s every 30 s and at shutdown",
                 n_layer, (int)mx, hs.c_str(), counting, cfg_.tp, cfg_.tp == 1 ? "" : "s",
                 cfg_.expert_stats.c_str());
        xstats_->start();
    }
    return RAD_OK;
}

void Engine::xstats_close(bool clean) {
    if (!xstats_) return;
    xstats_->stop();
    /* The banks of the last steps are still in the ring: drain each counting rank's stream, then
     * credit them. Not after a step-loop error, where a stream may never drain. */
    if (clean && loop_status_.load(std::memory_order_acquire) >= 0 && !(ppc_ && ppc_->aborted())) {
        for (auto& r : ranks_) {
            XsTally* xs = xstats_->tally(r->index);
            if (!xs) continue;
            if (rad_dev_set(r->device) < 0 || rad_stream_sync(r->ctx.stream()) < 0) {
                clean = false;   /* unread banks: do not learn from an incomplete final snapshot */
                continue;
            }
            xstats_drain(*r, xs, INT_MAX);
        }
        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    }
    const bool history_mode = cfg_.expert_stats.empty() && history_active_;
    if (!history_mode) {
        /* PPC-1: the followers have been told to stop, and each writes its last counts before it leaves. */
        if (ppc_leader())
            for (int r : xstats_->collect([this](int f) {
                     return ppc_->aborted() || ppc_->header()->rank[f].state.load() >= ppc::kRankDone;
                 }, kStatsWaitMs))
                RAD_WARN("expert stats: rank %d's last counts did not arrive; %s holds what it wrote up to "
                         "30 s before", r, cfg_.expert_stats.c_str());
        (void)xstats_->write(true);
    } else if (clean && loop_status_.load(std::memory_order_acquire) >= 0 &&
               !(ppc_ && ppc_->aborted())) {
        expert_history_save();
    }
    history_active_ = false;
}

/* ------------------------------------------------------------------ the rank thread */
void Engine::rank_loop(int index) {
    Rank& r = *ranks_[(size_t)index];
    if (r.ctx.bind_thread() < 0) {
        RAD_ERR("rank %d: could not bind its device", index);
        step_status_.store(RAD_E_DEVICE, std::memory_order_release);
    }
#if defined(_WIN32)
    // Threaded ranks and the PPC leader. Only the rank worker owns this CPU binding.
    auto binding = os::bind_rank_thread(r.index, cfg_.tp);
#endif

#ifdef RAD_ENABLE_RANK_STOP_TEST_HOOK
    const char* stop_gate = std::getenv("RAD_E2E_STOP_RANK_GATE");
    if (cfg_.tp < 2 || !stoplog::active()) stop_gate = nullptr;
#endif
    /* Brilliance: for the stop journal only, kept in this thread (util/stoplog.h). */
    int last_issued = -1;
    bool released = false;
    /* Brilliance, PPC-1: a follower under the seam takes its sampler packets in sequence. */
    SeamLink* const link = seam_follower(index) ? seam_links_[(size_t)index].get() : nullptr;
    for (;;) {
        released = barrier_->arrive_and_wait();         /* released against this step's batch */
#ifdef RAD_ENABLE_RANK_STOP_TEST_HOOK
        /* Test hook, host test builds only (core/CMakeLists.txt). With RAD_E2E_STOP_RANK_GATE
         * naming a file and the stop journal on, the last rank waits after its first full release
         * until that file exists (15 s at most), so a test can begin a stop between a step's
         * release and this rank's wake-up (engine_e2e_test, *_finish_a_step_released_before_stop). */
        if (stop_gate && released && index == cfg_.tp - 1 && last_issued < 0) {
            stoplog::note("test.rank_parked", "rank %d after release", index);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
            while (!std::ifstream(stop_gate) && std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            stoplog::note(std::ifstream(stop_gate) ? "test.rank_resumed" : "test.rank_gate_timeout",
                          "rank %d", index);
        }
#endif
        /* Brilliance: the barrier's answer decides, not `stopping_`. Every party of one turn gets
         * the same answer, so a step released by a full turn is issued by every rank, even when a
         * stop began while this rank was waking; a rank that read `stopping_` on its own could
         * leave a step its peers had issued, collectives included (the split, 2026-11-22). The
         * stop closes the barrier (RankBarrier::close): no new step is released, and the step's
         * join still turns for every rank. */
        if (!released) break;
#if defined(_WIN32)
        binding.check("release");
#endif

        /* Brilliance, PPC-1 (ppc2-seam): a follower applies rank 0's record for this release on
         * its own thread first -- the upload, clears, restores, advance, arena level, KV mark and
         * checkpoint stage, or a POST's saves and acceptance -- in the order rank 0 did its own. A
         * POST release runs no pass on any rank. */
        if (link) {
            const int as = seam_apply(r, index);
            if (as < 0) step_status_.store(as, std::memory_order_release);
        }
        if (seam_ && issue_what_.load(std::memory_order_acquire) == kIssuePost) {
            barrier_->arrive_and_wait();
            continue;
        }

        const RadBatch* b = step_batch_.load(std::memory_order_acquire);
        if (b) {
#ifdef RAD_ENABLE_RANK_STOP_TEST_HOOK
            if (stop_gate && index == 0 && last_issued < 0)
                stoplog::note("test.rank_issuing", "rank %d step %d", index, b->step);
#endif
            last_issued = b->step;
            /* This rank's view of the step, pointing at this card's staging. Its upload was issued
             * on this rank's stream, so no cross-rank fence is needed. */
            const bool multi = ranks_.size() > 1;
            auto note_fwd_done = [&]() {
                if (!multi) return;
                bool last = false;
                {
                    std::lock_guard<std::mutex> lk(build_mu_);
                    last = (++fwd_done_ >= (int)ranks_.size());
                }
                if (last) build_cv_.notify_all();
            };
            const RadBatch* mine = gen_ ? gen_->batch_for(index) : sched_.batch_for(index);
            if (!mine) {
                RAD_ERR("rank %d: the builder has no batch for this rank", index);
                step_status_.store(RAD_E_STATE, std::memory_order_release);
                note_fwd_done();
                barrier_->arrive_and_wait();
                continue;
            }
            b = mine;
            const int what = issue_what_.load(std::memory_order_acquire);
            /* --expert-stats files each pass's step kind for the drain, which reads it a step or
             * more later. An encoder pass is not a step of the token stream. */
            if (xstats_ && what != kIssueSampler && b->enc == 0)
                if (XsTally* xs = xstats_->tally(index)) xs->issued(*b);
            /* Expert streaming X1: a promotion whose copy has landed is published before the pass
             * is played, so this pass reads it from VRAM (not the next one); the paced copies the
             * last dispatch held are spread over this pass's routed layers. */
            if (what != kIssueSampler && b->draft_pass == 0 && r.heat.enabled()) {
                if (xs_early_publish_) (void)r.mover.publish_landed(&r.heat);
                if (r.mover.pacing()) r.mover.pace_begin(r.ctx.n_route_layers());
            }
            if (what != kIssueSampler && r.ctx.xp_on()) {
                const uint64_t ep = r.mover.pool_ranges_epoch();
                if (ep != r.xp_pool_epoch) {
                    uint64_t lo[kXpMaxPools], hi[kXpMaxPools], st[kXpMaxPools];
                    const int n = r.mover.pool_ranges(lo, hi, st, kXpMaxPools);
                    r.ctx.xp_update_pools(lo, hi, st, n);
                    r.xp_pool_epoch = ep;
                }
            }
            int s = what == kIssueSampler ? RAD_OK : r.ctx.run_step(b);
#if defined(_WIN32)
            binding.check("model");
#endif
            if (s < 0) {
                RAD_ERR("rank %d step %d: %s", index, b->step, r.ctx.step_error());
                step_status_.store(s, std::memory_order_release);
                note_fwd_done();
            } else {
                note_fwd_done();
                if (b->n_out > 0 && what != kIssueModel) {
                    /* Wait for the scheduler's sampler staging (and, for TP>=2, for every peer
                     * rank to finish issuing its forward pass) so a single-rank forward failure
                     * never leaves peers issuing orphaned vocab-parallel sampler collectives. */
                    int bst = RAD_OK;
                    {
                        std::unique_lock<std::mutex> lk(build_mu_);
                        build_cv_.wait(lk, [this, multi] {
                            return build_ready_ && (!multi || fwd_done_ >= (int)ranks_.size());
                        });
                        bst = build_status_;
                    }
                    /* PPC-1: a follower stages rank 0's packet, cut for its window; a failed
                     * staging comes as a packet saying so. */
                    if (link) {
                        bool skip = false;
                        const uint64_t want = link->consumed_samp.load(std::memory_order_relaxed) + 1;
                        const int ls = r.sampler.load_packet(link->samp.data(),
                                                             (int64_t)link->samp.size(), want, &skip, b);
                        if (ls < 0) { s = ls; bst = ls; step_status_.store(ls, std::memory_order_release); }
                        else {
                            link->consumed_samp.store(want, std::memory_order_release);
                            seam_packets_.fetch_add(1, std::memory_order_relaxed);
                            if (skip) bst = RAD_E_STATE;
                        }
                    }
                    /* The sampler chain goes on the same stream behind the model with no host sync
                     * (spec §13). */
                    if (bst >= 0 && step_status_.load(std::memory_order_acquire) >= 0) {
                        /* The scored rows first: the sampler may rewrite a row in place. */
                        if (b->draft_pass == 0 && !score_rows_.empty()) s = issue_scored_rows(r);
                        if (s >= 0 && b->draft_pass == 0 && !think_exit_rows_.empty())
                            s = issue_think_exit_rows(r);
                        if (s >= 0) s = r.sampler.run(&r.ctx, r.program.logits_buf, r.tok_buf);
                        if (s < 0) {
                            RAD_ERR("rank %d step %d: sampler: %s", index, b->step, rad_strerror(s));
                            step_status_.store(s, std::memory_order_release);
                        }
                    }
                }
            }
            /* Behind the pass, once a step: see tiering_dispatch. */
            if (s >= 0 && b->draft_pass == 0 && what != kIssueModel)
                tiering_dispatch(r, b->step, b->n_tok > b->n_seq);

        }
#if defined(_WIN32)
        binding.check("join");
#endif
        seam_open_.store(false, std::memory_order_release);   /* the leader's share is issued */
        barrier_->arrive_and_wait();                    /* joined; the scheduler may read */
    }
    /* Brilliance: how this rank left. A rank leaves only on the barrier's abort, so the SPLIT
     * record below (a full release with a step published and not issued by this rank) should
     * never be written; it stays as the journal's check that it is not. */
    if (stoplog::active()) {
        const RadBatch* pending = released ? step_batch_.load(std::memory_order_acquire) : nullptr;
        if (released && pending)
            stoplog::note("rank.exit", "model %s rank %d device %d: left after a full release with "
                          "step %d published and not issued by this rank (SPLIT: its peers may have "
                          "issued it); last issued step %d", cfg_.served_model_name.c_str(), index,
                          r.device, pending->step, last_issued);
        else
            stoplog::note("rank.exit", "model %s rank %d device %d: left on %s; last issued step %d",
                          cfg_.served_model_name.c_str(), index, r.device,
                          released ? "a full release with no step published" : "the barrier's abort",
                          last_issued);
    }
}

/* ------------------------------------------------------------------ the scheduler thread */
int Engine::prepare_release(const RadBatch* b, bool ahead, const StepPlan* plan) {  // PP2XTP2: hugypufy
    /* The arena level, recalling lent arena memory if this step needs it. Every rank thread is
     * parked, so the level can change and a recall can drain both streams. */
    if (const int as = arena_step(b, ahead); as < 0) return as;
    /* Grow the followers' pools to match rank 0's before the step's block table is used:
     * admission grew rank 0's cache and the new ids are already in the table. Done here, not on
     * the 100 ms arbiter tick, because the step is about to run; safe because every rank thread is
     * parked. */
    /* PPC-1: a follower takes rank 0's mark from its record (KV_MARKS). */
    if (seam_) seam_marks();
    for (size_t i = 1; i < ranks_.size(); ++i) {
        if (seam_) continue;
        if (rad_dev_set(ranks_[i]->device) < 0) {
            (void)rad_dev_set(ranks_[0]->device);
            return RAD_E_DEVICE;
        }
        if (ranks_[i]->kv.follow(ranks_[0]->kv) < 0) {
            (void)rad_dev_set(ranks_[0]->device);
            return RAD_E_NOMEM;
        }
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    /* The stage's ranges for every rank (kvstream/stage.h, "Volume"): the blocks the step's own
     * tables name. Rank 0's allocator hands out the block ids every rank uses, and the ranks are
     * parked, so no allocation races the read. Skip encoder passes, which touch no KV groups. */
    if (!b || b->enc == 0) {
        kvstream_step_runs(ranks_[0]->kv, b, sched_.step_seqs(b), &stage_runs_,
                           sched_.step_seq_ctx(b), &stage_copy_runs_);
        kvstream_bound_live(&ranks_[0]->ctx, stage_runs_, &stage_copy_runs_);
        if (seam_ && cfg_.kv_streams) {
            std::vector<ppc::SecStageRun>& w = seam_stage_runs_;
            w.clear();
            // Use the reserved word to distinguish live ranges from pre-step mirror copies.
            auto append = [&](const auto& runs, int kind) {
                for (size_t g = 0; g < runs.size(); ++g)
                    if (const RadKVStream* s0 = ranks_[0]->kv.stream_view((int)g); s0 && s0->block_bytes > 0)
                        for (const KVStageRun& q : runs[g])
                            w.push_back({ (int32_t)g, kind, q.off / s0->block_bytes, q.bytes / s0->block_bytes });
            };
            append(stage_runs_, 0);
            append(stage_copy_runs_, 1);
            for (size_t g = 1; g < seam_links_.size(); ++g)
                seam_links_[g]->pending.raw(ppc::kSecStageRuns, w.data(), w.size() * sizeof w[0]);
        }
        for (size_t i = 1; i < ranks_.size(); ++i) {
            if (seam_follower(ranks_[i]->index)) continue;
            bool differ = false;
            for (size_t g = 0; g < stage_runs_.size(); ++g) {
                const RadKVStream* s0 = ranks_[0]->kv.stream_view((int)g);
                const RadKVStream* si = ranks_[i]->kv.stream_view((int)g);
                if (s0 && si && s0->block_bytes > 0 && si->block_bytes > 0 &&
                    si->block_bytes != s0->block_bytes) {
                    differ = true;
                    break;
                }
            }
            if (!differ) {
                kvstream_bound_live(&ranks_[i]->ctx, stage_runs_, &stage_copy_runs_);
            } else {
                auto scale_vec = [&](const std::vector<std::vector<KVStageRun>>& src) {
                    std::vector<std::vector<KVStageRun>> scaled = src;
                    for (size_t g = 0; g < scaled.size(); ++g) {
                        const RadKVStream* s0 = ranks_[0]->kv.stream_view((int)g);
                        const RadKVStream* si = ranks_[i]->kv.stream_view((int)g);
                        if (!s0 || !si || s0->block_bytes <= 0 || si->block_bytes <= 0 ||
                            si->block_bytes == s0->block_bytes)
                            continue;
                        for (KVStageRun& r : scaled[g]) {
                            r.off   = (r.off   / s0->block_bytes) * si->block_bytes;
                            r.bytes = (r.bytes / s0->block_bytes) * si->block_bytes;
                        }
                    }
                    return scaled;
                };
                const auto scaled_runs = scale_vec(stage_runs_);
                const auto scaled_copy = scale_vec(stage_copy_runs_);
                kvstream_bound_live(&ranks_[i]->ctx, scaled_runs, &scaled_copy);
            }
        }
    }
    /* A checkpoint inside the step: every rank's Ctx copies into its stage (Ctx::set_ckpt_snap). */
    return ckpt_stage_arm(b, plan ? *plan : sched_.plan());  // PP2XTP2: hugypufy
}

static inline void pipe_mark(const char* what, int step);

int Engine::issue_ahead(const RadBatch** out, std::vector<uint64_t>& cancel) {
    *out = nullptr;
    if (!pipelining_) return RAD_OK;
    // Bound the wait for a safe remap boundary even during continuous decode.
    if (desktop_capacity_ && rad_mono_ns() >= desktop_poll_ns_) return RAD_OK;
    /* The pipeline-parallel prototype (core/pipe_tokens.h) issues nothing ahead. The first stage
     * goes on from the last stage's tokens, which its host reads back and commits, while a step
     * issued ahead takes its rows' tokens from this engine's own sampler on the card (tried on
     * 2026-12-06: the first stage ran a step ahead on its own tokens, the last stage never waited
     * for it, and decode read 211 tok/s of nonsense). The last stage's step ahead would wait
     * inside the plugin for the first stage's next rows, which wait for the tokens this stage has
     * not read back yet: a deadlock at the first decode step (tried the same day). And each stage
     * builds its step where the plan is published or checked (Engine::pipe_plan_step): behind the
     * commit, from committed state. A prompt chunk never was issued ahead -- step_next answers
     * null for one -- so prefill runs as it did. */
    if (pipe_role() > 0) {
        /* The batch split (Scheduler::set_split): with several sequences the first stage issues
         * the OTHER group's next step behind the current one (Engine::issue_sibling); its rows
         * are the host's, from committed state, and need nothing the current step's card will
         * tell. The last stage issues nothing ahead. */
        if (pipe_role() == 1 && split_) return issue_sibling(out, cancel);
        return RAD_OK;
    }
    /* A flex release or a quiet window waits for a step boundary with nothing in flight. */
    if (flex_pending_.load(std::memory_order_acquire) || quiet_pending_.load(std::memory_order_acquire))
        return RAD_OK;
    for (int i = 0; i < serial_rows_ && serial_done_ > 0; ++i)
        /* --draft-depth adaptive: the row's own chain (Engine::depth_row_nodes); else the rounds
         * every row ran. */
        sched_.expect_draft(serial_row_[(size_t)i].seq, depth_row_nodes(i));
    /* A fixed verify prefix can be issued before the block's readback.
     * Leave the event pending for finish_block_drafter(), which still checks
     * acceptance and records the actual walk statistics before publication. */
    int fixed = 0;
    if (depth_block_ && block_depth_pending_)
        fixed = draft_depth_early_prefix(depth_cfg_, block_steps_, df2_lawless_,
                                         couple_draw_stage_, block_rows_, drafter_.name, meta_.arch_id);
    if (!fixed) RAD_TRY(block_depth_decide());
    for (int i = 0; i < block_rows_; ++i) {
        const int count = fixed ? fixed : (depth_block_ ? depth_of_[(size_t)i] : block_steps_);
        sched_.expect_draft(block_row_[(size_t)i].seq, count);
    }
    const RadBatch* nb = sched_.step_next();
    if (!nb) return RAD_OK;
    /* PPC-1: each follower uploads this build itself, first in its record. */
    if (seam_) RAD_TRY(seam_upload());
    /* The two host duties of a step, both writing what its first read wants on the card: the
     * state slots a fresh admission took are zeroed, and a prefix hit's recurrent half is copied
     * in, before the pass below. The loop does the same for a step it releases itself; here they
     * must be done now, because the loop reaches them only after this step has run. */
    clear_fresh_states();
    RAD_TRY(restore_hits(sched_.next_plan(), cancel));
    /* Its rows' tokens, positions and slots, advanced on the card behind this step's acceptance
     * and drafts. */
    RAD_TRY(advance_all(ADV_TRUNK, 0, false));
    RAD_TRY(prepare_release(nb, /*ahead=*/true));
    if (seam_) RAD_TRY(seam_write(ppc::kCmdModel, nb));
    issue_what_.store(kIssueModel, std::memory_order_release);
    step_batch_.store(nb, std::memory_order_release);
    barrier_->arrive_and_wait();
    barrier_->arrive_and_wait();
    const int st = step_status_.load(std::memory_order_acquire);
    if (st < 0) {
        RAD_ERR("step %d, issued ahead, failed: %s -- the engine cannot continue", nb->step,
                rad_strerror(st));
        return st;
    }
    *out = nb;
    return RAD_OK;
}

/* The batch split, the first stage of the pipeline prototype (Scheduler::set_split and
 * step_sibling): in place of issue_ahead, which continues the same rows on the card. The step in
 * flight carries one group of sequences; the other group's next step depends on nothing but the
 * last commit of its own sequences, so it is planned now, from committed state, like any step:
 * host rows with their drafts. In order:
 *
 *   - planned (Scheduler::step_sibling); nothing if that group has nothing to run, and then the
 *     next step is planned after the commit, as without the split;
 *   - its plan published (Engine::pipe_plan_step), so the last stage's mirror has applied it by
 *     the time that stage gets there;
 *   - its fresh state slots zeroed and its snapshot restores enqueued (Engine::restore_hits),
 *     as for a step about to open: on each rank's stream, behind the step in flight;
 *   - its forward pass released (kIssueModel), behind the step in flight's sampler chain.
 *
 * What is NOT done here is its sampler: the chain is staged from the step loop's issued branch
 * once this step is the open one, because the sampler's host staging is single-buffered and the
 * step in flight's chain has not been uploaded yet, and its tokens are not this engine's to keep
 * anyway. Its checkpoints are saved there too, before the next sibling is released: a later step
 * with a checkpoint inside it writes the same stage this step's save copies out of. */
int Engine::issue_sibling(const RadBatch** out, std::vector<uint64_t>& cancel) {  // PP2XTP2: hugypufy
    *out = nullptr;
    /* A flex release or a quiet window waits for a step boundary with nothing in flight. */
    if (flex_pending_.load(std::memory_order_acquire) || quiet_pending_.load(std::memory_order_acquire))
        return RAD_OK;
    int sib_st = RAD_OK;
    const RadBatch* nb = sched_.step_sibling(&sib_st);
    if (sib_st < 0) return sib_st;
    if (!nb) return RAD_OK;
    const StepPlan& np = sched_.next_plan();
    const int ps = pipe_plan_step(nb, &np);
    if (ps < 0) return ps;
    pipe_mark("sibling", nb->step);   /* planned behind the open step, its plan published */
    /* What a step about to open gets before its release (step_loop). A request the restore could
     * not serve is collected into the step loop's `cancel`, applied where that loop applies them:
     * after a join, never while the rank threads read the scheduler. */
    clear_fresh_states();
    const int rs = restore_hits(np, cancel);
    if (rs < 0) return rs;
    RAD_TRY(prepare_release(nb, /*ahead=*/true, &np));
    issue_what_.store(kIssueModel, std::memory_order_release);
    step_batch_.store(nb, std::memory_order_release);
    barrier_->arrive_and_wait();      /* release the ranks; the step loop joins them (join_sibling) */
    *out = nb;
    return RAD_OK;
}

/* The join of a step issue_sibling released: its forward pass is enqueued on every rank's stream.
 * Not waited for at once: the first stage's rank 0 spins in the plugin's hand-off for the copy of
 * the step's rows (arch/common/rad_pipe_relay.h), which lands when the card has run the step --
 * behind the open step's sampler chain --, and the step loop has its own waiting to do first (its
 * step's readback, and the last stage's record): done before this join, they fall in that spin. */
int Engine::join_sibling(const RadBatch* nb) {
    barrier_->arrive_and_wait();
    const int st = step_status_.load(std::memory_order_acquire);
    if (st < 0) {
        RAD_ERR("step %d, issued ahead, failed: %s -- the engine cannot continue", nb->step,
                rad_strerror(st));
        return st;
    }
    return RAD_OK;
}

/* --profile-ops also prints during the run. Counters are cumulative, so each dump covers the run so
 * far. Every 32 steps by default (RADIANCE_PROFILE_EVERY): per-op timing synchronises around every
 * launch (over a thousand per step on a large model), so a profiled step is several times slower. */
void Engine::profile_tick(Rank& r, int step) {
    static const int every = [] {
        const char* v = std::getenv("RADIANCE_PROFILE_EVERY");
        const int n = (v && *v) ? (int)std::strtol(v, nullptr, 10) : 32;
        return n > 0 ? n : 32;
    }();
    if (cfg_.profile_ops && step > 0 && (step % every) == 0) r.ctx.dump_profile();
}

void Engine::phase_mark(int p) {
    const auto now = std::chrono::steady_clock::now();
    phase_us_[p] += std::chrono::duration<double, std::micro>(now - phase_t_).count();
    phase_t_ = now;
}

/* Every error exit from the step loop goes through here, which does three things:
 *
 *   - aborts the barrier, so the parked rank threads see `stopping_`;
 *   - fails every queued or running request and answers its connection; the scheduler then
 *     refuses new submissions;
 *   - sets `loop_status_`, which run_server watches to stop HTTP, so the process exits with the
 *     error instead of queueing requests nothing will drain (spec §17).
 *
 * Brilliance: a device error (RAD_E_DEVICE) is also recorded as `fault_exit_`, unless a
 * collective's fault record already named it (coll_fault_check): the fleet does not load such an
 * engine again but ends the process (Fleet::reap; since 2026-11-19 every device-error
 * stop exits, not only a mailbox fault). Other errors keep the reap-and-reload. */
int Engine::fail_loop(int st) {
    if (st == RAD_E_DEVICE && fault_exit_.empty()) {
        const std::string detail = rad_dev_last_error();
        fault_exit_ = detail.empty()
            ? std::string("the step loop stopped on a device error (the log names it)")
            : "the step loop stopped on a device error -- " + detail;
    }
    stopping_.store(true, std::memory_order_release);
    /* Brilliance: the pipeline prototype's other stage leaves too (its waits see the ABORT word). */
    if (pipe_link_) {  // PP2XTP2: Brilliance
        pipe_link_->set_abort(pipe::kAbortStepFailed, "stage %d's step loop stopped: %s",
                              pipe_link_->stage(), rad_strerror(st < 0 ? st : RAD_E_STATE));
        pipe_link_->set_state(pipe::kStateFailed);
    }
    ranks_stopping_.store(true, std::memory_order_release);
    wake_hold();
    if (barrier_) barrier_->abort();
    sched_.shutdown("the engine stopped on an error and is not serving", st < 0 ? st : RAD_E_STATE);
    if (cvec_slots_) cvec_slots_->close();
    loop_status_.store(st < 0 ? st : RAD_E_STATE, std::memory_order_release);
    return st;
}

/* The pipeline-parallel prototype's role of this engine, from the RADIANCE_PIPE_STAGE=s/2 the
 * architecture's plugin reads for the layers it owns (arch/common/rad_pipe_relay.h hands the rows
 * forward from its step): 1 the first stage, which takes the last stage's tokens; 2 the last,
 * which gives them; 0 none. Negative, said, where the stage cannot serve: a value other than 0/2 or
 * 1/2, one process a card (PPC-1), chunk slicing (S-02: a slice runs some layers, a stage owns
 * others), or the link or token relay cannot be opened (Brilliance, 0.4.2). */
bool Engine::pipe_is_first_stage() {  // PP2XTP2: hugypufy
    const char* e = std::getenv("RADIANCE_PIPE_STAGE");
    if (!e || !*e) return false;
    long s = -1, S = 0;
    char slash = 0, tail = 0;
    return std::sscanf(e, "%ld%c%ld%c", &s, &slash, &S, &tail) == 3 &&
           slash == '/' && s == 0 && S >= 2;
}

int Engine::pipe_role() {  // PP2XTP2: hugypufy
    if (pipe_role_ >= 0) return pipe_role_;
    pipe_role_ = 0;
    const char* e = std::getenv("RADIANCE_PIPE_STAGE");
    if (!e || !*e) {
        /* A pipeline profile started as a plain server (serve.ps1 without win	ools\serve-pipe.ps1)
         * would serve the whole model on one pair: refused, so the profile means what it says. */
        if (const char* r = std::getenv("RADIANCE_PIPE_REQUIRED"); r && *r && std::strcmp(r, "0") != 0) {
            RAD_ERR("pipeline prototype: this profile is a pipeline's (RADIANCE_PIPE_REQUIRED) and no "
                    "stage was given. Start both stages with the Brilliance pipeline command (see SERVER.md)");
            pipe_role_ = -1;
            return -1;
        }
        return 0;
    }
    auto refuse = [&](const char* why) {
        RAD_ERR("pipeline prototype: RADIANCE_PIPE_STAGE=%s: %s", e, why);
        pipe_role_ = -1;
        return -1;
    };
    long s = -1, S = 0;
    char slash = 0, tail = 0;
    if (std::sscanf(e, "%ld%c%ld%c", &s, &slash, &S, &tail) != 3 || slash != '/' || s < 0 ||
        S != 2 || s >= S)
        return refuse("not 0/2 or 1/2 (the prototype runs two stages)");
    if (seam_)
        return refuse(ppc::refusal(ppc::Refuse::PipelineStage).text);
    if (cfg_.chunk_slices != 0)
        return refuse("not with --chunk-slices: a slice runs a range of layers, a stage owns another");
    if (cfg_.prefix_cache_mib > 0)
        return refuse("not with prefix-cache-mib: a host-tier restore finishes on each stage's own "
                      "clock, and the stages would admit the request at different steps");
    pipe_link_.reset(new pipe::Link());
    if (pipe_link_->open((int)s, (int)S, /*claim=*/true) < 0) {
        RAD_ERR("pipeline prototype: the stages' control (%s): %s", pipe::object_name("ctl").c_str(),
                pipe_link_->why());
        pipe_link_.reset();
        return refuse("the stages' control could not be opened");
    }
    std::unique_ptr<PipeTokens> t(new PipeTokens());
    if (t->open(pipe_link_.get()) < 0) {
        RAD_ERR("pipeline prototype: %s: %s", pipe::object_name("tok").c_str(), t->why);
        return refuse("the token relay could not be opened");
    }
    pipe_tok_ = std::move(t);
    pipe_beat_.reset(new pipe::Heartbeat());
    pipe_beat_->start(pipe_link_.get());
    pipe_watch_ = std::thread(&Engine::pipe_watch_loop, this);
    pipe_role_ = s == 0 ? 1 : 2;
    RAD_INFO("pipeline prototype: stage %ld of %ld (job %s), token relay %s: this engine %s", s, S,
             pipe::job_name().c_str(), pipe::object_name("tok").c_str(),
             pipe_role_ == 1 ? "takes the last stage's tokens in place of its own"
                             : "gives its tokens to the first stage");
    return pipe_role_;
}

/* The step loop leaves at its next iteration (Engine::step_loop's top). First reason kept. */
void Engine::pipe_set_down(const std::string& why) {
    {
        std::lock_guard<std::mutex> lk(pipe_mu_);
        if (pipe_down_.load(std::memory_order_acquire)) return;
        pipe_down_why_ = why;
        pipe_down_.store(true, std::memory_order_release);
    }
    pipe_cv_.notify_all();
    RAD_ERR("pipeline prototype: this stage stops serving: %s", why.c_str());
}

/* The watch over the other stage (see engine.h). Never ends a process unless the operator turned
 * BRILLIANCE_PIPE_LAST_RESORT on; by default, past the grace, it saves this process's stacks and
 * says so, and leaves the process to the operator (the 45 s self-end is for PPC-1's ranks
 * only). */
void Engine::pipe_watch_loop() {
    const int peer = 1 - pipe_link_->stage();
    uint64_t down_ms = 0;
    bool reported = false, stop_asked = false;
    const uint64_t grace = [] {
        const char* v = std::getenv("BRILLIANCE_PIPE_EXIT_GRACE_MS");
        const long long g = v && *v ? std::strtoll(v, nullptr, 10) : 45000;
        return (uint64_t)(g > 1000 ? g : 1000);
    }();
    const bool last_resort = [] {
        const char* v = std::getenv("BRILLIANCE_PIPE_LAST_RESORT");
        return v && (std::strcmp(v, "on") == 0 || std::strcmp(v, "1") == 0);
    }();
    while (!pipe_watch_stop_.load(std::memory_order_acquire)) {
        char why[400];
        if (!pipe_down_.load(std::memory_order_acquire) && !stopping_.load(std::memory_order_acquire)) {
            const int pc = pipe_link_->check_peer(peer, why, sizeof why);
            const int32_t ps = pipe_link_->ctl()->st[peer].state.load(std::memory_order_acquire);
            if (pc < 0 && !pipe_link_->abort_value() && (ps == pipe::kStateLeaving || ps == pipe::kStateDone)) {
                /* The other stage was stopped (Ctrl-Break, a service stop): this one stops the same
                 * way -- its drain, then a clean exit -- rather than failing. */
                RAD_INFO("pipeline prototype: %s; this stage stops too", why);
#if defined(_WIN32)
                if (!stop_asked) { stop_asked = true; (void)os::request_terminate(SIGTERM); }
#else
                pipe_set_down(why);
#endif
            } else if (pc < 0) {
                pipe_set_down(why);
            }
        }
        if ((pipe_down_.load(std::memory_order_acquire) || stop_asked) && !down_ms) down_ms = pipe::now_ms();
        if (down_ms && !reported && pipe::now_ms() - down_ms >= grace) {
            reported = true;
            const char* base = std::getenv("BRILLIANCE_PIPE_LOG");
            const std::string path = fmt("%s.stage%d.stacks.txt",
                                         base && *base ? base : fmt("radiance-pipe-%s", pipe::job_name().c_str()).c_str(),
                                         pipe_link_->stage());
            std::string serr;
#if defined(_WIN32)
            const std::string exe = os::exe_dir() + "\\brl-stacks.exe";
            const bool saved = ppc::save_stacks(exe, pipe::self_pid(), path, 30000, &serr);
#else
            /* Brilliance: brl-stacks and ppc::save_stacks are Windows only (os/os.h and ppc/life.h are
             * included for _WIN32 above); a host build elsewhere reports the stage without its stacks. */
            const bool saved = false;
            serr = "saving stacks is Windows only";
#endif
            if (saved)
                RAD_ERR("pipeline prototype: stage %d is still here %.0f s after it stopped serving; "
                        "its stacks: %s", pipe_link_->stage(), grace / 1000.0, path.c_str());
            else
                RAD_ERR("pipeline prototype: stage %d is still here %.0f s after it stopped serving; "
                        "its stacks were not saved: %s", pipe_link_->stage(), grace / 1000.0, serr.c_str());
            if (last_resort) {
                RAD_ERR("pipeline prototype: BRILLIANCE_PIPE_LAST_RESORT=on: stage %d ends itself "
                        "now (exit code 3). Check its cards' power and clock settings, then run "
                        "device_test on those cards.",
                        pipe_link_->stage());
                pipe::self_end(3);
            }
            RAD_ERR("pipeline prototype: stage %d is left running for the operator "
                    "(BRILLIANCE_PIPE_LAST_RESORT is off): use the Brilliance stop command to send Ctrl-Break; "
                    "a process that does not stop is the operator's call", pipe_link_->stage());
        }
        for (int i = 0; i < 4 && !pipe_watch_stop_.load(std::memory_order_acquire); ++i)
            pipe::bell_wait(pipe::Bell{}, 50);
    }
}

/* Under RADIANCE_PIPE_DEBUG, the step loop's own points in time, one line each -- "PPM <us>
 * <point> <step>" -- so the time a decode step spends in each stage, and between them, can be
 * read off two logs that share one clock (CLOCK_MONOTONIC is the system's). */
static inline void pipe_mark(const char* what, int step) {
    static const bool on = [] { const char* e = std::getenv("RADIANCE_PIPE_DEBUG"); return e && e[0] == '1'; }();
    if (!on) return;
    fprintf(stderr, "PPM %lld %s %d\n",
            (long long)std::chrono::duration_cast<std::chrono::microseconds>(
                             std::chrono::steady_clock::now().time_since_epoch()).count(),
            what, step);
}

/* A request's identity across the two engines, which mint their own ids: what decides its rows
 * -- its tokens, its length, how it is sampled, where it stops -- hashed. Not the seed: the first
 * stage's own draws are never kept, so the two may draw from different ones. Requests alike in all
 * of it are interchangeable, which is what the mirror needs of them. */
uint64_t Engine::pipe_hash(const Request& r) {
    uint64_t h = 1469598103934665603ull;
    auto mix  = [&](uint64_t x) { h ^= x; h *= 1099511628211ull; };
    auto mixf = [&](float f) { uint32_t u = 0; std::memcpy(&u, &f, sizeof u); mix(u); };
    mix(r.prompt.size());
    for (int32_t t : r.prompt) mix((uint64_t)(uint32_t)t);
    mix((uint64_t)(uint32_t)r.max_tokens);
    mixf(r.sp.temp);
    if (r.sp.uses_thinking_temp()) mixf(r.sp.thinking_temp);
    mixf(r.sp.top_p);
    mix((uint64_t)(uint32_t)r.sp.top_k);
    mixf(r.sp.min_p);
    mixf(r.sp.typical_p);
    mixf(r.sp.rep_penalty);
    mixf(r.sp.freq_penalty);
    mixf(r.sp.pres_penalty);
    mix(r.ignore_eos ? 1u : 0u);
    mix(r.stop.size());
    for (const std::string& x : r.stop) {
        mix(x.size());
        for (unsigned char c : x) mix((uint64_t)c);
    }
    return h;
}

/* The mirror: a request that arrived over HTTP waits here until the planner's step admits one
 * with its hash (Engine::pipe_mirror_loop). Its id and its sink stay its own. */
bool Engine::pipe_park(std::unique_ptr<Request> r) {
    if (!r) return false;
    const uint64_t h = pipe_hash(*r);
    {
        std::lock_guard<std::mutex> lk(pipe_mu_);
        pipe_parked_[h].push_back(std::move(r));
    }
    pipe_cv_.notify_all();
    return true;
}

bool Engine::pipe_unpark(uint64_t id) {
    std::unique_ptr<Request> r;
    {
        std::lock_guard<std::mutex> lk(pipe_mu_);
        for (auto it = pipe_parked_.begin(); it != pipe_parked_.end() && !r; ++it)
            for (size_t i = 0; i < it->second.size(); ++i)
                if (it->second[i]->id == id) {
                    r = std::move(it->second[i]);
                    it->second.erase(it->second.begin() + (long)i);
                    break;
                }
    }
    if (!r) return false;
    if (server::Sink* k = static_cast<server::Sink*>(r->sink))
        if (!k->done()) k->fail(RAD_E_CANCELLED, "cancelled before the pipeline admitted it");
    return true;
}

/* The mirror's thread: each plan in turn -- wait for it, admit the requests it names in its order
 * (a hash a request: the first parked one that fits), keep the plan -- then let the step loop
 * build the step and check it against the plan. */
void Engine::pipe_mirror_loop() {
    for (uint64_t n = 0;; ++n) {
        PipeTokens::Plan p;
        for (;;) {
            const int rc = pipe_tok_->get_plan(n, &p, std::chrono::microseconds(50000));
            if (rc == RAD_OK) break;
            if (rc < 0) {
                RAD_ERR("pipeline prototype: the plan relay: %s", pipe_tok_->why);
                pipe_set_down(std::string("the plan relay: ") + pipe_tok_->why);
                return;
            }
            if (stopping_.load(std::memory_order_acquire) || pipe_down_.load(std::memory_order_acquire))
                return;
        }
        /* The batch split: the planner publishes plan n + 1 while step n is still in flight
         * (Engine::issue_sibling), so this thread can be here long before the step loop built step
         * n - 1. The plan's requests go into the scheduler only once every step before n is built:
         * a request in the queue is admitted by the next step that can (step() admits all the plan
         * admitted), and that has to be step n, whose plan names it -- not the step before, which
         * would then differ from the planner's. (Without the split the planner published each plan
         * after its commit of the step before, which made this true by itself.) */
        {
            /* This stage's own step loop; it leaves on pipe_down_ (which notifies pipe_cv_). */
            std::unique_lock<std::mutex> lk(pipe_mu_);
            while (!(stopping_.load(std::memory_order_acquire) || pipe_down_.load(std::memory_order_acquire) ||
                     pipe_built_ >= n))
                pipe_cv_.wait_for(lk, std::chrono::milliseconds(100));
            if (stopping_.load(std::memory_order_acquire) || pipe_down_.load(std::memory_order_acquire)) return;
        }
        bool ok = true;
        for (int k = 0; k < p.n_new && ok; ++k) {
            std::unique_ptr<Request> r;
            {
                /* The request reaches this stage over HTTP from the proxy, which sends it to both:
                 * bounded (RADIANCE_PIPE_WAIT_S), and the pipeline is aborted if it never comes. */
                std::unique_lock<std::mutex> lk(pipe_mu_);
                const uint64_t t0 = pipe::now_ms();
                bool late = false;
                while (!(stopping_.load(std::memory_order_acquire) || pipe_down_.load(std::memory_order_acquire) ||
                         !pipe_parked_[p.new_hash[k]].empty())) {
                    if (pipe::now_ms() - t0 >= pipe::wait_bound_ms()) { late = true; break; }
                    pipe_cv_.wait_for(lk, std::chrono::milliseconds(100));
                }
                if (late) {
                    lk.unlock();
                    pipe_link_->set_abort(pipe::kAbortTimeout, "plan %llu's request %d never reached "
                                          "stage %d (the proxy sends every request to both stages)",
                                          (unsigned long long)n, k, pipe_link_->stage());
                    pipe_set_down(pipe_link_->abort_text());
                    return;
                }
                if (stopping_.load(std::memory_order_acquire) || pipe_down_.load(std::memory_order_acquire)) return;
                auto& v = pipe_parked_[p.new_hash[k]];
                r = std::move(v.back());
                v.pop_back();
                /* the n-th request admitted, as the planner numbered it */
                pipe_ordinal_[r->id] = (uint64_t)pipe_ordinal_.size();
            }
            const int rc = sched_.add(std::move(r));
            if (rc < 0) {
                RAD_ERR("pipeline prototype: the mirror's scheduler refused a request the planner "
                        "admitted (plan %llu, its %d-th): %s",
                        (unsigned long long)n, k, rad_strerror(rc));
                ok = false;
            }
        }
        {
            std::lock_guard<std::mutex> lk(pipe_mu_);
            std::memcpy(&pipe_plans_[(size_t)(n % (uint64_t)PipeTokens::kPlanRing)], &p, sizeof p);
        }
        pipe_applied_.store(n + 1, std::memory_order_release);
        pipe_tok_->plan_applied(n);
        sched_.wake();
        if (!ok) {
            pipe_link_->set_abort(pipe::kAbortMismatch, "stage %d's scheduler refused a request plan "
                                  "%llu admitted", pipe_link_->stage(), (unsigned long long)n);
            pipe_set_down(pipe_link_->abort_text());
            return;
        }
    }
}

/* The last stage publishes the committed tokens and the next draft chains, after its drafter has
 * finished and the scheduler has applied the request limits. The first stage takes the accepted
 * tokens before its commit and installs those same chains afterwards so both stages plan the same
 * next step. This covers block and serial drafters. */
int Engine::pipe_draft_step(const StepOut& so) {
    const StepPlan& plan = sched_.plan();
    const int role = pipe_role();
    if (role < 1 || plan.e.empty()) return RAD_OK;
    const int64_t n = (int64_t)plan.e.size();
    if (role == 2) {
        std::vector<PipeTokens::Out> ents((size_t)n);
        for (size_t i = 0; i < plan.e.size(); ++i) {
            const StepEntry& e = plan.e[i];
            PipeTokens::Out& x = ents[i];
            std::memset(&x, 0, sizeof x);
            if (so.first_row[i] < 0) continue;
            x.tok = so.token[i];
            x.acc = so.accepted[i];
            const int count = sched_.copy_draft_chain(e.seq, x.draft, PipeTokens::kDraft);
            if (count < 0) {
                RAD_ERR("pipeline prototype: the draft for sequence %llu must be a chain of at most %d tokens",
                        (unsigned long long)e.seq, PipeTokens::kDraft);
                return count;
            }
            x.n_draft = count;
        }
        const int rc = pipe_tok_->put(n, ents.data());
        if (rc < 0) RAD_ERR("the pipeline's token relay: %s", pipe_tok_->why);
        return rc;
    }
    /* the first stage: the proposals its step was sent */
    for (size_t i = 0; i < plan.e.size() && i < pipe_in_.size(); ++i) {
        const PipeTokens::Out& x = pipe_in_[i];
        if (x.n_draft <= 0) continue;
        const int rc = sched_.set_draft(plan.e[i].seq, x.draft, x.n_draft, nullptr);
        /* A sequence this step finished is gone from the scheduler, and its drafts are nobody's:
         * the last stage's own finish_block_drafter lets the same answer by. */
        if (rc == RAD_E_NOTFOUND) continue;
        if (rc < 0) {
            RAD_ERR("pipeline prototype: the first stage could not take the last stage's %d draft(s) "
                    "for sequence %llu: %s",
                    x.n_draft, (unsigned long long)plan.e[i].seq, rad_strerror(rc));
            return rc;
        }
    }
    return RAD_OK;
}

/* The step the scheduler just built (b): the planner numbers the requests it admits and
 * publishes the step's entries; the mirror checks its own against the plan it was built from.
 * A step's entries name its sequences by admission ordinal, so both read the same whatever ids
 * their engines minted. */
int Engine::pipe_plan_step(const RadBatch* b, const StepPlan* of) {
    const StepPlan& plan = of ? *of : sched_.plan();
    const int role = pipe_role();
    if (plan.e.size() > (size_t)PipeTokens::kMaxEnt) {
        RAD_ERR("pipeline prototype: a step with %zu sequences; a plan holds %d", plan.e.size(),
                PipeTokens::kMaxEnt);
        return RAD_E_STATE;
    }
    PipeTokens::Plan p;
    std::memset(&p, 0, sizeof p);
    p.step  = b->step;
    p.group = plan.group;   /* the batch split: the mirror plans its step for this group */
    p.hold  = plan.hold ? 1 : 0;   /* and holds its prefill rows as the planner did */
    p.n_e   = (uint32_t)plan.e.size();
    {
        std::lock_guard<std::mutex> lk(pipe_mu_);
        for (size_t i = 0; i < plan.e.size(); ++i) {
            const StepEntry& e = plan.e[i];
            auto it = pipe_ordinal_.find(e.seq);
            if (it == pipe_ordinal_.end()) {
                if (role != 1 || p.n_new >= PipeTokens::kMaxNew || !e.req) {
                    RAD_ERR("pipeline prototype: step %d carries a sequence (%llu) no plan admitted",
                            b->step, (unsigned long long)e.seq);
                    return RAD_E_STATE;
                }
                const uint64_t ord = (uint64_t)pipe_ordinal_.size();
                it = pipe_ordinal_.emplace(e.seq, ord).first;
                p.new_hash[p.n_new++] = pipe_hash(*e.req);
            }
            p.e[i].ord      = it->second;
            p.e[i].n_tokens = e.n_tokens;
            p.e[i].ctx_len  = e.ctx_len;
            p.e[i].n_spec   = e.n_spec;
            p.e[i].flags    = (e.produces_token ? 1u : 0u) | (e.is_prefill ? 2u : 0u);
        }
    }
    if (role == 1) {
        const int rc = pipe_tok_->put_plan(p);
        if (rc < 0) {
            RAD_ERR("step %d: the pipeline's plan relay: %s", b->step, pipe_tok_->why);
            return rc;
        }
        ++pipe_step_n_;
        return RAD_OK;
    }
    /* the mirror */
    if (pipe_applied_.load(std::memory_order_acquire) < pipe_step_n_ + 1) {
        RAD_ERR("pipeline prototype: step %d was built before the planner's plan %llu was applied",
                b->step, (unsigned long long)pipe_step_n_);
        return RAD_E_STATE;
    }
    const PipeTokens::Plan& q =
        pipe_plans_[(size_t)(pipe_step_n_ % (uint64_t)PipeTokens::kPlanRing)];
    for (uint32_t i = 0; i < p.n_e || i < q.n_e; ++i) {
        const bool same = i < p.n_e && i < q.n_e &&
                          p.e[i].ord == q.e[i].ord && p.e[i].n_tokens == q.e[i].n_tokens &&
                          p.e[i].ctx_len == q.e[i].ctx_len && p.e[i].n_spec == q.e[i].n_spec &&
                          p.e[i].flags == q.e[i].flags;
        if (same) continue;
        if (p.group != q.group)
            RAD_ERR("pipeline prototype: the planner's step %lld carries group %d and this stage was "
                    "asked for %d", (long long)q.step, q.group, p.group);
        RAD_ERR("pipeline prototype: the two engines built different steps (the planner's step "
                "%lld, this one's %d): entry %u of %u against %u -- ordinal %llu against %llu, "
                "%d against %d tokens, context %d against %d, %d against %d drafts, flags %u "
                "against %u. The engines are restarted together.",
                (long long)q.step, b->step, i, q.n_e, p.n_e,
                (unsigned long long)(i < p.n_e ? p.e[i].ord : 0), (unsigned long long)(i < q.n_e ? q.e[i].ord : 0),
                i < p.n_e ? p.e[i].n_tokens : -1, i < q.n_e ? q.e[i].n_tokens : -1,
                i < p.n_e ? p.e[i].ctx_len : -1, i < q.n_e ? q.e[i].ctx_len : -1,
                i < p.n_e ? p.e[i].n_spec : -1, i < q.n_e ? q.e[i].n_spec : -1,
                i < p.n_e ? p.e[i].flags : 0u, i < q.n_e ? q.e[i].flags : 0u);
        return RAD_E_STATE;
    }
    ++pipe_step_n_;
    return RAD_OK;
}


int Engine::step_loop() {
    /* The batch is built on rank 0's stream into rank 0's memory, so this thread binds rank 0's
     * device; the backend's current device is thread-local and starts at device 0. */
    if (rad_dev_set(ranks_[0]->device) < 0)
        RAD_ERR("step loop: could not bind rank 0's device");
    const std::vector<int> tp_cards = rank_devices();
    const TpGateActive tp_active(tp_cards);
    StepOut so;
    int idle = 0;
    std::vector<uint64_t> cancel;
    /* Not in KL mode: its scored rows are copied out of the logits buffer after collection, and a
     * pass issued ahead would overwrite them. */
    /* Nor under the buffer probe (RADIANCE_DUMP_BUF at -vv): it reads after the step is
     * collected, and a pass issued ahead would already have rewritten what it shows. */
    const char* probe = std::getenv("RADIANCE_DUMP_BUF");
    const bool probing = (int)log_level() >= (int)Log::Trace && probe && *probe;
    pipelining_ = !cfg_.kld() && !cfg_.calib() && !embedding_ && !probing &&
                  (serial_drafting() || block_drafting() || cfg_.n_spec <= 0 ||
                   cfg_.pipe_remote_drafter);  // PP2XTP2: hugypufy
    early_ids_ = !cfg_.kld() && !embedding_;
    /* A tree's acceptance moves K and V on the card behind the step issued ahead. The KL mode
     * drafts nothing and an embedding model declares no drafter, so no server reaches this today;
     * it keeps a tree from running unverified should another path turn pipelining off. */
    if (tree_ && !pipelining_) {
        RAD_ERR("speculation: drafter '%s' proposes trees, which are verified only on steps issued "
                "ahead, and this server issues none; ask the plugin for a chain", drafter_.name);
        return fail_loop(RAD_E_UNSUPPORTED);
    }
    /* The pipeline-parallel prototype (core/pipe_tokens.h): with several requests a step the last
     * stage mirrors the first's plans from a thread of its own (Engine::pipe_mirror_loop). */
    if (pipe_role() < 0) return fail_loop(RAD_E_STATE);  // PP2XTP2: hugypufy
    if (pipe_role() > 0 && tree_) {
        RAD_ERR("pipeline prototype: drafter '%s' proposes trees; the first stage mirrors a chain's "
                "drafts only", drafter_.name);
        return fail_loop(RAD_E_UNSUPPORTED);
    }
    if (pipe_role() == 2) pipe_mirror_ = std::thread(&Engine::pipe_mirror_loop, this);
    /* The batch split (Scheduler::set_split, Engine::issue_sibling): the first stage's, where the
     * scheduler's per-step policies allow it. The last stage follows the planner: each plan says
     * which group its step carries (the mirror_group below). */
    if (pipe_role() == 1) {
        split_ = pipelining_ && sched_.set_split(true);
        RAD_INFO("pipeline prototype: the batch split %s", split_
                     ? "on: a step carries one group's rows, the groups alternate, and the first "
                       "stage issues the other group's next step behind the open one"
                     : "off: a per-step policy of the scheduler is on, and a step planned before "
                       "the commit would read it out of turn");
    }
    const bool t_on = (int)log_level() >= (int)Log::Debug;
    /* Brilliance: the fault poll's test stand-in (test_fault_step_), on the host backend only, so a
     * card's run never carries it. */
    if (const char* v = std::getenv("BRILLIANCE_TEST_COLL_FAULT"); v && *v) {
        char* end = nullptr;
        const long k = std::strtol(v, &end, 10);
        const bool late = end && std::strcmp(end, ":late") == 0;
        if (!device_is_host())
            RAD_WARN("BRILLIANCE_TEST_COLL_FAULT=%s is for the host backend's tests; ignored on a "
                     "card", v);
        else if (end == v || k < 0 || (*end && !late))
            RAD_WARN("BRILLIANCE_TEST_COLL_FAULT=%s: expected <step> or <step>:late; ignored", v);
        else {
            test_fault_step_ = (int)k;
            test_fault_late_ = late;
            RAD_WARN("BRILLIANCE_TEST_COLL_FAULT: a stand-in collective fault is latched in step "
                     "%d%s", test_fault_step_, late ? ", after its collection looks" : "");
        }
    }
    /* The next step's forward pass when already issued behind the previous step, before its
     * readback (Scheduler::step_next). */
    const RadBatch* ahead = nullptr;
    /* Held across every GPU-active TP>=2 window (including an in-flight `ahead` step) so a newly
     * woken TP>=2 engine on overlapping cards can never launch while a prior `ahead` step is still
     * executing on the GPUs. Uncontended cost when alone is a single mutex lock per active burst. */
    std::optional<TpStepLock> tp_lock;
    /* Tracks whether a GPU step has been launched without a confirmed full drain yet, so
     * lora_epoch_ only advances on real GPU completions rather than host loop iterations. */
    bool gpu_work_pending = false;
    /* Declared after `so` and `tp_lock` so any exit (error or shutdown) drains every rank's GPU
     * stream before releasing `tp_lock` or unwinding stack buffers such as `so.lg`. */
    struct StepExitGuard {
        Engine* self;
        std::optional<TpStepLock>& tp_lock;
        bool& gpu_work_pending;
        ~StepExitGuard() {
            if (gpu_work_pending || tp_lock) {
                /* If a TP>=2 rank failed asymmetrically on a real card, a peer rank's stream may
                 * be blocked inside a GPU collective that will never finish. Bound the drain so
                 * the process exits cleanly instead of wedging under TpStepLock. */
                const bool asym_tp = self->ranks_.size() > 1 &&
                                     self->step_status_.load(std::memory_order_acquire) < 0 &&
                                     !device_is_host();
                std::mutex wmu;
                std::condition_variable wcv;
                bool drained = false;
                std::thread wd;
                if (asym_tp) {
                    wd = std::thread([&]() {
                        std::unique_lock<std::mutex> lk(wmu);
                        if (!wcv.wait_for(lk, std::chrono::seconds(15), [&]() { return drained; }))
                            fatal("step loop: TP>=2 drain timed out after an asymmetric rank "
                                  "failure; exiting rather than deadlocking under TpStepLock");
                    });
                }
                const int drc = self->drain_streams();
                if (wd.joinable()) {
                    {
                        std::lock_guard<std::mutex> lk(wmu);
                        drained = true;
                    }
                    wcv.notify_one();
                    wd.join();
                }
                if (drc < 0)
                    fatal("step loop: refusing to unwind stack buffers or release TP gate after "
                          "a failed device drain");
                gpu_work_pending = false;
                self->sched_.flush_tps_pending();
                self->reclaim_tps_events();
            }
            tp_lock.reset();
        }
    } step_exit_guard{ this, tp_lock, gpu_work_pending };
    /* A step that runs for 20 s reports where the step loop waits: its syscall and its stack.
     * Every iteration, idle or not, marks progress, so only a stuck step is reported. */
    rad::StallWatch step_watch("step", 20000);
    if (pipe_link_) pipe_link_->set_state(pipe::kStateServing);  // PP2XTP2: Brilliance
    while (!stopping_.load(std::memory_order_acquire)) {
        step_watch.progress();
        /* Brilliance: the pipeline prototype's other stage is gone, stopping or aborted
         * (Engine::pipe_watch_loop): this stage cannot serve alone. */
        if (pipe_down_.load(std::memory_order_acquire)) {
            {
                std::lock_guard<std::mutex> lk(pipe_mu_);
                RAD_ERR("pipeline prototype: the step loop leaves: %s", pipe_down_why_.c_str());
            }
            return fail_loop(RAD_E_CANCELLED);
        }
        phase_t_ = std::chrono::steady_clock::now();
        /* Release tp_lock before host/fleet boundary operations that acquire their own TpStepLock
         * (run_encodes) or TpCardPause (flex_service, quiet_service, KV flex grow), or when
         * another thread is waiting to pause the card for VMem remaps. */
        if (!ahead && tp_lock &&
            (sched_.encode_due() ||
             flex_pending_.load(std::memory_order_acquire) ||
             quiet_pending_.load(std::memory_order_acquire) ||
             tp_gate_contended(tp_cards) ||
             (broker_ && !ranks_.empty() && ranks_[0]->kv.flex()))) {
            if (gpu_work_pending) {
                const int drc = drain_streams();
                if (drc < 0)
                    fatal("step loop: refusing to release card gate after a failed device drain (%s)",
                          rad_strerror(drc));
                gpu_work_pending = false;
                sched_.flush_tps_pending();
                reclaim_tps_events();
            }
            tp_lock.reset();
        }
        if (!ahead && desktop_capacity_) {
            const int64_t target = desktop_target();
            if (target >= 0) {
                if (const int rc = drain_streams(); rc < 0) return fail_loop(rc);
                gpu_work_pending = false;
                sched_.flush_tps_pending();
                reclaim_tps_events();
                tp_lock.reset();
                if (const int rc = desktop_resize(target); rc < 0) return fail_loop(rc);
            }
        }
        /* Encode at most one pass of media for waiting requests while nothing is in flight and
         * decode interleave is not holding prefill/encode work back. */
        if (!ahead && sched_.encode_due()) {
            if (const int es = run_encodes(); es < 0) return fail_loop(es);
        }
        if (!ahead) {
            flex_service();
            quiet_service();
            flex_room_tick(rad_mono_ns());
        }
        const bool issued = ahead != nullptr;
        const RadBatch* b = ahead;
        ahead = nullptr;
        /* Read before the step looks for work, so a request added after it found none still wakes
         * the idle wait below. */
        const uint64_t woke = issued ? 0 : sched_.wake_seq();
        /* The replies that ended in the last step or were cancelled since, before a new step or an
         * admission wants their pages. Hold TpStepLock around the GPU copy so a concurrent
         * TpCardPause cannot remap/unmap VMem while checkpoint_save executes on the card. */
        if (sched_.replies_due()) {
            if (!tp_lock) tp_lock.emplace(tp_cards, true);
            if (const int rs = save_replies(&gpu_work_pending); rs < 0) return fail_loop(rs);
        }
        int step_st = RAD_OK;
        if (issued) sched_.promote_next();
        else if (pipe_role() == 2) {  // PP2XTP2: hugypufy
            /* The mirror builds nothing before the planner's plan for its next step is applied
             * (Engine::pipe_mirror_loop). With none within a few milliseconds it idles as an
             * empty engine does, and applying one wakes it. */
            const auto t0 = std::chrono::steady_clock::now();
            while (pipe_applied_.load(std::memory_order_acquire) < pipe_step_n_ + 1 &&
                   !stopping_.load(std::memory_order_acquire) &&
                   !pipe_down_.load(std::memory_order_acquire) &&
                   std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(5))
                std::this_thread::yield();
            if (pipe_applied_.load(std::memory_order_acquire) >= pipe_step_n_ + 1) {
                /* The batch split: the plan says which group's rows its step carries, and the
                 * scheduler plans for that group (Scheduler::mirror_group). The mirror applied
                 * the plan before pipe_applied_ reached it, so its copy is the planner's. */
                {
                    const PipeTokens::Plan& q =
                        pipe_plans_[(size_t)(pipe_step_n_ % (uint64_t)PipeTokens::kPlanRing)];
                    sched_.mirror_group(q.group, q.hold != 0);
                }
                b = sched_.step(&step_st);
            }
        } else b = sched_.step(&step_st, /*prior_step_drained=*/!gpu_work_pending);
        if (step_st < 0) return fail_loop(step_st);
        /* PPC-1: each follower uploads a build the loop made itself, first in its record. */
        if (seam_ && b && !issued)
            if (const int us = seam_upload(); us < 0) return fail_loop(us);
        if (memory_fence_status() < 0) return fail_loop(memory_fence_status());
        /* The pipeline-parallel prototype: the planner publishes this step's plan, the mirror
         * checks its step against it (Engine::pipe_plan_step). A step the first stage planned
         * behind the one before it (the batch split, Engine::issue_sibling) published its plan
         * then, before its forward pass was released. */
        if (b && b->draft_pass == 0 && pipe_role() > 0 && !issued) {  // PP2XTP2: hugypufy
            const int ps = pipe_plan_step(b);
            if (ps < 0) return fail_loop(ps);
            /* The mirror may now admit the next plan's requests (Engine::pipe_mirror_loop). */
            if (pipe_role() == 2) {
                {
                    std::lock_guard<std::mutex> lk(pipe_mu_);
                    ++pipe_built_;
                }
                pipe_cv_.notify_all();
            }
        }
        if (b && pipe_role() > 0) pipe_mark("planned", b->step);   /* built, staged, planned; a step planned behind the one before it: made the open one */
        if (!b) {
            if (gpu_work_pending) {
                if (const int rc = drain_streams(); rc < 0) return fail_loop(rc);
                gpu_work_pending = false;
                sched_.flush_tps_pending();
                reclaim_tps_events();
            }
            tp_lock.reset();
            /* Streams are confirmed drained; any cooling LoRA slot is now safe to reuse. */
            lora_epoch_.fetch_add(lora::kSlotCoolRounds, std::memory_order_acq_rel);
            /* Idle: back off in small steps instead of spinning; the first wait is short so a new
             * request into an empty engine is not delayed. */
            step_batch_.store(nullptr, std::memory_order_release);
            /* Brilliance: a fault of a step no later collection looked at -- its request was
             * cancelled between an interior chunk and its next sampled row -- stops the engine
             * here, not in the next request's first step (coll_fault_check, kIdle). */
            if (const int fs = coll_fault_check(-1, nullptr, FaultLook::kIdle); fs < 0)
                return fail_loop(fs);
            drain_completed();
            /* Brilliance (fast-loop): a warm reload's settings land here, with nothing in flight. */
            retune_service();
            sched_.publish(/*idle=*/true);
            for (auto& rk : ranks_) rk->ctx.ct_idle();   /* the CPU tail's workers may sleep */
            /* Work is waiting only on the encoder: loop immediately. */
            if (sched_.encodes_pending()) { idle = 0; continue; }
            /* Release deferred by the last step. A request cancelled while a drafter pass was being
             * built keeps its blocks until the passes naming them run (Scheduler::cancel), and
             * commit() normally releases them; an idle engine makes no commit, and those blocks
             * may be what blocks the next admission. Drain the streams first so no in-flight pass
             * still reads them. */
            if (sched_.has_deferred()) {
                if (const int rc = release_deferred_quietly(); rc < 0) return fail_loop(rc);
            }
            /* Parcels imported on a step that did not wait on the device (e.g. a non-final prefill
             * chunk or a refused admission) may still be read by either transfer streams or
             * ctx.stream() (checkpoint_restore_from_raw on a pending P2P snapshot). Drain all
             * streams before dropping the holds. */
            if (!import_hold_.empty()) {
                if (const int rc = drain_streams(); rc < 0) return fail_loop(rc);
                import_hold_.clear();
            }
            tier_tick();
            /* A handoff's copy out is in flight or waiting (or a streamed P2P chunk arrived on
             * decode): look again at the transfer's pace, not the idle wait's (up to 20 ms). */
            if (p2p_stream_sink_ && p2p_stream_sink_->pending()) {
                idle = 0;
                continue;
            }
            if (sched_.exports_pending() > 0) {
                idle = 0;
                continue;
            }
            if (!p2p_snap_pending_.empty() && idle > 20) idle = 20;
            /* A park waits here once the tiers' copies and async restores have landed, before the
             * idle work that would touch the card (the loan's fills). */
            const bool tier_busy = pump_ && (!pump_->copy.empty() ||
                                             pump_->restore_active.load(std::memory_order_acquire));
            if (hold_req_.load(std::memory_order_acquire) && !tier_busy) {
                hold_point(&step_watch);
                continue;
            }
            expire_tick(rad_mono_ns());
            loan_tick(/*idle=*/true);
            xflex_tick(/*busy=*/false, tp_cards);
            /* A request (or a cancel, a park, a quiet call) wakes the wait at once; otherwise it
             * lengthens, up to 20 ms, which the periodic idle work above tolerates. While an async
             * host-tier restore is in flight on an otherwise idle engine, keep the poll short so
             * admission happens as soon as DMA signals. */
            if (pump_ && pump_->restore_active.load(std::memory_order_acquire)) idle = 1;
            else if (idle < 200) ++idle;
            sched_.wait_idle(woke, std::chrono::microseconds(idle * 100));
            continue;
        }
        idle = 0;
        if (t_on) phase_mark(PH_PLAN);

        /* A step issued ahead cleared its fresh slots when it was issued: the loop reaches this
         * point after that step's pass has run, and the clear would wipe the state it computed. */
        if (!issued) clear_fresh_states();

        /* Entries that want logits rows, in BatchBuilder's out_ids order: those with
         * produces_token, 1 + n_spec rows each. Row and sequence indices differ (a mid-prompt
         * chunk produces no row). */
        const StepPlan& plan = sched_.plan();
        /* One entry per request; Sampler::build_step expands each into 1 + n_draft rows itself
         * (giving each position its RNG coordinate), so one push per row would stage (1+n)^2 rows.
         * `first_row` indexes sampled tokens, so it counts rows. */
        so.reqs.clear();
        so.first_row.assign(plan.e.size(), -1);
        int32_t logit_row = 0;
        for (size_t i = 0; i < plan.e.size(); ++i) {
            const StepEntry& e = plan.e[i];
            if (!e.produces_token) continue;
            so.first_row[i] = logit_row;
            logit_row += 1 + e.n_spec;
            so.reqs.push_back(const_cast<Request*>(e.req));
        }
        so.n_rows = logit_row;
        /* The boosts first: a follower's come as rows, and the rows it is asked to keep are named in
         * the step's own record, so nothing may send a record between the two. */
        stage_think_exit_rows(plan, so);
        if (ppc_leader() && !think_exit_rows_.empty())
            if (const int ts = rows_send(ppc::kRowsThinkExit, 0, think_exit_rows_.data(),
                                         (int64_t)(think_exit_rows_.size() * sizeof(ThinkExitRow)));
                ts < 0) return fail_loop(ts);
        if (const int ss = stage_scored_rows(plan, so, cancel); ss < 0) return fail_loop(ss);
        if (cfg_.kld())
            if (const int ks = keep_kld_rows(b, so); ks < 0) return fail_loop(ks);

        /* The sampler's host work, run while the ranks enqueue (see build_mu_ in engine.h). It
         * touches only request state and host grammar automata; Sampler::run issues the uploads
         * after the gate opens.
         *
         * Cancellations are collected, not applied: the rank threads read scheduler state through
         * batch_for() meanwhile. They are applied after the join, before collect_step. */
        auto stage_sampler = [&]() -> int {
        if (!so.reqs.empty() && !embedding_) {
            /* Per-request sampler state is built on first sight: the grammar (compiled at
             * admission) is positioned and DRY sequence breakers are resolved against the
             * vocabulary. Without this, `grammar` and `dry_sequence_breakers` would silently do
             * nothing. Every rank does it, since each masks its own vocabulary shard.
             *
             * A failure (e.g. a left-recursive grammar) cancels the request, not the engine. The
             * server compiles at admission, so this should be unreachable. */
            for (Request* rq : so.reqs) {
                if (!rq) continue;
                bool failed = false;
                for (auto& rk : ranks_) {
                    /* PPC-1: followers keep no requests; rank 0 stages for them. */
                    if (seam_follower(rk->index)) continue;
                    if (rk->sampler.has_request(rq->id)) continue;
                    std::string err;
                    if (rk->sampler.begin_request(rq->id, rq->sp, &err, &rq->prompt) < 0) {
                        RAD_ERR("sampler: request %llu could not be started: %s; cancelling it",
                                (unsigned long long)rq->id, err.c_str());
                        failed = true;
                        break;
                    }
                }
                if (failed) {
                    for (auto& rk : ranks_) rk->sampler.end_request(rq->id);
                    cancel.push_back(rq->id);
                    continue;
                }
                rq->speculation_fixed = ranks_[0]->sampler.speculation_fixed(rq->id);
            }
            if (t_on) phase_mark(PH_BEGIN);
            for (auto& rk : ranks_) {
                if (seam_follower(rk->index)) continue;   /* PPC-1: write_packet, below */
                const int s = rk->sampler.build_step(so.reqs, b->step);
                if (s < 0) { RAD_ERR("sampler build_step: %s", rad_strerror(s)); return s; }
                /* A request the sampler could not serve is cancelled; the step goes on. */
                for (uint64_t id : rk->sampler.take_failed()) cancel.push_back(id);
            }
            if (t_on) phase_mark(PH_BUILD);
        }
        return RAD_OK;
        };

        /* Preserve cancellations from issue_ahead (disk restores) and stage_scored_rows
         * (pinned allocation failures) until the rank threads have joined below. */
        int bst = RAD_OK;

        /* RADIANCE_LOG_STEPS: one line per step with its phase, whether it was issued ahead (its
         * plan made by step_next and its pass released before the loop reached it), and each
         * sequence's slot, query length, context and the checkpoint it restores from. Off by
         * default (one line per decode step). */
        static const bool log_steps = std::getenv("RADIANCE_LOG_STEPS") != nullptr;
        if (log_steps) {
            std::string s = fmt("step %d %s n_seq=%lld n_tok=%lld", b->step,
                                b->phase == RAD_PHASE_PREFILL ? "prefill" :
                                b->phase == RAD_PHASE_DECODE  ? "decode"  : "MIXED",
                                (long long)b->n_seq, (long long)b->n_tok);
            if (issued) s += " ahead";
            /* A chunk group's sub-step (S-02): which layers of the trunk this pass runs. */
            if (plan.slice_m > 0)
                s += fmt(" layers=%d-%d slice=%d/%d", (int)plan.layer_lo, (int)plan.layer_hi,
                         (int)plan.slice_j + 1, (int)plan.slice_m);
            for (int i = 0; i < b->n_seq && i < 8; ++i) {
                s += fmt("  [%d] slot=%d q=%d ctx=%d", i, plan.e[(size_t)i].slot,
                         plan.e[(size_t)i].n_tokens, plan.e[(size_t)i].ctx_len);
                if (plan.e[(size_t)i].ckpt_restore >= 0)
                    s += fmt(" ck=%d", (int)plan.e[(size_t)i].ckpt_restore);
            }
            RAD_INFO("%s", s.c_str());
        }

        /* Restore the recurrent half of a prefix hit before the step that reads it. A step planned
         * here restores here, before its release; a step issued ahead restored when it was issued
         * (issue_ahead), since this point comes after the pass it released. */
        if (!issued) {
            const int rs = restore_hits(plan, cancel);
            if (rs < 0) return fail_loop(rs);
        }

        /* Host time before the release, with the device idle; time between the two arrivals is
         * the ranks enqueueing. The split separates host-bound from device-bound steps. */
        if (t_on) phase_mark(PH_PRE);

        /* Acquire the per-card step gate before launching GPU work: exclusive for TP>=2 (so two
         * TP>=2 engines never enter cross-GPU spin-wait all-reduce kernels simultaneously), shared
         * for TP=1 (so concurrent single-card models run in parallel while still pausing cleanly
         * for TpCardPause around KFD page-table remaps and teardown). When uncontended, tp_lock
         * stays held across pipelined `ahead` steps with zero per-step lock overhead. */
        if (!tp_cards.empty() && !tp_lock) {
            tp_lock.emplace(tp_cards, true);
            step_watch.progress();
        }
        const bool tp_shared = tp_gate_contended(tp_cards);

        gpu_work_pending = true;
        if (!issued) {
            /* Reset the gate while every rank is parked, so none sees a stale ready flag. */
            {
                std::lock_guard<std::mutex> lk(build_mu_);
                build_ready_  = false;
                build_status_ = RAD_OK;
                fwd_done_     = 0;
            }
            if (const int ps = prepare_release(b); ps < 0) return fail_loop(ps);
            if (seam_) {
                /* An embedding program has no sampler to issue behind its pass, so its record asks
                 * for the pass alone and no packet follows. Every rank ends with the same rows, and
                 * rank 0 reads its own (collect_pooled_issue). */
                if (const int ws = seam_write(embedding_ ? ppc::kCmdModel : ppc::kCmdAll, b); ws < 0)
                    return fail_loop(ws);
            }
            issue_what_.store(embedding_ ? kIssueModel : kIssueAll, std::memory_order_release);
            step_batch_.store(b, std::memory_order_release);
            barrier_->arrive_and_wait();      /* release the ranks */
            {
                /* Stage the sampler while the ranks enqueue and the device runs the pass. */
                bst = stage_sampler();
                if (seam_ && !embedding_) {
                    const int ps = seam_packets(b, bst);
                    if (ps < 0 && bst >= 0) bst = ps;
                }
                {
                    std::lock_guard<std::mutex> lk(build_mu_);
                    build_ready_  = true;
                    build_status_ = bst;
                }
                build_cv_.notify_all();
            }
            barrier_->arrive_and_wait();      /* wait for them */
        } else {
            /* The forward pass was issued ahead and the previous step has now committed, so the
             * sampler is staged from the correct state and its chain queued behind the running
             * pass. */
            bst = stage_sampler();
            if (seam_) {
                /* Across processes a follower reads its ring in order: the SAMPLER record, then
                 * the packet its sampler loads (Engine::follow). */
                if (ppc_)
                    if (const int ws = seam_write(ppc::kCmdSampler, b); ws < 0) return fail_loop(ws);
                const int ps = seam_packets(b, bst);
                if (ps < 0 && bst >= 0) bst = ps;
                if (!ppc_)
                    if (const int ws = seam_write(ppc::kCmdSampler, b); ws < 0) return fail_loop(ws);
            }
            {
                std::lock_guard<std::mutex> lk(build_mu_);
                build_ready_  = true;
                build_status_ = bst;
                fwd_done_     = 0;
            }
            issue_what_.store(kIssueSampler, std::memory_order_release);
            step_batch_.store(b, std::memory_order_release);
            barrier_->arrive_and_wait();
            barrier_->arrive_and_wait();
        }
        if (t_on) phase_mark(PH_RANKS);

        /* Deferred out of the staging, where the rank threads were reading the scheduler. */
        for (uint64_t id : cancel) sched_.cancel(id);
        cancel.clear();

        /* A staging failure is known only after the ranks were released; the gate passed it to
         * them, so they skipped the sampler and reached the join. */
        if (bst < 0) return fail_loop(bst);

        int st = step_status_.load(std::memory_order_acquire);
        if (st < 0) {
            /* A device fault is not recoverable in-process (spec §17). */
            RAD_ERR("step %d failed: %s -- the engine cannot continue", b->step, rad_strerror(st));
            return fail_loop(st);
        }
        /* PPC-1 (ppc4-engine): a follower's error (STATUS) or the job's abort, before this step
         * is committed. */
        if (ppc_) {
            if (const int fe = ppc_leader_check(); fe < 0) return fail_loop(fe);
        }

        /* Snapshot after the step that produced the state (save_checkpoints). Where a block
         * drafter's window rides in the snapshot, its context pass must store the step's rows
         * first, so the card's driver saves right behind that pass instead. */
        if (!(block_drafting() && drafter_snap_) || pipe_role() == 1) {  // PP2XTP2: hugypufy
            const int ss = save_checkpoints();
            if (ss < 0) return fail_loop(ss);
        }

        if (t_on) phase_mark(PH_SAVE);
        /* Queue the drafter's passes behind the step before waiting: the card computes acceptance
         * itself and every pass reads it there (sched/advance.h), so one wait covers the whole
         * step. */
        /* The pipeline prototype's first stage drafts nothing (Engine::pipe_draft_step): it takes
         * the last stage's drafts over the token relay. */
        if (pipe_role() != 1)  // PP2XTP2: hugypufy
            st = block_drafting() ? issue_block_drafter(b->step, so)
                                  : issue_serial_drafter(b->step, so);
        if (st < 0) return fail_loop(st);
        /* PPC-1: the followers' share of the saves and the acceptance above, on their own
         * streams, before anything else is enqueued on them. */
        if (seam_) {
            st = seam_post();
            if (st < 0) return fail_loop(st);
        }
        /* Behind the step's last resolve and before its end event, so collect_step's wait covers it.
         * Non-final prefill chunks (so.n_rows == 0) do not wait or call stream_probe_take(), so
         * leave the sticky overflow latch untouched on the card until a synced step reads and
         * clears it, and remember any past-ring group observed on skipped chunks. */
        if (so.n_rows > 0) {
            st = stream_probe_issue(b);
            if (st < 0) return fail_loop(st);
        } else if (b && b->kv && !ranks_.empty()) {
            for (int i = 0; i < b->n_kv_groups; ++i) {
                const int32_t g = (int32_t)b->kv[i].group;
                if (b->kv[i].stream && g >= 0 && g < 32 &&
                    ranks_[0]->kv.stream_past_ring(g, b->step & 1))
                    stream_pending_past_ring_ |= (1u << g);
            }
        }
        st = tgate_pid_probe_issue(b, so);
        if (st < 0) return fail_loop(st);
        /* For a non-final prefill chunk (no sampled row, so collect_step will not wait on
         * step_end_), arm a local event on rank 0's stream so Scheduler::step_finished can credit
         * its tokens when the GPU finishes the chunk rather than at enqueue time. */
        RadEvent step_tps_ev = nullptr;
        if (!embedding_ && so.n_rows <= 0) {
            reclaim_tps_events();
            if (prefill_ev_free_n_ == 0) {
                sched_.poll_tps_pending();
                reclaim_tps_events();
            }
            if (prefill_ev_free_n_ > 0)
                step_tps_ev = prefill_ev_free_[--prefill_ev_free_n_];
        }
        st = mark_step_end(b, so);
        if (st < 0) return fail_loop(st);
        if (step_tps_ev) {
            st = rad_event_record(step_tps_ev, ranks_[0]->ctx.stream());
            if (st < 0) return fail_loop(st);
        }
        if (b->step == test_fault_step_ && !test_fault_late_) test_fault_latched_ = true;
        /* Then the next step's forward pass, before this step is read back. Its rows continue from
         * the card's acceptance and verify the new drafts; its sampler waits for this step's
         * commit. The card runs straight on while the host waits, commits and stages.
         *
         * D-09: when adaptive-depth block drafting would block inside block_depth_decide() waiting
         * for the drafter's walk laws (depth_ev_[0]) and the step's tokens are already copied
         * ahead of the drafter passes (so.early), defer the decision until after collect_step()
         * and sched_.commit(): collect_step() waits only on tok_end_ and streams the accepted
         * tokens to clients ~4-6 ms earlier while the card runs the drafter passes, and
         * finish_block_drafter() runs block_depth_decide() once step_end_ lands. */
        bool defer_ahead = false;
        /* Brilliance: opt-in (BRILLIANCE_D09=1) until measured here -- it trades this step's
         * pipelined issue for the earlier stream, and Windows' launch path prices that trade
         * differently from Linux. Ported from RadianceHy4Flash (Code000, Apache-2.0). */
        static const bool d09_on = [] {
            const char* e = std::getenv("BRILLIANCE_D09");
            return e && e[0] == '1';
        }();
        if (d09_on && pipelining_ && !embedding_ && so.early && block_depth_pending_ &&
            block_rows_ > 0 && block_steps_ > 0 &&
            !flex_pending_.load(std::memory_order_acquire) &&
            !quiet_pending_.load(std::memory_order_acquire)) {
            bool any_law = false;
            for (int i = 0; i < block_rows_; ++i)
                any_law |= draft_depth_reads_law(couple_draw_stage_[(size_t)i].mode);
            if (any_law) {
                const int q = rad_event_query(depth_ev_[0]);
                if (q < 0) return fail_loop(q);
                defer_ahead = (q == 0);
            }
        }
        if (!defer_ahead && !tp_shared) {
            st = issue_ahead(&ahead, cancel);  // PP2XTP2: hugypufy
            if (st < 0) return fail_loop(st);
        }
        if (b && pipe_role() > 0) pipe_mark("issued", b->step);   /* the trunk pass released to the ranks; the split: the other group's next step behind it */
        /* The last stage's record of this step (core/pipe_tokens.h): taken before anything commits
         * or streams a token. */
        auto take_record = [&]() -> int {
            /* Only a step that made a logit row: a prompt chunk has its entry in the plan and no
             * row, and a stage that waited there for the other's chunk would not run ahead of its
             * own card (tried on 2026-12-06: prefill fell from 25.0k to 23.8k tok/s a prompt). */
            if (so.n_rows <= 0 || plan.e.empty() || pipe_role() != 1) return RAD_OK;
            /* The record holds the step's entries: the committed token, the drafts accepted, the
             * drafts proposed (Engine::pipe_draft_step, behind the commit). The last stage gives
             * the record behind its own drafter's passes, which is why this wait is not shorter
             * than they are. */
            const int64_t n = (int64_t)plan.e.size();
            pipe_in_.assign((size_t)n, PipeTokens::Out{});
            const int rs = pipe_tok_->get(n, pipe_in_.data());
            if (rs >= 0)
                for (int64_t i = 0; i < n; ++i) {
                    if (so.first_row[(size_t)i] < 0) continue;
                    so.token[(size_t)i]    = pipe_in_[(size_t)i].tok;
                    so.accepted[(size_t)i] = pipe_in_[(size_t)i].acc;
                    so.eos[(size_t)i]      = vocab_ && vocab_->is_eog(so.token[(size_t)i]) ? 1 : 0;
                }
            if (rs < 0) RAD_ERR("step %d: the pipeline's token relay: %s", b->step, pipe_tok_->why);
            return rs;
        };
        /* The batch split: the other group's next step is in flight (Engine::issue_sibling) and
         * the rank threads are in its run_step. What needs nothing of theirs -- this step's own
         * readback, which finished on the card before that step began, and the last stage's
         * record of this step -- is taken before their join, so the join falls inside rank 0's
         * hand-off spin rather than the other way round (Engine::join_sibling). The CPU tail's
         * poll and all that touches the scheduler or a rank's Ctx wait for the join, as ever. */
        const bool sib = split_ && ahead != nullptr;
        if (sib) {
            st = embedding_ ? collect_pooled(b, so) : collect_step(b, so);
            if (st < 0) return fail_loop(st);
            if (b && pipe_role() > 0) pipe_mark("collected", b->step);
            st = take_record();
            if (st < 0) return fail_loop(st);
            st = join_sibling(ahead);
            if (st < 0) return fail_loop(st);
            if (b && pipe_role() > 0) pipe_mark("joined", b->step);   /* the other group's step is enqueued on every rank */
        }
        /* Without the split, as before the port: the readback's status is checked after the CPU
         * tail's poll, below. */
        if (!sib) st = embedding_ ? collect_pooled(b, so) : collect_step(b, so);
        if (tp_lock && !ahead && !so.early &&
            (tp_cards.size() > 1 || tp_gate_contended(tp_cards))) {
            const int drc = drain_streams();
            if (drc < 0)
                fatal("step loop: refusing to release TP gate after a failed device drain (%s)",
                      rad_strerror(drc));
            tp_lock.reset();
            gpu_work_pending = false;
        }
        /* The CPU tail (core/runtime/cputail.h): merges that ran past their limit and the
         * switch-off, logged. Where the card recomputed the rows the output is correct; where it
         * cannot, nobody computed them. */
        bool rows_lost = false;
        for (auto& rk : ranks_) rows_lost = rk->ctx.ct_poll() || rows_lost;
        if (b && pipe_role() > 0 && !sib) pipe_mark("collected", b->step);   /* PP2XTP2 (hugypufy): this stage's own card is done with the step */
        if (t_on) phase_mark(PH_COLLECT);
        if (st < 0) return fail_loop(st);
        if (b->step == test_fault_step_ && test_fault_late_) test_fault_latched_ = true;
        if (rows_lost) {
            /* The step's tokens, or those of the step issued behind it, were computed without those
             * rows, and so was K and V: every running request fails before the commit below could
             * send or cache any of it. A run that scores or calibrates has no client to tell. */
            if (cfg_.kld() || cfg_.calib() || cfg_.diagnose_mode() || cfg_.autodiagnose_mode())
                return fail_loop(RAD_E_DEVICE);
            const int n = sched_.fail_running(
                RAD_E_DEVICE, "the CPU tail answered too late and the card cannot recompute this "
                              "model's experts, so the answer would be wrong; send the request again "
                              "(RADIANCE_CPU_TAIL_RESCUE_MS is the limit)");
            RAD_ERR("step %d: %d running request(s) failed and the prefix cache dropped: the CPU "
                    "tail lost rows; the engine keeps serving", b->step, n);
        }
        /* The step's sampler chain, verify op included, has returned: one line at the first
         * coupled verify that actually completed. */
        couple_verify_evidence(b->step);
        if (cfg_.kld()) {
            st = score_rows(b, so);
            if (st < 0) return fail_loop(st);
        }

        /* Buffer probe after the trunk step; drafters dump after their own passes. */
        dump_buffers(ranks_[0]->ctx, b->step);

        /* Optional CAST route trace (RADIANCE_CAST_TRACE=1): read back latched routes and scores. */
        if (cvec_.is_cast() && !cvec_views_.empty() && cvec_views_[0].cast_seq_route &&
            cvec_views_[0].cast_route_trace) {
            auto routed = cvec_take_cast_route_slots(&cvec_cast_, b->step);
            if (!routed.empty()) {
                const int64_t ms = cvec_views_[0].cast_max_slots;
                std::vector<int32_t> h_routes((size_t)ms, -99);
                std::vector<float> h_trace((size_t)(ms * 6), 0.0f);
                const RadStream st0 = ranks_[0]->ctx.stream();
                if (rad_memcpy_async(h_trace.data(), cvec_views_[0].cast_route_trace,
                                     ms * 6 * 4, st0) >= 0 &&
                    rad_memcpy_async(h_routes.data(), cvec_views_[0].cast_seq_route,
                                     ms * 4, st0) >= 0 &&
                    rad_stream_sync(st0) >= 0) {
                    for (int32_t sl : routed) {
                        const int32_t rt = (sl >= 0 && sl < ms) ? h_routes[(size_t)sl] : -99;
                        const char* rname = (rt >= 0 && (size_t)rt < cvec_.cast_route_names.size())
                                                ? cvec_.cast_route_names[(size_t)rt].c_str()
                                                : (rt == -1 ? "abstained" : "?");
                        if (sl >= 0 && sl < ms) {
                            const float* tr = &h_trace[(size_t)sl * 6];
                            RAD_INFO("cast: latched slot=%d route=%d (%s) step=%d "
                                     "top1=%.4f top2=%.4f margin=%.4f ood_dist=%.4f abstained=%d",
                                     (int)sl, (int)rt, rname, b->step, tr[1], tr[2], tr[3], tr[4],
                                     (int)tr[5]);
                        }
                    }
                }
            }
        }

        for (auto& rk : ranks_) profile_tick(*rk, b->step);

        /* One line per step at -vv, the only log view of the loop itself. */
        RAD_TRACE("step %d: %lld tok / %lld seq, %lld logit row(s) -> tokens %s", b->step,
                  (long long)b->n_tok, (long long)b->n_seq, (long long)b->n_out,
                  so.token.empty() ? "(none)" : fmt("%d%s", so.token[0],
                                                    so.token.size() > 1 ? " ..." : "").c_str());
        /* And the input ids (first 32): wrong ids look like a wrong forward pass from the logits
         * alone. */
        if ((int)log_level() >= (int)Log::Trace && b->n_tok > 0 && b->token_ids) {
            std::string ids;
            const int64_t n = std::min<int64_t>(b->n_tok, 32);
            std::vector<int32_t> host((size_t)n);
            if (rad_memcpy_async(host.data(), b->token_ids, n * 4, ranks_[0]->ctx.stream()) >= 0 &&
                rad_stream_sync(ranks_[0]->ctx.stream()) >= 0) {
                for (int64_t i = 0; i < n; ++i) ids += fmt("%s%d", i ? " " : "", host[(size_t)i]);
                RAD_TRACE("step %d in: [%s%s]", b->step, ids.c_str(),
                          b->n_tok > n ? " ..." : "");
            }
        }

        /* The pipeline-parallel prototype (core/pipe_tokens.h): the last stage's tokens are the
         * model's, the first stage's are its own layers'. The last stage gives each step's here,
         * as soon as they are read back; the first takes them in place of its own, before anything
         * commits or streams one. (Taken before the join when a split sibling is in flight.) */
        if (!sib) {  // PP2XTP2: hugypufy
            st = take_record();
            if (st < 0) return fail_loop(st);
        }

        if (b && pipe_role() > 0) pipe_mark("got", b->step);   /* the first stage: the last stage's record is in */
        Scheduler::StepResult res{};
        res.n_seq      = (int)plan.e.size();
        res.n_accepted = so.accepted.data();
        res.token      = so.token.data();
        res.eos        = so.eos.data();
        if (!so.lp.empty()) {
            res.lp        = so.lp.data();
            res.first_row = so.first_row.data();
        }
        res.path = so.path.empty() ? nullptr : so.path.data();
        /* Snapshot the fields tgate_pid_probe_take reads from plan.e[].req before commit():
         * commit may finish/cancel and release Requests, and the probe runs after it. */
        tgate_pid_rows_.clear();
        tgate_pid_rows_.reserve(plan.e.size());
        for (const StepEntry& e : plan.e) {
            TgatePidRow row{};
            row.slot = e.card >= 0 ? e.card : (e.slot >= 0 ? e.slot : -1);
            row.id = e.req ? e.req->id : 0;
            row.use_control_vector = e.req && e.req->sp.use_control_vector;
            row.is_prefill = e.is_prefill;
            tgate_pid_rows_.push_back(row);
        }
        st = sched_.commit(res);
        if (t_on) phase_mark(PH_COMMIT);
        if (b && pipe_role() > 0) pipe_mark("committed", b->step);  // PP2XTP2: hugypufy
        if (st < 0) { RAD_ERR("commit: %s", rad_strerror(st)); return fail_loop(st); }
        /* With the ids read ahead of the drafter's passes, the commit streamed the tokens while
         * the card ran them. Wait for the passes now, before reading stream_ctl_p_ (copied behind
         * tok_end_ by stream_probe_issue), before the slots below are read, and before anything
         * reuses what the commit released. */
        bool draft_rows_lost = false;
        if (so.early) {
            st = rad_event_sync(step_end_);
            if (st < 0) { RAD_ERR("step %d: waiting for its draft passes: %s", b->step,
                                  rad_strerror(st)); return fail_loop(st); }
            so.early = false;
            for (auto& rk : ranks_) draft_rows_lost = rk->ctx.ct_poll() || draft_rows_lost;
            if (tp_lock && !ahead &&
                (tp_cards.size() > 1 || tp_gate_contended(tp_cards))) {
                const int drc = drain_streams();
                if (drc < 0)
                    fatal("step loop: refusing to release TP gate after a failed device drain (%s)",
                          rad_strerror(drc));
                tp_lock.reset();
                gpu_work_pending = false;
            }
            if (draft_rows_lost) {
                if (cfg_.kld() || cfg_.calib() || cfg_.diagnose_mode() || cfg_.autodiagnose_mode())
                    return fail_loop(RAD_E_DEVICE);
                const int n = sched_.fail_running(
                    RAD_E_DEVICE, "the CPU tail answered too late during draft passes and the card "
                                  "cannot recompute this model's experts; send the request again "
                                  "(RADIANCE_CPU_TAIL_RESCUE_MS is the limit)");
                RAD_ERR("step %d: %d running request(s) failed and the prefix cache dropped: the "
                        "CPU tail lost rows in draft passes; the engine keeps serving", b->step, n);
            }
        }
        /* Advance LoRA slot cooling epoch only once this step actually synced on the GPU. */
        if (embedding_ || so.n_rows > 0) {
            lora_epoch_.fetch_add(1, std::memory_order_acq_rel);
            if (!ahead) gpu_work_pending = false;
        }
        /* The step has drained, so its counters are readable. A chunk that produced no row did not
         * wait, so its copy is read on a later step; a finished prompt or request always produced
         * a row. */
        if (so.n_rows > 0) {
            st = stream_probe_take(b, res.n_prefill_done > 0, res.n_finished > 0);
            if (st < 0) return fail_loop(st);
        }
        tgate_pid_probe_take(plan, so);
        /* Every scatter out of a parcel an admission took in ran ahead of this step, so once a
         * step has actually waited on the device (so.n_rows > 0 or embedding_) those host slots
         * are no longer read. A chunk that produced no row did not wait; keep holding until a
         * later step drains or the idle loop drains the transfer streams. */
        if (so.n_rows > 0 || embedding_) import_hold_.clear();

        /* The drafter for the next step already ran on the card; what remains is to check its
         * acceptance against the host's and publish its proposals. Each driver returns
         * immediately for a kind that is not its own. */
        if (!draft_rows_lost && pipe_role() != 1)  // PP2XTP2: hugypufy
            st = block_drafting() ? finish_block_drafter(so) : finish_serial_drafter(so);
        if (st < 0) return fail_loop(st);
        if (!draft_rows_lost && so.n_rows > 0) {
            const int pd = pipe_draft_step(so);
            if (pd < 0) return fail_loop(pd);
        }
        if (b && pipe_role() > 0) pipe_mark("drafted", b->step);   /* the last stage: proposals given; the first: taken */
        /* The batch split: the step planned behind this one is in flight and restores from
         * snapshots the cache handed it, or saves into slots it reserved; the prefix cache's step
         * begins for all it held before (Scheduler::step_boundary). */
        if (ahead) sched_.step_boundary();
        /* --draft-depth-load: the step's time and tokens, for the rule's rate and prices. */
        if (depth_load_on_ || depth_log_) depth_step_note(b, so);
        /* The step ends here, after its draft rounds, so step timing includes them
         * (Scheduler::step_finished). Non-final prefill chunks that did not sync with the device
         * pass their completion event so prefill_tps credits them on real GPU completion. */
        const bool step_synced = embedding_ || so.n_rows > 0 || !gpu_work_pending;
        if (step_synced) {
            if (step_tps_ev) prefill_ev_free_[prefill_ev_free_n_++] = step_tps_ev;
            sched_.step_finished();
        } else {
            sched_.step_finished(step_tps_ev, /*synced=*/false);
        }
        reclaim_tps_events();
        tier_tick();
        loan_tick(/*idle=*/false);
        if (xflex_cap_ > 0 && broker_ && !ahead) {
            if (tp_lock) {
                if (gpu_work_pending) {
                    const int drc = drain_streams();
                    if (drc < 0)
                        fatal("step loop: refusing to release card gate after a failed device drain (%s)",
                              rad_strerror(drc));
                    gpu_work_pending = false;
                    sched_.flush_tps_pending();
                    reclaim_tps_events();
                }
                tp_lock.reset();
            }
            xflex_tick(/*busy=*/true, tp_cards);
        }
        const uint64_t now = rad_mono_ns();
        arena_tick(now);
        expire_tick(now);
        drain_completed();
        sched_.publish(/*idle=*/false);

        /* One line every 128 steps; the phases sum to the step. `ranks` is the enqueue; device time
         * shows up in `collect`, the step's only host synchronisation. */
        if (t_on) {
            phase_mark(PH_DRAFT);
            if (++phase_n_ == 128) {
                double tot = 0;
                for (int i = 0; i < PH_N; ++i) tot += phase_us_[i];
                RAD_DEBUG("step %s: %.2f ms = plan %.2f begin %.2f build %.2f pre %.2f "
                          "ranks %.2f save %.2f collect %.2f commit %.2f draft %.2f (mean/128)",
                          b->phase == RAD_PHASE_DECODE ? "decode" : "other", tot / 128000.0,
                          phase_us_[PH_PLAN] / 128000.0,  phase_us_[PH_BEGIN] / 128000.0,
                          phase_us_[PH_BUILD] / 128000.0, phase_us_[PH_PRE] / 128000.0,
                          phase_us_[PH_RANKS] / 128000.0, phase_us_[PH_SAVE] / 128000.0,
                          phase_us_[PH_COLLECT] / 128000.0, phase_us_[PH_COMMIT] / 128000.0,
                          phase_us_[PH_DRAFT] / 128000.0);
                for (int i = 0; i < PH_N; ++i) phase_us_[i] = 0;
                phase_n_ = 0;
            }
        }
    }
    /* Brilliance: a stop (Ctrl-Break's drain): the other stage's waits end as "stopping". */
    if (pipe_link_) pipe_link_->set_state(pipe::kStateLeaving);  // PP2XTP2: Brilliance
    return RAD_OK;
}

/* Issue the copy of the sampled ids into pinned memory behind the sampler, without waiting.
 * Issued by a drafter before its passes (a head sampling through the sampler's buffer overwrites
 * the ids), otherwise just before the wait.
 *
 * With `fence` (a drafter queueing its passes behind the step) the copy records tok_end_, so
 * collect_step waits for the ids alone (StepOut::early). Not at -vv, whose logits row is a
 * pageable copy read in collect_step. */
int Engine::collect_issue(StepOut& so, bool fence) {
    so.rb = nullptr;
    so.lg.clear();
    so.early = false;
    if (so.n_rows <= 0) return RAD_OK;
    Rank& r0 = *ranks_[0];
    void* src = r0.ctx.buf_ptr(r0.tok_buf);
    if (!src) {
        RAD_ERR("the sampler's token buffer has no address -- it was declared but never planned");
        return RAD_E_STATE;
    }
    so.rb = readback_.reserve(so.n_rows);
    if (!so.rb) return RAD_E_NOMEM;
    RAD_TRY(rad_memcpy_async(so.rb, src, (int64_t)so.n_rows * 4, r0.ctx.stream()));

    /* The first logits row at -vv, the only direct view of the forward pass's output (rad-kbench
     * checks single ops, not whole layers). Clamp to rank 0's local vocab shard so TP>=2 never
     * reads past logits_buf. */
    int64_t nv = r0.sampler.config().n_vocab_local;
    if (r0.program.logits_buf < r0.program.buffers.size()) {
        const RadBufDecl& ld = r0.program.buffers[r0.program.logits_buf].decl;
        if (ld.rank >= 2 && ld.shape[1] > 0 && (nv <= 0 || nv > ld.shape[1]))
            nv = ld.shape[1];
    }
    if (nv <= 0) nv = meta_.n_vocab;
    if ((int)log_level() >= (int)Log::Trace && nv > 0) {
        void* lp = r0.ctx.buf_ptr(r0.program.logits_buf);
        if (lp) {
            so.lg.resize((size_t)nv);
            RAD_TRY(rad_memcpy_async(so.lg.data(), lp, nv * 4, r0.ctx.stream()));
        }
        return RAD_OK;
    }
    if (fence && early_ids_) {
        RAD_TRY(rad_event_record(tok_end_, r0.ctx.stream()));
        so.early = true;
    }
    return RAD_OK;
}

/* ================================================================== KV streaming's counters
 *
 * Each streamed group's device control block holds the resolve's cumulative counters, the largest
 * union, misses and claims of one launch, and the overflow latch (libref/ref_kvstream.cpp, "The
 * control block"). They show at run time whether the ring's depth holds; a launch that overflowed
 * is failed, not served (docs/KV-STREAMING.md §3.4).
 *
 * The step path never waits on the card: the 64-byte copy per group is enqueued on rank 0's compute
 * stream behind the step's last resolve and before its end event, and the commit that already
 * waits for that event reads it. One rank's counters stand for all, since every rank resolves the
 * same block ids through identically built maps. The counters are cumulative, so the metrics are
 * charged the deltas. */
int Engine::stream_probe_issue(const RadBatch* b) {
    if (!b || b->n_kv_groups <= 0 || ranks_.empty()) return RAD_OK;
    const size_t n = (size_t)b->n_kv_groups;
    if (stream_ctl_n_ < n) {
        if (stream_ctl_p_) rad_dev_free(stream_ctl_p_, RAD_MEM_HOST_PINNED);
        stream_ctl_p_ = static_cast<int32_t*>(
            rad_dev_alloc((int64_t)n * 16 * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED));
        stream_ctl_n_ = stream_ctl_p_ ? n : 0;
        if (!stream_ctl_p_) {
            RAD_ERR("kv streaming: no pinned host memory for the resolve's counters");
            return RAD_E_NOMEM;
        }
        /* Zeroed, so a group whose first copy has not landed reads as no calls yet. */
        std::memset(stream_ctl_p_, 0, n * 16 * sizeof(int32_t));
    }
    RadStream st = ranks_[0]->ctx.stream();
    for (size_t i = 0; i < n; ++i) {
        const RadKVStream* sv = b->kv[i].stream;
        if (!sv || !sv->ctl) continue;
        if (rad_memcpy_async(stream_ctl_p_ + i * 16, sv->ctl, 16 * 4, st) < 0) {
            RAD_ERR("kv streaming: the resolve's counters could not be copied to the host: %s",
                    rad_dev_last_error());
            return RAD_E_STATE;
        }
        /* The copy above already captured this step's overflow latch. Clear it right behind the
         * copy, before issue_ahead() can enqueue the next resolve on the same stream; clearing it
         * later in stream_probe_take() would erase an ahead step's overflow before its copy. */
        if (rad_memset_async(sv->ctl + 3, 0, 4, st) < 0) {
            RAD_ERR("kv streaming: could not clear the overflow latch: %s", rad_dev_last_error());
            return RAD_E_STATE;
        }
    }
    return RAD_OK;
}

/* Read what stream_probe_issue() enqueued, charge the metrics and, at a prompt's or request's
 * end, log the group's line. A newly latched overflow fails every request prefilling in the step
 * just committed and clears the latch on the card, so the next request is measured on its own;
 * the map stays consistent, because the resolve reverts a claim it could not place. */
int Engine::stream_probe_take(const RadBatch* b, bool prefill_done, bool request_end) {
    if (!b || !stream_ctl_p_ || b->n_kv_groups <= 0) return RAD_OK;
    const size_t n = (size_t)b->n_kv_groups;
    if (stream_prev_.size() < n) stream_prev_.assign(n, StreamRead{});
    bool       overflowed = false;
    std::string overflow_why;
    for (size_t i = 0; i < n; ++i) {
        const RadKVStream* sv = b->kv[i].stream;
        if (!sv) continue;
        const int32_t* c = stream_ctl_p_ + i * 16;
        /* The counters are three u64s from ctl[4], hence the 8-byte alignment. */
        const uint64_t* ctr = (const uint64_t*)(c + 4);
        StreamRead r;
        r.group       = (int32_t)b->kv[i].group;
        r.misses      = (int64_t)ctr[0];
        r.lookups     = (int64_t)ctr[1];
        r.resolves    = (int64_t)ctr[2];
        r.overflow    = c[3] != 0;
        r.max_union   = c[10];
        r.max_misses  = c[11];
        r.max_claims  = c[12];
        r.slots       = sv->slots;
        r.block_bytes = sv->block_bytes;
        const StreamRead& p = stream_prev_[i];
        const int64_t dm = r.misses - p.misses;
        ranks_[0]->kv.note_stream_traffic(dm, dm * r.block_bytes);
        const bool pending_pr =
            r.group >= 0 && r.group < 32 && ((stream_pending_past_ring_ >> r.group) & 1u) != 0;
        if (r.group >= 0 && r.group < 32) stream_pending_past_ring_ &= ~(1u << r.group);
        if (dm > 0 && (ranks_[0]->kv.stream_past_ring(r.group, b->step & 1) || pending_pr))
            ranks_[0]->kv.break_stream_identity(r.group);
        if (request_end || prefill_done) stream_report(request_end ? "request end" : "prefill complete", r, p);
        if (r.overflow && !p.overflow && !overflowed) {
            overflowed = true;
            const KVGroupPlan* gp = ranks_[0]->kv.plan(r.group);
            const int64_t bs = gp && gp->block_size > 0 ? gp->block_size : 1;
            /* The largest union since bring-up, which for the failing request is the launch that
             * overflowed. */
            overflow_why = fmt(
                "kv streaming overflow: group '%s' ring holds %lld blocks (%lld tokens) and one "
                "resolve launch selected %lld distinct blocks, %lld of them not resident, so the "
                "request is failed; raise --kv-resident above %lld tokens",
                gp ? gp->name.c_str() : "?", (long long)r.slots, (long long)(r.slots * bs),
                (long long)r.max_union, (long long)r.max_misses,
                (long long)(r.max_union * bs));
            RAD_ERR("%s", overflow_why.c_str());
        }
        stream_prev_[i] = r;
    }
    if (overflowed) {
        (void)sched_.fail_prefilling(overflow_why.c_str());
        for (size_t i = 0; i < n; ++i) {
            const RadKVStream* sv = b->kv[i].stream;
            if (sv && sv->ctl) {
                /* The card latch was already cleared in stream_probe_issue() behind this step's
                 * copy; clear the host edge detector with it so a later overflow is reported. */
                stream_prev_[i].overflow = false;
            }
        }
    }
    return RAD_OK;
}

/* One line per group: the cumulative counters, the misses since the previous report and the three
 * largest-launch figures a ring and a claim list are sized from. A launch claims at most
 * `max_seqs * sel_pitch` blocks; a larger `largest launch claims` means that derivation is wrong. */
void Engine::stream_report(const char* when, const StreamRead& r, const StreamRead& prev) {
    const KVGroupPlan* gp = ranks_.empty() ? nullptr : ranks_[0]->kv.plan(r.group);
    RAD_INFO("kv streaming: group '%s' %s: %lld resolves, %lld lookups, %lld misses (+%lld this "
             "interval); ring %lld blocks, largest launch union %lld distinct blocks, largest "
             "launch misses %lld, largest launch claims %lld, overflow %s",
             gp ? gp->name.c_str() : "?", when, (long long)r.resolves, (long long)r.lookups,
             (long long)r.misses, (long long)(r.misses - prev.misses), (long long)r.slots,
             (long long)r.max_union, (long long)r.max_misses, (long long)r.max_claims,
             r.overflow ? "LATCHED" : "no");
}

void Engine::reclaim_tps_events() {
    const int room = Scheduler::kTpsPendingCap - prefill_ev_free_n_;
    if (room <= 0) return;
    const int n = sched_.take_retired_tps_events(prefill_ev_free_ + prefill_ev_free_n_, room);
    prefill_ev_free_n_ += n;
}

int Engine::mark_step_end(const RadBatch* b, StepOut& so) {
    if (embedding_) RAD_TRY(collect_pooled_issue(b, so));
    else if (so.n_rows > 0 && !so.rb) RAD_TRY(collect_issue(so));
    return rad_event_record(step_end_, ranks_[0]->ctx.stream());
}

/* Issue the copy of an embedding step's pooled rows (the first n_seq) into pinned memory on rank
 * 0's stream; every rank holds the same vectors. collect_pooled waits. */
int Engine::collect_pooled_issue(const RadBatch* b, StepOut& /*so*/) {
    if (b->n_seq <= 0) return RAD_OK;
    Rank& r0 = *ranks_[0];
    const void* src = r0.ctx.buf_ptr(r0.program.pooled_buf);
    if (!src) {
        RAD_ERR("the pooled output was declared but never planned");
        return RAD_E_STATE;
    }
    return rad_memcpy_async(pooled_host_, src,
                            (int64_t)b->n_seq * pooled_dim_ * (int64_t)sizeof(float),
                            r0.ctx.stream());
}

/* Brilliance: fix C1 stage 1, the bounded failure of the two-rank host mailbox (the TP2 hang).
 * A collective of the device that waited past its deadline for its peer -- on Windows, a two-rank
 * host mailbox whose push arrived wrong or whose flag never came -- ended with a fault record
 * instead of hanging, and its output, and so the step's, is wrong. Called right after the step's
 * wait and before anything of the step is read, emitted or cached: on a record it names the fault
 * and the step's requests and returns RAD_E_DEVICE, which the step loop takes to fail_loop (every
 * request fails, the engine stops). Not recovered in-process (by design): the
 * fleet frees the engine and ends the process, as spec §17 has a device fault do (Fleet::reap).
 * Healthy, a few loads of pinned host memory.
 *
 * Brilliance (pp-tp2.faultpoll): read at three places (FaultLook). After a sampled step's wait, as
 * above. On a step with no sampled row (an intermediate prefill chunk), which does not wait: the
 * records are pinned host memory, so the read costs no synchronisation, and a collective that gave
 * up in an interior chunk fails the request at the first collection after its record lands,
 * instead of at the prompt's last chunk with every chunk between computed on a sum known to be
 * wrong. And while idle, so a fault of a step whose request was cancelled before any later step
 * looked stops the engine there, naming it, instead of failing the next request. */
int Engine::coll_fault_poll(std::string* why) const {
    const int n = dev_coll_fault_poll(why);
    if (n > 0 || !test_fault_latched_) return n;
    if (why)
        *why = fmt("test fault (BRILLIANCE_TEST_COLL_FAULT): the host backend's stand-in for a "
                   "collective's fault record, latched in step %d%s", test_fault_step_,
                   test_fault_late_ ? " after its collection looked" : "");
    return 1;
}

int Engine::coll_fault_check(int step, const StepPlan* plan, FaultLook look) {
    std::string why;
    if (coll_fault_poll(&why) <= 0) return RAD_OK;
    /* The process does not survive it (by design): the fleet ends it once the
     * engine has stopped and freed its cards (Fleet::reap), with this as its last line. */
    const std::string at = look == FaultLook::kIdle ? std::string("idle after the last step")
                                                    : fmt("step %d", step);
    fault_exit_ = fmt("%s: a collective gave up waiting for its peer and recorded a fault -- %s",
                      at.c_str(), why.c_str());
    std::set<unsigned long long> ids;
    if (plan)
        for (const StepEntry& e : plan->e)
            if (e.req) ids.insert((unsigned long long)e.req->id);
    std::string list;
    for (unsigned long long id : ids) list += (list.empty() ? "" : ", ") + std::to_string(id);
    const char* seen =
        look == FaultLook::kNoWait
            ? " (seen by the poll of a step with no sampled row, which does not wait for the card: "
              "the give-up is in this step, one the card ran before it, or the step issued ahead)"
        : look == FaultLook::kIdle
            ? " (seen while idle: the step it was in produced no sampled row before its request "
              "ended or was cancelled)"
            : "";
    if (look == FaultLook::kIdle)
        RAD_ERR("%s: a collective gave up waiting for its peer and recorded a fault -- %s%s. No "
                "request is running, so none fails with it; the engine stops as for any device "
                "fault, so the next request does not run on its wrong state (a card's write to "
                "host memory was lost; SUPPORT.md, known issue 1)",
                at.c_str(), why.c_str(), seen);
    else
        RAD_ERR("%s: a collective gave up waiting for its peer and recorded a fault -- %s%s. The "
                "step's output is wrong and none of it is sent: request(s) %s fail with it, and "
                "the engine stops as for any device fault (a card's write to host memory was "
                "lost; SUPPORT.md, known issue 1)",
                at.c_str(), why.c_str(), seen, list.empty() ? "(none)" : list.c_str());
    return RAD_E_DEVICE;
}

/* Hand each sequence's vector to its sink, and set eos for every sequence so the commit finishes
 * it: an embedding request is one step long. The token is never emitted (Request::embed). */
int Engine::collect_pooled(const RadBatch* b, StepOut& so) {
    const StepPlan& plan = sched_.plan();
    so.token.assign(plan.e.size(), 0);
    so.accepted.assign(plan.e.size(), 0);
    so.card_token.assign(plan.e.size(), 0);
    so.card_acc.assign(plan.e.size(), 0);
    so.eos.assign(plan.e.size(), 1);
    if (plan.e.empty()) return RAD_OK;
    RAD_TRY(rad_event_sync(step_end_));
    RAD_TRY(coll_fault_check(b->step, &plan, FaultLook::kWaited));
    if ((int64_t)plan.e.size() != (int64_t)b->n_seq) {
        RAD_ERR("an embedding step planned %zu sequences and its batch carries %lld",
                plan.e.size(), (long long)b->n_seq);
        return RAD_E_STATE;
    }
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        if (!e.req) continue;
        if (!e.produces_token) {
            RAD_ERR("an embedding step carried part of request %llu's input; an encoder must see "
                    "the whole of it in one step", (unsigned long long)e.req->id);
            return RAD_E_STATE;
        }
        const float* row = pooled_host_ + (int64_t)i * pooled_dim_;
        server::sink_embedding(e.req->sink, row, pooled_dim_);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the checkpoint stage */
/* After the KV carve, the snapshot store and Scheduler::init. Every rank carved a stage or none
 * did (KVManager::plan_groups decides on the same config and plans). */
int Engine::ckpt_stage_open() {
    if (cfg_.reply_snapshot && !ranks_.empty()) reply_snapshot_open();
    bool staged = !ranks_.empty() && ck_store_.enabled();
    for (auto& rk : ranks_) staged = staged && rk->kv.ckpt_stage() != nullptr;
    if (!staged) return RAD_OK;
    ck_stage_off_.assign(ranks_.size(), {});
    ck_stage_lb_.assign(ranks_.size(), {});
    for (size_t ri = 0; ri < ranks_.size(); ++ri)
        ranks_[ri]->kv.ckpt_stage_layout(&ck_stage_off_[ri], &ck_stage_lb_[ri]);
    ckpt_inside_ = ckpt_snap_ok_;
    sched_.set_ckpt_inside(ckpt_inside_);
    RAD_INFO("checkpoint stage: %s a rank on the card; %s",
             humanb(ranks_[0]->kv.ckpt_stage_bytes()).c_str(),
             ckpt_inside_ ? "a prompt's tail snapshot is taken inside its last chunk"
                          : "every snapshot at a chunk's end");
    return RAD_OK;
}

int Engine::ckpt_stage_arm(const RadBatch* b, const StepPlan& plan) {  // PP2XTP2: hugypufy
    if (ck_stage_off_.size() != ranks_.size() || ck_stage_off_.empty() || ck_stage_off_[0].empty())
        return RAD_OK;
    const StepEntry* in = nullptr;
    /* The batch's own plan: a step planned behind an open one (Engine::issue_sibling) is not the
     * scheduler's open plan, whose entries belong to the step still in flight. */
    if (b && b->ckpt_cut > 0)
        for (const StepEntry& e : plan.e)
            if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0 && e.ckpt_tok + 1 < e.n_tokens) in = &e;
    if (!in) {
        for (size_t ri = 0; ri < ranks_.size(); ++ri) {
            Rank& rk = *ranks_[ri];
            if (seam_follower(rk.index)) continue;
            rk.ctx.set_ckpt_snap(nullptr, ckpt_slots_, ck_stage_off_[ri], ck_stage_lb_[ri]);
        }
        /* PPC-1: every follower (in this process or another) from its record. */
        if (seam_)
            for (size_t g = 1; g < seam_links_.size(); ++g)
                seam_links_[g]->pending.ckpt_snap(false, ckpt_slots_.data(), ckpt_slots_.size());
        return RAD_OK;
    }
    if (in->ckpt_tok + 1 != b->ckpt_cut || !state_slots_of(in->seq, &ckpt_slots_)) {
        RAD_ERR("step %d: sequence %llu's checkpoint inside the step (row %d) is not the batch's "
                "(%d), or its state slots are gone", b->step, (unsigned long long)in->seq,
                (int)in->ckpt_tok, (int)b->ckpt_cut);
        return RAD_E_STATE;
    }
    /* The step writes the stage; the last snapshot left it on the same stream (save_checkpoints). */
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        Rank& rk = *ranks_[ri];
        if (seam_follower(rk.index)) continue;
        rk.ctx.set_ckpt_snap(rk.kv.ckpt_stage(), ckpt_slots_, ck_stage_off_[ri], ck_stage_lb_[ri]);
    }
    if (seam_)
        for (size_t g = 1; g < seam_links_.size(); ++g)
            seam_links_[g]->pending.ckpt_snap(true, ckpt_slots_.data(), ckpt_slots_.size());
    return RAD_OK;
}

#if defined(_WIN32)
// Report on the issuing thread, before a disk abort, a device switch or the final
// drain can replace the device error. Keep fail_loop's existing device-only policy.
static void checkpoint_failure(const brl::brt::CheckpointCopy& copy, const StepEntry& e,
                               bool save, int rank, int status, std::string& fault_exit) {
    // A failed drain can end the process before the HTTP worker logs completion.
    const char* response = e.req && !e.req->response_id.empty() ? e.req->response_id.c_str() : "-";
    const std::string message = fmt("checkpoint %s slot %d on rank %d for sequence %llu "
                                    "req %s context=%d tokens=%d: %s",
                                    save ? "save into" : "restore from",
                                    save ? e.ckpt_slot : e.ckpt_restore, rank,
                                    (unsigned long long)e.seq, response, e.ctx_len, e.n_tokens,
                                    copy.detail().empty() ? rad_strerror(status) : copy.detail().c_str());
    RAD_ERR("%s", message.c_str());
    if (status == RAD_E_DEVICE && fault_exit.empty()) fault_exit = message;
}
#endif

/* --reply-snapshot, or why it does nothing here. */
void Engine::reply_snapshot_open() {
    const KVManager& kv = ranks_[0]->kv;
    const RadDrafterDecl& d = ranks_[0]->program.drafter;
    bool linear = false;
    for (const KVGroupPlan& p : kv.plans()) linear = linear || p.stateful();
    const char* why = nullptr;
    if (!cfg_.prefix_cache)
        why = "the prefix cache is off";
    else if (cfg_.prefix_exact)
        why = "it needs --prefix-resume nearest (exact resumes only on the prompt's grid)";
    else if (linear)
        why = "the model keeps recurrent or convolution state, which has moved past the reply's last "
              "block boundary when the reply ends";
    else if (!kv.has_window_snapshot())
        why = "the model has no sliding window: the prefix cache already resumes inside a reply";
    else if (!ck_store_.enabled())
        why = "there are no snapshot slots (--checkpoint-slots, --checkpoint-interval)";
    else if (cfg_.n_spec > 0 && d.kind != RAD_DRAFT_NONE && d.depth > 0 && !drafter_snap_)
        why = "the drafter's own cache is not in the snapshot (a block drafter's window is)";
    else if (cfg_.tp > 1)
        why = "it runs on one GPU";
    if (why) {
        RAD_WARN("--reply-snapshot on does nothing here: %s", why);
        return;
    }
    sched_.set_reply_snapshot(true);
    RAD_INFO("reply snapshot: on -- the sliding window is also kept where a reply ends, at its last "
             "%lld-token boundary, one %s copy a reply", (long long)geo_.quantum,
             humanb(kv.checkpoint_bytes()).c_str());
}

/* The window behind the end of each reply that is due one (Scheduler::close_request keeps its pages
 * until the copy is issued). Everything that wrote those pages is ahead of the copy on the rank's
 * stream -- the steps, and the drafter's context pass of the last one -- and whatever takes the
 * pages next comes behind it on the same stream, so nothing waits here. A step issued ahead for a
 * finished request writes past the reply's end only. */
int Engine::save_replies(bool* issued) {
    if (!sched_.replies_due()) return RAD_OK;
    return sched_.locked([&]() -> int {
        KVManager& kv = ranks_[0]->kv;
        for (const Scheduler::ReplyDue& d : sched_.take_replies_locked()) {
            int32_t slot = -1;
            if (!state_slots_of(d.id, &ckpt_slots_) || !kv.window_rows(d.id, d.pos, &ckpt_win_)) {
                RAD_WARN("reply snapshot: sequence %llu's at %lld is skipped, the window behind it "
                         "is not held", (unsigned long long)d.id, (long long)d.pos);
            } else if ((slot = sched_.reserve_reply_locked(d)) >= 0) {
                RAD_TRY(fence_p2p_snap_locked(slot));
                /* Disk slots have no permanent host address. Use the same staging and
                 * stream fence as a prompt snapshot, and never publish a skipped save. */
                const bool disk = ck_store_.disk_mode();
                CheckpointStore::SaveHandle sh;
                if (disk) {
                    const int bs = ck_store_.begin_save(slot, &sh);
                    if (bs == RAD_E_FULL) {
                        ++ckpt_disk_busy_;
                        sched_.finish_reply_locked(d, slot, false);
                        continue;
                    }
                    if (bs < 0) return bs;
                }
#if defined(_WIN32)
                brl::brt::CheckpointCopy copy;
#endif
                const RadStream stream = ranks_[0]->ctx.stream();
                *issued = true;
                int rc = kv.checkpoint_save(ckpt_slots_.data(), (int)ckpt_slots_.size(), slot,
                                            stream, &ckpt_win_, disk ? sh.ptr : nullptr);
                if (rc >= 0 && disk) rc = ck_store_.record_save_event(sh, 0, stream);
                if (rc < 0) {
#if defined(_WIN32)
                    StepEntry entry;
                    entry.seq = d.id;
                    entry.ctx_len = (int32_t)d.pos;
                    entry.ckpt_slot = slot;
                    checkpoint_failure(copy, entry, true, 0, rc, fault_exit_);
#endif
                    RAD_ERR("could not snapshot sequence %llu at the end of its reply (%lld) into "
                            "checkpoint slot %d: %s", (unsigned long long)d.id, (long long)d.pos,
                            (int)slot, rad_strerror(rc));
                    /* A failed fence leaves the buffer held until teardown. */
                    if (disk && rad_stream_sync(stream) >= 0) ck_store_.abort_save(sh);
                    return rc;
                }
                if (disk) ck_store_.commit_save(sh);
            }
            sched_.finish_reply_locked(d, slot);
        }
        return RAD_OK;
    });
}

/* Snapshot after the step that produced the state. Linear state is what the chunk's last token
 * leaves, so the chunker ended the chunk at the checkpoint and copy 0 holds exactly that state; a
 * window snapshot is the window's rows behind the checkpoint, which may lie inside the chunk
 * (plan_chunk) and are still held when it ends. The copy to the host slot is issued before
 * collect_step's readback and before any step issued ahead, which orders the next write of the
 * state after it. Under the scheduler's lock, as the restore. A block drafter's window in the
 * snapshot (drafter_snap_) is saved behind the drafter's context pass (issue_block_drafter),
 * which writes only the drafter's groups. */
int Engine::save_checkpoints() {
    const StepPlan& plan = sched_.plan();
    bool any_save = false;
    for (const StepEntry& e : plan.e)
        if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0) { any_save = true; break; }
    if (any_save) {
        const int ss = sched_.locked([&]() -> int {
            for (const StepEntry& e : plan.e) {
                if (e.ckpt_slot < 0 || e.ckpt_tok < 0) continue;
                if (ckpt_save_skip_) continue;     /* marked by the caller; nothing copied */
                /* A request cancelled while the step was in flight (including a disk checkpoint
                 * restore failure that skipped restoring its recurrent state) still holds its live
                 * state slots until commit() runs; do not overwrite the checkpoint slot with
                 * unrestored or cancelled state. */
                if (!e.req || e.req->state != ReqState::Running) {
                    sched_.skip_ckpt_commit_locked(e.seq, (int64_t)e.ctx_len + e.ckpt_tok + 1);
                    continue;
                }
                if (!state_slots_of(e.seq, &ckpt_slots_)) continue;
                /* The window behind the checkpoint position. This step's chunk reaches it, and
                 * a window slides only from a step's first query, so a miss in a trunk group is a
                 * broken invariant, and committing the slot would leave it holding another
                 * sequence's pages. */
                bool bad_drafter = false;
                if (ranks_[0]->kv.has_window_snapshot() &&
                    !ranks_[0]->kv.window_rows(e.seq, e.ctx_len + e.ckpt_tok + 1,
                                               &ckpt_win_, &bad_drafter)) {
                    /* Only the drafter's window missing: the drafter is an optimisation, so skip
                     * this checkpoint (not committed, counted) instead of failing the engine. */
                    if (bad_drafter) {
                        const int n_bad = ++ckpt_win_missing_;
                        if (n_bad <= 4 || n_bad % 64 == 0)
                            RAD_WARN("sequence %llu: the drafter's window behind checkpoint %d is "
                                     "not held; checkpoint not committed (occurrence %d; first 4, "
                                     "then every 64th)", (unsigned long long)e.seq,
                                     (int)(e.ctx_len + e.ckpt_tok + 1), n_bad);
                        sched_.skip_ckpt_commit_locked(e.seq, (int64_t)e.ctx_len + e.ckpt_tok + 1);
                        continue;
                    }
                    RAD_ERR("sequence %llu: the window behind checkpoint %d is not held",
                            (unsigned long long)e.seq, (int)(e.ctx_len + e.ckpt_tok + 1));
                    return RAD_E_STATE;
                }
                /* A checkpoint inside the step is in the stage already (rad_ckpt_snap) and goes
                 * to the host slot from there in one copy; one at the chunk's end is copied from
                 * the live slots. Fence any async P2P snapshot persistence still writing this slot. */
                if (const int fs = fence_p2p_snap_locked(e.ckpt_slot); fs < 0) {
                    RAD_ERR("sequence %llu: could not fence pending P2P snapshot on slot %d: %s",
                            (unsigned long long)e.seq, (int)e.ckpt_slot, rad_strerror(fs));
                    return fs;
                }
                const bool inside = e.ckpt_tok + 1 < e.n_tokens && !ck_stage_off_.empty();
                const bool disk = ck_store_.disk_mode();
                CheckpointStore::SaveHandle sh;
                if (disk) {
                    const int bs = ck_store_.begin_save(e.ckpt_slot, &sh);
                    if (bs == RAD_E_FULL) {
                        /* Staging-ring backpressure: skip this checkpoint cleanly so decode never
                         * stalls waiting on NVMe writes. */
                        const int n_busy = ++ckpt_disk_busy_;
                        if (n_busy <= 4 || n_busy % 64 == 0)
                            RAD_WARN("sequence %llu: disk checkpoint staging ring busy at pos %d; "
                                     "checkpoint not committed (occurrence %d; first 4, then every "
                                     "64th)", (unsigned long long)e.seq,
                                     (int)(e.ctx_len + e.ckpt_tok + 1), n_busy);
                        sched_.skip_ckpt_commit_locked(e.seq, (int64_t)e.ctx_len + e.ckpt_tok + 1);
                        continue;
                    }
                    if (bs < 0) {
                        RAD_ERR("could not stage sequence %llu into disk checkpoint slot %d: %s",
                                (unsigned long long)e.seq, (int)e.ckpt_slot, rad_strerror(bs));
                        return bs;
                    }
                }
                for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                    auto& rk = ranks_[ri];
                    /* PPC-1: a follower saves its own shard from its record (below). */
                    if (seam_follower(rk->index)) continue;
#if defined(_WIN32)
                    brl::brt::CheckpointCopy copy;
#endif
                    const int selected = ranks_.size() > 1 ? rad_dev_set(rk->device) : RAD_OK;
                    int s = selected < 0 ? selected :
                        save_on(*rk, inside, ckpt_slots_.data(), (int)ckpt_slots_.size(),
                                e.ckpt_slot, &ckpt_win_, disk ? sh.ptr : nullptr);
                    if (s >= 0 && disk)
                        s = ck_store_.record_save_event(sh, ri, rk->ctx.stream());
                    if (s < 0) {
#if defined(_WIN32)
                        if (selected < 0) brl::brt::CheckpointCopy::capture(rad_dev_last_error());
                        checkpoint_failure(copy, e, true, rk->index, s, fault_exit_);
#endif
                        /* Rank ri may already have enqueued async D2H copies into sh.ptr before
                         * failing (or before record_save_event failed); drain its stream before
                         * abort_save marks sh Free. If selection failed, leave any earlier
                         * ranks' uncommitted staging to fenced teardown instead. */
                        if (disk && selected >= 0 && rad_stream_sync(rk->ctx.stream()) >= 0)
                            ck_store_.abort_save(sh);
                        RAD_ERR("rank %d could not snapshot sequence %llu into checkpoint slot "
                                "%d: %s", rk->index, (unsigned long long)e.seq,
                                (int)e.ckpt_slot, rad_strerror(s));
                        if (ranks_.size() > 1 && (selected >= 0 || ri != 0))
                            (void)rad_dev_set(ranks_[0]->device);
                        return s;
                    }
                }
                if (ranks_.size() > 1) {
                    const int rc = rad_dev_set(ranks_[0]->device);
                    if (rc < 0) {
                        RAD_ERR("could not reselect rank 0 after saving sequence %llu into "
                                "checkpoint slot %d: %s", (unsigned long long)e.seq,
                                (int)e.ckpt_slot, rad_strerror(rc));
                        // No new wait on this path. The uncommitted save stays held until close.
                        return rc;
                    }
                }
                if (seam_) {
                    ppc::Ckpt c;
                    c.ck_slot = e.ckpt_slot;
                    c.inside = inside;
                    c.slots = ckpt_slots_;
                    c.win = ckpt_win_;
                    for (size_t g = 1; g < seam_links_.size(); ++g) seam_links_[g]->pending.save(c);
                }
                /* RADIANCE_DEBUG_CKPT_HASH=1: wait for the snapshot and log a digest of each
                 * rank's shard, to compare two builds' snapshots byte for byte, and the range of
                 * each group the slot stores at f32 (the largest magnitude, and how many nonzero
                 * elements lie below f16's least normal or above its largest finite value), which
                 * says what --checkpoint-dtype f16 would do to it. A debugging aid: it drains the
                 * streams. */
                static const bool hash_on = [] {
                    const char* h = std::getenv("RADIANCE_DEBUG_CKPT_HASH");
                    return h && h[0] == '1';
                }();
                if (hash_on) {
                    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                        auto& rk = ranks_[ri];
                        if (seam_follower(rk->index)) continue;   /* PPC-1: rank 0's shard only */
                        if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                        (void)rad_stream_sync(rk->ctx.stream());
                        const unsigned char* p = disk
                            ? (const unsigned char*)sh.ptr + rk->kv.checkpoint_rank_off()
                            : (const unsigned char*)rk->kv.checkpoint_ptr(e.ckpt_slot);
                        const int64_t nb = rk->kv.checkpoint_bytes();
                        const uint64_t h = p ? fnv1a64(p, (size_t)nb) : kFnv1a64Basis;
                        RAD_INFO("ckpt-hash seq=%llu pos=%lld rank=%zu inside=%d bytes=%lld %016llx",
                                 (unsigned long long)e.seq,
                                 (long long)(e.ctx_len + e.ckpt_tok + 1), ri,
                                 (int)(e.ckpt_tok + 1 < e.n_tokens), (long long)nb,
                                 (unsigned long long)h);
                        int64_t off = 0;
                        for (const KVGroupPlan& gp : rk->kv.plans()) {
                            if (!gp.stateful()) continue;
                            const int64_t gb = gp.ck_layer_bytes_per_state() * gp.n_layers;
                            if (p && gp.ck_dtype == RAD_F32 && off + gb <= nb) {
                                const float* x = (const float*)(p + off);
                                float mx = 0.0f;
                                int64_t tiny = 0, over = 0, nz = 0;
                                for (int64_t j = 0; j < gb / 4; ++j) {
                                    const float a = std::fabs(x[j]);
                                    if (a > mx) mx = a;
                                    if (a != 0.0f) ++nz;
                                    if (a != 0.0f && a < 6.103515625e-05f) ++tiny;
                                    if (a > 65504.0f) ++over;
                                }
                                RAD_INFO("ckpt-range seq=%llu rank=%zu group=%s elements=%lld "
                                         "nonzero=%lld max_abs=%g below_f16_normal=%lld "
                                         "above_f16_max=%lld", (unsigned long long)e.seq, ri,
                                         gp.name.c_str(), (long long)(gb / 4), (long long)nz,
                                         (double)mx, (long long)tiny, (long long)over);
                            }
                            off += gb;
                        }
                    }
                    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                }
                if (disk) ck_store_.commit_save(sh);
            }
            return RAD_OK;
        });
        if (ss < 0) return ss;
    }
    return RAD_OK;
}

/* Scored rows (Request::token_scores): the logits row at a scored prompt's last position, copied
 * to the host before the sampler can rewrite it in place. stage_scored_rows picks the rows while
 * every rank is parked; issue_scored_rows copies one row per rank stream ahead of its sampler;
 * collect_scored_rows reads each request's ids after the step's wait, before the commit. A whole
 * row is copied (512 KB at a 128K vocabulary), which is cheaper than one copy per id.
 *
 * The pinned host buffer is grow-only and its growth is the one part of staging that can fail
 * on resources rather than on a broken program: then the scored requests are the ones cancelled
 * (into `cancel`, applied the way the sampler's cancellations are), not the engine — a request
 * whose scores the box cannot hold is that request's failure, and every other row on this step
 * and every other connection on the server keeps running. */
int Engine::stage_scored_rows(const StepPlan& plan, const StepOut& so,
                              std::vector<uint64_t>& cancel) {
    score_rows_.clear();
    score_only_ = false;
    score_ids_.clear();
    if (embedding_) return RAD_OK;
    std::vector<uint64_t> scored;
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const Request* r = plan.e[i].req;
        if (so.first_row[i] < 0 || !r || !r->token_scores || !r->output.empty()) continue;
        score_rows_.push_back({ so.first_row[i], r->token_scores.get() });
        scored.push_back(r->id);
    }
    if (score_rows_.empty()) return RAD_OK;
    const int64_t n = (int64_t)score_rows_.size();

    /* A scored step reads back the hidden rows and the candidates' table rows instead of whole
     * logits rows (BatchBuilder set the flag on the same facts). */
    const RadBatch* b0 = sched_.batch_for(0);
    score_only_ = b0 && b0->score_only;
    if (score_only_) {
        const Program& p = ranks_[0]->program;
        score_embd_ = p.buffers[p.score_hidden].decl.shape[1];
        for (const auto& sr : score_rows_)
            for (int32_t t : sr.second->tokens) score_ids_.push_back(t);
        std::sort(score_ids_.begin(), score_ids_.end());
        score_ids_.erase(std::unique(score_ids_.begin(), score_ids_.end()), score_ids_.end());
    }
    bool host_failed = false;
    /* The step-wide sibling of the scheduler's kMaxScoredCandidates. That cap bounds one
     * request's candidate list; this one bounds the step's union of them, which otherwise grows
     * toward the whole vocabulary. The readback below is pinned host memory sized by the union and
     * never shrinks, so a step is refused by its count before the allocation is tried: a
     * gigabyte-scale pin that succeeds would stay pinned. The cap is sixteen requests at the
     * per-request maximum; a scored request names a few dozen ids. A step past it is refused the
     * way an allocation failure is: the scored requests cancel and the engine goes on. */
    static const size_t kMaxScoredStepIds = 1u << 16;
    if (score_only_ && score_ids_.size() > kMaxScoredStepIds) {
        RAD_ERR("scored rows: the step names %zu candidate rows, over the step budget of %zu; "
                "cancelling the scored requests, not the engine",
                score_ids_.size(), kMaxScoredStepIds);
        cancel.insert(cancel.end(), scored.begin(), scored.end());
        score_rows_.clear();
        score_only_ = false;
        score_ids_.clear();
        return RAD_OK;
    }
    int64_t failed_rows = 0;
    for (auto& rk : ranks_) {
        const int64_t width = rk->sampler.config().n_vocab_local;
        /* In floats: n logits rows, or the bf16 hidden and table rows of a scored step. */
        int64_t rows = n;
        if (score_only_) {
            const int64_t need = ((n + (int64_t)score_ids_.size()) * score_embd_ + 1) / 2;
            rows = std::max(rows, (need + width - 1) / width);
        }
        if (rows <= rk->score_rows_cap) continue;
        if (ranks_.size() > 1) RAD_TRY(rad_dev_set(rk->device));
        if (rk->score_host) rad_dev_free(rk->score_host, RAD_MEM_HOST_PINNED);
        rk->score_host = static_cast<float*>(
            rad_dev_alloc(rows * width * (int64_t)sizeof(float), RAD_MEM_HOST_PINNED));
        rk->score_rows_cap = rk->score_host ? rows : 0;
        if (!rk->score_host) { host_failed = true; failed_rows = rows; break; }
    }
    if (ranks_.size() > 1) RAD_TRY(rad_dev_set(ranks_[0]->device));
    if (host_failed) {
        RAD_ERR("scored rows: no pinned memory for %lld logits rows; cancelling the scored "
                "requests, not the engine", (long long)failed_rows);
        cancel.insert(cancel.end(), scored.begin(), scored.end());
        score_rows_.clear();
        score_only_ = false;
        score_ids_.clear();
    }
    /* Brilliance, PPC-1: a candidate outside this rank's columns is on another card, whose process
     * holds the rows until collect_scored_rows reads them. Only the cards that own one are asked. */
    score_want_.clear();
    if (ppc_leader() && !score_rows_.empty()) {
        std::vector<char> want((size_t)cfg_.tp, 0);
        std::vector<ppc::SecRange> ranges;
        const VocabWindow mine = ranks_[0]->sampler.window();
        for (const auto& sr : score_rows_) {
            ranges.push_back({ sr.first, 1 });
            for (const int32_t t : sr.second->tokens) {
                if (t >= mine.off && t < mine.off + mine.n_local) continue;
                for (size_t f = 1; f < want.size(); ++f) {
                    const VocabWindow& w = ppc_windows_[f - 1];
                    if (t >= w.off && t < w.off + w.n_local) { want[f] = 1; break; }
                }
            }
        }
        if (std::count(want.begin(), want.end(), 1)) {
            score_step_ = b0 ? b0->step : -1;
            RAD_TRY(keep_send(score_step_, ranges, want));
            score_want_.swap(want);
        }
    }
    return RAD_OK;
}

int Engine::issue_scored_rows(Rank& r) {
    const int64_t width = r.sampler.config().n_vocab_local;
    char* const logits = static_cast<char*>(r.ctx.buf_ptr(r.program.logits_buf));
    if (!logits || !r.score_host) return RAD_E_STATE;
    if (score_only_) {
        /* The plugin left the hidden rows and ran no lm_head: read back each scored row's hidden
         * state and the table rows its candidates name, then zero the logits rows the sampler is
         * about to read, so the token it draws (and the caller discards) is drawn from defined
         * values. One rank (BatchBuilder). */
        const int64_t rb = score_embd_ * (int64_t)sizeof(uint16_t);
        const char* hid = static_cast<const char*>(r.ctx.buf_ptr(r.program.score_hidden));
        const char* tab = static_cast<const char*>(r.ctx.weight_ptr(r.program.score_table));
        if (!hid || !tab) return RAD_E_STATE;
        char* host = reinterpret_cast<char*>(r.score_host);
        const int64_t n = (int64_t)score_rows_.size();
        for (int64_t k = 0; k < n; ++k)
            RAD_TRY(rad_memcpy_async(host + k * rb, hid + (int64_t)score_rows_[(size_t)k].first * rb,
                                     rb, r.ctx.stream()));
        for (size_t j = 0; j < score_ids_.size(); ++j)
            RAD_TRY(rad_memcpy_async(host + (n + (int64_t)j) * rb, tab + (int64_t)score_ids_[j] * rb,
                                     rb, r.ctx.stream()));
        return rad_memset_async(logits, 0, n * width * (int64_t)sizeof(float), r.ctx.stream());
    }
    for (size_t k = 0; k < score_rows_.size(); ++k)
        RAD_TRY(rad_memcpy_async(r.score_host + (int64_t)k * width,
                                 logits + (int64_t)score_rows_[k].first * width * 4,
                                 width * 4, r.ctx.stream()));
    return RAD_OK;
}

bool Engine::think_exit_needs_pid() const {
    if (!cvec_.has_think_exit() || cvec_.tgate_has_pid == 0 || cvec_.tgate_n_gates <= 0)
        return false;
    if (cvec_.cast_think_exit.enabled && cvec_.cast_think_exit.pid_gate_index >= 0) return true;
    for (const auto& kv : cvec_.cast_think_exit_by_effort) {
        if (kv.second.enabled && kv.second.pid_gate_index >= 0) return true;
    }
    return false;
}

/* Async shadow copy of rank 0's tgate_pid_state into double-buffered pinned host memory, queued
 * before mark_step_end so step_end_'s existing wait covers it with zero extra sync stalls. */
int Engine::tgate_pid_probe_issue(const RadBatch* b, const StepOut& so) {
    tgate_pid_issued_ = false;
    if (so.n_rows <= 0 || !b || b->n_tok_decode <= 0) return RAD_OK;
    if (!think_exit_needs_pid() || ranks_.empty() || cvec_views_.empty()) return RAD_OK;
    const RadControlVector& v0 = cvec_views_[0];
    if (!v0.tgate_pid_state || v0.cast_max_slots <= 0 || cvec_.tgate_n_gates <= 0) return RAD_OK;
    const int64_t n_floats = v0.cast_max_slots * cvec_.tgate_n_gates *
                             (int64_t)RAD_CONTROL_VECTOR_PID_HIST * 2;
    if (n_floats <= 0) return RAD_OK;
    if (!tgate_pid_host_[0] || !tgate_pid_host_[1] || tgate_pid_floats_ < n_floats) {
        for (int k = 0; k < 2; ++k) {
            if (tgate_pid_host_[k]) rad_dev_free(tgate_pid_host_[k], RAD_MEM_HOST_PINNED);
            tgate_pid_host_[k] = static_cast<float*>(
                rad_dev_alloc(n_floats * (int64_t)sizeof(float), RAD_MEM_HOST_PINNED));
        }
        if (!tgate_pid_host_[0] || !tgate_pid_host_[1]) {
            for (int k = 0; k < 2; ++k) {
                if (tgate_pid_host_[k]) rad_dev_free(tgate_pid_host_[k], RAD_MEM_HOST_PINNED);
                tgate_pid_host_[k] = nullptr;
            }
            tgate_pid_floats_ = 0;
            tgate_pid_max_slots_ = 0;
            tgate_pid_slots_.clear();
            RAD_ERR("tgate pid probe: no pinned host memory for double-buffered PID shadow");
            return RAD_E_NOMEM;
        }
        tgate_pid_floats_ = n_floats;
        tgate_pid_max_slots_ = v0.cast_max_slots;
        tgate_pid_wr_ = 0;
        tgate_pid_slots_.assign((size_t)v0.cast_max_slots, TgatePidSlot{});
        for (int k = 0; k < 2; ++k)
            std::memset(tgate_pid_host_[k], 0, (size_t)n_floats * sizeof(float));
    }
    const int rc = rad_memcpy_async(tgate_pid_host_[tgate_pid_wr_], v0.tgate_pid_state,
                                    n_floats * (int64_t)sizeof(float), ranks_[0]->ctx.stream());
    if (rc < 0) {
        RAD_ERR("tgate pid probe: async D2H copy failed: %s", rad_dev_last_error());
        return RAD_E_STATE;
    }
    tgate_pid_issued_ = true;
    return RAD_OK;
}

/* Consume the landed PID shadow buffer after step_end_ has completed: resolves per-slot PID u
 * (including kd derivative) using the committed acceptance / tree path, keyed by request id so
 * recycled slots never leak stale state and issued-ahead (e.dev) steps never read stale n_accepted. */
void Engine::tgate_pid_probe_take(const StepPlan& plan, const StepOut& so) {
    if (!tgate_pid_issued_) return;
    tgate_pid_issued_ = false;
    const float* buf = tgate_pid_host_[tgate_pid_wr_];
    tgate_pid_wr_ ^= 1;
    if (!buf || tgate_pid_slots_.empty() || cvec_.tgate_has_pid == 0 || cvec_.tgate_n_gates <= 0)
        return;

    const int64_t n_gates = std::min<int64_t>(cvec_.tgate_n_gates, RAD_CONTROL_VECTOR_MAX_TOKEN_GATES);
    if (cvec_.tgate_pid_cfg.size() < (size_t)(n_gates * 5)) return;

    const size_t n_rows = std::min(plan.e.size(), tgate_pid_rows_.size());
    for (size_t i = 0; i < n_rows; ++i) {
        const TgatePidRow& e = tgate_pid_rows_[i];
        const int32_t slot = e.slot;
        if (slot < 0 || (int64_t)slot >= tgate_pid_max_slots_) continue;
        TgatePidSlot& ss = tgate_pid_slots_[(size_t)slot];

        if (!e.use_control_vector || e.id == 0) {
            ss = TgatePidSlot{};
            continue;
        }
        /* Clear finished/EOS requests immediately so a recycled slot starts clean. */
        if (i < so.eos.size() && so.eos[i]) {
            ss = TgatePidSlot{};
            continue;
        }
        if (ss.req_id != e.id) {
            ss = TgatePidSlot{};
            ss.req_id = e.id;
        }
        if (e.is_prefill) {
            /* Prefill chunks reset PID history; wait for the first decode step to populate u. */
            ss.valid = false;
            continue;
        }

        const int32_t acc = (i < so.accepted.size()) ? so.accepted[i] : 0;
        int32_t last_idx = 0;
        int32_t penult_idx = -1;
        if (!so.path.empty() && acc > 0) {
            /* Tree speculation: so.path[i * RAD_SCHED_MAX_SPEC + t] holds the accepted node row
             * for draft step t (1-based node index); row 0 is the root/anchor token. */
            const size_t pbase = i * (size_t)RAD_SCHED_MAX_SPEC;
            if (pbase + (size_t)(acc - 1) < so.path.size()) {
                last_idx = std::clamp<int32_t>(
                    so.path[pbase + (size_t)(acc - 1)], 0, RAD_CONTROL_VECTOR_PID_HIST - 1);
                if (acc >= 2) {
                    penult_idx = std::clamp<int32_t>(
                        so.path[pbase + (size_t)(acc - 2)], 0, RAD_CONTROL_VECTOR_PID_HIST - 1);
                } else {
                    penult_idx = 0;
                }
            }
        } else {
            /* Linear chain / DFlash2: row 0 is the anchor token and rows 1..acc are accepted
             * draft tokens, so `acc` (0..n_spec) is the last committed row index. */
            last_idx = std::clamp<int32_t>(acc, 0, RAD_CONTROL_VECTOR_PID_HIST - 1);
            if (acc >= 1) {
                penult_idx = std::clamp<int32_t>(acc - 1, 0, RAD_CONTROL_VECTOR_PID_HIST - 1);
            }
        }

        for (int64_t g = 0; g < n_gates; ++g) {
            const int64_t hist_base =
                ((int64_t)slot * cvec_.tgate_n_gates + g) * (int64_t)RAD_CONTROL_VECTOR_PID_HIST;
            const int64_t base = (hist_base + (int64_t)last_idx) * 2;
            if (base + 1 >= tgate_pid_floats_) continue;

            const float I_val = buf[base + 0];
            const float e_val = buf[base + 1];
            float e_prev = ss.valid ? ss.prev_e[(size_t)g] : 0.0f;
            if (penult_idx >= 0) {
                const int64_t pbase = (hist_base + (int64_t)penult_idx) * 2;
                if (pbase + 1 < tgate_pid_floats_ && std::isfinite(buf[pbase + 1]))
                    e_prev = buf[pbase + 1];
            }

            const float kp    = cvec_.tgate_pid_cfg[(size_t)(g * 5 + 0)];
            const float ki    = cvec_.tgate_pid_cfg[(size_t)(g * 5 + 1)];
            const float kd    = cvec_.tgate_pid_cfg[(size_t)(g * 5 + 2)];
            const float i_max = cvec_.tgate_pid_cfg[(size_t)(g * 5 + 4)];
            float pid_u = 0.0f;
            if (std::isfinite(I_val) && std::isfinite(e_val)) {
                const float de = std::isfinite(e_prev) ? (e_val - e_prev) : 0.0f;
                const float u = kp * e_val + ki * I_val + kd * de;
                if (std::isfinite(u) && u > 0.0f) pid_u = u;
                ss.prev_e[(size_t)g] = e_val;
            }
            ss.pid_u[(size_t)g] = pid_u;
            ss.u_max[(size_t)g] =
                std::max(1.0f, kp + ki * std::max(0.0f, i_max) + std::max(0.0f, kd));
        }
        ss.valid = true;
    }
}

/* Sampler </think> logit-bias exit: computes per-row boosts from committed tokens while ranks are
 * parked. Disabled by default. */
void Engine::stage_think_exit_rows(const StepPlan& plan, const StepOut& so) {
    think_exit_rows_.clear();
    if (!cvec_.has_think_exit() || so.n_rows <= 0) return;

    auto prompt_closed = [](const Request* r) -> bool {
        if (!r || !r->sp.reasoning.known() || r->sp.reasoning.starts_open) return false;
        const int32_t close_tok = r->sp.reasoning.close;
        const size_t n = r->prompt.size();
        const size_t start = n > 16 ? n - 16 : 0;
        for (size_t i = start; i < n; ++i)
            if (r->prompt[i] == close_tok) return true;
        return false;
    };

    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        if (!e.produces_token || i >= so.first_row.size() || so.first_row[i] < 0) continue;
        const Request* r = e.req;
        if (!r || !r->sp.use_control_vector || !r->sp.reasoning.known() || prompt_closed(r)) continue;

        const std::string& effort = !r->reasoning_effort.empty()
                                        ? r->reasoning_effort
                                        : cfg_.reasoning_effort;
        const CastThinkExitConfig& cfg = cvec_.think_exit_for_effort(effort);
        if (!cfg.enabled) continue;

        const int32_t close_tok = (cfg.think_close_token >= 0)
                                      ? cfg.think_close_token
                                      : r->sp.reasoning.close;
        if (close_tok < 0 || close_tok >= meta_.n_vocab) continue;

        const ReasoningCount base_rc = r->reasoning_at(r->output.size());
        if (base_rc.st == ReasoningCount::Done) continue;

        /* Read race-free, req_id-verified PID state collected after the previous step's end event. */
        float pid_u = 0.0f;
        float pid_u_max = 1.0f;
        int   pid_pmask = 7;
        if (cfg.pid_gate_index >= 0 && !e.is_prefill && r->output.size() > 1 &&
            cvec_.tgate_has_pid != 0 && cfg.pid_gate_index < cvec_.tgate_n_gates &&
            cfg.pid_gate_index < RAD_CONTROL_VECTOR_MAX_TOKEN_GATES) {
            const int64_t g = cfg.pid_gate_index;
            if ((size_t)(g * 5 + 4) < cvec_.tgate_cfg.size())
                pid_pmask = (int)cvec_.tgate_cfg[(size_t)(g * 5 + 4)];
            const int32_t slot = e.card >= 0 ? e.card : (e.slot >= 0 ? e.slot : -1);
            if (slot >= 0 && (size_t)slot < tgate_pid_slots_.size()) {
                const TgatePidSlot& ss = tgate_pid_slots_[(size_t)slot];
                if (ss.valid && ss.req_id == r->id) {
                    pid_u     = ss.pid_u[(size_t)g];
                    pid_u_max = ss.u_max[(size_t)g];
                }
            }
        }

        const int32_t n_rows = e.is_prefill ? 1 : (1 + e.n_spec);
        for (int32_t k = 0; k < n_rows; ++k) {
            ReasoningCount cur = base_rc;
            int64_t draft_depth = 0;
            if (!e.is_prefill && k > 0 && e.draft && (k - 1) < e.n_draft) {
                if (e.draft_parent) {
                    int32_t anc[RAD_SCHED_MAX_SPEC];
                    int32_t n_anc = 0;
                    int32_t node = k;
                    while (node > 0 && n_anc < RAD_SCHED_MAX_SPEC) {
                        if (node - 1 < e.n_draft) anc[n_anc++] = node - 1;
                        int32_t p = e.draft_parent[node - 1];
                        node = (p >= 0 && p < node) ? p : (node - 1);
                    }
                    for (int32_t a = n_anc - 1; a >= 0; --a) {
                        cur.push(r->sp.reasoning, e.draft[(size_t)anc[a]]);
                        ++draft_depth;
                        if (cur.st == ReasoningCount::Done) break;
                    }
                } else {
                    for (int32_t d = 0; d < k && d < e.n_draft; ++d) {
                        cur.push(r->sp.reasoning, e.draft[(size_t) d]);
                        ++draft_depth;
                        if (cur.st == ReasoningCount::Done) break;
                    }
                }
            }
            const bool in_think = (cur.st == ReasoningCount::Think) ||
                                  (cur.st == ReasoningCount::Lead && r->output.empty() && k == 0 &&
                                   r->sp.reasoning.starts_open);
            if (!in_think) continue;
            const int64_t t_think = (cur.st == ReasoningCount::Think) ? cur.body : 0;
            const int64_t t_gen   = (int64_t) r->output.size() + draft_depth;
            const int row_phase = (t_think < cvec_.cast_think_after) ? 2 : 3;
            const bool pid_phase_ok = (pid_pmask > 0) && (((pid_pmask >> (row_phase - 2)) & 1) != 0);
            const float boost = cast_think_exit_boost(cfg, true, t_think,
                                                      pid_phase_ok ? pid_u : 0.0f, pid_u_max,
                                                      t_gen, (int64_t) r->max_tokens);
            if (boost > 0.0f)
                think_exit_rows_.push_back(ThinkExitRow{ so.first_row[i] + k, close_tok, boost });
        }
    }
}

int Engine::issue_think_exit_rows(Rank& r) {
    if (think_exit_rows_.empty() || !r.op_think_exit_bias || !r.buf_te_cols || !r.buf_te_boosts)
        return RAD_OK;
    const SamplerConfig& scfg = r.sampler.config();
    const int64_t width = scfg.n_vocab_local;
    const int64_t voff  = scfg.vocab_off;
    if (width <= 0 || r.te_rows_cap <= 0) return RAD_E_STATE;

    int32_t max_row = -1;
    for (const ThinkExitRow& tr : think_exit_rows_) {
        const int64_t tok = tr.tok;
        if (tr.row >= 0 && (int64_t)tr.row < r.te_rows_cap &&
            tok >= voff && tok < voff + width &&
            tr.boost > 0.0f && std::isfinite(tr.boost)) {
            if (tr.row > max_row) max_row = tr.row;
        }
    }
    if (max_row < 0) return RAD_OK;
    const int64_t n_rows = (int64_t)max_row + 1;

    if (!r.te_cols_stage[0] || !r.te_cols_stage[1] || !r.te_boosts_stage[0] || !r.te_boosts_stage[1]) {
        for (int k = 0; k < 2; ++k) {
            if (!r.te_cols_stage[k])
                r.te_cols_stage[k] = static_cast<int32_t*>(
                    rad_dev_alloc(r.te_rows_cap * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED));
            if (!r.te_boosts_stage[k])
                r.te_boosts_stage[k] = static_cast<float*>(
                    rad_dev_alloc(r.te_rows_cap * (int64_t)sizeof(float), RAD_MEM_HOST_PINNED));
        }
        if (!r.te_cols_stage[0] || !r.te_cols_stage[1] ||
            !r.te_boosts_stage[0] || !r.te_boosts_stage[1])
            return RAD_E_NOMEM;
    }
    const int bank = r.te_stage_wr;
    r.te_stage_wr ^= 1;
    int32_t* const cols_stage   = r.te_cols_stage[bank];
    float*   const boosts_stage = r.te_boosts_stage[bank];
    for (int64_t m = 0; m < n_rows; ++m) {
        cols_stage[m]   = -1;
        boosts_stage[m] = 0.0f;
    }
    for (const ThinkExitRow& tr : think_exit_rows_) {
        const int64_t tok = tr.tok;
        if (tr.row >= 0 && (int64_t)tr.row < n_rows &&
            tok >= voff && tok < voff + width &&
            tr.boost > 0.0f && std::isfinite(tr.boost)) {
            cols_stage[tr.row]   = (int32_t)(tok - voff);
            boosts_stage[tr.row] = tr.boost;
        }
    }

    const RadStream st = r.ctx.stream();
    void* const dev_cols   = r.ctx.buf_ptr(r.buf_te_cols);
    void* const dev_boosts = r.ctx.buf_ptr(r.buf_te_boosts);
    if (!dev_cols || !dev_boosts) return RAD_E_STATE;
    RAD_TRY(rad_memcpy_async(dev_cols, cols_stage, n_rows * (int64_t)sizeof(int32_t), st));
    RAD_TRY(rad_memcpy_async(dev_boosts, boosts_stage, n_rows * (int64_t)sizeof(float), st));

    auto make_opd = [](rad_buf h, int64_t rows) {
        RadOperand o{};
        o.kind   = RAD_OPK_BUF;
        o.handle = h;
        o.rows   = rows;
        return o;
    };
    const RadOperand ops[3] = {
        make_opd(r.program.logits_buf, n_rows),
        make_opd(r.buf_te_cols, n_rows),
        make_opd(r.buf_te_boosts, n_rows),
    };
    return rad_issue(&r.ctx, r.op_think_exit_bias, ops, 3, n_rows);
}

/* A scored step's logits: the dot product of a row's hidden state with each candidate's table row,
 * bf16 operands widened exactly and summed in f64, then rounded once to f32. */
static float score_dot(const uint16_t* h, const uint16_t* w, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const float a = __builtin_bit_cast(float, (uint32_t)h[i] << 16);
        const float b = __builtin_bit_cast(float, (uint32_t)w[i] << 16);
        acc += (double)a * (double)b;
    }
    return (float)acc;
}

int Engine::collect_scored_rows() {
    if (score_rows_.empty()) return RAD_OK;
    /* collect_step's wait fences rank 0's stream; every other rank's copies are fenced here. */
    for (size_t i = 1; i < ranks_.size(); ++i) {
        RAD_TRY(rad_dev_set(ranks_[i]->device));
        RAD_TRY(rad_stream_sync(ranks_[i]->ctx.stream()));
    }
    if (ranks_.size() > 1) RAD_TRY(rad_dev_set(ranks_[0]->device));
    if (score_only_) {
        const uint16_t* host = reinterpret_cast<const uint16_t*>(ranks_[0]->score_host);
        const int64_t n = (int64_t)score_rows_.size();
        for (int64_t k = 0; k < n; ++k) {
            TokenScores& ts = *score_rows_[(size_t)k].second;
            ts.logits.assign(ts.tokens.size(), 0.0f);
            for (size_t j = 0; j < ts.tokens.size(); ++j) {
                const auto it = std::lower_bound(score_ids_.begin(), score_ids_.end(), ts.tokens[j]);
                const int64_t c = it - score_ids_.begin();
                ts.logits[j] = score_dot(host + k * score_embd_, host + (n + c) * score_embd_,
                                         score_embd_);
            }
        }
        score_rows_.clear();
        score_only_ = false;
        return RAD_OK;
    }
    if (!score_want_.empty()) {
        const int st = kept_fetch(score_step_, (int64_t)score_rows_.size(), score_want_, &score_peers_);
        if (st == RAD_E_NOMEM) {
            /* As a readback this rank could not pin: the scored requests end, the engine goes on. */
            std::vector<uint64_t> ids;
            for (const StepEntry& e : sched_.plan().e)
                for (const auto& sr : score_rows_)
                    if (e.req && e.req->token_scores.get() == sr.second) ids.push_back(e.req->id);
            score_rows_.clear();
            score_want_.clear();
            for (const uint64_t id : ids) sched_.cancel(id);
            return RAD_OK;
        }
        RAD_TRY(st);
    }
    for (size_t k = 0; k < score_rows_.size(); ++k) {
        TokenScores& ts = *score_rows_[k].second;
        ts.logits.assign(ts.tokens.size(), 0.0f);
        for (size_t j = 0; j < ts.tokens.size(); ++j) {
            const int64_t t = ts.tokens[j];
            for (size_t f = 1; f < score_want_.size(); ++f) {
                const VocabWindow& w = ppc_windows_[f - 1];
                if (!score_want_[f] || t < w.off || t >= w.off + w.n_local) continue;
                ts.logits[j] = score_peers_[f][k * (size_t)w.n_local + (size_t)(t - w.off)];
                break;
            }
            for (auto& rk : ranks_) {
                const SamplerConfig& sc = rk->sampler.config();
                if (t < sc.vocab_off || t >= sc.vocab_off + sc.n_vocab_local) continue;
                ts.logits[j] = rk->score_host[(int64_t)k * sc.n_vocab_local + (t - sc.vocab_off)];
                break;
            }
        }
    }
    score_rows_.clear();
    return RAD_OK;
}

/* One sampled row's logprobs into the step's table, sized on first use. A non-finite row
 * (RAD_E_INVAL) is left at token -1, and the scheduler fails only that request. A row outside the
 * step, or never staged for logprobs, is an engine error. */
int Engine::row_logprobs(StepOut& so, int32_t row, int32_t token, int32_t at) {
    if (so.lp.empty()) so.lp.resize((size_t)so.n_rows);
    if (at < 0) at = row;
    if (row < 0 || row >= so.n_rows || at >= so.n_rows) return RAD_E_STATE;
    TokenLogprobs& lp = so.lp[(size_t)at];
    const int s = ranks_[0]->sampler.logprobs_for(row, token, &lp);
    if (s == RAD_E_INVAL) { lp = TokenLogprobs{}; return RAD_OK; }
    return s;
}

/* Wait for the sampled ids and build the scheduler's per-sequence arrays. The step path's only
 * host synchronisation: the host needs the tokens to commit and stream them (spec §5.4). */
int Engine::collect_step(const RadBatch* b, StepOut& so) {
    const StepPlan& plan = sched_.plan();
    so.token.assign(plan.e.size(), 0);
    so.accepted.assign(plan.e.size(), 0);
    so.card_token.assign(plan.e.size(), 0);
    so.card_acc.assign(plan.e.size(), 0);
    so.eos.assign(plan.e.size(), 0);
    so.lp.clear();
    so.path.clear();
    if (so.n_rows <= 0) {
        /* Brilliance: no row, so no wait; read the fault records without one (coll_fault_check,
         * kNoWait), timed for the engine's final line. */
        const uint64_t t0 = rad_mono_ns();
        const int st = coll_fault_check(b->step, &plan, FaultLook::kNoWait);
        const uint64_t dt = rad_mono_ns() - t0;
        ++nowait_polls_;
        nowait_poll_ns_ += dt;
        nowait_poll_max_ns_ = std::max(nowait_poll_max_ns_, dt);
        return st;
    }

    so.rows.resize((size_t)so.n_rows);
    /* Wait on an event, not the stream: a step issued ahead is queued behind it. With early ids
     * that is the ids' own copy; the step loop waits for the rest after the commit. */
    RAD_TRY(rad_event_sync(so.early ? tok_end_ : step_end_));
    /* Every collective the step's tokens depend on has finished on this rank by now, and the other
     * rank's are ordered before them (r4d_ar_fault_note's fence), so its fault is on record. */
    RAD_TRY(coll_fault_check(b->step, &plan, FaultLook::kWaited));
    std::memcpy(so.rows.data(), so.rb, (size_t)so.n_rows * sizeof(int32_t));
    so.rb = nullptr;
    RAD_TRY(collect_scored_rows());
    const std::vector<float>& lg = so.lg;
    const int64_t nv = (int64_t)lg.size();
    if (nv > 0) {
        /* Top three of the first sampled row, to tell a fixed spike in the distribution from a
         * sampler that ignores it. */
        int64_t i0 = 0, i1 = 0, i2 = 0;
        for (int64_t i = 1; i < nv; ++i) {
            if (lg[(size_t)i] > lg[(size_t)i0])      { i2 = i1; i1 = i0; i0 = i; }
            else if (lg[(size_t)i] > lg[(size_t)i1]) { i2 = i1; i1 = i; }
            else if (lg[(size_t)i] > lg[(size_t)i2]) { i2 = i; }
        }
        double sum = 0, amax = 0;
        for (int64_t i = 0; i < nv; ++i) { sum += lg[(size_t)i]; amax = std::max(amax, (double)std::fabs(lg[(size_t)i])); }
        RAD_TRACE("step %d logits: top %lld=%.4f  %lld=%.4f  %lld=%.4f   mean %.4f  amax %.4f",
                  b->step, (long long)i0, (double)lg[(size_t)i0], (long long)i1,
                  (double)lg[(size_t)i1], (long long)i2, (double)lg[(size_t)i2],
                  sum / (double)nv, amax);
    }

    for (size_t i = 0; i < plan.e.size(); ++i) {
        if (so.first_row[i] < 0) continue;
        const StepEntry& e = plan.e[i];

        if (e.n_spec > 0) {
            /* Accept draft[k] when it equals the token the target itself drew at position k. This
             * is exact at any temperature without rejection sampling or probability planes,
             * because the sampler gives every verified position its own RNG coordinate
             * (`p.pos = n_out + k`, sampler.cpp): y_k is the target's own draw at that output
             * position, and each later token is conditioned on a prefix accepted only because it
             * matched. The output is a draw from the target.
             *
             * It is not byte-identical to non-speculative decoding above temperature 0: a verify
             * step computes 1 + n_spec rows and split-K depends on M, so logits differ slightly
             * and a pick near a CDF boundary can flip. Greedy output matches exactly; both are
             * deterministic.
             *
             * The cost is a lower acceptance rate than rejection sampling (P(y == x) instead of
             * min(1, p/q)). `so.rows` holds the sampled tokens (the argmax at temperature 0). */
            if (!e.req) continue;
            int32_t out[RAD_SCHED_MAX_SPEC + 1] = { 0 };
            int32_t acc = 0;
            /* A tree step verifies every proposal as a tree (a chain one as the chain-shaped
             * tree), as the card's acceptance does; `path` names the accepted nodes. */
            int32_t path[RAD_SCHED_MAX_SPEC] = { 0 };
            const bool tree = plan.spec_is_tree;
            if (tree)
                RAD_TRY(accept_tree(e.draft, e.draft_parent, e.n_spec,
                                    &so.rows[(size_t)so.first_row[i]], out, path, &acc));
            else
                RAD_TRY(accept_greedy(e.draft, e.n_spec, &so.rows[(size_t)so.first_row[i]], out,
                                      &acc));

            /* Cut at the first model EOG first to match device ADV_ACCEPT (which checks only
             * global vocab_->eog()), recording card_acc/card_token for drafter parity verification.
             * Then apply host-only per-request stop_token_ids truncation for active requests once
             * min_tokens is satisfied so a matched draft stop token ends the request cleanly
             * without tripping card/host parity or prematurely cutting before min_tokens. */
            auto is_eog = [&](int32_t t) { return vocab_ && vocab_->is_eog(t); };
            acc = accept_cut_at_eog(out, acc, is_eog);
            so.card_acc[i]   = acc;
            so.card_token[i] = out[acc];

            bool stop_hit = false;
            if (e.req && !e.req->sp.stop_token_ids.empty() && sched_.running(e.seq)) {
                acc = accept_cut_at_stop_ids(out, acc, (int64_t)e.req->output.size(),
                                             (int64_t)e.req->sp.min_tokens,
                                             e.req->sp.stop_token_ids.data(),
                                             e.req->sp.stop_token_ids.size(), &stop_hit);
            }

            so.accepted[i] = acc;
            so.token[i]    = out[acc];
            so.eos[i]      = (is_eog(so.token[i]) || stop_hit) ? 1 : 0;
            if (tree) {
                if (so.path.empty()) so.path.assign(plan.e.size() * RAD_SCHED_MAX_SPEC, 0);
                for (int32_t t = 0; t < acc; ++t) so.path[i * RAD_SCHED_MAX_SPEC + t] = path[t];
            }
            /* Each emitted token's logprobs come from its own row, the distribution it was drawn
             * from: on a tree, the row of the node it follows. They are filed as the entry's j-th
             * emitted token (StepResult::lp), whichever row they came from. */
            if (e.req && e.req->sp.n_probs >= 0)
                for (int32_t j = 0; j <= acc; ++j) {
                    const int32_t from = tree && j > 0 ? path[j - 1] : j;
                    RAD_TRY(row_logprobs(so, so.first_row[i] + from, out[j],
                                         so.first_row[i] + j));
                }
            /* Advance the grammar over every emitted token, accepted drafts included, up to the
             * truncated `acc`, so it sees exactly what the client sees. */
            if (e.req)
                for (auto& rk : ranks_)
                    for (int32_t j = 0; j <= acc && !seam_follower(rk->index); ++j) {
                        const int as = rk->sampler.accept_token(e.req->id, out[j]);
                        /* A parse that outgrew the grammar's bounds fails the request at its next
                         * mask; not an engine defect. */
                        if (as == RAD_E_FULL || as == RAD_E_NOMEM)
                            RAD_WARN("engine: req %llu: its grammar's parse outgrew the bounds a "
                                     "grammar may use at token %d; the request fails at its next "
                                     "step", (unsigned long long)e.req->id, out[j]);
                        else if (as < 0)
                            RAD_ERR("engine: req %llu emitted token %d (position %d of %d "
                                    "accepted, n_spec %d) that its grammar forbids -- the mask and "
                                    "the pick disagree. The same condition on the speculative WALK "
                                    "is expected and is a debug line in gbnf.cpp; only this one, "
                                    "on an ACCEPTED token, is a defect.",
                                    (unsigned long long)e.req->id, out[j], j, acc, e.n_spec);
                    }
            continue;
        }
        so.token[i]      = so.rows[(size_t)so.first_row[i]];
        so.card_acc[i]   = 0;
        so.card_token[i] = so.token[i];
        {
            bool is_stop = vocab_ && vocab_->is_eog(so.token[i]);
            if (!is_stop && e.req && !e.req->sp.stop_token_ids.empty() &&
                sched_.running(e.seq) &&
                (int64_t)e.req->output.size() >= (int64_t)e.req->sp.min_tokens) {
                for (int32_t sid : e.req->sp.stop_token_ids)
                    if (sid == so.token[i]) { is_stop = true; break; }
            }
            so.eos[i] = is_stop ? 1 : 0;
        }
        if (e.req && e.req->sp.n_probs >= 0)
            RAD_TRY(row_logprobs(so, so.first_row[i], so.token[i]));
        /* Advance the grammar on every rank: each builds the mask for its own vocabulary shard from
         * its own automaton. */
        if (e.req)
            for (auto& rk : ranks_)
                if (!seam_follower(rk->index)) rk->sampler.accept_token(e.req->id, so.token[i]);
    }

    /* Update may_speculate here, because a lazy grammar becomes constraining inside accept_token
     * above; a stale value would give a constrained request a draft the sampler refuses. */
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        if (!e.req) continue;
        Request* r = const_cast<Request*>(e.req);
        r->may_speculate = ranks_[0]->sampler.allows_speculation(r->id);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the KV loan */
/* The only place the boundary between the KV cache and the expert slab moves.
 *
 * The budget divides the card once at startup, so an unused KV block is VRAM no expert can use.
 * The cache therefore lends what it does not hold at addresses it already owns: no allocation,
 * mapping or driver call. There is exactly one lender, so the same memory is never in two pools.
 *
 * The order is the safety argument:
 *
 *   1. the cache reports what it can spare (above its highest held block, less its buffer);
 *   2. the cache's mark is set to the larger of that and what any rank's slab actually holds, so
 *      a shrink completes only as units leave the slots;
 *   3. only then are the slabs told the offer, which they fill into or drain out of.
 *
 * A request that cannot wait for a shrink takes the blocks at once through a callback into every
 * slab (KVManager::set_reclaim, installed in start()). */
void Engine::loan_tick(bool idle) {
    if (!lending_) return;
    const uint64_t now = rad_mono_ns();
    if (now - loan_last_ns_ < 100000000ull) return;    /* 100 ms */
    loan_last_ns_ = now;

    /* Under the scheduler's lock: the loan moves rank 0's live mark and free count, which an HTTP
     * thread's cancel changes and /metrics reads under that lock. */
    const auto lk = sched_.hold();
    Rank& lead = *ranks_[0];

    /* tier_tick has already released every entry whose host copy landed, so `spare` counts
     * finished conversations. The loan grows only in steps of at least a prefill chunk, so small
     * fluctuations do not move the boundary; it shrinks at once, the cache regaining blocks as the
     * slabs vacate them. */
    const int64_t cur   = lead.kv.loan_tokens();
    const int64_t spare = lead.kv.spare_tokens();
    const int64_t chunk = std::max<int64_t>(cfg_.max_tok, 1);
    int64_t offer = cur;
    if (spare < cur || (spare >= cur + chunk && (idle || !sched_.prefill_active_locked()))) offer = spare;
    int64_t held = 0;
    for (auto& r : ranks_) held = std::max(held, r->mover.loan_held(Mover::kLendKV));
    /* PPC-1: the other cards' slabs, as far as their posts can be trusted (ppc/loan.h). */
    if (ppc_) held = std::max(held, ppc_loan_held(cur));

    /* The cache moves first when the loan grows, the slabs first when it shrinks, so no block is
     * ever both a cache block and a slab slot. */
    if (lead.kv.set_loan(std::max(offer, held)) < 0) {
        RAD_ERR("kv loan: the cache refused a loan of %lld tokens it said it could spare; lending "
                "stops", (long long)std::max(offer, held));
        lending_ = false;
        return;
    }
    if (ppc_) {
        loan_.make(offer);
        ++loan_log_.offers;
        if (idle) ++loan_log_.fills;
    }
    if (ppc_ && idle) seam_idle();
    for (size_t i = 1; i < ranks_.size(); ++i) (void)ranks_[i]->kv.follow(lead.kv);
    for (auto& r : ranks_) {
        if (rad_dev_set(r->device) < 0) continue;
        (void)r->mover.set_loan(Mover::kLendKV, offer);
        if (ppc_) loan_log_.most_held = std::max(loan_log_.most_held, r->mover.loan_held(Mover::kLendKV));
        if (idle) {
            const int st = r->mover.idle_tick(&r->heat);
            /* Brilliance (0.4.0): with the device layer's reason (the HIP call and error) and the
             * card; the failing call itself is named by the mover's E line just before. */
            if (st < 0) {
                const char* why = rad_dev_last_error();
                RAD_WARN("rank %d (device %d): filling the lent slots while idle: %s%s%s",
                         r->index, r->device, rad_strerror(st), why && *why ? ": " : "",
                         why && *why ? why : "");
            }
        }
    }
    (void)rad_dev_set(ranks_[0]->device);
}

/* ------------------------------------------------------------------ the arena's level */
/* Pick the step's arena level and how much of the arena the slab may keep. A step's rows are its
 * tokens or, for the drafter's passes, one per drafted position per sequence; the smallest level
 * serving that many is used, else the full plan, which lends nothing.
 *
 * If the level needs memory the slab holds, it is reclaimed synchronously before the step: units
 * in those slots revert to their host copies (an address change, not a copy) and both streams
 * that can read a slot are drained. A prefill pays this on its first chunk only, since the loan
 * does not regrow until steps have been small for a while (arena_tick). */
/* One rank's share of arena_step: the reclaim from the expert slab, the level, the stager's ring
 * and its next-prefill hint. `rows` is the level's rows (arena_last_). */
int Engine::arena_on(Rank& rk, int level, int64_t rows, bool more, int32_t first_layer,
                     int64_t n_tok) {
    Rank* const r = &rk;
    const int64_t allow = r->arena_lent[(size_t)level];
    if (r->mover.loan(Mover::kLendArena) > allow ||
        r->mover.loan_held(Mover::kLendArena) > allow) {
        RAD_TRY(rad_dev_set(r->device));
        const int st = r->mover.reclaim(Mover::kLendArena, allow, &r->heat);
        if (st < 0) {
            RAD_ERR("rank %d: taking the arena back from the expert slab for a %lld-token step: "
                    "%s", r->index, (long long)n_tok, rad_strerror(st));
            return st;
        }
    }
    RAD_TRY(r->ctx.set_level(level));
    /* The full plan lends nothing, so its top (the staging region) is the step's ring; the
     * span's shared level keeps a place of its own for it (stager.h); every other level
     * lends both. */
    char* const ring = level == 0 ? r->stager.ring_full()
                     : rows == arena_span_rows_ && r->arena_low_off >= 0
                           ? r->stager.ring_low() : nullptr;
    r->stager.set_ring(ring);
    /* The next step's first layers go ahead only from the full plan, into the region at the
     * top that no level's buffers use. At the shared level the ring is memory the full plan
     * computes in, and a copy still going there when such a step starts would race it; a
     * pass's own copies are behind its own ops, which wait for them. */
    r->stager.set_next_prefill(more && level == 0, first_layer);
    return RAD_OK;
}

int Engine::arena_step(const RadBatch* b, bool ahead) {
    if (arena_rows_.size() <= 1 || !b) return RAD_OK;
    /* An encoder pass needs the full plan: its activations are sized by the pass, and a plugin
     * declares them small under shape_probe. */
    const int64_t per_seq = std::max<int64_t>(1 + std::max(cfg_.n_spec, 0), drafter_.block);
    const int64_t need = b->enc ? INT64_MAX : std::max<int64_t>(
        b->n_tok, (int64_t)b->n_seq * per_seq);
    /* Brilliance: BRILLIANCE_STAGE_MIN_TOKENS (engine_bringup.cpp): a trunk prompt step at or past
     * it runs at the full plan, which lends nothing, so its top is the stager's ring. */
    const bool force_full = stage_min_tok_ > 0 && !b->enc && b->draft_pass == 0 &&
                            b->phase != RAD_PHASE_DECODE && b->n_tok >= stage_min_tok_;
    const int level = force_full ? 0 : arena_level(need);
    const uint64_t now = rad_mono_ns();
    arena_last_ = arena_rows_[(size_t)level];
    if (arena_last_ >= arena_floor_) { arena_floor_ = arena_last_; arena_floor_ns_ = now; }
    /* Whether the step after this one continues a prompt, so the stager stages its first layers at
     * this step's end. Released normally, `b` is the step about to run and the scheduler holds its
     * plan; issued ahead, `b` is the step issued ahead and its plan is the one the scheduler plans
     * for it (`plan_next_`). Either way the question is whether that plan leaves a chunk, which is
     * nothing to stage when the hold follows it. */
    const bool more = b->phase != RAD_PHASE_DECODE && sched_.prefill_continues(ahead);
    /* Inside a chunk group the next pass starts at its slice's first layer (S-02); 0 everywhere
     * else, a whole trunk. */
    const int32_t first_layer = more ? sched_.next_prefill_first_layer(ahead) : 0;
    for (auto& r : ranks_) {
        if (seam_follower(r->index)) continue;
        RAD_TRY(arena_on(*r, level, arena_last_, more, first_layer, b->n_tok));
    }
    if (seam_) {
        ppc::SecArena a{};
        a.level = level;
        a.first_layer = first_layer;
        a.rows = arena_last_;
        a.n_tok = b->n_tok;
        a.more = more ? 1u : 0u;
        a.lend = arena_level(arena_floor_);
        for (size_t g = 1; g < seam_links_.size(); ++g) seam_links_[g]->pending.arena(a);
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    return RAD_OK;
}

/* Starts the planned tier copy on every rank's transfer stream; a rank that fails to start keeps
 * its error in copy_st. */
void Engine::issue_planned_copy(TierPump& P) {
    std::lock_guard<std::mutex> tlk(tierx_mu_);
    P.copy_st.assign(seam_world(), 0);
    if (ppc_) {
        ++tier_copy_no_;
        if (const int st = ppc_tier_send(ppc::kSecTierCopy, P.copy, P.copy.size(), tier_copy_no_,
                                         false); st < 0) {
            std::fill(P.copy_st.begin(), P.copy_st.end(), st);
            return;
        }
    }
    for (size_t i = 0; i < ranks_.size(); ++i) {
        const int st = ranks_[i]->tierx.issue_copy(P.copy, ranks_[i]->ctx.stream());
        if (st < 0) P.copy_st[i] = st;
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
}

int Engine::arena_level(int64_t rows) const { return arena_level_for(arena_rows_, rows); }

/* The arena loan grows only after large steps stop. A prefill is chunks with decode steps between,
 * and lending after every chunk would refill and recall the slab each time. So the floor (the
 * largest step seen) holds for two seconds after it was last reached, then falls to the latest
 * step's size. */
void Engine::arena_tick(uint64_t now_ns) {
    if (arena_rows_.size() <= 1) return;
    if (arena_last_ < arena_floor_ && now_ns - arena_floor_ns_ > 2000000000ull) {
        arena_floor_ = arena_last_;
        arena_floor_ns_ = now_ns;
    }
    const int level = arena_level(arena_floor_);
    for (auto& r : ranks_) arena_lend(*r, level);
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
}

void Engine::arena_lend(Rank& r, int level) {
    const int64_t want = r.arena_lent[(size_t)level];
    if (want <= r.mover.loan(Mover::kLendArena)) return;
    if (rad_dev_set(r.device) < 0) return;
    (void)r.mover.set_loan(Mover::kLendArena, want);
}

/* ------------------------------------------------------------------ the idle-tier tick */
/* Poll the in-flight async host-tier restore under the scheduler lock and rebind its blocks once
 * every rank's transfer event signals. Returns true when the restore transitions to finished. */
bool Engine::poll_restore_locked() {
    if (!pump_ || !pump_->restore_active.load(std::memory_order_relaxed) ||
        ranks_.empty() || !ranks_[0]->tierx.enabled())
        return false;
    TierPump& P = *pump_;
    TierPump::PendingRestore& R = P.restore;
    Rank& lead = *ranks_[0];
    bool all = true, all_ok = true;
    uint32_t back = (uint32_t)R.jobs.size();
    for (size_t i = 0; i < R.rank_st.size(); ++i) {
        if (R.rank_st[i] == 0) {
            R.rank_st[i] = tier_restore_state(i, &back);
            if (R.rank_st[i] > 0 && back < R.enqueued_ok.size())
                std::fill(R.enqueued_ok.begin() + back, R.enqueued_ok.end(), 0);
        }
        if (R.rank_st[i] == 0) all = false;
        else if (R.rank_st[i] < 0) all_ok = false;
    }
    if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
    const uint64_t now = rad_mono_ns();
    if (!all) {
        if (R.rank_st[0] != 0) ppc_tier_nudge(now);
        return false;
    }

    std::vector<char> final_ok(R.jobs.size(), 0);
    for (size_t i = 0; i < R.jobs.size(); ++i)
        final_ok[i] = (all_ok && i < R.enqueued_ok.size() && R.enqueued_ok[i]) ? 1 : 0;

    RestoreResult final_res = all_ok ? R.plan_res : RestoreResult::Cut;
    std::vector<BlockHash> held_keys;
    const int rep = report_tier_jobs(R.jobs, final_ok, now);
    if (rep < 0) {
        final_res = RestoreResult::Cut;
    } else {
        PrefixCache& pc = lead.prefix;
        const std::vector<int32_t>& cg = pc.entry_groups();
        held_keys.reserve(R.jobs.size());
        bool drained = false;
        for (size_t i = 0; i < R.jobs.size(); ++i) {
            TierJob& j = R.jobs[i];
            if (!final_ok[i]) { final_res = RestoreResult::Cut; continue; }
            const int rb = pc.rebind(j.key, j.blocks);
            if (rb == RAD_OK) {
                held_keys.push_back(j.key);
            } else if (rb == RAD_E_STATE) {
                /* Key was republished in VRAM by another sequence while the restore was in flight:
                 * release our redundant reservations and keep the live reborn tier record intact. */
                if (!drained) {
                    if (drain_tier_streams() < 0) { final_res = RestoreResult::Cut; break; }
                    drained = true;
                }
                for (size_t k = 0; k < cg.size() && k < j.blocks.size(); ++k)
                    if (j.blocks[k] >= 0) lead.kv.release_block(cg[k], j.blocks[k]);
                held_keys.push_back(j.key);
            } else {
                /* No entry to land in: release the reserved blocks and forget the tier record,
                 * which would otherwise release them later from under their next owner. */
                if (!drained) {
                    if (drain_tier_streams() < 0) { final_res = RestoreResult::Cut; break; }
                    drained = true;
                }
                for (size_t k = 0; k < cg.size() && k < j.blocks.size(); ++k)
                    if (j.blocks[k] >= 0) lead.kv.release_block(cg[k], j.blocks[k]);
                lead.tiers.forget(j.key);
            }
        }
    }
    lead.tiers.note_restore((int64_t)(now - R.t0_ns));
    const uint64_t done_id = R.req_id;
    const bool cancelled = R.cancelled;
    std::vector<uint64_t> waiters = std::move(R.waiters);
    P.restore = {};
    P.restore_active.store(false, std::memory_order_release);
    if (!cancelled) {
        if (!held_keys.empty()) lead.prefix.hold_keys(done_id, held_keys);
        P.restore_done[done_id] = final_res;
        P.restore_completed_ids.push_back(done_id);
    }
    /* Always release secondary warm waiters so Scheduler::step() clears their restoring bit
     * even if admission is capped or the primary request was cancelled mid-restore. */
    for (uint64_t wid : waiters) P.restore_completed_ids.push_back(wid);
    return true;
}

/* Runs every iteration, busy or idle. A host copy is reported once its event signals, so the
 * first tick after it lands collects it and hands out the next; a slower clock would only delay
 * releasing a finished conversation's VRAM. When the host tier has refused a copy for lack of
 * arena room, room is made at once.
 *
 * The scheduler's lock covers only the bookkeeping (planning and reporting touch rank 0's
 * manager, the prefix cache and the index an HTTP cancel changes). Issuing and polling touch none
 * of that, and a transfer's records stay pending while it is out. */
void Engine::tier_tick() {
    Rank& lead = *ranks_[0];
    if (!pump_ || !lead.tierx.enabled()) {
        /* A prefill-only request on an engine with no transfer to copy it out with: no server of
         * this tree sends one (parcel_take hands out nothing here), but one that came some other
         * way would wait for a copy that never starts. */
        if (sched_.exporting() > 0 || sched_.exports_pending() > 0) {
            export_due_.clear();
            sched_.take_exports(&export_due_);
            for (const Scheduler::ExportDue& d : export_due_)
                sched_.finish_export(d.id, d.gen, RAD_E_UNSUPPORTED, true, d.is_final,
                                     /*copy_owned=*/false);
            export_due_.clear();
        }
        return;
    }
    if (p2p_stream_sink_ && p2p_stream_sink_->pending()) drain_stream_imports();
    if (!p2p_snap_pending_.empty()) {
        const auto lk = sched_.hold();
        poll_p2p_snaps_locked();
    }

    TierPump& P = *pump_;
    const uint64_t now = rad_mono_ns();

    /* ---- an async restore that has landed on every rank is rebound (--tier-restore async) --- */
    bool restore_landed = false;
    if (P.restore_active.load(std::memory_order_acquire)) {
        const auto lk = sched_.hold();
        restore_landed = poll_restore_locked();
    }
    if (restore_landed) sched_.wake();

    auto finish_idle_copy = [&](bool wait) -> int {
        if (P.copy.empty()) return RAD_OK;
        bool all = true, good = true;
        for (size_t i = 0; i < P.copy_st.size(); ++i) {
            if (P.copy_st[i] == 0) P.copy_st[i] = tier_copy_state(i, wait);
            if (P.copy_st[i] == 0) all = false;
            else if (P.copy_st[i] < 0) good = false;
        }
        if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
        if (!all) {
            if (P.copy_st[0] != 0) ppc_tier_nudge(now);
            return RAD_OK;
        }
        if (lead.tierx.verifying_replicated()) {
            for (size_t i = 1; i < ranks_.size(); ++i)
                for (const TierJob& j : P.copy) {
                    uint64_t sum = 0;
                    if (ranks_[i]->tierx.take_replicated_sum(j.key, &sum) && good &&
                        !lead.tiers.doomed(j.key))
                        (void)lead.tierx.verify_replicated(j, (int)i, sum);
                }
        }
        const std::vector<char> ok(P.copy.size(), good ? 1 : 0);
        int st = RAD_OK;
        {
            const auto lk = sched_.hold();
            st = report_tier_jobs(P.copy, ok, now);
        }
        P.copy.clear();
        return st;
    };

    /* ---- prefill-only requests (and streaming chunks) handed off to async export_thread_ ---- */
    if (sched_.exports_pending() > 0) {
        /* If an idle writeback is currently using tierx, finish & report it right here so
         * export_thread_ takes exclusive ownership of tierx copy-out with zero lock contention. */
        if (export_inflight_.load(std::memory_order_acquire) == 0) (void)finish_idle_copy(true);
        export_pump_start();
        export_due_.clear();
        sched_.take_exports(&export_due_);
        std::vector<Export> batch;
        for (Scheduler::ExportDue& d : export_due_) {
            int snap_err = RAD_OK;
            bool snap_queued = false;
            if (d.is_final && d.parcel && d.parcel->snap_slot >= 0) {
                const auto lk = sched_.hold();
                if (sched_.export_live_locked(d.id, d.gen, /*is_final=*/true)) {
                    d.parcel->has_snapshot = false;
                    if (!state_slots_of(d.id, &ckpt_slots_) ||
                        (lead.kv.has_window_snapshot() &&
                         !lead.kv.window_rows(d.id, d.parcel->n_tokens, &ckpt_win_))) {
                        snap_err = RAD_E_STATE;
                    } else if (!sched_.begin_export_snap_locked(d.id, d.gen)) {
                        snap_err = RAD_E_STATE;
                    } else {
                        /* Pin live state/window slots before queuing async GPU snapshot copies on
                         * ctx.stream() so concurrent cancel/preemption cannot recycle them before
                         * export_thread_ fences the snapshot. Mark snap_queued now so every exit
                         * path in export_run_one() releases the pin cleanly. */
                        snap_queued = true;
                        int32_t ps = -1;
                        if (d.parcel->is_p2p() && d.parcel->p2p_arena &&
                            d.parcel->p2p_arena->snaps_enabled())
                            ps = d.parcel->p2p_arena->alloc_snap();
                        if (ps >= 0) {
                            d.parcel->p2p_snap_slot.store(ps, std::memory_order_release);
                            const bool exact = parcel_layout_.geom_matches(d.parcel->p2p_target_layout);
                            for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                                auto& rk = ranks_[ri];
                                if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                                snap_queued = true;
                                snap_err = exact
                                    ? rk->kv.checkpoint_save_to_raw(
                                          ckpt_slots_.data(), (int)ckpt_slots_.size(),
                                          d.parcel->p2p_arena->snap_at((int)ri, ps),
                                          rk->ctx.stream(), &ckpt_win_)
                                    : rk->kv.checkpoint_save_to_p2p_sliced(
                                          ckpt_slots_.data(), (int)ckpt_slots_.size(), (int32_t)ri,
                                          parcel_layout_, d.parcel->p2p_target_layout,
                                          *d.parcel->p2p_arena, ps, rk->ctx.stream(), &ckpt_win_);
                                if (snap_err < 0) break;
                            }
                            if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
                            if (snap_err == RAD_OK) {
                                d.parcel->has_snapshot = true;
                                d.parcel->p2p_snap_ready = true;
                            }
                        } else {
                            for (auto& rk : ranks_) {
                                if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                                snap_queued = true;
                                snap_err = rk->kv.checkpoint_save_to(ckpt_slots_.data(),
                                                                     (int)ckpt_slots_.size(),
                                                                     d.parcel->snapshot(),
                                                                     rk->ctx.stream(), &ckpt_win_);
                                if (snap_err < 0) break;
                            }
                            if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
                            if (snap_err == RAD_OK) d.parcel->has_snapshot = true;
                        }
                    }
                }
            }
            /* Record per-rank completion events on ctx.stream() right here on step_loop (after
             * the chunk compute and any final snapshot save) so export_thread_ never touches
             * ctx.stream(). */
            std::shared_ptr<ExportEvents> evs;
            {
                std::lock_guard<std::mutex> qlk(export_q_mu_);
                if (!export_ev_pool_.empty()) {
                    evs = std::move(export_ev_pool_.back());
                    export_ev_pool_.pop_back();
                }
            }
            if (!evs) {
                evs = std::make_shared<ExportEvents>();
                evs->ev.assign(ranks_.size(), nullptr);
                evs->dev.assign(ranks_.size(), -1);
                for (size_t i = 0; i < ranks_.size(); ++i) {
                    evs->dev[i] = ranks_[i]->device;
                    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[i]->device);
                    if (rad_event_create(&evs->ev[i]) != RAD_OK) {
                        evs->ev[i] = nullptr;
                        if (snap_err == RAD_OK) snap_err = RAD_E_DEVICE;
                    }
                }
            }
            evs->incomplete = false;
            for (size_t i = 0; i < ranks_.size(); ++i) {
                if (ranks_.size() > 1) (void)rad_dev_set(ranks_[i]->device);
                if (!evs->ev[i] || rad_event_record(evs->ev[i], ranks_[i]->ctx.stream()) != RAD_OK) {
                    if (snap_err == RAD_OK) snap_err = RAD_E_DEVICE;
                    if (ranks_[i]->ctx.quiesce() < 0) evs->incomplete = true;
                }
            }
            if (ranks_.size() > 1) (void)rad_dev_set(lead.device);

            int64_t cur = d.from_entry;
            if (d.parcel && d.parcel->p2p_streaming && d.parcel->p2p_arena) {
                const int64_t cap = d.parcel->p2p_arena->capacity_slots();
                /* Cap sub-chunks at cap/4 (when cap >= 8) so multiple DP prefill producers share
                 * one decode P2P ring simultaneously without backpressure stalls. */
                const int64_t ring_share = cap >= 8 ? (cap / 4) : std::max<int64_t>(1, cap / 2);
                const int64_t max_sub = std::min<int64_t>(ring_share,
                                                          std::max<int64_t>(1, P.max_copy));
                while (d.to_entry - cur > max_sub) {
                    Export x;
                    x.id = d.id; x.gen = d.gen; x.parcel = d.parcel;
                    x.from_entry = cur; x.to_entry = cur + max_sub;
                    x.is_final = false; x.ready_ev = evs; x.t0 = now;
                    batch.push_back(std::move(x));
                    cur += max_sub;
                }
            }
            Export x;
            x.id = d.id; x.gen = d.gen; x.parcel = std::move(d.parcel);
            x.from_entry = cur; x.to_entry = d.to_entry;
            x.is_final = d.is_final; x.snap_queued = snap_queued; x.snap_err = snap_err;
            x.ready_ev = std::move(evs); x.t0 = now;
            batch.push_back(std::move(x));
        }
        if (!batch.empty()) {
            {
                std::lock_guard<std::mutex> qlk(export_q_mu_);
                export_inflight_.fetch_add((int64_t)batch.size(), std::memory_order_acq_rel);
                for (Export& x : batch) export_q_.push_back(std::move(x));
            }
            export_q_cv_.notify_one();
        }
    }

    /* While export_thread_ owns tierx for handoff exports, skip idle writebacks on step_loop. */
    if (export_inflight_.load(std::memory_order_acquire) == 0) {
        if (finish_idle_copy(false) < 0) return;

        /* ---- the next idle writeback copy -------------------------------------------------- */
        if (P.copy.empty() && !P.restore_active.load(std::memory_order_acquire) &&
            lead.tiers.writeback_waiting()) {
            {
                const auto lk = sched_.hold();
                lead.tiers.plan_writeback(P.max_copy, &P.copy);
            }
            if (!P.copy.empty()) issue_planned_copy(P);
        }
    }

    /* ---- what is not live leaves VRAM -------------------------------------------------------- */
    /* Release an entry once its host copy has landed, if the expert slab can use the blocks; a
     * later turn restores it with a copy. Otherwise (no lending, or the loan already covers every
     * slab slot) it stays in VRAM, and a request needing room takes it through trim. Snapshots
     * are already in host memory. Stragglers with no host copy coming go too (PrefixCache::
     * drop_clean): a few thousand such tokens near the top of the pool would otherwise hold the
     * whole loan at zero until the server restarts. Freshly rebound blocks are pinned via
     * PrefixCache::hold_keys until admission, so drop_clean skips only those while continuing to
     * release unrelated clean entries; skip only while an async restore is actively in flight. */
    if (lending_) {
        int64_t ceiling = 0;
        for (auto& r : ranks_) ceiling = std::max(ceiling, r->mover.loan_ceiling(Mover::kLendKV));
        const auto lk = sched_.hold();
        if (!P.restore_active.load(std::memory_order_acquire) &&
            lead.kv.loan_tokens() < ceiling)
            (void)lead.prefix.drop_clean(ceiling);
    }

    /* ---- capacity ---------------------------------------------------------------------------- */
    /* When the host arena refused copies, drop host-only entries worth less than them to make
     * room (IdleTiers::plan). Drops move no bytes, so the plan is reported at once. */
    if (lead.tiers.starved()) {
        std::vector<TierJob> jobs;
        lead.tiers.plan(P.slow_budget, &jobs);
        if (!jobs.empty()) {
            const std::vector<char> ok(jobs.size(), 1);
            const auto lk = sched_.hold();
            if (report_tier_jobs(jobs, ok, now) < 0) return;
        }
    }
}

void Engine::expire_tick(uint64_t now_ns) {
    if (cfg_.prefix_cache_ttl <= 0 || now_ns - expire_last_ns_ < 1000000000ull) return;
    expire_last_ns_ = now_ns;
    /* --prefix-cache-ttl-stop: normal expiry still discards older entries; only the last cached
     * entry is kept, and the fleet stops the idle model gracefully so --prefix-cache-save keeps
     * it. Without that switch the last entry expires like every other one. */
    PrefixCache& pc = ranks_[0]->prefix;
    if (!pc.enabled()) {
        prefix_ttl_stop_pending_.store(false, std::memory_order_release);
        return;
    }
    const auto lk = sched_.hold();
    bool stopped = false;
    (void)pc.expire(now_ns, (uint64_t)cfg_.prefix_cache_ttl * 1000000000ull,
                    cfg_.prefix_cache_ttl_stop, &stopped);
    prefix_ttl_stop_pending_.store(stopped, std::memory_order_release);
}

bool Engine::flush_copies() {
    if (!pump_ || !ranks_[0]->tierx.enabled()) return false;
    if (export_inflight_.load(std::memory_order_acquire) > 0) return false;
    TierPump& P = *pump_;
    const bool restoring = P.restore_active.load(std::memory_order_acquire);
    /* Copies and restores share each rank's transfer stream. If an async restore is active, still
     * land any copy already enqueued ahead of it (ev_copy_ was recorded before issue_restore()),
     * but never plan or issue new writebacks until the restore finishes. */
    if (restoring && P.copy.empty()) return false;
    if (!ppc_may_wait("a flush")) return false;
    Rank& lead = *ranks_[0];
    bool landed = false;
    const uint64_t t0 = rad_mono_ns();
    /* Counted only when something was in flight or waiting. */
    struct Note {
        IdleTiers& t; uint64_t t0; bool worked = false;
        ~Note() { if (worked) t.note_flush((int64_t)(rad_mono_ns() - t0)); }
    } note{lead.tiers, t0};
    /* Bounded: each round lands one batch of P.max_copy entries; a larger shortfall cannot be
     * relieved in one step. */
    for (int round = 0; round < 64; ++round) {
        if (P.copy.empty()) {
            if (restoring || !lead.tiers.writeback_waiting()) break;
            lead.tiers.plan_writeback(P.max_copy, &P.copy);
            if (P.copy.empty()) break;
            issue_planned_copy(P);
        }
        note.worked = true;
        bool good = true;
        if (ppc_) (void)ppc_tier_ask(ppc::kTierLandCopy, 0);
        for (size_t i = 0; i < P.copy_st.size(); ++i) {
            if (P.copy_st[i] == 0) P.copy_st[i] = tier_copy_state(i, true);
            if (P.copy_st[i] < 0) good = false;
        }
        if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
        const std::vector<char> ok(P.copy.size(), good ? 1 : 0);
        if (report_tier_jobs(P.copy, ok, rad_mono_ns()) < 0) return false;
        P.copy.clear();
        landed = landed || good;
    }
    return landed;
}

/* ------------------------------------------------------------------ --prefix-cache-save */
/* Everything that decides whether saved bytes still mean what they meant: the container (path,
 * size and change time, as table_share keys a file), the build, and the KV layout the slots were
 * cut from. Any release starts cold: a kernel change can round the KV differently. Empty when
 * the weights are not one file this can stat (a Hugging Face directory): then nothing is saved.
 *
 * prefix_file_base() is the stat+sidecar portion shared by all ranks of one job and by PPC and
 * one-process serving (no TP rank or KV geometry); expert history keys from that portion. */
std::string Engine::prefix_file_base() const {
#if defined(_WIN32)
    /* Brilliance: no realpath or st_mtim here; the absolute path and the last write to 100 ns
     * (win/os, os::full_path and os::file_size_mtime). */
    if (!file_) return std::string();
    const std::string real = rad::os::full_path(file_->path());
    int64_t f_size = 0, f_sec = 0, f_nsec = 0;
    if (!rad::os::file_size_mtime(real, &f_size, &f_sec, &f_nsec)) return std::string();
    std::string id = fmt("radiance %s; model %s %lld bytes, changed %lld.%09lld", RAD_VERSION,
                         real.c_str(), (long long)f_size, (long long)f_sec, (long long)f_nsec);
#else
    struct stat st{};
    char real[PATH_MAX];
    if (!file_ || !::realpath(file_->path(), real) || ::stat(real, &st) != 0) return std::string();
    std::string id = fmt("radiance %s; model %s %lld bytes, changed %lld.%09lld", RAD_VERSION, real,
                         (long long)st.st_size, (long long)st.st_mtim.tv_sec,
                         (long long)st.st_mtim.tv_nsec);
#endif
    if (side_) {
#if defined(_WIN32)
        const std::string sreal = os::full_path(side_->path());
        int64_t size = 0, sec = 0, nsec = 0;
        if (!os::file_size_mtime(sreal, &size, &sec, &nsec)) return {};
        id += fmt("; sidecar %s %lld bytes, changed %lld.%09lld", sreal.c_str(),
                  (long long)size, (long long)sec, (long long)nsec);
#else
        struct stat sst{};
        char sreal[PATH_MAX];
        if (!::realpath(side_->path(), sreal) || ::stat(sreal, &sst) != 0) return std::string();
        id += fmt("; sidecar %s %lld bytes, changed %lld.%09lld", sreal, (long long)sst.st_size,
                  (long long)sst.st_mtim.tv_sec, (long long)sst.st_mtim.tv_nsec);
#endif
    } else {
        id += "; sidecar none";
    }
    return id;
}

std::string Engine::prefix_file_identity() const {
    std::string id = prefix_file_base();
    if (id.empty()) return id;
    id += fmt("; %s %s; tp %d; kv %s, state %s, ckpt %s, rope %s; interval %lld; resume %s grid %lld; ck_disk %d",
              meta_.name ? meta_.name : "", meta_.quant ? meta_.quant : "", cfg_.tp,
              cfg_.kv_cache_dtype.c_str(), cfg_.state_cache_dtype.c_str(),
              cfg_.checkpoint_dtype.c_str(), cfg_.rope_scaling.c_str(),
              (long long)geo_.checkpoint_interval, cfg_.prefix_exact ? "exact" : "nearest",
              (long long)geo_.grid, ck_store_.disk_mode() ? 1 : 0);
    for (const KVGroupPlan& p : ranks_[0]->kv.plans())
        id += fmt("; %s kind %d dtype %u ck %u block %lld bytes %lld state %lld layers %lld",
                  p.name.c_str(), p.kind, (unsigned)p.dtype, (unsigned)p.ck_dtype,
                  (long long)p.block_size, (long long)p.bytes_per_block,
                  (long long)p.bytes_per_state, (long long)p.n_layers);
    if (ppc_) id += fmt("; process per card, rank %d", cfg_.ppc_rank);
    return id;
}

static void note_prefix_file(const char* did, const std::string& path,
                             const PrefixCache::FileStats& st, int64_t block, uint64_t t0) {
    RAD_INFO("prefix cache: %s %lld entries (%lld tokens), %lld snapshot(s) and %lld session(s), "
             "%s in %.1f s (%s)", did, (long long)st.entries, (long long)(st.entries * block),
             (long long)st.snapshots, (long long)st.sessions, humanb(st.bytes).c_str(),
             (double)(rad_mono_ns() - t0) * 1e-9, path.c_str());
}

void Engine::prefix_file_load() {
    if (cfg_.prefix_cache_save.empty() || ranks_.empty()) return;
    const std::string id = prefix_file_identity();
    if (id.empty()) {
        RAD_WARN("prefix cache: --prefix-cache-save needs a .rad container to tell a saved cache's "
                 "model by; it is off for %s", cfg_.model.c_str());
        return;
    }
    const uint64_t t0 = rad_mono_ns();
    PrefixCache::FileStats st;
    const auto lk = sched_.hold();   /* a session release from an HTTP thread waits */
    PrefixCache::SlotList where;
    const int rc = ranks_[0]->prefix.load(cfg_.prefix_cache_save, id, ck_store_.mem_arena(), &st, &where);
    if (ppc_leader() && rc == RAD_OK && st.entries + st.snapshots > 0) {
        int who = -1;
        int got = ppc_prefix_send(/*load=*/true, where);
        if (got >= 0) got = ppc_prefix_wait(&who);
        if (got < 0) {
            ranks_[0]->prefix.drop_loaded();
            RAD_WARN("prefix cache: rank %d could not load its share of %s; every rank starts cold",
                     who, cfg_.prefix_cache_save.c_str());
            return;
        }
    }
    if (rc == RAD_E_NOTFOUND) {
        RAD_INFO("prefix cache: no %s to load, starting cold", cfg_.prefix_cache_save.c_str());
    } else if (rc == RAD_OK) {
        note_prefix_file("loaded", cfg_.prefix_cache_save, st, ranks_[0]->prefix.block_size(), t0);
    } else if (rc != RAD_E_FORMAT) {
        RAD_WARN("prefix cache: reading %s failed (%s), starting cold",
                 cfg_.prefix_cache_save.c_str(), rad_strerror(rc));
    }
}

/* After the step loop and every rank thread have stopped: what is still waiting for a host copy
 * is copied first, so the last turns served are in the file too. */
void Engine::prefix_file_save() {
    if (cfg_.prefix_cache_save.empty() || ranks_.empty()) return;
    const std::string id = prefix_file_identity();
    if (id.empty()) return;
    std::lock_guard<std::mutex> save_lk(prefix_save_mu_);
    const uint64_t t0 = rad_mono_ns();
    if (rad_dev_set(ranks_[0]->device) < 0) return;
    const auto lk = sched_.hold();
    /* flush_copies lands at most 64 batches a call. */
    while (((pump_ && !pump_->copy.empty()) || ranks_[0]->tiers.writeback_waiting()) &&
           flush_copies()) {}
    PrefixCache::FileStats st;
    int rc = RAD_OK;
    if (ppc_leader()) {
        PrefixCache& pc = ranks_[0]->prefix;
        PrefixCache::SaveSnapshot snap;
        rc = pc.prepare_save(id, ck_store_.mem_arena(), &snap);
        if (rc >= 0) rc = ppc_prefix_send(/*load=*/false, PrefixCache::slot_list(snap));
        if (rc >= 0) rc = ppc_prefix_write(cfg_.prefix_cache_save, snap, &st);
        pc.finish_save(&snap, ck_store_.mem_arena());
    } else {
        rc = ranks_[0]->prefix.save(cfg_.prefix_cache_save, id, ck_store_.mem_arena(), &st);
    }
    if (rc == RAD_OK)
        note_prefix_file("saved", cfg_.prefix_cache_save, st, ranks_[0]->prefix.block_size(), t0);
    else if (rc == RAD_E_UNSUPPORTED)
        RAD_WARN("prefix cache: --prefix-cache-save without a host tier (--prefix-cache-mib) "
                 "saves nothing");
}

/* On-demand save from an HTTP thread (POST /admin/prefix-cache/save). Writes strictly to
 * the operator-configured --prefix-cache-save path; snapshots metadata and pins host/checkpoint
 * slots under a brief sched_.hold(), then performs disk I/O and fsync outside the scheduler lock
 * so multi-GB saves do not stall inference. */
int Engine::save_prefix_cache(const std::string& path, PrefixSaveStats* out, std::string* why) {
    if (!path.empty()) {
        if (why) *why = "client-supplied path is not permitted; configure --prefix-cache-save";
        return RAD_E_INVAL;
    }
    const std::string& target = cfg_.prefix_cache_save;
    if (target.empty()) {
        if (why) *why = "--prefix-cache-save is not configured";
        return RAD_E_INVAL;
    }
    if (ranks_.empty()) {
        if (why) *why = "engine has no active ranks";
        return RAD_E_UNSUPPORTED;
    }
    const std::string id = prefix_file_identity();
    if (id.empty()) {
        if (why) *why = "prefix cache save requires a .rad container to identify the model";
        return RAD_E_UNSUPPORTED;
    }
    std::unique_lock<std::mutex> save_lk(prefix_save_mu_, std::try_to_lock);
    if (!save_lk.owns_lock()) {
        if (why) *why = "a prefix cache save is already in progress";
        return RAD_E_STATE;
    }
    const uint64_t t0 = rad_mono_ns();
    PrefixCache::SaveSnapshot snap;
    PrefixCache::FileStats st;
    int rc = RAD_OK;
    int64_t block = 0;
    auto prepare = [&]() -> int {
        const auto lk = sched_.hold();
        block = ranks_[0]->prefix.block_size();
        /* Skip any P2P snapshot whose async D2H copy is still in flight so we never write partial
         * snapshot bytes. */
        std::unordered_set<int32_t> pending_ck;
        for (const auto& kv : p2p_snap_pending_) pending_ck.insert(kv.first);
        const int got = ranks_[0]->prefix.prepare_save(
            id, ck_store_.mem_arena(), &snap, pending_ck.empty() ? nullptr : &pending_ck);
        if (got < 0 || !ppc_leader()) return got;
        const int sent = ppc_prefix_send(/*load=*/false, PrefixCache::slot_list(snap));
        if (sent < 0) ranks_[0]->prefix.finish_save(&snap, ck_store_.mem_arena());
        return sent;
    };
    /* When memory-mode checkpoints are active on a serving engine, prepare inside run_quiet() so
     * every rank's asynchronous D2H checkpoint copy into ck_store_ has completed before pinning
     * and reading the host slots off-lock. */
    const bool stepping = serving_.load(std::memory_order_acquire) &&
                          !parked_.load(std::memory_order_acquire);
    if (ppc_leader() && !stepping) {   /* only the step loop's thread writes to the followers */
        if (why) *why = "engine is stopping or parking";
        return RAD_E_STATE;
    }
    if ((ck_store_.mem_arena() || ppc_leader()) && stepping) {
        rc = run_quiet(prepare);
        if (rc == RAD_E_STATE) {
            if (why) *why = "engine is stopping or parking";
            return rc;
        }
    } else {
        rc = prepare();
    }
    if (rc == RAD_OK) {
        struct UnpinGuard {
            Engine* eng;
            PrefixCache::SaveSnapshot* snap;
            ~UnpinGuard() {
                const auto lk = eng->sched_.hold();
                eng->ranks_[0]->prefix.finish_save(snap, eng->ck_store_.mem_arena());
            }
        } unpin{ this, &snap };
        rc = ppc_leader() ? ppc_prefix_write(target, snap, &st)
                          : PrefixCache::write_save(target, snap, &st);
    }
    if (rc == RAD_E_UNSUPPORTED) {
        if (why) *why = "prefix cache save requires a host tier (--prefix-cache-mib)";
        return rc;
    }
    if (rc < 0) {
        if (why) *why = fmt("writing %s failed (%s)", target.c_str(), rad_strerror(rc));
        return rc;
    }
    note_prefix_file("saved", target, st, block, t0);
    if (out) {
        out->path      = target;
        out->entries   = st.entries;
        out->tokens    = st.entries * block;
        out->snapshots = st.snapshots;
        out->sessions  = st.sessions;
        out->bytes     = st.bytes;
    }
    return RAD_OK;
}

/* Drop the sampler's per-request state for requests that reached a terminal state. The server
 * drains their text through the sink and calls reap(), which releases the Request; only the HTTP
 * thread knows when it has stopped writing. */
void Engine::drain_completed() {
    /* Taken, not read: HTTP cancels append to the list, and nothing else consumes it, so each id
     * is seen exactly once. */
    sched_.take_completed(&done_);
    for (uint64_t id : done_)
        for (auto& rk : ranks_)
            if (!seam_follower(rk->index)) rk->sampler.end_request(id);
}

/* Zero freshly assigned recurrent slots before the step that reads them. The manager records the
 * grab but cannot write (StateClear in core/mem/kv.h); the list is empty except on a sequence's
 * first step. Each rank clears by its own plan: the slot number is the scheduler's, but the state
 * size depends on the heads this rank holds, which can differ per rank (rad_arch.h
 * remainder_place). */
void Engine::clear_states_on(Rank& rk, int32_t group, int32_t slot) {
    const KVGroupPlan* gp = rk.kv.plan(group);
    if (!gp || !gp->stateful()) return;
    const int64_t bytes = gp->layer_bytes_per_state();
    for (int64_t l = 0; l < gp->n_layers; ++l)
        if (void* p = rk.kv.state_ptr(group, (int32_t)l, slot))
            rad_memset_async(p, 0, bytes, rk.ctx.stream());
}

void Engine::clear_fresh_states() {
    const std::vector<StateClear>& cl = ranks_[0]->kv.state_clears();
    for (const StateClear& c : cl)
        for (auto& rk : ranks_)
            if (!seam_follower(rk->index)) clear_states_on(*rk, c.group, c.slot);
    /* PPC-1: the followers clear the same slots by their own plans (CLEARS). */
    if (seam_ && !cl.empty()) {
        std::vector<ppc::SecClear> sc(cl.size());
        for (size_t k = 0; k < cl.size(); ++k) sc[k] = ppc::SecClear{ cl[k].group, cl[k].slot };
        for (size_t i = 1; i < seam_links_.size(); ++i)
            seam_links_[i]->pending.clears(sc.data(), sc.size());
    }
    ranks_[0]->kv.clear_state_clears();
}

/* The recurrent half of a prefix hit: its attention layers are in the blocks the hit adopted,
 * its state is in the snapshot's host slot, and the step that first reads it copies that in.
 * Enqueued on each rank's stream before the release that runs the step, so no synchronisation is
 * needed.
 *
 * Under the scheduler's lock, because an HTTP thread's cancel mutates the sequence table. */
int Engine::restore_hits(const StepPlan& plan, std::vector<uint64_t>& cancel) {
    bool any_restore = false;
    for (const StepEntry& e : plan.e) if (e.ckpt_restore >= 0) { any_restore = true; break; }
    if (!any_restore) return RAD_OK;
    /* One sequence's restore on every rank. 2.6.0: from the disk store's read handle (`rh`), or
     * from a handoff parcel's snapshot (p2p_snap_pending_) in place of the store's slot. */
    auto restore_one = [&](const StepEntry& e,
                           const CheckpointStore::RestoreHandle* rh) -> int {
        if (!state_slots_of(e.seq, &ckpt_slots_)) return RAD_OK;
        /* The window behind the hit, in the blocks admit_one seeded. */
        if (ranks_[0]->kv.has_window_snapshot() &&
            !ranks_[0]->kv.window_rows(e.seq, e.ctx_len, &ckpt_win_)) {
            RAD_ERR("sequence %llu: no window rows at %d to restore into",
                    (unsigned long long)e.seq, (int)e.ctx_len);
            return RAD_E_STATE;
        }
        auto pit = p2p_snap_pending_.find(e.ckpt_restore);
        const bool use_p2p_snap =
            pit != p2p_snap_pending_.end() && pit->second.parcel &&
            pit->second.parcel->p2p_arena &&
            pit->second.parcel->p2p_snap_slot.load(std::memory_order_acquire) >= 0;
        const int32_t p2p_slot = use_p2p_snap
            ? pit->second.parcel->p2p_snap_slot.load(std::memory_order_acquire)
            : -1;
        if (use_p2p_snap) import_hold_.push_back(pit->second.parcel);
        for (size_t ri = 0; ri < ranks_.size(); ++ri) {
            auto& rk = ranks_[ri];
            /* PPC-1: a follower restores its own shard from its record (RESTORES, below). */
            if (seam_follower(rk->index)) continue;
#if defined(_WIN32)
            brl::brt::CheckpointCopy copy;
#endif
            const int selected = ranks_.size() > 1 ? rad_dev_set(rk->device) : RAD_OK;
            int s = selected;
            if (s >= 0 && use_p2p_snap) {
                rad_dev_host_wrote();
                s = rk->kv.checkpoint_restore_from_raw(
                    ckpt_slots_.data(), (int)ckpt_slots_.size(),
                    pit->second.parcel->p2p_arena->snap_at((int)ri, p2p_slot),
                    rk->ctx.stream(), &ckpt_win_);
            } else if (s >= 0) {
                s = restore_on(*rk, ckpt_slots_.data(), (int)ckpt_slots_.size(), e.ckpt_restore,
                               &ckpt_win_, rh ? rh->ptr : nullptr);
            }
            if (s >= 0 && rh && !use_p2p_snap)
                s = ck_store_.record_restore_event(*rh, ri, rk->ctx.stream());
            if (s < 0) {
#if defined(_WIN32)
                if (selected < 0) brl::brt::CheckpointCopy::capture(rad_dev_last_error());
                checkpoint_failure(copy, e, false, rk->index, s, fault_exit_);
#endif
                RAD_ERR("could not restore sequence %llu from checkpoint slot %d on "
                        "rank %d: %s", (unsigned long long)e.seq,
                        (int)e.ckpt_restore, (int)ri, rad_strerror(s));
                if (ranks_.size() > 1 && (selected >= 0 || ri != 0))
                    (void)rad_dev_set(ranks_[0]->device);
                return s;
            }
        }
        if (ranks_.size() > 1) {
            const int rc = rad_dev_set(ranks_[0]->device);
            if (rc < 0) {
                RAD_ERR("could not reselect rank 0 after restoring sequence %llu from "
                        "checkpoint slot %d: %s", (unsigned long long)e.seq,
                        (int)e.ckpt_restore, rad_strerror(rc));
                return rc;
            }
        }
        if (seam_) {
            ppc::Ckpt c;
            c.ck_slot = e.ckpt_restore;
            c.slots = ckpt_slots_;
            c.win = ckpt_win_;
            for (size_t g = 1; g < seam_links_.size(); ++g) seam_links_[g]->pending.restore(c);
        }
        return RAD_OK;
    };
    if (ck_store_.disk_mode()) {
        /* Disk-backed store: hoist NVMe reads outside sched_.locked(...) so HTTP/cancel threads
         * never stall behind disk I/O. */
        for (const StepEntry& e : plan.e) {
            if (e.ckpt_restore < 0) continue;
            const bool alive = sched_.locked([&]() -> bool {
                return state_slots_of(e.seq, &ckpt_slots_);
            });
            if (!alive) continue;
            CheckpointStore::RestoreHandle rh;
            const int ar = ck_store_.acquire_restore(e.ckpt_restore, &rh);
            if (ar == RAD_E_INVAL || ar == RAD_E_IO) {
                RAD_WARN("checkpoint restore skipped for sequence %llu (slot %d): %s; "
                         "cancelling request", (unsigned long long)e.seq,
                         (int)e.ckpt_restore, rad_strerror(ar));
                if (ar == RAD_E_IO) sched_.retire_ckpt_slot(e.ckpt_restore);
                if (e.req) cancel.push_back(e.req->id);
                continue;
            }
            if (ar < 0) {
                RAD_ERR("could not read checkpoint slot %d for sequence %llu from disk: %s",
                        (int)e.ckpt_restore, (unsigned long long)e.seq, rad_strerror(ar));
                return ar;
            }
            const int rs = sched_.locked([&]() -> int {
                const int s = restore_one(e, &rh);
                ck_store_.finish_restore(rh, s);
                return s;
            });
            if (rs < 0) return rs;
        }
        return RAD_OK;
    }
    return sched_.locked([&]() -> int {
        for (const StepEntry& e : plan.e) {
            if (e.ckpt_restore < 0) continue;
            const int s = restore_one(e, nullptr);
            if (s < 0) return s;
        }
        return RAD_OK;
    });
}

int Engine::restore_on(Rank& rk, const int32_t* slots, int n_slots, int32_t ck,
                       const std::vector<int32_t>* win, void* host_buf) {
    return rk.kv.checkpoint_restore(slots, n_slots, ck, rk.ctx.stream(), win, host_buf);
}

/* One rank's checkpoint save: from the live slots, or, for a checkpoint inside the step, the
 * layers the step did not snapshot and then the stage, in one copy (save_checkpoints). With the
 * disk store (2.6.0) `host_buf` is the staging slot the save writes in place of the store's. */
int Engine::save_on(Rank& rk, bool inside, const int32_t* slots, int n_slots, int32_t ck,
                    const std::vector<int32_t>* win, void* host_buf) {
    if (!inside) return rk.kv.checkpoint_save(slots, n_slots, ck, rk.ctx.stream(), win, host_buf);
    /* The layers the step did not snapshot (rad_ckpt_snap) are the ones it did not change: a
     * drafter head's state, which moves only in the drafter's passes behind this copy. */
    int s = rk.kv.checkpoint_stage_rest(
        slots, n_slots, rk.ctx.stream(),
        [&](size_t g, int64_t li) { return rk.ctx.ckpt_snapped(g, li); });
    if (s >= 0) s = rk.kv.checkpoint_stage_out(ck, rk.ctx.stream(), host_buf);
    return s;
}

/* ------------------------------------------------------------------ PPC-1: the in-process seam
 *
 * Brilliance, part of the process-per-card port. BRILLIANCE_PPC_SEAM=1 turns it on; unset or 0 leaves every path above as it was.
 *
 * What crosses: each release writes one record a follower (StepCmd, core/ppc/wire.h) holding,
 * in the order rank 0 did the same work on its own stream, the follower's upload of the build,
 * the state clears, the prefix-hit restores, the card-side advance, the arena level, the KV loan
 * mark and the in-step checkpoint stage; a POST release after a step's join carries the
 * checkpoint saves and the card-side acceptance. The sampler is staged once on rank 0 and each
 * follower loads a packet cut for its own vocabulary window. Records and packets carry a
 * sequence number and a checksum; a follower that reads one out of order or damaged fails the
 * step rather than apply it.
 *
 * Still read in process (later stages): the follower's view of the batch (BatchBuilder::batch_for)
 * and the advance's offsets (advance_args) come from the builder rank 0 owns, the upload's span
 * from its pinned ring (ppc3 carries the span inline and each follower keeps a replica); the
 * loan and arena ticks, the scored rows, the tiers and the debug probes still reach followers
 * from the step loop with their threads parked. */

int Engine::seam_init() {
    seam_ = false;
    const char* v = std::getenv("BRILLIANCE_PPC_SEAM");
    bool on = v && (!std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true"));
    if (v && *v && !on && std::strcmp(v, "0") && std::strcmp(v, "off") && std::strcmp(v, "false"))
        RAD_WARN("BRILLIANCE_PPC_SEAM=%s: expected 1 or 0; the seam stays off", v);
    /* ppc4-engine: a process-per-card rank always runs the seam, across processes. */
    if (ppc_) on = true;
    if (!on) return RAD_OK;
    if (!ppc_ && ranks_.size() < 2) {
        RAD_INFO("BRILLIANCE_PPC_SEAM=1: one card, so nothing crosses");
        return RAD_OK;
    }

    /* The refusals this engine can check (core/ppc/refusals.h). Each names the setting. */
    std::vector<std::string> no;
    auto refuse = [&](ppc::Refuse r) { no.push_back(ppc::refusal_text(r)); };
    /* Every drafter kind is carried: its passes are released with records like the step's, its
     * draws, its tree's accepted paths and its coupled states cross in them, and prompt lookup's
     * drafts travel in the step's own build. */
    /* A slot is composed on a server thread, into this process's cards alone. */
    if (ppc_ && ranks_[0]->program.is_pass_driven() && cfg_.lora.enabled())
        refuse(ppc::Refuse::GeneratorAdapters);
    if (cfg_.p2p == RAD_P2P_ON) refuse(ppc::Refuse::P2pStart);
    if (!no.empty()) {
        for (const std::string& w : no)
            RAD_ERR("process-per-card (%s): %s", ppc_ ? "a job's rank" : "BRILLIANCE_PPC_SEAM=1",
                    w.c_str());
        RAD_ERR("process-per-card: %zu setting(s) above are refused; %s or change them", no.size(),
                ppc_ ? "set process-per-card: false" : "unset BRILLIANCE_PPC_SEAM");
        return RAD_E_UNSUPPORTED;
    }
    /* ppc4-engine: every rank posts its sampler window, so the leader cuts each follower's mask
     * rows for it (set_peer_windows) without its object. */
    std::vector<VocabWindow> pw;
    if (ppc_) {
        const VocabWindow mine = ranks_[0]->sampler.window();
        std::vector<VocabWindow> all((size_t)cfg_.tp);
        RAD_TRY(ppc_->agree_all("seam.windows", &mine, (int64_t)sizeof mine, all.data()));
        pw.assign(all.begin() + 1, all.end());
        ppc_windows_ = pw;
        if (ppc_follower()) {
            /* A follower keeps no links: it reads its ring (follow). */
            seam_ = true;
            return RAD_OK;
        }
    }

    /* The sections. A record holds a step's decisions: well under a megabyte at any batch the
     * scheduler builds (the audit's worst ERNIE record is about 180 KiB with the span inline). */
    std::vector<VocabWindow> wins = pw;
    if (!ppc_)
        for (size_t i = 1; i < ranks_.size(); ++i) wins.push_back(ranks_[i]->sampler.window());
    ranks_[0]->sampler.set_peer_windows(wins);
    seam_links_.clear();
    seam_links_.resize(seam_world());
    int64_t samp_bytes = 0;
    for (size_t i = 1; i < seam_world(); ++i) {
        auto L = std::make_unique<SeamLink>();
        /* Across processes a record is encoded straight into the follower's ring (seam_write). */
        if (!ppc_) L->cmd.assign((size_t)4 << 20, 0);
        L->samp.assign((size_t)ranks_[0]->sampler.packet_bound((int)i - 1), 0);
        samp_bytes += (int64_t)L->samp.size();
        seam_links_[i] = std::move(L);
    }
    if (!ppc_) sched_.defer_followers(true);
    seam_records_ = 0;
    seam_bytes_ = 0;
    seam_ = true;
    if (ppc_)
        RAD_INFO("process-per-card: rank 0 stages each step and its sampler once; %zu follower "
                 "process(es) apply step records from their rings in the job's control section "
                 "(%s sampler packets at most)", seam_world() - 1,
                 humanb(samp_bytes / (int64_t)(seam_world() - 1)).c_str());
    else
    RAD_INFO("process-per-card seam (ppc2, one process): rank 0 stages each step and its sampler "
             "once; %zu follower(s) apply step commands on their own threads (4.00 MiB command and "
             "%s sampler sections each)", ranks_.size() - 1,
             humanb(samp_bytes / (int64_t)(ranks_.size() - 1)).c_str());
    return RAD_OK;
}

int Engine::seam_write(int kind, const RadBatch* b) {
    const int32_t step = b ? b->step : -1;
    const int32_t dp = b ? b->draft_pass : 0;
    /* Cleared by the leader's rank thread once it has issued its own share (rank_loop). */
    if (ppc_ && b) seam_open_.store(true, std::memory_order_release);
    seam_idle_ = kind == ppc::kCmdIdle;
    for (size_t i = 1; i < seam_links_.size(); ++i) {
        SeamLink& L = *seam_links_[i];
        if (ppc_) {
            /* Encoded in place into follower i's ring; the reserve waits for room (the follower
             * consuming), bounded, and ends on the job's abort. */
            const int64_t want = L.pending.bytes();
            uint8_t* dst = nullptr;
            RAD_TRY(ppc_->ring_reserve((int)i, want, &dst, kPpcRingWaitMs));
            const int64_t n = L.pending.encode(dst, want, (uint16_t)kind, L.cmd_seq + 1, step, dp);
            if (n < 0) return (int)n;
            RAD_TRY(ppc_->ring_publish((int)i, ppc::kFrameCmd, n));
            ++L.cmd_seq;
            ++seam_records_;
            seam_bytes_ += (uint64_t)n;
            L.pending.reset();
            continue;
        }
        const int64_t n = L.pending.encode(L.cmd.data(), (int64_t)L.cmd.size(), (uint16_t)kind,
                                           L.cmd_seq + 1, step, dp);
        if (n < 0) {
            RAD_ERR("process-per-card: rank %zu's %s record for step %d (%lld bytes) does not fit "
                    "its %s section", i, ppc::cmd_kind_name(kind), (int)step,
                    (long long)L.pending.bytes(), humanb((int64_t)L.cmd.size()).c_str());
            return (int)n;
        }
        ++L.cmd_seq;
        ++seam_records_;
        seam_bytes_ += (uint64_t)n;
        L.pending.reset();
    }
    if (ppc_) rows_.sent();
    return RAD_OK;
}

int Engine::seam_post() {
    /* ppc4-engine: across processes the saves and the acceptance ride the next record instead of
     * a release of their own; the follower applies them first, before that record's SPAN, which
     * is the threaded order (wire.h, POST). */
    if (ppc_) return RAD_OK;
    bool any = false;
    for (size_t i = 1; i < seam_links_.size(); ++i) any |= !seam_links_[i]->pending.empty();
    if (!any) return RAD_OK;
    RAD_TRY(seam_write(ppc::kCmdPost, nullptr));
    issue_what_.store(kIssuePost, std::memory_order_release);
    barrier_->arrive_and_wait();
    barrier_->arrive_and_wait();
    const int st = step_status_.load(std::memory_order_acquire);
    if (st < 0) {
        RAD_ERR("process-per-card: a follower failed its POST record: %s", rad_strerror(st));
        return st;
    }
    return RAD_OK;
}

int Engine::seam_packets(const RadBatch* b, int status) {
    /* Followers wait on the gate, and so read a packet, only where they issue the sampler. */
    if (!b || b->n_out <= 0) return RAD_OK;
    int rc = RAD_OK;
    for (size_t i = 1; i < seam_links_.size(); ++i) {
        SeamLink& L = *seam_links_[i];
        int64_t n = ranks_[0]->sampler.write_packet((int)i - 1, L.samp.data(),
                                                    (int64_t)L.samp.size(), L.samp_seq + 1,
                                                    b->step, status);
        if (n < 0) {
            /* The follower must still find a packet in sequence: one saying "skip". */
            rc = (int)n;
            n = ranks_[0]->sampler.write_packet((int)i - 1, L.samp.data(), (int64_t)L.samp.size(),
                                                L.samp_seq + 1, b->step, RAD_E_STATE);
        }
        if (n >= 0) {
            ++L.samp_seq;
            if (ppc_) {
                const int ws = ppc_->ring_write((int)i, ppc::kFrameSamp, L.samp.data(), n, kPpcRingWaitMs);
                if (ws < 0) return ws;
            }
        }
    }
    return rc;
}

int Engine::seam_draft_release(const RadBatch* db) {
    if (!seam_ || !db) return RAD_OK;
    /* The drafter's rows may have taken blocks since the step's release (Scheduler::block_begin
     * ensures each drafting sequence's block); the followers' pools follow rank 0's first. */
    seam_marks();
    RAD_TRY(seam_write(ppc::kCmdAll, db));
    /* The pass's sampler build was made before the release (build_greedy), so its packet goes
     * now, right behind the record a follower reads first. */
    const int ps = seam_packets(db, RAD_OK);
    if (ps < 0)
        RAD_ERR("process-per-card: the sampler packet of drafter pass %d (step %d) could not be "
                "written: %s", (int)db->draft_pass, (int)db->step, rad_strerror(ps));
    return ps;
}

int Engine::seam_apply(Rank& r, int index) {
    SeamLink& L = *seam_links_[(size_t)index];
    const uint64_t want = L.consumed_seq.load(std::memory_order_relaxed) + 1;
    const char* why = nullptr;
    if (ppc::decode_cmd(L.cmd.data(), (int64_t)L.cmd.size(), want, &L.view, &why) < 0) {
        RAD_ERR("rank %d: refused step record %llu: %s", index, (unsigned long long)want,
                why ? why : "?");
        return RAD_E_STATE;
    }
    const ppc::CmdHdr& h = L.view.hdr;
    /* The record's kind must be the release's. */
    static const int kWhat[] = { kIssueAll, kIssueModel, kIssueSampler, -1, -1, -1, kIssuePost };
    const int what = issue_what_.load(std::memory_order_acquire);
    if (h.kind >= sizeof kWhat / sizeof kWhat[0] || kWhat[h.kind] != what) {
        RAD_ERR("rank %d: step record %llu is a %s, but the release is kind %d", index,
                (unsigned long long)h.seq, ppc::cmd_kind_name(h.kind), what);
        return RAD_E_STATE;
    }
    const int st = seam_sections(r, index, L.view, &L.clears, &L.ck, &L.snap_slots);
    L.consumed_seq.store(h.seq, std::memory_order_release);
    if (st < 0) return st;
    seam_kinds_[h.kind].fetch_add(1, std::memory_order_relaxed);
    return RAD_OK;
}

int Engine::seam_sections(Rank& r, int index, const ppc::CmdView& view,
                          std::vector<ppc::SecClear>* clears, std::vector<ppc::Ckpt>* cks,
                          std::vector<int32_t>* snap_slots) {
    const ppc::CmdHdr& h = view.hdr;
    const size_t local = ppc_ ? 0 : (size_t)index;
    for (const ppc::CmdSection& s : view.sec) {
        int st = RAD_OK;
        switch (s.tag) {
        case ppc::kSecSpan: {
            /* ppc4-engine: rank 0's build, replicated onto this process's slab. */
            std::string why;
            if (!fbuild_) { st = RAD_E_STATE; break; }
            if (!fbuild_->apply_span(s.data, (int64_t)s.bytes, nullptr, &why)) {
                RAD_ERR("rank %d: step record %llu's build could not be replicated: %s", index,
                        (unsigned long long)h.seq, why.c_str());
                st = RAD_E_STATE;
            }
            break;
        }
        case ppc::kSecUpload: {
            ppc::SecUpload u{};
            if (!ppc::read_pod(s, &u)) { st = RAD_E_STATE; break; }
            st = sched_.upload_follower(index, u.build);
            break;
        }
        case ppc::kSecArena: {
            ppc::SecArena a{};
            if (!ppc::read_pod(s, &a)) { st = RAD_E_STATE; break; }
            /* The tables were compared at start; a level past this rank's is a damaged record. */
            const int levels = (int)r.arena_lent.size();
            if (a.level < 0 || a.level >= levels || a.lend < 0 || a.lend >= levels) {
                RAD_ERR("rank %d: the record names arena levels %d and %d, and this rank has %d", index,
                        (int)a.level, (int)a.lend, levels);
                st = RAD_E_STATE;
                break;
            }
            st = arena_on(r, a.level, a.rows, a.more != 0, a.first_layer, a.n_tok);
            /* Another process's arena_tick, which has no thread here: the leader raises its own
             * slab's share after the step before this one, and this pass is the first to use it. */
            if (st >= 0 && ppc_ && r.arena_lent[(size_t)a.lend] <= r.arena_lent[(size_t)a.level])
                arena_lend(r, a.lend);
            break;
        }
        case ppc::kSecKvMarks: {
            ppc::SecKvMarks m{};
            if (!ppc::read_pod(s, &m)) { st = RAD_E_STATE; break; }
            if (r.kv.follow_loan(m.loan) < 0) st = RAD_E_NOMEM;
            /* The mark first, then the slab. In one process loan_tick gives the offer itself. */
            else if (ppc_ && loan_seen_.newer(m.offer_seq)) follow_offer(r, m.offer, m.offer_seq);
            break;
        }
        case ppc::kSecStageRuns: {
            std::vector<ppc::SecStageRun> w;
            std::vector<std::vector<KVStageRun>> runs((size_t)std::max(0, (int)r.kv.n_groups()));
            std::vector<std::vector<KVStageRun>> copies(runs.size());
            if (!ppc::read_stage_runs(s, &w)) { st = RAD_E_STATE; break; }
            for (const ppc::SecStageRun& q : w) {
                const KVGroupPlan* p = r.kv.plan(q.group);
                if (q.rsv < 0 || q.rsv > 1 || !p || q.n > p->n_blocks || q.first > p->n_blocks - q.n) { st = RAD_E_STATE; break; }
                const RadKVStream* v = r.kv.stream_view(q.group);
                if (v && v->block_bytes > 0)
                    (q.rsv ? copies : runs)[(size_t)q.group].push_back({ q.first * v->block_bytes, q.n * v->block_bytes });
            }
            if (st == RAD_OK) kvstream_bound_live(&r.ctx, runs, &copies);
            break;
        }
        case ppc::kSecClears:
            if (!ppc::read_clears(s, clears)) { st = RAD_E_STATE; break; }
            for (const ppc::SecClear& c : *clears) clear_states_on(r, c.group, c.slot);
            break;
        case ppc::kSecRestores:
        case ppc::kSecSaves: {
            cks->clear();
            if (!ppc::read_ckpts(s, cks)) { st = RAD_E_STATE; break; }
            const ppc::Ckpt& c = cks->front();
#if defined(_WIN32)
            brl::brt::CheckpointCopy copy;
#endif
            st = s.tag == ppc::kSecRestores
                ? restore_on(r, c.slots.data(), (int)c.slots.size(), c.ck_slot, &c.win)
                : save_on(r, c.inside, c.slots.data(), (int)c.slots.size(), c.ck_slot, &c.win);
            if (st < 0) {
                const char* detail = "";
#if defined(_WIN32)
                detail = copy.detail().c_str();
#endif
                RAD_ERR("rank %d could not %s checkpoint slot %d: %s%s%s", index,
                        s.tag == ppc::kSecRestores ? "restore from" : "snapshot into",
                        (int)c.ck_slot, rad_strerror(st), *detail ? ": " : "", detail);
            }
            break;
        }
        case ppc::kSecCkptSnap: {
            bool armed = false;
            if (!ppc::read_ckpt_snap(s, &armed, snap_slots)) { st = RAD_E_STATE; break; }
            r.ctx.set_ckpt_snap(armed ? r.kv.ckpt_stage() : nullptr, *snap_slots,
                                ck_stage_off_[local], ck_stage_lb_[local]);
            break;
        }
        case ppc::kSecAdvance: {
            ppc::SecAdvance a{};
            if (!ppc::read_pod(s, &a)) { st = RAD_E_STATE; break; }
            const uint64_t have = fbuild_ ? fbuild_->builds() : sched_.builds();
            if (a.build != have) {
                RAD_ERR("rank %d: an advance against build %llu reached build %llu", index,
                        (unsigned long long)a.build, (unsigned long long)have);
                st = RAD_E_STATE;
                break;
            }
            if (mtp_couple_ && (a.mode == ADV_BLOCK || a.mode == ADV_HIST || a.mode == ADV_ROUND)) {
                /* The passes that read the draws: a block's query, a serial head's first pass when
                 * a row drafts, and its later rounds. */
                const RadBatch* b = fbuild_ ? follower_batch() : sched_.batch_for(index);
                const bool reads = a.mode != ADV_HIST || (b && b->n_draft_out > 0);
                if (reads && couple_draw_step_[local] != h.step) {
                    RAD_ERR("rank %d: a coupled draft pass of step %d reached this rank without its "
                            "draws (it holds step %d's)", index, (int)h.step,
                            (int)couple_draw_step_[local]);
                    st = RAD_E_STATE;
                    break;
                }
            }
            st = advance_on(r, a.mode, a.round, a.from_proposal != 0, a.rows);
            break;
        }
        case ppc::kSecTierCopy:
        case ppc::kSecTierRestore:
        case ppc::kSecTierWait:
            st = ppc_ ? follow_tier(r, s) : RAD_E_UNSUPPORTED;
            break;
        case ppc::kSecPrefixFile:
            st = ppc_ ? follow_prefix_file(r, s) : RAD_E_UNSUPPORTED;
            break;
        case ppc::kSecDraws: {
            ppc::SecDraws d{};
            const uint8_t* draws = nullptr;
            if (!mtp_couple_ || !ppc::read_draws(s, &d, &draws)) { st = RAD_E_STATE; break; }
            st = follow_couple_draws(local, draws, d.n);
            if (st >= 0) couple_draw_step_[local] = d.step;
            break;
        }
        case ppc::kSecGenPass: {
            std::string why = "this rank takes no generator passes";
            greplica_batch_ = greplica_ ? greplica_->apply(s.data, (int64_t)s.bytes, &why) : nullptr;
            if (!greplica_batch_) {
                RAD_ERR("rank %d: step record %llu's generator pass could not be replicated: %s", index,
                        (unsigned long long)h.seq, why.c_str());
                st = RAD_E_STATE;
            }
            break;
        }
        case ppc::kSecRows: {
            ppc::SecRows p{};
            st = ppc::read_pod(s, &p) ? rows_take(r, p) : RAD_E_STATE;
            break;
        }
        case ppc::kSecEncoder: {
            ppc::SecEncoder e{};
            std::string why;
            if (!fbuild_ || !ppc::read_pod(s, &e)) { st = RAD_E_STATE; break; }
            if (!fbuild_->apply_encoder(e, &why)) {
                RAD_ERR("rank %d: step record %llu's encoder pass could not be replicated: %s", index,
                        (unsigned long long)h.seq, why.c_str());
                st = RAD_E_STATE;
            }
            break;
        }
        case ppc::kSecLora: {
            ppc::SecLora q{};
            std::string dir;
            st = ppc_ && ppc::read_lora(s, &q, &dir) ? lora_follow(r, q, dir) : RAD_E_STATE;
            break;
        }
        case ppc::kSecKeep: {
            int32_t step = -1;
            if (!ppc_ || !ppc::read_keep(s, &step, &kept_.ask) || step != h.step) st = RAD_E_STATE;
            break;
        }
        case ppc::kSecCompact: {
            ppc::SecCompact c{};
            const uint64_t have = fbuild_ ? fbuild_->builds() : sched_.builds();
            if (!tree_ || !ppc::read_pod(s, &c) || c.build != have) { st = RAD_E_STATE; break; }
            st = tree_compact_on(r, c.rows);
            break;
        }
        default:
            RAD_ERR("rank %d: step record %llu carries a %s section, which this stage does not "
                    "apply", index, (unsigned long long)h.seq, ppc::sec_tag_name(s.tag));
            st = RAD_E_UNSUPPORTED;
            break;
        }
        if (st >= 0 && s.tag < ppc::kSecTags) seam_applied_[s.tag].fetch_add(1, std::memory_order_relaxed);
        if (st < 0) {
            RAD_ERR("rank %d: step record %llu (%s, step %d): its %s section failed: %s", index,
                    (unsigned long long)h.seq, ppc::cmd_kind_name(h.kind), (int)h.step,
                    ppc::sec_tag_name(s.tag), rad_strerror(st));
            return st;
        }
    }
    return RAD_OK;
}

int Engine::serve(std::unique_ptr<StallWatch> watch) {
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
    if (threaded_ && (!threaded_->ready || !threaded_->running())) return RAD_E_STATE;
#endif
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    /* The pipeline-parallel prototype's role and relays are looked for here, once, on this
     * thread: the server's bridge and the step loop both ask for them after. */
    if (pipe_role() < 0) return RAD_E_STATE;  // PP2XTP2: hugypufy
    startup_watch_ = std::move(watch);
    if (ranks_.empty() || !ranks_[0]->ctx.program()) {
        RAD_ERR("serve: start() has not run, or stopped at --debug-graph");
        return RAD_E_STATE;
    }
    embedding_ = ranks_[0]->program.pooled_buf != RAD_NULL_HANDLE;
    const bool audio_gen = ranks_[0]->program.is_audio_generator();
    const bool video_gen = ranks_[0]->program.is_video_generator();
    const bool shape_gen = ranks_[0]->program.is_shape_generator();
    const bool filter = ranks_[0]->program.is_image_filter();
    const bool restoration = ranks_[0]->program.is_restoration();
    if (restoration && cfg_.tp > 1) {
        RAD_ERR("the restoration engine requires tensor parallelism of one");
        return RAD_E_UNSUPPORTED;
    }
    const bool generator = ranks_[0]->program.is_pass_driven();
    if (ranks_[0]->program.logits_buf == RAD_NULL_HANDLE && !embedding_ && !generator) {
        RAD_ERR("the '%s' plugin declared no logits buffer (rad_declare_logits), no pooled output "
                "(rad_declare_pooled) and no generator (rad_declare_generator, "
                "rad_declare_audio_generator, rad_declare_video_generator, "
                "rad_declare_shape_generator, rad_declare_image_filter), so a step produces "
                "nothing anyone can read. An encoder-only plugin cannot serve.",
                plugins_.arch_plugin.c_str());
        return RAD_E_UNSUPPORTED;
    }
    if (generator) {
        const char* const what = audio_gen ? "audio" : video_gen ? "video"
                               : shape_gen ? "shapes" : filter ? "larger pictures"
                               : restoration ? "restorations" : "images";
        if (cfg_.kld() || cfg_.n_spec > 0) {
            RAD_ERR("the '%s' plugin makes %s: --kld and speculative decoding have no tokens to "
                    "work on", plugins_.arch_plugin.c_str(), what);
            return RAD_E_UNSUPPORTED;
        }
        for (size_t i = 1; i < ranks_.size(); ++i)
            if (ranks_[i]->program.is_audio_generator() != audio_gen ||
                ranks_[i]->program.is_video_generator() != video_gen ||
                ranks_[i]->program.is_shape_generator() != shape_gen ||
                ranks_[i]->program.is_image_filter() != filter ||
                ranks_[i]->program.is_restoration() != restoration ||
                !ranks_[i]->program.is_pass_driven()) {
                RAD_ERR("rank %zu declared a different generator from rank 0's", i);
                return RAD_E_STATE;
            }
        cfg_.prefix_cache = false;
        prefix_off_why_ = audio_gen
            ? "an audio generator: a prompt is read by its own request's frames and by nothing "
              "after them"
            : video_gen
            ? "a video generator: a prompt is read by its own request's steps and keeps no KV"
            : restoration
            ? "a restoration model: each image tile comes from the source and keeps no KV"
            : shape_gen
            ? "a shape generator: a picture is read by its own request's steps and keeps no KV"
            : filter
            ? "an image filter: a picture is read by its own request's tiles and keeps no KV"
            : "an image generator: a conditioning is read by its own request's images and by "
              "nothing after them";
        decide("--no-prefix-cache", "prefix caching off", prefix_off_why_);
    }
    if (embedding_) {
        if (cfg_.kld() || cfg_.n_spec > 0) {
            RAD_ERR("the '%s' plugin is an embedding model: it generates nothing, so --kld and "
                    "speculative decoding have nothing to work on", plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        const Program& p0 = ranks_[0]->program;
        pooled_dim_ = p0.buffers[p0.pooled_buf].decl.shape[1];
        for (size_t i = 1; i < ranks_.size(); ++i) {
            const Program& pi = ranks_[i]->program;
            if (pi.pooled_buf == RAD_NULL_HANDLE ||
                pi.buffers[pi.pooled_buf].decl.shape[1] != pooled_dim_) {
                RAD_ERR("rank %zu declared a different pooled output from rank 0's", i);
                return RAD_E_STATE;
            }
        }
        pooled_host_ = static_cast<float*>(
            rad_dev_alloc(cfg_.max_seqs * pooled_dim_ * (int64_t)sizeof(float),
                          RAD_MEM_HOST_PINNED));
        if (!pooled_host_) {
            RAD_ERR("no pinned host memory for a step's pooled rows (%lld x %lld f32)",
                    (long long)cfg_.max_seqs, (long long)pooled_dim_);
            return RAD_E_NOMEM;
        }
        /* No prefix cache: an encoder keeps no KV, and with bidirectional attention a shared
         * prefix does not compute to the same rows. */
        cfg_.prefix_cache = false;
        prefix_off_why_ = "an embedding model: an encoder keeps no KV to reuse, and attending both "
                          "ways means a shared prefix does not compute to the same rows";
        decide("--no-prefix-cache", "prefix caching off", prefix_off_why_);
        RAD_INFO("embedding model: %lld-wide pooled vectors, one step an input, up to %lld "
                 "tokens an input", (long long)pooled_dim_, (long long)cfg_.max_tok);
    }

    /* The scheduler drives one block manager, rank 0's. Block ids are identical on every rank:
     * all carve the same block count (Engine::configure_kv caps each at the smallest rank's), even
     * where a group's share differs in bytes or is zero (rad_kv_group_zero). Only the pool base
     * differs per rank (KVPoolBinding). Check the counts, since a mismatch would make one block
     * table mean different things on different cards. */
    for (size_t i = 1; i < ranks_.size(); ++i) {
        const auto& a = ranks_[0]->kv.plans();
        const auto& c = ranks_[i]->kv.plans();
        if (a.size() != c.size()) {
            RAD_ERR("rank %zu carved %zu KV groups and rank 0 carved %zu", i, c.size(), a.size());
            return RAD_E_STATE;
        }
        for (size_t g = 0; g < a.size(); ++g) {
            if (a[g].n_blocks == c[g].n_blocks && a[g].n_states == c[g].n_states) continue;
            RAD_ERR("KV group '%s': rank 0 carved %lld blocks / %lld states, rank %zu carved "
                    "%lld / %lld. One block table serves every rank, so they must agree.",
                    a[g].name.c_str(), (long long)a[g].n_blocks, (long long)a[g].n_states,
                    i, (long long)c[g].n_blocks, (long long)c[g].n_states);
            return RAD_E_STATE;
        }
    }

    /* Brilliance, PPC-1 (ppc4-engine): the same check across the processes (Engine::follow runs
     * the same agreements in the same order). */
    if (ppc_) {
        uint64_t h = 0xcbf29ce484222325ull;
        RAD_TRY(ppc_agree_kind());
        for (const KVGroupPlan& p : ranks_[0]->kv.plans()) {
            const int64_t v[2] = { p.n_blocks, p.n_states };
            h = ppc::fnv1a(v, sizeof v, h);
        }
        int who = -1;
        if (ppc_->agree_equal("serve.carve", h, &who) < 0) {
            RAD_ERR("process-per-card: rank %d carved its KV groups differently from rank 0. One "
                    "block table serves every rank, so they must agree.", who);
            return RAD_E_STATE;
        }
    }

    /* Back to rank 0's device before building the scheduler: the loops above left this thread on
     * the last rank's device, and the scheduler's staging buffers and event must live on rank 0,
     * whose stream it is given (spec §1). */
    RAD_TRY(rad_dev_set(ranks_[0]->device));

    kv_iface_ = std::make_unique<KVBinding<KVManager>>(&ranks_[0]->kv);
    ranks_[0]->ctx.set_kv_iface(kv_iface_.get());
    pc_iface_ = std::make_unique<PCBinding<PrefixCache>>(&ranks_[0]->prefix);
    /* The control vector's identity partitions the block cache (PCBinding::salt_id): a request
     * that runs with the projection on never adopts a block or a linear-state snapshot produced
     * without it, or the other way round. Zero with no vector loaded, and then every chain hashes
     * exactly as it did before the feature existed. */
    static_cast<PCBinding<PrefixCache>*>(pc_iface_.get())->salt_id = cvec_salt_;
    /* The restore path, installed only when the tiers are on. The scheduler calls it before the
     * admission lookup without knowing about tiers, so it is a callable rather than an include in
     * core/sched.
     *
     * Every rank restores its own shard. Rank 0's TierExec holds the policy: it allocates the
     * blocks and reports the job, and the others follow into the same block ids. A failure only
     * shortens the prefix, so no error is returned. */
    tier_restore_async_ = false;
    if (ranks_[0]->tierx.enabled() && cfg_.tier_restore_async) {
        if (cfg_.handoff_pool_mib > 0 || cfg_.handoff_p2p_mib > 0)
            RAD_WARN("--tier-restore async is not used on a handoff prefill end (its export thread "
                     "shares the transfer streams); host-tier restores stay synchronous");
        else {
            tier_restore_async_ = true;
            RAD_INFO("host-tier restores are asynchronous (--tier-restore async): a restoring "
                     "request waits while resident requests keep stepping");
        }
    }
    if (ranks_[0]->tierx.enabled()) {
        auto* b = static_cast<PCBinding<PrefixCache>*>(pc_iface_.get());
        /* Called inside Scheduler::step() under its lock, which makes touching the cache and rank
         * 0's manager safe; nothing here may call back into the scheduler.
         *
         * With --tier-restore async (upstream #863), host-tier restores run on each rank's
         * transfer stream without stalling the compute stream: the requesting sequence parks in
         * Scheduler::admit_one() while already-resident decode requests keep stepping, and is
         * admitted on the first step after every rank's DMA completion event signals. */
        b->restore_fn = [this, b](const Request& req, bool whole_only) -> RestoreResult {
            /* A prefix the prefill end computed comes in first (docs/DISAGG.md): what it leaves
             * in the cache is found by the restore and the lookup like anything else there. */
            if (req.parcel_in) handoff_import(req);
            const uint64_t salt = cvec_salt_for(req.sp.use_control_vector);
            /* --tier-restore async (upstream #863): the request parks while the chain lands on the
             * transfer streams, and resident requests keep stepping; the default (sync) makes the
             * compute stream wait for the restore, as before. */
            TierPump* const AP = (tier_restore_async_ && pump_) ? pump_.get() : nullptr;
            if (AP) {
                auto done_it = AP->restore_done.find(req.id);
                if (done_it != AP->restore_done.end()) {
                    const RestoreResult rr = done_it->second;
                    AP->restore_done.erase(done_it);
                    /* If extreme pressure trimmed part of the chain back off-device before
                     * admission ran, re-enter planning instead of proceeding with a degraded hit. */
                    if (!(rr == RestoreResult::Whole && b->has_restorable(req, salt)))
                        return rr;
                }
                if (AP->restore_active.load(std::memory_order_relaxed)) {
                    if (AP->restore.req_id == req.id) return RestoreResult::Pending;
                    /* Do not hold up cold or already-resident requests behind another request's
                     * in-flight DMA restore. */
                    if (!b->has_restorable(req, salt)) return RestoreResult::Whole;
                    auto& w = AP->restore.waiters;
                    if (std::find(w.begin(), w.end(), req.id) == w.end()) w.push_back(req.id);
                    return RestoreResult::Pending;
                }
            }
            const uint64_t t0 = rad_mono_ns();
            PrefixCache& pc = ranks_[0]->prefix;
            /* Room is made before anything is planned (PCBinding::restore_plan): a chain the free
             * list cannot hold would otherwise come back only as far as it reaches. One block
             * table serves every rank, so what rank 0's cache gives up is room on every rank. */
            RestoreResult res = RestoreResult::Whole;
            const std::vector<BlockHash> want = b->restore_plan(req, salt, whole_only, &res);
            if (want.empty()) return res;
            /* The whole chain in one restore. With 4-token blocks a long conversation is tens of
             * thousands of entries; batched, it is one launch per (group, layer) per staging batch
             * and one copy per run of arena slots instead of a round trip per entry. */
            std::vector<TierJob> jobs;
            jobs.reserve(want.size());
            for (const BlockHash& h : want) {
                TierJob j;
                if (!ranks_[0]->tierx.plan_promote(h, &j)) break;
                jobs.push_back(std::move(j));
            }
            /* A record still in flight ends the chain here, as a short reservation does below. */
            if (jobs.size() < want.size()) res = RestoreResult::Cut;
            if (jobs.empty()) return res;
            std::vector<char> ok(jobs.size(), 1);
            {
                std::lock_guard<std::mutex> tlk(tierx_mu_);
                if (ppc_) ppc_restore(jobs, AP != nullptr, &ok);
                else for (auto& r : ranks_) {
                    std::vector<char> mine;
                    /* Async: no compute stream waits; poll_restore_locked() watches the event. */
                    (void)r->tierx.issue_restore(jobs, AP ? nullptr : r->ctx.stream(), &mine);
                    for (size_t i = 0; i < ok.size(); ++i) ok[i] = ok[i] && i < mine.size() && mine[i];
                }
                /* Back to rank 0's device: the admission continues by growing rank 0's pool. */
                if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
            }
            if (AP) {
                AP->restore = {};
                AP->restore.req_id = req.id;
                AP->restore.t0_ns = t0;
                AP->restore.plan_res = res;
                AP->restore.cancelled = false;
                AP->restore.jobs = std::move(jobs);
                AP->restore.enqueued_ok = std::move(ok);
                AP->restore.rank_st.assign(seam_world(), 0);
                AP->restore_active.store(true, std::memory_order_release);
                /* Poll once immediately: a restore that has already landed (or a cut with nothing
                 * enqueued) finishes here without parking the request for an extra step. */
                (void)poll_restore_locked();
                auto done_it = AP->restore_done.find(req.id);
                if (done_it != AP->restore_done.end()) {
                    const RestoreResult rr = done_it->second;
                    AP->restore_done.erase(done_it);
                    auto& ids = AP->restore_completed_ids;
                    ids.erase(std::remove(ids.begin(), ids.end(), req.id), ids.end());
                    return rr;
                }
                return RestoreResult::Pending;
            }
            if (report_tier_jobs(jobs, ok, rad_mono_ns()) < 0)
                return RestoreResult::Cut;
            /* Rebind every entry that came back, not only the leading run: the tiers already
             * marked each resident at its new blocks. A job's blocks are one per entry slot. */
            const std::vector<int32_t>& cg = pc.entry_groups();
            for (size_t i = 0; i < jobs.size(); ++i) {
                TierJob& j = jobs[i];
                if (!ok[i]) { res = RestoreResult::Cut; continue; }
                const int rb = pc.rebind(j.key, j.blocks);
                if (rb != RAD_OK) {
                    /* No entry to land in: release the reserved blocks. Forget the tier record too,
                     * which would otherwise release them later from under their next owner, unless
                     * the entry is resident again (RAD_E_STATE, upstream #863: another sequence
                     * republished it), whose record is live. */
                    if (drain_tier_streams() < 0) return RestoreResult::Cut;
                    for (size_t k = 0; k < cg.size() && k < j.blocks.size(); ++k)
                        if (j.blocks[k] >= 0) ranks_[0]->kv.release_block(cg[k], j.blocks[k]);
                    if (rb != RAD_E_STATE) ranks_[0]->tiers.forget(j.key);
                }
            }
            ranks_[0]->tiers.note_restore((int64_t)(rad_mono_ns() - t0));
            return res;
        };
        b->poll_restores_fn = [this](std::vector<uint64_t>* completed_ids) -> bool {
            const bool landed = poll_restore_locked();
            if (pump_ && !pump_->restore_completed_ids.empty()) {
                if (completed_ids) {
                    completed_ids->insert(completed_ids->end(),
                                          pump_->restore_completed_ids.begin(),
                                          pump_->restore_completed_ids.end());
                }
                pump_->restore_completed_ids.clear();
                return true;
            }
            return landed;
        };
        b->cancel_restore_fn = [this](uint64_t req_id) {
            if (!pump_) return;
            TierPump& P = *pump_;
            if (P.restore_active.load(std::memory_order_relaxed)) {
                if (P.restore.req_id == req_id) P.restore.cancelled = true;
                auto& w = P.restore.waiters;
                w.erase(std::remove(w.begin(), w.end(), req_id), w.end());
            }
            P.restore_done.erase(req_id);
            auto& ids = P.restore_completed_ids;
            ids.erase(std::remove(ids.begin(), ids.end(), req_id), ids.end());
        };
        b->restore_active_fn = [this]() -> bool {
            return pump_ && pump_->restore_active.load(std::memory_order_acquire);
        };
        /* An eviction that would lose an entry waits for its copy instead. Called by the prefix
         * cache binding under the scheduler's lock when dropping already-copied entries did not
         * free enough: all waiting copies are landed now, so those entries can leave VRAM. */
        b->flush_fn = [this]() -> bool { return flush_copies(); };
    }
    /* Per-rank card, stream and program. The batch is built once and shared by pointer on the
     * host (spec §1), but its device side is staged per rank: reading another card's staging is a
     * PCIe read and unordered against the copies that fill it (see Set in batch.h). */
    std::vector<BatchBuilder::RankIO> rio;
    rio.reserve(ranks_.size());
    rank_stream_views_.assign(ranks_.size(), {});
    for (size_t r = 0; r < ranks_.size(); ++r) {
        const size_t ng = ranks_[r]->program.kv_groups.size();
        rank_stream_views_[r].resize(ng, nullptr);
        for (size_t g = 0; g < ng; ++g)
            rank_stream_views_[r][g] = ranks_[r]->kv.stream_view((int32_t)g);
    }
    for (size_t r = 0; r < ranks_.size(); ++r) {
        auto& rk = ranks_[r];
        rio.push_back({ rk->device, rk->ctx.stream(), &rk->program, rk->pools.kv().base(),
                        rank_stream_views_[r].data() });
    }
    if (filter) {
        /* As for the image generator below. */
        std::vector<gen::FilterDriver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::FilterDriver>();
        RAD_TRY(d->init(ranks_[0]->program, gio));
        flt_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else if (restoration) {
        auto d = std::make_unique<gen::RestorationDriver>();
        RAD_TRY(d->init(ranks_[0]->program, ranks_[0]->device, ranks_[0]->ctx.stream(),
                        rad_tools_encode_geom(plugins_)));
        restoration_ = d.get();
        gen_ = std::move(d);
    } else if (shape_gen) {
        /* As for the image generator below. */
        std::vector<gen::ShapeDriver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::ShapeDriver>();
        RAD_TRY(d->init(ranks_[0]->program, gio));
        shp_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else if (video_gen) {
        /* As for the image generator below; the plugin lays out each request's rows. */
        std::vector<gen::VideoDriver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::VideoDriver>();
        RAD_TRY(d->init(ranks_[0]->program, rad_tools_video_positions(plugins_), gio,
                        rad_tools_video_pack(plugins_), rad_tools_encode_geom(plugins_)));
        vid_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else if (audio_gen) {
        /* As for the image generator below. */
        std::vector<gen::AudioDriver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::AudioDriver>();
        RAD_TRY(d->init(ranks_[0]->program, kv_iface_.get(), gio));
        aud_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else if (generator) {
        /* The generator's driver replaces the scheduler, which is never initialised, so its
         * token-step staging is never allocated. */
        std::vector<gen::Driver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::Driver>();
        RAD_TRY(d->init(ranks_[0]->program, kv_iface_.get(), gio));
        img_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else {
        /* Pipeline stage 0 declares no local drafter (stage 1 owns it and relays proposals over
         * PipeTokens). Tell the scheduler when the container carries a draft head so stage 0 does
         * not enable the prompt-lookup-only verify gate, which would disable the batch split.
         * (Brilliance: qwen4exp_fp8 declares the drafter on both stages, so its depth is above 0
         * here and the probe does not run; an architecture that leaves it to the last stage, as
         * upstream's prototype does, takes this path.) */
        if (pipe_is_first_stage() && cfg_.n_spec > 0 && ranks_[0]->program.drafter.depth <= 0) {  // PP2XTP2: hugypufy
            RadArchProbe pb{};
            if (rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels,
                                cfg_.image_gen_max_refs) == RAD_OK &&
                pb.draft_depth > 0)
                cfg_.pipe_remote_drafter = true;
        }
        RAD_TRY(sched_.init(ranks_[0]->program, cfg_, kv_iface_.get(), pc_iface_.get(), rio, &geo_));
        sched_.set_cvec_cast(&cvec_cast_);
    }
    if (ppc_ && gen_) {
        /* Each follower takes the staged passes in a slab of this one's size (Engine::follow). */
        gen::IPassDriver::Staged s;
        (void)gen_->staged(&s);
        RAD_TRY(ppc_agree_max("serve.gen_stage", &s.bytes));
    }
    /* The smallest step the prefill stager overlaps. A chunk held back for other work
     * (--busy-prefill-chunk) stays at or above it; below it every routed layer reads its pooled
     * experts synchronously, which costs far more than sharing the step saves. The maximum over
     * ranks, since the step waits for the slowest. */
    {
        int64_t stage_rows = 0;
        for (auto& rk : ranks_)
            if (rk->stager.enabled()) stage_rows = std::max(stage_rows, rk->stager.min_rows());
        RAD_TRY(ppc_agree_max("serve.stage_rows", &stage_rows));
        sched_.set_stage_rows(stage_rows);
        /* The shortest prompt a span pays for where routed experts are read from host memory: a
         * spanned step runs at the full plan, which lends the expert slab nothing, while every
         * other step runs at the span's shared level and lends it the span's extra rows. On
         * Qwen3.8-Flash-Next at TP2 (two R9700, 12 GiB host pool) the span loses to one-interval
         * steps up to 12K tokens and wins from 18K, hence eight intervals. With every expert on
         * the card there is no such cost and every lone prefill spans. */
        const int64_t span_auto = stage_rows > 0 && arena_span_rows_ > 0
                                      ? 8 * std::max<int64_t>(geo_.checkpoint_interval, 0) : 0;
        /* --prefill-span-min N says it for the deployment: where the routed pass covers the whole
         * spanned step (--prefill-span-pass step) the span pays from the second interval on. */
        sched_.set_span_min(cfg_.prefill_span_min >= 0 ? cfg_.prefill_span_min : span_auto);
    }
    RAD_TRY(ckpt_stage_open());

    for (auto& r : ranks_) r->sampler.attach_vocab(vocab_view_.get());

    if (const int xs = xstats_open(); xs < 0) return xs;
    if (const char* tp = std::getenv("RADIANCE_ROUTE_TRACE"); tp && *tp && !ranks_.empty() &&
        ranks_[0]->heat.enabled()) {
        auto t = std::make_shared<RouteTrace>();
        if (t->open(tp, ranks_[0]->plan) < 0) RAD_WARN("RADIANCE_ROUTE_TRACE: cannot write %s", tp);
        else {
            RAD_INFO("route trace: rank 0's credited routing to %s", tp);
            rtrace_ = std::move(t);
        }
    }

    /* Brilliance, PPC-1: the in-process seam, when BRILLIANCE_PPC_SEAM=1 asks for it. */
    if (const int ss = seam_init(); ss < 0) return ss;
    if (ppc_) {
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
        ppc_->set_state(ppc::kRankServing);
    }

    /* Before the step loop, so no request is admitted against a half-loaded cache. */
    const bool serving =
#if defined(_WIN32)
        !card_run_ &&
#endif
        !cfg_.kld() && !cfg_.calib() && !cfg_.diagnose_mode() && !cfg_.autodiagnose_mode();
    if (serving) prefix_file_load();

#if defined(_WIN32) && defined(BRL_BRT_THREADED)
    // Scheduler::init has now materialized the shared ring and rank slabs.
    if (threaded_ && !threaded_->publish_setup()) return RAD_E_STATE;
#endif
    /* The ranks of this process and the step loop (a PPC leader holds one rank). */
    barrier_ = std::make_unique<RankBarrier>((int)ranks_.size() + 1);
    stopping_.store(false, std::memory_order_release);
    ranks_stopping_.store(false, std::memory_order_release);
    step_status_.store(RAD_OK, std::memory_order_release);
    loop_status_.store(RAD_OK, std::memory_order_release);
    done_.reserve((size_t)cfg_.max_seqs);

    rank_threads_.clear();
    producers_stopped_.store(false, std::memory_order_release);
    for (int i = 0; i < (int)ranks_.size(); ++i)
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
        if (threaded_) {
            rank_threads_.emplace_back([this, i, token = threaded_->hold.token(i)] {
                const auto* b = token.binding();
                if (!b || b->rank != ranks_[i]->index || b->device != ranks_[i]->device)
                    brl::brt::attempt_monitor::report("rank_worker_binding", RAD_E_STATE, true);
                EngineScope es(owner_, cfg_.served_model_name.c_str());
                rank_loop(i);
            });
        } else
#endif
        rank_threads_.emplace_back([this, i] {
            EngineScope es(owner_, cfg_.served_model_name.c_str());
            rank_loop(i);
        });
    std::atomic<bool> stepped{false};
    std::thread stepper([this, &stepped] {
        EngineScope es(owner_, cfg_.served_model_name.c_str());
        if (gen_) gen_loop(); else step_loop();
        /* Abort the barrier only after the step/gen loop has finished its last step and joined
         * all rank threads, so ranks are guaranteed parked at the release barrier rather than
         * running r.ctx.run_step() concurrently with teardown. */
        stopping_.store(true, std::memory_order_release);
        ranks_stopping_.store(true, std::memory_order_release);
        if (barrier_) barrier_->abort();
        stepped.store(true, std::memory_order_release);
    });

    if (cfg_.kld() || cfg_.calib() || cfg_.diagnose_mode() || cfg_.autodiagnose_mode()) {
        print_startup_report(RAD_OK);
        startup_watch_.reset();
    }
    int s =
#if defined(_WIN32)
            card_run_ ? card_run_(*this) :
#endif
            cfg_.autodiagnose_mode() ? run_autodiagnose()
          : cfg_.diagnose_mode()     ? run_diagnose()
          : cfg_.kld()               ? run_kld()
          : cfg_.calib()             ? run_calib()
                                     : run_server();
    startup_watch_.reset();

#if defined(_WIN32) && defined(BRL_BRT_THREADED)
    // run_server has closed intake. Keep tokens and all backing through
    // stepper/rank joins, stream fences and final deferred reclamation.
    if (threaded_ && !threaded_->hold.close())
        brl::brt::attempt_monitor::report("rank_serve_close", RAD_E_STATE, true);
#endif
    /* Stop the step loop before the server's storage is destroyed: Request::sink points into it,
     * and an unfinished request still writes there (server.h). */
    const std::string sl_name = "model." + cfg_.served_model_name;
    stoplog::note("engine.stopping", "model %s: stopping the step loop (stopping_ set, barrier "
                  "closed); serve returned %d", cfg_.served_model_name.c_str(), s);
    stopping_.store(true, std::memory_order_release);
    wake_hold();
    /* Not abort(): a step already released runs on every rank and its join turns, so the step
     * loop collects it with every rank parked; no new step is released. */
    barrier_->close();
    if (!gen_) sched_.wake();
    if (cvec_slots_) cvec_slots_->close();
    /* A step loop that does not come back holds its cards and every model waiting for them, and
     * only a restart can free them, so past five minutes the process exits as for a GPU fault. */
    {
        stoplog::Step st(sl_name + ".step_loop_stop", stoplog::bound::kStepLoopStop);
        for (int t = 0; !stepped.load(std::memory_order_acquire); ++t) {
            if (t == 30000)
                fatal("model %s: the step loop has not come back five minutes after it was stopped; "
                      "exiting so a restart can bring the server back", cfg_.served_model_name.c_str());
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (stepper.joinable()) stepper.join();
    }
    /* PPC-1 (ppc4-engine): the followers stop only now, after the leader's step loop has ended. */
    if (ppc_leader()) {
        /* A saved cache needs every rank's share, so it is written while they still listen. */
        if (serving && s >= 0 && loop_status_.load(std::memory_order_acquire) >= 0 &&
            !ppc_->aborted() && drain_streams() >= 0)
            prefix_file_save();
        ppc_stop_followers();
    }
    {
        stoplog::Step st(sl_name + ".rank_join", stoplog::bound::kRankJoin);
        for (auto& t : rank_threads_) if (t.joinable()) t.join();
        rank_threads_.clear();
    }
    producers_stopped_.store(true, std::memory_order_release);
    /* PPC-1: what crossed the seam, so a run shows which duties its followers applied. */
    if (seam_) {
        std::string secs;
        for (int t = 1; t < ppc::kSecTags; ++t)
            if (const uint64_t n = seam_applied_[t].load(std::memory_order_relaxed))
                secs += fmt("%s%s %llu", secs.empty() ? "" : ", ", ppc::sec_tag_name(t),
                            (unsigned long long)n);
        std::string kinds;
        for (int k = 0; k < 7; ++k)
            if (const uint64_t n = seam_kinds_[k].load(std::memory_order_relaxed))
                kinds += fmt("%s%s %llu", kinds.empty() ? "" : ", ", ppc::cmd_kind_name(k),
                             (unsigned long long)n);
        RAD_INFO("process-per-card seam: %llu step records (%s) written, %s; followers applied "
                 "%s; %llu sampler packets loaded", (unsigned long long)seam_records_,
                 kinds.empty() ? "none" : kinds.c_str(), humanb((int64_t)seam_bytes_).c_str(),
                 secs.empty() ? "no sections" : secs.c_str(),
                 (unsigned long long)seam_packets_.load(std::memory_order_relaxed));
    }
    xstats_close(serving && s >= 0 && loop_status_.load(std::memory_order_acquire) >= 0);
    if (rtrace_) rtrace_->close();
    /* A step-loop error takes precedence over the transport's status. */
    const int ls = loop_status_.load(std::memory_order_acquire);
    /* Only a clean stop: after an error the device or the cache may be in any state.
     * Drain all compute/copy streams, export pump, and P2P snapshots before touching host arenas. */
    if (!ppc_ && serving && ls >= 0 && s >= 0 && drain_streams() >= 0)
        prefix_file_save();
    return ls < 0 ? ls : s;
}

/* The state slots a sequence owns, one per KV group, -1 where the group is not stateful. Read from
 * rank 0 and applied to every rank: only rank 0's KVManager tracks sequences (kv_iface_), and
 * every rank's pool has identical geometry, so a slot index means the same offset everywhere. */
bool Engine::state_slots_of(uint64_t seq, std::vector<int32_t>* out) const {
    const KVManager& kv = ranks_[0]->kv;
    out->assign((size_t)kv.n_groups(), -1);
    bool any = false;
    for (int32_t g = 0; g < kv.n_groups(); ++g) {
        const KVGroupPlan* p = kv.plan(g);
        if (!p || !p->stateful()) continue;
        const int32_t s = kv.state_slot(seq, g);
        if (s < 0) return false;      /* the sequence is gone, or holds no state to copy */
        (*out)[(size_t)g] = s;
        any = true;
    }
    /* A window snapshot is a snapshot with no state slots (KVManager::has_window_snapshot). */
    return any || (kv.has_window_snapshot() && kv.has_sequence(seq));
}

/* ----------------------------------------------------------- control vectors & status */
int Engine::cvec_acquire(const std::string& name, CvecSlots::Lease* out, std::string* err) {
    if (!cvec_slots_) {
        if (err) *err = "this deployment has no control-vector slots";
        return RAD_E_UNSUPPORTED;
    }
    return cvec_slots_->acquire(name, out, err);
}

/* One rank at a time, each on a stream of its own, as lora_copy. The host copies a park keeps of
 * the table no longer describe it once it is written, so they are dropped on both sides of the
 * write. Only RAD_OK or RAD_E_DEVICE: a failure may leave the block part written. */
int Engine::cvec_copy(int slot, const std::vector<float>& rows, std::string* err) {
    const int64_t bytes = (int64_t)rows.size() * (int64_t)sizeof(float);
    for (const auto& r : ranks_) {
        const size_t ri = (size_t)r->index;
        const float* dir = ri < cvec_views_.size() ? cvec_views_[ri].dir : nullptr;
        if (!dir || rad_dev_set(r->device) < 0) {
            *err = fmt("rank %zu: no control-vector table to write", ri);
            return RAD_E_DEVICE;
        }
        float* dst = const_cast<float*>(dir) + (size_t)slot * rows.size();
        RadStream st{};
        if (rad_stream_create(&st, 0) < 0) {
            *err = fmt("rank %zu: no copy stream", ri);
            return RAD_E_DEVICE;
        }
        dev_page_invalidate(dst, bytes);
        int rc = rad_memcpy_async(dst, rows.data(), bytes, st);
        const int sy = rad_stream_sync(st);
        rad_stream_destroy(st);
        dev_page_invalidate(dst, bytes);
        if (rc < 0 || sy < 0) {
            *err = fmt("rank %zu: the copy into control-vector slot %d failed: %s", ri, slot,
                       rad_dev_last_error());
            return RAD_E_DEVICE;
        }
    }
    std::copy(rows.begin(), rows.end(), cvec_.dir.begin() + (size_t)slot * rows.size());
    return RAD_OK;
}

int Engine::cvec_write(int slot, const std::vector<float>& rows, std::string* err) {
    /* A step loop that is parked, or resting for a park, sleeps and would never run the copy; a
     * parked model's memory is off the card too. One that is stopping may not pass another step. */
    if (parked() || hold_req_.load(std::memory_order_acquire)) {
        *err = "the model is parked or parking; retry once a request has woken it";
        return RAD_E_STATE;
    }
    if (stopping() || !serving()) {
        *err = "the engine is not serving; nothing was written";
        return RAD_E_STATE;
    }
    bool touched = false;
    const int rc = run_quiet([&]() -> int {
        touched = true;
        if (ppc_leader()) RAD_TRY(cvec_send(slot, rows, err));
        return cvec_copy(slot, rows, err);
    });
    if (rc < 0 && !touched) {
        *err = "the engine is stopping or its device fence failed; nothing was written";
        return RAD_E_STATE;
    }
    return rc;
}

std::string Engine::cvec_list_json() const {
    if (!cvec_slots_) return "{}";
    Json o = Json::parse(cvec_slots_->json());
    o["default"] = cvec_default_.load();
    return o.dump();
}

int Engine::cvec_upload_bytes(const std::string& name, std::vector<uint8_t> bytes,
                              const CvecTune& tune, std::string* err) {
    if (!cvec_slots_) { *err = "this deployment has no control-vector slots"; return RAD_E_UNSUPPORTED; }
    ControlVector cv;
    RAD_TRY(control_vector_load_bytes(std::move(bytes), "upload '" + name + "'",
                                      cvec_slots_->arch(), cvec_slots_->n_embd(),
                                      cvec_slots_->n_layers(), &cv, err, tune));
    const int rc = cvec_slots_->install(name, cv, cvec_writer(), err);
    if (rc == RAD_OK)
        RAD_INFO("control vectors: '%s' uploaded (%s): layers %d..%d, strength %.3f", name.c_str(),
                 control_vector_mode_name(cv.mode), cv.first, cv.last, (double)cv.user_scale);
    return rc;
}

int Engine::cvec_upload_path(const std::string& name, const std::string& path,
                             const CvecTune& tune, std::string* err) {
    if (!cvec_slots_) { *err = "this deployment has no control-vector slots"; return RAD_E_UNSUPPORTED; }
    ControlVector cv;
    RAD_TRY(control_vector_load_upload(path, cvec_slots_->arch(), cvec_slots_->n_embd(),
                                       cvec_slots_->n_layers(), &cv, err, tune));
    const int rc = cvec_slots_->install(name, cv, cvec_writer(), err);
    if (rc == RAD_OK)
        RAD_INFO("control vectors: '%s' loaded from %s (%s): layers %d..%d, strength %.3f",
                 name.c_str(), path.c_str(), control_vector_mode_name(cv.mode),
                 cv.first, cv.last, (double)cv.user_scale);
    return rc;
}

int Engine::cvec_retune(const std::string& name, const CvecTune& tune, std::string* err) {
    if (!cvec_slots_) { *err = "this deployment has no control-vector slots"; return RAD_E_UNSUPPORTED; }
    const int rc = cvec_slots_->retune(name, tune, cvec_writer(), err);
    if (rc == RAD_OK) RAD_INFO("control vectors: '%s' re-tuned", name.c_str());
    return rc;
}

int Engine::cvec_remove(const std::string& name, std::string* err) {
    if (!cvec_slots_) { *err = "this deployment has no control-vector slots"; return RAD_E_UNSUPPORTED; }
    const int rc = cvec_slots_->remove(name, err, &cvec_default_);
    if (rc == RAD_OK) RAD_INFO("control vectors: '%s' deleted", name.c_str());
    return rc;
}

/* The control vector, for /stats and /server_info. `available` is
 * what a client should test before sending the field: without a loaded vector a request that asks
 * for it is refused, so a UI can hide the control rather than offer a switch that fails. */
std::string Engine::cvec_json() const {
    Json o;
    o["available"] = cvec_.loaded();
    o["default"]   = cvec_default_.load();
    if (cvec_.loaded()) {
        /* The family the file was validated against, not a label the UI supplies: this is the same
         * `meta_.arch_id` the loader compared against the file's own model_hint. */
        o["arch"]    = meta_.arch_id ? meta_.arch_id : "";
        o["first"]   = cvec_.first;
        o["last"]    = cvec_.last;
        o["n_embd"]  = cvec_.n_embd;
        o["n_layers"] = cvec_.n_layers;
        o["scale"]   = cvec_.user_scale;
        o["file"]    = cvec_.path;
        CvecMode mode = cvec_.mode;
        if (cvec_slots_) {
            /* The range, strength and file are the default slot's; zero and "" while it holds
             * nothing, so the keys a client reads are always there. */
            o["first"] = 0;
            o["last"] = 0;
            o["scale"] = 0.0;
            o["file"] = "";
            o["slots"] = cvec_slots_->size();
            o["default_name"] = kCvecDefaultSlot;
            mode = CvecMode::Project;
            int first = 0, last = 0;
            float strength = 0.0f;
            std::string source;
            if (cvec_slots_->info(kCvecDefaultSlot, &first, &last, &strength, &source, &mode)) {
                o["first"] = first;
                o["last"] = last;
                o["scale"] = strength;
                o["file"] = source;
            }
        }
        o["mode"]    = control_vector_mode_name(mode);
        auto steer_mode_name = [](int32_t m) -> const char* {
            switch (m) {
                case RAD_STEER_NORM_PRESERVING:   return "norm_preserving";
                case RAD_STEER_CLAMPED_NORM_PROJ:
                case RAD_STEER_CLAMPED_NORM_COS:  return "clamped_norm_preserving";
                case RAD_STEER_GEODESIC_COS:      return "geodesic_cosine_clamp";
                default:                          return "additive";
            }
        };
        if (cvec_.is_cast()) {
            Json cj;
            cj["router_layer"] = cvec_.cast_router_layer;
            cj["n_routes"]     = cvec_.cast_n_routes;
            cj["n_experts"]    = cvec_.cast_n_experts;
            cj["think_after"]  = cvec_.cast_think_after;
            cj["min_margin"]   = cvec_.cast_min_margin;
            cj["ood_rank"]     = cvec_.cast_ood_rank;
            cj["ood_max_dist"] = cvec_.cast_ood_max_dist;
            cj["ood_whiten_mode"] = cvec_.cast_ood_whiten_mode == 2 ? "diag_mahalanobis"
                                  : cvec_.cast_ood_whiten_mode == 1 ? "diag_inv_std"
                                                                    : "none";
            if (!cvec_.cast_expert_mode.empty()) {
                Json em = Json::array();
                for (int32_t m : cvec_.cast_expert_mode) em.push_back(steer_mode_name(m));
                cj["expert_inject_mode"] = std::move(em);
            }
            o["cast"] = std::move(cj);
        }
        if (cvec_.has_token_gates()) {
            Json tg;
            tg["gate_layer"]  = cvec_.tgate_gate_layer;
            tg["layer_range"] = Json::array({ cvec_.tgate_first, cvec_.tgate_last });
            tg["n_gates"]     = cvec_.tgate_n_gates;
            tg["scale"]       = cvec_.tgate_scale;
            tg["gate_names"]  = cvec_.tgate_names;
            tg["has_pid"]     = cvec_.tgate_has_pid != 0;
            Json gs = Json::array();
            for (int64_t g = 0; g < cvec_.tgate_n_gates; ++g) {
                Json gj;
                gj["name"] = (size_t) g < cvec_.tgate_names.size() ? cvec_.tgate_names[(size_t) g] : "";
                gj["gate_layer"] = (size_t) g < cvec_.tgate_gate_layers.size()
                                       ? cvec_.tgate_gate_layers[(size_t) g]
                                       : cvec_.tgate_gate_layer;
                const int32_t gf = (size_t) g < cvec_.tgate_gate_first.size()
                                       ? cvec_.tgate_gate_first[(size_t) g] : cvec_.tgate_first;
                const int32_t gl = (size_t) g < cvec_.tgate_gate_last.size()
                                       ? cvec_.tgate_gate_last[(size_t) g] : cvec_.tgate_last;
                gj["layer_range"] = Json::array({ gf, gl });
                const int32_t sm = (size_t) g < cvec_.tgate_steer_mode.size()
                                       ? cvec_.tgate_steer_mode[(size_t) g] : RAD_STEER_ADDITIVE;
                gj["inject_mode"] = steer_mode_name(sm);
                if (cvec_.tgate_has_pid != 0 && (size_t) (g * 5 + 4) < cvec_.tgate_pid_cfg.size()) {
                    gj["pid"] = {
                        {"kp",    cvec_.tgate_pid_cfg[(size_t) (g * 5 + 0)]},
                        {"ki",    cvec_.tgate_pid_cfg[(size_t) (g * 5 + 1)]},
                        {"kd",    cvec_.tgate_pid_cfg[(size_t) (g * 5 + 2)]},
                        {"gamma", cvec_.tgate_pid_cfg[(size_t) (g * 5 + 3)]},
                        {"i_max", cvec_.tgate_pid_cfg[(size_t) (g * 5 + 4)]}
                    };
                }
                gs.push_back(std::move(gj));
            }
            tg["gates"] = std::move(gs);
            o["token_gates"] = std::move(tg);
        }
        if (cvec_.has_think_exit()) {
            Json te;
            te["enabled"]               = cvec_.cast_think_exit.enabled;
            te["min_think_tokens"]      = cvec_.cast_think_exit.min_think_tokens;
            te["max_think_tokens"]      = cvec_.cast_think_exit.max_think_tokens;
            te["reserve_output_tokens"] = cvec_.cast_think_exit.reserve_output_tokens;
            te["ramp_tokens"]           = cvec_.cast_think_exit.ramp_tokens;
            te["bias_start"]            = cvec_.cast_think_exit.bias_start;
            te["bias_max"]              = cvec_.cast_think_exit.bias_max;
            o["think_exit"] = std::move(te);
        }
    }
    return o.dump();
}

/* The engine's part of /server_info: model, cards, KV, drafting and wire, for a running process.
 * The server holds only interfaces, so the engine renders this object and the server splices it in
 * verbatim. */
std::string Engine::engine_info() const {
    Json e;
    e["arch"]        = meta_.arch_id ? meta_.arch_id : "";
    e["quant"]       = meta_.quant ? meta_.quant : "";
    e["n_layers"]    = meta_.n_layers;
    e["n_embd"]      = meta_.n_embd;
    e["n_vocab"]     = meta_.n_vocab;
    e["n_ctx_train"] = meta_.n_ctx_train;
    e["container"]   = cfg_.model;

    e["tensor_parallel"]        = cfg_.tp;
    e["tp_wire"]                = cfg_.tp > 1 ? (cfg_.tp_wire_exact ? "exact" : "wht6") : "n/a";
    e["tp_wire_min_kb"]         = cfg_.tp_wire_exact ? 0 : cfg_.tp_wire_min_kb;
    e["tp_attn_split"]          = cfg_.tp_attn_rows ? "rows" : "heads";
    e["weight_prefetch"]        = cfg_.weight_prefetch;
    e["max_num_batched_tokens"] = cfg_.max_tok;
    // A single card has one unambiguous ring size. TP ranks can size theirs differently.
    if (cfg_.tp == 1 && ranks_.size() == 1 && ranks_[0]) {
        const auto& stage = ranks_[0]->stager;
        e["prefill_staging_bytes"] = stage.enabled() ? stage.ring_bytes() : 0;
    }
    e["placement"]              = cfg_.placement;
    /* Each lookup table's requested and resolved placement. */
    e["embedding_placement"]    = { { "asked", table_placement_name(cfg_.embedding_placement) },
                                    { "resolved", table_placement_name(cfg_.embedding_resolved) } };
    e["ngram_placement"]        = { { "asked", table_placement_name(cfg_.ngram_placement) },
                                    { "resolved", table_placement_name(cfg_.ngram_resolved) } };
    e["vision_tower_placement"] = { { "asked", table_placement_name(cfg_.tower_placement) },
                                    { "resolved", table_placement_name(cfg_.tower_resolved) } };
    e["prefix_cache"]           = cfg_.prefix_cache;
    e["control_vector"]         = Json::parse(cvec_json());
    e["checkpoint_slots"]       = cfg_.checkpoint_slots;
    if (!cfg_.checkpoint_dir.empty()) {
        e["checkpoint_dir"]           = cfg_.checkpoint_dir;
        e["checkpoint_io"]            = cfg_.checkpoint_io;
        e["checkpoint_staging_slots"] = cfg_.checkpoint_staging_slots;
    }
    e["deterministic"]          = cfg_.deterministic;
    if (const char* why = std::getenv(ppc::kEnvShape); why && *why)
        e["process_per_card"] = { { "on", ppc_ != nullptr }, { "why", why } };

    Json devs = Json::array();
    for (const auto& r : ranks_) {
        RadDeviceProps p{};
        if (rad_dev_props(r->device, &p) < 0) continue;
        Json d;
        d["rank"]       = r->index;
        d["device"]     = cfg_.ppc_card >= 0 ? cfg_.ppc_card : r->device;
        d["name"]       = p.name;
        d["arch"]       = p.arch;
        d["vram_bytes"] = p.vram_bytes;
        d["vram_free"]  = p.vram_free;
        devs.push_back(std::move(d));
    }
    for (const ppc::CardRow& c : ppc_cards()) {   /* Brilliance: the job's other processes hold one each */
        Json d;
        d["rank"] = (int64_t)devs.size();
        if (c.card >= 0) {
            d["device"]     = c.card;
            d["name"]       = c.name;
            d["arch"]       = c.arch;
            d["vram_bytes"] = c.vram;
            d["vram_free"]  = c.free;
        }
        devs.push_back(std::move(d));
    }
    e["devices"] = std::move(devs);

    /* Rank 0's; every rank declares the same graph (see the miss report in
     * engine_bringup.cpp). */
    const Program& p0 = ranks_[0]->program;
    e["ops"]     = (int64_t)p0.ops.size() - 1;
    e["weights"] = (int64_t)p0.weights.size() - 1;

    Json kvs = Json::array();
    const KVManager& kv = ranks_[0]->kv;
    for (int32_t g = 0; g < kv.n_groups(); ++g) {
        const KVGroupPlan* pl = kv.plan(g);
        /* Skip group 0, the sentinel that makes handle 0 mean "none". */
        if (!pl || pl->name.empty() || pl->n_layers <= 0) continue;
        Json k;
        k["name"]     = pl->name;
        k["kind"]     = kv_kind_name(pl->kind);
        k["n_layers"] = pl->n_layers;
        k["bytes"]    = pl->pool_bytes;
        if (pl->paged()) {
            k["block_size"] = pl->block_size;
            k["blocks"]     = pl->n_blocks;
            k["tokens"]     = pl->n_blocks * pl->block_size;
        } else {
            k["states"] = pl->n_seq_states();
        }
        kvs.push_back(std::move(k));
    }
    e["kv_groups"] = std::move(kvs);

    Json sp;
    if (drafter_.kind == RAD_DRAFT_NONE) {
        sp["enabled"] = false;
    } else {
        sp["enabled"] = true;
        sp["drafter"] = drafter_name_;
        sp["kind"]    = drafter_.kind == RAD_DRAFT_BLOCK ? "block" : "serial";
        sp["depth"]   = drafter_.depth;
    }
    e["speculation"] = std::move(sp);
    /* --expert-stats: where the explicit JSON counts are, for a client that reads them.
     * Automatic history is memory-only and is not an expert-stats file. */
    if (xstats_ && !xstats_->path().empty())
        e["expert_stats"] = { { "file", xstats_->path() }, { "interval_s", 30 } };
    return e.dump();
}

/* ================================================================== sampling defaults */
/* The sampler for a request that sends no sampler settings. Parsing and range checks live in
 * core/gen_config.h; this is the precedence order and the container lookup:
 *
 *   --temp / --top-k / --top-p / --min-p    an operator overriding, field by field, and last
 *   --generation-config PATH                a generation_config.json named outright
 *   <model>.generation.json                 one placed beside the container
 *   the model's `generation.*` metadata     generation_config.json, as the container or the
 *                                          checkpoint carries it
 *   SamplingParams' own defaults            the untruncated floor
 *
 * The flags override field by field. Of the file sources, the first that states anything is used
 * whole, never blended with a lower one.
 *
 * `stated` and `source`, when given, receive what the source in force read and its name ("" for
 * none), which gen_sampling_sources turns into a reason per field. */

SamplingParams resolve_sampling_defaults(const RadModelMeta& meta, bool container,
                                         const Config& cfg, GenSampling* stated,
                                         std::string* source) {
    GenSampling g;
    std::string src;

    if (!cfg.generation_config.empty() &&
        gen_sampling_from_file(cfg.generation_config, /*required=*/true, &g))
        src = cfg.generation_config;

    if (!g.any()) {
        const std::string side = gen_sidecar_path(cfg.model);
        if (gen_sampling_from_file(side, /*required=*/false, &g)) src = side;
    }
    if (!g.any()) {
        auto get = [&meta](const char* field) {
            return rad_meta_gets(&meta, (std::string("generation.") + field).c_str(), nullptr);
        };
        /* Its fields by top-level name, so the ones the sampler does not read are named. */
        std::vector<std::string> fields;
        for (int i = 0; i < meta.n_kv; ++i) {
            const char* k = meta.kv_key[i];
            if (std::strncmp(k, "generation.", 11) != 0) continue;
            const std::string f(k + 11, std::strcspn(k + 11, "."));
            if (std::find(fields.begin(), fields.end(), f) == fields.end()) fields.push_back(f);
        }
        if (gen_sampling_from_kv(get, &g, &fields))
            src = container ? "the container" : "the checkpoint";
    }

    SamplingParams sp = g.onto(SamplingParams{});

    std::string over;
    if (cfg.sample_temp  >= 0.0f) { sp.temp  = cfg.sample_temp;  over += " --temp"; }
    if (cfg.sample_top_p >= 0.0f) { sp.top_p = cfg.sample_top_p; over += " --top-p"; }
    if (cfg.sample_min_p >= 0.0f) { sp.min_p = cfg.sample_min_p; over += " --min-p"; }
    if (cfg.sample_top_k >= 0)    { sp.top_k = cfg.sample_top_k; over += " --top-k"; }

    /* The remaining fields have no file source (generation_config.json supplies only the four
     * above): SamplingParams' defaults unless a flag sets them; request_overrides() logs those. */
    if (cfg.sample_thinking_temp)      sp.thinking_temp      = *cfg.sample_thinking_temp;
    if (cfg.sample_typical_p)          sp.typical_p          = *cfg.sample_typical_p;
    if (cfg.sample_rep_penalty)        sp.rep_penalty        = *cfg.sample_rep_penalty;
    if (cfg.sample_pres_penalty)       sp.pres_penalty       = *cfg.sample_pres_penalty;
    if (cfg.sample_freq_penalty)       sp.freq_penalty       = *cfg.sample_freq_penalty;
    if (cfg.sample_penalty_last_n)     sp.penalty_last_n     = *cfg.sample_penalty_last_n;
    if (cfg.sample_dry_multiplier)     sp.dry_multiplier     = *cfg.sample_dry_multiplier;
    if (cfg.sample_dry_base)           sp.dry_base           = *cfg.sample_dry_base;
    if (cfg.sample_dry_allowed_length) sp.dry_allowed_length = *cfg.sample_dry_allowed_length;
    if (cfg.sample_dry_penalty_last_n) sp.dry_penalty_last_n = *cfg.sample_dry_penalty_last_n;
    if (cfg.sample_dry_seq_breakers)   sp.dry_seq_breakers   = *cfg.sample_dry_seq_breakers;
    if (cfg.sample_xtc_probability)    sp.xtc_probability    = *cfg.sample_xtc_probability;
    if (cfg.sample_xtc_threshold)      sp.xtc_threshold      = *cfg.sample_xtc_threshold;

    const std::string from = src.empty() ? (over.empty() ? "nothing stated it" : "the command line")
                                         : src;
    if (stated) *stated = g;
    if (source) *source = src;
    RAD_INFO("sampling defaults for requests that send none: %s (from %s%s%s)",
             GenSampling::describe(sp).c_str(), from.c_str(),
             over.empty() || src.empty() ? "" : ", overridden by", over.c_str());
    if (src.empty() && over.empty())
        RAD_WARN("this checkpoint states no sampling of its own and none was given, so a request "
                 "that sends no sampler fields is served with the whole vocabulary live at "
                 "temperature 1 -- which ends a reply early often enough to notice. Pass "
                 "--generation-config, or put the checkpoint's generation_config.json beside the "
                 "container as %s.", gen_sidecar_path(cfg.model).c_str());
    return sp;
}

/* "presence_penalty 1.5, max_tokens auto, ...": every request default or bound the command line
 * changed, in the request's field names; "" if none. Excludes the four fields
 * resolve_sampling_defaults reports. */
std::string request_overrides(const Config& c) {
    std::string out;
    auto add = [&out](const std::string& s) { out += (out.empty() ? "" : ", ") + s; };
    char b[64];
    auto f = [&](const char* k, const std::optional<float>& v) {
        if (v) { snprintf(b, sizeof b, "%s %g", k, (double)*v); add(b); }
    };
    auto i = [&](const char* k, const std::optional<int>& v) {
        if (v) add(std::string(k) + " " + std::to_string(*v));
    };
    f("thinking_temperature", c.sample_thinking_temp);
    f("typical_p", c.sample_typical_p);
    f("presence_penalty", c.sample_pres_penalty);
    f("frequency_penalty", c.sample_freq_penalty);
    f("repetition_penalty", c.sample_rep_penalty);
    i("repeat_last_n", c.sample_penalty_last_n);
    f("dry_multiplier", c.sample_dry_multiplier);
    f("dry_base", c.sample_dry_base);
    i("dry_allowed_length", c.sample_dry_allowed_length);
    i("dry_penalty_last_n", c.sample_dry_penalty_last_n);
    if (c.sample_dry_seq_breakers)
        add("dry_sequence_breakers " + std::to_string(c.sample_dry_seq_breakers->size()) +
            " strings");
    f("xtc_probability", c.sample_xtc_probability);
    f("xtc_threshold", c.sample_xtc_threshold);
    if (c.default_max_tokens == 0) add("max_tokens auto");
    else if (c.default_max_tokens > 0) add("max_tokens " + std::to_string(c.default_max_tokens));
    if (c.max_tokens_cap > 0) add("max_tokens capped at " + std::to_string(c.max_tokens_cap));
    if (c.max_n > 0) add("n up to " + std::to_string(c.max_n));
    if (c.max_stop_strings != 64 || c.max_stop_bytes != 4096)
        add("stop up to " + std::to_string(c.max_stop_strings) + " strings of " +
            std::to_string(c.max_stop_bytes) + " bytes");
    for (const auto& [k, v] : c.chat_template_kwargs) add("template " + k + "=" + v);
    if (c.reasoning_format != "auto") add("reasoning_format " + c.reasoning_format);
    if (c.thinking_token_budget >= 0)
        add("thinking_token_budget " + std::to_string(c.thinking_token_budget));
    return out;
}

SamplingParams Engine::sampling_defaults() const {
    return resolve_sampling_defaults(meta_, file_ != nullptr, cfg_);
}

/* A token the model's chat format writes as one of its call delimiters is a call boundary, not a
 * turn's: a reply that closes a call with it must be able to write the next call and text after
 * it. A checkpoint that also lists the token in generation_config.json's eos ids would end every
 * tool-calling turn there, so the id leaves the vocabulary's end-of-generation set. This runs
 * once the vocabulary and the plugins are both loaded (the reply format can be the architecture
 * plugin's) and before anything reads the set: the scheduler and the cards' step state, which cut
 * accepted drafts at it, the grammar index and the reply parser's terminators. */
int Engine::demote_call_delimiters() {
    if (!vocab_own_ || vocab_own_->chat_template().empty()) return RAD_OK;
    const std::vector<int32_t> dropped = vocab_own_->drop_named_eog(
        server::ChatTemplateBridge::eog_call_markers(*vocab_own_,
                                                     rad_tools_chat_format(plugins_, meta_)));
    if (dropped.empty()) return RAD_OK;
    for (int32_t id : dropped)
        RAD_WARN("vocab: token %d \"%s\" is listed as end-of-generation by the checkpoint's "
                 "generation_config.json and is one of this model's tool-call delimiters; a turn "
                 "does not end on it", id, vocab_->text(id).c_str());
    return build_vocab_view();
}

}  /* namespace rad */
