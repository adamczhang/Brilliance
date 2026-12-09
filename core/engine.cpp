/* engine.cpp -- the step loop and the server: Engine construction, the per-rank threads, the
 * step loop and the server it runs under. Bring-up, the drafters and the buffer probe live in
 * their own files (engine_priv.h).
 */
#include "engine_priv.h"
#include "place/expert_memory.h"
#include "gen/driver.h"
#include "gen/audio_driver.h"
#include "gen/video_driver.h"
#include "gen/shape_driver.h"
#include "gen/filter_driver.h"
#include "kld.h"
#include "pipe_tokens.h"
#include "mm/processor.h"
#include "mm/media.h"

#include "build/startup.h"
#include "build/rad_build.h"
#include "device/device.h"
#include "format/radfile.h"
#include "gen_config.h"
#include "kvstream/bringup.h"
#include "kvstream/stage.h"
#include "place/rtrace.h"
#include "sample/accept.h"
#include "sched/scheduler.h"
#include "server/adapters.h"
#include "server/front.h"
#include "server/server.h"
#include "server/sink.h"
#include "server/liveview.h"
#include "text/tokenizer.h"
#include "util/stallwatch.h"
#include "util/stoplog.h"
#if defined(_WIN32)
#include "os/os.h"   /* Brilliance: os::full_path, os::file_size_mtime (prefix_file_identity) */
#include "ppc/life.h"   /* Brilliance: ppc::save_stacks, for the pipeline prototype's watch */
#include <csignal>      /* Brilliance: SIGTERM, the pipeline watch's stop (os::request_terminate) */
#endif

#include <numeric>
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
#include <functional>
#include <utility>
#include <vector>
#include <thread>

#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

namespace rad {

/* Owner ids for the device layer (engine_owner), one per engine; 0 is no engine. */
namespace {
std::atomic<int> g_next_owner{1};
std::mutex                                  g_tp_mu;
std::map<int, int>                          g_tp_active;
std::map<int, int>                          g_tp_pause;
std::map<int, std::unique_ptr<std::mutex>>  g_tp_card_mu;
}

void tp_gate_add(const std::vector<int>& cards) {
    if (cards.size() <= 1) return;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int c : cards) {
        ++g_tp_active[c];
        if (!g_tp_card_mu.count(c)) g_tp_card_mu[c] = std::make_unique<std::mutex>();
    }
}

void tp_gate_remove(const std::vector<int>& cards) {
    if (cards.size() <= 1) return;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int c : cards) {
        auto it = g_tp_active.find(c);
        if (it != g_tp_active.end() && it->second > 0) --it->second;
    }
}

bool tp_gate_contended(const std::vector<int>& cards) {
    if (cards.size() <= 1) return false;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int c : cards) {
        auto it = g_tp_active.find(c);
        if (it != g_tp_active.end() && it->second > 1) return true;
        auto pit = g_tp_pause.find(c);
        if (pit != g_tp_pause.end() && pit->second > 0) return true;
    }
    return false;
}

TpStepLock::TpStepLock(const std::vector<int>& cards, bool acquire) {
    if (!acquire || cards.size() <= 1) return;
    std::vector<int> sorted = cards;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    std::vector<std::mutex*> mus;
    mus.reserve(sorted.size());
    {
        std::lock_guard<std::mutex> lk(g_tp_mu);
        for (int c : sorted) {
            auto& p = g_tp_card_mu[c];
            if (!p) p = std::make_unique<std::mutex>();
            mus.push_back(p.get());
        }
    }
    locks.reserve(mus.size());
    for (std::mutex* m : mus) locks.emplace_back(*m);
}

TpCardPause::TpCardPause(const std::vector<int>& c) {
    if (c.empty()) return;
    std::vector<int> sorted = c;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    std::vector<std::mutex*> mus;
    {
        std::lock_guard<std::mutex> lk(g_tp_mu);
        for (int card : sorted) {
            auto it = g_tp_active.find(card);
            if (it == g_tp_active.end() || it->second <= 0) continue;
            ++g_tp_pause[card];
            cards.push_back(card);
            auto& p = g_tp_card_mu[card];
            if (!p) p = std::make_unique<std::mutex>();
            mus.push_back(p.get());
        }
    }
    locks.reserve(mus.size());
    for (std::mutex* m : mus) locks.emplace_back(*m);
}

TpCardPause::~TpCardPause() {
    locks.clear();
    if (cards.empty()) return;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int card : cards) {
        auto it = g_tp_pause.find(card);
        if (it != g_tp_pause.end() && it->second > 0) --it->second;
    }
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
        if (RadStream stream = rank->ctx.stream()) check(rank->ctx.quiesce(), "compute streams");
        if (RadStream stream = rank->mover.transfer_stream()) check(rad_stream_sync(stream), "expert transfer stream");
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
        const std::vector<int> tp_cards = rank_devices();
        tp_gate_remove(tp_cards);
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
    if (!VMem::supported()) {
        *why = "the card has no virtual memory manager, so nothing can leave it at the same address";
        return RAD_E_UNSUPPORTED;
    }
    if (!front_ || !srv_) {
        *why = "the engine is not serving behind a front";
        return RAD_E_STATE;
    }
    const std::string& name = cfg_.served_model_name;
    if (!front_->detach(name, (int)std::min<int64_t>(drain_ms, INT32_MAX))) {
        RAD_WARN("model %s: responses still open after %lld ms; ending them to park",
                 name.c_str(), (long long)drain_ms);
        srv_->end_streams(true);
        const bool gone = front_->detach(name, 60000);
        srv_->end_streams(false);
        if (!gone) {
            *why = "responses still held a minute after they were ended";
            front_->attach(name, front_aliases_, srv_);
            return RAD_E_STATE;
        }
    }
    hold_status_.store(RAD_OK, std::memory_order_release);
    hold_req_.store(true, std::memory_order_release);
    sched_.wake();
    for (int i = 0; i < 60000 && !hold_ack_.load(std::memory_order_acquire); ++i) {
        if (loop_status_.load(std::memory_order_acquire) < 0 ||
            hold_status_.load(std::memory_order_acquire) < 0) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!hold_ack_.load(std::memory_order_acquire)) {
        hold_release();
        front_->attach(name, front_aliases_, srv_);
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
    auto refuse = [&](int status, const char* operation) {
        memory_fence_status_.store(status, std::memory_order_release);
        (void)xflex_settle();
        *why = std::string(operation) + "; memory remains owned";
        hold_release();
        front_->attach(name, front_aliases_, srv_);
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
        if (r->heat.enabled())
            if (const int rc = r->mover.drop_slab(&r->heat, &spare); rc < 0)
                return refuse(rc, "emptying the expert slab failed");
        const int64_t fixed = r->program.arena_fixed_bytes, top = r->ctx.arena_bytes();
        if (r->ctx.arena_base() && top > fixed && r->mover.loan_held(Mover::kLendArena) == 0)
            spare.push_back({ (const char*)r->ctx.arena_base() + fixed, top - fixed });
    }
    if (const int rc = drain_streams(); rc < 0) return refuse(rc, "post-recall device fence failed");
    for (auto& r : ranks_) {
        if (rad_dev_set(r->device) < 0) return refuse(RAD_E_DEVICE, "selecting the park device failed");
        if (r->mover.loan_held(Mover::kLendFleet) == 0) {
            if (const int rc = r->mover.set_loan(Mover::kLendFleet, 0); rc < 0)
                return refuse(rc, "withdrawing the expert loan failed");
            if (const int rc = r->xflex.decommit(0, r->xflex.size()); rc < 0)
                return refuse(rc, "unbacking the expert loan failed");
        }
    }
    if (!spare.empty()) dev_page_discard(owner_, spare);
    xflex_restore_.clear();
    (void)xflex_settle();
    if (cfg_.prefix_cache) {
        /* Finish any in-flight or waiting VRAM->host writebacks while the VRAM KV blocks are
         * still intact, then drop only VRAM residency so host-tiered entries and reachable
         * linear-state snapshots survive across park/unpark. */
        if (pump_ && !ranks_.empty() && ranks_[0]->tierx.enabled() &&
            rad_dev_set(ranks_[0]->device) >= 0) {
            const auto lk = sched_.hold();
            if (!pump_->copy.empty()) (void)flush_copies();
            while (ranks_[0]->tiers.writeback_waiting() && flush_copies()) {}
        }
        (void)sched_.drop_vram_prefix_cache();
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
        front_->attach(name, front_aliases_, srv_);
        return rc;
    }
    parked_.store(true, std::memory_order_release);
    return RAD_OK;
}

int64_t Engine::flex_bytes() const {
    const int64_t x = xflex_bytes_.load(std::memory_order_acquire);
    if (ranks_.empty() || !ranks_[0]->kv.flex()) return x;
    return x + std::max<int64_t>(ranks_[0]->pools.kv().committed() - flex_floor_bytes_, 0);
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
    const int64_t xgot = xflex_give(flex_want_);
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
    const int64_t before = ranks_[0]->pools.kv().committed();
    if (take > 0 && sched_.locked([&] { return k0.set_loan(cur + take); }) == RAD_OK) {
        for (size_t i = 1; i < ranks_.size(); ++i) (void)ranks_[i]->kv.set_loan(cur + take);
        for (auto& r : ranks_) {
            (void)rad_dev_set(r->device);
            if (const int rc = r->kv.flex_unback_above(cur + take); rc < 0)
                RAD_WARN("flex: rank %d could not unback its cache above the new mark: %s (%s)",
                         r->index, rad_strerror(rc), rad_dev_last_error());
        }
        (void)rad_dev_set(ranks_[0]->device);
    }
    flex_got_ = xgot + std::max<int64_t>(before - ranks_[0]->pools.kv().committed(), 0);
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
int Engine::xflex_grow_to(int64_t bytes, ExpertMemoryOps& memory) {
    if (bytes <= 0 || memory.rank_count() != ranks_.size()) return RAD_E_INVAL;
    int64_t missing = 0;
    for (size_t rank = 0; rank < ranks_.size(); ++rank) {
        const VMem& range = memory.memory(rank);
        if (bytes > range.size()) return RAD_E_INVAL;
        missing = std::max(missing, bytes - range.committed_bytes(range.size() - bytes, bytes));
    }
    const bool granted = missing > 0;
    if (granted && !broker_->flex_grow(rank_devices(), missing)) return RAD_E_FULL;
    struct Reservation {
        VramBroker* broker;
        ~Reservation() { if (broker) broker->flex_done(); }
    } reservation{granted ? broker_ : nullptr};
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

/* Every tenth of a second on the step loop. While recently busy, or restoring backing a
 * peer's recall removed, the slab grows a GiB at a time into memory the fleet says no model
 * holds. Idle restoration stops at its previous watermark and never advertises eviction demand.
 * The slab grows
 * again only once the units fill what it already has, leaving no more than the turnover slots and
 * half a step empty (an empty slot is VRAM nothing uses). A refusal is remembered, so the fleet
 * can make room for it (expert_flex_wanted), and asked again a second later; a backing that fails
 * waits five seconds. */
void Engine::xflex_tick(bool busy) {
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
    const int64_t step = std::min<int64_t>(((int64_t)1 << 30) / g * g, limit - usable);
    /* Still filling: what the loans offer and no unit holds, past the slots kept free for swaps. */
    const int64_t kept = m0.turnover_bytes();
    if (usable == cur && m0.flex_offered_bytes() - m0.flex_used_bytes() > kept + step / 2) return;
    struct RankMemory final : ExpertMemoryOps {
        std::vector<std::unique_ptr<Rank>>& ranks;
        explicit RankMemory(std::vector<std::unique_ptr<Rank>>& r) : ranks(r) {}
        size_t rank_count() const override { return ranks.size(); }
        VMem& memory(size_t rank) override { return ranks[rank]->xflex; }
        int select(size_t rank) override { return rad_dev_set(ranks[rank]->device); }
    } memory(ranks_);
    const int64_t to = usable + step;
    const int status = xflex_grow_to(to, memory);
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
    ck_store_.close();
    ck_released_.store(true, std::memory_order_release);
    return ck_pinned_;
}

int Engine::repin_host_spare(std::string* why) {
    if (!ck_released_.load()) return RAD_OK;
    const bool force_buffered = cfg_.checkpoint_io == "buffered";
    const int rc = cfg_.checkpoint_dir.empty()
                       ? ck_store_.open(ck_slot_, ck_cap_)
                       : ck_store_.open_disk(cfg_.checkpoint_dir.c_str(), ck_slot_, ck_slots_,
                                             CheckpointStore::kDefaultStagingSlots,
                                             /*allow_buffered=*/true, force_buffered);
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
    if (const int rc = dev_page_in_begin(owner_, left, &refill); rc < 0) return rc;
    /* The elastic ranges (the KV cache, the expert flex) are backed, and the chunks held in host
     * memory copied back (q27: 6 GiB, 0.3 s), beside the refill, which reads the drive and writes
     * none of them. */
    int erc = RAD_OK;
    std::string elastic_why;   /* the device error is per thread: carried back to this one */
    std::thread elastic([&] {
        EngineScope es(owner_, cfg_.served_model_name.c_str());
        erc = dev_page_in_elastic(owner_);
        if (erc < 0) {
            const char* w = rad_dev_last_error();
            elastic_why = w && *w ? w : rad_strerror(erc);
        }
    });
    /* The refill's writes wait for the begin's clears of recycled chunks, which run beside its
     * first read. */
    const int frc = refill_weights(refill, "restore", [this] { return dev_page_in_cleared(owner_); });
    elastic.join();
    const int irc = [&] {
        TpCardPause pause(rank_devices());
        return dev_page_in_end(owner_);
    }();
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
     * start from zero again. */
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
    stream_prev_.clear();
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
        return prc;
    }
    if (pin_rc < 0) {
        *why = pin_why;
        return pin_rc;
    }
    parked_.store(false, std::memory_order_release);
    hold_release();
    while (hold_ack_.load(std::memory_order_acquire) && !stopping_.load())
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    front_->attach(cfg_.served_model_name, front_aliases_, srv_);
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
    if (quiet_rc_ >= 0) quiet_rc_ = (*quiet_fn_)();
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

static int sync_dev_events(const std::vector<RadEvent>& ev, const std::vector<int>& dev) {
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
        for (size_t i = 0; i < it->second.d2h_ev.size(); ++i) {
            if (!it->second.d2h_ev[i]) continue;
            if (i < it->second.d2h_dev.size() && it->second.d2h_dev[i] >= 0) {
                (void)rad_dev_set(it->second.d2h_dev[i]);
                switched = true;
            }
            if (rad_event_query(it->second.d2h_ev[i]) == 0) { all_done = false; break; }
        }
        if (all_done) it = p2p_snap_pending_.erase(it);
        else ++it;
    }
    if (switched && prev >= 0) (void)rad_dev_set(prev);
}

void Engine::fence_p2p_snap_locked(int32_t ck_slot) {
    auto it = p2p_snap_pending_.find(ck_slot);
    if (it == p2p_snap_pending_.end()) return;
    (void)sync_dev_events(it->second.d2h_ev, it->second.d2h_dev);
    p2p_snap_pending_.erase(it);
}

void Engine::drain_p2p_snaps() {
    std::unordered_map<int32_t, P2PSnapPending> pending;
    {
        const auto lk = sched_.hold();
        pending.swap(p2p_snap_pending_);
    }
    for (auto& kv : pending) (void)sync_dev_events(kv.second.d2h_ev, kv.second.d2h_dev);
}

Engine::~Engine() {
    /* The pipeline prototype's mirror thread waits on the plan relay and on parked requests:
     * it goes before anything it could touch does. */
    stopping_.store(true, std::memory_order_release);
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
    export_ev_pool_.clear();
    depth_log_stats("final");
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
    /* --profile-ops prints its final table here, the last point where the program still holds
     * the op table the rows name. */
    if (cfg_.profile_ops) for (auto& r : ranks_) r->ctx.dump_profile();
    if (stream_ctl_p_) rad_dev_free(stream_ctl_p_, RAD_MEM_HOST_PINNED);
    for (float* p : kld_host_) if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    if (pooled_host_) rad_dev_free(pooled_host_, RAD_MEM_HOST_PINNED);
    for (auto& r : ranks_) if (r->score_host) rad_dev_free(r->score_host, RAD_MEM_HOST_PINNED);
    /* The tiering summary, here for the same reason, and only for a dynamic plan. Its per-layer
     * residency histogram shows whether the global ranking starved a layer, which a hit rate
     * cannot. */
    for (auto& r : ranks_) {
        if (!r->heat.enabled()) continue;
        LogRank lr(r->index);
        RAD_INFO("%s", r->heat.report().c_str());
        RAD_INFO("  routing evidence: %llu layer-histograms credited, %llu layer-sweeps found "
                 "nothing new, %llu dropped by a ring shallower than the run-ahead",
                 (unsigned long long)r->heat_credited, (unsigned long long)r->heat_idle,
                 (unsigned long long)r->ctx.route_dropped());
        RAD_INFO("%s", r->mover.report().c_str());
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
    /* The step batch's staging, events and media buffers (BatchBuilder), freed BEFORE ctx.shutdown()
     * destroys the rank streams that BatchBuilder::free_media() may sync, and while the ranks' KV
     * managers the scheduler releases sequences into still exist. A process that unloads models
     * would otherwise keep every engine's. */
    {
        stoplog::Step st(sl_name + ".sched_fini", stoplog::bound::kRelease);
        sched_.fini();
    }
    /* Drain and close the checkpoint store before destroying rank streams/contexts so any
     * in-flight disk writes and RadEvents complete cleanly while the device layer is alive. */
    ck_store_.close();
    for (auto& r : ranks_) {
        stoplog::Step st(sl_name + ".rank" + std::to_string(r->index) + ".ctx_shutdown",
                         stoplog::bound::kCtxShutdown);
        /* The mover may still own DMA targeting the compute arena. */
        if (r->mover.detach_compute() < 0)
            fatal("rank %d: refusing to free memory after the mover's copies did not drain: %s",
                  r->index, rad_dev_last_error());
        r->ctx.shutdown();
    }
    if (cards_claimed_) {
        stoplog::Step st(sl_name + ".cards_unclaim", stoplog::bound::kRelease);
        const std::vector<int> cards = rank_devices();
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
    }
    {
        stoplog::Step st(sl_name + ".host_tables_free", stoplog::bound::kRelease);
        for (TableCopy& c : table_copies_) table_copy_free(&c);
        table_copies_.clear();
        for (TableCopy& c : table_files_) ::munmap(c.base, c.bytes);
        table_files_.clear();
        for (void* p : card_copies_) rad_dev_free(p, RAD_MEM_HOST_MAPPED);
        card_copies_.clear();
        for (TableShare& t : table_shares_) table_share_close(&t);
        table_shares_.clear();
    }
    {
        stoplog::Step st(sl_name + ".plugins_release", stoplog::bound::kRelease);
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
    sc.draft_coupling = cfg_.draft_coupling;
    sc.draft_verify_block = cfg_.draft_verify_block;
    sc.draft_verify_traversal = cfg_.draft_verify_traversal;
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
    return tok ? RAD_OK : RAD_E_STATE;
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
        r.heat.observe(hr.layer, hr.h, n_ex, reps > 1 ? (float)reps : 1.0f);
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
            r.mover.swap_demand((int64_t)swaps.size());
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

/* ------------------------------------------------------------------ --expert-stats
 *
 * Which model-wide expert each index of each rank's histogram is (place/xstats.h, XsMap): index e
 * is the rank's unit with group expert e, and the container's directory entry for that unit's
 * weight names the expert in the model's numbering. A checkpoint served directly has no such entry
 * and the map falls back to rank order. */
int Engine::xstats_open() {
    if (cfg_.expert_stats.empty()) return RAD_OK;
    const int n_layer = ranks_[0]->ctx.n_route_layers();
    if (n_layer <= 0) {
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
    std::vector<int32_t> n_model((size_t)n_layer, 0);
    for (int l = 0; l < n_layer && l < meta_.n_layers; ++l) n_model[(size_t)l] = (int32_t)meta_.n_expert;
    XsMap map;
    RAD_TRY(xs_map_build(ids, n_model, (int32_t)meta_.n_layers, &map));

    XsSnapshot info;
    info.model = meta_.name ? meta_.name : "";
    info.arch = meta_.arch_id ? meta_.arch_id : "";
    info.container = cfg_.model;
    xstats_ = std::make_unique<ExpertStats>();
    if (const int st = xstats_->init(cfg_.expert_stats, map, std::move(info)); st < 0) {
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
    for (size_t ri = 0; ri < ranks_.size(); ++ri) counting += xstats_->tally((int)ri) != nullptr;
    RAD_INFO("expert stats: %d routed layers (up to %d experts; ids %s), counted on %d of %d "
             "rank%s, written to %s every 30 s and at shutdown",
             n_layer, (int)mx, hs.c_str(), counting, cfg_.tp, cfg_.tp == 1 ? "" : "s",
             cfg_.expert_stats.c_str());
    xstats_->start();
    return RAD_OK;
}

void Engine::xstats_close() {
    if (!xstats_) return;
    xstats_->stop();
    /* The banks of the last steps are still in the ring: drain each counting rank's stream, then
     * credit them. Not after a step-loop error, where a stream may never drain. */
    if (loop_status_.load(std::memory_order_acquire) >= 0) {
        for (auto& r : ranks_) {
            XsTally* xs = xstats_->tally(r->index);
            if (!xs) continue;
            if (rad_dev_set(r->device) < 0 || rad_stream_sync(r->ctx.stream()) < 0) continue;
            xstats_drain(*r, xs, INT_MAX);
        }
        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    }
    (void)xstats_->write(true);
}

/* ------------------------------------------------------------------ the rank thread */
void Engine::rank_loop(int index) {
    Rank& r = *ranks_[(size_t)index];
    if (r.ctx.bind_thread() < 0) {
        RAD_ERR("rank %d: could not bind its device", index);
        step_status_.store(RAD_E_DEVICE, std::memory_order_release);
    }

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
            const RadBatch* mine = gen_ ? gen_->batch_for(index) : sched_.batch_for(index);
            if (!mine) {
                RAD_ERR("rank %d: the builder has no batch for this rank", index);
                step_status_.store(RAD_E_STATE, std::memory_order_release);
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
            int s = what == kIssueSampler ? RAD_OK : r.ctx.run_step(b);
            if (s < 0) {
                RAD_ERR("rank %d step %d: %s", index, b->step, r.ctx.step_error());
                step_status_.store(s, std::memory_order_release);
            } else if (b->n_out > 0 && what != kIssueModel) {
                /* Wait for the scheduler's sampler staging, which runs while the device executes
                 * the forward pass enqueued above, so the wait is hidden behind device work. */
                int bst = RAD_OK;
                {
                    std::unique_lock<std::mutex> lk(build_mu_);
                    build_cv_.wait(lk, [this] { return build_ready_; });
                    bst = build_status_;
                }
                /* PPC-1: a follower stages rank 0's packet, cut for its window; a failed
                 * staging comes as a packet saying so. */
                if (link) {
                    bool skip = false;
                    const uint64_t want = link->consumed_samp.load(std::memory_order_relaxed) + 1;
                    const int ls = r.sampler.load_packet(link->samp.data(),
                                                         (int64_t)link->samp.size(), want, &skip);
                    if (ls < 0) { s = ls; bst = ls; step_status_.store(ls, std::memory_order_release); }
                    else {
                        link->consumed_samp.store(want, std::memory_order_release);
                        seam_packets_.fetch_add(1, std::memory_order_relaxed);
                        if (skip) bst = RAD_E_STATE;
                    }
                }
                /* The sampler chain goes on the same stream behind the model with no host sync
                 * (spec §13). */
                if (bst >= 0) {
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
            /* Behind the pass, once a step: see tiering_dispatch. */
            if (s >= 0 && b->draft_pass == 0 && what != kIssueModel)
                tiering_dispatch(r, b->step, b->n_tok > b->n_seq);

        }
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
int Engine::prepare_release(const RadBatch* b, bool ahead, const StepPlan* plan) {
    /* The arena level, recalling lent arena memory if this step needs it. Every rank thread is
     * parked, so the level can change and a recall can drain both streams. */
    if (const int as = arena_step(b, ahead); as < 0) return as;
    /* Grow the followers' pools to match rank 0's before the step's block table is used:
     * admission grew rank 0's cache and the new ids are already in the table. Done here, not on
     * the 100 ms arbiter tick, because the step is about to run; safe because every rank thread is
     * parked. */
    /* PPC-1: a follower takes rank 0's mark from its record (KV_MARKS). */
    if (seam_)
        for (size_t g = 1; g < seam_links_.size(); ++g)
            seam_links_[g]->pending.kv_marks(ranks_[0]->kv.loan_tokens());
    for (size_t i = 1; i < ranks_.size(); ++i) {
        if (seam_) continue;
        if (rad_dev_set(ranks_[i]->device) < 0) continue;
        if (ranks_[i]->kv.follow(ranks_[0]->kv) < 0)
            step_status_.store(RAD_E_NOMEM, std::memory_order_release);
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    /* The stage's ranges for every rank (kvstream/stage.h, "Volume"): the blocks the step's own
     * tables name. Rank 0's allocator hands out the block ids every rank uses, and the ranks are
     * parked, so no allocation races the read. KV streaming is refused under the seam, so a
     * follower has no stage to bind. */
    kvstream_step_runs(ranks_[0]->kv, b, sched_.step_seqs(b), &stage_runs_);
    for (auto& rk : ranks_)
        if (!seam_follower(rk->index)) kvstream_bound_live(&rk->ctx, stage_runs_);
    /* A checkpoint inside the step: every rank's Ctx copies into its stage (Ctx::set_ckpt_snap). */
    return ckpt_stage_arm(b, plan ? *plan : sched_.plan());
}

static inline void pipe_mark(const char* what, int step);

int Engine::issue_ahead(const RadBatch** out, std::vector<uint64_t>& cancel) {
    *out = nullptr;
    if (!pipelining_) return RAD_OK;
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
    /* --draft-depth adaptive over a block: each row's prefix of it, from the walk's laws. */
    RAD_TRY(block_depth_decide());
    for (int i = 0; i < block_rows_; ++i)
        sched_.expect_draft(block_row_[(size_t)i].seq,
                            depth_block_ ? depth_of_[(size_t)i] : block_steps_);
    const RadBatch* nb = sched_.step_next();
    if (!nb) return RAD_OK;
    /* PPC-1: each follower uploads this build itself, first in its record. */
    if (seam_) RAD_TRY(seam_upload());
    /* The two host duties of a step, both writing what its first read wants on the card: the
     * state slots a fresh admission took are zeroed, and a prefix hit's recurrent half is copied
     * in, before the pass below. The loop does the same for a step it releases itself; here they
     * must be done now, because the loop reaches them only after this step has run. */
    clear_fresh_states();
    RAD_TRY(restore_hits(sched_.next_plan()));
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
int Engine::issue_sibling(const RadBatch** out, std::vector<uint64_t>& cancel) {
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
    const int rs = restore_hits(np, &cancel);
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
 * engine again but ends the process (Fleet::reap; the owner's decision, 11-19: every device-error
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
    if (pipe_link_) {
        pipe_link_->set_abort(pipe::kAbortStepFailed, "stage %d's step loop stopped: %s",
                              pipe_link_->stage(), rad_strerror(st < 0 ? st : RAD_E_STATE));
        pipe_link_->set_state(pipe::kStateFailed);
    }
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
int Engine::pipe_role() {
    if (pipe_role_ >= 0) return pipe_role_;
    pipe_role_ = 0;
    const char* e = std::getenv("RADIANCE_PIPE_STAGE");
    if (!e || !*e) {
        /* A pipeline profile started as a plain server (serve.ps1 without win	ools\serve-pipe.ps1)
         * would serve the whole model on one pair: refused, so the profile means what it says. */
        if (const char* r = std::getenv("RADIANCE_PIPE_REQUIRED"); r && *r && std::strcmp(r, "0") != 0) {
            RAD_ERR("pipeline prototype: this profile is a pipeline's (RADIANCE_PIPE_REQUIRED) and no "
                    "stage was given: start it with win\\tools\\serve-pipe.ps1");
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
        return refuse("not with one process a card (BRILLIANCE_PPC): each stage is one process "
                      "holding its pair of cards");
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
 * says so, and leaves the process to the operator (the owner's word: the 45 s self-end is granted
 * for PPC-1's ranks only). */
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
            const std::string exe = os::exe_dir() + "\\brl-stacks.exe";
            const char* base = std::getenv("BRILLIANCE_PIPE_LOG");
            const std::string path = fmt("%s.stage%d.stacks.txt",
                                         base && *base ? base : fmt("radiance-pipe-%s", pipe::job_name().c_str()).c_str(),
                                         pipe_link_->stage());
            std::string serr;
            if (ppc::save_stacks(exe, pipe::self_pid(), path, 30000, &serr))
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
                    "(BRILLIANCE_PIPE_LAST_RESORT is off): stop it with win\\tools\\stop-server.ps1; "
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
                  (serial_drafting() || block_drafting() || cfg_.n_spec <= 0);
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
    if (pipe_role() < 0) return fail_loop(RAD_E_STATE);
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
    /* A step that runs for 20 s reports where the step loop waits: its syscall and its stack.
     * Every iteration, idle or not, marks progress, so only a stuck step is reported. */
    rad::StallWatch step_watch("step", 20000);
    if (pipe_link_) pipe_link_->set_state(pipe::kStateServing);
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
        lora_epoch_.fetch_add(1, std::memory_order_acq_rel);
        phase_t_ = std::chrono::steady_clock::now();
        /* Encode media for waiting requests while nothing is in flight. A request with unencoded
         * media keeps the scheduler from issuing a step ahead (step_next), so the encode runs
         * before the step that admits it. */
        if (!ahead && sched_.encodes_pending()) {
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
        int step_st = RAD_OK;
        if (issued) sched_.promote_next();
        else if (pipe_role() == 2) {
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
        } else b = sched_.step(&step_st);
        if (step_st < 0) return fail_loop(step_st);
        /* PPC-1: each follower uploads a build the loop made itself, first in its record. */
        if (seam_ && b && !issued)
            if (const int us = seam_upload(); us < 0) return fail_loop(us);
        if (memory_fence_status() < 0) return fail_loop(memory_fence_status());
        /* The pipeline-parallel prototype: the planner publishes this step's plan, the mirror
         * checks its step against it (Engine::pipe_plan_step). A step the first stage planned
         * behind the one before it (the batch split, Engine::issue_sibling) published its plan
         * then, before its forward pass was released. */
        if (b && b->draft_pass == 0 && pipe_role() > 0 && !issued) {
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
            tp_lock.reset();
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
             * chunk or a refused admission) stay held until the transfer streams drain here. */
            if (!import_hold_.empty()) {
                if (const int rc = drain_tier_streams(); rc < 0) return fail_loop(rc);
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
            xflex_tick(/*busy=*/false);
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
        if (const int ss = stage_scored_rows(plan, so, cancel); ss < 0) return fail_loop(ss);
        stage_think_exit_rows(plan, so);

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

        /* No clear here: `cancel` is empty when the step's staging begins (applied and cleared at
         * the join below), and stage_scored_rows may already have filled it — a scored request
         * whose pinned rows could not be allocated rides the same deferred path. */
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
            const int rs = restore_hits(plan, &cancel);
            if (rs < 0) return fail_loop(rs);
        }

        /* Host time before the release, with the device idle; time between the two arrivals is
         * the ranks enqueueing. The split separates host-bound from device-bound steps. */
        if (t_on) phase_mark(PH_PRE);

        /* Serialize TP>=2 steps across overlapping GPUs so two unparked TP>=2 engines can never
         * enter cross-GPU spin-wait all-reduce kernels simultaneously (AB-BA CU-occupancy
         * deadlock). When running alone, tp_lock stays held across pipelined `ahead` steps with
         * zero per-step lock overhead. */
        if (tp_cards.size() > 1 && !tp_lock) {
            tp_lock.emplace(tp_cards, true);
            step_watch.progress();
        }
        const bool tp_shared = tp_gate_contended(tp_cards);

        if (!issued) {
            /* Reset the gate while every rank is parked, so none sees a stale ready flag. */
            {
                std::lock_guard<std::mutex> lk(build_mu_);
                build_ready_  = false;
                build_status_ = RAD_OK;
            }
            if (const int ps = prepare_release(b); ps < 0) return fail_loop(ps);
            if (seam_) {
                if (const int ws = seam_write(ppc::kCmdAll, b); ws < 0) return fail_loop(ws);
            }
            /* An embedding program has no sampler to issue behind its pass. */
            issue_what_.store(embedding_ ? kIssueModel : kIssueAll, std::memory_order_release);
            step_batch_.store(b, std::memory_order_release);
            barrier_->arrive_and_wait();      /* release the ranks */
            {
                /* Stage the sampler while the ranks enqueue and the device runs the pass. */
                bst = stage_sampler();
                if (seam_) {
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
        if (!(block_drafting() && drafter_snap_) || pipe_role() == 1) {
            const int ss = save_checkpoints();
            if (ss < 0) return fail_loop(ss);
        }

        if (t_on) phase_mark(PH_SAVE);
        /* Queue the drafter's passes behind the step before waiting: the card computes acceptance
         * itself and every pass reads it there (sched/advance.h), so one wait covers the whole
         * step. */
        /* The pipeline prototype's first stage drafts nothing (Engine::pipe_draft_step): it takes
         * the last stage's drafts over the token relay. */
        if (pipe_role() != 1)
            st = block_drafting() ? issue_block_drafter(b->step, so)
                                  : issue_serial_drafter(b->step, so);
        if (st < 0) return fail_loop(st);
        /* PPC-1: the followers' share of the saves and the acceptance above, on their own
         * streams, before anything else is enqueued on them. */
        if (seam_) {
            st = seam_post();
            if (st < 0) return fail_loop(st);
        }
        /* Behind the step's last resolve and before its end event, so collect_step's wait covers it. */
        st = stream_probe_issue(b);
        if (st < 0) return fail_loop(st);
        st = mark_step_end(b, so);
        if (st < 0) return fail_loop(st);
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
                any_law |= couple_draw_stage_[(size_t)i].mode == 1;
            if (any_law) {
                const int q = rad_event_query(depth_ev_[0]);
                if (q < 0) return fail_loop(q);
                defer_ahead = (q == 0);
            }
        }
        if (!defer_ahead && !tp_shared) {
            st = issue_ahead(&ahead, cancel);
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
        if (tp_cards.size() > 1 && !ahead) {
            if ((tp_shared || tp_gate_contended(tp_cards)) && st >= 0) st = drain_streams();
            tp_lock.reset();
        }
        /* The CPU tail (core/runtime/cputail.h): merges that ran past the watchdog (the card
         * recomputed them, the output is correct) and the switch-off, logged. */
        for (auto& rk : ranks_) rk->ctx.ct_poll();
        if (b && pipe_role() > 0 && !sib) pipe_mark("collected", b->step);   /* this stage's own card is done with the step */
        if (t_on) phase_mark(PH_COLLECT);
        if (st < 0) return fail_loop(st);
        if (b->step == test_fault_step_ && test_fault_late_) test_fault_latched_ = true;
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

        /* --profile-ops also prints during the run. Counters are cumulative, so each dump covers
         * the run so far. Every 32 steps by default (RADIANCE_PROFILE_EVERY): per-op timing
         * synchronises around every launch (over a thousand per step on a large model), so a
         * profiled step is several times slower. */
        static const int prof_every = [] {
            const char* v = std::getenv("RADIANCE_PROFILE_EVERY");
            const int n = (v && *v) ? (int)std::strtol(v, nullptr, 10) : 32;
            return n > 0 ? n : 32;
        }();
        if (cfg_.profile_ops && b->step > 0 && (b->step % prof_every) == 0)
            for (auto& rk : ranks_) rk->ctx.dump_profile();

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
        if (!sib) {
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
        st = sched_.commit(res);
        if (t_on) phase_mark(PH_COMMIT);
        if (b && pipe_role() > 0) pipe_mark("committed", b->step);
        if (st < 0) { RAD_ERR("commit: %s", rad_strerror(st)); return fail_loop(st); }
        /* The step has drained, so its counters are readable. A chunk that produced no row did not
         * wait, so its copy is read on a later step; a finished prompt or request always produced
         * a row. */
        if (so.n_rows > 0) {
            st = stream_probe_take(b, res.n_prefill_done > 0, res.n_finished > 0);
            if (st < 0) return fail_loop(st);
        }

        /* With the ids read ahead of the drafter's passes, the commit streamed the tokens while
         * the card ran them. Wait for the passes now, before the slots below are read and before
         * anything reuses what the commit released. */
        if (so.early) {
            st = rad_event_sync(step_end_);
            if (st < 0) { RAD_ERR("step %d: waiting for its draft passes: %s", b->step,
                                  rad_strerror(st)); return fail_loop(st); }
            so.early = false;
        }
        /* Every scatter out of a parcel an admission took in ran ahead of this step, so once a
         * step has actually waited on the device (so.n_rows > 0 or embedding_) those host slots
         * are no longer read. A chunk that produced no row did not wait; keep holding until a
         * later step drains or the idle loop drains the transfer streams. */
        if (so.n_rows > 0 || embedding_) import_hold_.clear();

        /* The drafter for the next step already ran on the card; what remains is to check its
         * acceptance against the host's and publish its proposals. Each driver returns
         * immediately for a kind that is not its own. */
        if (pipe_role() != 1)
            st = block_drafting() ? finish_block_drafter(so) : finish_serial_drafter(so);
        if (st < 0) return fail_loop(st);
        if (so.n_rows > 0) {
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
         * (Scheduler::step_finished). */
        sched_.step_finished();
        tier_tick();
        loan_tick(/*idle=*/false);
        xflex_tick(/*busy=*/true);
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
    if (pipe_link_) pipe_link_->set_state(pipe::kStateLeaving);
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
     * checks single ops, not whole layers). */
    const int64_t nv = meta_.n_vocab;
    if ((int)log_level() >= (int)Log::Trace && nv > 0) {
        void* lp = r0.ctx.buf_ptr(r0.program.logits_buf);
        if (lp) {
            so.lg.resize((size_t)nv);
            rad_memcpy_async(so.lg.data(), lp, nv * 4, r0.ctx.stream());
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
    RadStream st = ranks_[0]->ctx.stream();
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
            if (sv && sv->ctl) (void)rad_memset_async(sv->ctl + 3, 0, 4, st);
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
 * request fails, the engine stops). Not recovered in-process (the owner's decision, stage 9): the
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
    /* The process does not survive it (stage 9, the owner's decision): the fleet ends it once the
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
    bool staged = !ranks_.empty() && ck_store_.enabled();
    for (auto& rk : ranks_) staged = staged && rk->kv.ckpt_stage() != nullptr;
    if (!staged) return RAD_OK;
    ranks_[0]->kv.ckpt_stage_layout(&ck_stage_off_, &ck_stage_lb_);
    ckpt_inside_ = ckpt_snap_ok_;
    sched_.set_ckpt_inside(ckpt_inside_);
    RAD_INFO("checkpoint stage: %s a rank on the card; %s",
             humanb(ranks_[0]->kv.ckpt_stage_bytes()).c_str(),
             ckpt_inside_ ? "a prompt's tail snapshot is taken inside its last chunk"
                          : "every snapshot at a chunk's end");
    return RAD_OK;
}

int Engine::ckpt_stage_arm(const RadBatch* b, const StepPlan& plan) {
    if (ck_stage_off_.empty()) return RAD_OK;
    const StepEntry* in = nullptr;
    /* The batch's own plan: a step planned behind an open one (Engine::issue_sibling) is not the
     * scheduler's open plan, whose entries belong to the step still in flight. */
    if (b && b->ckpt_cut > 0)
        for (const StepEntry& e : plan.e)
            if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0 && e.ckpt_tok + 1 < e.n_tokens) in = &e;
    if (!in) {
        for (auto& rk : ranks_) {
            if (seam_follower(rk->index)) continue;
            rk->ctx.set_ckpt_snap(nullptr, ckpt_slots_, ck_stage_off_, ck_stage_lb_);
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
    for (auto& rk : ranks_) {
        if (seam_follower(rk->index)) continue;
        rk->ctx.set_ckpt_snap(rk->kv.ckpt_stage(), ckpt_slots_, ck_stage_off_, ck_stage_lb_);
    }
    if (seam_)
        for (size_t g = 1; g < seam_links_.size(); ++g)
            seam_links_[g]->pending.ckpt_snap(true, ckpt_slots_.data(), ckpt_slots_.size());
    return RAD_OK;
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
                fence_p2p_snap_locked(e.ckpt_slot);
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
                    if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                    int s = save_on(*rk, inside, ckpt_slots_.data(), (int)ckpt_slots_.size(),
                                    e.ckpt_slot, &ckpt_win_, disk ? sh.ptr : nullptr);
                    if (s >= 0 && disk)
                        s = ck_store_.record_save_event(sh, ri, rk->ctx.stream());
                    if (s < 0) {
                        if (disk) ck_store_.abort_save(sh);
                        RAD_ERR("rank %d could not snapshot sequence %llu into checkpoint slot "
                                "%d: %s", rk->index, (unsigned long long)e.seq,
                                (int)e.ckpt_slot, rad_strerror(s));
                        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                        return s;
                    }
                }
                if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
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
                        uint64_t h = 0xcbf29ce484222325ull;
                        const int64_t nb = rk->kv.checkpoint_bytes();
                        for (int64_t j = 0; p && j < nb; ++j) { h ^= p[j]; h *= 0x100000001b3ull; }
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

        const CastThinkExitConfig& cfg = cvec_.think_exit_for_effort(cfg_.reasoning_effort);
        if (!cfg.enabled) continue;

        const int32_t close_tok = (cfg.think_close_token >= 0)
                                      ? cfg.think_close_token
                                      : r->sp.reasoning.close;
        if (close_tok < 0 || close_tok >= meta_.n_vocab) continue;

        ReasoningCount base_rc;
        base_rc.start(r->sp.reasoning);
        for (size_t oi = 0; oi < r->output.size(); ++oi) {
            base_rc.push(r->sp.reasoning, r->output[oi]);
            if (base_rc.st == ReasoningCount::Done) break;
        }
        if (base_rc.st == ReasoningCount::Done) continue;

        const int32_t n_rows = e.is_prefill ? 1 : (1 + e.n_spec);
        for (int32_t k = 0; k < n_rows; ++k) {
            ReasoningCount cur = base_rc;
            int64_t draft_depth = 0;
            if (!e.is_prefill && k > 0 && e.draft && (k - 1) < e.n_draft) {
                for (int32_t d = 0; d < k && d < e.n_draft; ++d) {
                    cur.push(r->sp.reasoning, e.draft[(size_t) d]);
                    ++draft_depth;
                    if (cur.st == ReasoningCount::Done) break;
                }
            }
            const bool in_think = (cur.st == ReasoningCount::Think) ||
                                  (cur.st == ReasoningCount::Lead && r->output.empty() && k == 0 &&
                                   r->sp.reasoning.starts_open);
            if (!in_think) continue;
            const int64_t t_think = (cur.st == ReasoningCount::Think) ? cur.body : 0;
            const int64_t t_gen   = (int64_t) r->output.size() + draft_depth;
            const float boost = cast_think_exit_boost(cfg, true, t_think, 0.0f, 1.0f,
                                                      t_gen, (int64_t) r->max_tokens);
            if (boost > 0.0f)
                think_exit_rows_.push_back(ThinkExitRow{ so.first_row[i] + k, close_tok, boost });
        }
    }
}

int Engine::issue_think_exit_rows(Rank& r) {
    if (think_exit_rows_.empty()) return RAD_OK;
    const SamplerConfig& scfg = r.sampler.config();
    const int64_t width = scfg.n_vocab_local;
    const int64_t voff  = scfg.vocab_off;
    char* const logits  = static_cast<char*>(r.ctx.buf_ptr(r.program.logits_buf));
    if (!logits || width <= 0) return RAD_E_STATE;

    std::vector<size_t> active;
    active.reserve(think_exit_rows_.size());
    for (size_t i = 0; i < think_exit_rows_.size(); ++i) {
        const int64_t tok = think_exit_rows_[i].tok;
        if (tok >= voff && tok < voff + width && think_exit_rows_[i].boost > 0.0f)
            active.push_back(i);
    }
    if (active.empty()) return RAD_OK;

    const RadStream st = r.ctx.stream();
    std::vector<float> vals(active.size(), 0.0f);
    for (size_t j = 0; j < active.size(); ++j) {
        const ThinkExitRow& tr = think_exit_rows_[active[j]];
        const int64_t elem = (int64_t) tr.row * width + ((int64_t) tr.tok - voff);
        RAD_TRY(rad_memcpy_async(&vals[j], logits + elem * (int64_t) sizeof(float),
                                 sizeof(float), st));
    }
    RAD_TRY(rad_stream_sync(st));
    bool wrote = false;
    for (size_t j = 0; j < active.size(); ++j) {
        const ThinkExitRow& tr = think_exit_rows_[active[j]];
        if (!std::isfinite(vals[j])) continue;
        vals[j] += tr.boost;
        const int64_t elem = (int64_t) tr.row * width + ((int64_t) tr.tok - voff);
        RAD_TRY(rad_memcpy_async(logits + elem * (int64_t) sizeof(float), &vals[j],
                                 sizeof(float), st));
        wrote = true;
    }
    if (wrote) RAD_TRY(rad_stream_sync(st));
    return RAD_OK;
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
    for (size_t k = 0; k < score_rows_.size(); ++k) {
        TokenScores& ts = *score_rows_[k].second;
        ts.logits.assign(ts.tokens.size(), 0.0f);
        for (size_t j = 0; j < ts.tokens.size(); ++j) {
            const int64_t t = ts.tokens[j];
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
    const int64_t nv = meta_.n_vocab;
    if (!lg.empty()) {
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
    if (spare < cur || spare >= cur + chunk) offer = spare;
    int64_t held = 0;
    for (auto& r : ranks_) held = std::max(held, r->mover.loan_held(Mover::kLendKV));

    /* The cache moves first when the loan grows, the slabs first when it shrinks, so no block is
     * ever both a cache block and a slab slot. */
    if (lead.kv.set_loan(std::max(offer, held)) < 0) {
        RAD_ERR("kv loan: the cache refused a loan of %lld tokens it said it could spare; lending "
                "stops", (long long)std::max(offer, held));
        lending_ = false;
        return;
    }
    for (size_t i = 1; i < ranks_.size(); ++i) (void)ranks_[i]->kv.follow(lead.kv);
    for (auto& r : ranks_) {
        if (rad_dev_set(r->device) < 0) continue;
        (void)r->mover.set_loan(Mover::kLendKV, offer);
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
    const int64_t need = b->enc ? INT64_MAX : std::max<int64_t>(
        b->n_tok, (int64_t)b->n_seq * (1 + std::max(cfg_.n_spec, 0)));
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
        for (size_t g = 1; g < seam_links_.size(); ++g) seam_links_[g]->pending.arena(a);
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    return RAD_OK;
}

/* Starts the planned tier copy on every rank's transfer stream; a rank that fails to start keeps
 * its error in copy_st. */
void Engine::issue_planned_copy(TierPump& P) {
    std::lock_guard<std::mutex> tlk(tierx_mu_);
    P.copy_st.assign(ranks_.size(), 0);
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
    for (auto& r : ranks_) {
        const int64_t want = r->arena_lent[(size_t)level];
        if (want <= r->mover.loan(Mover::kLendArena)) continue;
        if (rad_dev_set(r->device) < 0) continue;
        (void)r->mover.set_loan(Mover::kLendArena, want);
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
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
    for (size_t i = 0; i < ranks_.size(); ++i) {
        if (R.rank_st[i] == 0) R.rank_st[i] = ranks_[i]->tierx.restore_state();
        if (R.rank_st[i] == 0) all = false;
        else if (R.rank_st[i] < 0) all_ok = false;
    }
    if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
    if (!all) return false;

    const uint64_t now = rad_mono_ns();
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
                sched_.finish_export(d.id, d.gen, RAD_E_UNSUPPORTED, true, d.is_final);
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
        for (size_t i = 0; i < ranks_.size(); ++i) {
            if (P.copy_st[i] == 0)
                P.copy_st[i] = wait ? ranks_[i]->tierx.wait_copy() : ranks_[i]->tierx.copy_state();
            if (P.copy_st[i] == 0) all = false;
            else if (P.copy_st[i] < 0) good = false;
        }
        if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
        if (!all) return RAD_OK;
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
            for (size_t i = 0; i < ranks_.size(); ++i) {
                if (!evs->ev[i]) continue;
                if (ranks_.size() > 1) (void)rad_dev_set(ranks_[i]->device);
                if (rad_event_record(evs->ev[i], ranks_[i]->ctx.stream()) != RAD_OK &&
                    snap_err == RAD_OK)
                    snap_err = RAD_E_DEVICE;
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
    PrefixCache& pc = ranks_[0]->prefix;
    if (!pc.enabled()) return;
    const auto lk = sched_.hold();
    (void)pc.expire(now_ns, (uint64_t)cfg_.prefix_cache_ttl * 1000000000ull);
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
        if (!P.copy.empty()) {
            note.worked = true;
            bool good = true;
            for (size_t i = 0; i < ranks_.size(); ++i) {
                if (P.copy_st[i] == 0) P.copy_st[i] = ranks_[i]->tierx.wait_copy();
                if (P.copy_st[i] < 0) good = false;
            }
            if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
            const std::vector<char> ok(P.copy.size(), good ? 1 : 0);
            if (report_tier_jobs(P.copy, ok, rad_mono_ns()) < 0) return false;
            P.copy.clear();
            landed = landed || good;
        }
        if (restoring || !lead.tiers.writeback_waiting()) break;
        lead.tiers.plan_writeback(P.max_copy, &P.copy);
        if (P.copy.empty()) break;
        issue_planned_copy(P);
    }
    return landed;
}

/* ------------------------------------------------------------------ --prefix-cache-save */
/* Everything that decides whether saved bytes still mean what they meant: the container (path,
 * size and change time, as table_share keys a file), the build, and the KV layout the slots were
 * cut from. Any release starts cold: a kernel change can round the KV differently. Empty when
 * the weights are not one file this can stat (a Hugging Face directory): then nothing is saved. */
std::string Engine::prefix_file_identity() const {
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
    id += fmt("; %s %s; tp %d; kv %s, state %s, ckpt %s, rope %s; interval %lld",
              meta_.name ? meta_.name : "", meta_.quant ? meta_.quant : "", cfg_.tp,
              cfg_.kv_cache_dtype.c_str(), cfg_.state_cache_dtype.c_str(),
              cfg_.checkpoint_dtype.c_str(), cfg_.rope_scaling.c_str(),
              (long long)geo_.checkpoint_interval);
    for (const KVGroupPlan& p : ranks_[0]->kv.plans())
        id += fmt("; %s kind %d dtype %u ck %u block %lld bytes %lld state %lld layers %lld",
                  p.name.c_str(), p.kind, (unsigned)p.dtype, (unsigned)p.ck_dtype,
                  (long long)p.block_size, (long long)p.bytes_per_block,
                  (long long)p.bytes_per_state, (long long)p.n_layers);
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
    const int rc = ranks_[0]->prefix.load(cfg_.prefix_cache_save, id, ck_store_.mem_arena(), &st);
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
    while (ranks_[0]->tiers.writeback_waiting() && flush_copies()) {}
    PrefixCache::FileStats st;
    const int rc = ranks_[0]->prefix.save(cfg_.prefix_cache_save, id, ck_store_.mem_arena(), &st);
    if (rc == RAD_OK)
        note_prefix_file("saved", cfg_.prefix_cache_save, st, ranks_[0]->prefix.block_size(), t0);
    else if (rc == RAD_E_UNSUPPORTED)
        RAD_WARN("prefix cache: --prefix-cache-save without a host tier (--prefix-cache-mib) "
                 "saves nothing");
}

/* On-demand save from an HTTP thread (POST /admin/prefix-cache/save, #655). Writes strictly to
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
    {
        const auto lk = sched_.hold();
        block = ranks_[0]->prefix.block_size();
        /* Skip any P2P snapshot whose async D2H copy is still in flight so we never touch device
         * sync APIs from an HTTP thread or write partial snapshot bytes. */
        std::unordered_set<int32_t> pending_ck;
        for (const auto& kv : p2p_snap_pending_) pending_ck.insert(kv.first);
        rc = ranks_[0]->prefix.prepare_save(
            id, ck_store_.mem_arena(), &snap, pending_ck.empty() ? nullptr : &pending_ck);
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
        rc = PrefixCache::write_save(target, snap, &st);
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
int Engine::restore_hits(const StepPlan& plan, std::vector<uint64_t>* cancel) {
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
            if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
            if (use_p2p_snap) rad_dev_host_wrote();
            int s = use_p2p_snap
                ? rk->kv.checkpoint_restore_from_raw(
                      ckpt_slots_.data(), (int)ckpt_slots_.size(),
                      pit->second.parcel->p2p_arena->snap_at((int)ri, p2p_slot),
                      rk->ctx.stream(), &ckpt_win_)
                : restore_on(*rk, ckpt_slots_.data(), (int)ckpt_slots_.size(), e.ckpt_restore,
                             &ckpt_win_, rh ? rh->ptr : nullptr);
            if (s >= 0 && rh && !use_p2p_snap)
                s = ck_store_.record_restore_event(*rh, ri, rk->ctx.stream());
            if (s < 0) {
                RAD_ERR("could not restore sequence %llu from checkpoint slot %d on "
                        "rank %d: %s", (unsigned long long)e.seq,
                        (int)e.ckpt_restore, (int)ri, rad_strerror(s));
                if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                return s;
            }
        }
        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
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
            if ((ar == RAD_E_INVAL || ar == RAD_E_IO) && cancel) {
                RAD_WARN("checkpoint restore skipped for sequence %llu (slot %d): %s; "
                         "cancelling request", (unsigned long long)e.seq,
                         (int)e.ckpt_restore, rad_strerror(ar));
                if (ar == RAD_E_IO) sched_.retire_ckpt_slot(e.ckpt_restore);
                if (e.req) cancel->push_back(e.req->id);
                continue;
            }
            if (ar < 0) {
                RAD_ERR("could not read checkpoint slot %d for sequence %llu from disk: %s",
                        (int)e.ckpt_restore, (unsigned long long)e.seq, rad_strerror(ar));
                return ar;
            }
            const int rs = sched_.locked([&]() -> int {
                const int s = restore_one(e, &rh);
                ck_store_.finish_restore(rh);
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
 * Brilliance, stage ppc2-seam of the process-per-card port (artifacts/pm/r034/ppc1/PPC-AUDIT.md,
 * section 11). BRILLIANCE_PPC_SEAM=1 turns it on; unset or 0 leaves every path above as it was.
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

    /* The refusal list (audit section 6), what this engine can check. Each names the setting. */
    std::vector<std::string> no;
    if (cfg_.tp < 2 || (!ppc_ && ranks_.size() < 2))
        no.push_back("it needs two or more cards (tp 2 or more)");
    /* ppcdraft-041: a drafter's passes are released with records like the step's (a block
     * drafter's chain, or a serial head), and prompt lookup fills in beside it; these are not. */
    if (cfg_.spec_ngram > 0)
        no.push_back("prompt lookup alone (--spec-ngram) is not carried; serve the model's own "
                     "drafter (num-speculative-tokens) or set spec-ngram: 0");
    if (drafter_.kind == RAD_DRAFT_HISTORY)
        no.push_back("the drafter's history calibration runs one process");
    if (cfg_.draft_coupling || cfg_.draft_verify_traversal)
        no.push_back("--draft-coupling (and --draft-verify traversal) is not carried: its bound "
                     "states live in each rank's sampler; set draft-coupling: off");
    if (tree_)
        no.push_back(fmt("'%s' proposes a tree, whose accepted path is moved on every rank from "
                         "one process; tree drafters are not carried", drafter_.name ? drafter_.name : "the drafter"));
    if (cfg_.prefix_cache_mib > 0)
        no.push_back("the prefix cache's host tier is not carried yet; set prefix-cache-mib: 0 (the "
                     "device prefix cache stays on)");
    if (cfg_.lora.max_loras > 0 || !cfg_.lora.adapters.empty())
        no.push_back("LoRA is not carried");
    /* Media (audit P4): an encoder pass stages its rows on every rank from rank 0's builder,
     * which only one process can do. In this one-process stage the pass is released with a
     * record like any other, so a model that declares a tower (qwen27-iq8r-2card does) still
     * serves; a process-per-card job (ppc4) must refuse media or carry the rows. */
    const bool media = ranks_[0]->program.encoder.modalities != 0 ||
                       ranks_[0]->program.audio_encoder.modalities != 0;
    if (gen_ || embedding_ || ranks_[0]->program.is_pass_driven())
        no.push_back("this program kind runs one process");
    if (cfg_.kld() || cfg_.calib() || cfg_.diagnose_mode())
        no.push_back("scored rows are not carried (KL, calibration and diagnose modes)");
    if (cfg_.ngram_resolved == TablePlacement::Ram || cfg_.ngram_resolved == TablePlacement::Vram)
        no.push_back("an n-gram table in RAM or on the card would be copied once per process; use "
                     "ngram-placement: disk");
    if (cfg_.p2p == RAD_P2P_ON)
        no.push_back("p2p: on is not carried (a one-card process cannot reach its peer)");
    if (cvec_slots_ || cfg_.control_vector != "disabled")
        no.push_back("control vectors are not carried");
    if (xstats_)
        no.push_back("--expert-stats is per process; not carried yet");
    bool heat = false;
    for (auto& rk : ranks_) heat |= rk->heat.enabled();
    if (heat && !cfg_.deterministic)
        no.push_back("the heat engine is not carried yet; set deterministic: true");
    if (cfg_.kv_streams)
        no.push_back("KV streaming is not carried yet");
    if (!cfg_.tp_wire_exact)
        no.push_back("only the exact wire is carried; set tp-wire: exact");
    for (size_t i = 1; i < rank_cfg_.size(); ++i)
        if (rank_cfg_[i].vram_kv_mib != rank_cfg_[0].vram_kv_mib) {
            no.push_back("ranks with different shares (an uneven world) are not carried; use a tp "
                         "where every rank runs attention");
            break;
        }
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
    if (media)
        RAD_WARN("process-per-card seam: the model declares a media encoder; its passes are carried "
                 "in this one process only (a process-per-card job refuses media)");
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
    for (size_t g = 1; g < seam_links_.size(); ++g)
        seam_links_[g]->pending.kv_marks(ranks_[0]->kv.loan_tokens());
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
            st = arena_on(r, a.level, a.rows, a.more != 0, a.first_layer, a.n_tok);
            break;
        }
        case ppc::kSecKvMarks: {
            ppc::SecKvMarks m{};
            if (!ppc::read_pod(s, &m)) { st = RAD_E_STATE; break; }
            if (r.kv.follow_loan(m.loan) < 0) st = RAD_E_NOMEM;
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
            st = s.tag == ppc::kSecRestores
                ? restore_on(r, c.slots.data(), (int)c.slots.size(), c.ck_slot, &c.win)
                : save_on(r, c.inside, c.slots.data(), (int)c.slots.size(), c.ck_slot, &c.win);
            if (st < 0)
                RAD_ERR("rank %d could not %s checkpoint slot %d: %s", index,
                        s.tag == ppc::kSecRestores ? "restore from" : "snapshot into",
                        (int)c.ck_slot, rad_strerror(st));
            break;
        }
        case ppc::kSecCkptSnap: {
            bool armed = false;
            if (!ppc::read_ckpt_snap(s, &armed, snap_slots)) { st = RAD_E_STATE; break; }
            r.ctx.set_ckpt_snap(armed ? r.kv.ckpt_stage() : nullptr, *snap_slots, ck_stage_off_,
                                ck_stage_lb_);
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
            st = advance_on(r, a.mode, a.round, a.from_proposal != 0, a.rows);
            break;
        }
        default:
            RAD_ERR("rank %d: step record %llu carries a %s section, which this stage does not "
                    "apply", index, (unsigned long long)h.seq, ppc::sec_tag_name(s.tag));
            st = RAD_E_UNSUPPORTED;
            break;
        }
        if (st >= 0 && s.tag < 11) seam_applied_[s.tag].fetch_add(1, std::memory_order_relaxed);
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
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    /* The pipeline-parallel prototype's role and relays are looked for here, once, on this
     * thread: the server's bridge and the step loop both ask for them after. */
    if (pipe_role() < 0) return RAD_E_STATE;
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
                               : shape_gen ? "shapes" : filter ? "larger pictures" : "images";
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
                for (auto& r : ranks_) {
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
                AP->restore.rank_st.assign(ranks_.size(), 0);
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
        RAD_TRY(sched_.init(ranks_[0]->program, cfg_, kv_iface_.get(), pc_iface_.get(), rio, &geo_));
        sched_.set_cvec_cast(&cvec_cast_);
    }
    /* The smallest step the prefill stager overlaps. A chunk held back for other work
     * (--busy-prefill-chunk) stays at or above it; below it every routed layer reads its pooled
     * experts synchronously, which costs far more than sharing the step saves. The maximum over
     * ranks, since the step waits for the slowest. */
    {
        int64_t stage_rows = 0;
        for (auto& rk : ranks_)
            if (rk->stager.enabled()) stage_rows = std::max(stage_rows, rk->stager.min_rows());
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
        uint64_t h = ppc::fnv1a(ck_stage_off_.data(), ck_stage_off_.size() * sizeof(int64_t));
        h = ppc::fnv1a(ck_stage_lb_.data(), ck_stage_lb_.size() * sizeof(int64_t), h);
        int who = -1;
        if (ppc_->agree_equal("serve.ckpt_stage", h, &who) < 0) {
            RAD_ERR("process-per-card: rank %d's checkpoint stage is laid out differently from "
                    "rank 0's", who);
            return RAD_E_STATE;
        }
        ppc_->set_state(ppc::kRankServing);
    }

    /* Before the step loop, so no request is admitted against a half-loaded cache. */
    const bool serving = !cfg_.kld() && !cfg_.calib() && !cfg_.diagnose_mode() && !cfg_.autodiagnose_mode();
    if (serving) prefix_file_load();

    /* The ranks of this process and the step loop (a PPC leader holds one rank). */
    barrier_ = std::make_unique<RankBarrier>((int)ranks_.size() + 1);
    stopping_.store(false, std::memory_order_release);
    step_status_.store(RAD_OK, std::memory_order_release);
    loop_status_.store(RAD_OK, std::memory_order_release);
    done_.reserve((size_t)cfg_.max_seqs);

    rank_threads_.clear();
    producers_stopped_.store(false, std::memory_order_release);
    for (int i = 0; i < (int)ranks_.size(); ++i)
        rank_threads_.emplace_back([this, i] {
            EngineScope es(owner_, cfg_.served_model_name.c_str());
            rank_loop(i);
        });
    std::atomic<bool> stepped{false};
    std::thread stepper([this, &stepped] {
        EngineScope es(owner_, cfg_.served_model_name.c_str());
        if (gen_) gen_loop(); else step_loop();
        stepped.store(true, std::memory_order_release);
    });

    if (cfg_.kld() || cfg_.calib() || cfg_.diagnose_mode() || cfg_.autodiagnose_mode()) {
        print_startup_report(RAD_OK);
        startup_watch_.reset();
    }
    int s = cfg_.autodiagnose_mode() ? run_autodiagnose()
          : cfg_.diagnose_mode()     ? run_diagnose()
          : cfg_.kld()               ? run_kld()
          : cfg_.calib()             ? run_calib()
                                     : run_server();
    startup_watch_.reset();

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
        for (int t = 1; t < 11; ++t)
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
    xstats_close();
    if (rtrace_) rtrace_->close();
    /* A step-loop error takes precedence over the transport's status. */
    const int ls = loop_status_.load(std::memory_order_acquire);
    /* Only a clean stop: after an error the device or the cache may be in any state. */
    if (serving && ls >= 0 && s >= 0) {
        drain_p2p_snaps();
        prefix_file_save();
    }
    return ls < 0 ? ls : s;
}

/* The state slots a sequence owns, one per KV group, -1 where the group is not stateful. Read from
 * rank 0 and applied to every rank: only rank 0's KVManager tracks sequences (kv_iface_), and
 * every rank's pool has identical geometry, so a slot index means the same offset everywhere. */
/* ------------------------------------------------------------------ disaggregated prefill */
/* docs/DISAGG.md. The prefill end's half is a copy out that belongs to a request instead of to the
 * idle tiers; the decode end's half is a restore whose bytes come from a parcel instead of the
 * tiers' arena. Both run on the step thread through the tiers' own TierExec, so they inherit its
 * ordering: a copy out waits for everything the compute stream had been given, and the step that
 * reads restored blocks waits for the restore. */

int64_t Engine::handoff_point(int64_t n_prompt) const {
    if (!parcel_layout_.valid() || !cfg_.prefix_cache || ranks_.empty()) return 0;
    /* State with no snapshot store: a hit resumes nowhere, with or without a parcel. */
    if (ranks_[0]->kv.checkpoint_bytes() > 0 && parcel_layout_.snap_bytes <= 0) return 0;
    /* --prefix-resume exact with nothing to snapshot: a hit steps back to the cold run's chunk
     * grid (Scheduler::admit_one), so this engine would compute up to a chunk again. */
    if (geo_.exact && parcel_layout_.snap_bytes <= 0) return 0;
    const int64_t q = std::lcm(std::max<int64_t>(geo_.quantum, 1), parcel_layout_.block_tokens);
    const int64_t own = std::max<int64_t>(1, sched_.draft_refill());
    const int64_t h = (n_prompt - own) / q * q;
    return h >= std::max<int64_t>(cfg_.handoff_min_tokens, q) ? h : 0;
}

bool Engine::handoff_range(const std::vector<int32_t>& prompt, int64_t* from, int64_t* to) {
    const int64_t h = handoff_point((int64_t)prompt.size());
    if (h <= 0) return false;
    static const std::vector<MMContentKey> kNoMedia;
    int64_t held = 0, reuse = 0;
    {
        const auto lk = sched_.hold();
        reuse = ranks_[0]->prefix.probe(prompt, kNoMedia, h, &held);
    }
    if (h - reuse < cfg_.handoff_min_tokens) return false;
    *from = std::min(held, h);
    *to = h;
    return true;
}

bool Engine::enable_handoff_p2p(const ParcelLayout& want) {
    if (!want.p2p_arena || !want.p2p_arena->enabled()) return false;
    if ((int32_t)parcel_layout_.devices.size() != parcel_layout_.tp ||
        (int32_t)want.devices.size() != want.tp ||
        want.p2p_arena->tp() != want.tp)
        return false;
    bool exact_paged = parcel_layout_.paged_exact_match(want);
    if (exact_paged) {
        for (int32_t r = 0; r < want.tp; ++r) {
            if ((size_t)r >= ranks_.size() ||
                want.p2p_arena->rank_entry_bytes(r) != ranks_[(size_t)r]->tierx.entry_bytes()) {
                exact_paged = false;
                break;
            }
        }
    }
    if (!exact_paged) {
        if (parcel_layout_.paged_groups.size() != want.paged_groups.size()) return false;
        for (size_t gi = 0; gi < want.paged_groups.size(); ++gi) {
            if ((int32_t)parcel_layout_.paged_groups[gi].rank_group_off.size() != parcel_layout_.tp ||
                (int32_t)want.paged_groups[gi].rank_group_off.size() != want.tp ||
                (int32_t)want.paged_groups[gi].rank_layer_off.size() != want.tp ||
                (int32_t)want.paged_groups[gi].rank_layer_bytes.size() != want.tp)
                return false;
        }
    }

    std::lock_guard<std::mutex> lk(p2p_peers_mu_);
    auto ensure_pair = [&](int pre_dev, int dec_dev) -> bool {
        if (pre_dev < 0 || dec_dev < 0 || pre_dev == dec_dev) return false;
        for (const auto& pr : p2p_peers_ok_)
            if (pr.first == pre_dev && pr.second == dec_dev) return true;
        if (dev_peer_access(pre_dev, dec_dev) != 1) return false;
        if (rad_dev_enable_peer(pre_dev, dec_dev) != RAD_OK) return false;
        p2p_peers_ok_.emplace_back(pre_dev, dec_dev);
        return true;
    };
    const bool exact_snap = parcel_layout_.geom_matches(want);
    std::vector<std::pair<int32_t, int32_t>> needed;
    auto add_pair = [&](int32_t pr, int32_t dr) {
        for (const auto& kv : needed) if (kv.first == pr && kv.second == dr) return;
        needed.emplace_back(pr, dr);
    };
    std::vector<ParcelSliceSpan> spans;
    if (exact_paged) {
        for (int32_t r = 0; r < want.tp; ++r) add_pair(r, r);
    } else {
        for (size_t gi = 0; gi < want.paged_groups.size(); ++gi) {
            const auto& pg = parcel_layout_.paged_groups[gi];
            const auto& dg = want.paged_groups[gi];
            for (int32_t dr = 0; dr < want.tp; ++dr) {
                if (!parcel_intersect_intervals(pg.rank_layer_off, pg.rank_layer_bytes,
                                                dg.rank_layer_off[(size_t)dr],
                                                dg.rank_layer_bytes[(size_t)dr], &spans))
                    return false;
                for (const ParcelSliceSpan& sp : spans) add_pair(sp.pre_rank, dr);
            }
        }
    }
    /* Whenever snapshots take the sliced P2P path (!geom_matches, including same-TP conv padding
     * where replicated snap groups are pushed by rank 0 to all decode ranks), enable every
     * (pre_rank, dec_rank) pair that exchanges snapshot bytes. */
    if (!exact_snap && parcel_layout_.snap_groups.size() == want.snap_groups.size()) {
        std::vector<ParcelSnapSpan> s_spans;
        for (size_t gi = 0; gi < want.snap_groups.size(); ++gi) {
            const auto& pg = parcel_layout_.snap_groups[gi];
            const auto& dg = want.snap_groups[gi];
            const bool ok = dg.kind == RAD_KV_CONV
                ? ParcelLayout::conv_slice_spans(pg, parcel_layout_.tp, dg, want.tp, &s_spans)
                : ParcelLayout::snap_slice_spans(pg, parcel_layout_.tp, dg, want.tp, &s_spans);
            if (ok)
                for (const ParcelSnapSpan& sp : s_spans) add_pair(sp.pre_rank, sp.dec_rank);
        }
    }
    if (needed.empty()) return false;
    for (const auto& kv : needed)
        if (!ensure_pair(parcel_layout_.devices[(size_t)kv.first],
                         want.devices[(size_t)kv.second]))
            return false;
    /* Register a wake callback on decode's P2P arena once so prefill wakes immediately when
     * decode recycles staging slots instead of polling under backpressure. Unregistered in
     * ~Engine() before sched_ is destroyed. */
    bool have_wake = false;
    for (auto it = p2p_arena_wakes_.begin(); it != p2p_arena_wakes_.end(); ) {
        auto a = it->first.lock();
        if (!a) { it = p2p_arena_wakes_.erase(it); continue; }
        if (a.get() == want.p2p_arena.get()) { have_wake = true; break; }
        ++it;
    }
    if (!have_wake) {
        const uint64_t wid = want.p2p_arena->add_wake([this] {
            notify_export_pump();
            sched_.wake();
        });
        if (wid != 0) p2p_arena_wakes_.emplace_back(want.p2p_arena, wid);
    }
    return true;
}

std::shared_ptr<KVParcel> Engine::parcel_take(int64_t first_token, int64_t n_tokens,
                                              const ParcelLayout& want) {
    if (!parcel_pool_ || !parcel_layout_.valid()) return nullptr;
    if (!parcel_layout_.matches(want, want.mixed_quant)) {
        hand_.import_refused.fetch_add(1);
        if (parcel_layout_.compatible_with(want)) {
            if (!take_mixed_warned_.exchange(true)) {
                RAD_WARN("handoff: the prefill and decode ends serve different containers with the "
                         "same architecture, vocabulary and KV/state layout; set --handoff-mixed-quant "
                         "(handoff-mixed-quant: true) on the decode end to enable disaggregated "
                         "quantization across containers. Prompts are computed on the decode end. "
                         "Said once.");
            }
        } else if (!take_warned_.exchange(true)) {
            RAD_WARN("handoff: a decode end asked for a parcel of another layout than this "
                     "prefill end's (TP=%d %s a slot for %lld tokens and %s of state, here TP=%d "
                     "%s, %lld and %s): the two ends must match on architecture, vocabulary, "
                     "cache dtypes, rotary scaling and state layout (same --tp, or TP=1 prefill "
                     "-> TP=N decode). Its prompts are computed on the decode end. Said once.",
                     (int)want.tp,
                     humanb(want.slot_bytes).c_str(), (long long)want.block_tokens,
                     humanb(want.snap_bytes).c_str(),
                     (int)parcel_layout_.tp,
                     humanb(parcel_layout_.slot_bytes).c_str(),
                     (long long)parcel_layout_.block_tokens,
                     humanb(parcel_layout_.snap_bytes).c_str());
        }
        return nullptr;
    }
    if (enable_handoff_p2p(want)) {
        if (auto p = parcel_pool_->take_p2p(want, first_token, n_tokens)) {
            if (!take_p2p_noted_.exchange(true)) {
                RAD_INFO("handoff: direct GPU-to-GPU P2P VRAM push active (TP=%d prefill -> "
                         "TP=%d decode, %s/card decode staging)",
                         (int)parcel_layout_.tp, (int)want.tp,
                         humanb(want.p2p_arena->cap_bytes_per_card()).c_str());
            }
            return p;
        }
    }
    return parcel_pool_->take(first_token, n_tokens);
}

Engine::HandoffStats Engine::handoff_stats() const {
    HandoffStats s;
    s.exports = hand_.exports.load();
    s.export_failed = hand_.export_failed.load();
    s.export_bytes = hand_.export_bytes.load();
    s.export_ns = hand_.export_ns.load();
    s.imports = hand_.imports.load();
    s.import_entries = hand_.import_entries.load();
    s.import_bytes = hand_.import_bytes.load();
    s.import_ns = hand_.import_ns.load();
    s.import_refused = hand_.import_refused.load();
    s.import_short = hand_.import_short.load();
    s.import_failed = hand_.import_failed.load();
    s.p2p_stream_chunks_out = hand_.p2p_stream_chunks_out.load();
    s.p2p_stream_chunks_in = hand_.p2p_stream_chunks_in.load();
    s.p2p_backpressure_ns = hand_.p2p_backpressure_ns.load();
    if (p2p_parcel_arena_ && p2p_parcel_arena_->enabled()) {
        s.p2p_ring_cap_slots = p2p_parcel_arena_->capacity_slots();
        s.p2p_ring_free_slots = p2p_parcel_arena_->free_slots_count();
    }
    if (parcel_pool_) s.pool = parcel_pool_->stats();
    return s;
}

void Engine::export_pump_start() {
    if (export_thread_.joinable()) return;
    {
        std::lock_guard<std::mutex> qlk(export_q_mu_);
        export_stop_ = false;
    }
    export_thread_ = std::thread([this] { export_pump_loop(); });
}

void Engine::export_pump_stop() {
    if (!export_thread_.joinable()) return;
    {
        std::lock_guard<std::mutex> qlk(export_q_mu_);
        export_stop_ = true;
    }
    export_q_cv_.notify_all();
    export_thread_.join();
}

void Engine::drain_export_pump() {
    if (!export_thread_.joinable()) return;
    std::unique_lock<std::mutex> qlk(export_q_mu_);
    export_done_cv_.wait(qlk, [&] {
        return export_inflight_.load(std::memory_order_acquire) == 0;
    });
}

void Engine::notify_export_pump() {
    {
        std::lock_guard<std::mutex> qlk(export_q_mu_);
    }
    export_q_cv_.notify_all();
}

void Engine::export_pump_loop() {
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    for (;;) {
        Export x;
        {
            std::unique_lock<std::mutex> qlk(export_q_mu_);
            export_q_cv_.wait(qlk, [&] { return export_stop_ || !export_q_.empty(); });
            if (export_q_.empty()) {
                if (export_stop_) break;
                continue;
            }
            x = std::move(export_q_.front());
            export_q_.pop_front();
        }
        export_run_one(x);
        /* Recycle ExportEvents once this is the final sub-chunk holding it (FIFO single worker). */
        if (x.ready_ev && x.ready_ev.use_count() == 1) {
            std::lock_guard<std::mutex> qlk(export_q_mu_);
            if (export_ev_pool_.size() < 16)
                export_ev_pool_.push_back(std::move(x.ready_ev));
        }
        x.ready_ev.reset();
        const int64_t rem = export_inflight_.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (rem == 0) {
            {
                std::lock_guard<std::mutex> qlk(export_q_mu_);
            }
            export_done_cv_.notify_all();
            sched_.wake();
        }
    }
}

int Engine::export_plan_kv_locked(const Export& x, std::vector<TierJob>* jobs) {
    KVParcel& p = *x.parcel;
    Rank& lead = *ranks_[0];
    const PrefixCache& pc = lead.prefix;
    if (p.layout != parcel_layout_ || (!p.arena() && !p.p2p_arena)) return RAD_E_SHAPE;
    const std::vector<int32_t>& cg = pc.cached_groups();
    const int64_t from_e = x.from_entry, to_e = x.to_entry;
    const int64_t n = to_e - from_e;
    if (n < 0 || cg.empty() || from_e < p.first_entry() || to_e > p.end_entry() ||
        p.end_entry() * pc.block_size() != p.n_tokens)
        return RAD_E_INVAL;
    if (p.p2p_streaming) {
        if ((int64_t)x.chunk_slots.size() != n) return RAD_E_STATE;
    } else {
        if ((int64_t)p.slots.size() < (to_e - p.first_entry())) return RAD_E_STATE;
    }

    /* The chunk's entries from the sequence's own tables, in the entry's block order
     * (PrefixCache::entry_groups). The sequence holds these blocks until the copy has landed, so
     * nothing is asked of the cache: it may not have published the prompt yet. */
    jobs->assign((size_t)n, TierJob{});
    for (int64_t e = 0; e < n; ++e) {
        TierJob& j = (*jobs)[(size_t)e];
        j.kind = TierJob::Kind::WriteBack;
        j.host_slot = p.p2p_streaming
            ? x.chunk_slots[(size_t)e]
            : p.slots[(size_t)((from_e - p.first_entry()) + e)];
        j.bytes = p.layout.slot_bytes;
    }
    for (size_t g = 0; g < cg.size(); ++g) {
        const int64_t per = pc.blocks_per_entry(g);
        if (lead.kv.first_block_pos(x.id, cg[g]) != 0) return RAD_E_STATE;
        const std::vector<int32_t>& bt = lead.kv.block_table(x.id, cg[g]);
        if ((int64_t)bt.size() < to_e * per) return RAD_E_STATE;
        for (int64_t e = 0; e < n; ++e)
            for (int64_t k = 0; k < per; ++k)
                (*jobs)[(size_t)e].blocks.push_back(bt[(size_t)((from_e + e) * per + k)]);
    }
    return RAD_OK;
}

bool Engine::export_fence_async(const Export& x, bool wait_snap) {
    int st = (wait_snap && x.ready_ev) ? sync_dev_events(x.ready_ev->ev, x.ready_ev->dev) : RAD_OK;
    const int ts = drain_tier_streams();
    if (ts < 0 && st >= 0) st = ts;
    if (st >= 0) return true;
    RAD_ERR("handoff: a failed copy out could not be stopped (%s); its parcel of %s stays out of "
            "the pool", rad_strerror(st),
            x.parcel ? humanb(x.parcel->bytes()).c_str() : "0 B");
    if (x.parcel) {
        std::lock_guard<std::mutex> qlk(export_q_mu_);
        parcel_kept_.push_back(x.parcel);
    }
    return false;
}

void Engine::export_run_one(Export& x) {
    auto count_export_fail = [&](KVParcel* p) {
        if (!p || !p->export_failed_counted.exchange(true, std::memory_order_acq_rel))
            hand_.export_failed.fetch_add(1);
    };
    auto sync_ready_events = [&]() -> int {
        return x.ready_ev ? sync_dev_events(x.ready_ev->ev, x.ready_ev->dev) : RAD_OK;
    };

    const bool snap_active = x.is_final && (x.snap_queued || (x.parcel && x.parcel->has_snapshot));

    if (x.parcel && x.parcel->p2p_streaming) {
        if (x.parcel->stream_failed.load(std::memory_order_acquire)) {
            const bool f = snap_active ? (sync_ready_events() >= 0) : true;
            if (!x.chunk_slots.empty() && x.parcel->p2p_arena) {
                x.parcel->p2p_arena->free_slots(x.chunk_slots);
                x.chunk_slots.clear();
            }
            if (!f) (void)export_fence_async(x, /*wait_snap=*/true);
            count_export_fail(x.parcel.get());
            sched_.finish_export(x.id, x.gen, RAD_E_FULL, /*fenced=*/f, x.is_final);
            return;
        }
        const int64_t n_chunk = x.to_entry - x.from_entry;
        if (n_chunk > 0 && x.chunk_slots.empty()) {
            uint64_t wait_t0 = 0;
            for (;;) {
                if (x.parcel->p2p_arena &&
                    x.parcel->p2p_arena->alloc_runs(n_chunk, &x.chunk_slots))
                    break;
                bool still_live = true;
                {
                    const auto lk = sched_.hold();
                    still_live = sched_.export_live_locked(x.id, x.gen, x.is_final);
                }
                if (!still_live) {
                    const bool f = (snap_active || x.snap_queued)
                                       ? export_fence_async(x, /*wait_snap=*/true)
                                       : true;
                    if (x.is_final && x.snap_queued)
                        sched_.finish_export_snap(x.id, x.gen, /*fenced=*/f);
                    return;
                }
                if (x.parcel->stream_failed.load(std::memory_order_acquire)) {
                    const bool f = snap_active ? export_fence_async(x, /*wait_snap=*/true) : true;
                    count_export_fail(x.parcel.get());
                    sched_.finish_export(x.id, x.gen, RAD_E_FULL, /*fenced=*/f, x.is_final);
                    return;
                }
                bool stopped = stopping_.load(std::memory_order_acquire);
                if (!stopped) {
                    std::lock_guard<std::mutex> qlk(export_q_mu_);
                    stopped = export_stop_;
                }
                const uint64_t now = rad_mono_ns();
                if (wait_t0 == 0) wait_t0 = now;
                if (stopped || now - wait_t0 >= 5000000000ull) {
                    if (!stopped) {
                        RAD_WARN("handoff: P2P streaming timed out waiting for %lld staging slot(s) "
                                 "on decode card(s)", (long long)n_chunk);
                    }
                    const bool f = snap_active ? export_fence_async(x, /*wait_snap=*/true) : true;
                    x.parcel->stream_failed.store(true, std::memory_order_release);
                    count_export_fail(x.parcel.get());
                    sched_.finish_export(x.id, x.gen, stopped ? RAD_E_CANCELLED : RAD_E_FULL,
                                         /*fenced=*/f, x.is_final);
                    return;
                }
                const uint64_t w0 = rad_mono_ns();
                {
                    std::unique_lock<std::mutex> qlk(export_q_mu_);
                    export_q_cv_.wait_for(qlk, std::chrono::milliseconds(10));
                }
                hand_.p2p_backpressure_ns.fetch_add((int64_t)(rad_mono_ns() - w0),
                                                    std::memory_order_relaxed);
            }
        }
    }

    std::vector<TierJob> jobs;
    int st = RAD_OK;
    bool live = true;
    {
        const auto lk = sched_.hold();
        live = sched_.begin_export_locked(x.id, x.gen, x.is_final);
        if (live) {
            if (x.snap_err < 0) st = x.snap_err;
            else st = export_plan_kv_locked(x, &jobs);
        }
    }
    if (!live) {
        const bool f = (snap_active || x.snap_queued)
                           ? export_fence_async(x, /*wait_snap=*/true)
                           : true;
        if (!x.chunk_slots.empty() && x.parcel && x.parcel->p2p_arena) {
            x.parcel->p2p_arena->free_slots(x.chunk_slots);
            x.chunk_slots.clear();
        }
        if (x.is_final && x.snap_queued)
            sched_.finish_export_snap(x.id, x.gen, /*fenced=*/f);
        return; /* preempted or closed meanwhile */
    }

    int res = 0;
    bool fenced = true;
    if (st == RAD_OK && jobs.empty()) {
        if (snap_active) st = sync_ready_events();
        if (st == RAD_OK) {
            res = 1;
            fenced = true;
        }
    } else if (st == RAD_OK) {
        std::vector<TierExec::P2PPush> p2p_push;
        if (x.parcel->is_p2p()) {
            const ParcelLayout& dec = x.parcel->p2p_target_layout;
            P2PParcelArena* pa = x.parcel->p2p_arena.get();
            p2p_push.resize(ranks_.size());
            if (parcel_layout_.paged_exact_match(dec)) {
                for (size_t i = 0; i < ranks_.size(); ++i) {
                    TierExec::P2PPush::Target t;
                    t.arena = pa;
                    t.dec_rank = (int)i;
                    t.dec_entry_bytes = pa->rank_entry_bytes((int)i);
                    p2p_push[i].targets.push_back(std::move(t));
                }
            } else {
                /* Arbitrary heterogeneous M -> N TP slicing: each prefill rank `pr` pushes its
                 * exact disjoint byte intervals directly into each overlapping decode rank `dr`'s
                 * VRAM staging slab via 2D strided P2P posted writes. */
                std::vector<ParcelSliceSpan> spans;
                for (size_t pr = 0; pr < ranks_.size(); ++pr) {
                    for (int32_t dr = 0; dr < dec.tp; ++dr) {
                        TierExec::P2PPush::Target t;
                        t.arena = pa;
                        t.dec_rank = dr;
                        t.dec_entry_bytes = pa->rank_entry_bytes(dr);
                        for (size_t gi = 0; gi < dec.paged_groups.size(); ++gi) {
                            const ParcelLayout::PagedGroup& pg = parcel_layout_.paged_groups[gi];
                            const ParcelLayout::PagedGroup& dg = dec.paged_groups[gi];
                            const int64_t dlb = dg.rank_layer_bytes[(size_t)dr];
                            if (dlb <= 0) continue;
                            if (!parcel_intersect_intervals(pg.rank_layer_off, pg.rank_layer_bytes,
                                                            dg.rank_layer_off[(size_t)dr], dlb,
                                                            &spans))
                                continue;
                            for (const ParcelSliceSpan& sp : spans) {
                                if (sp.pre_rank != (int32_t)pr) continue;
                                TierExec::P2PPush::Group g;
                                g.pre_group_off   = pg.rank_group_off[pr];
                                g.pre_layer_bytes = pg.rank_layer_bytes[pr];
                                g.pre_slice_off   = sp.pre_off;
                                g.dec_group_off   = dg.rank_group_off[(size_t)dr];
                                g.dec_layer_bytes = dlb;
                                g.dec_slice_off   = sp.dec_off;
                                g.slice_bytes     = sp.len;
                                g.n_layers        = dg.n_layers;
                                t.groups.push_back(g);
                            }
                        }
                        if (!t.groups.empty()) p2p_push[pr].targets.push_back(std::move(t));
                    }
                }
            }
        }
        std::vector<int> copy_st(ranks_.size(), 0);
        {
            std::lock_guard<std::mutex> tlk(tierx_mu_);
            for (size_t i = 0; i < ranks_.size(); ++i) {
                if (!p2p_push.empty() && p2p_push[i].targets.empty()) {
                    copy_st[i] = 2;
                    continue;
                }
                const TierExec::P2PPush* pp = p2p_push.empty() ? nullptr : &p2p_push[i];
                RadEvent cev = (x.ready_ev && i < x.ready_ev->ev.size()) ? x.ready_ev->ev[i] : nullptr;
                const int cs = ranks_[i]->tierx.issue_copy(jobs, nullptr, x.parcel->arena(), pp, cev);
                if (cs < 0) copy_st[i] = cs;
            }
        }
        bool good = true;
        for (size_t i = 0; i < ranks_.size(); ++i) {
            if (copy_st[i] == 2) {
                if (snap_active && x.ready_ev && i < x.ready_ev->ev.size() && x.ready_ev->ev[i]) {
                    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[i]->device);
                    const int es = rad_event_sync(x.ready_ev->ev[i]);
                    copy_st[i] = es < 0 ? es : 1;
                } else {
                    copy_st[i] = 1;
                }
            } else if (copy_st[i] == 0) {
                copy_st[i] = ranks_[i]->tierx.wait_copy();
            }
            if (copy_st[i] < 0) good = false;
        }
        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
        if (good) {
            res = 1;
            fenced = true;
        } else {
            st = RAD_E_DEVICE;
            fenced = export_fence_async(x, /*wait_snap=*/snap_active);
        }
    }

    if (res <= 0 && st != RAD_OK) {
        RAD_WARN("handoff: request %llu's %s of %lld tokens could not be copied out: %s",
                 (unsigned long long)x.id, x.is_final ? "prefix" : "streamed chunk",
                 (long long)x.parcel->n_tokens, rad_strerror(st));
        if (jobs.empty() && snap_active)
            fenced = export_fence_async(x, /*wait_snap=*/true);
        res = st;
    }

    const int64_t chunk_n = std::max<int64_t>(0, x.to_entry - x.from_entry);
    if (!x.is_final) {
        int fin_st = res > 0 ? RAD_OK : (res < 0 ? res : RAD_E_DEVICE);
        if (res > 0 && x.parcel && x.parcel->p2p_stream_sink && !x.chunk_slots.empty()) {
            hand_.export_bytes.fetch_add(chunk_n * x.parcel->layout.slot_bytes);
            hand_.p2p_stream_chunks_out.fetch_add(1, std::memory_order_relaxed);
            x.parcel->streamed_entries.fetch_add(chunk_n, std::memory_order_relaxed);
            x.parcel->streamed_chunks.fetch_add(1, std::memory_order_relaxed);
            P2PStreamChunk sc;
            sc.parcel = x.parcel;
            sc.from_entry = x.from_entry;
            sc.to_entry = x.to_entry;
            sc.slots = std::move(x.chunk_slots);
            sc.prompt = x.parcel->stream_prompt;
            if (!x.parcel->p2p_stream_sink->push(std::move(sc))) {
                x.parcel->stream_failed.store(true, std::memory_order_release);
                count_export_fail(x.parcel.get());
                fin_st = RAD_E_FULL;
            }
        } else {
            if (fenced && !x.chunk_slots.empty() && x.parcel && x.parcel->p2p_arena) {
                x.parcel->p2p_arena->free_slots(x.chunk_slots);
                x.chunk_slots.clear();
            }
            if (res <= 0 && x.parcel) {
                x.parcel->stream_failed.store(true, std::memory_order_release);
                count_export_fail(x.parcel.get());
            }
        }
        sched_.finish_export(x.id, x.gen, fin_st, fenced, /*is_final=*/false);
        return;
    }

    if (x.parcel->p2p_streaming) {
        x.parcel->tail_first_entry = x.from_entry;
        x.parcel->slots = std::move(x.chunk_slots);
    }
    x.parcel->export_ns = rad_mono_ns() - x.t0;
    if (res > 0) {
        hand_.exports.fetch_add(1);
        const int64_t tail_bytes = chunk_n * x.parcel->layout.slot_bytes +
                                   (x.parcel->has_snapshot ? x.parcel->layout.snap_bytes : 0);
        hand_.export_bytes.fetch_add(tail_bytes);
        hand_.export_ns.fetch_add((int64_t)x.parcel->export_ns);
    } else {
        count_export_fail(x.parcel.get());
    }
    sched_.finish_export(x.id, x.gen, res > 0 ? RAD_OK : res, fenced, /*is_final=*/true);
}

/* A snapshot is hundreds of MiB (409 on the Gemma 4 31B at two ranks), and this copy runs on the
 * step thread under the scheduler's lock, where every sequence decoding on this engine waits for
 * it. One thread took about 30 ms over the 31B's (21 handoffs that brought the snapshot alone,
 * 0.66 s, on an EPYC 7543P). The pieces are disjoint and the memory channels carry several, so a
 * few short-lived threads cut it by their number, up to where the channels are the bound. Not
 * yet timed on that host. */
static void copy_wide(void* dst, const void* src, size_t n) {
    constexpr size_t kPiece = (size_t)32 << 20;
    const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
    const size_t want = std::min<size_t>({ (size_t)8, hw, n / kPiece });
    if (want <= 1) {
        std::memcpy(dst, src, n);
        return;
    }
    const size_t each = n / want;
    std::vector<std::thread> th;
    th.reserve(want - 1);
    for (size_t i = 1; i < want; ++i) {
        const size_t off = i * each, len = i + 1 == want ? n - off : each;
        th.emplace_back([=] { std::memcpy((char*)dst + off, (const char*)src + off, len); });
    }
    std::memcpy(dst, src, each);
    for (std::thread& t : th) t.join();
}

/* Reserve all KV block ids for an imported chunk/parcel, or none: a cut reservation is given back
 * and retried after trimming/evicting idle cache entries (up to 3 rounds). Returns false if
 * `rescan()` reports the prompt's own chain was broken; otherwise sets `*got_out` to the reserved
 * count (equals `jobs->size()` on success). */
static bool reserve_import_jobs(TierExec& tierx, PrefixCache& pc,
                                const std::vector<int32_t>& prompt,
                                const std::vector<MMContentKey>& no_media,
                                const std::vector<int32_t>& slots, int64_t base_entry,
                                int64_t slot_bytes, std::vector<int64_t>& at,
                                std::vector<TierJob>* jobs, size_t* got_out,
                                const std::function<bool()>& rescan) {
    constexpr int kRounds = 3;
    size_t got = 0;
    for (int round = 0; round < kRounds; ++round) {
        jobs->assign(at.size(), TierJob{});
        for (size_t i = 0; i < at.size(); ++i) {
            (*jobs)[i].kind = TierJob::Kind::ToDevice;
            (*jobs)[i].host_slot = slots[(size_t)(at[i] - base_entry)];
            (*jobs)[i].bytes = slot_bytes;
        }
        tierx.reserve_restore(*jobs);
        got = 0;
        while (got < jobs->size() && !(*jobs)[got].blocks.empty()) ++got;
        if (got == jobs->size()) break;
        const int64_t lack = (int64_t)(jobs->size() - got);
        tierx.unreserve(*jobs);
        if (round + 1 == kRounds) break;
        int64_t freed = pc.trim_for(prompt, no_media, lack);
        if (freed < lack) freed += pc.evict_for(prompt, no_media, lack - freed);
        if (freed <= 0) break;
        if (!rescan()) return false;
        if (at.empty()) { got = 0; jobs->clear(); break; }
    }
    *got_out = got;
    return true;
}

void Engine::drain_stream_imports() {
    if (!p2p_stream_sink_ || !p2p_stream_sink_->pending()) return;
    const auto lk = sched_.hold();
    drain_stream_imports_locked();
}

void Engine::drain_stream_imports_locked() {
    if (!p2p_stream_sink_ || !p2p_stream_sink_->pending()) return;
    std::vector<P2PStreamChunk> chunks;
    p2p_stream_sink_->take_all(&chunks);
    if (chunks.empty()) return;

    Rank& lead = *ranks_[0];
    PrefixCache& pc = lead.prefix;
    static const std::vector<MMContentKey> kNoMedia;

    struct LaunchedChunk {
        P2PStreamChunk ch;
        std::vector<int64_t> at;
        std::vector<TierJob> jobs;
        std::vector<std::vector<char>> mine;
    };
    std::vector<LaunchedChunk> launched;
    launched.reserve(chunks.size());
    /* Earliest from_entry already launched in this batch per parcel (not yet indexed in pc). */
    std::vector<std::pair<const KVParcel*, int64_t>> batch_from;
    auto floor_for = [&](const KVParcel* p, int64_t from_e) {
        for (const auto& pr : batch_from)
            if (pr.first == p) return std::min(pr.second, from_e);
        return from_e;
    };
    auto note_batch = [&](const KVParcel* p, int64_t from_e) {
        for (auto& pr : batch_from)
            if (pr.first == p) { pr.second = std::min(pr.second, from_e); return; }
        batch_from.emplace_back(p, from_e);
    };
    auto recycle_chunk = [](P2PStreamChunk& c) {
        if (c.parcel && c.parcel->p2p_arena && !c.slots.empty()) {
            c.parcel->p2p_arena->free_slots(c.slots);
            c.slots.clear();
        }
    };

    for (P2PStreamChunk& ch : chunks) {
        if (!ch.parcel || !ch.parcel->p2p_arena || !ch.prompt || ch.slots.empty()) {
            recycle_chunk(ch);
            continue;
        }
        KVParcel& p = *ch.parcel;
        if (p.stream_failed.load(std::memory_order_acquire) ||
            !lead.tierx.enabled() || !pc.enabled() ||
            !p.layout.matches(parcel_layout_, cfg_.handoff_mixed_quant) ||
            ch.to_entry <= ch.from_entry ||
            (int64_t)ch.slots.size() != (ch.to_entry - ch.from_entry) ||
            ch.to_entry * pc.block_size() > (int64_t)ch.prompt->size()) {
            p.stream_failed.store(true, std::memory_order_release);
            recycle_chunk(ch);
            continue;
        }
        if (!import_stream_noted_) {
            import_stream_noted_ = true;
            RAD_INFO("handoff: chunk-level P2P KV streaming active (local HBM scatter + immediate "
                     "staging recycle on %zu decode rank(s), %s/card ring)", ranks_.size(),
                     humanb(p.p2p_arena->cap_bytes_per_card()).c_str());
        }

        const int64_t chain_floor = floor_for(&p, ch.from_entry);
        std::vector<int64_t> all_at, at;
        auto scan_absent = [&]() -> bool {
            all_at.clear();
            at.clear();
            pc.absent(*ch.prompt, kNoMedia, ch.to_entry, &all_at);
            if (!all_at.empty() && all_at.front() < chain_floor) return false;
            for (int64_t b : all_at)
                if (b >= ch.from_entry && b < ch.to_entry) at.push_back(b);
            return true;
        };
        if (!scan_absent()) {
            p.stream_failed.store(true, std::memory_order_release);
            recycle_chunk(ch);
            continue;
        }
        if (at.empty()) {
            recycle_chunk(ch);
            continue;
        }

        int64_t need = (int64_t)at.size() - pc.restore_room();
        if (need > 0) {
            const int64_t k = pc.trim_for(*ch.prompt, kNoMedia, need);
            if (k < need && flush_copies()) (void)pc.trim_for(*ch.prompt, kNoMedia, need - k);
            need = (int64_t)at.size() - pc.restore_room();
        }
        if (need > 0) {
            (void)pc.evict_for(*ch.prompt, kNoMedia, need);
            if (!scan_absent()) {
                p.stream_failed.store(true, std::memory_order_release);
                recycle_chunk(ch);
                continue;
            }
            if (at.empty()) {
                recycle_chunk(ch);
                continue;
            }
            need = (int64_t)at.size() - pc.restore_room();
        }
        if (need > 0) {
            p.stream_failed.store(true, std::memory_order_release);
            recycle_chunk(ch);
            continue;
        }

        std::vector<TierJob> jobs;
        size_t got = 0;
        const bool chain_ok = reserve_import_jobs(lead.tierx, pc, *ch.prompt, kNoMedia, ch.slots,
                                                  ch.from_entry, p.layout.slot_bytes, at, &jobs,
                                                  &got, scan_absent);
        if (!chain_ok || (!jobs.empty() && got < jobs.size())) {
            p.stream_failed.store(true, std::memory_order_release);
            recycle_chunk(ch);
            continue;
        }
        if (jobs.empty()) {
            recycle_chunk(ch);
            continue;
        }

        /* Enqueue fast local HBM scatter on each decode rank without spawning per-chunk OS
         * threads; all chunks in this batch share one ev_restore_ sync below. */
        const P2PParcelArena* p2p_in = p.p2p_arena.get();
        std::vector<std::vector<char>> mine(ranks_.size());
        {
            std::lock_guard<std::mutex> tlk(tierx_mu_);
            (void)lead.tierx.issue_restore(jobs, lead.ctx.stream(), &mine[0], nullptr,
                                           /*reserved=*/true, nullptr, p2p_in, 0);
            for (size_t i = 1; i < ranks_.size(); ++i) {
                std::vector<TierJob> copy_jobs = jobs;
                (void)ranks_[i]->tierx.issue_restore(copy_jobs, ranks_[i]->ctx.stream(), &mine[i],
                                                     nullptr, /*reserved=*/true, nullptr,
                                                     p2p_in, (int)i);
            }
            if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
        }

        note_batch(&p, ch.from_entry);
        LaunchedChunk lc;
        lc.ch = std::move(ch);
        lc.at = std::move(at);
        lc.jobs = std::move(jobs);
        lc.mine = std::move(mine);
        launched.push_back(std::move(lc));
    }

    if (launched.empty()) return;

    /* Wait once for ev_restore_ across all decode ranks (~0.1 ms, independent of unrelated
     * Mover / writeback transfers on the shared stream) before indexing and recycling slots. */
    const int ds = drain_restore_events();
    for (LaunchedChunk& lc : launched) {
        KVParcel& p = *lc.ch.parcel;
        if (ds < 0) {
            /* Unfenced GPU scatter: never free reserved blocks or staging slots while any rank's
             * transfer might still read/write them. */
            p.stream_failed.store(true, std::memory_order_release);
            continue;
        }
        bool failed = false;
        for (size_t r = 0; r < ranks_.size() && !failed; ++r) {
            for (size_t i = 0; i < lc.jobs.size(); ++i) {
                if (i >= lc.mine[r].size() || !lc.mine[r][i]) { failed = true; break; }
            }
        }
        if (failed) {
            /* ev_restore_ completed on all ranks (ds >= 0): safe to release ALL reserved blocks
             * (none are imported) and recycle staging slots. */
            lead.tierx.unreserve(lc.jobs);
            p.stream_failed.store(true, std::memory_order_release);
            recycle_chunk(lc.ch);
            continue;
        }
        std::vector<std::vector<int32_t>> blocks(lc.at.size());
        for (size_t i = 0; i < lc.jobs.size(); ++i) blocks[i] = std::move(lc.jobs[i].blocks);
        const int64_t took = pc.import_entries(*lc.ch.prompt, kNoMedia, lc.at, blocks);
        hand_.import_entries.fetch_add(took);
        hand_.import_bytes.fetch_add(took * parcel_layout_.slot_bytes);
        hand_.p2p_stream_chunks_in.fetch_add(1);
        recycle_chunk(lc.ch);
    }
}

void Engine::handoff_import(const Request& req) {
    KVParcel& p = *req.parcel_in;
    /* One attempt, whatever it brings: a refused admission asks again, and so does a second choice
     * of the same prompt. */
    if (p.imported) return;
    if (p.state.load(std::memory_order_acquire) != KVParcel::Ready) return;
    if (p2p_stream_sink_ && p2p_stream_sink_->pending()) drain_stream_imports_locked();
    p.imported = true;
    if (p.stream_failed.load(std::memory_order_acquire)) {
        hand_.import_failed.fetch_add(1);
        return;
    }
    const uint64_t t0 = rad_mono_ns();
    Rank& lead = *ranks_[0];
    PrefixCache& pc = lead.prefix;
    if (!lead.tierx.enabled() || !pc.enabled() ||
        !p.layout.matches(parcel_layout_, cfg_.handoff_mixed_quant) ||
        (!p.arena() && !p.p2p_arena)) {
        hand_.import_refused.fetch_add(1);
        if (!import_warned_) {
            import_warned_ = true;
            RAD_WARN("handoff: a parcel of another layout than this engine's was not taken in "
                     "(TP=%d %s a slot for %lld tokens and %s of state, here TP=%d %s, %lld and "
                     "%s): the two ends must match on architecture, vocabulary, cache dtypes and "
                     "state layout (same --tp, or heterogeneous TP=M prefill -> TP=N decode, and the "
                     "same container unless --handoff-mixed-quant is set). Its prompt is computed here. "
                     "Said once.",
                     (int)p.layout.tp,
                     humanb(p.layout.slot_bytes).c_str(), (long long)p.layout.block_tokens,
                     humanb(p.layout.snap_bytes).c_str(),
                     (int)parcel_layout_.tp,
                     humanb(parcel_layout_.slot_bytes).c_str(),
                     (long long)parcel_layout_.block_tokens,
                     humanb(parcel_layout_.snap_bytes).c_str());
        }
        return;
    }
    if (p.layout.container_sig != parcel_layout_.container_sig && !import_mixed_noted_) {
        import_mixed_noted_ = true;
        RAD_INFO("handoff: disaggregated quantization active -- taking prefixes from another "
                 "container with matching architecture, vocabulary and KV/state layout");
    }
    if (!p.layout.geom_matches(parcel_layout_) && !import_asym_noted_) {
        import_asym_noted_ = true;
        RAD_INFO("handoff: asymmetric parcel slicing active (TP=%d prefill -> TP=%d decode, "
                 "slot %s -> %s, snap %s -> %s)",
                 (int)p.layout.tp, (int)parcel_layout_.tp,
                 humanb(p.layout.slot_bytes).c_str(), humanb(parcel_layout_.slot_bytes).c_str(),
                 humanb(p.layout.snap_bytes).c_str(), humanb(parcel_layout_.snap_bytes).c_str());
    }
    if (p.is_p2p() && !import_p2p_noted_) {
        import_p2p_noted_ = true;
        RAD_INFO("handoff: direct P2P VRAM import active (local HBM scatter on %zu decode rank(s), "
                 "%s/card staging)", ranks_.size(),
                 humanb(p.p2p_arena->cap_bytes_per_card()).c_str());
    }
    /* The chain is keyed by the tokens and by whatever else changes what a block holds (an
     * adapter, a control vector, a picture). The prefill end computed plain text. */
    if (req.lora_uid != 0 || req.media || req.sp.use_control_vector) return;
    const int64_t n = p.end_entry(), e0 = p.first_entry();
    const int64_t tail_e0 = p.p2p_streaming ? p.tail_first_entry : e0;
    if (n <= 0 || p.n_tokens != n * pc.block_size() || p.n_tokens >= (int64_t)req.prompt.size())
        return;

    static const std::vector<MMContentKey> kNoMedia;
    std::vector<int64_t> at;
    pc.absent(req.prompt, kNoMedia, n, &at);
    /* The parcel starts where this cache held the prompt when it was asked for (or at
     * tail_first_entry for streaming P2P parcels whose earlier chunks were already imported into
     * PrefixCache). Any missing entry below tail_e0 is a gap nothing here fills. */
    if (!at.empty() && at.front() < tail_e0) {
        hand_.import_short.fetch_add(1);
        return;
    }
    const BlockHash key = pc.prefix_key(req.prompt, kNoMedia, p.n_tokens);
    const bool want_snap = p.has_snapshot && p.snapshot() && ck_store_.enabled() &&
                           ck_store_.slot_bytes() == parcel_layout_.snap_bytes &&
                           !pc.has_checkpoint(key);
    if (at.empty() && !want_snap) return;          /* this engine already holds all of it */

    /* Room, first as a restore makes it: entries with a landed host copy leave VRAM, then pending
     * copies are landed and those leave too. Then as an admission makes it for a sequence it has
     * no room for: the conversations idle longest are given up (this prompt's own chain last).
     * Without the parcel the request would take that room anyway, and compute the whole prompt
     * here, chunk by chunk, in front of every sequence decoding: one such prompt of 14.5K tokens
     * was a 0.7 s gap for four streams (two R9700s, the 31B), where the host tier was full and no
     * entry could leave for free. */
    int64_t need = (int64_t)at.size() - pc.restore_room();
    if (need > 0) {
        const int64_t k = pc.trim_for(req.prompt, kNoMedia, need);
        if (k < need && flush_copies()) (void)pc.trim_for(req.prompt, kNoMedia, need - k);
        need = (int64_t)at.size() - pc.restore_room();
    }
    if (need > 0) {
        (void)pc.evict_for(req.prompt, kNoMedia, need);
        need = (int64_t)at.size() - pc.restore_room();
        /* The eviction may have reached this prompt's own entries, when nothing else was left. */
        pc.absent(req.prompt, kNoMedia, n, &at);
        if (!at.empty() && at.front() < tail_e0) {
            hand_.import_short.fetch_add(1);
            return;
        }
        need = (int64_t)at.size() - pc.restore_room();
    }
    if (need > 0) {
        /* The admission this runs in is about to be refused for the same room, and is tried
         * again next step: so is the parcel, a bounded number of times. */
        if (++p.import_tries < KVParcel::kImportTries) {
            p.imported = false;
            return;
        }
        hand_.import_short.fetch_add(1);
        RAD_DEBUG("handoff: request %llu's parcel of %lld tokens is not taken in -- the pool is "
                  "%lld entries short after %d attempts; its prompt is computed here",
                  (unsigned long long)req.id, (long long)p.n_tokens, (long long)need,
                  p.import_tries);
        return;
    }

    std::vector<std::vector<int32_t>> blocks;
    bool whole = true;
    const uint64_t t_scatter = rad_mono_ns();
    if (!at.empty()) {
        /* The ids first, and all of them or none. restore_room above counts the pool's addresses,
         * and a pool laid out for more context than its card can back (--max-num-seqs times
         * --max-model-len past the VRAM left beside the weights) hands out fewer blocks than it
         * counts: the reservation comes back cut. A regular restore keeps a cut chain, since a
         * shorter prefix still hits. A parcel's is worth nothing: its one snapshot stands at the
         * prefix's end, so the hit is cut to nothing and a prompt the prefill end computed is
         * computed here again (five of eight 48K-token prompts on two R9700s with 16 sequences
         * of 65536: 39 s to the first token against 20). So a cut reservation is given back,
         * what it was short of is taken from the idle conversations as an admission takes it,
         * and it is asked for again. */
        std::vector<TierJob> jobs;
        size_t got = 0;
        const bool chain_ok = reserve_import_jobs(
            lead.tierx, pc, req.prompt, kNoMedia, p.slots, tail_e0, p.layout.slot_bytes, at, &jobs,
            &got, [&] {
                pc.absent(req.prompt, kNoMedia, n, &at);
                return !at.empty() && at.front() >= tail_e0;
            });
        if (!chain_ok) {
            hand_.import_short.fetch_add(1);
            return;
        }
        if (got < jobs.size()) {
            /* Running sequences hold the rest. The admission this runs in takes what room it
             * needs its own way and may go ahead, so this is the parcel's last word. */
            hand_.import_short.fetch_add(1);
            if (!import_room_warned_) {
                import_room_warned_ = true;
                RAD_WARN("handoff: a parcel of %lld tokens found no room in the KV pool (%zu of "
                         "%zu blocks could be had, the idle conversations given up) and its "
                         "prompt is computed here, after the prefill end computed it. Said once; "
                         "radiance:handoff_failed_total{why=\"room\"} counts them. A smaller "
                         "--max-num-seqs or --max-model-len leaves the pool what the card can "
                         "back.",
                         (long long)p.n_tokens, got, jobs.size());
            }
            return;
        }
        blocks.resize(at.size());
        /* Then every rank's enqueue beside the others: an enqueue of this length waits on its
         * card's queue for most of the transfer, and rank after rank the wait was the sum (two
         * R9700s, 907 entries of the 31B: about 65 ms of a 98 ms import). A follower works on
         * its own copy of the jobs, since the leader's pass edits them (a cut, the started
         * marks); what is kept afterwards is the leader's. */
        std::vector<TierExec::SliceMap> slices;
        const P2PParcelArena* p2p_in = p.is_p2p() ? p.p2p_arena.get() : nullptr;
        const bool need_host_slice = !p2p_in &&
            (p.layout.slot_bytes != parcel_layout_.slot_bytes ||
             !p.layout.paged_exact_match(parcel_layout_));
        if (need_host_slice) {
            slices.resize(ranks_.size());
            std::vector<ParcelSliceSpan> spans;
            for (size_t r = 0; r < ranks_.size(); ++r) {
                slices[r].pre_slot_bytes = p.layout.slot_bytes;
                slices[r].groups.resize(parcel_layout_.paged_groups.size());
                for (size_t gi = 0; gi < parcel_layout_.paged_groups.size(); ++gi) {
                    const ParcelLayout::PagedGroup& pg = p.layout.paged_groups[gi];
                    const ParcelLayout::PagedGroup& dg = parcel_layout_.paged_groups[gi];
                    const int64_t dlb = dg.rank_layer_bytes[r];
                    if (dlb <= 0) continue;
                    if (!parcel_intersect_intervals(pg.rank_layer_off, pg.rank_layer_bytes,
                                                    dg.rank_layer_off[r], dlb, &spans))
                        continue;
                    for (const ParcelSliceSpan& sp : spans) {
                        TierExec::SliceMap::Piece pc_sp;
                        pc_sp.pre_group_off = (size_t)sp.pre_rank < pg.rank_host_off.size()
                            ? pg.rank_host_off[(size_t)sp.pre_rank]
                            : pg.pre_group_off;
                        pc_sp.pre_layer_bytes = pg.rank_layer_bytes[(size_t)sp.pre_rank];
                        pc_sp.pre_slice_off   = sp.pre_off;
                        pc_sp.dec_slice_off   = sp.dec_off;
                        pc_sp.bytes           = sp.len;
                        slices[r].groups[gi].pieces.push_back(pc_sp);
                    }
                }
            }
        }
        std::vector<std::vector<char>> mine(ranks_.size());
        std::vector<std::vector<TierJob>> theirs(ranks_.size());
        {
            std::lock_guard<std::mutex> tlk(tierx_mu_);
            std::vector<std::thread> side;
            for (size_t i = 1; i < ranks_.size(); ++i) {
                theirs[i] = jobs;
                const TierExec::SliceMap* sm = slices.empty() ? nullptr : &slices[i];
                side.emplace_back([this, i, &theirs, &mine, &p, sm, p2p_in] {
                    EngineScope es(owner_, cfg_.served_model_name.c_str());
                    (void)ranks_[i]->tierx.issue_restore(theirs[i], ranks_[i]->ctx.stream(), &mine[i],
                                                         p.arena(), /*reserved=*/true, sm,
                                                         p2p_in, p2p_in ? (int)i : -1);
                });
            }
            (void)lead.tierx.issue_restore(jobs, lead.ctx.stream(), &mine[0], p.arena(),
                                           /*reserved=*/true,
                                           slices.empty() ? nullptr : &slices[0],
                                           p2p_in, p2p_in ? 0 : -1);
            for (std::thread& t : side) t.join();
            if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
        }
        std::vector<char> ok(jobs.size(), 1);
        for (size_t r = 0; r < ranks_.size(); ++r)
            for (size_t i = 0; i < ok.size(); ++i)
                ok[i] = ok[i] && i < mine[r].size() && mine[r][i];
        /* A rank that failed may have left another's scatter queued against the same ids, so
         * none goes back before every rank's transfer has stopped (report_tier_jobs). Where one
         * does not stop, the ids stay taken and nothing of the parcel is used. */
        bool failed = false;
        for (char g : ok) failed = failed || !g;
        if (failed) {
            import_hold_.push_back(req.parcel_in);
            if (drain_tier_streams() < 0 || lead.tierx.release_jobs(jobs, ok) < 0) {
                hand_.import_failed.fetch_add(1);
                return;
            }
        } else if (p.p2p_streaming) {
            /* Streaming P2P tail: wait for the fast local HBM scatter (~0.1 ms) and immediately
             * recycle tail staging slots back to P2PParcelArena (waking prefill right away)
             * instead of pinning the ring until the decode step finishes. */
            if (drain_restore_events() >= 0) {
                p.release_p2p_slots();
            } else {
                import_hold_.push_back(req.parcel_in);
                hand_.import_failed.fetch_add(1);
                return;
            }
        } else {
            /* A scatter may be queued against this parcel's slots until the step that reads the
             * blocks has run. */
            import_hold_.push_back(req.parcel_in);
        }
        for (size_t i = 0; i < jobs.size(); ++i) {
            if (ok[i]) blocks[i] = std::move(jobs[i].blocks);
            else whole = false;
        }
        const int64_t took = pc.import_entries(req.prompt, kNoMedia, at, blocks);
        p.imported_entries = took;
        hand_.import_entries.fetch_add(took);
        hand_.import_bytes.fetch_add(took * parcel_layout_.slot_bytes);
    }

    /* The state at the prefix's end, into a slot of this engine's store: the bytes are a store
     * slot's already (KVManager::checkpoint_save_to), every rank's shard where this engine's
     * restore reads it (or sliced/adapted from a TP=1 / narrower-conv-window parcel). Without
     * every entry in front of it no hit reaches it. */
    const uint64_t t_snap = rad_mono_ns();
    bool snapped = false;
    if (want_snap && whole && !ck_store_.disk_mode()) {
        int32_t slot = -1;
        if (pc_iface_->reserve_checkpoint(req, p.n_tokens, &slot) == RAD_OK && slot >= 0) {
            if (!ck_store_.at(slot)) {
                ranks_[0]->prefix.retire_ckpt_slot(slot);
            } else {
            fence_p2p_snap_locked(slot);
            const int32_t ps = p.p2p_snap_ready
                ? p.p2p_snap_slot.load(std::memory_order_acquire)
                : -1;
            if (ps >= 0 && p.p2p_arena && p.p2p_arena->snaps_enabled()) {
                P2PSnapPending pend;
                pend.parcel = req.parcel_in;
                pend.d2h_ev.assign(ranks_.size(), nullptr);
                pend.d2h_dev.assign(ranks_.size(), -1);
                int dst = RAD_OK;
                {
                    std::lock_guard<std::mutex> tlk(tierx_mu_);
                    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                        auto& rk = ranks_[ri];
                        const int64_t bytes = rk->kv.checkpoint_bytes();
                        if (bytes <= 0) continue;
                        pend.d2h_dev[ri] = rk->device;
                        if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                        if (rad_event_create(&pend.d2h_ev[ri]) != RAD_OK) {
                            pend.d2h_ev[ri] = nullptr;
                            dst = RAD_E_DEVICE;
                            break;
                        }
                        dst = rk->tierx.copy_d2h_async(
                            (char*)ck_store_.at(slot) + rk->kv.checkpoint_rank_off(),
                            p.p2p_arena->snap_at((int)ri, ps), bytes, pend.d2h_ev[ri]);
                        if (dst < 0) break;
                    }
                    if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
                }
                if (dst == RAD_OK) {
                    if (!import_p2p_snap_noted_) {
                        import_p2p_snap_noted_ = true;
                        RAD_INFO("handoff: direct P2P VRAM snapshot active (local HBM restore + "
                                 "async host persistence on %zu decode rank(s), %s/card snap ring)",
                                 ranks_.size(),
                                 humanb(p.p2p_arena->snap_bytes_per_card()).c_str());
                    }
                    import_hold_.push_back(req.parcel_in);
                    p2p_snap_pending_[slot] = std::move(pend);
                    pc_iface_->commit_checkpoint(req, p.n_tokens);
                    hand_.import_bytes.fetch_add(parcel_layout_.snap_bytes);
                    snapped = true;
                } else {
                    (void)drain_tier_streams();
                    ranks_[0]->prefix.retire_ckpt_slot(slot);
                }
            } else {
                if (p.layout.geom_matches(parcel_layout_)) {
                    copy_wide(ck_store_.at(slot), p.snapshot(), (size_t)p.layout.snap_bytes);
                } else {
                    slice_parcel_snapshot(ck_store_.at(slot), parcel_layout_, p.snapshot(), p.layout);
                }
                pc_iface_->commit_checkpoint(req, p.n_tokens);
                hand_.import_bytes.fetch_add(parcel_layout_.snap_bytes);
                snapped = true;
            }
            }
        }
    }
    const uint64_t t1 = rad_mono_ns();
    p.import_ns = t1 - t0;
    hand_.import_ns.fetch_add((int64_t)p.import_ns);
    /* Taken in means the request can hit it: every entry and, where the model resumes from
     * state, the snapshot. Anything less and the prompt is computed here. */
    if (!whole) hand_.import_failed.fetch_add(1);
    else if (want_snap && !snapped) hand_.import_short.fetch_add(1);
    else hand_.imports.fetch_add(1);
    RAD_DEBUG("handoff: request %llu took in %lld of %lld entries%s in %.2f ms (room and the "
              "chain %.2f, the scatter's issue %.2f, the snapshot's copy %.2f; streamed %lld "
              "entries in %lld chunk(s))",
              (unsigned long long)req.id, (long long)p.imported_entries, (long long)(n - e0),
              snapped ? " and a snapshot" : "", (double)(t1 - t0) * 1e-6,
              (double)(t_scatter - t0) * 1e-6, (double)(t_snap - t_scatter) * 1e-6,
              (double)(t1 - t_snap) * 1e-6,
              (long long)p.streamed_entries.load(std::memory_order_relaxed),
              (long long)p.streamed_chunks.load(std::memory_order_relaxed));
}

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

/* ------------------------------------------------------------------ the HTTP frontend */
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
        e["checkpoint_dir"]     = cfg_.checkpoint_dir;
        e["checkpoint_io"]      = cfg_.checkpoint_io;
    }
    e["deterministic"]          = cfg_.deterministic;

    Json devs = Json::array();
    for (const auto& r : ranks_) {
        RadDeviceProps p{};
        if (rad_dev_props(r->device, &p) < 0) continue;
        Json d;
        d["rank"]       = r->index;
        d["device"]     = r->device;
        d["name"]       = p.name;
        d["arch"]       = p.arch;
        d["vram_bytes"] = p.vram_bytes;
        d["vram_free"]  = p.vram_free;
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
    /* --expert-stats: where the counts are, for a client that reads them. */
    if (xstats_) e["expert_stats"] = { { "file", xstats_->path() }, { "interval_s", 30 } };
    return e.dump();
}

namespace {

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
                                         const Config& cfg, GenSampling* stated = nullptr,
                                         std::string* source = nullptr) {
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
        if (gen_sampling_from_kv(get, &g)) src = container ? "the container" : "the checkpoint";
    }

    SamplingParams sp = g.onto(SamplingParams{});

    std::string over;
    if (cfg.sample_temp  >= 0.0f) { sp.temp  = cfg.sample_temp;  over += " --temp"; }
    if (cfg.sample_top_p >= 0.0f) { sp.top_p = cfg.sample_top_p; over += " --top-p"; }
    if (cfg.sample_min_p >= 0.0f) { sp.min_p = cfg.sample_min_p; over += " --min-p"; }
    if (cfg.sample_top_k >= 0)    { sp.top_k = cfg.sample_top_k; over += " --top-k"; }

    /* The remaining fields have no file source (generation_config.json supplies only the four
     * above): SamplingParams' defaults unless a flag sets them; request_overrides() logs those. */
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
}  /* namespace */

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

/* The HTTP server over the engine. `/v1/completions`, `/v1/chat/completions`, `/v1/models`,
 * `/metrics` and `/health` are live. `/v1/embeddings` answers 501 unless the program is an
 * embedding program, and so do image, video and audio content parts unless the program declared an
 * encoder that accepts them (MEDIA, below). The chat endpoint answers 501 only when the model has
 * no chat template: a guessed template is a guessed prompt format. With one, the template's
 * grammar and lazy triggers reach the sampler and its derived reply parser comes back through
 * IChatTemplate::apply. */
int Engine::run_server() {
    /* The rank-0 sampler lets admission refuse, by name, a request whose sampling stage has no
     * kernel (IScheduler::admit). The tiers are passed even when they move nothing, because they
     * hold the session table the sessions view reads. */
    server::SchedulerBridge sched_bridge(&sched_, ranks_.empty() ? nullptr : &ranks_[0]->sampler,
                                        ranks_.empty() ? nullptr : &ranks_[0]->tiers);
    /* The pipeline prototype's first stage computes no head (its logits are not the model's: the
     * last stage holds the layers after the cut), so it cannot answer logprobs; its answer is
     * never a client's (win\tools\pipe_proxy.py answers with the last stage's, which has them). */
    if (pipe_role() == 1) sched_bridge.set_prep(pipe_first_stage_prep);
    if (pipe_role() == 2)   /* the pipeline prototype's mirror (Engine::pipe_park) */
        sched_bridge.set_intake(
            [this](std::unique_ptr<Request>& r) { return pipe_park(std::move(r)); },
            [this](uint64_t id) { return pipe_unpark(id); });
    /* The dashboard names LoRA slots the same way the scheduler indexes them. */
    sched_bridge.set_lora_names([this] { return lora_names(); });
    server::TokenizerBridge tok_bridge(vocab_);
    server::ChatTemplateBridge chat_bridge;
    server::GrammarBridge grammar_bridge(vocab_view_.get());

    /* One snapshot function feeds both the live view (spec §16) and the web dashboard, so they
     * cannot disagree. It runs on the drawing thread and must not slow the engine: it reads the
     * scheduler's published copy (Scheduler::publish), the driver's VRAM counter, and rank 0's
     * plan, immutable after start().
     *
     * The cards' fixed facts are read once here, before serving: rad_dev_props enters the device
     * runtime (properties, device switch, free-memory query, peer walk) and also opens the counter
     * dev_vram_used reads. */
    std::vector<server::CardStat> card_facts;
    for (const auto& r : ranks_) {
        RadDeviceProps pr{};
        if (rad_dev_props(r->device, &pr) < 0) continue;
        server::CardStat c;
        c.index      = r->device;
        c.name       = pr.name;
        c.vram_total = pr.vram_bytes;
        card_facts.push_back(std::move(c));
    }
    server::LiveView::Source snap = [this, &sched_bridge, card_facts](server::LiveSnapshot& s) {
        server::snapshot_from(sched_bridge.metrics(), &s);
        s.model = meta_.name && *meta_.name ? meta_.name : "radiance";

        s.cards.clear();
        for (const server::CardStat& f : card_facts) {
            /* vram_used is sampled per call. A card whose counter cannot be read is left out.
             * Utilisation, power and temperature stay 0 ("not sampled"): the device layer does
             * not expose them. */
            int64_t used = 0;
            if (dev_vram_used(f.index, &used) != RAD_OK) continue;
            server::CardStat c = f;
            c.vram_used = used;
            s.cards.push_back(std::move(c));
        }

        /* The expert plane from rank 0's placement plan; empty for a dense model, and the
         * renderers then omit the panel. */
        s.experts = server::ExpertPlane{};
        if (!ranks_.empty()) {
            const Plan& p = ranks_[0]->plan;
            /* Read once for both the expert and link halves of the panel, so they agree. */
            const MoverStats ms = ranks_[0]->mover.stats();
            int32_t n_layer = 0, n_expert = 0;
            for (const MoveUnit& mu : p.units)
                if (mu.expert >= 0) {
                    n_layer  = std::max(n_layer,  mu.layer + 1);
                    n_expert = std::max(n_expert, mu.expert + 1);
                }
            if (n_layer > 0 && n_expert > 0) {
                s.experts.n_layers  = n_layer;
                s.experts.n_experts = n_expert;
                s.experts.tier.assign((size_t)n_layer * (size_t)n_expert, (uint8_t)Tier::VRAM);
                /* The live tier when the heat engine runs, else the plan's (where a unit started).
                 * tier_published is the HTTP-readable mirror HeatEngine::set_tier keeps; reading
                 * the dispatch thread's own tier_ here would be a data race. */
                const HeatEngine& heat = ranks_[0]->heat;
                const bool live_tier = heat.enabled();
                s.experts.heat_enabled = live_tier;
                s.experts.layer_units.assign((size_t)n_layer, 0);
                s.experts.layer_resident.assign((size_t)n_layer, 0);
                for (size_t u = 0; u < p.units.size(); ++u) {
                    const MoveUnit& mu = p.units[u];
                    if (mu.expert < 0 || mu.layer < 0) continue;
                    const Tier t = live_tier ? heat.tier_published((int32_t)u) : mu.tier;
                    s.experts.tier[(size_t)mu.layer * (size_t)n_expert + (size_t)mu.expert]
                        = (uint8_t)t;
                    /* Count residency over units, not plane cells: the plane is a rectangle a
                     * model need not fill (a draft head's expert count can differ), and empty
                     * cells default to VRAM. */
                    const int ti = (int)t >= 0 && (int)t < kTierCount ? (int)t : (int)Tier::SSD;
                    s.experts.units[ti]++;
                    s.experts.bytes[ti] += mu.bytes;
                    s.experts.n_units++;
                    s.experts.total_bytes += mu.bytes;
                    if (mu.movable) s.experts.movable++;
                    s.experts.layer_units[(size_t)mu.layer]++;
                    if (t == Tier::VRAM) s.experts.layer_resident[(size_t)mu.layer]++;
                }
                s.experts.promotions   = (int64_t)ms.promotions;
                s.experts.demotions    = (int64_t)ms.demotions;
                s.experts.no_record    = (int64_t)ms.no_record;
                s.experts.starved_slab = (int64_t)ms.starved_slab;
                s.experts.starved_pool = (int64_t)ms.starved_pool;
                s.experts.quarantined  = (int64_t)ms.quarantined;
                s.experts.stage_layers   = (int64_t)ms.stage_layers;
                s.experts.staged_units   = (int64_t)ms.staged_units;
                s.experts.staged_bytes   = (int64_t)ms.staged_bytes;
                s.experts.stage_overflow = (int64_t)ms.stage_overflow;
                s.experts.stage_copies   = (int64_t)ms.stage_copies;
                s.experts.flex_bytes    = ranks_[0]->mover.flex_used_bytes();
                s.experts.flex_capacity = ranks_[0]->mover.flex_offered_bytes();
                /* The heat engine's decision counts (the mover counts bytes): dispatches that
                 * proposed nothing and why, and whether a promotion was a first (investment) or a
                 * readmit of a just-demoted unit (pure loss). */
                const HeatStats hs = heat.stats();
                s.experts.dispatches        = (int64_t)hs.dispatches;
                s.experts.refused           = (int64_t)hs.refused;
                s.experts.no_candidate      = (int64_t)hs.no_candidate;
                s.experts.distinct_promoted = (int64_t)hs.distinct_promoted;
                s.experts.readmits          = (int64_t)hs.readmits;
                s.experts.readmit_16 = (int64_t)hs.readmit_16;
                s.experts.readmit_128 = (int64_t)hs.readmit_128;
                s.experts.readmit_1024 = (int64_t)hs.readmit_1024;
                s.experts.heat_steps = (int64_t)hs.steps;
                /* The routed hit rate: residency describes the plan, this describes the traffic. */
                s.experts.routed            = (int64_t)hs.routed;
                s.experts.routed_resident   = (int64_t)hs.routed_resident;
                heat.layer_counts(&s.experts.layer_routed, &s.experts.layer_missed);
                s.experts.early_published = (int64_t)ms.early_published;
                s.experts.paced_units     = (int64_t)ms.paced_units;
                s.experts.paced_marks     = (int64_t)ms.paced_marks;
                s.experts.paced_late      = (int64_t)ms.paced_late;

            }

            /* The link panel. All-reduce counts come from rank 0 only: the ranks are symmetric,
             * so summing would double them. Moves and streamed experts are summed over ranks:
             * each rank moves its own shard over its own link. `world` lets a reader recover the
             * per-card figure to compare against one link's ceiling. */
            s.passes.present = true;
            for (const auto& rk : ranks_) {
                const Ctx::PassCounts pc = rk->ctx.pass_counts();
                s.passes.played         += pc.played;
                s.passes.recorded       += pc.recorded;
                s.passes.audited        += pc.audited;
                s.passes.issued_unkeyed += pc.issued_unkeyed;
                s.passes.issued_refused += pc.issued_refused;
                s.passes.issued_first   += pc.issued_first;
                s.passes.dispatched     += pc.dispatched;
                s.passes.unordered      += pc.unordered;
            }

            s.link.present        = true;
            s.link.world          = (int)ranks_.size();
            s.link.ranks.clear();
            s.link.ar_calls       = ranks_[0]->ctx.ar_calls();
            s.link.ar_bytes       = ranks_[0]->ctx.ar_bytes();
            s.link.h2d_bytes = s.link.d2h_bytes = s.link.ssd_reads = 0;
            s.link.ssd_bytes = s.link.prefetched = s.link.prefetch_bytes = 0;
            s.link.stream_bytes = s.link.staged_bytes = 0;
            s.link.ssd_staging_bytes = s.link.ssd_promoted_bytes = 0;
            s.link.ssd_deposits = s.link.ssd_deposit_bytes = 0;
            s.link.pool_evictions = 0;
            s.link.kv_stream_bytes = 0;
            s.link.kv_streaming = cfg_.kv_resident > 0;   /* zeroed here if the arch refused it */
            /* The ring's depth, not the flag: KVStreamStats::resident_blocks sums the device pool
             * of every group that really runs a window under its context, so this is zero when
             * --kv-resident was asked for and nothing streams anyway. */
            s.link.kv_stream_active = ranks_[0]->kv.stream_stats().resident_blocks > 0;
            for (const auto& rk : ranks_) {
                const MoverStats rms = rk->mover.stats();
                s.link.h2d_bytes      += (int64_t)rms.h2d_bytes;
                s.link.d2h_bytes      += (int64_t)rms.d2h_bytes;
                s.link.ssd_reads      += (int64_t)rms.ssd_reads;
                s.link.ssd_bytes      += (int64_t)rms.ssd_bytes;
                s.link.ram_weights    += (int64_t)rms.ram_weights;
                s.link.ram_bytes      += (int64_t)rms.ram_bytes;
                s.link.relaid_weights += (int64_t)rms.relaid_weights;
                s.link.ssd_staging_bytes += (int64_t)rms.ssd_staging_bytes;
                s.link.ssd_promoted_bytes += (int64_t)rms.ssd_promoted_bytes;
                s.link.ssd_deposits    += (int64_t)rms.ssd_deposits;
                s.link.ssd_deposit_bytes += (int64_t)rms.ssd_deposit_bytes;
                s.link.pool_evictions   += (int64_t)rms.pool_evictions;
                s.link.prefetched     += (int64_t)rms.prefetched;
                s.link.prefetch_bytes += (int64_t)rms.prefetch_bytes;
                s.link.staged_bytes   += (int64_t)rms.staged_bytes;
                if (rk->heat.enabled()) s.link.stream_bytes += (int64_t)rk->heat.stats().stream_bytes;
                /* Rank by rank as well (LinkStat::Rank). */
                server::LinkStat::Rank lr;
                lr.ar_calls       = rk->ctx.ar_calls();
                lr.ar_bytes       = rk->ctx.ar_bytes();
                lr.h2d_bytes      = (int64_t)rms.h2d_bytes;
                lr.d2h_bytes      = (int64_t)rms.d2h_bytes;
                lr.prefetch_bytes = (int64_t)rms.prefetch_bytes;
                lr.staged_bytes   = (int64_t)rms.staged_bytes;
                lr.promotions     = (int64_t)rms.promotions;
                lr.demotions      = (int64_t)rms.demotions;
                const bool live = rk->heat.enabled();
                if (live) {
                    const HeatStats rhs = rk->heat.stats();
                    lr.stream_bytes    = (int64_t)rhs.stream_bytes;
                    lr.routed          = (int64_t)rhs.routed;
                    lr.routed_resident = (int64_t)rhs.routed_resident;
                }
                for (size_t u = 0; u < rk->plan.units.size(); ++u) {
                    const MoveUnit& mu = rk->plan.units[u];
                    if (mu.expert < 0 || mu.layer < 0) continue;
                    const Tier t = live ? rk->heat.tier_published((int32_t)u) : mu.tier;
                    lr.units++;
                    if (t == Tier::VRAM) lr.units_vram++;
                    else if (t == Tier::HostPinned) lr.units_pinned++;
                }
                s.link.ranks.push_back(lr);
            }
            /* Card to card: what each rank's collectives sent to each rank (Ctx::traffic). */
            {
                static const char* const kRoute[] = { "oneshot", "twoshot", "twoshot_coded", "lossy", "gather" };
                const int w = (int)ranks_.size();
                std::vector<Ctx::LinkTraffic> tr;
                for (auto& rk : ranks_) tr.push_back(rk->ctx.traffic());
                s.link.ar_routes.clear();
                s.link.ar_uncounted_calls = 0;
                s.link.ar_traffic = w <= Ctx::kTrafficRanks && !tr.empty() && tr[0].present;
                if (s.link.ar_traffic) {
                    for (int i = 0; i < Ctx::kTrafficRoutes; ++i) s.link.ar_routes.push_back({ kRoute[i], 0, 0 });
                    for (int r = 0; r < w; ++r) {
                        auto& lr = s.link.ranks[(size_t)r];
                        lr.ar_to.assign((size_t)w, 0);
                        for (int q = 0; q < w; ++q) {
                            lr.ar_to[(size_t)q] = tr[(size_t)r].to[q];
                            lr.ar_out_bytes += tr[(size_t)r].to[q];
                            lr.ar_in_bytes  += tr[(size_t)q].to[r];
                        }
                        for (int i = 0; i < Ctx::kTrafficRoutes; ++i) {
                            s.link.ar_routes[(size_t)i].calls += tr[(size_t)r].route_calls[i];
                            s.link.ar_routes[(size_t)i].bytes += tr[(size_t)r].route_bytes[i];
                        }
                        s.link.ar_uncounted_calls += tr[(size_t)r].uncounted;
                    }
                }
            }
            /* KV streaming: only rank 0's resolve counters are read -- every rank sees the same
             * misses by design -- so the figure takes the world factor to reach all cards, the
             * way the summed move rows sit there. The counters ride the step's ctl read; nothing
             * here costs a step. */
            if (s.link.kv_streaming)
                s.link.kv_stream_bytes =
                    (int64_t)ranks_[0]->kv.stream_stats().bytes_in * (int64_t)ranks_.size();
        }
    };

    server::Deps d{};
    d.sched = &sched_bridge;
    d.background = &background_jobs_;
    d.front = front_;
    /* Disaggregated prefill (docs/DISAGG.md): either end only with the tiers' transfer on, which
     * is what gives the engine a parcel layout. */
    if (!gen_ && parcel_layout_.valid() &&
        (!cfg_.prefill_model.empty() || parcel_pool_)) {
        d.handoff.stats = [this] {
            const HandoffStats s = handoff_stats();
            server::HandoffCounters c;
            c.on = true;
            c.exports = s.exports;             c.export_failed = s.export_failed;
            c.export_bytes = s.export_bytes;   c.export_ns = s.export_ns;
            c.pool_bytes = s.pool.cap_bytes;   c.pool_in_use_bytes = s.pool.in_use_bytes;
            c.pool_refused = s.pool.refused;
            c.imports = s.imports;             c.import_entries = s.import_entries;
            c.import_bytes = s.import_bytes;   c.import_ns = s.import_ns;
            c.import_refused = s.import_refused; c.import_short = s.import_short;
            c.import_failed = s.import_failed;
            c.p2p_stream_chunks_out = s.p2p_stream_chunks_out;
            c.p2p_stream_chunks_in = s.p2p_stream_chunks_in;
            c.p2p_backpressure_ns = s.p2p_backpressure_ns;
            c.p2p_ring_cap_slots = s.p2p_ring_cap_slots;
            c.p2p_ring_free_slots = s.p2p_ring_free_slots;
            return c;
        };
    }
    if (!gen_ && parcel_layout_.valid()) {
        d.handoff.layout = [this] { return parcel_layout(); };
        if (!cfg_.prefill_model.empty()) {
            d.handoff.prefill_model = cfg_.prefill_model;
            d.handoff.range = [this](const std::vector<int32_t>& prompt, int64_t* from,
                                     int64_t* to) { return handoff_range(prompt, from, to); };
        }
        if (parcel_pool_) {
            d.handoff.take = [this](int64_t from, int64_t to, const ParcelLayout& want) {
                return parcel_take(from, to, want);
            };
            d.handoff.probe_prefix = [this](const std::vector<int32_t>& prompt) -> int64_t {
                if (ranks_.empty() || !ranks_[0]->prefix.enabled() || prompt.empty()) return 0;
                static const std::vector<MMContentKey> kNoMedia;
                const auto lk = sched_.hold();
                const CacheHit hit = ranks_[0]->prefix.probe_hit(prompt, kNoMedia);
                return ranks_[0]->kv.checkpoint_bytes() > 0 ? hit.n_linear_tokens : hit.n_attn_tokens;
            };
        }
    }
    d.tok   = &tok_bridge;
    d.grammar = &grammar_bridge;
    d.live  = snap;
    d.stuck_ms = [] { return dev_stuck_ms(); };
    d.mailbox_counters = [](int64_t* out, int n) { return dev_coll_counters(out, n); };
    d.save_prefix_cache = [this](const std::string& path,
                                 server::Deps::PrefixCacheSaveResult* out,
                                 std::string* why) -> int {
        PrefixSaveStats st;
        const int rc = save_prefix_cache(path, &st, why);
        if (rc == RAD_OK && out) {
            out->path      = std::move(st.path);
            out->entries   = st.entries;
            out->tokens    = st.tokens;
            out->snapshots = st.snapshots;
            out->sessions  = st.sessions;
            out->bytes     = st.bytes;
        }
        return rc;
    };
    /* The control vector, when one was found. The admin endpoint flips the
     * default through this; nothing rebuilds a graph, so a toggle takes effect on the next request
     * and leaves the running ones alone. */
    if (cvec_.loaded()) {
        d.control_vector.available  = [this] { return cvec_loaded(); };
        d.control_vector.get_default = [this] { return cvec_default_on(); };
        d.control_vector.set_default = [this](bool on) { set_cvec_default(on); };
        d.control_vector.is_add      = [this] { return !cvec_slotted() && cvec_.mode == CvecMode::Add; };
        d.control_vector.json        = [this] { return cvec_json(); };
        if (cvec_slotted()) {
            d.control_vector.acquire = [this](const std::string& n, CvecSlots::Lease* l,
                                              std::string* e) { return cvec_acquire(n, l, e); };
            d.control_vector.enable_default = [this](std::string* e) {
                return cvec_slots_->enable_default(&cvec_default_, e);
            };
            d.control_vector.list    = [this] { return cvec_list_json(); };
            d.control_vector.upload  = [this](const std::string& n, std::vector<uint8_t> b,
                                              const CvecTune& t, std::string* e) {
                return cvec_upload_bytes(n, std::move(b), t, e);
            };
            d.control_vector.upload_path = [this](const std::string& n, const std::string& p,
                                                  const CvecTune& t, std::string* e) {
                return cvec_upload_path(n, p, t, e);
            };
            d.control_vector.retune  = [this](const std::string& n, const CvecTune& t,
                                              std::string* e) { return cvec_retune(n, t, e); };
            d.control_vector.remove  = [this](const std::string& n, std::string* e) {
                return cvec_remove(n, e);
            };
        }
    }

    /* An embedding model serves /v1/embeddings and no chat. Its named prompts are the checkpoint's
     * sentence-transformers configuration (`sentence_transformers.prompts.*`); a `messages` input
     * renders through its chat template. */
    struct EmbedInfo final : server::IEmbedder {
        int64_t d = 0, n = 0;
        const RadModelMeta* meta = nullptr;
        server::IChatTemplate* tpl = nullptr;
        int64_t dim() const override { return d; }
        int64_t max_input() const override { return n; }
        bool prompt(const std::string& name, std::string* text) const override {
            const std::string key = "sentence_transformers.prompts." + name;
            const char* v = rad_meta_gets(meta, key.c_str(), nullptr);
            if (!v) return false;
            *text = v;
            return true;
        }
        std::string default_prompt() const override {
            const char* v = rad_meta_gets(meta, "sentence_transformers.default_prompt_name", "");
            return v ? std::string(v) : std::string();
        }
        server::IChatTemplate* message_template() const override { return tpl; }
        const RadModelMeta* metadata() const override { return meta; }
    } embed_info;
    embed_info.d = pooled_dim_;
    embed_info.n = cfg_.max_tok;
    embed_info.meta = &meta_;
    if (embedding_) d.embed = &embed_info;
    std::string embed_why;
    const int embed_rc = server::check_embedding_template(
        d.embed, !cfg_.override_chat_template.empty(), &embed_why);
    if (embed_rc < 0) {
        RAD_ERR("%s", embed_why.c_str());
        return embed_rc;
    }

    /* The template loader warns on its own about a missing or broken template; this only decides
     * whether the chat endpoint exists. The reply format is the architecture plugin's when it
     * declares one, else derived from the template. */
    const RadChatFormat* declared_format = rad_tools_chat_format(plugins_, meta_);
    /* An image model's template is its conditioning network's; nothing is served as chat. */
    if (embedding_) chat_bridge.set_tools_unused(true);   /* Brilliance: it renders input only */
    const bool have_tpl = !gen_ && vocab_ && !vocab_->chat_template().empty() &&
                          chat_bridge.init(*vocab_, declared_format, plugins_.arch_plugin) >= 0 &&
                          chat_bridge.ready();
    if (embedding_) {
        /* No chat endpoint: the model's template, when it has one, renders a `messages` input. */
        if (have_tpl) embed_info.tpl = &chat_bridge;
    } else if (have_tpl) {
        d.chat = &chat_bridge;
    } else if (!gen_) {
        RAD_WARN("no chat template in this container; /v1/chat/completions will answer 501 and "
                 "/v1/completions is the endpoint to use");
    }

    server::ServerOptions o{};
    o.embedding_model = embedding_;
    o.image_model = img_gen_ != nullptr;
    o.audio_model = aud_gen_ != nullptr;
#if defined(_WIN32)
    /* Brilliance: speech synthesis is not supported in 0.3.0 (the owner, 2026-11-18 and 11-19):
     * its routes answer 501 in Windows builds (server.h). */
    o.speech_refused = true;
#endif
    o.video_model = vid_gen_ != nullptr;
    o.shape_model = shp_gen_ != nullptr;
    o.filter_model = flt_gen_ != nullptr;
    o.decision_type = rad_meta_gets(&meta_, "decision.type", "");
    /* clef's learned scalars, which the server applies to what the head returns (server/clef.h);
     * rad-convert writes them beside decision.type. */
    if (o.decision_type == "clef") {
        const char* const keys[3] = { "decision.clef.prior_logit_scale",
                                      "decision.clef.joint_logit_scale",
                                      "decision.clef.residual_gate" };
        o.clef_scalars = true;
        for (const char* k : keys) o.clef_scalars = o.clef_scalars && rad_meta_gets(&meta_, k, nullptr);
        o.clef_prior_logit_scale = rad_meta_getf(&meta_, keys[0], 0.0);
        o.clef_joint_logit_scale = rad_meta_getf(&meta_, keys[1], 0.0);
        o.clef_residual_gate     = rad_meta_getf(&meta_, keys[2], 0.0);
    }
    /* Laya's sequence lengths, special tokens and fitted temperatures, which the server builds
     * and reads each question with (server/laya.h); rad-convert writes them from the checkpoint's
     * rl_agent_config.json and tokenizer/. */
    /* Mica's calibration: one temperature, and a bias on a noul's true logit (server/mica.h). */
    if (o.decision_type == "mica") {
        o.mica.temperature     = rad_meta_getf(&meta_, "decision.mica.temperature", 1.0);
        o.mica.noul_logit_bias = rad_meta_getf(&meta_, "decision.mica.noul_logit_bias", 0.0);
    }
    if (o.decision_type == "laya") {
        server::LayaSettings& l = o.laya;
        l.max_len      = rad_meta_geti(&meta_, "decision.laya.max_len", 0);
        l.head_max_len = rad_meta_geti(&meta_, "decision.laya.head_max_len", 0);
        l.cls  = (int32_t)rad_meta_geti(&meta_, "decision.laya.cls", -1);
        l.sep  = (int32_t)rad_meta_geti(&meta_, "decision.laya.sep", -1);
        l.mask = (int32_t)rad_meta_geti(&meta_, "decision.laya.mask", -1);
        l.mask_token = rad_meta_gets(&meta_, "decision.laya.mask_token", "");
        std::sscanf(rad_meta_gets(&meta_, "decision.laya.temperature", "1 1 1"), "%lf %lf %lf",
                    &l.temperature[0], &l.temperature[1], &l.temperature[2]);
        const std::string tbo = "decision.laya.temperature_by_options.";
        for (int i = 0; i < meta_.n_kv; ++i)
            if (std::strncmp(meta_.kv_key[i], tbo.c_str(), tbo.size()) == 0)
                l.temperature_by_options[meta_.kv_key[i] + tbo.size()] = std::strtod(meta_.kv_val[i], nullptr);
    }
    /* The readout models' template, temperature and answer codes (server/readout.h); rad-convert
     * writes them from decision_config.json. */
    if (o.decision_type == "readout") {
        server::ReadoutSettings& r = o.readout;
        r.tmpl = rad_meta_gets(&meta_, "decision.readout.template", "");
        r.temperature = rad_meta_getf(&meta_, "decision.readout.temperature", 1.0);
        const std::string codes = rad_meta_gets(&meta_, "decision.readout.codes", "");
        for (size_t at = 0; at < codes.size();) {
            const size_t sp = codes.find(' ', at);
            const size_t end = sp == std::string::npos ? codes.size() : sp;
            if (end > at) r.codes.push_back(codes.substr(at, end - at));
            at = end + 1;
        }
    }
    o.plugin_words = ranks_.empty() ? 0 : ranks_[0]->program.plugin_words;
    o.model_id = !cfg_.served_model_name.empty() ? cfg_.served_model_name
               : meta_.name && *meta_.name       ? meta_.name : "radiance";
    o.control_vector_variant = cfg_.control_vector_variant;
    if (!o.control_vector_variant.empty() && o.control_vector_variant == o.model_id) {
        RAD_ERR("--control-vector-variant '%s' is the served model's own name, so a request "
                "naming it would run the default; rename it or give --served-model-name",
                o.model_id.c_str());
        return RAD_E_INVAL;
    }
    o.host     = cfg_.host;
    o.port     = cfg_.port;
    o.api_key  = cfg_.api_key;
    o.local_hosts = cfg_.allow_hosts;
    o.keyless_remote_access = cfg_.keyless_remote_access;
    o.trusted_proxies = cfg_.trusted_proxies;
    o.max_seqs = cfg_.max_seqs;
    /* `n` fans one request out over the batch, so the default scales with --max-num-seqs; the
     * floor of 8 keeps a small batch from refusing what it would queue. */
    o.max_n    = cfg_.max_n > 0 ? (int)cfg_.max_n : (int)std::max<int64_t>(o.max_n, cfg_.max_seqs);
    if (cfg_.max_n <= 0)
        decide("--max-n", std::to_string(o.max_n), "the larger of 8 and --max-num-seqs");
    o.max_ctx  = cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;
    if (!gen_ && !ranks_.empty()) {
        o.kv_cache_dtype = cfg_.kv_cache_dtype;
        for (const KVGroupInfo& kg : ranks_[0]->program.kv_groups)
            if (kg.block_size > 0) { o.kv_block_size = kg.block_size; break; }
        o.prefix_cache = cfg_.prefix_cache;
        o.prefix_cache_mib = cfg_.prefix_cache_mib;
    }
    o.model_path = cfg_.model;
    o.default_reasoning_effort = cfg_.reasoning_effort;
    o.reasoning_effort_map = cfg_.reasoning_effort_map;
    o.default_thinking_budget = cfg_.thinking_token_budget;
    o.reasoning_effort_budgets = cfg_.reasoning_effort_budgets;
    o.defer_think_grammar = cfg_.defer_think_grammar;
    if (!gen_ && !embedding_) {
        /* The four sampler defaults a file can state: the served value and, per field, its
         * source. A generator samples by its own rules and serves no text requests; a pooled
         * model (an embedding model, a reranker, a classifier) samples nothing (Brilliance: its
         * "states no sampling of its own" warning was noise). */
        GenSampling stated;
        std::string src;
        o.default_sampling =
            resolve_sampling_defaults(meta_, file_ != nullptr, cfg_, &stated, &src);
        for (const GenFieldSource& f : gen_sampling_sources(stated, src, o.default_sampling, cfg_))
            decide(f.flag, f.value, f.why);
    }
    if (cfg_.served_model_name.empty())
        decide("--served-model-name", o.model_id,
               meta_.name && *meta_.name ? "the name the container states"
                                         : "the container states no name");
    o.default_dry_breakers_set = cfg_.sample_dry_seq_breakers.has_value();
    /* An embedding model samples nothing, so it has no logprobs to give. */
    o.supports_logprobs = !embedding_ && ranks_[0]->sampler.has_logprobs();
    /* -1 keeps ServerOptions' default, `auto` (0), resolved per request against the context, so
     * it needs a known context. */
    if (cfg_.default_max_tokens >= 0) o.default_max_tokens = cfg_.default_max_tokens;
    if (o.default_max_tokens == 0 && o.max_ctx <= 0) {
        RAD_ERR("a request that names no max_tokens gets what the context leaves after its prompt "
                "(--default-max-tokens auto), and this model states no context; pass "
                "--max-model-len, or --default-max-tokens N");
        return RAD_E_INVAL;
    }
    o.max_tokens_cap  = cfg_.max_tokens_cap;
    o.queue_depth     = cfg_.max_queued_requests;      /* 0: the server's 8 x max_seqs */
    o.max_stops       = cfg_.max_stop_strings;
    o.max_stop_bytes  = cfg_.max_stop_bytes;
    o.strict_api      = cfg_.strict_api;
    o.default_template_kwargs = cfg_.chat_template_kwargs;
    o.reasoning_format = cfg_.reasoning_format;
    o.n_threads       = server::idle_workers(cfg_.http_threads);
    if (cfg_.http_threads <= 0)
        decide("--http-threads", std::to_string(o.n_threads),
               "one a hardware thread, at least 4");
    o.read_timeout_s  = cfg_.http_read_timeout_s;
    o.write_timeout_s = cfg_.http_write_timeout_s;
    o.keep_alive_timeout_s = cfg_.http_keep_alive_timeout_s;
    o.max_body_bytes  = (size_t)cfg_.http_max_body_mib << 20;
    o.retry_after_s   = cfg_.retry_after_s;
    o.cors            = cfg_.cors;
    {
        const std::string moved = request_overrides(cfg_);
        if (!moved.empty()) RAD_INFO("request defaults and bounds from the command line: %s",
                                     moved.c_str());
    }
    o.engine_info = engine_info();
    /* Per request, since OpInfo::issued changes once the run phase runs
     * (ServerOptions::graph_json). */
    o.graph_json  = [this] { return dump_graph_json(ranks_[0]->program, reg_.get()); };
    /* Per request, from a reading at most a second old (Engine::diagnostics_json). */
    o.diagnostics_json = [this] { return diagnostics_json(); };
    if (cfg_.lora.enabled() && ranks_[0]->program.is_pass_driven()) {
        /* A generator's request names its adapters in `loras`; `model` stays the model. */
        o.gen_lora_acquire = [this](const std::vector<std::pair<std::string, double>>& u,
                                    int32_t* slot, std::shared_ptr<void>* hold, std::string* note,
                                    std::string* e) {
            std::vector<LoraUse> uses;
            for (const auto& [n, w] : u) uses.push_back({ n, w });
            return gen_lora_acquire(uses, slot, hold, note, e);
        };
        o.gen_lora_validate = [this](const std::vector<std::pair<std::string, double>>& choices,
                                     std::string* err) {
            std::vector<LoraUse> uses;
            for (const auto& [name, weight] : choices) uses.push_back({name, weight});
            return gen_lora_validate(uses, err);
        };
        o.gen_lora_names = [this] { return gen_lora_names(); };
        o.lora_load = [this](const std::string& n, const std::string& d, std::string* e) {
            return lora_load(n, d, e);
        };
        o.lora_unload = [this](const std::string& n, std::string* e, int* in_flight) {
            return lora_unload(n, e, in_flight);
        };
    } else if (cfg_.lora.enabled()) {
        /* `model` picks the adapter, and the served model's own name picks the base. */
        for (const auto& [name, dir] : cfg_.lora.adapters)
            if (name == o.model_id) {
                RAD_ERR("lora: the adapter '%s' has the served model's own name, so a request "
                        "naming it would run the base; rename it or give --served-model-name",
                        name.c_str());
                return RAD_E_INVAL;
            }
        o.lora_acquire = [this](const std::string& m, int32_t* slot, uint64_t* uid,
                                std::shared_ptr<void>* hold) {
            return lora_acquire(m, slot, uid, hold);
        };
        o.lora_names = [this] { return lora_names(); };
        o.lora_load = [this](const std::string& n, const std::string& d, std::string* e) {
            return lora_load(n, d, e);
        };
        o.lora_unload = [this](const std::string& n, std::string* e, int* in_flight) {
            return lora_unload(n, e, in_flight);
        };
    }

    /* Media, when the program declared an encoder. The processor's geometry comes from the
     * container and the encoder states its own; patch width and merge must agree, checked here
     * rather than found as garbage rows. */
    std::unique_ptr<mm::Processor> mm_proc;
    std::unique_ptr<server::MultimodalBridge> mm_bridge;
    /* How the model hears, for the speech routes: the plugin's RadAudioFormat copied out. */
    server::SpeechFormat speech_fmt;
    const RadEncoderDecl& encd = ranks_[0]->program.encoder;
    if (encd.modalities != 0) {
        mm::VisionConfig vc;
        std::string why;
        if (vc.from_meta(meta_, &why) < 0) {
            RAD_ERR("the '%s' encoder has no processor: %s", ranks_[0]->program.encoder_name.c_str(),
                    why.c_str());
            return RAD_E_INVAL;
        }
        vc.max_patches = encd.max_patches;
        /* Flags override the container field by field, and the result is checked as a whole (a
         * minimum given alone can exceed the container's maximum). Flags a processor would ignore
         * are refused by name: LFM2-VL takes pictures only, and a token-budget processor (Gemma
         * 4's) sizes by soft tokens (--image-tokens, --video-max-frame-tokens), not pixel
         * bands. */
        if ((vc.family == mm::Family::Lfm2 || vc.family == mm::Family::Glm5Next ||
             vc.family == mm::Family::Inkling2) &&
            (cfg_.video_min_pixels || cfg_.video_max_pixels || cfg_.video_min_frames ||
             cfg_.video_max_frames || cfg_.video_fps || cfg_.video_max_frame_tokens)) {
            RAD_ERR("media: this model's processor takes pictures, not video, so the --video-* "
                    "flags do nothing on it");
            return RAD_E_INVAL;
        }
        if (vc.family == mm::Family::Gemma4) {
            /* A two-sided paged window is exact for image spans no longer than the window.
             * Limit what the processor admits if a rank cannot run the long-span variant. */
            if (encd.bidirectional) {
                for (const auto& rank : ranks_) {
                    long long window = 0;
                    bool ahead = false;
                    for (const OpInfo& op : rank->program.ops) {
                        if (op.op == "attn_paged_ahead" || op.op == "attn_paged_qrow_ahead")
                            for (const Band& b : op.bands)
                                ahead = ahead || b.dom[RAD_DOMAIN_HOST] || b.dom[RAD_DOMAIN_DEVICE];
                        if (op.op == "attn_paged" || op.op == "attn_paged_qrow") {
                            long long causal = 1, w = 0;
                            if (op.base.get_i("causal", &causal) && causal == 0 &&
                                op.base.get_i("window", &w) && w > 0)
                                window = window > 0 ? std::min(window, w) : w;
                        }
                    }
                    if (!ahead && window > 0 && window < vc.max_patches / encd.merge)
                        vc.max_patches = window * encd.merge;
                }
                if (vc.max_patches < encd.max_patches)
                    RAD_INFO("media: image spans are limited to %lld soft tokens because the "
                             "loaded kernels cannot attend beyond the sliding window",
                             (long long)(vc.max_patches / encd.merge));
            }
            if (cfg_.image_min_pixels || cfg_.image_max_pixels || cfg_.video_min_pixels ||
                cfg_.video_max_pixels || cfg_.video_min_frames) {
                RAD_ERR("media: this model's processor sizes images and video frames by a token "
                        "budget, so --image-min/max-pixels, --video-min/max-pixels and "
                        "--video-min-frames do nothing; use --image-tokens and "
                        "--video-max-frame-tokens");
                return RAD_E_INVAL;
            }
            if (cfg_.image_tokens)           vc.image_soft_tokens = *cfg_.image_tokens;
            if (cfg_.video_max_frame_tokens) vc.video_soft_tokens = *cfg_.video_max_frame_tokens;
        } else if (vc.family == mm::Family::Glm5Next) {
            /* GLM-5.3 budgets an image in tokens (max_image_tokens), so --image-tokens is its
             * ceiling and the pixel bands do not apply. */
            if (cfg_.image_min_pixels || cfg_.image_max_pixels) {
                RAD_ERR("media: this model's processor sizes images by a token budget, so "
                        "--image-min-pixels and --image-max-pixels do nothing; use "
                        "--image-tokens");
                return RAD_E_INVAL;
            }
            if (cfg_.image_tokens) vc.max_image_tokens = *cfg_.image_tokens;
        } else if (vc.family == mm::Family::Inkling2) {
            /* Inkling 2 pads rather than resizes, so only the cap in cells (--image-tokens)
             * applies; the pixel bands would do nothing. */
            if (cfg_.image_min_pixels || cfg_.image_max_pixels) {
                RAD_ERR("media: this model's processor pads a picture to whole 40-pixel cells "
                        "rather than resizing it, so --image-min-pixels and --image-max-pixels "
                        "do nothing; use --image-tokens to cap its cells");
                return RAD_E_INVAL;
            }
            if (cfg_.image_tokens) vc.max_image_tokens = *cfg_.image_tokens;
        } else if (vc.family == mm::Family::Radio) {
            /* NVIDIA's processor sizes a picture and a video frame by patch budgets
             * (min_num_patches..max_num_patches, video_target_num_patches), not pixel bands. */
            if (cfg_.image_min_pixels || cfg_.image_max_pixels || cfg_.image_tokens ||
                cfg_.video_min_pixels || cfg_.video_max_pixels || cfg_.video_max_frame_tokens) {
                RAD_ERR("media: this model's processor sizes images and video frames by its patch "
                        "budgets (min_num_patches, max_num_patches, video_target_num_patches), so "
                        "--image-min/max-pixels, --image-tokens, --video-min/max-pixels and "
                        "--video-max-frame-tokens do nothing on it");
                return RAD_E_INVAL;
            }
            if (cfg_.video_min_frames) vc.min_frames = *cfg_.video_min_frames;
        } else {
            if (cfg_.image_tokens) {
                RAD_ERR("media: --image-tokens is a token budget, and this model's processor "
                        "sizes images by pixels (--image-min-pixels, --image-max-pixels)");
                return RAD_E_INVAL;
            }
            if (cfg_.image_min_pixels)       vc.image_min_pixels  = *cfg_.image_min_pixels;
            if (cfg_.image_max_pixels)       vc.image_max_pixels  = *cfg_.image_max_pixels;
            if (cfg_.video_min_pixels)       vc.video_min_pixels  = *cfg_.video_min_pixels;
            if (cfg_.video_max_pixels)       vc.video_max_pixels  = *cfg_.video_max_pixels;
            if (cfg_.video_min_frames)       vc.min_frames        = *cfg_.video_min_frames;
            if (cfg_.video_max_frame_tokens) vc.max_frame_rows    = *cfg_.video_max_frame_tokens;
        }
        if (cfg_.video_fps)              vc.fps               = *cfg_.video_fps;
        if (cfg_.video_max_frames)       vc.max_frames        = *cfg_.video_max_frames;
        if (cfg_.max_source_pixels)      vc.max_source_pixels = *cfg_.max_source_pixels;
        if (cfg_.media_flags_set() && vc.check(&why) < 0) {
            RAD_ERR("media: the media flags and what the container states disagree: %s",
                    why.c_str());
            return RAD_E_INVAL;
        }
        /* The processor caps the image band at one encoder pass; warn if more was asked for. */
        const int64_t pass_px = encd.max_patches * vc.patch * vc.patch;
        if (cfg_.image_max_pixels && *cfg_.image_max_pixels > pass_px)
            RAD_WARN("media: --image-max-pixels %lld is above what one encoder pass takes (%lld "
                     "pixels at --mm-max-patches %lld); images are resized to at most that",
                     (long long)*cfg_.image_max_pixels, (long long)pass_px,
                     (long long)encd.max_patches);
        if (vc.patch_dim() != encd.patch_dim || (int64_t)vc.merge * vc.merge != encd.merge) {
            RAD_ERR("the container's processor cuts %lld-element patches merged %lld to a row; the "
                    "'%s' encoder takes %lld-element patches merged %lld", (long long)vc.patch_dim(),
                    (long long)vc.merge * vc.merge, ranks_[0]->program.encoder_name.c_str(),
                    (long long)encd.patch_dim, (long long)encd.merge);
            return RAD_E_INVAL;
        }
        /* An explicit budget past one pass is refused; the container's is lowered to fit
         * (Processor::init), as a pixel band is. */
        if (vc.family == mm::Family::Glm5Next && cfg_.image_tokens &&
            (int64_t)*cfg_.image_tokens * vc.merge * vc.merge > encd.max_patches) {
            RAD_ERR("media: --image-tokens %d is more patches than one encoder pass holds "
                    "(--mm-max-patches %lld, %lld tokens)", *cfg_.image_tokens,
                    (long long)encd.max_patches,
                    (long long)(encd.max_patches / ((int64_t)vc.merge * vc.merge)));
            return RAD_E_INVAL;
        }
        if (vc.family == mm::Family::Gemma4 &&
            (int64_t)std::max(vc.image_soft_tokens, vc.video_soft_tokens) * vc.merge * vc.merge >
                vc.max_patches) {
            RAD_ERR("media: an image of %d soft tokens or a video frame of %d exceeds this "
                    "deployment's limit of %lld soft tokens per segment; lower --image-tokens "
                    "or --video-max-frame-tokens", vc.image_soft_tokens, vc.video_soft_tokens,
                    (long long)(vc.max_patches / encd.merge));
            return RAD_E_INVAL;
        }
        mm_proc = std::make_unique<mm::Processor>();
        const int pi = mm_proc->init(
            vc,
            [&tok_bridge](const std::string& t) {
                return tok_bridge.encode(t, /*add_special=*/false, /*parse_special=*/false);
            },
            [this](const std::string& t) { return vocab_->find(t); });
        if (pi < 0) {
            RAD_ERR("media: the container's processor configuration does not fit this deployment "
                    "or this vocabulary (a marker it names is missing, or a segment is larger "
                    "than one encoder pass): %s", rad_strerror(pi));
            return pi;
        }
        o.allow_image = (encd.modalities & RAD_MM_IMAGE) != 0;
        o.allow_video = (encd.modalities & RAD_MM_VIDEO) != 0;
#if defined(_WIN32)
        /* Brilliance: a Windows build without libavformat still decodes pictures (media.h). */
        if (!mm::decoder_available() && mm::image_decoder_available())
            RAD_INFO("media: the '%s' encoder takes still pictures through Windows' codecs (WIC: "
                     "PNG, JPEG, BMP, GIF, WebP, TIFF); video and audio parts are refused, as this "
                     "build has no libavformat", ranks_[0]->program.encoder_name.c_str());
        else
#endif
        if (!mm::decoder_available())
            RAD_WARN("media: the '%s' encoder is loaded but this build has no media decoder "
                     "(RAD_WITH_FFMPEG), so every media part will be refused",
                     ranks_[0]->program.encoder_name.c_str());
        else if (mm_proc->config().family == mm::Family::Lfm2)
            RAD_INFO("media: images through '%s'; a picture resizes to %lld..%lld pixels, or one "
                     "past %g times that is cut into %d..%d tiles of %d pixels a side plus a "
                     "thumbnail; %lld patches a pass", ranks_[0]->program.encoder_name.c_str(),
                     (long long)mm_proc->config().image_min_pixels,
                     (long long)mm_proc->config().image_max_pixels,
                     mm_proc->config().max_pixels_tolerance, mm_proc->config().min_tiles,
                     mm_proc->config().max_tiles, mm_proc->config().tile,
                     (long long)encd.max_patches);
        else if (mm_proc->config().family == mm::Family::Glm5Next) {
            RAD_INFO("media: images through '%s'; an image becomes %d..%d tokens, padded to its "
                     "canvas rather than stretched; %lld patches a pass",
                     ranks_[0]->program.encoder_name.c_str(), mm_proc->config().min_image_tokens,
                     mm_proc->config().max_image_tokens, (long long)encd.max_patches);
            if (mm_proc->config().max_image_tokens < vc.max_image_tokens)
                RAD_INFO("media: the budget of %d tokens an image is lowered to %d, what one "
                         "encoder pass holds; --mm-max-patches %lld serves it whole",
                         vc.max_image_tokens, mm_proc->config().max_image_tokens,
                         (long long)vc.max_image_tokens * vc.merge * vc.merge);
        }
        else if (mm_proc->config().family == mm::Family::Gemma4)
            RAD_INFO("media: %s%s through '%s'; an image becomes at most %d soft tokens (a "
                     "request's image_tokens may ask for 70..1120), a video %d a frame at %.3g "
                     "frames a second, at most %d frames; %lld patches a pass",
                     o.allow_image ? "images" : "", o.allow_video ? " and video" : "",
                     ranks_[0]->program.encoder_name.c_str(), mm_proc->config().image_soft_tokens,
                     mm_proc->config().video_soft_tokens, mm_proc->config().fps,
                     mm_proc->config().max_frames, (long long)encd.max_patches);
        else if (mm_proc->config().family == mm::Family::Inkling2)
            RAD_INFO("media: images through '%s'; a picture is padded to whole %d-pixel cells, "
                     "one token a cell, at most %d cells (larger pictures shrink to that); %lld "
                     "patches a pass", ranks_[0]->program.encoder_name.c_str(),
                     mm_proc->config().factor(), mm_proc->config().max_image_tokens,
                     (long long)encd.max_patches);
        else if (mm_proc->config().family == mm::Family::Radio)
            RAD_INFO("media: %s%s through '%s'; an image becomes one tile of %d..%d patches "
                     "(a quarter as many tokens), a video frame about %d patches, %d frames a "
                     "tubelet at %.3g frames a second, at most %d frames, no pruning; %lld "
                     "patches a pass", o.allow_image ? "images" : "",
                     o.allow_video ? " and video" : "", ranks_[0]->program.encoder_name.c_str(),
                     mm_proc->config().radio_min_patches, mm_proc->config().radio_max_patches,
                     mm_proc->config().radio_video_patches, mm_proc->config().radio_tubelet,
                     mm_proc->config().fps, mm_proc->config().max_frames,
                     (long long)encd.max_patches);
        else
            RAD_INFO("media: %s%s through '%s'; an image resizes to at most %lld pixels (%lld "
                     "patches a pass), a video to %lld pixels over all its frames",
                     o.allow_image ? "images" : "", o.allow_video ? " and video" : "",
                     ranks_[0]->program.encoder_name.c_str(),
                     (long long)mm_proc->config().image_max_pixels, (long long)encd.max_patches,
                     (long long)mm_proc->config().video_max_pixels);
    }
    /* Audio, when the program declared an audio encoder: framing comes from the container; the
     * encoder states the frame width and frames per output row. */
    const RadEncoderDecl& aend = ranks_[0]->program.audio_encoder;
    if (aend.modalities != 0) {
        mm::AudioConfig ac;
        std::string why;
        if (ac.from_meta(meta_, &why) < 0) {
            RAD_ERR("the '%s' encoder has no feature extractor: %s",
                    ranks_[0]->program.audio_encoder_name.c_str(), why.c_str());
            return RAD_E_INVAL;
        }
        if (ac.n_mels != aend.patch_dim) {
            RAD_ERR("the container's feature extractor makes %d-bin frames; the '%s' encoder takes "
                    "%lld", ac.n_mels, ranks_[0]->program.audio_encoder_name.c_str(),
                    (long long)aend.patch_dim);
            return RAD_E_INVAL;
        }
        /* The tokens around a clip: the config's ids where it names them (Gemma 4's boa/eoa),
         * else the spellings the architecture plugin states (RadAudioFormat). Each must be one
         * token of this vocabulary, or the prompt would carry text where the model was trained on
         * a marker. */
        const RadAudioFormat* afmt = rad_tools_audio_format(plugins_, meta_);
        auto one_token = [&](const char* spell, int32_t* id) -> int {
            if (*id >= 0 || !spell || !*spell) return RAD_OK;
            const std::vector<int32_t> t = tok_bridge.encode(spell, /*add_special=*/false,
                                                             /*parse_special=*/true);
            if (t.size() != 1) {
                RAD_ERR("the architecture plugin spells a clip's marker '%s', which this "
                        "vocabulary reads as %zu tokens rather than one", spell, t.size());
                return RAD_E_INVAL;
            }
            *id = t[0];
            return RAD_OK;
        };
        if (afmt) {
            RAD_TRY(one_token(afmt->audio_open, &ac.tok_start));
            RAD_TRY(one_token(afmt->audio_close, &ac.tok_end));
            auto str = [](const char* p) { return std::string(p ? p : ""); };
            speech_fmt.transcribe_prompt = str(afmt->transcribe_prompt);
            speech_fmt.language_prompt   = str(afmt->language_prompt);
            speech_fmt.transcript_open   = str(afmt->transcript_open);
            speech_fmt.language_lead     = str(afmt->language_lead);
            for (uint32_t i = 0; afmt->languages && i < afmt->n_languages; ++i)
                speech_fmt.languages.emplace_back(str(afmt->languages[2 * i]),
                                                  str(afmt->languages[2 * i + 1]));
        }
        if (ac.tok_start < 0 || ac.tok_end < 0) {
            RAD_ERR("the '%s' encoder's clips have no opening or closing token: the container "
                    "names none and the architecture plugin states none (rad_arch_audio_format)",
                    ranks_[0]->program.audio_encoder_name.c_str());
            return RAD_E_INVAL;
        }
        ac.merge = (int32_t)aend.merge;
        ac.max_frames = aend.max_patches;
        if (!mm_proc) mm_proc = std::make_unique<mm::Processor>();
        if (const int rc = mm_proc->init_audio(ac, &why); rc < 0) {
            RAD_ERR("the '%s' encoder's audio front end cannot be built: %s",
                    ranks_[0]->program.audio_encoder_name.c_str(), why.c_str());
            return rc;
        }
        o.allow_audio = true;
        if (mm::decoder_available() && ac.family == mm::AudioFamily::Gemma4Unified)
            RAD_INFO("media: audio through '%s'; a clip is cut at %.3g s, a token is a frame of %d "
                     "samples (%d ms); %lld frames a pass",
                     ranks_[0]->program.audio_encoder_name.c_str(),
                     (double)mm_proc->audio_config().max_samples / (double)ac.rate, ac.frame_length,
                     ac.frame_length * 1000 / ac.rate, (long long)aend.max_patches);
        else if (mm::decoder_available())
            RAD_INFO("media: audio through '%s'; a clip is cut at %.3g s, %d mel bins a %d ms frame, "
                     "%d frames a token; %lld frames a pass",
                     ranks_[0]->program.audio_encoder_name.c_str(),
                     (double)mm_proc->audio_config().max_samples / (double)ac.rate, ac.n_mels,
                     ac.hop * 1000 / ac.rate, ac.merge, (long long)aend.max_patches);
    }
    if (mm_proc) {
        mm_bridge = std::make_unique<server::MultimodalBridge>(
            mm_proc.get(), encd.modalities | aend.modalities);
        d.mm = mm_bridge.get();
        if (speech_fmt.transcribes() && o.allow_audio) {
            d.speech = &speech_fmt;
            RAD_INFO("speech: /v1/audio/transcriptions through '%s', %zu languages",
                     ranks_[0]->program.audio_encoder_name.c_str(), speech_fmt.languages.size());
        }
    }

    /* An image generator's endpoints: the driver's queue, the declared prompts and sizes, and the
     * processor that prepares a reference picture for the conditioning network. */
    struct ImageBridge final : server::IImageGen {
        gen::Driver*         drv = nullptr;
        const mm::Processor* proc = nullptr;
        server::ImageGenInfo inf;
        Tokenizer            aux;
        bool                 has_aux = false;
        const server::ImageGenInfo& info() const override { return inf; }
        int encode_aux(const std::string& text, std::vector<int32_t>* out) const override {
            if (!has_aux) return RAD_E_UNSUPPORTED;
            out->clear();
            return aux.encode(text, *out, /*add_special=*/true, /*parse_special=*/true);
        }
        int submit(std::unique_ptr<gen::Request> r, std::string* why) override {
            return drv->submit(std::move(r), why);
        }
        int picture(const mm::Frame& f, std::shared_ptr<mm::Item>* out, std::string* why) override {
            if (!proc) {
                if (why) *why = "this model reads no pictures";
                return RAD_E_UNSUPPORTED;
            }
            return proc->image_from(f, out, why);
        }
        int64_t queued() const override { return drv->queued(); }
        int64_t running() const override { return drv->running(); }
    } image_bridge;
    if (!img_gen_ && (cfg_.image_gen_max_pixels > 0 || cfg_.image_gen_max_refs > 0))
        RAD_WARN("--image-gen-max-pixels / --image-gen-max-refs: this model makes no images; "
                 "ignored");
    if (img_gen_) {
        const Program& pg = ranks_[0]->program;
        const RadGeneratorDecl& gd = pg.generator;
        server::ImageGenInfo& in = image_bridge.inf;
        /* The bounds are the plugin's to apply: one that keeps fixed buffers is named. */
        const int64_t px = gd.max_tokens * gd.latent_scale * gd.latent_scale;
        if (cfg_.image_gen_max_pixels > 0 && px > cfg_.image_gen_max_pixels)
            RAD_WARN("--image-gen-max-pixels %lld: '%s' sizes its buffers for %lld pixels and does "
                     "not take the bound", (long long)cfg_.image_gen_max_pixels,
                     pg.gen_str.name.c_str(), (long long)px);
        if (cfg_.image_gen_max_refs > 0 && gd.max_refs > cfg_.image_gen_max_refs)
            RAD_WARN("--image-gen-max-refs %lld: '%s' takes %lld reference pictures and does not "
                     "take the bound", (long long)cfg_.image_gen_max_refs, pg.gen_str.name.c_str(),
                     (long long)gd.max_refs);
        in.name = pg.gen_str.name;
        in.tmpl_text = pg.gen_str.tmpl_text;
        in.tmpl_edit = pg.gen_str.tmpl_edit;
        in.tmpl_image = pg.gen_str.tmpl_image;
        in.tmpl_image_sep = pg.gen_str.tmpl_image_sep;
        in.drop_prefix = pg.gen_str.drop_prefix;
        in.drop_prefix_edit = pg.gen_str.drop_prefix_edit;
        in.tmpl_transparent = pg.gen_str.tmpl_transparent;
        in.latent_scale = gd.latent_scale;
        in.size_multiple = gd.size_multiple;
        in.pixel_channels = gd.pixel_channels;
        in.max_tokens = gd.max_tokens;
        /* Edits need the conditioning network to read pictures, unless only the generator's
         * own encoder reads them. */
        in.refs_encoder_only = gd.layout == RAD_GEN_LAYOUT_JOINT_STEP && in.tmpl_image.empty();
        // A JOINT_STEP image template declares grounded vision plus latent references (Krea)
        // unless vit_ref_area selects dual-resolution independent reference sizing (Qwen-Image-Edit).
        in.refs_fit_output = gd.layout == RAD_GEN_LAYOUT_JOINT_STEP && !in.refs_encoder_only &&
                             gd.vit_ref_area <= 0;
        in.max_refs = mm_proc || in.refs_encoder_only ? gd.max_refs : 0;
        in.ref_shrink_only = gd.ref_shrink_only != 0;
        in.ref_area = gd.ref_area;
        in.vit_ref_area = gd.vit_ref_area;
        in.default_width = gd.default_width;
        in.default_height = gd.default_height;
        in.default_steps = gd.default_steps;
        in.max_lanes = gd.max_lanes;
        in.max_cond_tokens = img_gen_->max_cond_tokens();
        in.fixed_schedule = !pg.gen_str.sigmas.empty();
        in.fixed_steps = (int64_t)pg.gen_str.sigmas.size();
        in.default_cfg = gd.default_cfg;
        in.cfg_original = gd.cfg_original != 0;
        in.has_default_negative = pg.gen_str.has_default_negative;
        in.default_negative = pg.gen_str.default_negative;
        in.min_tokens = gd.min_tokens;
        in.pad_token = gd.pad_token;
        in.aux_tokens = gd.aux_tokens != 0;
        in.aux_max_tokens = gd.aux_max_tokens;
        if (in.aux_tokens) {
            if (!aux_vocab_) {
                RAD_ERR("images: '%s' reads its prompt through a second tokenizer and %s carries "
                        "none; convert it with rad-convert --tokenizer2", in.name.c_str(),
                        cfg_.model.c_str());
                return RAD_E_FORMAT;
            }
            RAD_TRY(image_bridge.aux.init(aux_vocab_));
            image_bridge.has_aux = true;
        }
        in.samplers = gd.train_steps > 0 ? gd.samplers : 0;
        in.default_sampler = gd.default_sampler;
        in.default_scheduler = gd.default_scheduler;
        in.chunk_tokens = gd.chunk_tokens;
        in.chunk_bos = gd.chunk_bos;
        in.chunk_eos = gd.chunk_eos;
        in.chunk_pad = gd.pad_token;
        in.cond_opts = gd.cond_opts;
        image_bridge.drv = img_gen_;
        image_bridge.proc = mm_proc.get();
        d.images = &image_bridge;
        /* The served model id is the generator's own name (qwen-image-2.1), not the container's
         * architecture name. */
        if (cfg_.served_model_name.empty() && !in.name.empty()) {
            o.model_id = in.name;
            decide("--served-model-name", o.model_id, "an image generator: its own name");
        }
        RAD_INFO("images: '%s', %lldx%lld by default, up to %lld latent tokens, %lld picture(s) an "
                 "edit, %s", in.name.c_str(), (long long)in.default_width,
                 (long long)in.default_height, (long long)in.max_tokens, (long long)in.max_refs,
                 in.fixed_schedule ? (std::to_string(in.fixed_steps) + " fixed steps").c_str()
                                   : (std::to_string(in.default_steps) + " steps by default").c_str());
        if (in.samplers)
            RAD_INFO("images: sampler %s, scheduler %s by default", gen::sampler_name(in.default_sampler),
                     gen::scheduler_name(in.default_scheduler));
    }

    /* An audio generator's endpoint: the driver's queue, the declared prompt and limits, and the
     * plugin's rewrite of a request's texts. */
    struct AudioBridge final : server::IAudioGen {
        gen::AudioDriver*      drv = nullptr;
        const LoadedPlugins*   plugins = nullptr;
        server::AudioGenInfo   inf;
        const server::AudioGenInfo& info() const override { return inf; }
        int prepare(int field, const std::string& in, std::string* out,
                    std::string* why) const override {
            const int s = rad_tools_text_prepare(*plugins, field, in, out);
            if (s < 0 && why)
                *why = !out->empty()       ? *out
                       : s == RAD_E_INVAL ? "the model cannot take this text"
                                          : std::string(rad_strerror(s));
            return s;
        }
        int submit(std::unique_ptr<gen::AudioRequest> r, std::string* why) override {
            return drv->submit(std::move(r), why);
        }
        int64_t queued() const override { return drv->queued(); }
        int64_t running() const override { return drv->running(); }
    } audio_bridge;
    if (aud_gen_) {
        const Program& pg = ranks_[0]->program;
        const RadAudioGenDecl& ad = pg.audio_gen;
        server::AudioGenInfo& in = audio_bridge.inf;
        in.name = pg.agen_str.name;
        in.tmpl = pg.agen_str.tmpl;
        in.tmpl_plain = pg.agen_str.tmpl_plain;
        in.neg_tmpl = pg.agen_str.neg_tmpl;
        in.max_prompt = ad.max_prompt;
        in.max_frames = ad.max_frames;
        in.frame_rate_num = ad.frame_rate_num;
        in.frame_rate_den = ad.frame_rate_den;
        in.sample_rate = ad.sample_rate;
        in.channels = ad.channels;
        in.default_steps = ad.voc_chunk > 0 ? 0 : ad.default_steps;
        in.default_cfg = ad.default_cfg;
        in.max_lanes = ad.max_lanes;
        in.branches = ad.branches == 1 ? 1 : 2;
        in.input_special = ad.input_special != 0;
        in.tmpl_ref = pg.agen_str.tmpl_ref;
        in.tmpl_ref_instruct = pg.agen_str.tmpl_ref_instruct;
        in.neg_tmpl_ref = pg.agen_str.neg_tmpl_ref;
        in.ref_item = pg.agen_str.ref_item;
        in.ref_rate = ad.ref_rate;
        in.ref_hop = ad.ref_hop;
        in.ref_max_samples = ad.ref_max_samples;
        in.ref_max = ad.ref_max;
        audio_bridge.drv = aud_gen_;
        audio_bridge.plugins = &plugins_;
        d.audio = &audio_bridge;
        if (cfg_.served_model_name.empty() && !in.name.empty()) {
            o.model_id = in.name;
            decide("--served-model-name", o.model_id, "an audio generator: its own name");
        }
        RAD_INFO("audio: '%s', %lld Hz x %lld, up to %lld frames (%lld s), %lld at once, %s",
                 in.name.c_str(), (long long)in.sample_rate, (long long)in.channels,
                 (long long)in.max_frames,
                 (long long)(in.max_frames * in.frame_rate_den / in.frame_rate_num),
                 (long long)in.max_lanes,
                 ad.voc_chunk > 0
                     ? fmt("played %lld frames at a time as they are made",
                           (long long)ad.voc_chunk).c_str()
                     : fmt("%lld steps a window by default", (long long)in.default_steps).c_str());
    }

    /* A video generator's endpoints: the driver's queue and the declared prompt, sizes and
     * lengths. */
    struct ShapeBridge final : server::IShapeGen {
        gen::ShapeDriver* drv = nullptr;
        const gen::ShapeGenInfo& info() const override { return drv->info(); }
        int submit(std::unique_ptr<gen::ShapeRequest> r, std::string* why) override {
            return drv->submit(std::move(r), why);
        }
        int64_t queued() const override { return drv->queued(); }
        int64_t running() const override { return drv->running(); }
    } shape_bridge;
    if (shp_gen_) {
        shape_bridge.drv = shp_gen_;
        d.shapes = &shape_bridge;
        const gen::ShapeGenInfo& in = shp_gen_->info();
        if (cfg_.served_model_name.empty() && !in.name.empty()) {
            o.model_id = in.name;
            decide("--served-model-name", o.model_id, "a shape generator: its own name");
        }
        RAD_INFO("shape: '%s', a %lldx%lld picture to a field sampled at %lld cells a side by "
                 "default (%lld..%lld), %lld steps by default at guidance %g",
                 in.name.c_str(), (long long)in.canvas, (long long)in.canvas,
                 (long long)in.default_resolution, (long long)in.min_resolution,
                 (long long)in.max_resolution, (long long)in.default_steps, in.default_guidance);
    }
    struct FilterBridge final : server::IImageFilter {
        gen::FilterDriver* drv = nullptr;
        const gen::FilterInfo& info() const override { return drv->info(); }
        int submit(std::unique_ptr<gen::FilterRequest> r, std::string* why) override {
            return drv->submit(std::move(r), why);
        }
        int64_t queued() const override { return drv->queued(); }
        int64_t running() const override { return drv->running(); }
    } filter_bridge;
    if (flt_gen_) {
        filter_bridge.drv = flt_gen_;
        d.filter = &filter_bridge;
        const gen::FilterInfo& in = flt_gen_->info();
        if (cfg_.served_model_name.empty() && !in.name.empty()) {
            o.model_id = in.name;
            decide("--served-model-name", o.model_id, "an image filter: its own name");
        }
        RAD_INFO("filter: '%s', a picture to %dx its size in tiles of %d pixels (%d of halo), up "
                 "to %lld pixels", in.name.c_str(), (int)in.scale, (int)in.tile, (int)in.halo,
                 (long long)in.max_pixels);
    }
    struct VideoBridge final : server::IVideoGen {
        gen::VideoDriver*    drv = nullptr;
        server::VideoGenInfo inf;
        const server::VideoGenInfo& info() const override { return inf; }
        int submit(std::unique_ptr<gen::VideoRequest> r, std::string* why) override {
            return drv->submit(std::move(r), why);
        }
        int64_t queued() const override { return drv->queued(); }
        int64_t running() const override { return drv->running(); }
    } video_bridge;
    if (vid_gen_) {
        const Program& pg = ranks_[0]->program;
        const RadVideoGenDecl& vd = pg.video_gen;
        server::VideoGenInfo& in = video_bridge.inf;
        in.name = pg.vgen_str.name;
        in.tmpl = pg.vgen_str.tmpl;
        in.max_text = vd.max_text;
        in.fps_num = vd.fps_num;
        in.fps_den = vd.fps_den;
        in.frames_per_chunk = vd.frames_per_chunk;
        in.frames_tail = vd.frames_tail;
        in.min_chunks = vd.min_chunks;
        in.max_chunks = vd.max_chunks;
        in.size_multiple = vd.size_multiple;
        in.min_side = vd.min_side;
        in.max_area = vd.max_area;
        in.max_aspect = vd.max_aspect;
        in.default_width = vd.default_width;
        in.default_height = vd.default_height;
        in.default_chunks = vd.default_chunks;
        in.sample_rate = vd.sample_rate;
        in.channels = vd.audio_channels;
        in.default_steps = vd.default_steps;
        in.max_steps = vd.max_steps;
        in.fixed_steps = vd.n_rungs > 0;
        in.shift_video = vd.shift_video;
        in.shift_audio = vd.shift_audio;
        in.upscale_max = vd.upscale_max;
        in.upscale_refine = vd.upscale_refine;
        in.step_evals = vd.sched_kind != 0;
        in.unipc_only = vd.sched_kind == RAD_VIDEO_SCHEDULE_UNIPC;
        in.guidance_cfg_only = vd.guidance == RAD_VIDEO_GUIDANCE_CFG;
        in.guidance = vd.guidance != 0;
        for (int i = 0; i < 8; ++i) in.guidance_default[i] = vd.guidance_default[i];
        in.default_negative = pg.vgen_str.default_negative;
        in.image_cond = vd.image_cond != 0;
        in.image_crf = vd.image_crf;
        in.length_head = vd.duration_out != RAD_NULL_HANDLE;
        in.decoders = pg.vgen_str.decoders;
        in.decoder_max_area = pg.vgen_str.decoder_max_area;
        if (in.image_cond && in.image_crf > 0 && !mm::h264_roundtrip_available())
            RAD_WARN("video: '%s' prepares a first frame with an H.264 round trip at crf %d, which "
                     "needs an H.264 encoder and decoder; this build's libavcodec lacks one, so "
                     "input_reference is refused", in.name.c_str(), (int)in.image_crf);
        in.max_lanes = vd.max_lanes;
        in.max_ref_images = vd.max_ref_images;
        in.max_ref_videos = vd.max_ref_videos;
        in.max_ref_audios = vd.max_ref_audios;
        in.max_enc_frames = vd.max_enc_frames;
        in.max_enc_side = vd.max_enc_side;
        in.max_enc_samples = vd.max_enc_samples;
        in.enc_ratio = vd.enc_ratio;
        video_bridge.drv = vid_gen_;
        d.videos = &video_bridge;
        if (cfg_.served_model_name.empty() && !in.name.empty()) {
            o.model_id = in.name;
            decide("--served-model-name", o.model_id, "a video generator: its own name");
        }
        const double fps = (double)in.fps_num / (double)in.fps_den;
        RAD_INFO("video: '%s', %lldx%lld by default (up to %lld pixels), %.2f to %.2f s at %g fps "
                 "with %lld Hz x %lld sound, %lld steps by default",
                 in.name.c_str(), (long long)in.default_width, (long long)in.default_height,
                 (long long)in.max_area,
                 (double)(in.frames_per_chunk * in.min_chunks + in.frames_tail) / fps,
                 (double)(in.frames_per_chunk * in.max_chunks + in.frames_tail) / fps, fps,
                 (long long)in.sample_rate, (long long)in.channels, (long long)in.default_steps);
        if (in.upscale_max > 0.0)
            RAD_INFO("video: latent upscaling up to %gx, the last %lld evaluations at the full size "
                     "by default", in.upscale_max, (long long)in.upscale_refine);
    }

    if (encd.modalities == 0 && aend.modalities == 0 && cfg_.media_flags_set())
        RAD_WARN("media: the media flags do nothing here -- this model %s",
                 cfg_.mm_max_patches == 0 ? "is served text only (--mm-max-patches 0)"
                                          : "takes no images or video");

    server::Server srv(d, o);
    srv_ = &srv;
    struct ClearSrv { server::Server** p; ~ClearSrv() { *p = nullptr; } } clear_srv{ &srv_ };
    if (cfg_.max_queued_requests <= 0)
        decide("--max-queued-requests", std::to_string(srv.queue_cap()), "8 x --max-num-seqs");

    /* A default the template refuses would 400 every chat request that relies on it. Bad
     * --chat-template-kwargs stop startup; --reasoning-effort only warns, since clients that send
     * their own effort are unaffected. */
    if (d.chat && (!cfg_.chat_template_kwargs.empty() || !cfg_.reasoning_effort.empty())) {
        std::string kw_why, eff_why;
        srv.check_template_defaults(&kw_why, &eff_why);
        if (!kw_why.empty()) {
            RAD_ERR("--chat-template-kwargs: the chat template refuses a request carrying them: %s",
                    kw_why.c_str());
            return RAD_E_INVAL;
        }
        if (!eff_why.empty())
            RAD_WARN("--reasoning-effort %s: the chat template refuses it, so every chat request "
                     "that sends no reasoning effort of its own will be answered 400: %s",
                     cfg_.reasoning_effort.c_str(), eff_why.c_str());
    }
    /* Log the efforts the template accepts (a client sending another gets this set in its 400,
     * and /server_info shows it). A map target the template refuses stops startup. */
    if (d.chat) {
        const std::vector<std::string> efforts = srv.probe_reasoning_efforts();
        std::string mapped;
        for (const auto& [from, to] : cfg_.reasoning_effort_map)
            mapped += fmt("%s%s -> %s", mapped.empty() ? "" : ", ", from.c_str(), to.c_str());
        if (!efforts.empty()) {
            std::string list;
            for (const std::string& e : efforts) list += (list.empty() ? "" : ", ") + e;
            RAD_INFO("chat: the template takes reasoning_effort %s; %s%s%s", list.c_str(),
                     server::off_efforts_note(srv.template_off_efforts()).c_str(),
                     mapped.empty() ? "" : "; mapped: ", mapped.c_str());
            /* What a request naming no effort gets, which a client cannot see: a template may
             * render a level into a system prompt (Qwen3.8's renders xhigh). */
            const std::string& dflt = srv.template_default_effort();
            if (cfg_.reasoning_effort.empty() && !dflt.empty())
                RAD_INFO("chat: a request naming no reasoning_effort renders as '%s', the "
                         "template's own default (--reasoning-effort sets another)", dflt.c_str());
        } else {
            /* A template that takes any word publishes no set, but an operator still needs to
             * know when "none" is a level and not the thinking switch. */
            if (!srv.template_off_efforts().empty())
                RAD_INFO("chat: the template takes any reasoning_effort; %s",
                         server::off_efforts_note(srv.template_off_efforts()).c_str());
            if (!mapped.empty()) RAD_INFO("chat: reasoning_effort mapped: %s", mapped.c_str());
        }
        if (const std::string why = srv.check_reasoning_effort_map(); !why.empty()) {
            RAD_ERR("--reasoning-effort-map %s", why.c_str());
            return RAD_E_INVAL;
        }
    }
    /* Thinking bounds the model cannot hold stop startup; they would silently apply to no
     * request. */
    if (const std::string why = srv.check_thinking_budget(); !why.empty()) {
        RAD_ERR("thinking token bounds: %s", why.c_str());
        return RAD_E_INVAL;
    }
    if (!cfg_.report_once) print_startup_report(RAD_OK);
    const char* const keyed = o.api_key.empty() ? "" : "; a bearer key is required";
    if (embedding_ && server::is_reranker(d.embed))
        /* Brilliance: a reranker answers /rerank and /v1/rerank; /v1/embeddings is 501 for it
         * ("this is a reranker; use /rerank"). */
        RAD_INFO("model %s serves  (/rerank and /v1/rerank; /v1/embeddings, completions and chat "
                 "are 501%s)", cfg_.served_model_name.c_str(), keyed);
    else if (embedding_ && server::is_classifier(d.embed))
        RAD_INFO("model %s serves  (/classify, /v1/classify and /v1/embeddings; completions and "
                 "chat are 501%s)", cfg_.served_model_name.c_str(), keyed);
    else if (embedding_)
        RAD_INFO("model %s serves  (/v1/embeddings; completions and chat are 501%s)",
                 cfg_.served_model_name.c_str(), keyed);
    else if (aud_gen_ && o.speech_refused)
        RAD_WARN("model %s serves nothing: /v1/audio/speech is not supported in this build and "
                 "answers 501, as do completions and chat", cfg_.served_model_name.c_str());
    else if (aud_gen_)
        RAD_INFO("model %s serves  (/v1/audio/speech; completions and chat are 501%s)",
                 cfg_.served_model_name.c_str(), keyed);
    else if (vid_gen_)
        RAD_INFO("model %s serves  (/v1/videos; completions and chat are 501%s)",
                 cfg_.served_model_name.c_str(), keyed);
    else if (flt_gen_)
        RAD_INFO("model %s serves  (/v1/images/edits, one picture upscaled; completions and chat "
                 "are 501%s)", cfg_.served_model_name.c_str(), keyed);
    else if (shp_gen_)
        RAD_INFO("model %s serves  (/generate, /send and /status/{uid}; completions and "
                 "chat are 501%s)", cfg_.served_model_name.c_str(), keyed);
    else if (gen_)
        RAD_INFO("model %s serves  (/v1/images/generations%s; completions and chat are "
                 "501%s)", cfg_.served_model_name.c_str(),
                 d.images && d.images->info().max_refs > 0 ? " and /v1/images/edits" : "", keyed);
    else
        RAD_INFO("model %s serves  (/v1/completions%s%s)", cfg_.served_model_name.c_str(),
                 d.chat ? "; /v1/chat/completions with tools and reasoning" : "; chat is 501",
                 keyed);

    /* The live view (spec §16, off by default): the console's throughput heartbeat
     * (core/server/liveview.h). Redirected, it prints one key=value line per interval with no
     * escape sequences; the renderer is chosen once by isatty(). LiveView holds no data and only
     * calls `snap`. Scoped here so its thread is joined before Deps goes out of scope. */
    std::unique_ptr<server::LiveView> live;
    if (cfg_.live_view) {
        live = std::make_unique<server::LiveView>(snap);
        live->start();
    }

    /* A model serves behind the process's front (server/front.h); the process's signals are the
     * fleet's (fleet/fleet.cpp). This model ends when the front stops or the fleet asks it to. */
    if (!front_) {
        RAD_ERR("model %s: no front to serve behind", cfg_.served_model_name.c_str());
        if (live) live->stop();
        return RAD_E_STATE;
    }
    /* Startup ends here; a quiet server from now on is an idle one. */
    startup_watch_.reset();
    srv.note_ready(startup_begin_ns_);
    /* With slots the upload that woke this model runs as soon as the front opens, and writes only
     * while the engine is serving. */
    if (cvec_slots_) serving_.store(true, std::memory_order_release);
    front_->attach(cfg_.served_model_name, front_aliases_, &srv);
    serving_.store(true, std::memory_order_release);
    RAD_INFO("model %s: ready", cfg_.served_model_name.c_str());
    {
        std::unique_lock<std::mutex> lk(stop_mu_);
        while (!front_->stopping() && !stop_requested_.load(std::memory_order_acquire)) {
            if (loop_status_.load(std::memory_order_acquire) < 0) {
                RAD_ERR("model %s: stopping: the step loop failed with %s",
                        cfg_.served_model_name.c_str(),
                        rad_strerror(loop_status_.load(std::memory_order_acquire)));
                break;
            }
            stop_cv_.wait_for(lk, std::chrono::milliseconds(100), [&] {
                return stop_requested_.load(std::memory_order_acquire) ||
                       front_->stopping() ||
                       loop_status_.load(std::memory_order_acquire) < 0;
            });
        }
    }
    serving_.store(false, std::memory_order_release);
    /* The responses already handed out run to their end, for as long as the stop allows: a
     * stream holds its lease until the client has it all or leaves. Past that the server ends
     * them (Server::retire stops every stream and job), and they let go at once. */
    const int64_t drain = stop_drain_ms_.load(std::memory_order_relaxed);
    if (stoplog::active()) stop_snapshot();
    stoplog::Step drain_step("model." + cfg_.served_model_name + ".drain", drain);
    if (!front_->detach(cfg_.served_model_name, (int)std::min<int64_t>(drain, INT32_MAX))) {
        drain_step.end("the drain timed out; the open responses are ended (retire)");
        RAD_WARN("model %s: responses still open after %lld ms; ending them",
                 cfg_.served_model_name.c_str(), (long long)drain);
        srv.retire();
        /* `srv` lives in this frame and a response names it to the last, so it cannot go while one
         * is held. Past five minutes the model is wedged, and the process exits as for a GPU fault
         * so a restart brings the others back. */
        for (int min = 1; !front_->detach(cfg_.served_model_name, 60000); ++min) {
            if (min >= 5)
                fatal("model %s: responses still held %d minutes after they were ended; exiting "
                      "so a restart can bring the server back", cfg_.served_model_name.c_str(), min);
            RAD_WARN("model %s: responses still held %d minute(s) after they were ended",
                     cfg_.served_model_name.c_str(), min);
        }
    }
    drain_step.end();
    srv.retire();
    stoplog::note("engine.retired", "model %s: responses ended, server retired",
                  cfg_.served_model_name.c_str());
    if (live) live->stop();
    const int st = loop_status_.load(std::memory_order_acquire);
    return st < 0 ? st : RAD_OK;
}

/* Brilliance: the stop journal's picture of this model at the stop (util/stoplog.h): each request
 * with its phase (waiting, prefill with how much of the prompt is in, decode), from the scheduler's
 * published copy, so reading it takes no step lock. */
void Engine::stop_snapshot() const {
    std::vector<Scheduler::ReqStat> rs(256);
    const int n = sched_.observed_requests(rs.data(), (int)rs.size());
    const SchedMetrics m = sched_.observed_metrics();
    /* 2.6.0's observed_requests also lists the requests closed in the last moments, with their final
     * counters (recent_done_); they are no phase of the stop. */
    auto open = [](const Scheduler::ReqStat& q) {
        return q.state == (int)ReqState::Waiting || q.state == (int)ReqState::Running ||
               q.state == (int)ReqState::Preempted;
    };
    int prefill = 0, decode = 0, waiting = 0;
    for (int i = 0; i < n; ++i) {
        const Scheduler::ReqStat& q = rs[(size_t)i];
        if (!open(q)) continue;
        if (!q.running) ++waiting;
        else if (q.computed_tokens < q.prompt_tokens) ++prefill;
        else ++decode;
    }
    const char* phase = prefill > 0 ? "mid-prefill" : decode > 0 ? "mid-decode" : waiting > 0 ? "queued" : "idle";
    stoplog::note("engine.at_stop", "model %s tp %d: %s; running %lld, queued %lld; prefill %d, "
                  "decode %d, waiting %d; step %lld", cfg_.served_model_name.c_str(), cfg_.tp, phase,
                  (long long)m.running, (long long)m.queue_depth, prefill, decode, waiting,
                  (long long)m.step);
    for (int i = 0, shown = 0; i < n && shown < 16; ++i) {
        const Scheduler::ReqStat& q = rs[(size_t)i];
        if (!open(q)) continue;
        ++shown;
        stoplog::note("engine.request", "model %s id %llu: %s, prompt %lld, in the cache %lld, "
                      "output %lld, age %.1f s", cfg_.served_model_name.c_str(),
                      (unsigned long long)q.id,
                      !q.running ? "waiting" : q.computed_tokens < q.prompt_tokens ? "prefill" : "decode",
                      (long long)q.prompt_tokens, (long long)q.computed_tokens,
                      (long long)q.output_tokens, q.age_s);
    }
}

}  /* namespace rad */
