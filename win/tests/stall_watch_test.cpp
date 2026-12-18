/* Brilliance: the native HIP backend's stall watch (win/device/stall_watch.h), driven with a clock
 * of the test's own, so no card is needed:
 *   - a long healthy step whose beacons keep moving is never a stall, however long its wait
 *     (2026-11-20: 32K-token prefills on Gemma 4 12B and 31B logged false E lines);
 *   - the same step without beacons reads as one, as it did before them;
 *   - a real stall is still reported, once, stall_ms after the beacons stop: a hung kernel or
 *     work never submitted, with or without work that drained before it;
 *   - a reported stall that the device comes back from says so, and a later stall is reported
 *     again;
 *   - frozen beacons with nobody waiting are not a stall;
 *   - the issuing thread's cadence puts a beacon behind every `every`-th op. */
#include "rad_test.h"

#include "stall_watch.h"
#include "../brt/card_stall.h"
#include "../brt/packet_history.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr int64_t kStall = 5000;

/* Four slots, as the backend reads them: slot 0 the busy stream, slot 1 an idle one, 2 and 3
 * unused (0). */
struct Card {
    std::vector<uint64_t> words = std::vector<uint64_t>(4, 0);
    uint64_t serial = 0;
    void beacon(size_t slot = 0) { words[slot] = ++serial; }
};

}  /* namespace */

TEST(a_long_step_whose_beacons_move_is_never_a_stall) {
    rad::HipStallWatch w(kStall);
    Card c;
    c.beacon(1);   /* the idle stream's last beacon, from before */
    (void)w.observe(c.words.data(), c.words.size(), 0);
    const uint64_t id = w.wait_begin(1000);   /* one host wait for the whole prefill */
    for (int64_t t = 1000; t <= 26000; t += 1000) {   /* a 25 s step, read once a second */
        if (t % 2000 == 0) c.beacon(0);               /* a beacon every 2 s of GPU time */
        bool moved = false;
        CHECK_EQ(w.observe(c.words.data(), c.words.size(), t, &moved), (int64_t)0);
        CHECK_EQ(moved, t % 2000 == 0);
        const rad::HipStallWatch::Verdict v = w.check(t);
        CHECK_EQ(v.ms, (int64_t)0);
        CHECK(!v.report);
    }
    CHECK_EQ(w.wait_end(id, 26500), (int64_t)0);
    CHECK_EQ(w.waiting(), (size_t)0);
    CHECK_EQ(w.beacon_moves(), (uint64_t)13 + 1);   /* 13 in the step, 1 at the start */
}

TEST(the_same_step_without_beacons_reads_as_a_stall) {
    rad::HipStallWatch w(kStall);
    const uint64_t id = w.wait_begin(1000);
    CHECK_EQ(w.check(5999).ms, (int64_t)0);
    const rad::HipStallWatch::Verdict at = w.check(6000);
    CHECK_EQ(at.ms, (int64_t)5000);
    CHECK(at.report);
    const rad::HipStallWatch::Verdict later = w.check(9000);
    CHECK_EQ(later.ms, (int64_t)8000);
    CHECK(!later.report);   /* reported once a stall */
    (void)w.wait_end(id, 9500);
    CHECK_EQ(w.check(9500).ms, (int64_t)0);
}

TEST(a_hung_step_is_reported_once_stall_ms_after_its_beacons_stop) {
    rad::HipStallWatch w(kStall);
    Card c;
    const uint64_t id = w.wait_begin(0);
    /* Queued work drains for 3 s, beacons moving, then a kernel hangs (or the rest was never
     * submitted): the words stop. */
    int64_t t = 0;
    for (; t <= 3000; t += 500) {
        c.beacon(0);
        (void)w.observe(c.words.data(), c.words.size(), t);
        CHECK(!w.check(t).report);
    }
    const int64_t last_move = 3000;
    int reports = 0;
    int64_t reported_at = -1;
    for (t = last_move + 1000; t <= 70000; t += 1000) {
        bool moved = true;
        (void)w.observe(c.words.data(), c.words.size(), t, &moved);   /* the same words */
        CHECK(!moved);
        const rad::HipStallWatch::Verdict v = w.check(t);
        if (t - last_move < kStall) {
            CHECK_EQ(v.ms, (int64_t)0);
        } else {
            CHECK_EQ(v.ms, t - last_move);
        }
        if (v.report) {
            ++reports;
            reported_at = t;
        }
    }
    CHECK_EQ(reports, 1);
    CHECK_EQ(reported_at, last_move + kStall);
    CHECK(w.check(70000).ms > 60000);   /* /health's "stuck" limit is a minute */
    CHECK_EQ(w.last_beacon(), last_move);
    (void)id;
}

TEST(a_stall_before_any_beacon_is_reported_from_the_wait_start) {
    rad::HipStallWatch w(kStall);
    Card c;
    (void)w.observe(c.words.data(), c.words.size(), 0);   /* all slots 0: nothing yet */
    const uint64_t id = w.wait_begin(2000);
    for (int64_t t = 2000; t < 7000; t += 1000) {
        (void)w.observe(c.words.data(), c.words.size(), t);
        CHECK(!w.check(t).report);
    }
    const rad::HipStallWatch::Verdict v = w.check(7000);
    CHECK(v.report);
    CHECK_EQ(v.ms, (int64_t)5000);
    CHECK_EQ(w.last_beacon(), (int64_t)-1);
    CHECK_EQ(w.beacon_moves(), (uint64_t)0);
    (void)id;
}

TEST(a_beacon_that_moved_before_the_wait_does_not_hide_a_stall_in_it) {
    rad::HipStallWatch w(kStall);
    Card c;
    c.beacon(0);
    (void)w.observe(c.words.data(), c.words.size(), 10000);
    const uint64_t id = w.wait_begin(20000);   /* the last progress was 10 s before the wait */
    CHECK_EQ(w.check(24999).ms, (int64_t)0);
    CHECK(w.check(25000).report);
    (void)id;
}

TEST(a_reported_stall_the_device_resumes_from_says_so_and_a_later_one_is_reported_again) {
    rad::HipStallWatch w(kStall);
    Card c;
    const uint64_t id = w.wait_begin(0);
    CHECK(w.check(5000).report);
    w.kicked(5100);                            /* the markers went on the streams */
    c.beacon(0);                               /* and the device moved */
    CHECK_EQ(w.observe(c.words.data(), c.words.size(), 5400), (int64_t)5100);
    CHECK_EQ(w.check(5400).ms, (int64_t)0);
    /* The kick is told once; the next progress is just progress. */
    CHECK_EQ(w.progress(5500), (int64_t)0);
    /* Still in the same wait, the device stops again. */
    CHECK(!w.check(10400).report);
    const rad::HipStallWatch::Verdict again = w.check(10500);
    CHECK(again.report);
    CHECK_EQ(again.ms, (int64_t)5000);
    CHECK_EQ(w.wait_end(id, 11000), (int64_t)0);   /* not kicked this time */
}

TEST(frozen_beacons_with_nobody_waiting_are_not_a_stall) {
    rad::HipStallWatch w(kStall);
    Card c;
    c.beacon(0);
    (void)w.observe(c.words.data(), c.words.size(), 0);
    for (int64_t t = 0; t <= 120000; t += 10000) {
        (void)w.observe(c.words.data(), c.words.size(), t);
        CHECK_EQ(w.check(t).ms, (int64_t)0);
    }
    /* A wait that ends inside the limit leaves nothing behind. */
    const uint64_t id = w.wait_begin(130000);
    CHECK_EQ(w.check(134000).ms, (int64_t)0);
    (void)w.wait_end(id, 134500);
    CHECK_EQ(w.check(200000).ms, (int64_t)0);
}

TEST(two_waits_the_oldest_counts_and_any_progress_resets) {
    rad::HipStallWatch w(kStall);
    const uint64_t a = w.wait_begin(0);
    const uint64_t b = w.wait_begin(3000);
    CHECK(w.check(5000).report);               /* from a's start */
    (void)w.wait_end(b, 6000);                 /* b returned: progress */
    CHECK_EQ(w.check(10999).ms, (int64_t)0);
    CHECK(w.check(11000).report);              /* a is still blocked, 5 s after b's return */
    (void)a;
}

TEST(a_slot_given_back_and_rewritten_is_progress_and_unwritten_slots_are_not) {
    rad::HipStallWatch w(kStall);
    std::vector<uint64_t> words = { 0, 0, 0, 0 };
    bool moved = true;
    (void)w.observe(words.data(), words.size(), 0, &moved);
    CHECK(!moved);
    words[2] = 7;                               /* a write that landed */
    (void)w.observe(words.data(), words.size(), 100, &moved);
    CHECK(moved);
    (void)w.observe(words.data(), words.size(), 200, &moved);
    CHECK(!moved);                              /* the same value read again */
    words.push_back(0);                         /* a longer reading: the new slot unwritten */
    (void)w.observe(words.data(), words.size(), 300, &moved);
    CHECK(!moved);
}

TEST(the_cadence_puts_a_beacon_behind_every_nth_op_and_none_when_off) {
    rad::BeaconCadence c{ 64, 0 };
    int due = 0, first = -1;
    for (int op = 1; op <= 640; ++op)
        if (c.due()) {
            ++due;
            if (first < 0) first = op;
        }
    CHECK_EQ(due, 10);
    CHECK_EQ(first, 64);
    rad::BeaconCadence off{ 0, 0 };
    for (int op = 0; op < 1000; ++op) CHECK(!off.due());
    rad::BeaconCadence each{ 1, 0 };
    for (int op = 0; op < 10; ++op) CHECK(each.due());
}

namespace {
namespace reload = brl::brt::card_stall::detail;

struct FakeStream {
    uint64_t seq;
    reload::KickUsers users;
};
}  // namespace

TEST(private_reload_refuses_a_recovered_stall_even_before_the_kick_runs) {
    rad::HipStallWatch w(kStall);
    reload::Reload gate(w);
    CHECK(!gate.can_start());
    CHECK(gate.arm(0));
    CHECK(!gate.arm(0));
    CHECK(gate.can_start());
    gate.watcher_started();
    const auto first = w.wait_begin(0);
    CHECK(!gate.can_start());
    CHECK(!gate.check(kStall - 1).report);
    (void)w.wait_end(first, kStall);
    CHECK(gate.can_start());  // a clean boundary

    const auto second = w.wait_begin(6000);
    CHECK(gate.check(11000).report);
    CHECK(gate.armed());
    CHECK(!gate.check(11001).report);
    CHECK_EQ(w.wait_end(second, 11002), (int64_t)0);  // dispatch still paused
    CHECK_EQ(gate.check(11003).ms, (int64_t)0);
    CHECK(!gate.can_start());
    w.kicked(11004);
    const uint64_t moved = 1;
    CHECK_EQ(w.observe(&moved, 1, 11005), (int64_t)11004);
    CHECK(!gate.arm(0));
    CHECK(!gate.can_start());
    (void)w.wait_begin(12000);
    CHECK(gate.check(17000).report);  // still report subsequent stalls
}

TEST(private_reload_is_opt_in_and_refuses_late_arming) {
    rad::HipStallWatch w(kStall);
    reload::Reload gate(w);
    CHECK(!gate.arm(1));
    gate.watcher_started();
    const auto id = w.wait_begin(0);
    CHECK(!gate.arm(0));
    CHECK(gate.check(kStall).report);
    CHECK(!gate.armed());
    w.kicked(kStall);
    CHECK_EQ(w.wait_end(id, kStall + 1), kStall);
    CHECK(!gate.arm(0));  // an unprotected kick could still be outstanding
    CHECK(!gate.can_start());
}

TEST(private_kick_skips_erased_and_reused_streams) {
    std::mutex mu;
    std::condition_variable idle;
    std::map<int, FakeStream> live;
    live[7] = {1, {}};
    const auto snapshot = live.at(7).seq;
    live.erase(7);
    CHECK(!reload::KickUse(true, mu, idle, live, 7, snapshot));
    live[7] = {2, {}};
    CHECK(!reload::KickUse(true, mu, idle, live, 7, snapshot));
    const reload::KickUse ordinary(false, mu, idle, live, 7, snapshot);
    CHECK(bool(ordinary));
    CHECK_EQ(live.at(7).users.count, (size_t)0);
    {
        const reload::KickUse current(true, mu, idle, live, 7, 2);
        CHECK(bool(current));
        CHECK_EQ(live.at(7).users.count, (size_t)1);
    }
    CHECK_EQ(live.at(7).users.count, (size_t)0);
}

TEST(private_stream_retirement_excludes_new_kicks_and_drains_every_borrower) {
    std::mutex mu;
    std::condition_variable idle, started;
    std::map<int, FakeStream> live{{7, {1, {}}}, {8, {2, {}}}};
    bool removing = false, excluded = false, independent = false, last_held = false;
    std::thread destroy;
    {
        const reload::KickUse first(true, mu, idle, live, 7, 1);
        {
            const reload::KickUse second(true, mu, idle, live, 7, 1);
            destroy = std::thread([&] {
                std::unique_lock<std::mutex> lock(mu);
                removing = true;
                started.notify_one();
                live.at(7).users.drain(lock, idle);
                live.erase(7);
            });
            {
                // The remover releases mu only once retirement has begun.
                std::unique_lock<std::mutex> lock(mu);
                started.wait(lock, [&] { return removing; });
            }
            const reload::KickUse late(true, mu, idle, live, 7, 1);
            const reload::KickUse other(true, mu, idle, live, 8, 2);
            excluded = first && second && !late;
            independent = bool(other);
        }
        std::lock_guard<std::mutex> lock(mu);
        last_held = live.count(7) && live.at(7).users.count == 1;
    }
    destroy.join();
    CHECK(excluded);
    CHECK(independent);
    CHECK(last_held);
    CHECK(!live.count(7));
    CHECK_EQ(live.at(8).users.count, (size_t)0);
}

namespace {

using RegStatus = reload::WorkerController::RegisterStatus;

struct Gate {
    std::mutex mu;
    std::condition_variable cv;
    bool open = false;
    void release() {
        std::lock_guard<std::mutex> lk(mu);
        open = true;
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [this] { return open; });
    }
};

struct CounterWait {
    std::mutex mu;
    std::condition_variable cv;
    int value = 0;
    int inc() {
        std::lock_guard<std::mutex> lk(mu);
        const int next = ++value;
        cv.notify_all();
        return next;
    }
    void wait_at_least(int target) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [this, target] { return value >= target; });
    }
    int get() {
        std::lock_guard<std::mutex> lk(mu);
        return value;
    }
};

}  // namespace

TEST(worker_start_stop_joins_idempotently_and_rejects_restart) {
    reload::WorkerController ctrl(std::chrono::milliseconds(1));
    std::atomic<int> reg_calls{0};
    CounterWait ticks;
    std::atomic<int> kicks{0};

    auto reg = [](void* ctx) -> RegStatus {
        static_cast<std::atomic<int>*>(ctx)->fetch_add(1);
        return RegStatus::Ok;
    };
    auto tick = [](void* ctx, int) {
        static_cast<CounterWait*>(ctx)->inc();
    };
    auto kick = [](void* ctx) {
        static_cast<std::atomic<int>*>(ctx)->fetch_add(1);
    };

    CHECK(!ctrl.stopped());
    CHECK(ctrl.needs_watcher_start());
    CHECK(ctrl.start_watcher(reg, &reg_calls, tick, &ticks));
    CHECK(!ctrl.needs_watcher_start());
    CHECK(!ctrl.start_watcher(reg, &reg_calls, tick, &ticks));  // duplicate start refused
    CHECK_EQ(reg_calls.load(), 1);

    ticks.wait_at_least(2);
    ctrl.stop();
    ctrl.stop();  // idempotent
    CHECK(ctrl.stopped());
    CHECK(!ctrl.needs_watcher_start());

    const int after_stop = ticks.get();
    CHECK(after_stop >= 2);
    CHECK(!ctrl.start_watcher(reg, &reg_calls, tick, &ticks));
    CHECK(!ctrl.dispatch_kick(reg, &reg_calls, kick, &kicks));
    CHECK_EQ(reg_calls.load(), 1);
    CHECK_EQ(kicks.load(), 0);
    CHECK_EQ(ticks.get(), after_stop);
}

TEST(worker_rejects_start_when_registration_reports_stopped_or_failed) {
    auto tick = [](void* ctx, int) { static_cast<CounterWait*>(ctx)->inc(); };
    auto kick = [](void* ctx) { static_cast<CounterWait*>(ctx)->inc(); };

    // Transient registration failure (e.g. atexit registration failed): no thread spawns,
    // controller does not mark itself stopped, and a later Ok registration can succeed.
    {
        reload::WorkerController ctrl(std::chrono::milliseconds(1));
        struct RegState {
            std::atomic<int> calls{0};
            std::atomic<int> mode{0};  // 0 = Failed, 1 = Ok
        } rs;
        auto reg = [](void* ctx) -> RegStatus {
            auto* s = static_cast<RegState*>(ctx);
            s->calls.fetch_add(1);
            return s->mode.load() == 0 ? RegStatus::Failed : RegStatus::Ok;
        };
        CounterWait ticks, kicks;
        CHECK(!ctrl.start_watcher(reg, &rs, tick, &ticks));
        CHECK(!ctrl.dispatch_kick(reg, &rs, kick, &kicks));
        CHECK(!ctrl.stopped());
        CHECK(ctrl.needs_watcher_start());
        CHECK_EQ(ticks.get(), 0);
        CHECK_EQ(kicks.get(), 0);

        rs.mode.store(1);
        CHECK(ctrl.start_watcher(reg, &rs, tick, &ticks));
        ticks.wait_at_least(1);
        ctrl.stop();
        CHECK(ctrl.stopped());
        CHECK_EQ(rs.calls.load(), 3);
    }

    // Registration reports Stopped (process_stop already ran): permanently stops and rejects
    // subsequent starts/kicks without re-entering registration.
    {
        reload::WorkerController ctrl(std::chrono::milliseconds(1));
        std::atomic<int> calls{0};
        auto reg = [](void* ctx) -> RegStatus {
            static_cast<std::atomic<int>*>(ctx)->fetch_add(1);
            return RegStatus::Stopped;
        };
        CounterWait ticks, kicks;
        CHECK(!ctrl.start_watcher(reg, &calls, tick, &ticks));
        CHECK(ctrl.stopped());
        CHECK(!ctrl.needs_watcher_start());
        CHECK(!ctrl.start_watcher(reg, &calls, tick, &ticks));
        CHECK(!ctrl.dispatch_kick(reg, &calls, kick, &kicks));
        CHECK_EQ(calls.load(), 1);
        CHECK_EQ(ticks.get(), 0);
        CHECK_EQ(kicks.get(), 0);
    }

    // Direct dispatch_kick before any start_watcher also respects Stopped.
    {
        reload::WorkerController ctrl(std::chrono::milliseconds(1));
        std::atomic<int> calls{0};
        auto reg = [](void* ctx) -> RegStatus {
            static_cast<std::atomic<int>*>(ctx)->fetch_add(1);
            return RegStatus::Stopped;
        };
        CounterWait kicks;
        CHECK(!ctrl.dispatch_kick(reg, &calls, kick, &kicks));
        CHECK(ctrl.stopped());
        CHECK(!ctrl.dispatch_kick(reg, &calls, kick, &kicks));
        CHECK_EQ(calls.load(), 1);
        CHECK_EQ(kicks.get(), 0);
    }
}

TEST(worker_concurrent_stop_during_registration_rejects_spawn_and_waits) {
    reload::WorkerController ctrl(std::chrono::milliseconds(1));
    struct Ctx {
        Gate entered;
        Gate release;
        CounterWait ticks;
    } ctx;

    auto reg = [](void* p) -> RegStatus {
        auto* c = static_cast<Ctx*>(p);
        c->entered.release();
        c->release.wait();
        return RegStatus::Ok;
    };
    auto tick = [](void* p, int) {
        static_cast<Ctx*>(p)->ticks.inc();
    };

    std::atomic<bool> start_result{true};
    std::thread starter([&] {
        start_result.store(ctrl.start_watcher(reg, &ctx, tick, &ctx));
    });
    ctx.entered.wait();

    std::atomic<bool> stop_done{false};
    std::thread stopper([&] {
        ctrl.stop();
        stop_done.store(true);
    });

    // Wait until stop() has marked stopped_ while registration is still blocked outside mu_.
    while (!ctrl.stopped()) std::this_thread::yield();
    CHECK(!stop_done.load());

    ctx.release.release();
    starter.join();
    stopper.join();

    CHECK(!start_result.load());
    CHECK(stop_done.load());
    CHECK(ctrl.stopped());
    CHECK_EQ(ctx.ticks.get(), 0);
}

TEST(worker_concurrent_kick_ownership_coalesces_reaps_and_joins_on_stop) {
    reload::WorkerController ctrl(std::chrono::milliseconds(5));

    struct KickCtx {
        reload::WorkerController* ctrl = nullptr;
        Gate enter1;
        Gate release1;
        Gate enter3;
        Gate release3;
        CounterWait completed;
        std::atomic<int> in_flight{0};
        std::atomic<int> max_in_flight{0};
        std::atomic<int> calls{0};
        std::atomic<bool> saw_stopped_on_third{false};
    } kctx;
    kctx.ctrl = &ctrl;

    auto kick = [](void* p) {
        auto* c = static_cast<KickCtx*>(p);
        const int cur = c->in_flight.fetch_add(1) + 1;
        int prev = c->max_in_flight.load();
        while (cur > prev && !c->max_in_flight.compare_exchange_weak(prev, cur)) {}
        const int id = c->calls.fetch_add(1) + 1;
        if (id == 1) {
            c->enter1.release();
            c->release1.wait();
        } else if (id == 3) {
            c->enter3.release();
            c->release3.wait();
            c->saw_stopped_on_third.store(c->ctrl->stopped());
        }
        c->in_flight.fetch_sub(1);
        c->completed.inc();
    };

    // Pass 1 starts the kick worker; 4 concurrent callers coalesce into one follow-up pass.
    CHECK(ctrl.dispatch_kick(nullptr, nullptr, kick, &kctx));
    kctx.enter1.wait();

    std::vector<std::thread> callers;
    std::atomic<int> accepted{0};
    for (int i = 0; i < 4; ++i) {
        callers.emplace_back([&] {
            if (ctrl.dispatch_kick(nullptr, nullptr, kick, &kctx)) accepted.fetch_add(1);
        });
    }
    for (auto& t : callers) t.join();
    CHECK_EQ(accepted.load(), 4);

    kctx.release1.release();
    kctx.completed.wait_at_least(2);
    CHECK_EQ(kctx.max_in_flight.load(), 1);
    CHECK_EQ(kctx.calls.load(), 2);

    // Wait until the first kick worker exits to idle so pass 3 deterministically reaps the
    // finished kick thread outside the controller lock before launching a fresh one.
    while (ctrl.kick_active()) std::this_thread::yield();
    CHECK(ctrl.dispatch_kick(nullptr, nullptr, kick, &kctx));
    kctx.enter3.wait();

    // Two concurrent stop() calls must both wait for kick #3 to finish (no detach).
    std::atomic<int> stoppers_done{0};
    std::thread stop_a([&] { ctrl.stop(); stoppers_done.fetch_add(1); });
    std::thread stop_b([&] { ctrl.stop(); stoppers_done.fetch_add(1); });

    while (!ctrl.stopped()) std::this_thread::yield();
    CHECK(!ctrl.dispatch_kick(nullptr, nullptr, kick, &kctx));  // rejected after stop
    CHECK_EQ(stoppers_done.load(), 0);

    kctx.release3.release();
    stop_a.join();
    stop_b.join();

    CHECK_EQ(stoppers_done.load(), 2);
    CHECK_EQ(kctx.completed.get(), 3);
    CHECK_EQ(kctx.max_in_flight.load(), 1);
    CHECK(kctx.saw_stopped_on_third.load());
}

TEST(worker_kick_respects_stream_lifetime_and_shutdown_without_inversion) {
    reload::WorkerController ctrl(std::chrono::milliseconds(5));
    struct Env {
        reload::WorkerController* ctrl = nullptr;
        std::mutex mu;
        std::condition_variable idle;
        std::map<int, FakeStream> live{{10, {1, {}}}, {20, {2, {}}}, {30, {3, {}}}};
        Gate pinned10;
        Gate allow_unpin;
        Gate retiring10;
        std::atomic<bool> erased10{false};
        std::atomic<bool> erased20{false};
        std::atomic<int> queried10{0};
        std::atomic<int> queried20{0};
        std::atomic<int> queried30{0};
    } env;
    env.ctrl = &ctrl;

    auto kick = [](void* p) {
        auto* e = static_cast<Env*>(p);
        std::vector<std::pair<int, uint64_t>> snap;
        {
            std::lock_guard<std::mutex> lk(e->mu);
            for (const auto& kv : e->live) snap.push_back({kv.first, kv.second.seq});
        }
        for (const auto& sv : snap) {
            if (e->ctrl->stopped()) return;
            const reload::KickUse use(true, e->mu, e->idle, e->live, sv.first, sv.second);
            if (!use) continue;
            if (sv.first == 10) {
                e->queried10.fetch_add(1);
                e->pinned10.release();
                e->allow_unpin.wait();
            } else if (sv.first == 20) {
                e->queried20.fetch_add(1);
            } else if (sv.first == 30) {
                e->queried30.fetch_add(1);
            }
        }
    };

    CHECK(ctrl.dispatch_kick(nullptr, nullptr, kick, &env));
    env.pinned10.wait();

    // Concurrently retire stream 20 (immediate) and stream 10 (must wait for KickUse).
    std::thread destroyer([&] {
        {
            std::unique_lock<std::mutex> lk(env.mu);
            auto it20 = env.live.find(20);
            if (it20 != env.live.end()) {
                if (it20->second.users.count) it20->second.users.drain(lk, env.idle);
                env.live.erase(it20);
            }
            env.erased20.store(true);
        }
        {
            std::unique_lock<std::mutex> lk(env.mu);
            auto it10 = env.live.find(10);
            if (it10 != env.live.end()) {
                env.retiring10.release();
                if (it10->second.users.count) it10->second.users.drain(lk, env.idle);
                env.live.erase(it10);
            }
            env.erased10.store(true);
        }
    });
    env.retiring10.wait();

    // Trigger shutdown while kick holds stream 10 and destroyer is waiting in drain().
    std::thread stopper([&] { ctrl.stop(); });
    while (!ctrl.stopped()) std::this_thread::yield();

    // Stream 10 must remain live until KickUse finishes; stream 20 is already gone.
    CHECK(env.erased20.load());
    CHECK(!env.erased10.load());

    env.allow_unpin.release();
    destroyer.join();
    stopper.join();

    CHECK(env.erased10.load());
    CHECK_EQ(env.queried10.load(), 1);
    CHECK_EQ(env.queried20.load(), 0);  // skipped (already erased)
    CHECK_EQ(env.queried30.load(), 0);  // skipped (stopped before reaching stream 30)
    CHECK(!env.live.count(10));
    CHECK(!env.live.count(20));
    CHECK(env.live.count(30) == (size_t)1 && env.live.at(30).users.count == (size_t)0);
}

TEST(worker_repeated_start_kick_stop_cycles_stay_clean) {
    for (int iter = 0; iter < 25; ++iter) {
        reload::WorkerController ctrl(std::chrono::milliseconds(1));
        struct Cycle {
            reload::WorkerController* ctrl = nullptr;
            CounterWait ticks;
            CounterWait kicks;
        } cyc;
        cyc.ctrl = &ctrl;

        auto kick = [](void* p) {
            static_cast<Cycle*>(p)->kicks.inc();
        };
        auto tick = [](void* p, int t) {
            auto* c = static_cast<Cycle*>(p);
            c->ticks.inc();
            if (t == 1) {
                (void)c->ctrl->dispatch_kick(nullptr, nullptr, [](void* kp) {
                    static_cast<Cycle*>(kp)->kicks.inc();
                }, c);
            }
        };

        CHECK(ctrl.start_watcher(nullptr, nullptr, tick, &cyc));
        std::thread external_kicker([&] {
            (void)ctrl.dispatch_kick(nullptr, nullptr, kick, &cyc);
        });
        cyc.ticks.wait_at_least(1);
        ctrl.stop();
        external_kicker.join();

        CHECK(ctrl.stopped());
        CHECK(!ctrl.start_watcher(nullptr, nullptr, tick, &cyc));
        CHECK(!ctrl.dispatch_kick(nullptr, nullptr, kick, &cyc));
    }
}

TEST(process_node_packet_windows_are_independent) {
    using namespace brl::brt;
    PacketHistory idle, busy;
    CHECK(idle.delta().status == PacketHistory::unknown);
    for (uint32_t i = 0; i <= 15; ++i) {
        PacketSample s{};
        s.ms = i * 1000;
        s.valid = true;
        idle.push(s);
        s.queue[1] = 2 * i;
        s.queue[7] = i;
        s.dma[3] = 4 * i;
        busy.push(s);
    }
    CHECK(idle.delta().status == PacketHistory::measured);
    CHECK(idle.delta().queue == 0 && idle.delta().dma == 0);
    CHECK(busy.delta().span_ms == 11000);
    CHECK(busy.delta().queue == 33 && busy.delta().dma == 44);
    CHECK(busy.delta(true).queue == 3 && busy.delta(true).dma == 4);
}

TEST(process_node_packet_gaps_and_counter_reset_are_unknown) {
    using namespace brl::brt;
    PacketHistory h;
    PacketSample s{};
    s.valid = true;
    s.queue[0] = 100;
    h.push(s);
    CHECK(h.delta().status == PacketHistory::baseline);
    s.ms = 1000;
    s.queue[0] = 0;
    s.queue[1] = 500; // increasing aggregate masks a reset in one packet type
    h.push(s);
    CHECK(h.delta().status == PacketHistory::reset);
    s.ms = 2000;
    h.push(s);
    CHECK(h.delta().status == PacketHistory::measured && h.delta().queue == 0);
    h.push({});
    CHECK(h.delta().status == PacketHistory::unknown);
    h.push(s);
    CHECK(h.delta().status == PacketHistory::baseline);
    h.push(s);
    CHECK(h.delta().status == PacketHistory::reset);
}

RAD_TEST_MAIN()
