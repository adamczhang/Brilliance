/* Brilliance: the process's pinned-memory limit (win/device/pin_ledger.h, choose_pin_limit), which
 * the native HIP backend takes from DXGI's shared-memory budget and BRILLIANCE_PIN_LIMIT_GIB. Here
 * the budget is handed in, so no card is needed:
 *   - unset, the limit is the budget / devices - the margin;
 *   - the variable at or below that is used as given;
 *   - above it, the limit stays at the budget's figure and the choice says it was clamped
 *     (2026-11-19, the multicard robustness run F3: 100 on a 47.83 GiB limit stalled a pin);
 *   - a value that is not a whole number of GiB above 0 is ignored and reported;
 *   - with no budget known, the variable is used as given. */
#include "rad_test.h"

#include "pin_ledger.h"
#include "pin_snapshot.h"
#include "place/host_admit.h"
#include "place/ngram_auto.h"

#include <algorithm>
#include <cstdint>
#include <string>

namespace {

constexpr int64_t kGiB = (int64_t)1 << 30;
constexpr int64_t kMargin = 2 * kGiB;
/* The F3 machine: 99.67 GiB of shared budget, two cards, a 47.83 GiB limit. */
constexpr int64_t kBudget = (int64_t)(99.67 * (double)kGiB);
constexpr int64_t kLimit = kBudget / 2 - kMargin;

}  /* namespace */

TEST(unset_leaves_the_budget_over_the_devices_less_the_margin) {
    for (const char* e : { (const char*)nullptr, "" }) {
        const rad::PinLimitChoice c = rad::choose_pin_limit(kBudget, 2, kMargin, e);
        CHECK_EQ(c.computed, kLimit);
        CHECK_EQ(c.limit, kLimit);
        CHECK_EQ(c.requested, (int64_t)0);
        CHECK(!c.from_env);
        CHECK(!c.clamped);
        CHECK(!c.invalid);
    }
    /* Three devices visible (two cards and the integrated GPU) divide it by three. */
    CHECK_EQ(rad::choose_pin_limit(kBudget, 3, kMargin, nullptr).limit, kBudget / 3 - kMargin);
}

TEST(an_override_above_the_budget_is_clamped_to_it) {
    const rad::PinLimitChoice c = rad::choose_pin_limit(kBudget, 2, kMargin, "100");
    CHECK_EQ(c.limit, kLimit);
    CHECK_EQ(c.computed, kLimit);
    CHECK_EQ(c.requested, 100 * kGiB);
    CHECK(c.clamped);
    CHECK(!c.from_env);
    CHECK(!c.invalid);
    /* One GiB over is still over; a value too large to hold in bytes is clamped, not wrapped. */
    CHECK(rad::choose_pin_limit(64 * kGiB, 1, kMargin, "63").clamped);
    const rad::PinLimitChoice big = rad::choose_pin_limit(kBudget, 2, kMargin, "99999999999999999999");
    CHECK(big.clamped);
    CHECK_EQ(big.limit, kLimit);
    CHECK(big.requested > 0);
}

TEST(an_override_at_or_below_the_budget_is_kept) {
    const rad::PinLimitChoice c = rad::choose_pin_limit(kBudget, 2, kMargin, "8");
    CHECK_EQ(c.limit, 8 * kGiB);
    CHECK_EQ(c.requested, 8 * kGiB);
    CHECK(c.from_env);
    CHECK(!c.clamped);
    CHECK(!c.invalid);
    /* Exactly the budget's figure is kept, not clamped. */
    const rad::PinLimitChoice eq = rad::choose_pin_limit(64 * kGiB, 1, kMargin, "62");
    CHECK_EQ(eq.limit, 62 * kGiB);
    CHECK(eq.from_env);
    CHECK(!eq.clamped);
    /* Spaces around the number are allowed. */
    CHECK_EQ(rad::choose_pin_limit(kBudget, 2, kMargin, " 8 ").limit, 8 * kGiB);
}

TEST(an_invalid_override_is_ignored_and_reported) {
    for (const char* e : { "0", "-5", "abc", "8GiB", "1.5", " " }) {
        const rad::PinLimitChoice c = rad::choose_pin_limit(kBudget, 2, kMargin, e);
        CHECK(c.invalid);
        CHECK_EQ(c.limit, kLimit);
        CHECK(!c.from_env);
        CHECK(!c.clamped);
    }
}

TEST(with_no_budget_known_the_override_is_used_as_given) {
    const rad::PinLimitChoice none = rad::choose_pin_limit(-1, 2, kMargin, nullptr);
    CHECK_EQ(none.computed, (int64_t)-1);
    CHECK_EQ(none.limit, (int64_t)-1);
    const rad::PinLimitChoice c = rad::choose_pin_limit(-1, 0, kMargin, "100");
    CHECK_EQ(c.limit, 100 * kGiB);
    CHECK(c.from_env);
    CHECK(!c.clamped);
    /* A budget smaller than the margin leaves nothing, and any override is above that. */
    const rad::PinLimitChoice tiny = rad::choose_pin_limit(kGiB, 1, kMargin, "1");
    CHECK_EQ(tiny.computed, (int64_t)0);
    CHECK_EQ(tiny.limit, (int64_t)0);
    CHECK(tiny.clamped);
}

TEST(a_pin_larger_than_the_ram_available_now_is_refused) {
    /* 2026-11-22: the 47.68 GiB n-gram copy was pinned under a 97.67 GiB limit while the RAM log
     * read 12.40 GiB available; the next GPU call hung. The check after the limit refuses it. */
    const int64_t table = (int64_t)(47.68 * (double)kGiB);
    using namespace rad::hb;
    Snapshot machine;
    machine.visible = 1;
    machine.shared_budget = Bytes::known(kBudget);
    machine.ram_avail = Bytes::known(kBudget);
    machine.commit_avail = machine.job_object = Bytes::unbounded();
    Charges claim;
    claim.pins_new = table;
    REQUIRE(admit(machine, claim).ok);
    rad::PinLedger ledger{0, 0, kMargin};
    int64_t job = 0;
    auto attempt = [&](int64_t amount, int64_t available) {
        machine.ram_avail = reading(available);
        return ledger.reserve_engine(machine, amount, [&] { job += amount; return true; });
    };
    CHECK(attempt(table, 12 * kGiB).why == Reason::PhysicalNow);
    CHECK(attempt(table, -1).why == Reason::UnknownRam);
    CHECK(attempt(9 * kGiB + 1, 10 * kGiB).why == Reason::PhysicalNow);
    CHECK_EQ(ledger.engine, int64_t{0});
    CHECK_EQ(job, int64_t{0});
    CHECK(attempt(9 * kGiB, 10 * kGiB).ok);
    CHECK_EQ(ledger.engine, job);
    CHECK(attempt(table, kBudget).ok);
    CHECK_EQ(ledger.engine, job);
    CHECK_EQ(rad::kPinPhysReserve, kGiB);
}

TEST(a_refused_job_rolls_back_the_process_and_preserves_library_charges) {
    using namespace rad::hb;
    Snapshot machine;
    machine.visible = 1;
    machine.shared_budget = Bytes::known(4 * kGiB);
    machine.ram_avail = Bytes::known(16 * kGiB);
    rad::PinLedger ledger{0, 0, kMargin};
    REQUIRE(ledger.reserve_lib(kMargin, 2 * kGiB));
    CHECK_EQ(ledger.charged(), int64_t{0});
    REQUIRE(ledger.reserve_lib(kGiB, 2 * kGiB));
    int64_t job = kGiB;
    auto reserve = [&](int64_t amount) {
        return ledger.reserve_engine(machine, amount, [&] {
            CHECK_EQ(ledger.engine, amount);
            if (job + amount > kGiB) return false;
            job += amount;
            return true;
        });
    };
    CHECK(reserve(kGiB + 1).why == Reason::ProcPinCap);
    CHECK(reserve(kGiB).why == Reason::JobPinLimit);
    CHECK_EQ(job, kGiB);
    CHECK_EQ(ledger.engine, int64_t{0});
    CHECK_EQ(ledger.lib, 3 * kGiB);
    CHECK_EQ(ledger.charged(), kGiB);
    CHECK(!ledger.reserve_lib(kGiB + 1, 2 * kGiB));
    ledger.release_lib(3 * kGiB);
    CHECK_EQ(ledger.charged(), int64_t{0});
}

/* The architecture review's zero-cap chain (2026-12-13), end to end on fake figures, nothing
 * pinned: a budget that leaves nothing above the margin gives a limit of 0; the ledger refuses a
 * positive pin at 0; and every reader of that limit -- the planner's cap (hb::planning_cap), the pinned-copy test (pin_cap_short) and the host admission -- refuses
 * the plan first, by name, instead of reading 0 as "no limit". -1 stays "no limit" all the way. */
TEST(a_zero_limit_is_no_room_from_the_ledger_to_the_admission) {
    /* 3 GiB of budget over two cards: 1.5 GiB each, under the 2 GiB margin. */
    const rad::PinLimitChoice c = rad::choose_pin_limit(3 * kGiB, 2, kMargin, nullptr);
    CHECK_EQ(c.computed, (int64_t)0);
    CHECK_EQ(c.limit, (int64_t)0);
    CHECK(!c.invalid);

    /* The allocator: nothing positive fits at 0; a zero-byte reservation is not a pin. */
    rad::PinLedger L{ 0, 0, kMargin };
    rad::hb::Snapshot machine;
    machine.visible = 2;
    machine.shared_budget = rad::hb::Bytes::known(3 * kGiB);
    machine.ram_avail = rad::hb::Bytes::known(100 * kGiB);
    const auto accept = [] { return true; };
    CHECK(!L.reserve_engine(machine, 1, accept).ok);
    CHECK(!L.reserve_engine(machine, 64 << 20, accept).ok);
    CHECK(L.reserve_engine(machine, 0, accept).ok);
    CHECK_EQ(L.charged(), (int64_t)0);

    /* The planner's cap: 0 stays 0 (before the fix amdgpu_pin_cap returned -1 here). */
    const int64_t cap = rad::hb::to_legacy_cap(rad::hb::planning_cap(machine).bytes);
    CHECK_EQ(cap, (int64_t)0);
    CHECK(rad::pin_cap_short(cap, 0, 0, 1));

    /* The host admission refuses a plan with pinned pools, naming the reason, before allocation. */
    rad::HostAdmitIn in;
    in.avail = 100 * kGiB;
    in.commit_avail = 200 * kGiB;
    in.pin_cap = cap;
    in.pins = 4 * kGiB;
    const rad::HostAdmitOut o = rad::host_admit(in);
    CHECK(!o.ok);
    CHECK(o.why.find("may pin no host memory") != std::string::npos);
    /* A plan with nothing to pin is not refused for it. */
    in.pins = 0;
    in.pinned_now = 256 << 20;
    CHECK(rad::host_admit(in).ok);

    /* -1 is still "no limit" at every step. */
    machine.shared_budget = rad::hb::Bytes::unbounded();
    CHECK_EQ(rad::hb::to_legacy_cap(rad::hb::planning_cap(machine).bytes), int64_t{-1});
    CHECK(!rad::pin_cap_short(-1, 0, 0, 100 * kGiB));
    in.pin_cap = -1;
    in.pins = 40 * kGiB;
    CHECK(rad::host_admit(in).ok);
    rad::PinLedger U{ 0, 0, kMargin };
    machine.shared_budget = rad::hb::Bytes::unknown();
    const auto allowed = U.reserve_engine(machine, 40 * kGiB, accept);
    CHECK(allowed.ok && !allowed.text.empty());
}

TEST(a_limit_under_the_staging_gib_leaves_the_planner_no_room) {
    /* A limit of half a GiB: the load's staging windows take the GiB it keeps, so the planner gets
     * 0 (it used to get 1 byte), and a positive limit is that limit less the GiB. */
    const auto planned = [](int64_t limit) {
        rad::hb::Snapshot machine;
        machine.visible = 1;
        machine.shared_budget = rad::hb::Bytes::known(limit + kMargin);
        return rad::hb::to_legacy_cap(rad::hb::planning_cap(machine).bytes);
    };
    CHECK_EQ(planned(kGiB / 2), (int64_t)0);
    CHECK_EQ(planned(kGiB), (int64_t)0);
    CHECK_EQ(planned(kLimit), kLimit - kGiB);
    /* The admission and the ledger agree at the edge: exactly the cap passes, a byte more fails. */
    rad::HostAdmitIn in;
    in.avail = 200 * kGiB;
    in.commit_avail = 200 * kGiB;
    in.pin_cap = planned(kLimit);
    in.pins = in.pin_cap;
    CHECK(rad::host_admit(in).ok);
    in.pins += 1;
    CHECK(!rad::host_admit(in).ok);
}

TEST(the_runtime_limit_and_its_fallback_come_from_one_function) {
    /* process_pin_limit is what hipnative.cpp and the PPC advisor both call. A stated budget is
     * used as is; none stated falls back to WDDM's rule from RAM; the variable lowers either. */
    CHECK_EQ(rad::process_pin_limit(kBudget, 0, 2, nullptr).limit, kLimit);
    const int64_t ram = (int64_t)(125.52 * (double)kGiB);
    int64_t used = 0;
    const rad::PinLimitChoice f = rad::process_pin_limit(-1, ram, 4, nullptr, &used);
    CHECK_EQ(used, rad::wddm_shared_budget(ram));
    CHECK_EQ(used, std::min(ram / 5 * 4, std::max(ram - 16 * kGiB, ram / 2)));
    CHECK_EQ(f.limit, used / 4 - kMargin);
    CHECK_EQ(rad::process_pin_limit(kBudget, ram, 2, "8").limit, 8 * kGiB);
    CHECK_EQ(rad::process_pin_limit(-1, -1, 2, nullptr).limit, (int64_t)-1);
    CHECK_EQ(rad::process_pin_limit(0, -1, 2, nullptr).limit, (int64_t)-1);
    /* A 7 GiB budget (a small-RAM PC) over four visible devices: no room, as the allocator sees it. */
    CHECK_EQ(rad::process_pin_limit(7 * kGiB, 0, 4, nullptr).limit, (int64_t)0);
    CHECK_EQ(rad::kPinMarginBytes, kMargin);
}

/* Review finding 9 (2026-12-19): what the device layer's free does to the pin account. A view whose
 * unregister or unmap failed may still hold its locked pages, so it stays charged; a hipHostFree
 * that failed may still hold its pin too, so it stays charged as well and a retry releases it once.
 * A checked release reads Released only when the release was confirmed, for a view as for a pin. */
TEST(a_failed_release_keeps_its_pin_charge) {
    using rad::PinFree;
    using rad::PinOutcome;
    using rad::pin_free_end;
    for (PinOutcome before : {PinOutcome::Unknown, PinOutcome::Refused, PinOutcome::Released}) {
        /* Unchecked frees: the outcome word is left alone. */
        CHECK(pin_free_end(PinFree::HostFreed, before).uncharge);
        CHECK(pin_free_end(PinFree::ViewReleased, before).uncharge);
        CHECK(!pin_free_end(PinFree::ViewFailed, before).uncharge);
        /* An unchecked hipHostFree that failed keeps its charge too, checked or not. */
        CHECK(!pin_free_end(PinFree::HostFreeFailed, before).uncharge);
        for (PinFree how : {PinFree::HostFreed, PinFree::HostFreeFailed, PinFree::ViewReleased,
                            PinFree::ViewFailed})
            CHECK(pin_free_end(how, before).outcome == before);
    }
    const PinOutcome checking = PinOutcome::CheckingRelease;
    CHECK(pin_free_end(PinFree::HostFreed, checking).uncharge);
    CHECK(pin_free_end(PinFree::HostFreed, checking).outcome == PinOutcome::Released);
    /* The checked release of a mapped view is confirmed like a pin's (it was left at Checking). */
    CHECK(pin_free_end(PinFree::ViewReleased, checking).uncharge);
    CHECK(pin_free_end(PinFree::ViewReleased, checking).outcome == PinOutcome::Released);
    CHECK(!pin_free_end(PinFree::ViewFailed, checking).uncharge);
    CHECK(pin_free_end(PinFree::ViewFailed, checking).outcome == checking);
    CHECK(!pin_free_end(PinFree::HostFreeFailed, checking).uncharge);
    CHECK(pin_free_end(PinFree::HostFreeFailed, checking).outcome == checking);
}

/* Finding #1/#2 (2026-12-24): a registered view releases through unregister then unmap. A failure
 * keeps the caller's state, so a retry never unregisters twice; after an unregister that succeeded
 * and an unmap that failed, a retry starts at the unmap step with registered=false. */
TEST(a_view_release_retries_without_unregistering_twice) {
    struct FakeApi {
        int unregisters = 0, unmaps = 0, closes = 0, marks = 0;
        bool unregister_ok = true, unmap_ok = true;
        bool unregister(void*) { ++unregisters; return unregister_ok; }
        void unregistered(void*) { ++marks; }
        bool unmap(void*) { ++unmaps; return unmap_ok; }
        void close_section(void*) { ++closes; }
    };

    {
        FakeApi api;
        rad::ViewReleaser<FakeApi> rel(api, true);
        CHECK(rel.release(nullptr) == rad::ViewFree::Released);
        CHECK_EQ(api.unregisters, 1);
        CHECK_EQ(api.marks, 1);
        CHECK_EQ(api.unmaps, 1);
        CHECK_EQ(api.closes, 1);
    }
    {
        /* Unregister failure: nothing after it runs, and the caller still owns a registered view. */
        FakeApi api;
        api.unregister_ok = false;
        rad::ViewReleaser<FakeApi> rel(api, true);
        CHECK(rel.release(nullptr) == rad::ViewFree::Failed);
        CHECK_EQ(api.unregisters, 1);
        CHECK_EQ(api.marks, 0);
        CHECK_EQ(api.unmaps, 0);
        CHECK_EQ(api.closes, 0);
    }
    {
        /* Unmap failure after a successful unregister: the retry must not unregister again. */
        FakeApi api;
        api.unmap_ok = false;
        rad::ViewReleaser<FakeApi> first(api, true);
        CHECK(first.release(nullptr) == rad::ViewFree::Failed);
        CHECK_EQ(api.unregisters, 1);
        CHECK_EQ(api.marks, 1);
        CHECK_EQ(api.unmaps, 1);
        CHECK_EQ(api.closes, 0);

        api.unmap_ok = true;
        rad::ViewReleaser<FakeApi> retry(api, false);
        CHECK(retry.release(nullptr) == rad::ViewFree::Released);
        CHECK_EQ(api.unregisters, 1);
        CHECK_EQ(api.marks, 1);
        CHECK_EQ(api.unmaps, 2);
        CHECK_EQ(api.closes, 1);
    }
    {
        /* An unregistered view goes straight to unmapping. */
        FakeApi api;
        rad::ViewReleaser<FakeApi> rel(api, false);
        CHECK(rel.release(nullptr) == rad::ViewFree::Released);
        CHECK_EQ(api.unregisters, 0);
        CHECK_EQ(api.marks, 0);
        CHECK_EQ(api.unmaps, 1);
        CHECK_EQ(api.closes, 1);
    }
}

RAD_TEST_MAIN()
