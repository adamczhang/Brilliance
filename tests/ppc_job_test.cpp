/* ppc_job_test.cpp -- PPC-1's job rules (core/ppc/job.h), stage ppc4-procs: the opt-in, the job
 * pin limit (the lower of the YAML key and the variable, never above the default), the host-RAM
 * floor (raise only), and the PINS admission: a rank's own cap, the job limit, ONE floor over every
 * rank's combined host peak, and a refusal that names the largest pool a rank that fits. Pure
 * arithmetic; no device, no Win32. */
#include "rad_test.h"
#include "ppc/job.h"
#include "device/pin_cap.h"

#include <string>
#include <vector>

using namespace rad::ppc;

namespace {
constexpr int64_t G = kGiB;

RankPlan plan(int64_t pool, int64_t other, int64_t misc, int64_t cap) {
    RankPlan r;
    r.pool = pool;
    r.pinned_other = other;
    r.misc = misc;
    r.proc_cap = cap;
    return r;
}
}  /* namespace */

TEST(job_names_and_ids) {
    CHECK_EQ(object_name("j12-34", "ctl"), std::string("Local\\Brilliance-j12-34-ctl"));
    CHECK(valid_job_id("j12-34"));
    CHECK(valid_job_id("a.b_c-9"));
    CHECK(!valid_job_id(""));
    CHECK(!valid_job_id("has space"));
    CHECK(!valid_job_id("slash/no"));
    CHECK(!valid_job_id(std::string(65, 'a')));
    CHECK(valid_job_id(std::string(64, 'a')));
    const std::string id = make_job_id(4242, 123456789012ull);
    CHECK(valid_job_id(id));
    CHECK(has(id, "4242"));
}

TEST(ppc_is_opt_in_by_yaml_or_variable) {
    std::string said, bad;
    CHECK(!ppc_wanted(false, nullptr, &said));
    CHECK_EQ(said, std::string("default"));
    CHECK(ppc_wanted(true, nullptr, &said));
    CHECK_EQ(said, std::string("process-per-card"));
    CHECK(ppc_wanted(false, "1", &said));
    CHECK_EQ(said, std::string("BRILLIANCE_PPC"));
    CHECK(ppc_wanted(false, "ON", &said));
    CHECK(!ppc_wanted(true, "0", &said));
    CHECK(!ppc_wanted(true, "off", &said));
    CHECK(ppc_wanted(true, "maybe", &said, &bad));
    CHECK(has(bad, "BRILLIANCE_PPC=maybe"));
    CHECK(!ppc_wanted(false, "", &said));
}

#if defined(_WIN32)
TEST(ppc_windows_commit_includes_loader_and_device_pools_once) {
    std::string detail;
    std::vector<LoadCommit> ranks(4, LoadCommit{-1, 30 * G, 3 * G, 29 * G});
    ranks[0].available = 248 * G;
    CHECK(load_commit_fits(ranks, detail));
    --ranks[0].available;
    CHECK(!load_commit_fits(ranks, detail));
    CHECK(detail.find("248.00 GiB") != std::string::npos);
    for (auto& rank : ranks) rank.cards = 0; // virtual-memory pools
    ranks[0].available = 132 * G - 1;
    CHECK(!load_commit_fits(ranks, detail));
    ++ranks[0].available;
    CHECK(load_commit_fits(ranks, detail));
    ranks[0].table = 8 * G; // shared table posted once, unlike private stores
    for (auto& rank : ranks) rank.store = G;
    ranks[0].available = 144 * G - 1;
    CHECK(!load_commit_fits(ranks, detail));
    ++ranks[0].available;
    CHECK(load_commit_fits(ranks, detail));
    ranks[0].available = -1;
    CHECK(!load_commit_fits(ranks, detail));
    ranks[1].pools = INT64_MAX;
    CHECK(!load_commit_fits(ranks, detail));
    CHECK(!load_commit_fits({}, detail));
    CHECK(system_commit_available() >= 0);
}
#endif

TEST(one_process_cap_is_budget_over_cards_less_two) {
    CHECK_EQ(one_process_cap(100 * G, 1), 98 * G);
    CHECK_EQ(one_process_cap(100 * G, 4), 23 * G);
    CHECK_EQ(one_process_cap(3 * G, 2), (int64_t)0);
    CHECK_EQ(one_process_cap(-1, 2), (int64_t)-1);
}

/* The architecture review's zero-cap finding (2026-12-13): the advisor's and supervisor's caps are
 * the runtime's own arithmetic (core/device/pin_cap.h, what hipnative.cpp enforces), at every
 * budget and card count, including the budgets that leave 0 (no room) and the unknown one (-1). */
TEST(one_process_cap_is_the_runtimes_arithmetic) {
    for (int64_t budget : { (int64_t)-1, (int64_t)0, G, 3 * G, 4 * G, 7 * G, 16 * G, (int64_t)(99.67 * (double)G), 153 * G })
        for (int k = 1; k <= 8; ++k) {
            CHECK_EQ(one_process_cap(budget, k), rad::choose_pin_limit(budget, k, rad::kPinMarginBytes, nullptr).limit);
            CHECK_EQ(one_process_cap(budget, k), rad::process_pin_limit(budget, 0, k, nullptr).limit);
        }
    CHECK_EQ(kPinMargin, rad::kPinMarginBytes);
    /* An unknown budget is unknown (-1), as at run time, not 0. */
    CHECK_EQ(one_process_cap(0, 2), (int64_t)-1);
    /* With no adapter stating a budget, the runtime uses WDDM's rule; the advisor's call does too. */
    const int64_t ram = 125 * G;
    CHECK_EQ(rad::process_pin_limit(-1, ram, 1, nullptr).limit, one_process_cap(rad::wddm_shared_budget(ram), 1));
    /* BRILLIANCE_PIN_LIMIT_GIB lowers a rank's cap in the advisor exactly as in the rank. */
    CHECK_EQ(rad::process_pin_limit(100 * G, 0, 1, "20").limit, 20 * G);
    CHECK_EQ(rad::process_pin_limit(100 * G, 0, 1, "200").limit, 98 * G);
}

/* A rank cap or a job limit of 0 is no room: refused by name before any pool is pinned (it used
 * to read as "none" here while the pin path refused every pin). -1 stays "none". */
TEST(admission_reads_a_zero_cap_or_limit_as_no_room) {
    JobAdmitIn in;
    in.ranks.push_back(plan(1 * G, 0, kLeaderMisc, 0));
    in.ranks.push_back(plan(1 * G, 0, kFollowerMisc, 0));
    in.avail = 400 * G;
    JobAdmitOut o = admit_job(in);
    CHECK(!o.ok);
    CHECK_EQ(o.what, std::string("proc-cap"));
    CHECK_EQ(o.rank, 0);
    CHECK_EQ(o.max_pool, (int64_t)0);
    CHECK(has(o.why, "0.00 GiB its process may pin"));
    CHECK(has(o.why, "no pool fits"));

    in.ranks[0].proc_cap = in.ranks[1].proc_cap = -1;
    in.limit = 0;
    o = admit_job(in);
    CHECK(!o.ok);
    CHECK_EQ(o.what, std::string("job-limit"));
    CHECK_EQ(o.max_pool, (int64_t)0);
    CHECK(has(o.why, "0.00 GiB job limit"));

    in.limit = -1;
    o = admit_job(in);
    CHECK(o.ok);
    /* A zero pool on a zero cap pins nothing and passes. */
    in.ranks[0].proc_cap = in.ranks[1].proc_cap = 0;
    in.ranks[0].pool = in.ranks[1].pool = 0;
    in.limit = 0;
    CHECK(admit_job(in).ok);
}

TEST(a_job_limit_with_no_room_resolves_to_zero_not_none) {
    PinLimitIn in;
    in.sum_caps = 0;          /* every rank's cap is 0 */
    in.avail = 100 * G;
    PinLimit l = resolve_pin_limit(in);
    CHECK_EQ(l.bytes, (int64_t)0);
    CHECK_EQ(l.source, std::string("default"));
    in.sum_caps = 32 * G;
    in.avail = in.floor + 8 * G;
    in.pageable = 8 * G;      /* Available less the floor and the allowances is 0 */
    l = resolve_pin_limit(in);
    CHECK_EQ(l.bytes, (int64_t)0);
    in.sum_caps = -1;
    in.avail = -1;
    l = resolve_pin_limit(in);
    CHECK_EQ(l.bytes, (int64_t)-1);
}

TEST(the_floor_only_rises) {
    std::string said;
    CHECK_EQ(ram_floor(nullptr), kDefaultFloor);
    CHECK_EQ(ram_floor("10", &said), 10 * G);
    CHECK(has(said, "raises"));
    CHECK_EQ(ram_floor("2", &said), kDefaultFloor);
    CHECK(has(said, "only raises"));
    CHECK_EQ(ram_floor("lots", &said), kDefaultFloor);
    CHECK(has(said, "not a number"));
}

TEST(pin_limit_lower_of_yaml_and_variable_wins) {
    PinLimitIn in;
    in.sum_caps = 4 * 97 * G;
    in.avail = 120 * G;
    in.floor = 6 * G;
    in.pageable = 10 * G;
    /* Default: min(388, 120 - 6 - 10 = 104). */
    PinLimit l = resolve_pin_limit(in);
    CHECK_EQ(l.deflt, 104 * G);
    CHECK_EQ(l.bytes, 104 * G);
    CHECK_EQ(l.source, std::string("default"));

    in.yaml_gib = 100;
    l = resolve_pin_limit(in);
    CHECK_EQ(l.bytes, 100 * G);
    CHECK_EQ(l.source, std::string("ppc-pin-limit-gib"));

    in.env = "90";
    l = resolve_pin_limit(in);
    CHECK_EQ(l.bytes, 90 * G);
    CHECK_EQ(l.source, std::string("BRILLIANCE_PPC_PIN_LIMIT_GIB"));

    in.env = "100.5";
    in.yaml_gib = 95;
    l = resolve_pin_limit(in);
    CHECK_EQ(l.bytes, 95 * G);
    CHECK_EQ(l.source, std::string("ppc-pin-limit-gib"));
    CHECK(!l.clamped);
}

TEST(pin_limit_never_raises_past_the_default) {
    PinLimitIn in;
    in.sum_caps = 2 * 46 * G;
    in.avail = 200 * G;
    in.yaml_gib = 100;      /* above the 92 GiB the two ranks may pin between them */
    PinLimit l = resolve_pin_limit(in);
    CHECK(l.clamped);
    CHECK_EQ(l.bytes, 92 * G);
    CHECK_EQ(l.source, std::string("default"));
    CHECK(has(l.warn, "only lowers"));

    in.yaml_gib = -1;
    in.env = "-5";
    l = resolve_pin_limit(in);
    CHECK_EQ(l.bytes, 92 * G);
    CHECK(has(l.warn, "not a positive number"));

    PinLimitIn none;
    none.env = "100";
    l = resolve_pin_limit(none);
    CHECK_EQ(l.deflt, (int64_t)-1);
#if defined(_WIN32)
    CHECK_EQ(l.bytes, (int64_t)-1);
    CHECK(has(l.warn, "unknown-ram"));
    none.avail = 120 * G;
    CHECK(has(resolve_pin_limit(none).warn, "unknown-budget"));
    none.unbounded_caps = true;
    CHECK_EQ(resolve_pin_limit(none).bytes, 100 * G);
#else
    CHECK_EQ(l.bytes, 100 * G);
#endif
}

TEST(admission_passes_a_plan_that_fits) {
    JobAdmitIn in;
    for (int r = 0; r < 4; ++r) in.ranks.push_back(plan(15 * G, 1 * G, r ? kFollowerMisc : kLeaderMisc, 97 * G));
    in.shared = G / 2;
    in.limit = 100 * G;
    in.avail = 120 * G;
    const JobAdmitOut o = admit_job(in);
    CHECK(o.ok);
    CHECK_EQ(o.pins, 64 * G + G / 2);
    CHECK_EQ(o.peak, 64 * G + 14 * G + G / 2);
    CHECK_EQ(o.left, 120 * G - o.peak);
    CHECK(o.why.empty());
}

TEST(admission_refuses_past_the_job_limit_naming_the_largest_pool) {
    JobAdmitIn in;
    for (int r = 0; r < 4; ++r) in.ranks.push_back(plan(25 * G, 1 * G, kFollowerMisc, 97 * G));
    in.limit = 100 * G;
    in.avail = 400 * G;
    const JobAdmitOut o = admit_job(in);
    CHECK(!o.ok);
    CHECK_EQ(o.what, std::string("job-limit"));
    CHECK_EQ(o.pins, 104 * G);
    /* (100 - 4) / 4 = 24 GiB a rank. */
    CHECK_EQ(o.max_pool, 24 * G);
    CHECK(has(o.why, "104.00 GiB"));
    CHECK(has(o.why, "100.00 GiB job limit"));
    CHECK(has(o.why, "24.00 GiB a rank"));
    /* ppcfast-041: a rank's posted pool is not the setting (host-pool-mib is the job's total, and
     * a rank's pool also holds the pinned embedding); the engine names the setting itself. */
    CHECK(!has(o.why, "host-pool-mib"));
}

TEST(admission_holds_one_floor_over_every_ranks_peak) {
    /* Each rank's own peak (10 + 1 + 2 = 13 GiB) fits 60 GiB - 6 alone; four of them (52) do not
     * fit 60 - 6 - their misc... check the sum against ONE floor. */
    JobAdmitIn in;
    for (int r = 0; r < 4; ++r) in.ranks.push_back(plan(10 * G, 1 * G, 2 * G, 97 * G));
    in.ranks[0].ram_store = 4 * G;
    in.avail = 60 * G;
    in.floor = 6 * G;
    JobAdmitOut o = admit_job(in);
    CHECK_EQ(o.peak, 56 * G);
    CHECK(!o.ok);
    CHECK_EQ(o.what, std::string("host-floor"));
    CHECK(has(o.why, "under the 6.00 GiB floor"));
    /* (60 - 6 - (4 x 3 + 4)) / 4 = 9.5 GiB. */
    CHECK_EQ(o.max_pool, 9 * G + G / 2);
    in.ranks[0].ram_store = 0;
    o = admit_job(in);
    CHECK(o.ok);
}

TEST(admission_refuses_a_rank_past_its_own_cap) {
    JobAdmitIn in;
    in.ranks.push_back(plan(20 * G, 1 * G, kLeaderMisc, 97 * G));
    in.ranks.push_back(plan(20 * G, 1 * G, kFollowerMisc, 20 * G));
    in.ranks[1].pinned_now = G / 2;
    in.avail = 400 * G;
    const JobAdmitOut o = admit_job(in);
    CHECK(!o.ok);
    CHECK_EQ(o.what, std::string("proc-cap"));
    CHECK_EQ(o.rank, 1);
    /* 20 - 0.5 - 1 = 18.5 GiB. */
    CHECK_EQ(o.max_pool, 18 * G + G / 2);
}

/* An uneven world can put most of a job's pool on one rank. One process with N cards may pin
 * budget / N - 2 GiB, a rank that sees one card budget - 2 GiB, so a total one process admits fits
 * on a single rank: the split alone never refuses it. */
TEST(a_split_never_refuses_what_one_process_admits) {
    for (int64_t budget : { 16 * G, 64 * G, (int64_t)(99.67 * (double)G), 153 * G })
        for (int n = 2; n <= 8; ++n) {
            const int64_t total = one_process_cap(budget, n);
            if (total <= 0) continue;
            JobAdmitIn in;
            for (int r = 0; r < n; ++r)
                in.ranks.push_back(plan(r ? 0 : total, 0, r ? kFollowerMisc : kLeaderMisc, one_process_cap(budget, 1)));
            in.limit = total;
            in.avail = 400 * G;
            CHECK(admit_job(in).ok);
        }
}

TEST(admission_counts_each_ranks_mailboxes_in_the_pins_not_the_peak) {
    /* ppc3: a mailbox section is charged once to every process that registers it, so four ranks
     * holding 1 GiB of sections each put 4 GiB against the job limit; it is resident already, so
     * it is not new host peak. */
    JobAdmitIn in;
    for (int r = 0; r < 4; ++r) {
        in.ranks.push_back(plan(23 * G, 0, kFollowerMisc, 97 * G));
        in.ranks.back().pinned_now = 1 * G;
    }
    in.limit = 95 * G;
    in.avail = 400 * G;
    JobAdmitOut o = admit_job(in);
    CHECK_EQ(o.pins, 96 * G);
    CHECK_EQ(o.peak, 92 * G + 4 * kFollowerMisc);
    CHECK(!o.ok);
    CHECK_EQ(o.what, std::string("job-limit"));
    /* (95 - 4) / 4 = 22.75 GiB. */
    CHECK_EQ(o.max_pool, 22 * G + 3 * G / 4);
    in.limit = 96 * G;
    CHECK(admit_job(in).ok);
}

TEST(admission_refuses_unknown_ram) {
    JobAdmitIn in;
    in.ranks.push_back(plan(1 * G, 0, kLeaderMisc, -1));
    in.ranks.push_back(plan(1 * G, 0, kFollowerMisc, -1));
    const JobAdmitOut o = admit_job(in);
    CHECK(!o.ok);
    CHECK_EQ(o.what, std::string("unknown-ram"));
}

TEST(rank_zero_reading_sets_the_exact_equal_pool_boundary) {
    JobAdmitIn in;
    in.ranks = {plan(9 * G, G, G, 12 * G), plan(9 * G, G, G, 12 * G)};
    in.ranks[0].avail = 28 * G;
    in.ranks[1].avail = -1;
    in.avail = in.ranks[0].avail;
    in.limit = 22 * G;
    const auto fit = admit_job(in);
    CHECK(fit.ok);
    CHECK_EQ(fit.max_pool, 9 * G);
    for (auto& rank : in.ranks) ++rank.pool;
    CHECK_EQ(admit_job(in).what, std::string("host-floor"));
#if defined(_WIN32)
    in.ranks[1].proc_cap = kUnknownRankCap;
    CHECK_EQ(admit_job(in).what, std::string("unknown-budget"));
    CHECK_EQ(admit_job(in).rank, 1);
#endif
}

/* device/before_start.h: the two readings as one subtraction. Over a grid of readings, pins, peaks and
 * allowances, a plan is admitted exactly when `now` alone admits it or both readings keep the floor,
 * and never with less than the floor left by either. */
TEST(the_two_readings_admit_only_what_both_keep_above_the_floor) {
    const int64_t floor = kDefaultFloor;
    int by_both = 0;
    for (int64_t before : { (int64_t)-1, 20 * G, 60 * G, 61 * G, 70 * G, 100 * G })
        for (int64_t now : { 0 * G, 20 * G, 55 * G, 60 * G, 65 * G })
            for (int64_t held : { 0 * G, G, 9 * G })
                for (int64_t allowance : { 0 * G, 8 * G, 14 * G })
                    for (int64_t rest = 0; rest <= 60 * G; rest += G) {
                        const int64_t peak = rest + allowance;
                        const int64_t taken = rad::allowance_taken(before, now, held, allowance);
                        CHECK(taken >= 0 && taken <= allowance);
                        const bool alone = now - peak >= floor;
                        const bool both = before >= 0 && before - held - peak >= floor &&
                                          now - (peak - allowance) >= floor;
                        CHECK_EQ(now + taken - peak >= floor, alone || both);
                        by_both += both && !alone;
                    }
    CHECK(by_both > 0);
    /* A reading that is missing or impossible takes nothing. */
    CHECK_EQ(rad::allowance_taken(100 * G, -1, 0, 8 * G), (int64_t)0);
    CHECK_EQ(rad::allowance_taken(100 * G, 90 * G, -1, 8 * G), (int64_t)0);
    CHECK_EQ(rad::allowance_taken(INT64_MAX, 0, INT64_MAX, 8 * G), (int64_t)0);
}

/* Four ranks of a job the double count refused: 5.5 GiB gone when the ranks agree. */
TEST(admission_does_not_subtract_an_allowance_twice) {
    JobAdmitIn in;
    for (int r = 0; r < 4; ++r) in.ranks.push_back(plan(17 * G, 3 * G, r ? kFollowerMisc : kLeaderMisc, 97 * G));
    in.avail = 98 * G;                      /* the peak is 94 GiB: the floor needs 100 */
    JobAdmitOut o = admit_job(in);
    CHECK_EQ(o.peak, 94 * G);
    CHECK(!o.ok);
    CHECK_EQ(o.what, std::string("host-floor"));
    CHECK(!has(o.why, "already taken"));

    in.before = 103 * G + G / 2;
    o = admit_job(in);
    CHECK(o.ok);
    CHECK_EQ(o.taken, 5 * G + G / 2);
    CHECK_EQ(o.left, 9 * G + G / 2);        /* 103.5 - 94: what the job really leaves */
    CHECK_EQ(o.peak, 94 * G);

    /* The floor by the first reading, to the byte. */
    in.before = 100 * G;
    CHECK(admit_job(in).ok);
    --in.before;
    o = admit_job(in);
    CHECK_EQ(o.what, std::string("host-floor"));
    CHECK(has(o.why, "of the 98.00 GiB available and the 2.00 GiB the ranks have already taken"));

    /* And by the second: another program took what the pools need, however much there was before. */
    in.before = 400 * G;
    in.avail = 94 * G - 14 * G + 6 * G;
    CHECK(admit_job(in).ok);
    CHECK_EQ(admit_job(in).taken, 14 * G);
    --in.avail;
    CHECK_EQ(admit_job(in).what, std::string("host-floor"));

    /* What the ranks hold pinned is in no peak, so it comes off the first reading. */
    in.before = 101 * G;
    in.avail = 98 * G;
    in.ranks[2].held = G;
    CHECK(admit_job(in).ok);
    in.ranks[3].held = 1;
    CHECK(!admit_job(in).ok);
    in.ranks[2].held = in.ranks[3].held = 0;

    /* A plan that names more under `misc` than the processes' allowances: only those are credited. */
    in.ranks[0].misc += 20 * G;
    in.before = 400 * G;
    in.avail = 98 * G;
    CHECK_EQ(admit_job(in).taken, 14 * G);
    /* Memory that came free since: the later reading holds, as without the first one. */
    in.ranks[0].misc = kLeaderMisc;
    in.avail = 100 * G;
    in.before = 50 * G;
    CHECK(admit_job(in).ok);
    CHECK_EQ(admit_job(in).taken, (int64_t)0);
}

TEST(the_first_reading_serves_one_start_and_not_for_long) {
    rad::BeforeStartSlot slot;
    CHECK_EQ(slot.take().avail, (int64_t)-1);
    slot.set(50 * G, 1000);
    const rad::BeforeStart b = slot.take();
    CHECK_EQ(b.avail, 50 * G);
    CHECK_EQ(b.at_ns, (uint64_t)1000);
    CHECK_EQ(slot.take().avail, (int64_t)-1);          /* once */
    CHECK_EQ(b.fresh(1000 + rad::kBeforeStartNs), 50 * G);
    CHECK_EQ(b.fresh(1001 + rad::kBeforeStartNs), (int64_t)-1);
    CHECK_EQ(b.fresh(999), (int64_t)-1);               /* a clock that ran backwards */

    /* The later checks of one start: the credit stands after the reading has aged, and only falls. */
    rad::StartAllowance a;
    a.before = b;
    CHECK_EQ(a.at_check(47 * G, 0, 8 * G, 2000), 3 * G);
    const uint64_t late = 1000 + 10 * rad::kBeforeStartNs;
    CHECK_EQ(a.at_check(20 * G, 20 * G, 8 * G, late), 3 * G);   /* the pools are pinned: 7 more gone */
    CHECK_EQ(a.at_check(29 * G, 20 * G, 8 * G, late), G);
    CHECK_EQ(a.at_check(20 * G, 20 * G, 8 * G, late), G);
    /* A first check that came too late credits nothing, then or after. */
    rad::StartAllowance old;
    old.before = b;
    CHECK_EQ(old.at_check(47 * G, 0, 8 * G, late), (int64_t)0);
    CHECK_EQ(old.at_check(40 * G, 0, 8 * G, 2000), (int64_t)0);
    rad::StartAllowance none;
    CHECK_EQ(none.at_check(47 * G, 0, 8 * G, 2000), (int64_t)0);
}

TEST(rank_plan_is_a_fixed_layout) { CHECK_EQ(sizeof(RankPlan), (size_t)80); }

RAD_TEST_MAIN()
