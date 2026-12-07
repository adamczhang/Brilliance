/* ppc_job_test.cpp -- PPC-1's job rules (core/ppc/job.h), stage ppc4-procs: the opt-in, the job
 * pin limit (the lower of the YAML key and the variable, never above the default), the host-RAM
 * floor (raise only), and the PINS admission: a rank's own cap, the job limit, ONE floor over every
 * rank's combined host peak, and a refusal that names the largest pool a rank that fits. Pure
 * arithmetic; no device, no Win32. */
#include "rad_test.h"
#include "ppc/job.h"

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

TEST(one_process_cap_is_budget_over_cards_less_two) {
    CHECK_EQ(one_process_cap(100 * G, 1), 98 * G);
    CHECK_EQ(one_process_cap(100 * G, 4), 23 * G);
    CHECK_EQ(one_process_cap(3 * G, 2), (int64_t)0);
    CHECK_EQ(one_process_cap(-1, 2), (int64_t)-1);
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

    /* Nothing known: no default, and an operator value stands. */
    PinLimitIn none;
    none.env = "100";
    l = resolve_pin_limit(none);
    CHECK_EQ(l.deflt, (int64_t)-1);
    CHECK_EQ(l.bytes, 100 * G);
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

TEST(rank_plan_is_a_fixed_layout) { CHECK_EQ(sizeof(RankPlan), (size_t)64); }

RAD_TEST_MAIN()
