/* brt_live_machine_test.cpp -- the machine portion of a live capture (win/brt/live_machine.h), with
 * no GPU and no host: every dynamic reading comes from a fake operating system, except the last
 * case, which reads this process's own memory status and job object through WindowsMachineOs.
 *
 *   - the reading is stamped with exactly the ticket asked for, and a ticket the host cannot have
 *     issued (id 0) is refused;
 *   - the process's pin inputs are kept as given (budget, visible, selected, override), Unknown
 *     and Unbounded budgets included, while every dynamic figure is read again and taken_ns is
 *     restamped: a value in the process's snapshot never reaches the reading;
 *   - readings that change between captures are followed, one operating-system read each;
 *   - an unread figure is Unknown, never 0 or Unbounded, and a read 0 stays a Known 0;
 *   - the job object: no job and a job without a memory limit are Unbounded, a failed query is
 *     Unknown, a limit is the smaller one set;
 *   - a malformed reading fails with a reason and leaves the caller's reading untouched;
 *   - the pool backing is the one stated, Unknown by default;
 *   - it serves a LiveSource's read_machine as written.
 * Links win/brt/live_machine*.cpp and brl_os only: no rad_core, no dispatch, no device gate. */
#include "rad_test.h"
#include "brt/live_machine.h"
#include "brt/card_placement.h"
#include "brt/card_job_win32.h"

#include <cstdint>
#include <optional>
#include <string>

namespace {
namespace brt = brl::brt;
namespace hb = rad::hb;

constexpr std::int64_t kGiB = std::int64_t{1} << 30;

/* A fake operating system: each call reads the current field and counts the read. The clock
 * advances by `step` on every read unless step is 0. */
struct FakeOs final : brt::MachineOs {
    std::uint64_t   clock = 1000, step = 10;
    brt::MemReading mem{128 * kGiB, 40 * kGiB, 150 * kGiB};
    std::int64_t    commit = 3 * kGiB;
    brt::JobReading job_now{brt::JobRead::NotInJob, {}};
    int clock_reads = 0, mem_reads = 0, commit_reads = 0, job_reads = 0;

    std::uint64_t now_ns() override {
        ++clock_reads;
        const std::uint64_t v = clock;
        clock += step;
        return v;
    }
    brt::MemReading memory() override { ++mem_reads; return mem; }
    std::int64_t process_commit() override { ++commit_reads; return commit; }
    brt::JobReading job() override { ++job_reads; return job_now; }
};

brt::CaptureAsk ask_for(std::uint64_t id, std::uint64_t epoch) {
    brt::CaptureAsk a;
    a.ticket.id = id;
    a.ticket.epoch = epoch;
    return a;
}

/* The process's pin inputs, with every dynamic field set to a value no fake returns: if one of them
 * reaches a reading, the reading reused the process's cached snapshot. */
hb::Snapshot process_inputs() {
    hb::Snapshot p;
    p.taken_ns = 500;
    p.visible = 2;
    p.selected = 2;
    p.shared_budget = hb::Bytes::known(99 * kGiB);
    p.budget_from_formula = false;
    p.pin_override = 20 * kGiB;
    p.pin_override_invalid = false;
    p.ram_total = hb::Bytes::known(7);
    p.ram_avail = hb::Bytes::known(5);
    p.commit_avail = hb::Bytes::known(3);
    p.job_object = hb::Bytes::known(1);
    p.process_commit = 11;
    return p;
}

brt::JobReading in_job(std::int64_t job, std::int64_t process) {
    brt::JobReading j;
    j.state = brt::JobRead::Limits;
    j.limit.in_job = true;
    j.limit.job = job;
    j.limit.process = process;
    return j;
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

/* A reading no successful call would produce, to show a failed call left it alone. */
brt::LiveMachine sentinel() {
    brt::LiveMachine m;
    m.ticket.id = 77;
    m.ticket.epoch = 78;
    m.machine.taken_ns = 4242;
    m.machine.ram_avail = hb::Bytes::known(4242);
    m.pool_backing = brt::PoolBacking::VirtualMemory;
    return m;
}
bool untouched(const brt::LiveMachine& m) {
    return m.ticket.id == 77 && m.ticket.epoch == 78 && m.machine.taken_ns == 4242 &&
           m.machine.ram_avail == hb::Bytes::known(4242) && m.pool_backing == brt::PoolBacking::VirtualMemory;
}

/* One reading that must fail: false, a reason containing `part`, the caller's reading untouched. */
void expect_fails(const brt::CaptureAsk& ask, const hb::Snapshot& process, brt::PoolBacking backing, FakeOs& os,
                  const char* part) {
    brt::LiveMachine m = sentinel();
    std::string why;
    CHECK(!brt::read_live_machine(ask, process, backing, os, &m, &why));
    CHECK(has(why, part));
    CHECK(untouched(m));
}

}  // namespace

TEST(live_machine_binds_the_exact_ticket) {
    FakeOs os;
    const hb::Snapshot p = process_inputs();
    brt::LiveMachine first, second;
    std::string why;
    REQUIRE(brt::read_live_machine(ask_for(5, 9), p, brt::PoolBacking::Unknown, os, &first, &why));
    REQUIRE(brt::read_live_machine(ask_for(6, 9), p, brt::PoolBacking::Unknown, os, &second, &why));
    CHECK_EQ(first.ticket.id, std::uint64_t{5});
    CHECK_EQ(first.ticket.epoch, std::uint64_t{9});
    CHECK_EQ(second.ticket.id, std::uint64_t{6});
    CHECK(!(first.ticket == second.ticket));
    /* The host never issues id 0: no reading is stamped with it, and nothing is read for it. */
    expect_fails(ask_for(0, 9), p, brt::PoolBacking::Unknown, os, "no ticket");
    CHECK_EQ(os.mem_reads, 2);
}

TEST(live_machine_keeps_the_process_pin_inputs) {
    FakeOs os;
    hb::Snapshot p = process_inputs();
    p.budget_from_formula = true;
    p.pin_override_invalid = true;
    p.selected = 1;
    brt::LiveMachine m;
    std::string why;
    REQUIRE(brt::read_live_machine(ask_for(1, 1), p, brt::PoolBacking::Unknown, os, &m, &why));
    CHECK(m.machine.shared_budget == hb::Bytes::known(99 * kGiB));
    CHECK(m.machine.budget_from_formula);
    CHECK_EQ(m.machine.visible, 2);
    CHECK_EQ(m.machine.selected, 1);
    CHECK_EQ(m.machine.pin_override, 20 * kGiB);
    CHECK(m.machine.pin_override_invalid);

    /* An unread budget stays Unknown (hb refuses unknown-budget), never 0 or unbounded. */
    p.shared_budget = hb::Bytes::unknown();
    REQUIRE(brt::read_live_machine(ask_for(2, 1), p, brt::PoolBacking::Unknown, os, &m, &why));
    CHECK(m.machine.shared_budget.state == hb::State::Unknown);
    /* The host backend's pin inputs (device_pin_snapshot without hipnative): no limit, no cards. */
    hb::Snapshot host_backend;
    host_backend.shared_budget = hb::Bytes::unbounded();
    REQUIRE(brt::read_live_machine(ask_for(3, 1), host_backend, brt::PoolBacking::Unknown, os, &m, &why));
    CHECK(m.machine.shared_budget.state == hb::State::Unbounded);
    CHECK_EQ(m.machine.visible, 0);
    /* A Known 0 budget (no room) is kept as one. */
    p.shared_budget = hb::Bytes::known(0);
    REQUIRE(brt::read_live_machine(ask_for(4, 1), p, brt::PoolBacking::Unknown, os, &m, &why));
    CHECK(m.machine.shared_budget == hb::Bytes::known(0));
}

TEST(live_machine_never_reuses_the_cached_dynamic_readings) {
    FakeOs os;
    const hb::Snapshot p = process_inputs();
    brt::LiveMachine m;
    std::string why;
    REQUIRE(brt::read_live_machine(ask_for(1, 1), p, brt::PoolBacking::Unknown, os, &m, &why));
    CHECK(m.machine.ram_total == hb::Bytes::known(128 * kGiB));
    CHECK(m.machine.ram_avail == hb::Bytes::known(40 * kGiB));
    CHECK(m.machine.commit_avail == hb::Bytes::known(150 * kGiB));
    CHECK_EQ(m.machine.process_commit, 3 * kGiB);
    CHECK(m.machine.job_object.state == hb::State::Unbounded);
    CHECK_EQ(m.machine.taken_ns, std::uint64_t{1000});   /* restamped, not the process's 500 */

    /* Every reading failed: each is unread, and none falls back to the process's snapshot. */
    os.mem = brt::MemReading{};
    os.commit = -1;
    os.job_now = brt::JobReading{};
    REQUIRE(brt::read_live_machine(ask_for(2, 1), p, brt::PoolBacking::Unknown, os, &m, &why));
    CHECK(m.machine.ram_total.state == hb::State::Unknown);
    CHECK(m.machine.ram_avail.state == hb::State::Unknown);
    CHECK(m.machine.commit_avail.state == hb::State::Unknown);
    CHECK_EQ(m.machine.process_commit, std::int64_t{-1});
    CHECK(m.machine.job_object.state == hb::State::Unknown);
    CHECK_EQ(m.machine.taken_ns, std::uint64_t{1010});
}

TEST(live_machine_follows_changing_readings) {
    FakeOs os;
    const hb::Snapshot p = process_inputs();
    brt::LiveMachine a, b, c;
    std::string why;
    REQUIRE(brt::read_live_machine(ask_for(1, 4), p, brt::PoolBacking::Unknown, os, &a, &why));
    /* Another process takes 30 GiB, this one commits 5 GiB more, and a launcher's job limit
     * appears: the next capture reads all of it. */
    os.mem = brt::MemReading{128 * kGiB, 10 * kGiB, 115 * kGiB};
    os.commit = 8 * kGiB;
    os.job_now = in_job(56 * kGiB, -1);
    REQUIRE(brt::read_live_machine(ask_for(2, 5), p, brt::PoolBacking::Unknown, os, &b, &why));
    /* Memory comes back and the limit is lifted. */
    os.mem = brt::MemReading{128 * kGiB, 60 * kGiB, 170 * kGiB};
    os.commit = 2 * kGiB;
    os.job_now = in_job(-1, -1);
    REQUIRE(brt::read_live_machine(ask_for(3, 5), p, brt::PoolBacking::Unknown, os, &c, &why));

    CHECK(a.machine.ram_avail == hb::Bytes::known(40 * kGiB));
    CHECK(b.machine.ram_avail == hb::Bytes::known(10 * kGiB));
    CHECK(c.machine.ram_avail == hb::Bytes::known(60 * kGiB));
    CHECK(b.machine.commit_avail == hb::Bytes::known(115 * kGiB));
    CHECK_EQ(b.machine.process_commit, 8 * kGiB);
    CHECK_EQ(c.machine.process_commit, 2 * kGiB);
    CHECK(a.machine.job_object.state == hb::State::Unbounded);
    CHECK(b.machine.job_object == hb::Bytes::known(56 * kGiB));
    CHECK(c.machine.job_object.state == hb::State::Unbounded);
    CHECK(a.machine.taken_ns < b.machine.taken_ns);
    CHECK(b.machine.taken_ns < c.machine.taken_ns);
    CHECK_EQ(b.ticket.epoch, std::uint64_t{5});
    /* One read of each per capture: nothing is cached between captures. */
    CHECK_EQ(os.clock_reads, 3);
    CHECK_EQ(os.mem_reads, 3);
    CHECK_EQ(os.commit_reads, 3);
    CHECK_EQ(os.job_reads, 3);
}

TEST(live_machine_a_read_zero_is_a_known_zero) {
    FakeOs os;
    os.mem = brt::MemReading{128 * kGiB, 0, 0};
    os.commit = 0;
    os.job_now = in_job(0, -1);
    brt::LiveMachine m;
    std::string why;
    REQUIRE(brt::read_live_machine(ask_for(1, 1), process_inputs(), brt::PoolBacking::Unknown, os, &m, &why));
    CHECK(m.machine.ram_avail == hb::Bytes::known(0));
    CHECK(m.machine.commit_avail == hb::Bytes::known(0));
    CHECK_EQ(m.machine.process_commit, std::int64_t{0});
    CHECK(m.machine.job_object == hb::Bytes::known(0));
}

TEST(live_machine_job_object_states) {
    FakeOs os;
    const hb::Snapshot p = process_inputs();
    brt::LiveMachine m;
    std::string why;
    /* In no job: nothing limits the process. */
    os.job_now = brt::JobReading{brt::JobRead::NotInJob, {}};
    REQUIRE(brt::read_live_machine(ask_for(1, 1), p, brt::PoolBacking::Unknown, os, &m, &why));
    CHECK(m.machine.job_object.state == hb::State::Unbounded);
    /* In a job with no memory limit. */
    os.job_now = in_job(-1, -1);
    REQUIRE(brt::read_live_machine(ask_for(2, 1), p, brt::PoolBacking::Unknown, os, &m, &why));
    CHECK(m.machine.job_object.state == hb::State::Unbounded);
    /* Both limits set: the smaller binds (JobMemoryLimit::binding). */
    os.job_now = in_job(56 * kGiB, 40 * kGiB);
    REQUIRE(brt::read_live_machine(ask_for(3, 1), p, brt::PoolBacking::Unknown, os, &m, &why));
    CHECK(m.machine.job_object == hb::Bytes::known(40 * kGiB));
    os.job_now = in_job(-1, 24 * kGiB);
    REQUIRE(brt::read_live_machine(ask_for(4, 1), p, brt::PoolBacking::Unknown, os, &m, &why));
    CHECK(m.machine.job_object == hb::Bytes::known(24 * kGiB));
    /* The query failed: Unknown, even with limits left in the reading, and never "no limit". */
    os.job_now = in_job(56 * kGiB, -1);
    os.job_now.state = brt::JobRead::Failed;
    REQUIRE(brt::read_live_machine(ask_for(5, 1), p, brt::PoolBacking::Unknown, os, &m, &why));
    CHECK(m.machine.job_object.state == hb::State::Unknown);
    os.job_now = brt::JobReading{};
    os.job_now.limit.in_job = true;   /* in a job whose limits Windows would not give */
    REQUIRE(brt::read_live_machine(ask_for(6, 1), p, brt::PoolBacking::Unknown, os, &m, &why));
    CHECK(m.machine.job_object.state == hb::State::Unknown);
}

TEST(live_machine_malformed_readings_fail_and_change_nothing) {
    const hb::Snapshot good = process_inputs();
    const brt::CaptureAsk ask = ask_for(1, 1);
    const auto B = brt::PoolBacking::Unknown;
    {
        FakeOs os;
        os.mem = brt::MemReading{16 * kGiB, 17 * kGiB, 20 * kGiB};
        expect_fails(ask, good, B, os, "more than the physical RAM");
    }
    {
        FakeOs os;
        os.mem.avail = -2;
        expect_fails(ask, good, B, os, "below -1");
    }
    {
        FakeOs os;
        os.mem.commit_avail = -9;
        expect_fails(ask, good, B, os, "below -1");
    }
    {
        FakeOs os;
        os.commit = -5;
        expect_fails(ask, good, B, os, "private commit");
    }
    {
        FakeOs os;
        os.job_now = brt::JobReading{brt::JobRead::NotInJob, {}};
        os.job_now.limit.job = 8 * kGiB;
        expect_fails(ask, good, B, os, "no job but carries");
    }
    {
        FakeOs os;
        os.job_now = in_job(8 * kGiB, -1);
        os.job_now.limit.in_job = false;
        expect_fails(ask, good, B, os, "outside a job");
    }
    {
        FakeOs os;
        os.job_now = in_job(-7, -1);   /* a limit past int64, cast */
        expect_fails(ask, good, B, os, "below -1");
    }
    {
        FakeOs os;
        os.job_now.state = static_cast<brt::JobRead>(9);
        expect_fails(ask, good, B, os, "no known state");
    }
    {
        FakeOs os;
        os.clock = 0;
        expect_fails(ask, good, B, os, "did not read");
    }
    {
        FakeOs os;
        os.clock = 400;   /* before the process's inputs were taken (500) */
        expect_fails(ask, good, B, os, "earlier than");
    }
    {
        FakeOs os;
        hb::Snapshot p = good;
        p.visible = -1;
        expect_fails(ask, p, B, os, "negative card count");
        CHECK_EQ(os.mem_reads, 0);   /* a malformed input is refused before anything is read */
    }
    {
        FakeOs os;
        hb::Snapshot p = good;
        p.selected = 3;
        expect_fails(ask, p, B, os, "select 3 cards of 2");
    }
    {
        FakeOs os;
        hb::Snapshot p = good;
        p.shared_budget = hb::Bytes{hb::State::Known, -1};
        expect_fails(ask, p, B, os, "budget reads negative");
    }
    {
        FakeOs os;
        hb::Snapshot p = good;
        p.shared_budget.state = static_cast<hb::State>(7);
        expect_fails(ask, p, B, os, "no known state");
    }
    {
        FakeOs os;
        hb::Snapshot p = good;
        p.pin_override = -1;
        expect_fails(ask, p, B, os, "override reads negative");
    }
    {
        FakeOs os;
        expect_fails(ask, good, static_cast<brt::PoolBacking>(5), os, "names no allocation");
    }
    {
        FakeOs os;
        std::string why;
        CHECK(!brt::read_live_machine(ask, good, B, os, nullptr, &why));
        CHECK(!why.empty());
        brt::LiveMachine m = sentinel();
        CHECK(!brt::read_live_machine(ask_for(0, 1), good, B, os, &m, nullptr));   /* why may be null */
        CHECK(untouched(m));
    }
}

TEST(live_machine_pool_backing_is_stated_never_guessed) {
    CHECK(brt::pool_backing_from_vmem(std::nullopt) == brt::PoolBacking::Unknown);
    CHECK(brt::pool_backing_from_vmem(true) == brt::PoolBacking::VirtualMemory);
    CHECK(brt::pool_backing_from_vmem(false) == brt::PoolBacking::HipMalloc);
    FakeOs os;
    brt::LiveMachine m;
    std::string why;
    REQUIRE(brt::read_live_machine(ask_for(1, 1), process_inputs(), brt::PoolBacking::Unknown, os, &m, &why));
    CHECK(m.pool_backing == brt::PoolBacking::Unknown);
    REQUIRE(brt::read_live_machine(ask_for(2, 1), process_inputs(), brt::PoolBacking::HipMalloc, os, &m, &why));
    CHECK(m.pool_backing == brt::PoolBacking::HipMalloc);
    REQUIRE(brt::read_live_machine(ask_for(3, 1), process_inputs(), brt::PoolBacking::VirtualMemory, os, &m, &why));
    CHECK(m.pool_backing == brt::PoolBacking::VirtualMemory);
}

namespace {
/* The shape a device binding's LiveSource takes: read_machine forwards; the other readings are
 * not this file's and fail here. */
struct MachineOnlySource final : brt::LiveSource {
    FakeOs&           os;
    hb::Snapshot      pins;
    brt::PoolBacking  backing = brt::PoolBacking::Unknown;
    explicit MachineOnlySource(FakeOs& o) : os(o), pins(process_inputs()) {}
    bool read_machine(const brt::CaptureAsk& ask, brt::LiveMachine* out, std::string* why) override {
        return brt::read_live_machine(ask, pins, backing, os, out, why);
    }
    bool read_pins(const brt::CaptureAsk&, brt::LivePins*, std::string* why) override {
        *why = "not in this test";
        return false;
    }
    bool read_job_room(const brt::CaptureAsk&, brt::LiveJobRoom*, std::string* why) override {
        *why = "not in this test";
        return false;
    }
    bool read_cards(const brt::CaptureAsk&, brt::LiveCards*, std::string* why) override {
        *why = "not in this test";
        return false;
    }
};
}  // namespace

TEST(live_machine_serves_a_live_source) {
    FakeOs os;
    MachineOnlySource src(os);
    brt::LiveSource& source = src;
    brt::LiveMachine m;
    std::string why;
    REQUIRE(source.read_machine(ask_for(12, 3), &m, &why));
    CHECK_EQ(m.ticket.id, std::uint64_t{12});
    CHECK(m.machine.ram_avail == hb::Bytes::known(40 * kGiB));
    os.mem.avail = 1 * kGiB;
    REQUIRE(source.read_machine(ask_for(13, 3), &m, &why));
    CHECK(m.machine.ram_avail == hb::Bytes::known(1 * kGiB));
}

/* The real readings of this process, read-only: the memory status, the private commit and the job
 * object. No figure is asserted beyond what Windows guarantees: Available within physical RAM, a
 * job object that reads either a limit or none (a test runner may run this inside a job). */
TEST(live_machine_windows_reading) {
    brt::WindowsMachineOs os;
    hb::Snapshot p = process_inputs();
    p.taken_ns = 0;   /* the clock's epoch is not this fake's */
    brt::LiveMachine a, b;
    std::string why;
    REQUIRE(brt::read_live_machine(ask_for(1, 2), p, brt::PoolBacking::Unknown, os, &a, &why));
    REQUIRE(brt::read_live_machine(ask_for(2, 2), p, brt::PoolBacking::Unknown, os, &b, &why));
    CHECK_EQ(a.ticket.id, std::uint64_t{1});
    CHECK_EQ(b.ticket.id, std::uint64_t{2});
    CHECK(a.machine.taken_ns != 0);
    CHECK(a.machine.taken_ns <= b.machine.taken_ns);
    REQUIRE(a.machine.ram_total.state == hb::State::Known);
    REQUIRE(a.machine.ram_avail.state == hb::State::Known);
    CHECK(a.machine.ram_avail.v <= a.machine.ram_total.v);
    CHECK(a.machine.ram_total.v > 7);   /* not the process snapshot's figure */
    CHECK(a.machine.commit_avail.state == hb::State::Known);
    CHECK(a.machine.process_commit > 0);
    CHECK(a.machine.job_object.state != hb::State::Unknown);
    CHECK(a.machine.shared_budget == hb::Bytes::known(99 * kGiB));
    CHECK(a.pool_backing == brt::PoolBacking::Unknown);
}

TEST(card_placement_requires_the_independent_bus_and_checks_optional_identity) {
    const std::string bdf = "0000:09:00.0";
    CHECK(brt::card_selection_matches(-1, 9, {}, 1, 9, bdf));
    CHECK(brt::card_selection_matches(1, 9, bdf, 1, 9, bdf));
    CHECK(!brt::card_selection_matches(-1, -1, {}, 1, 9, bdf));
    CHECK(!brt::card_selection_matches(-1, 1, {}, 1, 9, bdf));
    CHECK(!brt::card_selection_matches(0, 9, bdf, 1, 9, bdf));
    CHECK(!brt::card_selection_matches(-1, 9, bdf, -1, 9, bdf));
    CHECK(!brt::card_selection_matches(1, 9, "0000:09:00.1", 1, 9, bdf));
    CHECK(!brt::card_selection_matches(1, 9, {}, 1, 9, {}));
    CHECK(!brt::card_selection_matches(1, 256, {}, 1, 256, bdf));
}

TEST(card_placement_rejects_unknown_and_overflow_before_legacy_addition) {
    CHECK(brt::card_bytes_fit({0, 0, 0}));
    CHECK(brt::card_bytes_fit({INT64_MAX - 4, 3, 1}));
    CHECK(!brt::card_bytes_fit({0, -1, 1}));
    CHECK(!brt::card_bytes_fit({INT64_MAX - 4, 3, 2}));
}

namespace {
namespace cj = brl::brt::card_job;
using JobProof = cj::Proof;
constexpr brt::CaptureTicket job_ticket{19, 3};
constexpr cj::Identity launched{42, (std::uint64_t{7} << 32) | 9};

struct FakeCardJob {
    cj::Identity who = launched;
    std::optional<std::uint64_t> usage = 17;
    cj::Membership member = cj::Membership::Outside;
    std::optional<cj::Limits> inner;
    int identities = 0, commits = 0, memberships = 0, limits = 0;

    cj::Identity identity() noexcept { ++identities; return who; }
    std::optional<std::uint64_t> private_usage() noexcept { ++commits; return usage; }
    cj::Membership membership() noexcept { ++memberships; return member; }
    std::optional<cj::Limits> innermost() noexcept { ++limits; return inner; }

    cj::Observation sample() noexcept { return cj::detail::observe(*this, job_ticket); }
    JobProof check(const cj::Observation& first) noexcept {
        return cj::detail::recheck(*this, job_ticket, launched, first);
    }
};
}  // namespace

TEST(fake_card_job_no_job_requires_fresh_membership) {
    FakeCardJob os;
    os.usage = 0;
    const auto first = os.sample();
    CHECK(first.ticket == job_ticket);
    CHECK(first.process == launched);
    CHECK(first.membership == cj::Membership::Outside);
    CHECK(!first.innermost);
    CHECK(first.private_usage == 0);
    os.usage = 41;  // commitment is dynamic
    CHECK(os.check(first) == JobProof::NoJobNow);
    CHECK_EQ(os.identities, 2);
    CHECK_EQ(os.commits, 2);
    CHECK_EQ(os.memberships, 2);
    CHECK_EQ(os.limits, 0);
    os.member = cj::Membership::Unknown;
    CHECK(os.check(first) == JobProof::UnknownMembership);
    os.member = cj::Membership::Inside;
    CHECK(os.check(first) == JobProof::UnreadLimits);
    CHECK_EQ(os.limits, 1);
}

TEST(fake_card_job_unread_is_not_outside) {
    FakeCardJob os;
    os.member = cj::Membership::Unknown;
    os.inner = cj::Limits{};
    const auto failed = os.sample();
    CHECK(!failed.innermost);
    CHECK_EQ(os.limits, 0);
    os.member = cj::Membership::Outside;
    CHECK(os.check(failed) == JobProof::UnknownMembership);
    auto bad = os.sample();
    bad.innermost = cj::Limits{};
    CHECK(os.check(bad) == JobProof::Inconsistent);
    bad.membership = static_cast<cj::Membership>(99);
    CHECK(os.check(bad) == JobProof::Inconsistent);
}

TEST(fake_card_job_ticket_and_creation_identity) {
    FakeCardJob os;
    const auto empty = cj::detail::observe(os, {});
    CHECK(os.check(empty) == JobProof::WrongTicket);
    CHECK_EQ(os.identities, 0);
    const auto first = os.sample();
    auto stale = first;
    ++stale.ticket.id;
    CHECK(os.check(stale) == JobProof::WrongTicket);
    stale = first;
    ++stale.ticket.epoch;
    CHECK(os.check(stale) == JobProof::WrongTicket);
    CHECK(cj::detail::recheck(os, job_ticket, {}, first) == JobProof::MissingIdentity);
    os.who.created += std::uint64_t{1} << 32;  // same PID and low FILETIME
    CHECK(os.check(first) == JobProof::WrongProcess);
    os.who = launched;
    ++os.who.pid;
    CHECK(os.check(first) == JobProof::WrongProcess);
    os.who.created = 0;
    CHECK(os.check(first) == JobProof::MissingIdentity);
    os.who = {0, launched.created};
    CHECK(os.check(first) == JobProof::MissingIdentity);
}

TEST(fake_card_job_private_usage_never_wraps_to_unread) {
    FakeCardJob os;
    const auto first = os.sample();
    os.usage.reset();
    CHECK(os.check(first) == JobProof::UnreadCommit);
    os.usage = INT64_MAX;
    CHECK(os.check(first) == JobProof::NoJobNow);
    os.usage = std::uint64_t{INT64_MAX} + 1;
    CHECK(os.check(first) == JobProof::CommitOverflow);
    os.usage = UINT64_MAX;
    const auto too_large = os.sample();
    CHECK(too_large.private_usage == UINT64_MAX);
    CHECK(os.check(too_large) == JobProof::CommitOverflow);
}

TEST(fake_card_job_inner_query_cannot_exclude_outer_limit) {
    FakeCardJob os;
    os.member = cj::Membership::Inside;
    const auto failed = os.sample();
    CHECK(failed.membership == cj::Membership::Inside);
    CHECK(!failed.innermost);
    CHECK(os.check(failed) == JobProof::UnreadLimits);
    os.inner = cj::Limits{0, UINT64_MAX, UINT64_MAX};  // both fields inactive
    CHECK(os.check(os.sample()) == JobProof::UnprovenChain);
    os.inner = cj::Limits{JOB_OBJECT_LIMIT_PROCESS_MEMORY, 1024, 0};
    CHECK(os.check(os.sample()) == JobProof::UnprovenChain);
    CHECK_EQ(os.limits, 3);
}

TEST(fake_card_job_aggregate_sharing_is_unproved_even_with_room) {
    FakeCardJob os;
    os.member = cj::Membership::Inside;
    constexpr auto flags = JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_PROCESS_MEMORY |
                           JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    os.inner = cj::Limits{flags, 1024, 4096};
    const auto s = os.sample();
    REQUIRE(s.innermost);
    CHECK(s.innermost->flags == flags);
    CHECK(s.innermost->process == 1024);
    CHECK(s.innermost->job == 4096);
    CHECK(os.check(s) == JobProof::UnprovenAggregate);
    // A peer can consume aggregate room with every local reading unchanged.
    os.inner = cj::Limits{JOB_OBJECT_LIMIT_JOB_MEMORY, 0, 4096};
    CHECK(os.check(os.sample()) == JobProof::UnprovenAggregate);
}

TEST(fake_card_job_active_limit_zero_and_overflow) {
    FakeCardJob os;
    os.member = cj::Membership::Inside;
    os.inner = cj::Limits{JOB_OBJECT_LIMIT_JOB_MEMORY, 0, 0};
    CHECK(os.check(os.sample()) == JobProof::UnprovenAggregate);
    os.inner->job = UINT64_MAX;
    const auto overflow = os.sample();
    REQUIRE(overflow.innermost);
    CHECK(overflow.innermost->job == UINT64_MAX);
    CHECK(os.check(overflow) == JobProof::LimitOverflow);
    os.inner = cj::Limits{JOB_OBJECT_LIMIT_PROCESS_MEMORY, std::uint64_t{INT64_MAX} + 1, 0};
    CHECK(os.check(os.sample()) == JobProof::LimitOverflow);
    os.inner->process = INT64_MAX;
    CHECK(os.check(os.sample()) == JobProof::UnprovenChain);
}

RAD_TEST_MAIN()
