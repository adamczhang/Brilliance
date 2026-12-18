#include "rad_test.h"
#include "../os/host_probe.h"
#include "../device/pin_ledger.h"
#include "../../core/place/host_admit.h"
#include "../../core/ppc/job.h"

namespace {
using namespace rad::hb;
constexpr int64_t gib = int64_t{1} << 30;
static_assert(rad::kHostRamFloor == Policy{}.floor && rad::ppc::kDefaultFloor == Policy{}.floor);
static_assert(rad::ppc::kPinMargin == Policy{}.pin_margin && rad::kPinMarginBytes == Policy{}.pin_margin);
static_assert(rad::kPinPhysReserve == Policy{}.phys_reserve && Policy{}.fleet_floor == 8 * gib);

Snapshot ample() {
    Snapshot machine;
    machine.visible = machine.selected = 1;
    machine.shared_budget = Bytes::known(32 * gib);
    machine.ram_total = Bytes::known(128 * gib);
    machine.ram_avail = Bytes::known(100 * gib);
    machine.commit_avail = Bytes::known(128 * gib);
    machine.job_object = Bytes::unbounded();
    machine.process_commit = gib;
    return machine;
}

TEST(kv_load_keeps_host_floor_through_checkpoint_allocation) {
    constexpr auto floor = load_floor(4 * gib, 0);
    static_assert(floor == 6 * gib && load_floor(0, 0) == floor);
    static_assert(load_floor(10 * gib, 8 * gib) == 10 * gib);
    static_assert(load_floor(4 * gib, 8 * gib + 123) == 8 * gib + 123);
    const KvPins pins{gib / 2, 2 * gib, 8192, gib / 4, gib / 8};
    const auto late = 2 * gib + 7 * gib / 8 + 8192;
    const auto slot = gib / 8;
    CHECK_EQ(pins.pending(slot, 0), late);
    CHECK_EQ(pins.pending(slot, 32), late + 4 * gib);
    CHECK_EQ(pins.pending(slot, 32, 2 * slot), late + 2 * slot);
    CHECK_EQ(pins.pending(slot, 0, 2 * slot), late);
    // A 14 GiB total TP2 pool has already been charged by the second check.
    for (auto reserve : {floor, load_floor(12 * gib, 0), load_floor(0, 8 * gib + 123)}) {
        for (auto ring : {int64_t{0}, 2 * slot}) {
            const auto pending = pins.pending(slot, 32, ring);
            const auto after = reserve + pending;
            for (auto delta : {0, -1}) {
                CHECK(fits(reading(after + delta + 14 * gib), reserve, 14 * gib, pending) == (delta == 0));
                CHECK(fits(reading(after + delta), reserve, late, pending - late) == (delta == 0));
                CHECK_EQ(less(less(reading(after + delta), late), reserve).v, pending - late + delta);
            }
        }
    }
    CHECK(!fits(reading(-1), floor, late, slot));
    CHECK(!fits(reading(floor - 1), floor, 0, 0));
}

TEST(ppc_checkpoint_stores_share_available_ram_but_charge_each_shard) {
    std::vector<KvRank> ranks{{20 * gib, 6 * gib, gib, gib, 0},
                              {18 * gib, 6 * gib, 2 * gib, 2 * gib, 0}};
    CHECK_EQ(job_checkpoint_slots(ranks, 4), 3);
    --ranks[1].available;
    CHECK_EQ(job_checkpoint_slots(ranks, 3), 2);
    CHECK_EQ(job_checkpoint_slots(ranks, 1), 1);
    for (auto& r : ranks) { r.slot = 0; r.ring = 4 * gib; }
    CHECK_EQ(job_checkpoint_slots(ranks, 32), 32);
    ranks[0].reserve = 10 * gib;
    CHECK_EQ(job_checkpoint_slots(ranks, 32), 0);
    ranks[0].available = -1;
    CHECK_EQ(job_checkpoint_slots(ranks, 0), -1);
    ranks[0].available = 20 * gib;
    ranks[0].pending = INT64_MAX;
    CHECK_EQ(job_checkpoint_slots(ranks, 32), -1);
}

TEST(kv_pending_rejects_invalid_or_overflowing_pins) {
    KvPins pins{1, 0, 0, 0, 0};
    CHECK_EQ(pins.pending(INT64_MAX, 1), -1);
    CHECK_EQ(pins.pending(2, INT64_MAX), -1);
    CHECK_EQ(pins.pending(1, 1, INT64_MAX), -1);
    CHECK_EQ(pins.pending(2, INT64_MAX, 10), 11);
    CHECK_EQ(pins.pending(-1, 0), -1);
    pins.arenas = INT64_MAX;
    CHECK_EQ(pins.pending(0, 0), -1);
    pins.arenas = -1;
    CHECK_EQ(pins.pending(0, 0), -1);
}

TEST(typed_room_algebra_and_legacy_edges) {
    const auto zero = Bytes::known(0), one = Bytes::known(1);
    const auto unknown = Bytes::unknown(), none = Bytes::unbounded();
    CHECK(Bytes::known(-1) == zero);
    for (auto left : {zero, one, unknown, none}) {
        CHECK(min(none, left) == left);
        CHECK(min(unknown, left) == unknown);
        CHECK(less(left, -1) == left);
        CHECK(less(left, INT64_MAX) == (left.state == State::Known ? zero : left));
        for (auto right : {zero, one, unknown, none}) {
            CHECK(min(left, right) == min(right, left));
            CHECK(less(min(left, right), 1) == min(less(left, 1), less(right, 1)));
        }
    }
    CHECK(min(zero, one) == zero);
    CHECK(from_pin_limit(-1) == none);
    CHECK(from_pin_limit(0) == zero);
    CHECK(to_legacy_cap(unknown) == -1 && to_legacy_cap(none) == -1 && to_legacy_cap(zero) == 0);
}

TEST(probe_inputs_preserve_unknown_and_use_smallest_reading) {
    Snapshot (*volatile probe_link)(int, int) = &probe;
    CHECK(probe_link != nullptr);
    auto machine = ample();
    machine.visible = 4;
    machine.selected = 2;
    set_pin_inputs(machine, {-1, 48 * gib, 0, 32 * gib}, "bad");
    CHECK(!machine.budget_from_formula && machine.pin_override_invalid);
    CHECK(budget(machine, {}).proc_pin_cap == Bytes::known(6 * gib));
    set_pin_inputs(machine, {32 * gib}, "100");
    CHECK(machine.pin_override == 100 * gib && !machine.pin_override_invalid);
    CHECK(budget(machine, {}).proc_pin_cap == Bytes::known(6 * gib));
    set_pin_inputs(machine, {32 * gib}, " 4 ");
    Charges claim;
    claim.pins_new = 3 * gib;
    CHECK(admit(machine, claim).ok);
    ++claim.pins_new;
    CHECK(admit(machine, claim).why == Reason::PinOverride);
    set_pin_inputs(machine, {0, -1}, nullptr);
    CHECK(machine.budget_from_formula && machine.shared_budget == Bytes::known(128 * gib / 5 * 4));
    for (auto total : {Bytes::known(0), Bytes::unknown(), Bytes::unbounded()}) {
        machine.ram_total = total;
        set_pin_inputs(machine, {}, "2");
        CHECK(!machine.budget_from_formula && machine.shared_budget == Bytes::unknown());
        CHECK(admit(machine, claim).why == Reason::UnknownBudget);
    }
    machine.visible = 0;
    CHECK(admit(machine, claim).why == Reason::NoDevices);
    machine.shared_budget = Bytes::unbounded();
    CHECK(admit(machine, claim).ok);
}

TEST(mapped_and_library_pins_and_staging_are_counted_once) {
    auto machine = ample();
    Charges claim;
    claim.pinned_now = 3 * gib;
    claim.lib_pinned = 4 * gib;
    claim.pins_still = 2 * gib;
    claim.pins_new = 22 * gib;
    const auto result = admit(machine, claim);
    CHECK(result.ok && result.b.admissible_pins == Bytes::known(claim.pins_new));
    CHECK(result.b.limiting == Reason::ProcPinCap);
    CHECK(result.b.host_room == Bytes::known(92 * gib));
    claim.count_staging = false;
    claim.pins_still += gib;
    CHECK(admit(machine, claim).b.pin_room == result.b.pin_room);
    ++claim.pins_new;
    const auto refusal = admit(machine, claim);
    CHECK(!refusal.ok && refusal.why == Reason::ProcPinCap);
    CHECK(refusal.text.find("lower --host-pool-mib") != std::string::npos);
    machine.shared_budget = Bytes::known(0);
    CHECK(admit(machine, claim).b.proc_pin_cap == Bytes::known(0));
    claim.pins_new = claim.pins_still = 0;
    CHECK(admit(machine, claim).ok);
    ++claim.pins_new;
    CHECK(admit(machine, claim).why == Reason::ProcPinCap);
}

TEST(peak_commit_and_windows_job_are_separate_rooms) {
    auto machine = ample();
    Charges claim;
    claim.pins_new = 4 * gib;
    claim.pageable_new = 2 * gib;
    claim.misc = gib;
    claim.vram_commit = 7 * gib;
    for (auto field : {&Snapshot::ram_avail, &Snapshot::commit_avail, &Snapshot::job_object}) {
        machine = ample();
        auto expected = field == &Snapshot::ram_avail ? Reason::HostFloor :
                        field == &Snapshot::commit_avail ? Reason::Commit : Reason::JobObject;
        machine.*field = Bytes::known((expected == Reason::HostFloor ? 13 : expected == Reason::Commit ? 7 : 12) * gib);
        auto result = admit(machine, claim);
        CHECK(result.ok && result.b.limiting == expected && result.b.admissible_pins.v == claim.pins_new);
        ++claim.pins_new;
        CHECK(admit(machine, claim).why == expected);
        --claim.pins_new;
        machine.*field = Bytes::known(0);
        CHECK(admit(machine, claim).why == expected);
        machine.*field = Bytes::unknown();
        CHECK(admit(machine, claim).why == (expected == Reason::HostFloor ? Reason::UnknownRam : expected));
        CHECK(budget(machine, claim).admissible_pins == Bytes::unknown());
        machine.*field = Bytes::unbounded();
        CHECK(admit(machine, claim).ok);
    }
    machine.job_object = Bytes::known(100 * gib);
    machine.process_commit = -1;
    CHECK(admit(machine, claim).why == Reason::JobObject);
    machine = ample();
    machine.ram_avail = Bytes::known(6 * gib - 1);
    Policy policy;
    policy.floor = 0;
    CHECK(admit(machine, {}, policy).why == Reason::HostFloor);
    machine.ram_avail = Bytes::known(6 * gib);
    CHECK(admit(machine, {}, policy).ok);
    policy.floor = 7 * gib;
    CHECK(admit(machine, {}, policy).why == Reason::HostFloor);
    machine.ram_avail = Bytes::known(INT64_MAX);
    claim.pageable_new = INT64_MAX;
    CHECK(admit(machine, claim).why == Reason::HostFloor);
}

TEST(live_pin_uses_current_physical_room_and_warns_on_missing_budget) {
    auto machine = ample();
    Charges claim;
    claim.pins_new = gib;
    CHECK(admit(machine, claim).ok);
    machine.ram_avail = Bytes::known(2 * gib);
    CHECK(admit_pin(machine, claim).ok);
    machine.ram_avail = less(machine.ram_avail, 1);
    CHECK(admit_pin(machine, claim).why == Reason::PhysicalNow);
    machine.ram_avail = Bytes::unknown();
    CHECK(admit_pin(machine, claim).why == Reason::UnknownRam);
    machine.ram_avail = Bytes::known(10 * gib);
    machine.shared_budget = Bytes::unknown();
    CHECK(admit_pin(machine, claim).ok && !admit_pin(machine, claim).text.empty());
    machine.pin_override = gib - 1;
    CHECK(admit_pin(machine, claim).why == Reason::PinOverride);
    machine.shared_budget = Bytes::known(0);
    CHECK(admit_pin(machine, claim).why == Reason::ProcPinCap);
}

TEST(fleet_preserves_its_separate_reserve_and_explicit_capacity) {
    const auto none = Bytes::unbounded(), missing = Bytes::unknown(), zero = Bytes::known(0);
    const auto capacity = fleet_budget(Bytes::known(128 * gib), Bytes::known(64 * gib), 0, none);
    CHECK(capacity == Bytes::known(48 * gib));
    CHECK(fleet_budget(missing, none, 1024, none) == Bytes::known(gib));
    CHECK(fleet_budget(capacity, none, 1024, zero) == zero);
    CHECK(fleet_budget(capacity, missing, 0, none) == missing);
    CHECK(fleet_room(capacity, gib, none, gib) == Bytes::known(47 * gib));
    CHECK(fleet_room(capacity, gib, missing, gib) == missing);
    CHECK(fleet_room(capacity, gib, Bytes::known(9 * gib + 1), gib) == Bytes::known(1));
    CHECK(fleet_room(capacity, gib, Bytes::known(9 * gib), gib) == zero);
}

TEST(ppc_mailboxes_shared_sections_and_equal_pool_bounds) {
    const auto none = Bytes::unbounded(), missing = Bytes::unknown(), zero = Bytes::known(0);
    std::vector<RankCharges> ranks(2);
    for (auto& rank : ranks) {
        rank.c.pinned_now = gib;
        rank.c.lib_pinned = gib;
        rank.c.pins_new = 3 * gib;
        rank.c.pageable_new = 2 * gib;
        rank.proc_pin_cap = Bytes::known(6 * gib);
    }
    const auto avail = Bytes::known(19 * gib), limit = Bytes::known(13 * gib);
    const auto exact = admit_job(ranks, gib, limit, avail);
    CHECK(exact.ok && exact.max_equal_pool == Bytes::known(3 * gib));
    CHECK(admit_job(ranks, gib, less(limit, 1), avail).why == Reason::JobPinLimit);
    CHECK(admit_job(ranks, gib, limit, less(avail, 1)).why == Reason::HostFloor);
    CHECK(admit_job(ranks, gib, zero, avail).why == Reason::JobPinLimit);
    CHECK(admit_job(ranks, gib, missing, avail).why == Reason::JobPinLimit);
    CHECK(admit_job(ranks, gib, none, missing).why == Reason::UnknownRam);
    CHECK(admit_job(ranks, gib, none, zero).why == Reason::HostFloor);
    CHECK(admit_job(ranks, gib, none, none).ok);
    ++ranks.back().c.pins_new;
    auto refusal = admit_job(ranks, gib, limit, avail);
    CHECK(!refusal.ok && refusal.rank == 1 && refusal.why == Reason::ProcPinCap);
    ranks.back().proc_pin_cap = missing;
    CHECK(admit_job(ranks, gib, none, none).why == Reason::UnknownBudget);
    ranks.back().proc_pin_cap = zero;
    CHECK(admit_job(ranks, gib, none, none).max_equal_pool == zero);
    ranks.back().proc_pin_cap = none;
    CHECK(admit_job(ranks, gib, none, none).ok);
    CHECK(admit_job({}, 0, none, none).why == Reason::NoDevices);
    CHECK(job_default_limit(none, avail, 13 * gib) == zero);
    CHECK(job_default_limit(limit, none, 0) == limit);
    CHECK(job_default_limit(missing, avail, 0) == missing);
    CHECK(job_default_limit(limit, missing, 0) == missing);
    CHECK(job_default_limit(zero, none, 0) == zero);
}
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--refusals") {
        for (auto reason : {Reason::ProcPinCap, Reason::PinOverride, Reason::JobPinLimit, Reason::HostFloor,
                            Reason::Commit, Reason::JobObject, Reason::PhysicalNow, Reason::UnknownRam,
                            Reason::UnknownBudget, Reason::NoDevices}) {
            auto machine = ample();
            Charges claim;
            claim.pins_new = gib;
            switch (reason) {
            case Reason::ProcPinCap: machine.shared_budget = Bytes::known(0); break;
            case Reason::PinOverride: machine.pin_override = gib; break;
            case Reason::HostFloor: machine.ram_avail = Bytes::known(0); break;
            case Reason::Commit: machine.commit_avail = Bytes::unknown(); break;
            case Reason::JobObject: machine.job_object = Bytes::known(gib); machine.process_commit = -1; break;
            case Reason::PhysicalNow: machine.ram_avail = Bytes::known(gib); break;
            case Reason::UnknownRam: machine.ram_avail = Bytes::unknown(); break;
            case Reason::UnknownBudget: machine.shared_budget = Bytes::unknown(); break;
            case Reason::NoDevices: machine.visible = 0; break;
            case Reason::JobPinLimit: {
                const auto job = admit_job({{claim, Bytes::unbounded()}}, 0, Bytes::known(0), machine.ram_avail);
                if (job.why != reason) return 1;
                std::puts(refusal(reason, job.text).c_str());
                continue;
            }
            default: return 1;
            }
            const auto verdict = reason == Reason::PhysicalNow ? admit_pin(machine, claim) : admit(machine, claim);
            if (verdict.why != reason) return 1;
            std::puts(refusal(reason, verdict.text).c_str());
        }
        return 0;
    }
    return radtest::run_all(argc, argv);
}
