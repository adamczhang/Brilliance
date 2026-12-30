/* brt_live_cards_test.cpp -- the live card reading (win/brt/live_cards.h), with no GPU.
 *
 * live_cards_*  read_live_cards against a fake probe that answers as the runtime would: per-thread
 *               current device, a HIP free figure only for the current device, DXGI per device.
 *               Matching by PCI bus, the room rule, the device switch and its restoration, every
 *               failure closed and nothing partial.
 * host_*        the same reading behind a LiveSource, through Host::admit_live on a fake platform:
 *               what the host grants or refuses on it.
 * No device, no environment, no machine reading: every figure is built by hand.
 */
#include "rad_test.h"
#include "brt/brt.h"
#include "brt/device_snapshot.h"
#include "brt/live_cards.h"
#include "brt/native_card.h"
#include "brt/alloc_dxgi.h"
#include "brt/card_attempt_monitor.h"
#include "brt/card_granule.h"
#include "plugin/registry.h"
#include <thread>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace brt = brl::brt;
using rad::hb::Bytes;

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
constexpr std::uint64_t kI64Max = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());

Bytes known(std::uint64_t v) { return Bytes::known(static_cast<std::int64_t>(v)); }
brt::HipMemInfo hip(std::uint64_t free_bytes, std::uint64_t total = 32 * kGiB) { return {true, free_bytes, total}; }
brt::DxgiLocal dx(std::uint64_t budget, std::uint64_t usage) { return {true, budget, usage}; }

brt::CaptureAsk ask(std::vector<int> cards, std::uint64_t id = 7, std::uint64_t epoch = 3) {
    brt::CaptureAsk a;
    a.ticket.id = id;
    a.ticket.epoch = epoch;
    a.cards = std::move(cards);
    return a;
}

struct FakeDevice {
    std::string     address;
    brt::HipMemInfo hip;
    brt::DxgiLocal  dx;
};

/* The runtime as the adapter sees it. hip_mem_info_current answers for the CURRENT device, so a
 * sample taken without the right switch reads another card's figure, as hipMemGetInfo would. */
struct FakeProbe final : brt::CardProbe {
    std::vector<FakeDevice>  devices;
    int                      current = 0;
    std::vector<std::string> log;
    int lists = 0, gets = 0, sets = 0, hip_samples = 0, dx_samples = 0;

    bool        list_fails = false;
    bool        get_fails = false;
    int         get_reads_as = -2;    /* != -2: current_device answers this whatever is current */
    int         set_refused_for = -1; /* set_current_device(d) fails and changes nothing */
    int         set_lands_for = -1;   /* set_current_device(d) answers true and lands on set_lands_on */
    int         set_lands_on = -1;
    std::string throw_at;             /* "list", "get", "set", "hip", "dx" */
    int         throw_device = -1;    /* for "set", "hip", "dx": only on this device; -1 any */

    bool list_devices(std::vector<std::string>* pci, std::string* why) override {
        log.push_back("list");
        ++lists;
        if (throw_at == "list") throw std::runtime_error("fake list threw");
        if (list_fails) {
            *why = "fake list failed";
            return false;
        }
        pci->clear();
        for (const auto& d : devices) pci->push_back(d.address);
        return true;
    }
    bool current_device(int* device, std::string* why) override {
        log.push_back("get");
        ++gets;
        if (throw_at == "get") throw std::runtime_error("fake get threw");
        if (get_fails) {
            *why = "fake get failed";
            return false;
        }
        *device = get_reads_as != -2 ? get_reads_as : current;
        return true;
    }
    bool set_current_device(int device, std::string* why) override {
        log.push_back("set:" + std::to_string(device));
        ++sets;
        if (throw_at == "set" && (throw_device < 0 || throw_device == device)) throw std::runtime_error("fake set threw");
        if (device == set_refused_for) {
            *why = "fake set refused";
            return false;
        }
        if (device < 0 || device >= static_cast<int>(devices.size())) {
            *why = "no such device";
            return false;
        }
        current = device == set_lands_for ? set_lands_on : device;
        return true;
    }
    brt::HipMemInfo hip_mem_info_current() override {
        log.push_back("hip@" + std::to_string(current));
        ++hip_samples;
        if (throw_at == "hip_nonstd") throw 7;
        if (throw_at == "hip" && (throw_device < 0 || throw_device == current)) throw std::runtime_error("fake hip threw");
        return devices.at(static_cast<std::size_t>(current)).hip;
    }
    brt::DxgiLocal dxgi_local(int device) override {
        log.push_back("dx:" + std::to_string(device));
        ++dx_samples;
        if (throw_at == "dx" && (throw_device < 0 || throw_device == device)) throw std::runtime_error("fake dx threw");
        return devices.at(static_cast<std::size_t>(device)).dx;
    }
};

/* Four cards as the test machine lists them (buses 3, 9, 32 and 34 in hex), each with its own
 * figures, so a card read from the wrong device shows. HIP is the lower source on every card. */
FakeProbe four_cards() {
    FakeProbe p;
    p.devices = {
        {"0000:03:00.0", hip(10 * kGiB), dx(31 * kGiB, 1 * kGiB)},
        {"0000:09:00.0", hip(11 * kGiB), dx(31 * kGiB, 1 * kGiB)},
        {"0000:20:00.0", hip(12 * kGiB), dx(31 * kGiB, 1 * kGiB)},
        {"0000:22:00.0", hip(13 * kGiB), dx(31 * kGiB, 1 * kGiB)},
    };
    p.current = 0;
    return p;
}

FakeProbe one_card(brt::HipMemInfo h, brt::DxgiLocal d) {
    FakeProbe p;
    p.devices = {{"0000:03:00.0", h, d}};
    return p;
}

/* A reading that must not survive a failure: filled before the call. */
brt::LiveCards stale() {
    brt::LiveCards c;
    c.ticket = {99, 99};
    c.cards = {{3, Bytes::known(1)}};
    return c;
}

bool empty_reading(const brt::LiveCards& c) { return c.ticket.id == 0 && c.ticket.epoch == 0 && c.cards.empty(); }

/* Reads one card's room, expecting success. */
Bytes room_of(brt::HipMemInfo h, brt::DxgiLocal d) {
    FakeProbe p = one_card(h, d);
    brt::LiveCards out;
    std::string why;
    if (!brt::read_live_cards(p, ask({3}), &out, &why) || out.cards.size() != 1) return Bytes{rad::hb::State::Known, -1};
    return out.cards[0].vram_free;
}

/* ------------------------------------------------------------------ matching and the answer */

TEST(live_cards_one_card_current_reads_the_lower_figure_without_a_switch) {
    FakeProbe p = one_card(hip(10 * kGiB), dx(20 * kGiB, 5 * kGiB));
    brt::LiveCards out;
    std::string why;
    brt::CardReadTrace t;
    REQUIRE(brt::read_live_cards(p, ask({3}, 41, 6), &out, &why, &t));
    CHECK(out.ticket == (brt::CaptureTicket{41, 6}));
    REQUIRE_EQ(out.cards.size(), std::size_t{1});
    CHECK_EQ(out.cards[0].card, 3);
    CHECK(out.cards[0].vram_free == known(10 * kGiB));   /* HIP 10 against DXGI 15 */
    CHECK_EQ(t.original_device, 0);
    CHECK_EQ(t.switches, 0);
    CHECK_EQ(t.restores, 0);
    CHECK(!t.restore_failed);
    CHECK_EQ(p.sets, 0);
    CHECK(t.devices == std::vector<int>{0});
}

TEST(live_cards_dxgi_room_lower_than_hip_free_wins) {
    CHECK(room_of(hip(10 * kGiB), dx(12 * kGiB, 4 * kGiB)) == known(8 * kGiB));
    CHECK(room_of(hip(10 * kGiB), dx(20 * kGiB, 10 * kGiB)) == known(10 * kGiB));   /* equal */
}

namespace alloc_dxgi = brt::alloc_dxgi;

// Replay process counters, holding the last pair until the virtual deadline.
struct AllocReadings {
    using Time = std::chrono::steady_clock::time_point;
    std::vector<alloc_dxgi::Usage> samples;
    std::size_t reads = 0;
    Time at{};
    Time now() const { return at; }
    void sleep_until(Time t) { at = t; }
    alloc_dxgi::Usage read() {
        ++reads;
        return reads <= samples.size() ? samples[reads - 1] : samples.back();
    }
};

TEST(alloc_dxgi_small_missing_and_local_readings_do_not_wait) {
    constexpr std::int64_t size = 512LL << 20;
    AllocReadings p{{{size / 2, 0}}};
    CHECK(!alloc_dxgi::possible_spill(p, size - 1, {0, 0}));
    CHECK(!alloc_dxgi::possible_spill(p, size, {-1, 0}));
    CHECK(!alloc_dxgi::possible_spill(p, size, {0, -1}));
    CHECK_EQ(p.reads, 0u);
    CHECK(!alloc_dxgi::possible_spill(p, size, {0, 0}));
    CHECK_EQ(p.reads, 1u);
    CHECK(p.at == AllocReadings::Time{});
}

TEST(alloc_dxgi_waits_for_late_local_even_after_a_shared_jump) {
    constexpr auto half = alloc_dxgi::kMinBytes / 2;
    AllocReadings p{{{0, half}, {half, half}}};
    CHECK(!alloc_dxgi::possible_spill(p, 2 * half, {0, 0}));
    CHECK_EQ(p.reads, 2u);
    CHECK(p.at > AllocReadings::Time{});
    CHECK(p.at < AllocReadings::Time{} + std::chrono::milliseconds(200));
}

TEST(alloc_dxgi_only_shared_growth_of_at_least_half_at_deadline_warns) {
    constexpr std::int64_t size = (2447LL << 20) + 1;
    constexpr alloc_dxgi::Usage before{10LL << 30, 7LL << 30};
    AllocReadings p{{before, {before.local + size / 2, before.non_local + size / 2 + 1}}};
    const auto delta = alloc_dxgi::possible_spill(p, size, before);
    REQUIRE(delta.has_value());
    CHECK_EQ(delta->local, size / 2);
    CHECK_EQ(delta->non_local, size / 2 + 1);
    CHECK(p.at == AllocReadings::Time{} + std::chrono::milliseconds(200));
    AllocReadings ambiguous{{{before.local, before.non_local + size / 2}}};
    CHECK(!alloc_dxgi::possible_spill(ambiguous, size, before));
    AllocReadings rounded{{{before.local, before.non_local + (2448LL << 20)}}};
    CHECK(alloc_dxgi::possible_spill(rounded, size, before).has_value());
}

TEST(alloc_dxgi_drops_missing_shrinking_or_conflicting_samples) {
    constexpr auto size = alloc_dxgi::kMinBytes;
    constexpr alloc_dxgi::Usage before{100, 200}, early{110, 200 + size / 2};
    for (auto last : std::vector<alloc_dxgi::Usage>{
             {-1, early.non_local}, {early.local, -1}, {99, early.non_local},
             {109, early.non_local}, {early.local, early.non_local - 1},
             {before.local + size / 2, early.non_local}, {early.local, 200 + 2 * size}}) {
        AllocReadings p{{early, last}};
        CHECK(!alloc_dxgi::possible_spill(p, size, before));
        CHECK_EQ(p.reads, 2u);
    }
}

TEST(live_cards_bus_is_hex_and_never_an_ordinal) {
    FakeProbe p = four_cards();
    /* A decoy on bus 0x32 (50): pci-bus:32 is "20" in the address, never "32" and never ordinal 32. */
    p.devices.push_back({"0000:32:00.0", hip(1 * kGiB), dx(31 * kGiB, 1 * kGiB)});
    brt::LiveCards out;
    std::string why;
    brt::CardReadTrace t;
    REQUIRE(brt::read_live_cards(p, ask({32}), &out, &why, &t));
    REQUIRE_EQ(out.cards.size(), std::size_t{1});
    CHECK_EQ(out.cards[0].card, 32);
    CHECK(out.cards[0].vram_free == known(12 * kGiB));
    CHECK(t.devices == std::vector<int>{2});
    /* pci-bus:2 is not ordinal 2: no device sits on bus 2. */
    CHECK(!brt::read_live_cards(p, ask({2}), &out, &why));
    CHECK(has(why, "pci-bus:2 is named by none") && has(why, "never read by ordinal"));
    CHECK(empty_reading(out));
}

TEST(live_cards_answer_follows_the_ask_not_the_device_order) {
    FakeProbe p = four_cards();
    /* The runtime lists the cards in another order than their buses. */
    std::swap(p.devices[0], p.devices[3]);   /* ordinal 0 is bus 34, ordinal 3 is bus 3 */
    p.current = 1;
    brt::LiveCards out;
    std::string why;
    brt::CardReadTrace t;
    REQUIRE(brt::read_live_cards(p, ask({34, 3, 9}), &out, &why, &t));
    REQUIRE_EQ(out.cards.size(), std::size_t{3});
    CHECK_EQ(out.cards[0].card, 34);
    CHECK(out.cards[0].vram_free == known(13 * kGiB));
    CHECK_EQ(out.cards[1].card, 3);
    CHECK(out.cards[1].vram_free == known(10 * kGiB));
    CHECK_EQ(out.cards[2].card, 9);
    CHECK(out.cards[2].vram_free == known(11 * kGiB));
    CHECK(t.devices == (std::vector<int>{0, 3, 1}));
    CHECK_EQ(p.current, 1);
}

TEST(live_cards_switch_is_restored_after_each_card) {
    FakeProbe p = four_cards();
    p.current = 1;   /* bus 9 is current */
    brt::LiveCards out;
    std::string why;
    brt::CardReadTrace t;
    REQUIRE(brt::read_live_cards(p, ask({3, 9, 32}), &out, &why, &t));
    CHECK_EQ(p.current, 1);
    CHECK_EQ(t.original_device, 1);
    CHECK_EQ(t.switches, 2);
    CHECK_EQ(t.restores, 2);
    CHECK(!t.restore_failed);
    /* Each HIP sample on its own card, each switch verified and restored before the next card. */
    const std::vector<std::string> want = {"list", "get",
                                           "dx:0", "set:0", "get", "hip@0", "set:1", "get",
                                           "dx:1", "hip@1",
                                           "dx:2", "set:2", "get", "hip@2", "set:1", "get"};
    CHECK(p.log == want);
    CHECK(out.cards[0].vram_free == known(10 * kGiB));
    CHECK(out.cards[1].vram_free == known(11 * kGiB));
    CHECK(out.cards[2].vram_free == known(12 * kGiB));
}

TEST(live_cards_only_asked_cards_are_read) {
    FakeProbe p = four_cards();
    brt::LiveCards out;
    std::string why;
    REQUIRE(brt::read_live_cards(p, ask({9}), &out, &why));
    REQUIRE_EQ(out.cards.size(), std::size_t{1});
    CHECK_EQ(out.cards[0].card, 9);
    CHECK_EQ(p.dx_samples, 1);
    CHECK_EQ(p.hip_samples, 1);
    for (const auto& line : p.log) CHECK(line != "dx:0" && line != "dx:2" && line != "dx:3" && line != "set:2");
}

/* ------------------------------------------------------------------ the room rule */

TEST(live_cards_spent_or_overdrawn_budget_is_known_zero) {
    CHECK(room_of(hip(10 * kGiB), dx(20 * kGiB, 20 * kGiB)) == known(0));         /* spent */
    CHECK(room_of(hip(10 * kGiB), dx(20 * kGiB, 21 * kGiB)) == known(0));         /* overdrawn */
    CHECK(room_of(brt::HipMemInfo{}, dx(20 * kGiB, 25 * kGiB)) == known(0));      /* HIP silent */
    CHECK(room_of(hip(32 * kGiB, 32 * kGiB), dx(1, kI64Max)) == known(0));        /* far over */
    /* HIP's own 0 free is a reading too. */
    CHECK(room_of(hip(0), dx(20 * kGiB, 1 * kGiB)) == known(0));
}

TEST(live_cards_zero_budget_is_no_figure) {
    /* card_has_room uses DXGI only with a budget above 0. */
    CHECK(room_of(hip(10 * kGiB), dx(0, 0)) == known(10 * kGiB));
    CHECK(room_of(hip(10 * kGiB), dx(0, 5 * kGiB)) == known(10 * kGiB));
    CHECK(room_of(brt::HipMemInfo{}, dx(0, 0)) == Bytes::unknown());
}

TEST(live_cards_mixed_and_missing_sources) {
    CHECK(room_of(brt::HipMemInfo{}, dx(20 * kGiB, 5 * kGiB)) == known(15 * kGiB));   /* DXGI only */
    CHECK(room_of(hip(10 * kGiB), brt::DxgiLocal{}) == known(10 * kGiB));             /* HIP only */
    /* Neither: Unknown, never 0 and never room. The read itself succeeds, so the host names it. */
    FakeProbe p = one_card(brt::HipMemInfo{}, brt::DxgiLocal{});
    brt::LiveCards out;
    std::string why;
    REQUIRE(brt::read_live_cards(p, ask({3}), &out, &why));
    REQUIRE_EQ(out.cards.size(), std::size_t{1});
    CHECK(out.cards[0].vram_free == Bytes::unknown());
    /* A source that did not answer is absent, whatever figures it carries. */
    brt::HipMemInfo silent_hip{false, 1, 0};
    brt::DxgiLocal silent_dx{false, 0, kI64Max + 1};
    CHECK(room_of(silent_hip, dx(20 * kGiB, 4 * kGiB)) == known(16 * kGiB));
    CHECK(room_of(hip(3 * kGiB), silent_dx) == known(3 * kGiB));
    /* Different cards, different sources, one read. */
    FakeProbe q = four_cards();
    q.devices[1].hip = brt::HipMemInfo{};
    q.devices[2].dx = brt::DxgiLocal{};
    q.devices[3].hip = brt::HipMemInfo{};
    q.devices[3].dx = brt::DxgiLocal{};
    REQUIRE(brt::read_live_cards(q, ask({3, 9, 32, 34}), &out, &why));
    REQUIRE_EQ(out.cards.size(), std::size_t{4});
    CHECK(out.cards[0].vram_free == known(10 * kGiB));
    CHECK(out.cards[1].vram_free == known(30 * kGiB));
    CHECK(out.cards[2].vram_free == known(12 * kGiB));
    CHECK(out.cards[3].vram_free == Bytes::unknown());
}

TEST(live_cards_integer_limits) {
    std::string why;
    Bytes r;
    /* The largest figures that fit are read as they are. */
    CHECK(brt::live_card_room(hip(kI64Max, kI64Max), brt::DxgiLocal{}, &r, &why) && r == known(kI64Max));
    CHECK(brt::live_card_room(brt::HipMemInfo{}, dx(kI64Max, 0), &r, &why) && r == known(kI64Max));
    CHECK(brt::live_card_room(brt::HipMemInfo{}, dx(kI64Max, kI64Max - 1), &r, &why) && r == known(1));
    /* Past a signed 64-bit count is malformed, never wrapped. */
    CHECK(!brt::live_card_room(hip(kI64Max + 1, kI64Max + 1), brt::DxgiLocal{}, &r, &why));
    CHECK(has(why, "signed 64-bit"));
    CHECK(!brt::live_card_room(hip(1, kI64Max + 1), brt::DxgiLocal{}, &r, &why));
    CHECK(!brt::live_card_room(brt::HipMemInfo{}, dx(kI64Max + 1, 0), &r, &why));
    CHECK(!brt::live_card_room(brt::HipMemInfo{}, dx(1 * kGiB, ~std::uint64_t{0}), &r, &why));
    /* HIP's figures must agree with each other. */
    CHECK(!brt::live_card_room(hip(33 * kGiB, 32 * kGiB), brt::DxgiLocal{}, &r, &why));
    CHECK(has(why, "free of"));
    CHECK(!brt::live_card_room(hip(0, 0), brt::DxgiLocal{}, &r, &why));
    CHECK(has(why, "total 0"));
    CHECK(!brt::live_card_room(hip(1, 1), dx(1, 1), nullptr, &why));
    /* A malformed figure fails the whole read, and nothing partial is left. */
    FakeProbe p = four_cards();
    p.devices[2].hip = hip(kI64Max + 1, kI64Max + 1);
    brt::LiveCards out = stale();
    CHECK(!brt::read_live_cards(p, ask({3, 32}), &out, &why));
    CHECK(has(why, "pci-bus:32 (device 2)") && has(why, "signed 64-bit"));
    CHECK(empty_reading(out));
    CHECK_EQ(p.current, 0);
}

/* The startup readings are also exact bytes. Exercise the same private type without
 * linking dispatch or registering another static test object. */
void check_startup_device_snapshot() {
    using brl::brt::BrtDeviceSnapshot;
    using Backing = BrtDeviceSnapshot::KvBacking;
    using Status = BrtDeviceSnapshot::Status;

    /* Synthetic dense layout: 17.72 GiB ordinary live, 28.49 GiB in the two pools.
     * The KV figure is committed backing alone, even if the reservation is much larger. */
    constexpr BrtDeviceSnapshot dense{
        {18144 * kMiB, 73, 12 * kGiB}, {7, 0, 29 * kGiB}, {0, 17 * kGiB, 11766 * kMiB, Backing::Elastic}
    };
    const auto pools = dense.checked_pools();
    CHECK(pools.status == Status::Known);
    CHECK_EQ(pools.bytes, 29174 * static_cast<std::int64_t>(kMiB));
    CHECK(pools.bytes > dense.process.ordinary_live);
    CHECK_EQ(dense.process.allocations_since_start, 73);
    CHECK_EQ(std::string(dense.pools.kv_kind()), std::string("elastic"));

    /* Fixed KV is ordinary. Another engine's VMem must neither pad nor invalidate this rank. */
    BrtDeviceSnapshot fixed{{4097, 10, 0}, {8, 2, 4096}, {1, 3071, 1025, Backing::Ordinary}};
    CHECK(fixed.checked_pools().status == Status::Known);
    CHECK_EQ(fixed.checked_pools().bytes, 4096);
    CHECK_EQ(std::string(fixed.pools.kv_kind()), std::string("ordinary"));
    fixed.process.vmem_committed = INT64_MAX;
    CHECK_EQ(fixed.checked_pools().bytes, 4096);
    fixed.process.ordinary_live = 4095;
    CHECK(fixed.checked_pools().status == Status::Mismatch);

    auto skew = dense;
    skew.card.tracked = pools.bytes - 1;
    CHECK(skew.checked_pools().status == Status::Mismatch);
    CHECK(skew.checked_pools().bytes < 0);
    CHECK(has(skew.checked_pools().problem(), "mismatch"));
    skew = dense;
    skew.process.vmem_committed = dense.pools.kv_committed - 1;
    CHECK(skew.checked_pools().status == Status::Mismatch);
    skew = dense;
    skew.process.ordinary_live = dense.pools.weights_committed - 1;
    CHECK(skew.checked_pools().status == Status::Mismatch);
    skew = dense;
    skew.process.allocations_since_start = 0;
    CHECK(skew.checked_pools().status == Status::Mismatch);

    /* Zero live bytes with historical allocations is valid. Missing readings are not zero. */
    BrtDeviceSnapshot zero{{0, 9, 0}, {1, 0, 0}, {0, 0, 0, Backing::Elastic}};
    CHECK_EQ(zero.checked_pools().bytes, 0);
    auto missing = dense;
    for (auto* field : {&missing.process.ordinary_live, &missing.process.allocations_since_start,
                        &missing.process.vmem_committed, &missing.card.tracked,
                        &missing.pools.weights_committed, &missing.pools.kv_committed}) {
        missing = dense;
        *field = -1;
        CHECK(missing.checked_pools().status == Status::Unknown);
        CHECK(missing.checked_pools().bytes < 0);
    }
    missing = dense;
    missing.card.owner = 0;
    CHECK(missing.checked_pools().status == Status::Unknown);
    missing = dense;
    missing.pools.backing = Backing::Unknown;
    CHECK(missing.checked_pools().status == Status::Unknown);

    BrtDeviceSnapshot limit{{INT64_MAX, 2, 1}, {1, 0, INT64_MAX}, {0, INT64_MAX - 1, 1, Backing::Elastic}};
    CHECK_EQ(limit.checked_pools().bytes, INT64_MAX);
    limit.pools.weights_committed = INT64_MAX;
    CHECK(limit.checked_pools().status == Status::Overflow);
    CHECK(limit.checked_pools().bytes < 0);
    CHECK(has(limit.checked_pools().problem(), "overflow"));
}

TEST(live_cards_no_allocation_rounding) {
    /* The room is read to the byte: the 2 MiB unit belongs to each allocation (card_has_room). */
    CHECK(room_of(hip(3 * kMiB + 1), brt::DxgiLocal{}) == known(3 * kMiB + 1));
    CHECK(room_of(brt::HipMemInfo{}, dx(2 * kMiB + 7, 2 * kMiB)) == known(7));
    CHECK(room_of(hip(1), dx(31 * kGiB, 1 * kGiB)) == known(1));
    check_startup_device_snapshot();
}

/* ------------------------------------------------------------------ addresses that fail closed */

TEST(live_cards_malformed_or_missing_addresses_fail_closed) {
    const std::vector<std::string> bad = {"", "0000:03:00", "0000:03:00.8", "03:00.0", "0000-03-00.0",
                                          "0000:3:00.0", "0000:03:00.0 ", "0000:0g:00.0", "garbage"};
    for (const auto& a : bad) {
        FakeProbe p = four_cards();
        p.devices[3].address = a;   /* an unasked device: it could still be bus 3 */
        brt::LiveCards out = stale();
        std::string why;
        CHECK(!brt::read_live_cards(p, ask({3}), &out, &why));
        CHECK(has(why, "device 3") && has(why, "could be any asked card"));
        CHECK(empty_reading(out));
        CHECK_EQ(p.sets, 0);
        CHECK_EQ(p.hip_samples + p.dx_samples, 0);
    }
    /* Upper-case hex is the same address (read_card reads it so). */
    FakeProbe p = four_cards();
    p.devices[2].address = "0000:2A:00.0";
    brt::LiveCards out;
    std::string why;
    REQUIRE(brt::read_live_cards(p, ask({42}), &out, &why));
    CHECK(out.cards[0].vram_free == known(12 * kGiB));
}

TEST(live_cards_other_domain_is_never_pci_bus) {
    FakeProbe p = four_cards();
    p.devices[0].address = "0001:03:00.0";   /* bus 3 of domain 1 is not pci-bus:3 */
    brt::LiveCards out;
    std::string why;
    CHECK(!brt::read_live_cards(p, ask({3}), &out, &why));
    CHECK(has(why, "pci-bus:3 is named by none"));
    /* A domain-1 device is passed over, not ambiguous with domain 0's bus. */
    p.devices.push_back({"0000:03:00.0", hip(5 * kGiB), dx(31 * kGiB, 1 * kGiB)});
    REQUIRE(brt::read_live_cards(p, ask({3, 9}), &out, &why));
    CHECK(out.cards[0].vram_free == known(5 * kGiB));
    CHECK(out.cards[1].vram_free == known(11 * kGiB));
}

TEST(live_cards_duplicate_or_shared_bus_is_ambiguous) {
    FakeProbe p = four_cards();
    p.devices[3].address = "0000:03:00.0";   /* the same address twice */
    brt::LiveCards out = stale();
    std::string why;
    CHECK(!brt::read_live_cards(p, ask({3}), &out, &why));
    CHECK(has(why, "device 0 (0000:03:00.0), device 3 (0000:03:00.0)") && has(why, "ambiguous"));
    CHECK(empty_reading(out));
    CHECK_EQ(p.sets, 0);
    /* Two functions on one bus. */
    p.devices[3].address = "0000:03:00.1";
    CHECK(!brt::read_live_cards(p, ask({9, 3}), &out, &why));
    CHECK(has(why, "ambiguous"));
    CHECK_EQ(p.hip_samples, 0);   /* decided before any card is sampled */
    /* A bus nobody asked for may be shared: only asked cards must be unique. */
    p.devices[3].address = "0000:09:00.1";
    CHECK(!brt::read_live_cards(p, ask({9}), &out, &why));
    REQUIRE(brt::read_live_cards(p, ask({3, 32}), &out, &why));
    CHECK_EQ(out.cards.size(), std::size_t{2});
}

/* ------------------------------------------------------------------ bad input */

TEST(live_cards_bad_ask_reads_nothing) {
    const std::vector<brt::CaptureAsk> asks = {ask({3}, 0), ask({-1}), ask({256}), ask({3, 9, 3}),
                                               ask({std::numeric_limits<int>::min()})};
    for (const auto& a : asks) {
        FakeProbe p = four_cards();
        brt::LiveCards out = stale();
        std::string why;
        CHECK(!brt::read_live_cards(p, a, &out, &why));
        CHECK(!why.empty());
        CHECK(empty_reading(out));
        CHECK(p.log.empty());
    }
    FakeProbe p = four_cards();
    std::string why;
    CHECK(!brt::read_live_cards(p, ask({3}), nullptr, &why));
    CHECK(has(why, "no place"));
    CHECK(p.log.empty());
    /* No *why to fill is not a crash. */
    brt::LiveCards out;
    CHECK(!brt::read_live_cards(p, ask({3}, 0), &out, nullptr));
    CHECK(brt::read_live_cards(p, ask({3}), &out, nullptr));
}

TEST(live_cards_empty_ask_touches_no_device) {
    FakeProbe p = four_cards();
    brt::LiveCards out = stale();
    std::string why;
    REQUIRE(brt::read_live_cards(p, ask({}, 12, 4), &out, &why));
    CHECK(out.ticket == (brt::CaptureTicket{12, 4}));
    CHECK(out.cards.empty());
    CHECK(p.log.empty());
}

/* ------------------------------------------------------------------ the device switch */

TEST(live_cards_failed_or_unverified_switch_fails_closed_and_restores) {
    {   /* refused */
        FakeProbe p = four_cards();
        p.set_refused_for = 2;
        brt::LiveCards out = stale();
        std::string why;
        brt::CardReadTrace t;
        CHECK(!brt::read_live_cards(p, ask({3, 32}), &out, &why, &t));
        CHECK(has(why, "switching to pci-bus:32 (device 2) failed: fake set refused"));
        CHECK(empty_reading(out));
        CHECK_EQ(p.current, 0);
        CHECK(!t.restore_failed);
        CHECK_EQ(t.switches, 1);
        CHECK_EQ(t.restores, 1);
    }
    {   /* answered true, landed elsewhere: nothing is sampled on the wrong card */
        FakeProbe p = four_cards();
        p.set_lands_for = 2;
        p.set_lands_on = 3;
        brt::LiveCards out = stale();
        std::string why;
        brt::CardReadTrace t;
        CHECK(!brt::read_live_cards(p, ask({32}), &out, &why, &t));
        CHECK(has(why, "did not take") && has(why, "reads device 3"));
        CHECK_EQ(p.hip_samples, 0);
        CHECK_EQ(p.current, 0);
        CHECK(!t.restore_failed);
        CHECK(empty_reading(out));
    }
}

TEST(live_cards_failed_restore_fails_closed_and_reports_it) {
    {   /* setting it back is refused */
        FakeProbe p = four_cards();
        p.set_refused_for = 0;   /* the original */
        brt::LiveCards out = stale();
        std::string why;
        brt::CardReadTrace t;
        CHECK(!brt::read_live_cards(p, ask({9}), &out, &why, &t));
        CHECK(t.restore_failed);
        CHECK(has(why, "pci-bus:9 (device 1) was sampled") && has(why, "could not be restored to device 0") &&
              has(why, "now unknown"));
        CHECK(empty_reading(out));   /* every card was read, and still nothing is given */
        CHECK(t.devices.empty());
    }
    {   /* set back answers true and lands elsewhere */
        FakeProbe p = four_cards();
        p.set_lands_for = 0;
        p.set_lands_on = 2;
        brt::LiveCards out = stale();
        std::string why;
        brt::CardReadTrace t;
        CHECK(!brt::read_live_cards(p, ask({9, 32}), &out, &why, &t));
        CHECK(t.restore_failed);
        CHECK(has(why, "reads back as device 2"));
        CHECK_EQ(t.switches, 1);   /* the second card is never reached */
        CHECK(empty_reading(out));
    }
    {   /* both the switch and its restoration fail */
        FakeProbe p = four_cards();
        p.set_lands_for = 1;
        p.set_lands_on = 3;
        p.set_refused_for = 0;
        brt::LiveCards out = stale();
        std::string why;
        brt::CardReadTrace t;
        CHECK(!brt::read_live_cards(p, ask({9}), &out, &why, &t));
        CHECK(has(why, "did not take") && has(why, "could not be restored"));
        CHECK(t.restore_failed);
        CHECK_EQ(t.restores, 1);   /* one attempt, reported, not retried */
    }
}

TEST(live_cards_current_device_unreadable_or_out_of_range) {
    for (int reads_as : {-1, 4, 1000}) {
        FakeProbe p = four_cards();
        p.get_reads_as = reads_as;
        brt::LiveCards out = stale();
        std::string why;
        brt::CardReadTrace t;
        CHECK(!brt::read_live_cards(p, ask({9}), &out, &why, &t));
        CHECK(has(why, "not one of the 4 listed"));
        CHECK_EQ(p.sets, 0);
        CHECK_EQ(p.hip_samples + p.dx_samples, 0);
        CHECK(empty_reading(out));
        CHECK_EQ(t.original_device, -1);
    }
    FakeProbe p = four_cards();
    p.get_fails = true;
    brt::LiveCards out = stale();
    std::string why;
    CHECK(!brt::read_live_cards(p, ask({3}), &out, &why));
    CHECK(has(why, "could not be read: fake get failed") && has(why, "nothing is switched or sampled"));
    CHECK_EQ(p.sets, 0);
    CHECK(empty_reading(out));
}

TEST(live_cards_listing_failures) {
    {
        FakeProbe p = four_cards();
        p.list_fails = true;
        brt::LiveCards out = stale();
        std::string why;
        CHECK(!brt::read_live_cards(p, ask({3}), &out, &why));
        CHECK(has(why, "device list could not be read: fake list failed"));
        CHECK(empty_reading(out));
    }
    {
        FakeProbe p;
        brt::LiveCards out = stale();
        std::string why;
        CHECK(!brt::read_live_cards(p, ask({3}), &out, &why));
        CHECK(has(why, "lists no device"));
        CHECK(empty_reading(out));
        CHECK_EQ(p.gets, 0);
    }
}

TEST(live_cards_exceptions_restore_and_fail) {
    for (const char* where : {"list", "get", "dx", "hip", "set"}) {
        FakeProbe p = four_cards();
        p.throw_at = where;
        p.throw_device = std::string(where) == "list" || std::string(where) == "get" ? -1 : 1;
        brt::LiveCards out = stale();
        std::string why;
        brt::CardReadTrace t;
        CHECK(!brt::read_live_cards(p, ask({3, 9}), &out, &why, &t));
        CHECK(has(why, "threw: fake"));
        CHECK(empty_reading(out));
        CHECK_EQ(p.current, 0);   /* restored whenever a switch was outstanding */
        CHECK(!t.restore_failed);
        CHECK_EQ(t.switches, t.restores);
    }
    {   /* Even an exception with no message restores the calling thread's selection. */
        FakeProbe p = four_cards();
        p.throw_at = "hip_nonstd";
        brt::LiveCards out = stale();
        std::string why;
        brt::CardReadTrace t;
        CHECK(!brt::read_live_cards(p, ask({9}), &out, &why, &t));
        CHECK_EQ(t.switches, 1);
        CHECK_EQ(t.restores, 1);
        CHECK(!t.restore_failed && p.current == 0);
        CHECK(empty_reading(out));
    }
    {   /* the restoration itself throws */
        FakeProbe p = four_cards();
        p.throw_at = "set";
        p.throw_device = 0;
        brt::LiveCards out = stale();
        std::string why;
        brt::CardReadTrace t;
        CHECK(!brt::read_live_cards(p, ask({9}), &out, &why, &t));
        CHECK(t.restore_failed);
        CHECK(has(why, "restoring it threw: fake set threw"));
        CHECK(empty_reading(out));
    }
    {   /* HIP throws on the switched card and the restoration is refused */
        FakeProbe p = four_cards();
        p.throw_at = "hip";
        p.throw_device = 1;
        p.set_refused_for = 0;
        brt::LiveCards out = stale();
        std::string why;
        brt::CardReadTrace t;
        CHECK(!brt::read_live_cards(p, ask({9}), &out, &why, &t));
        CHECK(has(why, "threw: fake hip threw") && has(why, "now unknown"));
        CHECK(t.restore_failed);
        CHECK(empty_reading(out));
    }
}

TEST(live_cards_failure_leaves_no_partial_reading) {
    /* The third card fails after two were read: none is given. */
    FakeProbe p = four_cards();
    p.devices[2].dx = dx(kI64Max + 1, 0);
    brt::LiveCards out = stale();
    std::string why;
    brt::CardReadTrace t;
    CHECK(!brt::read_live_cards(p, ask({3, 9, 32, 34}), &out, &why, &t));
    CHECK(empty_reading(out));
    CHECK(t.devices.empty());
    CHECK_EQ(p.current, 0);
}

TEST(live_cards_fresh_on_every_request) {
    FakeProbe p = four_cards();
    brt::LiveCards out;
    std::string why;
    REQUIRE(brt::read_live_cards(p, ask({9}, 1, 1), &out, &why));
    CHECK(out.cards[0].vram_free == known(11 * kGiB));
    CHECK_EQ(p.lists, 1);
    /* The figures move and the runtime reorders its list: the next request sees both. */
    p.devices[1].hip = hip(2 * kGiB);
    std::swap(p.devices[1], p.devices[3]);
    REQUIRE(brt::read_live_cards(p, ask({9}, 2, 1), &out, &why));
    CHECK(out.ticket == (brt::CaptureTicket{2, 1}));
    CHECK(out.cards[0].vram_free == known(2 * kGiB));
    CHECK_EQ(p.lists, 2);
    CHECK_EQ(p.hip_samples, 2);
    /* A card that has gone is not answered from the last reading. */
    p.devices.pop_back();
    CHECK(!brt::read_live_cards(p, ask({9}, 3, 1), &out, &why));
    CHECK(has(why, "pci-bus:9 is named by none"));
}

/* ------------------------------------------------------------------ private W3 binding */

struct FakeNative final : brt::NativeCardProbe {
    explicit FakeNative(int ordinal = 1, std::string bdf = "0000:09:00.0")
        : NativeCardProbe(ordinal, std::move(bdf)) {}

    FakeProbe runtime = four_cards();
    AdapterIdentity identity{0, 42, 42, true, 1, 9, 0, 0, 1};
    bool count_ok = true, open_ok = true;
    int address_failure = -1, opened = -1, opens = 0;
    int local_reads = 0;
    std::optional<brt::DxgiLocal> after;  // unset repeats the ordinary runtime reading
    bool throw_after = false;
    brt::CardReadTrace trace;
    brt::LiveCards out;
    std::string why;

    bool read(brt::CaptureAsk a = ask({9})) {
        out = stale();
        why.clear();
        /* Only read_cards is exercised. Leave all the other ports empty. */
        auto source = bind({}, brt::PoolBacking::Unknown, trace, {nullptr, {}, {}});
        return source.read_cards(a, &out, &why);
    }

    bool count(int* n, std::string* error) override {
        ++runtime.lists;
        if (!count_ok) {
            *error = "count refused";
            return false;
        }
        *n = static_cast<int>(runtime.devices.size());
        return true;
    }
    bool address(int device, std::string* bdf, std::string* error) override {
        if (device == address_failure) {
            *error = "address refused";
            return false;
        }
        *bdf = runtime.devices.at(static_cast<std::size_t>(device)).address;
        return true;
    }
    bool open_adapter(int device, AdapterIdentity* id, std::string* error) override {
        ++opens;
        local_reads = 0;
        opened = device;
        if (!open_ok) {
            *error = "adapter refused";
            return false;
        }
        *id = identity;
        return true;
    }
    brt::DxgiLocal local_memory() override {
        const auto reading = runtime.dxgi_local(opened);
        if (++local_reads == 2) {
            if (throw_after) throw std::runtime_error("second LOCAL query threw");
            if (after) return *after;
        }
        return reading;
    }
    bool current_device(int* device, std::string* error) override { return runtime.current_device(device, error); }
    bool set_current_device(int device, std::string* error) override {
        return runtime.set_current_device(device, error);
    }
    brt::HipMemInfo hip_mem_info_current() override { return runtime.hip_mem_info_current(); }
};

TEST(native_card_binds_the_full_address_and_refreshes_both_sources) {
    FakeNative p(1, "0000:09:1a.3");
    p.runtime.devices[1].address = "00000000:09:1A.3";
    p.identity.slot = 26;
    p.identity.function = 3;
    REQUIRE(p.read());
    REQUIRE_EQ(p.out.cards.size(), std::size_t{1});
    CHECK(p.out.cards[0].vram_free == known(11 * kGiB));
    CHECK_EQ(p.opened, 1);
    CHECK(p.trace.devices == std::vector<int>{1});
    CHECK(p.trace.original_device == 0 && p.trace.switches == 1 && p.trace.restores == 1);
    CHECK(!p.trace.restore_failed && p.runtime.current == 0);

    p.runtime.current = 1;
    p.identity.node_mask = 0;   /* Windows still verifies a single physical adapter */
    p.runtime.devices[1].dx = dx(200, 198);
    REQUIRE(p.read(ask({9}, 81, 7)));
    CHECK(p.out.ticket == (brt::CaptureTicket{81, 7}));
    REQUIRE_EQ(p.out.cards.size(), std::size_t{1});
    CHECK(p.out.cards[0].vram_free == known(2));
    CHECK(p.trace.switches == 0 && p.trace.restores == 0);
    CHECK(p.runtime.lists == 2 && p.opens == 2 && p.runtime.hip_samples == 2 && p.runtime.dx_samples == 4);
    std::swap(p.runtime.devices[1], p.runtime.devices[2]);
    CHECK(!p.read());   /* same bus still available but now at another ordinal */
    CHECK(empty_reading(p.out) && p.runtime.hip_samples == 2 && p.runtime.dx_samples == 4);
    CHECK(p.trace.samples.empty());
}

TEST(native_card_rejects_bad_selection_enumeration_and_asks) {
    auto refused = [](FakeNative& p, brt::CaptureAsk a = ask({9})) {
        CHECK(!p.read(a));
        CHECK(!p.why.empty() && empty_reading(p.out));
        CHECK(p.runtime.sets == 0 && p.runtime.hip_samples == 0 && p.runtime.dx_samples == 0);
    };
    for (int ordinal : {-1, 0, 4}) {
        FakeNative p(ordinal);
        refused(p);
    }
    for (const char* bdf : {"", "0001:09:00.0", "0000:09:01.0", "0000:09:00.1", "0000:09:20.0"}) {
        FakeNative p(1, bdf);
        refused(p);
    }
    FakeNative p;
    REQUIRE(p.read(ask({})));
    CHECK(p.runtime.lists == 0 && p.opens == 0);
    refused(p, ask({3}));       /* a valid and unique bus, but not the planned one */
    refused(p, ask({3, 9}));
    p.count_ok = false;
    refused(p);
    p.count_ok = true;
    p.address_failure = 3;      /* even an unselected ordinal must be accounted for */
    refused(p);
    p.address_failure = -1;
    for (const char* bdf : {"", "0000:20:00.0x", "0000:20:20.0", "0000:09:00.1"}) {
        p.runtime.devices[3].address = bdf;
        refused(p);
    }
    p.runtime.devices.clear();
    refused(p);
    FakeNative multi;
    CHECK(!multi.read(ask({9, 32})));   /* a later wrong card cannot publish a partial answer */
    CHECK(empty_reading(multi.out) && multi.runtime.current == 0);
    CHECK(multi.runtime.hip_samples == 1 && multi.runtime.dx_samples == 2);
    CHECK(multi.trace.devices.empty() && multi.trace.samples.empty());
}

TEST(native_card_never_falls_back_to_hip_on_unverified_identity) {
    FakeNative p;
    const auto valid = p.identity;
    auto refused = [&] {
        CHECK(!p.read());
        CHECK(!p.why.empty() && empty_reading(p.out));
        CHECK(p.runtime.gets == 0 && p.runtime.hip_samples == 0 && p.runtime.dx_samples == 0);
        p.identity = valid;
    };
    p.open_ok = false;
    refused();
    p.open_ok = true;
    p.identity.integrated = -1;
    refused();
    p.identity.integrated = 1;
    refused();
    p.identity.hardware = false;
    refused();
    p.identity.hip_luid = p.identity.adapter_luid = 0;
    refused();
    p.identity.adapter_luid += std::uint64_t{1} << 32;
    refused();
    p.identity.physical_count = 2;
    refused();
    p.identity.node_mask = 2;
    refused();
    p.identity.bus = 265;   /* no truncation to 9 */
    refused();
    p.identity.slot = 1;
    refused();
    p.identity.function = 1;
    refused();
}

TEST(native_card_preserves_absence_zero_and_failed_restore) {
    FakeNative p;
    auto& card = p.runtime.devices[1];
    card.dx = {};
    REQUIRE(p.read());
    REQUIRE_EQ(p.out.cards.size(), std::size_t{1});
    CHECK(p.out.cards[0].vram_free == known(11 * kGiB));
    card.hip = {};
    REQUIRE(p.read());
    REQUIRE_EQ(p.out.cards.size(), std::size_t{1});
    CHECK(p.out.cards[0].vram_free.state == rad::hb::State::Unknown);
    card.dx = dx(200, 201);
    REQUIRE(p.read());
    REQUIRE_EQ(p.out.cards.size(), std::size_t{1});
    CHECK(p.out.cards[0].vram_free == known(0));
    card.hip = hip(200, 100);
    CHECK(!p.read());
    CHECK(empty_reading(p.out) && p.runtime.current == 0);
    card.hip = hip(100);
    p.runtime.set_refused_for = 0;
    CHECK(!p.read());
    CHECK(empty_reading(p.out) && p.trace.restore_failed && p.trace.devices.empty());
    CHECK(p.trace.restores == 1 && p.runtime.current == 1 && has(p.why, "now unknown"));
}

TEST(native_card_first_read_brackets_hip_and_records_the_drop) {
    FakeNative p;
    p.runtime.current = 1;
    auto& card = p.runtime.devices[1];
    // Synthetic change of the observed magnitude. The earlier run did not record its first LOCAL pair.
    card.hip = hip(34050342912ULL, 34208743424ULL);
    card.dx = dx(33247817728ULL, 0);
    p.after = dx(33247817728ULL, 158400512);
    REQUIRE(p.read(ask({9}, 71, 12)));
    CHECK(p.out.ticket == (brt::CaptureTicket{71, 12}));
    REQUIRE_EQ(p.out.cards.size(), std::size_t{1});
    CHECK(p.out.cards.front().vram_free == known(33089417216ULL));
    CHECK(p.runtime.log == (std::vector<std::string>{"get", "dx:1", "hip@1", "dx:1"}));
    CHECK(p.trace.original_device == 1 && !p.trace.switches && !p.trace.restores && !p.trace.restore_failed);
    REQUIRE_EQ(p.trace.samples.size(), std::size_t{1});
    const auto& s = p.trace.samples.front();
    CHECK(s.hip.answered && s.hip.free_bytes == 34050342912ULL && s.hip.total_bytes == 34208743424ULL);
    CHECK(s.dxgi_before.answered && s.dxgi_before.budget == 33247817728ULL && s.dxgi_before.usage == 0);
    CHECK(s.dxgi_after.answered && s.dxgi_after.budget == 33247817728ULL && s.dxgi_after.usage == 158400512);
}

TEST(native_card_takes_the_minimum_of_complete_pairs_and_keeps_zero) {
    FakeNative p;
    auto& card = p.runtime.devices[1];
    auto check = [&](brt::HipMemInfo h, brt::DxgiLocal before, brt::DxgiLocal after, Bytes expected) {
        card.hip = h;
        card.dx = before;
        p.after = after;
        REQUIRE(p.read());
        REQUIRE_EQ(p.out.cards.size(), std::size_t{1});
        CHECK(p.out.cards.front().vram_free == expected);
        REQUIRE_EQ(p.trace.samples.size(), std::size_t{1});
        const auto& s = p.trace.samples.front();
        CHECK(s.hip.answered == h.answered && s.dxgi_before.answered == before.answered &&
              s.dxgi_after.answered == after.answered);
    };
    check(hip(100), dx(50, 40), dx(200, 170), known(10));  // rising room despite rising usage
    check(hip(100), dx(200, 170), dx(50, 40), known(10));
    check(hip(3), dx(50, 40), dx(80, 70), known(3));
    check(hip(0), dx(50, 40), dx(80, 70), known(0));
    check(hip(100), dx(50, 50), dx(80, 70), known(0));
    check(hip(100), dx(50, 40), dx(80, 81), known(0));
    check(hip(100), {}, dx(80, 70), known(10));
    check(hip(100), dx(50, 40), {}, known(10));
    check({}, dx(50, 40), dx(80, 77), known(3));
    check({}, dx(0, 1), dx(80, 77), known(3));
    check({}, dx(50, 40), dx(0, 0), known(10));
    check({}, {}, dx(0, 0), Bytes::unknown());
    check(hip(7), {}, {}, known(7));
}

TEST(native_card_malformed_samples_never_fall_back_or_publish_a_trace) {
    FakeNative p;
    auto& card = p.runtime.devices[1];
    auto rejected = [&](brt::HipMemInfo h, brt::DxgiLocal before, brt::DxgiLocal after, const char* source) {
        card.hip = h;
        card.dx = before;
        p.after = after;
        CHECK(!p.read());
        CHECK(has(p.why, source) && empty_reading(p.out));
        CHECK(p.trace.samples.empty() && p.trace.devices.empty());
        CHECK(p.runtime.current == 0 && p.trace.restores == 1 && !p.trace.restore_failed);
    };
    for (const auto bad : {dx(kI64Max + 1, 0), dx(0, kI64Max + 1)}) {
        rejected(hip(0), bad, dx(4, 1), "DXGI");
        rejected(hip(0), dx(1, 1), bad, "DXGI");
        rejected({}, dx(4, 1), bad, "DXGI");
    }
    rejected(hip(0, 0), dx(8, 3), dx(5, 1), "HIP");
    rejected(hip(2, 1), {}, dx(5, 1), "HIP");
}

TEST(native_card_resamples_the_bound_adapter_only_after_verified_restore) {
    FakeNative p;
    p.after = dx(300, 299);
    REQUIRE(p.read());
    REQUIRE_EQ(p.out.cards.size(), std::size_t{1});
    CHECK(p.out.cards.front().vram_free == known(1));
    CHECK(p.runtime.log == (std::vector<std::string>{"get", "dx:1", "set:1", "get", "hip@1",
                                                     "set:0", "get", "dx:1"}));
    CHECK(p.trace.switches == 1 && p.trace.restores == 1 && !p.trace.restore_failed);
    CHECK(p.runtime.current == 0 && p.trace.samples.size() == 1);

    p.throw_after = true;
    CHECK(!p.read());
    CHECK(has(p.why, "after HIP") && empty_reading(p.out) && p.trace.samples.empty() && p.trace.devices.empty());
    CHECK(p.runtime.current == 0 && p.trace.restores == 1 && !p.trace.restore_failed);
    p.throw_after = false;
    p.runtime.set_lands_for = 0;
    p.runtime.set_lands_on = 1;
    CHECK(!p.read());
    CHECK(has(p.why, "now unknown") && empty_reading(p.out) && p.trace.samples.empty() && p.trace.devices.empty());
    CHECK(p.trace.restores == 1 && p.trace.restore_failed && p.local_reads == 1);
}

TEST(native_card_wrong_switch_or_changed_identity_cannot_supply_samples) {
    FakeNative p;
    p.runtime.set_lands_for = 1;
    p.runtime.set_lands_on = 0;
    CHECK(!p.read());
    CHECK(has(p.why, "did not take") && empty_reading(p.out) && p.trace.samples.empty());
    CHECK(p.runtime.hip_samples == 0 && p.runtime.dx_samples == 1 && p.runtime.current == 0);
    CHECK(p.trace.restores == 1 && !p.trace.restore_failed);
    p.runtime.set_lands_for = -1;
    REQUIRE(p.read());
    REQUIRE_EQ(p.trace.samples.size(), std::size_t{1});
    p.identity.adapter_luid ^= 1;
    CHECK(!p.read());
    CHECK(has(p.why, "LUID") && empty_reading(p.out) && p.trace.devices.empty() && p.trace.samples.empty());
    CHECK(p.runtime.hip_samples == 1 && p.runtime.dx_samples == 3 && p.trace.original_device == -1);
}

/* ------------------------------------------------------------------ through the host */

struct FakePlatform final : brt::Platform {
    bool claim_instance(std::string*) override { return true; }
    void release_instance() override {}
    bool freeze_process(const brt::Selection&, std::string*) override { return true; }
    void thaw_process() override {}
};

constexpr std::int64_t kGiB64 = std::int64_t{1} << 30;

rad::hb::Snapshot one_card_machine() {
    rad::hb::Snapshot m;
    m.visible = m.selected = 1;
    m.shared_budget = Bytes::known(34 * kGiB64);
    m.ram_total = Bytes::known(128 * kGiB64);
    m.ram_avail = Bytes::known(100 * kGiB64);
    m.commit_avail = Bytes::unbounded();
    m.job_object = Bytes::unbounded();
    return m;
}

/* Everything but the cards as brt_host_test's OneCardSource reads it; the cards through the adapter. */
struct ProbedSource final : brt::LiveSource {
    brt::CardProbe&    probe;
    brt::CardReadTrace trace;
    explicit ProbedSource(brt::CardProbe& p) : probe(p) {}
    bool read_machine(const brt::CaptureAsk& a, brt::LiveMachine* out, std::string*) override {
        out->ticket = a.ticket;
        out->machine = one_card_machine();
        return true;
    }
    bool read_pins(const brt::CaptureAsk& a, brt::LivePins* out, std::string*) override {
        out->ticket = a.ticket;
        out->engine = Bytes::known(0);
        out->lib = Bytes::known(0);
        return true;
    }
    bool read_job_room(const brt::CaptureAsk& a, brt::LiveJobRoom* out, std::string*) override {
        out->ticket = a.ticket;
        out->room = Bytes::unbounded();
        return true;
    }
    bool read_cards(const brt::CaptureAsk& a, brt::LiveCards* out, std::string* why) override {
        return brt::read_live_cards(probe, a, out, why, &trace);
    }
};

brt::Request one_gib_on(int card) {
    brt::Request req;
    req.what = "pool";
    brt::RankNeed n;
    n.card = card;
    n.pinned = 1 * kGiB64;
    n.vram_committed = 1 * kGiB64;
    req.ranks.push_back(n);
    return req;
}

TEST(host_refuses_native_first_read_when_post_hip_room_is_one_byte_short) {
    struct Os final : brt::MachineOs {
        std::uint64_t now_ns() override { return 2; }
        brt::MemReading memory() override { return {128 * kGiB64, 100 * kGiB64, 200 * kGiB64}; }
        std::int64_t process_commit() override { return kGiB64; }
        brt::JobReading job() override { return {brt::JobRead::NotInJob, {}}; }
    } os;
    brt::LiveReaders readers;
    readers.os = &os;
    readers.pins = {[](void*) { return rad::PinCounters{true, 0, 0, rad::kPinMarginBytes}; }, nullptr};
    readers.job = {[](void*) { return brt::JobLedgerFigures{brt::JobLedgerProbe::NoJob, 0, 0}; }, nullptr};
    FakePlatform pf;
    brt::Host h(pf);
    std::string why;
    REQUIRE(h.start(brt::parse_selector(nullptr), &why));
    const auto session = h.open_session(&why);
    REQUIRE(session != 0);
    FakeNative p(0, "0000:03:00.0");
    p.identity.bus = 3;
    p.runtime.devices.resize(1);
    p.runtime.devices[0].dx = dx(2 * kGiB, 0);
    p.after = dx(2 * kGiB, kGiB + 1);
    auto process = one_card_machine();
    process.taken_ns = 1;
    auto source = p.bind(process, brt::PoolBacking::Unknown, p.trace, readers);
    const auto live = h.admit_live(session, one_gib_on(3), source);
    CHECK(live.captured && !live.admission.ok && live.admission.id == 0);
    CHECK_EQ(live.admission.code, std::string("vram"));
    REQUIRE_EQ(live.capacity.cards.size(), std::size_t{1});
    CHECK(live.capacity.cards.front().vram_free == known(kGiB - 1));
    CHECK(h.view()->reservations.empty());
    CHECK(h.stop());
}

TEST(host_admits_on_the_cards_the_adapter_reads) {
    FakePlatform pf;
    brt::Host h(pf);
    std::string why;
    REQUIRE(h.start(brt::parse_selector(nullptr), &why));
    const brt::SessionId s = h.open_session(&why);
    FakeProbe p = four_cards();
    p.current = 3;
    ProbedSource src(p);
    const brt::LiveAdmission live = h.admit_live(s, one_gib_on(9), src);
    CHECK(live.captured && live.admission.ok && live.admission.id != 0);
    REQUIRE_EQ(live.capacity.cards.size(), std::size_t{1});
    CHECK_EQ(live.capacity.cards[0].card, 9);
    CHECK(live.capacity.cards[0].vram_free == known(11 * kGiB));
    CHECK_EQ(p.current, 3);
    CHECK_EQ(src.trace.switches, 1);
    CHECK(h.stop());
}

TEST(host_refuses_what_the_adapter_cannot_show) {
    FakePlatform pf;
    brt::Host h(pf);
    std::string why;
    REQUIRE(h.start(brt::parse_selector(nullptr), &why));
    const brt::SessionId s = h.open_session(&why);
    {   /* neither source answered: unknown-vram, never granted */
        FakeProbe p = four_cards();
        p.devices[1].hip = brt::HipMemInfo{};
        p.devices[1].dx = brt::DxgiLocal{};
        ProbedSource src(p);
        const brt::LiveAdmission live = h.admit_live(s, one_gib_on(9), src);
        CHECK(!live.admission.ok && live.admission.id == 0);
        CHECK_EQ(live.admission.code, std::string("unknown-vram"));
    }
    {   /* a spent budget is Known 0: refused on the figure, as vram */
        FakeProbe p = four_cards();
        p.devices[1].dx = dx(16 * kGiB, 17 * kGiB);
        ProbedSource src(p);
        const brt::LiveAdmission live = h.admit_live(s, one_gib_on(9), src);
        CHECK(live.captured && !live.admission.ok && live.admission.id == 0);
        CHECK_EQ(live.admission.code, std::string("vram"));
    }
    {   /* the restoration failed: capture-failed on the cards reading */
        FakeProbe p = four_cards();
        p.set_refused_for = 0;
        ProbedSource src(p);
        const brt::LiveAdmission live = h.admit_live(s, one_gib_on(9), src);
        CHECK(!live.captured && !live.admission.ok);
        CHECK_EQ(live.admission.code, std::string("capture-failed"));
        CHECK_EQ(live.reading, std::string("cards"));
        CHECK(has(live.admission.text, "now unknown"));
        CHECK(src.trace.restore_failed);
    }
    {   /* an ambiguous bus: capture-failed, nothing sampled */
        FakeProbe p = four_cards();
        p.devices[3].address = "0000:09:00.0";
        ProbedSource src(p);
        const brt::LiveAdmission live = h.admit_live(s, one_gib_on(9), src);
        CHECK_EQ(live.admission.code, std::string("capture-failed"));
        CHECK_EQ(p.hip_samples, 0);
    }
    CHECK(h.view()->reservations.empty());
    CHECK(h.stop());
}


TEST(attempt_scratch_uses_the_bound_count_only_in_the_private_registry) {
    RadKernelInfo info{};
    info.scratch = [](const RadArgs* args) -> int64_t { return args->wgp_count; };
    rad::KernelRow row{};
    row.info = &info;
    rad::Resolved res{};
    res.row = &row;
    rad::Registry ref, observer;
    observer.set_attempt_wgps(39);
    CHECK_EQ(observer.scratch_size(res, 0, 1), 39);
    CHECK_EQ(observer.scratch_size(res, 1, 2), RAD_E_DEVICE);
    CHECK_EQ(observer.scratch_size(res, 0, 2), RAD_E_DEVICE);
    CHECK_EQ(ref.scratch_size(res, 0, 1), 0);
    observer.close();
    CHECK_EQ(observer.scratch_size(res, 0, 1), 0);
}

TEST(attempt_router_marker_reaches_only_the_private_selected_row) {
    static int markers = 0, inits = 0, closes = 0;
    markers = inits = closes = 0;
    const auto baseline = brt::attempt_monitor::router_requests.load();
    RadKernelInfo info{};
    info.name = "router_gemm_topk_scatter_bf16";
    info.init = [](const RadParam* p, int n, int, int, void** out) -> int {
        for (int i = 0; i < n; ++i)
            if (std::string_view(p[i].key) == "brt_attempt_monitor") {
                if (p[i].kind != RAD_P_INT || p[i].ival != 1) return RAD_E_INVAL;
                ++markers;
            }
        *out = &inits;
        ++inits;
        return RAD_OK;
    };
    info.fini = [](void* object) { if (object == &inits) ++closes; };
    rad::KernelRow row{};
    row.info = &info;
    rad::Resolved res{};
    res.row = &row;
    {
        rad::Registry ref, observer;
        ref.set_tp_group(0);
        observer.set_tp_group(0);
        observer.set_attempt_wgps(39);
        CHECK_EQ(ref.init_instance(res, 0, 1), RAD_OK);
        CHECK_EQ(markers, 0);
        CHECK_EQ(observer.init_instance(res, 0, 2), RAD_E_DEVICE);
        CHECK_EQ(inits, 1);
        CHECK_EQ(observer.init_instance(res, 0, 1), RAD_OK);
        CHECK_EQ(markers, 1);
        info.name = "another_kernel";
        CHECK_EQ(observer.init_instance(res, 0, 1), RAD_OK);
        CHECK_EQ(markers, 1);
        CHECK_EQ(brt::attempt_monitor::router_requests.load(), baseline + 1);
    }
    CHECK_EQ(inits, 3);
    CHECK_EQ(closes, inits);
}

namespace gran = brt::card_granule;
constexpr gran::Target granule_target{0, 3, "0000:03:0a.1", 42};

// No selection, switching, environment access or real attempt monitor.
struct FakeGranule {
    using Mode = gran::detail::Config;
    gran::detail::Cache prior{1, RAD_ALIGN_POOL};
    Mode mode = Mode::Auto;
    bool clean = true, selected = true, drift = false, late_failure = false;
    int visible = 1, device = 0, after = 0, supported = 1;
    std::string_view pci = "00000000:03:0A.1";
    std::uint64_t luid = 42;
    std::size_t raw = 65536;
    int calls = 0, reads = 0, reports = 0, status = 0, error_at = 0, error = 1;
    std::string_view phase;

    bool ready() const { return clean && !(late_failure && calls); }
    bool active() const { return selected; }
    gran::detail::Cache cache() const {
        return drift && calls ? gran::detail::Cache{0, 0} : prior;
    }
    Mode config() const { return mode; }
    int result() { return ++calls == error_at ? error : 0; }
    int peek() { return result(); }
    int count(int* n) { *n = visible; return result(); }
    int current(int* d) { *d = reads++ ? after : device; return result(); }
    int address(int d, char (&text)[64]) {
        if (d != device) return RAD_E_DEVICE;
        pci.copy(text, sizeof text);
        return result();
    }
    int identity(int d, std::uint64_t* value) {
        if (d != device) return RAD_E_DEVICE;
        *value = luid;
        return result();
    }
    int support(int d, int* value) {
        if (d != device) return RAD_E_DEVICE;
        *value = supported;
        return result();
    }
    int recommended(int d, std::size_t* bytes) {
        if (d != device) return RAD_E_DEVICE;
        *bytes = raw;
        return result();
    }
    void report(const char* name, int code) {
        ++reports;
        phase = name;
        status = code;
    }
};

void granule_refused(FakeGranule p, std::string_view phase, gran::Target target = granule_target) {
    const auto r = gran::detail::observe(p, target);
    CHECK(r.state == gran::State::Failed && r.granule == -1 && !r.recommended);
    CHECK(p.reports == 1 && p.phase == phase && phase == r.phase && p.status == r.status && r.status);
    if (p.error_at) CHECK(p.calls == p.error_at && r.status == p.error);
}

TEST(native_granule_matches_pool_alignment_and_explicit_modes) {
    FakeGranule p;
    const auto small = gran::detail::observe(p, granule_target);
    CHECK(small.state == gran::State::Enabled && small.granule == RAD_ALIGN_POOL);
    CHECK(small.recommended == 65536 && small.status == 0 && p.calls == 9 && !p.reports);

    p = {};
    p.mode = FakeGranule::Mode::On;
    p.prior.granule = 8 * RAD_ALIGN_POOL;
    p.raw = 8 * RAD_ALIGN_POOL;
    const auto large = gran::detail::observe(p, granule_target);
    CHECK(large.state == gran::State::Enabled && large.granule == 8 * RAD_ALIGN_POOL && !p.reports);

    p = {};
    p.mode = FakeGranule::Mode::Off;
    p.prior = {0, 0};
    const auto off = gran::detail::observe(p, granule_target);
    CHECK(off.state == gran::State::Disabled && off.granule == 0 && !off.status && !p.reports);
    CHECK(p.calls == 8 && p.reads == 2);

    p = {};
    p.mode = FakeGranule::Mode::On;
    p.prior = {0, 0};
    p.supported = 0;
    const auto absent = gran::detail::observe(p, granule_target);
    CHECK(absent.state == gran::State::Unsupported && absent.granule == 0 && !absent.status);
    CHECK(p.calls == 8 && !p.reports);
}

TEST(native_granule_requires_selected_clean_backend_and_bound_identity) {
    FakeGranule p;
    for (int gate = 0; gate < 3; ++gate) {
        p = {};
        p.clean = gate != 0;
        p.selected = gate != 1;
        if (gate == 2) p.prior = {-1, 0};
        const auto r = gran::detail::observe(p, granule_target);
        CHECK(r.state == gran::State::Failed && r.status == RAD_E_STATE && !p.calls);
    }
    p = {};
    granule_refused(p, "granule_target", {1, 3, "0000:03:0a.1", 42});
    granule_refused(p, "granule_target", {0, 9, "0000:03:0a.1", 42});
    granule_refused(p, "granule_target", {0, 3, "0000:03:20.1", 42});
    granule_refused(p, "granule_target", {0, 3, "0000:03:0a.1", 0});
    p.visible = 2;
    granule_refused(p, "granule_visible");
    p = {};
    p.device = 1;
    granule_refused(p, "granule_ordinal");
    p = {};
    for (auto bdf : {"0001:03:0a.1", "0000:03:0a.0", "0000:03:0a.1x",
                     "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}) {
        p.pci = bdf;
        granule_refused(p, "granule_bdf");
    }
    p = {};
    p.luid = 43;
    granule_refused(p, "granule_luid");
    p = {};
    p.after = 1;
    granule_refused(p, "granule_device_changed");
}

TEST(native_granule_keeps_each_status_and_stops_at_the_failed_read) {
    const char* phases[] = {"granule_pending", "granule_count", "granule_current", "granule_pci",
                            "granule_props", "granule_support", "granule_recommended",
                            "granule_verify", "granule_final"};
    FakeGranule p;
    for (const char* phase : phases) {
        ++p.error_at;
        granule_refused(p, phase);  // status 1 is required even for support and granularity
    }
    p.error = 801;
    p.error_at = 6;
    p.mode = FakeGranule::Mode::Off;
    p.prior = {0, 0};
    granule_refused(p, "granule_support");
}

TEST(native_granule_rejects_unusable_sizes_and_inconsistent_decisions) {
    FakeGranule p;
    const gran::detail::Cache incomplete[] = {{1, 0}, {0, RAD_ALIGN_POOL}, {1, -1}};
    for (auto cache : incomplete) {
        p.prior = cache;
        granule_refused(p, "granule_cache");
    }
    p.prior = {0, 0};
    granule_refused(p, "granule_activation");
    p = {};
    p.mode = FakeGranule::Mode::Off;
    granule_refused(p, "granule_activation");
    p = {};
    p.supported = -1;
    granule_refused(p, "granule_attribute");
    p = {};
    const std::size_t invalid[] = {0, 3, 3 * RAD_ALIGN_POOL, static_cast<std::size_t>(kI64Max + 1)};
    for (auto bytes : invalid) {
        p.raw = bytes;
        granule_refused(p, "granule_size");
    }
    p = {};
    p.raw = 2 * RAD_ALIGN_POOL;
    granule_refused(p, "granule_changed");
    p = {};
    p.drift = true;
    granule_refused(p, "granule_unstable");
    p = {};
    p.late_failure = true;
    granule_refused(p, "granule_latch");
}

TEST(attempt_monitor_distinguishes_device_faults_from_ordinary_refusals) {
    namespace mon = brt::attempt_monitor;
    for (int code : {214, 700, 702, 709, 710, 714, 715, 716, 717, 718, 719})
        CHECK(mon::fatal_hip(code));
    for (int code : {0, 1, 2, 600, 701, 720, -1}) CHECK(!mon::fatal_hip(code));
}

TEST(attempt_monitor_keeps_worker_release_failure_after_success) {
    namespace mon = brt::attempt_monitor;
    CHECK(!mon::installed());
    static int observed = 0;
    mon::install([](const char*, int code, bool fatal) noexcept { observed = fatal ? -1 : code; });
    struct Reset {
        ~Reset() {
            mon::install(nullptr);
            mon::detail::failure.store(false);
        }
    } reset;
    mon::report("ok", 0);
    CHECK(!mon::failed());
    std::thread worker([] { mon::report("fake_release", 2); });
    worker.join();
    mon::report("clean_read", 0);
    CHECK(mon::failed());
    CHECK_EQ(observed, 2);
}

}  // namespace

RAD_TEST_MAIN()

#include "brt/card_tables.h"

namespace {
using TableFailure = brt::detail::ExtraTableFailure;

bool valid_table_snapshot(const rad::Program& p, std::int64_t bytes) {
    brt::CardExtras sizes;
    sizes.base.device = 0;
    sizes.table_miss = brt::CardTableMiss::Refuse;
    sizes.additional_pins = sizes.pins.weight_tables = bytes;
    if (bytes) sizes.device.push_back({brt::CardExtraKind::WeightTables, bytes});
    return brt::CardTables(p, sizes).valid();
}

void expect_table_failure(const rad::Program& p, int op, int operand, TableFailure::Reason reason,
                          std::int64_t initial = 0) {
    auto bytes = initial;
    TableFailure failure;
    CHECK(!brt::detail::extra_tables(p, bytes, &failure));
    CHECK_EQ(bytes, initial);
    CHECK_EQ(failure.op, op);
    CHECK_EQ(failure.operand, operand);
    CHECK_EQ(int(failure.reason), int(reason));
}

TEST(card_tables_fixed_map_packs_across_interior_optionals) {
    RadOperandSpec slots[] = {{nullptr, RAD_OPD_IN, 0}, {nullptr, RAD_OPD_WEIGHT, 0},
                              {nullptr, RAD_OPD_WEIGHT, 1}, {nullptr, RAD_OPD_WEIGHT, 0},
                              {nullptr, RAD_OPD_WEIGHT, 0}};
    RadOpSchema schema{nullptr, nullptr, 0, slots, 5, nullptr};
    rad::Program p;
    p.weights.resize(6);
    p.ops.resize(2);
    auto& op = p.ops[1];
    op.schema = &schema;
    op.weights = {1, 2, 3};
    op.weight_opd = {1, 2, 3};  // issue leaves slot 2 absent and supplies slots 3 and 4
    std::int64_t bytes = 0;
    CHECK(brt::detail::extra_tables(p, bytes));
    CHECK_EQ(bytes, 0);
    CHECK(valid_table_snapshot(p, 0));

    op.weight_opd = {1, 3, 4};  // issue positions cannot replace the builder map
    expect_table_failure(p, 1, 2, TableFailure::Position);
    CHECK(!valid_table_snapshot(p, 0));
    op.weights = {1, 2};
    op.weight_opd = {1, 2};
    expect_table_failure(p, 1, 4, TableFailure::TooFewWeights);
    op.weights = {1, 2, 3, 4, 5};
    op.weight_opd = {1, 2, 3, 4, 4};
    expect_table_failure(p, 1, -1, TableFailure::TooManyWeights);

    slots[1].optional = 1;
    slots[3].role = RAD_OPD_OUT;
    op.weights = {5};
    op.weight_opd = {1};  // two leading optionals, one required weight
    CHECK(valid_table_snapshot(p, 0));
    op.weight_opd = {2};
    expect_table_failure(p, 1, 1, TableFailure::Position);
    op.weight_opd = {1};
    op.weights = {0};
    expect_table_failure(p, 1, 1, TableFailure::BadHandle);
    op.weights = {6};
    expect_table_failure(p, 1, 1, TableFailure::BadHandle);
    op.weights.clear();
    op.weight_opd.clear();
    expect_table_failure(p, 1, 4, TableFailure::TooFewWeights);
    slots[4].optional = 1;
    CHECK(valid_table_snapshot(p, 0));
}

TEST(card_tables_mixed_runs_charge_each_position_and_check_templates) {
    RadOperandSpec slots[] = {{nullptr, RAD_OPD_WTAB, 0}, {nullptr, RAD_OPD_IN, 0},
                              {nullptr, RAD_OPD_WEIGHT, 1}, {nullptr, RAD_OPD_WTAB, 0}};
    RadOpSchema schema{nullptr, nullptr, 0, slots, 4, nullptr};
    rad::Program p;
    p.weights.resize(11);
    for (std::size_t i = 1; i < p.weights.size(); ++i) {
        auto& w = p.weights[i].decl;
        w.dtype = RAD_BF16;
        w.rank = 1;
        w.shape[0] = 4;
    }
    p.ops.resize(2);
    auto& op = p.ops[1];
    op.schema = &schema;
    op.weights = {9, 8, 7, 6, 5, 4, 3, 2, 1, 10, 1, 2, 3, 4, 5, 6, 7, 8};
    op.weight_opd = {0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 3, 3, 3, 3, 3, 3, 3};
    std::int64_t bytes = 0;
    REQUIRE(brt::detail::extra_tables(p, bytes));
    CHECK_EQ(bytes, 128 + 64);
    CHECK(valid_table_snapshot(p, bytes));
    CHECK(!valid_table_snapshot(p, bytes - 64));
    p.weights[9].stored_dtype = RAD_F32;
    CHECK(!valid_table_snapshot(p, bytes));
    p.weights[9].stored_dtype = RAD_DT_INVALID;
    p.weights[7].decl.shape[0] = 5;
    CHECK(!valid_table_snapshot(p, bytes));
    p.weights[7].decl.shape[0] = 4;
    CHECK(valid_table_snapshot(p, bytes));

    op.weights[12] = 2;  // unchanged extrema conceal a hole
    expect_table_failure(p, 1, 3, TableFailure::Noncontiguous, 11);
    CHECK(!valid_table_snapshot(p, bytes));
    op.weights[12] = 3;
    expect_table_failure(p, 1, 3, TableFailure::ByteOverflow, INT64_MAX - 128);
}

TEST(card_tables_require_builder_split_and_every_fixed_slot_with_tables) {
    RadOperandSpec slots[] = {{nullptr, RAD_OPD_WEIGHT, 1}, {nullptr, RAD_OPD_WTAB, 0},
                              {nullptr, RAD_OPD_WTAB, 0}};
    RadOpSchema schema{nullptr, nullptr, 0, slots, 3, nullptr};
    rad::Program p;
    p.weights.resize(7);
    p.ops.resize(2);
    auto& op = p.ops[1];
    op.schema = &schema;
    op.weights = {1, 2, 3, 4, 5, 6};
    op.weight_opd = {0, 1, 1, 2, 2, 2};  // extra member in the wrong table
    expect_table_failure(p, 1, 1, TableFailure::Position);
    op.weight_opd = {0, 1, 1, 1, 1, 2};  // contiguous but unbalanced
    expect_table_failure(p, 1, 2, TableFailure::Position);
    op.weight_opd = {1, 1, 1, 2, 2, 2};  // fixed optional omitted
    expect_table_failure(p, 1, 0, TableFailure::Position);
    op.weights = {1, 2};
    op.weight_opd = {0, 1};
    expect_table_failure(p, 1, 2, TableFailure::TooFewWeights);
}

TEST(card_tables_first_failure_resets_and_declines_stay_empty) {
    rad::Program p;
    expect_table_failure(p, 0, -1, TableFailure::ProgramSize);
    RadOperandSpec slot{nullptr, RAD_OPD_WTAB, 0};
    RadOpSchema schema{nullptr, nullptr, 0, &slot, 1, nullptr};
    p.weights.resize(2);
    p.ops.resize(4);
    auto& probe = p.ops[1];
    probe.schema = &schema;
    probe.optional_declined = true;
    schema.n_operands = rad::MAX_OPERANDS + 1;
    expect_table_failure(p, 1, -1, TableFailure::OperandCount);
    schema.n_operands = 1;
    schema.operands = nullptr;
    expect_table_failure(p, 1, -1, TableFailure::MissingOperands);
    schema.operands = &slot;
    probe.weights = {1};
    expect_table_failure(p, 1, -1, TableFailure::ParallelSize);
    probe.weight_opd = {0};
    expect_table_failure(p, 1, -1, TableFailure::DeclinedWeights);
    probe.weights.clear();
    probe.weight_opd.clear();
    probe.lora_declined = true;
    expect_table_failure(p, 1, -1, TableFailure::LoraDeclined);
    probe.lora_declined = false;
    slot.role = RAD_OPD_WTAB + 1;
    expect_table_failure(p, 1, 0, TableFailure::BadRole);
    slot.role = RAD_OPD_WTAB;
    expect_table_failure(p, 2, -1, TableFailure::MissingSchema);
    p.ops[2] = probe;
    TableFailure failure;
    std::int64_t bytes = 0;
    CHECK(!brt::detail::extra_tables(p, bytes, &failure));
    CHECK_EQ(failure.op, 3);
    p.ops[3] = probe;
    CHECK(brt::detail::extra_tables(p, bytes, &failure));
    CHECK_EQ(failure.op, 0);
    CHECK_EQ(failure.operand, -1);
    CHECK(failure.reason == TableFailure::Ok);
    CHECK_EQ(bytes, 0);
    CHECK(valid_table_snapshot(p, 0));
}

}  // namespace
