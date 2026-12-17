/* Standalone C++20 host test. Real RankSession, Host, native binding checks,
 * live readers and holder arithmetic. No device or operating system calls. */
#include "brt/rank_probe.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace {
using namespace brl::brt;
using Binding = RankSession::Binding;
using Bytes = rad::hb::Bytes;
constexpr std::int64_t MiB = 1LL << 20, GiB = 1LL << 30;

#define VERIFY_PROBE(x) do { if (!(x)) { \
    std::fprintf(stderr, "rank_probe line %d failed: %s\n", __LINE__, #x); \
    std::exit(1); \
} } while (false)

struct PlatformStub final : Platform {
    bool claim_instance(std::string*) override { return true; }
    void release_instance() override {}
    bool freeze_process(const Selection&, std::string*) override { return true; }
    void thaw_process() override {}
};

enum class Fault {
    None, Factory, Address, Luid, Integrated, Physical, Get, Set, WrongSet,
    Sample, Restore, WrongRestore, ThrowRestore, Missing, Malformed, After
};

struct Rig final : RankDevices, MachineOs {
    std::vector<Device> visible{
        {"0000:03:00.0", true, 101}, {"0000:20:1a.3", true, 102},
        {"0000:09:00.0", true, 103}, {"0000:06:00.0", true, 104}
    };
    int original = 3, current = 3, scans = 0, change_at = -1;
    int host_reads = 0, pins = 0, jobs = 0;
    int fail_device = 2;
    Fault fault = Fault::None;
    bool restoring = false;
    std::vector<int> sampled, switches, factories;
    std::vector<std::string> asked;
    rad::VramHolders other{true, {}, 0};
    std::int64_t allowance = rad::kPinMarginBytes;
    std::uint64_t after_budget = 16 * GiB;

    bool scan(std::span<const Binding>, std::vector<Device>& out, std::string*) override {
        VERIFY_PROBE(!host_reads && current == original);
        out = visible;
        if (++scans == change_at) ++out[0].luid;
        return true;
    }
    std::vector<rad::VramHolders> holders(const std::vector<std::string>& bdfs) override {
        VERIFY_PROBE(!host_reads && current == original);
        asked = bdfs;
        std::vector<rad::VramHolders> h;
        for (const auto& b : bdfs)
            h.push_back(read_card(b).bus == 9 ? other : rad::VramHolders{true, {}, 0});
        return h;
    }

    struct Card final : NativeCardProbe {
        Rig& rig;
        int ordinal;
        int local = 0;

        Card(Rig& r, const Binding& b) : NativeCardProbe(b.device, b.bdf), rig(r), ordinal(b.device) {}
        bool bad(Fault f) const { return ordinal == rig.fail_device && rig.fault == f; }
        bool count(int* n, std::string*) override {
            *n = static_cast<int>(rig.visible.size());
            return true;
        }
        bool address(int d, std::string* out, std::string*) override {
            *out = rig.visible.at(static_cast<std::size_t>(d)).bdf;
            if (d == ordinal && bad(Fault::Address)) out->back() = '4';
            if (d == 1) *out = "0000" + *out;  // extended domain
            return true;
        }
        bool open_adapter(int d, AdapterIdentity* id, std::string*) override {
            VERIFY_PROBE(d == ordinal);
            const auto& v = rig.visible.at(static_cast<std::size_t>(d));
            const auto bus = static_cast<unsigned>(read_card(v.bdf).bus);
            *id = {bad(Fault::Integrated) ? 1 : 0, v.luid, v.luid, true,
                   bad(Fault::Physical) ? 2u : 1u, bus, d == 1 ? 26u : 0u, d == 1 ? 3u : 0u, 1};
            if (bad(Fault::Luid)) ++id->adapter_luid;
            return true;
        }
        bool current_device(int* out, std::string*) override {
            if (bad(Fault::Get)) return false;
            *out = rig.current;
            if (bad(Fault::WrongRestore) && rig.restoring) *out = ordinal;
            return true;
        }
        bool set_current_device(int d, std::string*) override {
            rig.switches.push_back(d);
            rig.restoring = d == rig.original;
            if (rig.restoring && bad(Fault::ThrowRestore)) throw std::runtime_error("restore");
            if (rig.restoring && bad(Fault::Restore)) return false;
            if (!rig.restoring && bad(Fault::WrongSet)) return true;
            rig.current = d;  // a failed switch can still mutate the current device
            return rig.restoring || !bad(Fault::Set);
        }
        HipMemInfo hip_mem_info_current() override {
            VERIFY_PROBE(rig.current == ordinal && !rig.host_reads && local == 1);
            rig.sampled.push_back(ordinal);
            if (bad(Fault::Sample)) throw std::runtime_error("HIP");
            if (bad(Fault::Missing)) return {};
            if (bad(Fault::Malformed)) return {true, 9, 8};
            return {true, 15 * GiB, 16 * GiB};
        }
        DxgiLocal local_memory() override {
            VERIFY_PROBE(rig.current == rig.original && !rig.host_reads);
            if (++local == 2) {
                if (bad(Fault::After)) throw std::runtime_error("LOCAL");
                return {true, rig.after_budget, static_cast<std::uint64_t>(ordinal) * MiB};
            }
            return {true, 16 * GiB, 0};
        }
    };
    std::unique_ptr<NativeCardProbe> probe(const Binding& b) override {
        VERIFY_PROBE(!host_reads && current == original);
        factories.push_back(b.device);
        restoring = false;
        if (b.device == fail_device && fault == Fault::Factory) return {};
        return std::make_unique<Card>(*this, b);
    }

    std::uint64_t now_ns() override {
        VERIFY_PROBE(current == original && scans >= 2 && host_reads++ == 0);
        return 91;
    }
    MemReading memory() override { return {128 * GiB, 80 * GiB, 64 * GiB}; }
    std::int64_t process_commit() override { return GiB; }
    JobReading job() override { return {JobRead::NotInJob, {}}; }
    LiveReaders readers() {
        return {this, {[](void* ctx) -> rad::PinCounters {
            auto& r = *static_cast<Rig*>(ctx);
            VERIFY_PROBE(r.host_reads == 1 && ++r.pins == 1);
            return {true, 51, 23, r.allowance};
        }, this}, {[](void* ctx) -> JobLedgerFigures {
            auto& r = *static_cast<Rig*>(ctx);
            VERIFY_PROBE(r.pins == 1);
            ++r.jobs;
            return {JobLedgerProbe::NoJob, 0, 0};
        }, this}};
    }
};

struct Fixture {
    PlatformStub platform;
    Host host{platform};
    RankSession session{host};
    Rig rig;
    Request request;
    rad::hb::Snapshot process;
    PoolBacking backing = PoolBacking::HipMalloc;
    std::vector<Binding> selected;
    std::vector<RankProbe::Final> final_ranks;
    std::optional<RankProbe::Selection> frozen;
    std::unique_ptr<RankProbe> probe;

    explicit Fixture(std::vector<int> ordinals = {2, 0}) {
        std::string why;
        VERIFY_PROBE(host.start(parse_selector(nullptr), &why));
        process.visible = 4;
        process.selected = static_cast<int>(ordinals.size());
        process.taken_ns = 17;
        process.shared_budget = Bytes::known(64 * GiB);
        for (int d : ordinals) {
            RankNeed n;
            n.rank = static_cast<int>(selected.size());
            const auto& bdf = rig.visible.at(static_cast<std::size_t>(d)).bdf;
            n.card = read_card(bdf).bus;
            n.vram_committed = GiB;
            n.pinned = MiB;
            request.ranks.push_back(n);
            selected.push_back({n.rank, d, bdf});
            final_ranks.push_back({selected.back(), (32 + n.rank) * MiB});
        }
        frozen = RankProbe::freeze(rig, selected, &why);
        VERIFY_PROBE(frozen);
    }

    RankSession::Open open() {
        probe = std::make_unique<RankProbe>(rig, *frozen, final_ranks, process, backing, rig.readers());
        const auto sid = session.provision();
        VERIFY_PROBE(sid);
        return probe->open(session, request, sid);
    }
    void refuse(const char* code = "capture-failed") {
        auto result = open();
        VERIFY_PROBE(!result.live.admission.ok && result.live.admission.code == code);
        VERIFY_PROBE(!result.grant.id() && !host.open_sessions() && host.view()->reservations.empty());
        if (!result.live.captured) VERIFY_PROBE(result.live.capacity.cards.empty());
    }
    void finish(const RankSession::Open& result) {
        std::vector<RankSession::Settlement> ranks;
        for (int i = 0; i < process.selected; ++i) {
            auto rank = RankSession::rank(result.grant, i);
            VERIFY_PROBE(rank.binding() && rank.binding()->device == selected[static_cast<std::size_t>(i)].device);
            ranks.push_back({rank, true});
        }
        VERIFY_PROBE(session.rollback(result.grant, ranks, true) == RankSession::Rollback::Released);
        VERIFY_PROBE(!host.open_sessions() && !probe->restore_failed());
        VERIFY_PROBE(!probe->open(session, request).live.admission.ok);
    }
};

void success(std::vector<int> ordinals, std::vector<int> expected) {
    Fixture f(ordinals);
    f.rig.after_budget = 12 * GiB;
    const auto r = f.open();
    VERIFY_PROBE(r.live.captured && r.live.admission.ok && r.live.ticket.id);
    const auto& c = r.live.capacity;
    VERIFY_PROBE(c.machine.visible == 4 && c.machine.selected == f.process.selected);
    VERIFY_PROBE(c.machine.taken_ns == 91 && c.machine.shared_budget == f.process.shared_budget);
    VERIFY_PROBE(c.engine_pinned == 51 && c.lib_pinned == 23 && f.rig.jobs == 2);
    VERIFY_PROBE(f.rig.scans == 3 && f.rig.current == f.rig.original);
    VERIFY_PROBE(f.rig.sampled == expected && f.rig.factories == expected);
    VERIFY_PROBE(c.cards.size() == expected.size() && f.rig.asked.size() == expected.size());
    std::vector<int> switches;
    for (std::size_t k = 0; k < expected.size(); ++k) {
        const auto d = expected[k];
        const auto i = static_cast<std::size_t>(std::find(ordinals.begin(), ordinals.end(), d) - ordinals.begin());
        const auto& b = f.selected.at(i);
        VERIFY_PROBE(f.rig.asked[k] == b.bdf && c.cards[k].card == read_card(b.bdf).bus);
        VERIFY_PROBE(c.cards[k].vram_free == Bytes::known(12 * GiB - d * MiB - f.final_ranks[i].device_margin));
        const auto& t = f.probe->traces()[i];
        VERIFY_PROBE(t.original_device == f.rig.original && t.devices == std::vector<int>{d});
        VERIFY_PROBE(t.switches == (d != f.rig.original) && t.restores == t.switches);
        if (d != f.rig.original) {
            switches.push_back(d);
            switches.push_back(f.rig.original);
        }
    }
    VERIFY_PROBE(f.rig.switches == switches);
    f.finish(r);
}

void selections() {
    Fixture f;
    std::string why;
    auto reject = [&](std::vector<Binding> b) {
        VERIFY_PROBE(!RankProbe::freeze(f.rig, b, &why) && !why.empty());
    };
    reject({});
    reject({f.selected[0]});
    reject({f.selected[0], f.selected[1], {2, 1, "0000:20:1a.3"}});
    reject({f.selected[1], f.selected[0]});
    reject({f.selected[0], {1, 2, "0000:03:00.0"}});
    reject({f.selected[0], {1, 0, "0000:09:01.0"}});
    reject({f.selected[0], {1, 4, "0000:03:00.0"}});
    for (auto bad : {"", "0000:03:00", "0001:03:00.0", "0000:03:20.0",
                     "0000:03:00.8", "0000:03:01.0", "0000:03:00.1"})
        reject({f.selected[0], {1, 0, bad}});
    f.rig.visible[0].luid = f.rig.visible[2].luid;
    reject(f.selected);

    for (int mode = 0; mode < 13; ++mode) {
        Fixture x;
        switch (mode) {
        case 0: x.process.visible = 3; break;  // all selected ordinals still in range
        case 1: x.process.selected = 4; break;
        case 2: x.rig.visible.pop_back(); break;
        case 3: x.rig.visible[1].bdf = "0000:09:01.0"; break;
        case 4: x.rig.visible[1].bdf.clear(); break;
        case 5: x.rig.visible[0].luid = 0; break;
        case 6: x.rig.visible[0].discrete = false; break;
        case 7: x.final_ranks[0].actual.device = 0; break;
        case 8: x.final_ranks[0].actual.bdf.back() = '1'; break;
        case 9: x.final_ranks[0].actual.rank = 1; break;
        case 10: x.final_ranks.pop_back(); break;
        case 11: x.final_ranks[1].device_margin = 16 * MiB - 1; break;
        case 12: std::swap(x.rig.visible[0], x.rig.visible[2]); break;
        }
        x.refuse();
        VERIFY_PROBE(x.rig.factories.empty() && !x.rig.host_reads);
    }

    Fixture changed;
    changed.rig.change_at = 3;  // same BDF, different LUID after the last sample
    changed.refuse();
    VERIFY_PROBE(changed.rig.sampled.size() == 2 && !changed.rig.host_reads);
}

void exact_pair() {
    Fixture f({1, 0});
    f.rig.visible.resize(2);
    f.process.visible = 2;
    f.rig.original = f.rig.current = 1;
    f.rig.visible[0].bdf = "0000:ef:00.0";
    f.selected[1].bdf = f.final_ranks[1].actual.bdf = f.rig.visible[0].bdf;
    f.request.ranks[1].card = 239;
    std::string why;
    f.frozen = RankProbe::freeze(f.rig, f.selected, &why);
    VERIFY_PROBE(f.frozen);
    auto r = f.open();
    VERIFY_PROBE(r.live.admission.ok && r.live.capacity.machine.visible == 2);
    VERIFY_PROBE(f.rig.sampled == (std::vector<int>{1, 0}));
    VERIFY_PROBE(f.rig.switches == (std::vector<int>{0, 1}) && f.rig.current == 1);
    f.finish(r);
}

void sparse() {
    for (bool empty : {false, true}) {
        Fixture f;
        f.request.ranks[1].pinned = f.request.ranks[1].vram_committed = 0;
        if (empty) f.request.ranks[0].vram_committed = 0;
        const auto r = f.open();
        VERIFY_PROBE(r.live.admission.ok && r.live.capacity.cards.size() == (empty ? 0u : 1u));
        VERIFY_PROBE(f.rig.sampled == (empty ? std::vector<int>{} : std::vector<int>{2}));
        VERIFY_PROBE(f.probe->traces()[1].original_device == -1);
        f.finish(r);

        Fixture x;
        x.request = f.request;
        ++x.rig.visible[0].luid;  // not asked, still mandatory
        x.refuse();
        VERIFY_PROBE(!x.rig.host_reads && x.rig.factories.empty());
    }
}

void failures() {
    for (auto fault : {Fault::Factory, Fault::Address, Fault::Luid, Fault::Integrated, Fault::Physical,
                       Fault::Get, Fault::Set, Fault::WrongSet, Fault::Sample, Fault::Restore,
                       Fault::WrongRestore, Fault::ThrowRestore, Fault::Missing, Fault::Malformed, Fault::After}) {
        Fixture f({2, 0, 1, 3});
        f.rig.fault = fault;  // device 2, after buses 3 and 6, before bus 32
        f.refuse();
        VERIFY_PROBE(!f.rig.host_reads && !f.rig.pins && !f.rig.jobs && f.rig.asked.empty());
        VERIFY_PROBE(f.rig.factories == (std::vector<int>{0, 3, 2}));
        const auto& t = f.probe->traces()[0];
        const bool lost = fault == Fault::Restore || fault == Fault::WrongRestore || fault == Fault::ThrowRestore;
        VERIFY_PROBE(t.restore_failed == lost && f.probe->restore_failed() == lost);
        if (!lost) VERIFY_PROBE(f.rig.current == f.rig.original);
        if (lost || fault == Fault::Sample || fault == Fault::Set || fault == Fault::WrongSet)
            VERIFY_PROBE(t.switches == 1 && t.restores == 1);
        VERIFY_PROBE(f.probe->traces()[1].restores == 1 && f.probe->traces()[2].devices.empty());
    }
    Fixture capped;
    // 64 GiB shared / four visible cards, even though only two are selected.
    capped.request.ranks[0].pinned = 16 * GiB;
    capped.refuse("proc-cap");
    Fixture bad_pins;
    --bad_pins.rig.allowance;
    bad_pins.refuse();
    VERIFY_PROBE(bad_pins.rig.pins == 1 && !bad_pins.rig.jobs);
    // A private ask never falls back to the ordinary synthetic MachineOs.
    // No launcher preflight or external authority exists in this host test.
    Fixture threaded;
    threaded.request.private_threaded_commit = true;
    for (auto& n : threaded.request.ranks) n.vram_pools = n.vram_committed;
    threaded.refuse();
    VERIFY_PROBE(threaded.rig.scans == 3 && !threaded.rig.host_reads && !threaded.rig.pins);
    Fixture vmm;
    vmm.backing = PoolBacking::VirtualMemory;
    vmm.refuse();
    VERIFY_PROBE(!vmm.rig.pins);
}

void margins() {
    for (int mode = 0; mode < 3; ++mode) {
        Fixture f;
        // HIP accounts for 1 GiB. Only 2 GiB of other use is hidden.
        f.rig.other.procs.push_back({42, "app", mode == 0 ? 512 * MiB : 2 * GiB});
        if (mode == 2) f.rig.after_budget = 12 * GiB;
        const auto expected = (mode == 0 ? 15 * GiB : mode == 1 ? 13 * GiB : 12 * GiB - 2 * MiB) - 32 * MiB;
        f.request.ranks[0].vram_committed = expected;
        auto r = f.open();
        VERIFY_PROBE(r.live.admission.ok && r.live.capacity.cards[1].vram_free == Bytes::known(expected));
        f.finish(r);
    }
    Fixture shared;
    shared.rig.other.procs.push_back({42, "capture", 14 * GiB});
    shared.rig.other.adapter = 2 * GiB;
    const auto room = 13 * GiB - rad::kVramHiddenSlack - 32 * MiB;
    shared.request.ranks[0].vram_committed = room;
    auto live = shared.open();
    VERIFY_PROBE(live.live.admission.ok && live.live.capacity.cards[1].vram_free == Bytes::known(room));
    shared.finish(live);
    // #30: raw process charges can exceed the whole card. Subtract self from the
    // adapter reading once. Keep the launch margin and any tighter DXGI limit.
    const rad::VramHolders capture{true, {{42, "sunshine.exe", 21 * GiB}, {43, "dwm.exe", 7 * GiB}},
                                   183 * MiB, 183 * MiB + 5 * GiB};
    for (bool tighter_dxgi : {false, true}) {
        Fixture f;
        f.rig.other = capture;
        if (tighter_dxgi) f.rig.after_budget = 9 * GiB;
        const auto expected =
            (tighter_dxgi ? 9 * GiB - 2 * MiB : 10 * GiB - rad::kVramHiddenSlack) - 32 * MiB;
        f.request.ranks[0].vram_committed = expected;
        auto r = f.open();
        VERIFY_PROBE(r.live.admission.ok && r.live.capacity.cards[1].vram_free == Bytes::known(expected));
        f.finish(r);
    }
    for (auto bad : {std::int64_t(-1), capture.self, 16 * GiB + 1}) {
        Fixture invalid;
        invalid.rig.other = capture;
        invalid.rig.other.adapter = bad;
        invalid.refuse("vram");
    }
    Fixture short_by_one;
    short_by_one.request.ranks[0].vram_committed = 15 * GiB - 32 * MiB + 1;
    short_by_one.refuse("vram");
    Fixture spent;
    spent.rig.after_budget = MiB;
    spent.refuse("vram");
    Fixture no_room;
    no_room.final_ranks[0].device_margin = INT64_MAX;
    no_room.refuse("vram");
    Fixture unknown;
    unknown.rig.other.known = false;
    unknown.refuse();
    Fixture overflow;
    overflow.rig.other.procs.push_back({42, "app", INT64_MAX});
    overflow.refuse();
}

}  // namespace

#include "rad_test.h"
TEST(brt_rank_probe_lifecycle) {
    success({2, 0}, {0, 2});
    success({1, 2}, {2, 1});
    exact_pair();
    selections();
    sparse();
    margins();
    success({2, 0, 1, 3}, {0, 3, 2, 1});
    failures();
}

RAD_TEST_MAIN()
