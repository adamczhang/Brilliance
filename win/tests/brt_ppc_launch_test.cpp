/* Host-only PPC startup. No device, model, files, real processes or environment. */
#include "rad_test.h"
#include "brt/ppc_launch.h"
#include "brl_plugin_sdk.h"
#include "../../libr4d/r4d_mbsec.h"

namespace {
namespace launch = brl::brt::ppc_launch;
namespace ppc = rad::ppc;
using launch::Descriptor;
using launch::Error;
using launch::RankFacts;
using launch::agree;
using launch::validate;

static_assert(launch::kMailboxMagic == r4d_mbsec::kMagic);
static_assert(launch::kProtocol.mailbox.get() == r4d_mbsec::kVersion);
static_assert(launch::kProtocol.radiance.get() == RAD_ABI_VERSION);
static_assert(launch::kProtocol.sdk.get() == BRL_PLUGIN_ABI_VERSION);
static_assert(ppc::kMaxRanks == r4d_mbsec::kMaxRanks);
constexpr uint64_t GiB = ppc::kGiB;

// Stand in for the layout computed by Ctl::create/open. No rad_core linkage.
ppc::CtlLayout fixture_layout(int world) {
    ppc::CtlLayout l{};
    l.ring_bytes = ppc::kDefaultRingBytes;
    l.total = 32 * ppc::kMiB + (world - 1) * l.ring_bytes;
    l.sig = 0x0102030405060708ull + static_cast<unsigned>(world);
    return l;
}

// The supplied 1214 profile has exact wire, p2p off, 32768 context,
// one sequence, 512 batched tokens and libr4d then libref. TP4 is synthetic.
// Module and settings digests are opaque test bytes supplied by the fixture.
Descriptor ds1214(int world) {
    Descriptor d{};
    d.world = static_cast<unsigned>(world);
    d.implementation = launch::kBrilliance;
    CHECK(d.job.set("j900-1214"));
    d.supervisor = {900, 10000};
    d.generation = 1214;
    d.ids.executable.fill(1);
    d.ids.runtime.fill(2);
    d.ids.plugins.fill(3);
    d.ids.config.fill(static_cast<uint8_t>(world + 7));
    d.budget.guards.floor = 6 * GiB;
    d.budget.available = 112 * GiB;
    d.budget.shared_min = 100 * GiB;
    d.budget.projected_cap = 98 * GiB;
    d.budget.job_limit = 106 * GiB - ppc::job_misc(world);  // 112 - 6 floor, less the job's allowances
    // Deliberately neither PCI order nor ordinal order.
    const char* bdfs[] = {"0000:03:00.0", "0000:09:00.0", "0000:06:00.0", "0000:20:00.0"};
    const unsigned physical[] = {2, 0, 3, 1};
    for (unsigned r = 0; r < d.world.get(); ++r) {
        auto& row = d.ranks[r];
        row.process = {910 + r, 10100 + r};
        row.physical = physical[r];
        CHECK(row.bdf.set(bdfs[r]));
        row.shared = (100 + r) * GiB;
        row.cap = (98 + r) * GiB;
    }
    CHECK(launch::seal(d, fixture_layout(world)) == Error::Ok);
    return d;
}

// Snapshot the original fixture BEFORE mutating either side of the agreement.
RankFacts facts(const Descriptor& original, int rank) {
    RankFacts f{};
    f.rank = rank;
    f.world = static_cast<int>(original.world.get());
    f.visible = 1;
    f.device = 0;
    f.group = 0;
    f.implementation = launch::kBrilliance;
    f.protocol = launch::kProtocol;
    f.job = original.job;
    f.supervisor = original.supervisor;
    f.generation = original.generation.get();
    f.self = original.ranks[static_cast<unsigned>(rank)];
    f.ids = original.ids;
    f.guards = original.budget.guards;
    f.supervisor_alive = f.settings_frozen = f.discrete = true;
    f.mailbox_sections = f.exact_wire = f.eligible = true;
    return f;
}

struct Control {
    ppc::CtlHeader h{};
    ppc::JobLedger ledger_data{};
    ppc::CtlLayout lay;
    int me, count;
    bool mapped = true, partial = false, stop_after = false;
    int calls = 0, failed_round = 0;
    std::array<Descriptor, ppc::kMaxRanks> peers{};

    Control(const Descriptor& d, int r)
        : lay(fixture_layout(static_cast<int>(d.world.get()))), me(r), count(static_cast<int>(d.world.get())) {
        h.magic = ppc::kCtlMagic;
        h.version = ppc::kCtlVersion;
        h.world = count;
        std::memcpy(h.job, d.job.bytes.data(), sizeof h.job);
        h.generation = d.generation.get();
        h.supervisor_pid = d.supervisor.pid.get();
        h.ring_bytes = lay.ring_bytes;
        h.layout_sig = lay.sig;
        h.total_bytes = lay.total;
        for (int i = 0; i < count; ++i) {
            h.rank[i].pid.store(d.ranks[static_cast<unsigned>(i)].process.pid.get());
            h.rank[i].state.store(i == me ? ppc::kRankStarting : ppc::kRankNone);
        }
        ledger_data.limit.store(static_cast<int64_t>(d.budget.job_limit.get()));
        ledger_data.floor.store(static_cast<int64_t>(d.budget.guards.floor.get()));
        peers.fill(d);
    }
    bool on() const { return mapped; }
    int rank() const { return me; }
    int world() const { return count; }
    std::string_view job() const { return "j900-1214"; }
    const ppc::CtlLayout& layout() const { return lay; }
    const ppc::CtlHeader* header() const { return &h; }
    ppc::CtlHeader* header() { return &h; }
    const ppc::JobLedger* ledger() const { return &ledger_data; }
    void set_state(ppc::RankState state) { h.rank[me].state.store(state); }

    int agree_all(const char* tag, const void* mine, int64_t bytes, void* out) {
        CHECK(++calls == 1);
        CHECK(std::string_view(tag) == "ident.launch");
        CHECK(h.rank[me].state.load() == ppc::kRankAgreeing);
        CHECK(bytes == sizeof(Descriptor));
        CHECK(!std::memcmp(mine, &peers[static_cast<unsigned>(me)], sizeof(Descriptor)));
        if (failed_round == 1) return -71;
        for (int r = 0; r < count; ++r)
            if (!partial || r != count - 1) h.rank[r].state.store(ppc::kRankAgreeing);
        std::memcpy(out, peers.data(), sizeof(Descriptor) * static_cast<unsigned>(count));
        return 0;
    }
    int agree_equal(const char* tag, uint64_t hash, int* who) {
        CHECK(++calls == 2);
        CHECK(std::string_view(tag) == "ident.config");
        CHECK(h.rank[me].cfg_hash.load() == hash);
        if (failed_round == 2) { *who = 1; return -72; }
        for (int r = 0; r < count; ++r) h.rank[r].cfg_hash.store(hash);
        if (stop_after) h.stop.store(1);
        return 0;
    }
};

// The model and scalar part of what the ranks compare (ppc_config_seed), with no environment.
// The TP4 case changes the tensor parallelism in this host fixture only.
uint64_t ds_config_hash(int world, int tokens) {
    constexpr std::string_view model = "D:/models/hf/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD/"
                                       "deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad";
    const int64_t values[] = {world, tokens, 1, 32768, 0, 1, 1, 0};
    return ppc::fnv1a(values, sizeof values, ppc::fnv1a(model.data(), model.size()));
}

TEST(brt_ppc_ds1214_tp2_tp4) {
    for (int world : {2, 4}) {
        const auto d = ds1214(world);
        const auto seed = ds_config_hash(world, 512);
        const auto bytes = std::as_bytes(std::span{&d, 1});
        CHECK(std::memcmp(bytes.data(), "BRPL\x01\x00\x00\x00\xf0\x05\x00\x00", 12) == 0);
        Descriptor decoded{};
        REQUIRE(launch::decode(bytes, decoded) == Error::Ok);
        CHECK(!std::memcmp(&decoded, &d, sizeof d));
        CHECK(d.names.control.view() == "Local\\Brilliance-j900-1214-ctl");
        CHECK(d.names.abort.view() == "Local\\Brilliance-j900-1214-abort");
        CHECK(d.names.stop.view() == "Local\\Brilliance-j900-1214-stop");
        CHECK(launch::numbered(d.names.cmd_prefix, 1).view() == "Local\\Brilliance-j900-1214-cmd-1");
        CHECK(launch::numbered(d.names.rpc_prefix, 1).view() == "Local\\Brilliance-j900-1214-rpc-1");
        CHECK(launch::numbered(d.names.ar_prefix, 13).view() == r4d_mbsec::name("j900-1214", 0, world, 13));
        CHECK(launch::numbered(d.names.settle_prefix, 0).view() ==
              "Local\\Brilliance-j900-1214-g0-w" + std::to_string(world) + "-settle-0");
        CHECK(launch::numbered(d.names.ar_prefix, -1).view().empty());
        for (int r = 0; r < world; ++r) {
            Control c(d, r);
            const auto result = agree(decoded, facts(d, r), c, seed);
            CHECK(result.error == Error::Ok);
            CHECK(c.calls == 2);
            CHECK(c.h.rank[r].cfg_hash.load() == ppc::fnv1a(bytes.data(), bytes.size(), seed));
        }
        CHECK(launch::bound_hash(d, seed) != launch::bound_hash(d, ds_config_hash(world, 511)));
        auto other = d;
        other.implementation = 1u /* retired implementation */;
        CHECK(launch::bound_hash(d, seed) != launch::bound_hash(other, seed));
        CHECK(validate(other) == Error::Implementation);
    }
}

TEST(brt_ppc_canonical_packet) {
    const auto good = ds1214(2);
    auto out = good;
    std::array<std::byte, sizeof(Descriptor) + 1> data{};
    std::memcpy(data.data(), &good, sizeof good);
    CHECK(launch::decode(data, out) == Error::Size);
    CHECK(!out.magic.get());
    CHECK(launch::decode(std::span{data}.first(sizeof good - 1), out) == Error::Size);
    CHECK(launch::decode({}, out) == Error::Size);
    auto bad = [&](auto change) {
        auto d = good;
        change(d);
        out = good;
        CHECK(launch::decode(std::as_bytes(std::span{&d, 1}), out) != Error::Ok);
        CHECK(!out.magic.get());
    };
    bad([](auto& d) { d.version = 2; });
    bad([](auto& d) { d.magic = 0; });
    bad([](auto& d) { d.bytes = 1519; });
    bad([](auto& d) { d.world = 1; });
    bad([](auto& d) { d.world = UINT32_MAX; });
    bad([](auto& d) { d.implementation = 0; });
    bad([](auto& d) { d.protocol.step_and_sampler = 1; });
    bad([](auto& d) { d.protocol.control = 0; });
    bad([](auto& d) { d.protocol.mailbox = 2; });
    bad([](auto& d) { d.protocol.sdk = 0; });
    bad([](auto& d) { d.protocol.radiance = 49; });
    bad([](auto& d) { d.group = 1; });
    bad([](auto& d) { d.job.bytes.fill('x'); });
    bad([](auto& d) { d.job.bytes.back() = 'x'; });
    bad([](auto& d) { d.job.bytes[2] = '/'; });
    bad([](auto& d) { d.generation = 0; });
    bad([](auto& d) { d.supervisor.created = 0; });
    bad([](auto& d) { d.ranks[1].process = d.supervisor; });
    bad([](auto& d) { d.ranks[1].process.pid = d.ranks[0].process.pid; });
    bad([](auto& d) { d.ranks[1] = {}; });
    bad([](auto& d) { d.ranks[2].process.pid = 7; });
    bad([](auto& d) { d.ranks[1].physical = 256; });
    bad([](auto& d) { d.ranks[1].physical = d.ranks[0].physical; });
    bad([](auto& d) { d.names.control.bytes[0] = 'G'; });
    bad([](auto& d) { d.names.ar_prefix.bytes.back() = '0'; });
    bad([](auto& d) { d.names.settle_prefix = d.names.ar_prefix; });
    bad([](auto& d) { d.ring_bytes = ppc::kMiB + 1; });
    bad([](auto& d) { d.ring_bytes = 257 * ppc::kMiB; });
    bad([](auto& d) { d.layout_sig = 0; });
    bad([](auto& d) { d.ids.plugins = {}; });
    for (auto bdf : {"0000:03:00.0", "0000:03:01.0", "0001:09:00.0", "0000:09:20.0",
                     "0000:09:00.8", "0000:0A:00.0", "0000:09:00", "0000:09:00.0!"})
        bad([&](auto& d) { CHECK(d.ranks[1].bdf.set(bdf)); });
    auto max = good;
    CHECK(max.job.set(std::string(64, 'a')));
    CHECK(launch::seal(max, fixture_layout(2)) == Error::Ok);
    CHECK(max.job.set(std::string(65, 'a')));
    CHECK(launch::seal(max, fixture_layout(2)) != Error::Ok);
    CHECK(!max.job.set(std::string_view("a\0b", 3)));
    CHECK(max.job.view().empty());
}

TEST(brt_ppc_lower_only) {
    auto d = ds1214(2);
    auto& b = d.budget;
    b.guards = {8 * GiB, 32 * GiB, 60 * GiB, 58 * GiB};
    b.projected_cap = d.ranks[0].cap = d.ranks[1].cap = 32 * GiB;
    b.job_limit = 58 * GiB;
    CHECK(validate(d) == Error::Ok);
    b.job_limit = 60 * GiB;
    CHECK(validate(d) == Error::Budget);
    b.guards.env_limit = 80 * GiB;
    CHECK(validate(d) == Error::Ok);
    b.guards.yaml_limit = 80 * GiB;
    b.job_limit = 64 * GiB;
    CHECK(validate(d) == Error::Ok);
    b.job_limit = 64 * GiB + 1;
    CHECK(validate(d) == Error::Budget);
    b.available = 50 * GiB;
    const auto room = 42 * GiB - rad::ppc::job_misc(2);  // 50 - 8 floor, less the job's allowances
    b.job_limit = room;
    REQUIRE(validate(d) == Error::Ok);
    auto refuse = [&](auto change) {
        auto x = d;
        change(x);
        CHECK(validate(x) == Error::Budget);
    };
    refuse([](auto& x) { x.budget.job_limit = 0; });
    refuse([&](auto& x) { x.budget.job_limit = room + 1; });
    refuse([](auto& x) { x.budget.available = UINT64_MAX; });
    refuse([](auto& x) { x.budget.available = 18 * GiB; });
    refuse([](auto& x) { x.budget.guards.floor = 5 * GiB; });
    refuse([](auto& x) { x.budget.guards.process_override = 32 * GiB + 1; });
    refuse([](auto& x) { x.budget.projected_cap = 33 * GiB; });
    refuse([](auto& x) { x.ranks[0].cap = 33 * GiB; });
    refuse([](auto& x) { x.budget.shared_min = 2 * GiB; });
    refuse([](auto& x) { x.ranks[0].shared = 0; });
    d = ds1214(2);
    d.ranks[0].cap = 98 * GiB + 1;
    CHECK(validate(d) == Error::Budget);  // margin even without an override
}

TEST(brt_ppc_rank_mismatch_before_agreement) {
    const auto d = ds1214(4);
    auto bad = [&](auto change, Error expected) {
        Control c(d, 2);
        auto f = facts(d, 2);
        change(f);
        CHECK(agree(d, f, c, 111).error == expected);
        CHECK(c.calls == 0);
    };
    bad([](auto& f) { f.implementation = 1u /* retired implementation */; }, Error::Implementation);
    bad([](auto& f) { f.settings_frozen = false; }, Error::Incomplete);
    bad([](auto& f) { f.supervisor_alive = false; }, Error::Incomplete);
    bad([](auto& f) { f.eligible = false; }, Error::Incomplete);
    bad([](auto& f) { f.exact_wire = false; }, Error::Protocol);
    bad([](auto& f) { f.mailbox_sections = false; }, Error::Protocol);
    bad([](auto& f) { f.group = 1; }, Error::Protocol);
    bad([](auto& f) { f.protocol.mailbox = 3; }, Error::Protocol);
    bad([](auto& f) { f.ids.executable[31] ^= 1; }, Error::Identity);
    bad([](auto& f) { f.ids.runtime[0] ^= 1; }, Error::Identity);
    bad([](auto& f) { f.ids.plugins[1] ^= 1; }, Error::Identity);
    bad([](auto& f) { f.ids.config[4] ^= 1; }, Error::Identity);
    bad([](auto& f) { f.rank = -1; }, Error::Job);
    bad([](auto& f) { f.world = 3; }, Error::Job);
    bad([](auto& f) { f.job.bytes[0] = 'k'; }, Error::Job);
    bad([](auto& f) { ++f.generation; }, Error::Job);
    bad([](auto& f) { f.supervisor.created = 90; }, Error::Process);
    bad([](auto& f) { f.self.process.pid = 9123; }, Error::Process);
    bad([](auto& f) { f.self.process.created = 10101; }, Error::Process);
    bad([](auto& f) { f.visible = 2; }, Error::Device);
    bad([](auto& f) { f.device = 1; }, Error::Device);
    bad([](auto& f) { f.discrete = false; }, Error::Device);
    bad([](auto& f) { f.self.physical = 1; }, Error::Device);
    bad([](auto& f) { CHECK(f.self.bdf.set("0000:06:00.1")); }, Error::Device);
    bad([](auto& f) { f.self.cap = 0; }, Error::Budget);
    bad([](auto& f) { f.guards.env_limit = GiB; }, Error::Budget);
    auto swapped = d;
    std::swap(swapped.ranks[0], swapped.ranks[2]);
    CHECK(validate(swapped) == Error::Ok);
    CHECK(launch::check_rank(swapped, facts(d, 2)) == Error::Process);
}

TEST(brt_ppc_joined_mailbox) {
    for (int world : {2, 4}) {
        const auto d = ds1214(world);
        r4d_mbsec::Layout l{};
        REQUIRE(r4d_mbsec::make_layout(&l, world, 2, 131072, 73728, 64, 0, r4d_mbsec::kSlotsNonCoherent));
        r4d_mbsec::Hdr h{};
        REQUIRE(r4d_mbsec::claim(&h, l).empty());
        const auto name = r4d_mbsec::name("j900-1214", 0, world, 2);
        const auto check = [&] { return launch::check_mailbox(d, 2, name, h, l); };
        CHECK(check() == Error::Incomplete);
        h.arrive.store(d.world.get());
        CHECK(check() == Error::Process);
        for (unsigned i = 0; i < d.world.get(); ++i) h.pid[i].store(d.ranks[i].process.pid.get());
        CHECK(check() == Error::Ok);
        CHECK(launch::check_mailbox(d, 3, name, h, l) == Error::Names);
        h.dev[1].store(1);
        CHECK(check() == Error::Device);
        h.dev[1].store(0);
        h.sig.store(l.sig ^ 1);
        CHECK(check() == Error::Protocol);
        h.sig.store(l.sig);
        h.abort.store(1);
        CHECK(check() == Error::Stopped);
    }
}

TEST(brt_ppc_partial_start_or_loss) {
    const auto d = ds1214(4);
    const auto f = facts(d, 0);
    auto bad = [&](auto change, Error expected, int rounds) {
        Control c(d, 0);
        change(c);
        const auto result = agree(d, f, c, 111);
        CHECK(result.error == expected);
        CHECK(c.calls == rounds);
        if (c.failed_round == 1) CHECK(result.status == -71);
        if (c.failed_round == 2) CHECK(result.status == -72 && result.who == 1);
    };
    bad([](auto& c) { c.mapped = false; }, Error::Control, 0);
    bad([](auto& c) { c.me = 2; }, Error::Control, 0);
    bad([](auto& c) { c.h.magic = 0; }, Error::Control, 0);
    bad([](auto& c) { ++c.h.generation; }, Error::Control, 0);
    bad([](auto& c) { ++c.h.supervisor_pid; }, Error::Control, 0);
    bad([](auto& c) { ++c.h.layout_sig; }, Error::Control, 0);
    bad([](auto& c) { ++c.h.total_bytes; }, Error::Control, 0);
    bad([](auto& c) { c.h.job[71] = 'x'; }, Error::Control, 0);
    bad([](auto& c) { c.h.rank[3].pid.store(0); }, Error::Process, 0);
    bad([](auto& c) { c.h.rank[3].state.store(ppc::kRankFailed); }, Error::Incomplete, 0);
    bad([](auto& c) { c.h.abort.store(1); }, Error::Stopped, 0);
    bad([](auto& c) { c.ledger_data.floor.store(0); }, Error::Budget, 0);
    bad([](auto& c) { c.ledger_data.limit.store(-1); }, Error::Budget, 0);
    bad([](auto& c) { c.partial = true; }, Error::Incomplete, 1);
    bad([](auto& c) { c.peers[3].implementation = 1u /* retired implementation */; }, Error::Peer, 1);
    bad([](auto& c) { c.peers[1].ids.plugins[0] ^= 1; }, Error::Peer, 1);
    bad([](auto& c) { std::swap(c.peers[1].ranks[2], c.peers[1].ranks[3]); }, Error::Peer, 1);
    bad([](auto& c) { c.failed_round = 1; }, Error::Agreement, 1);
    bad([](auto& c) { c.failed_round = 2; }, Error::Agreement, 2);
    bad([](auto& c) { c.stop_after = true; }, Error::Stopped, 2);
}
#if defined(_WIN32)
TEST(brt_ppc_publish_once_across_real_control_views) {
    for (int world : {2, 4}) {
        auto d = ds1214(world);
        const auto pid = GetCurrentProcessId();
        const auto generation = GetTickCount64();
        const auto job = ppc::make_job_id(pid, generation);
        REQUIRE(d.job.set(job));
        ppc::Ctl owner, reader;
        REQUIRE(owner.create(job, world, ppc::kDefaultRingBytes, generation) == 0);
        d.generation = generation;
        // One process maps both views for the fixture. A real supervisor
        // cannot own its child's PID, so simulate the independent authority.
        d.supervisor.pid = pid + 100;
        owner.header()->supervisor_pid = d.supervisor.pid.get();
        for (int i = 0; i < world; ++i) d.ranks[i].process.pid = pid + i;
        REQUIRE(launch::seal(d, owner.layout()) == Error::Ok);
        owner.ledger_set_limit(d.budget.job_limit.get());
        owner.ledger()->floor.store(d.budget.guards.floor.get());
        REQUIRE(reader.open(job, 0, world) == 0);
        Descriptor copy{};
        CHECK(launch::snapshot(reader, copy) == Error::Incomplete);
        CHECK(launch::publish(owner, d) == Error::Process);
        for (int r = 1; r < world; ++r) owner.header()->rank[r].pid.store(pid + r);
        CHECK(launch::publish(reader, d) == Error::Control);
        REQUIRE(launch::publish(owner, d) == Error::Ok);
        CHECK(launch::publish(owner, d) == Error::Control);
        REQUIRE(launch::snapshot(reader, copy) == Error::Ok);
        CHECK(std::memcmp(&d, &copy, sizeof d) == 0);
        owner.header()->generation++;
        CHECK(launch::snapshot(reader, copy) == Error::Control);
        CHECK(copy.magic.get() == 0);
        owner.header()->generation--;
        owner.header()->launch_bytes.store(UINT32_MAX);
        CHECK(launch::snapshot(reader, copy) == Error::Incomplete);
        owner.header()->launch_bytes.store(4096);
        CHECK(launch::snapshot(reader, copy) == Error::Size);
    }
}
#endif

}  // namespace

RAD_TEST_MAIN()
