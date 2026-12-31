/* Synthetic Windows CPU fixture. No processes, model reads, DLL loading,
 * device operations, live control section or transport hooks. */
#if defined(_WIN32)
#include "rad_test.h"
#include "brt/ppc_round_win32.h"
#include "brt/ppc_sample_win32.h"

#include <functional>
#include <type_traits>

namespace {
namespace ag = brl::brt::ppc_agreement;
namespace pi = brl::brt::ppc_inputs;
namespace images = brl::brt::ppc_images;
namespace wire = brl::brt::ppc_launch;
namespace ppc = rad::ppc;
using ag::Family;
using ag::detail::Round;
using ag::detail::Vote;
using wire::Digest;
using wire::Error;
constexpr auto ernie = Family::Ernie55Iq3rsDspark;
constexpr auto glm = Family::Glm53FlashMtp;
constexpr std::uint64_t seed = 0x7351204;
static_assert(!std::is_copy_constructible_v<Round> && !std::is_move_constructible_v<Round>);

Digest hex(std::string_view s) {
    Digest d{};
    const auto digit = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
    CHECK(s.size() == 2 * d.size());
    for (std::size_t i = 0; i < d.size(); ++i)
        d[i] = static_cast<std::uint8_t>(digit(s[2*i]) * 16 + digit(s[2*i+1]));
    return d;
}

struct Close {
    int calls{};
    brl::brt::card_file::Finish result{true, true};
    auto finish() { ++calls; return result; }
};
struct Files : Close {
    images::Observation held;
    bool evidence(images::Observation& out) { out = held; return true; }
};
struct Local {
    Close inputs;
    Files files;
    pi::RankEvidence use;
    wire::RankFacts facts;
    ag::Cleanup trace{};
    bool active{}, picked = true, consumed = true;
    int loads{}, samples{};
    std::function<void()> after_pick;

    bool sample(wire::RankFacts& out) { ++samples; out = facts; return true; }
    bool idle() const { return !active; }
    bool witness(Digest binding, pi::RankEvidence& out) {
        out = use;
        return consumed && binding == out.inputs.binding;
    }
    bool inspect(int rank, const ag::Authority& a, std::span<const Digest> manifest,
                 ag::Cleanup& cleanup) {
        ++loads;
        CHECK(rank == use.rank);
        CHECK(manifest.size() == files.held.bytes.size());
        CHECK(std::equal(manifest.begin(), manifest.end(), files.held.bytes.begin(), files.held.bytes.end()));
        CHECK(a.files == files.held);
        cleanup = trace;
        if (after_pick) after_pick();
        return picked;
    }
};

struct Control {
    ppc::CtlHeader h{};
    ppc::JobLedger budget{};
    ppc::CtlLayout lay{};
    wire::Descriptor d{};
    int me{}, rounds{}, cancelled{};
    Vote expected{};
    std::array<Vote, 4> peers{};
    std::function<void(int)> after;

    bool on() const { return true; }
    bool stopped() const { return h.stop.load() != 0; }
    bool aborted() const { return h.abort.load() != 0; }
    int rank() const { return me; }
    int world() const { return 4; }
    std::string_view job() const { return "w6-fixture"; }
    const auto& layout() const { return lay; }
    auto* header() { return &h; }
    const auto* header() const { return &h; }
    const auto* ledger() const { return &budget; }
    void set_state(rad::ppc::RankState state) { h.rank[me].state.store(state); }

    int agree_all(const char* tag, const void* mine, std::int64_t bytes, void* out) {
        ++rounds;
        CHECK(h.rank[me].state.load() == ppc::kRankAgreeing);
        if (rounds == 1) {
            CHECK(std::string_view(tag) == (expected.common.version.get() == 2
                                             ? "ident.w6.v2" : "ident.w6.v1"));
            CHECK(bytes == sizeof(Vote));
            if (bytes != sizeof(Vote)) return -1;
            CHECK(*static_cast<const Vote*>(mine) == expected);
            std::memcpy(out, peers.data(), sizeof peers);
            for (int i = 0; i < 4; ++i) h.rank[i].state.store(ppc::kRankAgreeing);
        } else {
            CHECK(rounds == 2);
            CHECK(std::string_view(tag) == "ident.launch");
            CHECK(bytes == sizeof d);
            if (bytes != sizeof d) return -1;
            CHECK(!std::memcmp(mine, &d, sizeof d));
            for (int i = 0; i < 4; ++i)
                std::memcpy(static_cast<std::byte*>(out) + i * sizeof d, &d, sizeof d);
        }
        if (after) after(rounds);
        return rounds == cancelled ? RAD_E_CANCELLED : 0;
    }
    int agree_equal(const char* tag, std::uint64_t hash, int*) {
        CHECK(++rounds == 3);
        CHECK(std::string_view(tag) == "ident.config");
        const auto& c = peers[0].common;
        CHECK(hash == wire::bound_hash(d, ppc::fnv1a(&c, sizeof c, seed)));
        for (int i = 0; i < 4; ++i) h.rank[i].cfg_hash.store(hash);
        if (after) after(rounds);
        return rounds == cancelled ? RAD_E_CANCELLED : 0;
    }
};

struct Fixture {
    Round round;
    Control ctl;
    Local local;
    ag::Authority a;
    std::vector<Digest> approved;
    std::array<int, 66> tokens{};

    explicit Fixture(Family family = ernie, int rank = 0) {
        const bool overlay = family == ernie;
        const auto& l = overlay ? pi::detail::ernie : pi::detail::glm;
        auto& e = local.use.inputs;
        local.use.rank = rank;
        a.family = e.family = family;
        e.arch = l.arch;
        e.quant = "";
        e.trunk = l.trunk;
        e.rows = l.rows;
        e.source = overlay ? pi::Source::External : pi::Source::Vocabulary;
        e.tables = {hex(l.header), hex(l.directory), hex(l.metadata), hex(l.strings)};
        e.chat = hex(l.chat);
        e.profile = hex(l.rule.profile_sha);
        e.expert = hex(l.rule.expert_sha);
        e.expert_identity.fill(85);
        e.binding.fill(86);
        a.inputs = e.binding;
        a.files.binding.fill(87);
        approved.resize(ag::detail::plugins(family) + std::size(images::detail::adjacent) + 1);
        for (std::size_t i = 0; i < approved.size(); ++i)
            approved[i].fill(static_cast<std::uint8_t>(i + 1));
        a.files.bytes = approved;
        local.files.held = a.files;

        auto& t = local.trace;
        t.finished = true;
        t.count = overlay ? 66 : 65;
        t.observations = 2 * t.count + 2;
        using Phase = brl::brt::ppc_trace::detail::Phase;
        for (std::size_t i = 0; i < t.count; ++i) {
            const bool keep = overlay ? (i == 0 || i == 4 || i == 5 || i >= 8)
                                      : (i == 0 || (i >= 2 && i <= 5) || i >= 7);
            t.rows[i] = {&tokens[i], keep ? Phase::Registered : Phase::Filter, 0, keep};
        }

        ctl.me = rank;
        auto& d = ctl.d;
        d.world = 4;
        d.implementation = wire::kBrilliance;
        CHECK(d.job.set(ctl.job()));
        d.supervisor = {900, 15000};
        d.generation = 71;
        CHECK(ag::identities(family, e, approved, d.ids));
        CHECK(d.ids.executable == approved.back());
        CHECK(d.ids.runtime == approved[t.count + 1]);
        constexpr auto gib = ppc::kGiB;
        d.budget.guards.floor = 6 * gib;
        d.budget.guards.yaml_limit = 100 * gib;
        d.budget.available = 112 * gib;
        d.budget.shared_min = 100 * gib;
        d.budget.projected_cap = 100 * gib - ppc::kPinMargin;
        d.budget.job_limit = 106 * gib - ppc::job_misc(4);   // 112 - 6 floor, less the job's allowances
        const char* bdf[] = {"0000:03:00.0", "0000:09:00.0", "0000:06:00.0", "0000:20:00.0"};
        for (unsigned i = 0; i < 4; ++i) {
            auto& r = d.ranks[i];
            r.process = {910 + i, 15100 + i};
            r.physical = (i + 2) % 4;
            CHECK(r.bdf.set(bdf[i]));
            r.shared = d.budget.shared_min;
            r.cap = d.budget.projected_cap;
        }
        ctl.lay.ring_bytes = ppc::kDefaultRingBytes;
        ctl.lay.sig = 0x340011;
        ctl.lay.total = 64 * ppc::kMiB;
        CHECK(wire::seal(d, ctl.lay) == Error::Ok);
        CHECK(ag::generation(d, a.generation));

        auto& h = ctl.h;
        h.magic = ppc::kCtlMagic;
        h.version = ppc::kCtlVersion;
        h.world = 4;
        std::memcpy(h.job, d.job.bytes.data(), sizeof h.job);
        h.generation = d.generation.get();
        h.supervisor_pid = d.supervisor.pid.get();
        h.ring_bytes = ctl.lay.ring_bytes;
        h.layout_sig = ctl.lay.sig;
        h.total_bytes = ctl.lay.total;
        std::memcpy(h.launch, &d, sizeof d);
        h.launch_bytes.store(sizeof d);
        ctl.budget.floor.store(6 * gib);
        ctl.budget.limit.store(d.budget.job_limit.get());
        ag::detail::Common c{};
        c.version = 1;
        c.family = static_cast<unsigned>(family);
        c.generation = a.generation;
        c.inputs = a.inputs;
        c.profile = e.profile;
        c.images = a.files.binding;
        c.selected = approved[overlay ? 16 : 23];  // 8+8 and 7+16
        CHECK(c.arch.set(e.arch));
        c.empty_quant = 1;
        for (unsigned i = 0; i < 4; ++i) {
            h.rank[i].pid.store(d.ranks[i].process.pid.get());
            h.rank[i].state.store(ppc::kRankStarting);
            ctl.peers[i] = {c, i, d.ranks[i]};
        }
        ctl.expected = ctl.peers[static_cast<unsigned>(rank)];
        auto& f = local.facts;
        f.rank = rank;
        f.world = 4;
        f.visible = 1;
        f.device = f.group = 0;
        f.implementation = wire::kBrilliance;
        f.protocol = wire::kProtocol;
        f.job = d.job;
        f.supervisor = d.supervisor;
        f.generation = d.generation.get();
        f.self = d.ranks[static_cast<unsigned>(rank)];
        f.ids = d.ids;
        f.guards = d.budget.guards;
        f.supervisor_alive = f.settings_frozen = f.discrete = true;
        f.mailbox_sections = f.exact_wire = f.eligible = true;
    }
    wire::Result run() { return round.run(ctl, local, ctl.d, a, approved, seed); }
    ag::Report finish() { return round.finish(local.files, local.inputs); }
};

namespace sampling = brl::brt::ppc_sample;

TEST(w6_sample_local_device_policy_and_guarded_identities) {
    for (auto family : {ernie, glm}) {
        Fixture fixture(family, 3);
        rad::Config c;
        c.ppc_rank = 3;
        c.tp = 4;
        c.process_per_card = true;
        c.ppc_pin_limit_gib = 100;
        c.p2p = rad::RAD_P2P_OFF;
        brl::brt::ppc_rank::Inputs env;
        env.values = {{brl::brt::kRankRuntime, "brt-3"}, {"HIP_VISIBLE_DEVICES", "1"},
                      {"BRILLIANCE_MAILBOX_SECTIONS", "on"}, {ppc::kEnvRank, "3"},
                      {ppc::kEnvWorld, "4"}, {ppc::kEnvSupervisor, "900"},
                      {ppc::kEnvJob, "w6-fixture"}};
        sampling::Assignment a{1, 32, 71};
        wire::RankFacts f;
        DWORD parent{};
        const auto policy = [&] {
            return sampling::detail::policy(env, a, c, ppc::kDefaultRingBytes, f, parent);
        };
        REQUIRE(policy());
        CHECK(f.rank == 3 && f.world == 4 && parent == 900 && f.self.physical.get() == 1);
        CHECK(f.guards == fixture.ctl.d.budget.guards && f.visible == -1 && f.device == -1);
        CHECK(!f.eligible && !f.settings_frozen && !sampling::detail::card(a, f));
        f.visible = 1;
        f.device = 0;
        f.discrete = true;
        REQUIRE(f.self.bdf.set("0000:20:00.0"));
        f.self.shared = 100 * ppc::kGiB;
        f.self.cap = 100 * ppc::kGiB - ppc::kPinMargin;
        REQUIRE(sampling::detail::card(a, f));
        const auto good = f;
        for (int n : {-1, 0, 2, 4}) {
            f.visible = n;
            CHECK(!sampling::detail::card(a, f));
        }
        f = good;
        f.device = 1;
        CHECK(!sampling::detail::card(a, f));
        f = good;
        f.discrete = false;
        CHECK(!sampling::detail::card(a, f));
        f = good;
        f.self.cap = good.self.cap.get() + 1;
        CHECK(!sampling::detail::card(a, f));
        f = good;
        a.bus = 20;  // decimal 20 is not PCI bus 0x20
        CHECK(!sampling::detail::card(a, f));
        a.bus = 32;

        auto& images_here = fixture.local.files.held;
        auto& used = fixture.local.use;
        REQUIRE(sampling::detail::identities(used, images_here, f));
        CHECK(f.ids == fixture.ctl.d.ids);
        images_here.bytes.back()[0] ^= 1;
        REQUIRE(sampling::detail::identities(used, images_here, f));
        CHECK(f.ids.executable != fixture.ctl.d.ids.executable && f.ids.plugins != fixture.ctl.d.ids.plugins);
        used.inputs.binding[0] ^= 1;
        REQUIRE(sampling::detail::identities(used, images_here, f));
        CHECK(f.ids.config != fixture.ctl.d.ids.config);
        images_here.bytes.pop_back();
        CHECK(!sampling::detail::identities(used, images_here, f));

        const auto clean = env;
        for (const auto& [key, value] : std::map<std::string, std::string>{
                 {brl::brt::kRankRuntime, "reference"}, {brl::brt::ppc_rank::kBound, "1"},
                 {"HIP_VISIBLE_DEVICES", "1,2"}, {"CUDA_VISIBLE_DEVICES", "1"},
                 {"BRILLIANCE_MAILBOX_SECTIONS", "off"}, {ppc::kEnvPpc, "0"},
                 {ppc::kEnvRamFloor, "5"}, {ppc::kEnvPinLimit, "oops"},
                 {"BRILLIANCE_PIN_LIMIT_GIB", "2.5"}, {ppc::kEnvRingMib, "8"},
                 {brl::brt::ppc_rank::kGeneration, "72"}, {ppc::kEnvRank, "0"}}) {
            env = clean;
            env.values[key] = value;
            CHECK(!policy());
        }
        env = clean;
        a.physical = 3;
        CHECK(!policy());
        a.physical = 1;
        env.values[ppc::kEnvRamFloor] = "7.5";
        env.values[ppc::kEnvPinLimit] = "40";
        env.values["BRILLIANCE_PIN_LIMIT_GIB"] = "12";
        REQUIRE(policy());
        CHECK(f.guards.floor.get() == 15 * ppc::kGiB / 2 &&
              f.guards.process_override.get() == 12 * ppc::kGiB &&
              f.guards.env_limit.get() == 40 * ppc::kGiB);
        c.ppc_pin_limit_gib = 101;
        CHECK(!policy());
        c.ppc_pin_limit_gib = 100;
        c.tp_wire_exact = 0;
        CHECK(!policy());
    }
}

// Exercise the second vote and the journal transition with the existing
// control fixture. These never claim an actual loader or module observation.
struct Held : Local {
    using Phase = brl::brt::ppc_trace::detail::Phase;
    using Outcome = brl::brt::ppc_order::Outcome;
    brl::brt::ppc_order::Trace pick;
    ag::Cleanup closed;
    Fixture& f;
    int visits{};
    bool live = true;
    std::function<wire::Result()> use_selected;

    explicit Held(Fixture& source) : Local(source.local), closed(trace), f(source) {
        auto& ctl = f.ctl;
        ctl.expected.common.version = 2;
        for (auto& peer : ctl.peers) peer.common.version = 2;
        pick.binding = f.a.files.binding;
        pick.container_id = pick.selected_name = pick.selected_id = use.inputs.arch;
        pick.container_quant = pick.selected_quant = "";
        trace.finished = false;
        for (std::size_t i = 0; i < trace.count; ++i) {
            auto& row = trace.rows[i];
            if (row.transferred) {
                row.phase = Phase::Pending;
                --trace.observations;
            }
            auto& stage = pick.stages.emplace_back();
            stage.handle = row.handle;
            stage.image.sha = f.approved[i];
            stage.outcome = row.transferred ? Outcome::Registered : Outcome::FilteredAndClosed;
            if (stage.image.sha == ctl.expected.common.selected) pick.selected = row.handle;
        }
    }
    const auto& selection_trace() const { return pick; }
    bool idle() const { return live && Local::idle(); }
    wire::Result visit() {
        ++visits;
        CHECK(f.ctl.rounds == 3);
        CHECK(live && !trace.finished && !trace.clean());
        CHECK(inputs.calls == 0 && files.calls == 0);
        return use_selected ? use_selected() : wire::Result{Error::Ok};
    }
    wire::Result run() { return f.round.run(f.ctl, *this, f.ctl.d, f.a, f.approved, seed); }
    ag::Report finish() { return f.round.finish(files, inputs); }
};

TEST(w6_held_pick_all_ranks_visit_after_ident_then_exact_settlement) {
    for (auto family : {ernie, glm}) for (int i = 0; i < 4; ++i) {
        Fixture f(family, i);
        Held h(f);
        f.ctl.after = [&](int) { CHECK(h.visits == 0 && !h.trace.finished); };
        REQUIRE(h.run().error == Error::Ok);
        CHECK(h.loads == 1 && h.visits == 1);
        const auto before = f.round.cleanup();
        CHECK(!before.clean());
        CHECK(!ag::detail::settled(before, before));
        CHECK(ag::detail::settled(before, h.closed));
        const auto reject = [&](auto change) {
            auto bad = h.closed;
            change(bad);
            CHECK(!ag::detail::settled(before, bad));
        };
        reject([](auto& c) { --c.count; });
        reject([](auto& c) { ++c.observations; });
        reject([](auto& c) { c.mapping_failed = true; });
        reject([](auto& c) { c.finished = false; });
        reject([](auto& c) { c.rows[0].phase = Held::Phase::Pending; });
        reject([](auto& c) { c.rows[0].status = -1; });
        reject([](auto& c) { c.rows[0].transferred = false; });
        reject([](auto& c) { c.rows[0].handle = c.rows[1].handle; });
        reject([](auto& c) { c.rows[1].phase = Held::Phase::Registered; });
        CHECK(h.finish().complete());
        CHECK(!h.finish().complete());
        CHECK(h.run().error != Error::Ok && h.visits == 1);
        CHECK(h.inputs.calls == 1 && h.files.calls == 1);
    }
}

TEST(w6_held_refuses_closed_or_substituted_pick_before_voting) {
    for (auto family : {ernie, glm}) {
        const auto reject = [family](auto change) {
            Fixture f(family);
            Held h(f);
            change(h);
            CHECK(h.run().error == Error::Identity);
            CHECK(!h.visits && !f.ctl.rounds);
            CHECK(!h.finish().complete());
        };
        reject([](auto& h) { h.trace = h.closed; });
        reject([](auto& h) { h.trace.rows[0].phase = Held::Phase::Registered; });
        reject([](auto& h) { h.trace.rows[1].status = -1; });
        reject([](auto& h) { --h.trace.observations; });
        reject([](auto& h) { h.trace.mapping_failed = true; });
        reject([](auto& h) { h.pick.selected = h.trace.rows[0].handle; });
        reject([](auto& h) { h.pick.selected_quant.reset(); });
        reject([](auto& h) { h.pick.binding[0] ^= 1; });
        reject([](auto& h) { h.pick.stages.back().image.sha[0] ^= 1; });
        reject([](auto& h) { h.pick.stages[0].outcome = Held::Outcome::FilteredAndClosed; });
        reject([](auto& h) { h.pick.stages.back().handle = h.trace.rows[0].handle; });
    }
}

TEST(w6_held_rejects_inspection_peers_and_loss_during_agreement) {
    for (auto family : {ernie, glm}) {
        Fixture f(family);
        Held h(f);
        f.ctl.peers[2].common.version = 1;
        const auto r = h.run();
        CHECK(r.error == Error::Peer && r.who == 2 && !h.visits);
        CHECK(!h.finish().complete());
        for (int step : {1, 2, 3}) {
            Fixture g(family);
            Held k(g);
            g.ctl.after = [&](int n) { if (n == step) k.live = false; };
            CHECK(k.run().error != Error::Ok);
            CHECK(!k.visits && !k.finish().complete());
        }
    }
}

TEST(w6_held_callback_failure_or_drift_still_finishes_both_guards) {
    for (auto family : {ernie, glm}) {
        for (int mode : {0, 1, 2, 3, 4}) {
            Fixture f(family);
            Held h(f);
            h.use_selected = [&]() -> wire::Result {
                if (mode == 0) return {Error::Agreement, 3, RAD_E_CANCELLED};
                if (mode == 1) throw 1;
                if (mode == 2) h.live = false;
                if (mode == 3) f.ctl.h.rank[1].cfg_hash.store(0);
                if (mode == 4) h.files.held.bytes.back()[0] ^= 1;
                return {Error::Ok};
            };
            const auto r = h.run();
            CHECK(r.error != Error::Ok && h.visits == 1);
            if (mode == 0) CHECK(r.who == 3 && r.status == RAD_E_CANCELLED);
            CHECK(!h.finish().complete());
            CHECK(h.inputs.calls == 1 && h.files.calls == 1);
        }
    }
}

TEST(w6_both_families_all_four_rank_positions_and_checked_release) {
    for (auto family : {ernie, glm}) {
        for (int i = 0; i < 4; ++i) {
            Fixture f(family, i);
            REQUIRE(f.run().error == Error::Ok);
            CHECK(f.ctl.rounds == 3);
            CHECK(f.local.loads == 1);
            CHECK(f.local.samples >= 4);
            CHECK(f.round.cleanup().clean());
            CHECK(f.finish().complete());
            CHECK(!f.finish().complete());
            CHECK(f.run().error != Error::Ok);
            CHECK(f.local.files.calls == 1 && f.local.inputs.calls == 1);
        }
    }
}

TEST(w6_generation_commits_every_rank_and_supervisor) {
    Fixture f;
    const auto changed = [&](auto change) {
        auto d = f.ctl.d;
        change(d);
        Digest next{};
        CHECK(ag::generation(d, next));
        CHECK(next != f.a.generation);
    };
    changed([](auto& d) { d.supervisor.created = 90; });
    changed([](auto& d) { d.generation = 72; });
    changed([](auto& d) { d.ids.plugins[0] ^= 1; });
    for (int i = 0; i < 4; ++i)
        changed([&](auto& d) { d.ranks[i].process.created = 81; });
    const auto invalid = [&](auto change) {
        auto d = f.ctl.d;
        change(d);
        auto stale = f.a.generation;
        CHECK(!ag::generation(d, stale));
        CHECK(stale == Digest{});
    };
    invalid([](auto& d) { d.world = 2; });
    invalid([](auto& d) { d.implementation = 1u /* retired implementation */; });
    invalid([](auto& d) { d.generation = 0; });
    invalid([](auto& d) { d.budget.guards.yaml_limit = 0; });
    invalid([](auto& d) { d.ranks[2].process = d.ranks[1].process; });
    invalid([](auto& d) { d.ranks[0].physical = d.ranks[3].physical; });
    invalid([](auto& d) { d.ranks[1].bdf = d.ranks[2].bdf; });
}

TEST(w6_fail_before_inspection_on_stale_or_unwitnessed_inputs) {
    const auto reject = [](auto change) {
        Fixture f;
        change(f);
        CHECK(f.run().error != Error::Ok);
        CHECK(f.run().error != Error::Ok);
        CHECK(f.local.loads == 0 && f.ctl.rounds == 0);
        CHECK(!f.finish().complete());
        CHECK(f.local.files.calls == 1 && f.local.inputs.calls == 1);
    };
    reject([](auto& f) { f.a.family = glm; });
    reject([](auto& f) { f.a.family = Family::Unsupported; });
    reject([](auto& f) { f.a.generation[6] ^= 1; });
    reject([](auto& f) { f.a.inputs[6] ^= 1; });
    reject([](auto& f) { f.a.files.binding = {}; });
    reject([](auto& f) { f.approved.pop_back(); });
    reject([](auto& f) { f.approved[0][0] ^= 1; });
    for (size_t i = 0; i < std::size(images::detail::adjacent); ++i)
        if (images::detail::id::rank_dll(images::detail::adjacent[i]))
            reject([i](auto& f) { f.approved[f.local.trace.count + i][0] ^= 1; });
    reject([](auto& f) { f.a.files.bytes[2] = f.approved[2] = {}; });
    reject([](auto& f) { f.a.files.bytes[1][4] ^= 1; f.approved = f.a.files.bytes; });
    reject([](auto& f) { f.local.use.rank = 2; });
    reject([](auto& f) { f.local.consumed = false; });
    reject([](auto& f) { f.local.use.inputs.arch = "glm5next"; });
    reject([](auto& f) { f.local.use.inputs.quant.reset(); });
    reject([](auto& f) { f.local.use.inputs.quant = "unknown"; });
    reject([](auto& f) { f.local.use.inputs.source = pi::Source::Vocabulary; });
    reject([](auto& f) { f.local.use.inputs.expert_identity = {}; });
    reject([](auto& f) { f.local.use.inputs.binding[0] ^= 1; });
    reject([](auto& f) { f.local.use.inputs.profile[0] ^= 1; });
    reject([](auto& f) { f.local.use.inputs.chat[0] ^= 1; });
    reject([](auto& f) { f.local.use.inputs.tables.directory[0] ^= 1; });
    reject([](auto& f) { ++f.local.use.inputs.rows; });
    reject([](auto& f) { f.local.facts.self.process.created = 101; });
    reject([](auto& f) { f.local.facts.eligible = false; });
    reject([](auto& f) { f.local.facts.supervisor_alive = false; });
    reject([](auto& f) { f.local.facts.exact_wire = false; });
    reject([](auto& f) { f.local.facts.settings_frozen = false; });
    reject([](auto& f) { f.local.facts.rank = -1; });
    reject([](auto& f) { f.ctl.h.launch_bytes.store(0); });
    reject([](auto& f) { f.ctl.h.launch[80] ^= 1; });
    reject([](auto& f) { ++f.ctl.h.generation; });
    reject([](auto& f) { f.ctl.h.rank[3].pid.store(0); });
    reject([](auto& f) { f.ctl.h.rank[0].state.store(ppc::kRankAgreeing); });
    reject([](auto& f) { f.ctl.budget.floor.store(0); });
    reject([](auto& f) { f.ctl.h.abort.store(1); });
    reject([](auto& f) { f.ctl.h.stop.store(1); });
    reject([](auto& f) { f.local.active = true; });
    reject([](auto& f) { f.round.cancel(); });
}

TEST(w6_actual_pick_and_checked_cleanup_required_before_votes) {
    const auto reject = [](auto change) {
        Fixture f(glm, 3);
        change(f);
        CHECK(f.run().error != Error::Ok);
        CHECK(f.ctl.rounds == 0 && f.local.loads == 1);
        CHECK(!f.finish().complete());
    };
    reject([](auto& f) { f.local.picked = false; });
    reject([](auto& f) { f.local.trace.mapping_failed = true; });
    reject([](auto& f) { f.local.trace.failed = true; });
    reject([](auto& f) { f.local.trace.finished = false; });
    reject([](auto& f) { --f.local.trace.count; });
    reject([](auto& f) { --f.local.trace.observations; });
    reject([](auto& f) { f.local.trace.rows[23].transferred = false; });
    reject([](auto& f) { f.local.trace.rows[23].handle = nullptr; });
    reject([](auto& f) { f.local.trace.rows[1].status = -1; });
    reject([](auto& f) { f.local.after_pick = [&f] { f.local.active = true; }; });
    reject([](auto& f) { f.local.after_pick = [&f] { f.round.cancel(); }; });
    reject([](auto& f) { f.local.after_pick = [&f] { f.ctl.h.stop.store(1); }; });
    reject([](auto& f) { f.local.after_pick = [&f] { f.local.files.held.binding[0] ^= 1; }; });
    reject([](auto& f) { f.local.after_pick = [&f] { f.local.use.inputs.expert_identity[0] ^= 1; }; });
}

TEST(w6_exact_peer_rows_including_own_echo) {
    for (int i = 0; i < 4; ++i) {
        const auto reject = [i](auto change) {
            Fixture f(glm, 1);
            change(f.ctl.peers[i]);
            const auto r = f.run();
            CHECK(r.error == Error::Peer && r.who == i);
            CHECK(f.ctl.rounds == 1);
            CHECK(!f.finish().complete());
        };
        reject([](auto& v) { v = {}; });
        reject([](auto& v) { v.index = (v.index.get() + 1) % 4; });
        reject([](auto& v) { v.self.process.created = 901; });
        reject([](auto& v) { v.self.physical = 9; });
        reject([](auto& v) { v.self.bdf = {}; });
        reject([](auto& v) { v.self.cap = 1; });
        reject([](auto& v) { v.common.family = 0; });
        reject([](auto& v) { v.common.version = 2; });
        reject([](auto& v) { v.common.arch = {}; });
        reject([](auto& v) { v.common.empty_quant = 0; });
        reject([](auto& v) { v.common.selected[3] ^= 1; });
        reject([](auto& v) { v.common.images[1] ^= 1; });
        reject([](auto& v) { v.common.generation[0] ^= 1; });
        reject([](auto& v) { v.common.inputs[0] ^= 1; });
        reject([](auto& v) { v.common.profile[0] ^= 1; });
    }
    Fixture f;
    f.ctl.peers[2] = f.ctl.peers[1];
    CHECK(f.run().error == Error::Peer);
}

TEST(w6_stale_after_votes_or_ident_cannot_succeed) {
    for (int step : {1, 3}) {
        const auto reject = [step](auto change) {
            Fixture f;
            f.ctl.after = [&](int n) { if (n == step) change(f); };
            CHECK(f.run().error != Error::Ok);
            CHECK(f.ctl.rounds == step);
            CHECK(!f.finish().complete());
        };
        reject([](auto& f) { f.ctl.h.abort.store(1); });
        reject([](auto& f) { f.ctl.h.stop.store(1); });
        reject([](auto& f) { f.ctl.h.rank[2].state.store(ppc::kRankFailed); });
        reject([](auto& f) { f.local.facts.supervisor_alive = false; });
        reject([](auto& f) { f.local.active = true; });
        reject([](auto& f) { f.local.consumed = false; });
        reject([](auto& f) { f.local.files.held.bytes.back()[0] ^= 1; });
        reject([](auto& f) { f.round.cancel(); });
    }
}

TEST(w6_cancelled_control_round_preserves_status) {
    for (int n = 1; n <= 3; ++n) {
        Fixture f;
        f.ctl.cancelled = n;
        const auto result = f.run();
        CHECK(result.error == Error::Agreement && result.status == RAD_E_CANCELLED);
        CHECK(f.ctl.rounds == n);
        CHECK(!f.finish().complete());
    }
}

TEST(w6_replay_refusal_and_independent_final_close_results) {
    Fixture f;
    REQUIRE(f.run().error == Error::Ok);
    CHECK(f.run().error != Error::Ok);
    CHECK(f.local.loads == 1 && f.ctl.rounds == 3);
    CHECK(!f.finish().complete());

    Fixture g;
    REQUIRE(g.run().error == Error::Ok);
    g.local.files.result = {false, false};
    const auto end = g.finish();
    CHECK(end.agreed && end.inspected && !end.images.released && end.inputs.released);
    CHECK(!end.complete());
    CHECK(!g.finish().complete());
    CHECK(g.local.files.calls == 1 && g.local.inputs.calls == 1);

    Fixture h;
    REQUIRE(h.run().error == Error::Ok);
    h.local.inputs.result = {false, true};
    CHECK(!h.finish().complete());
    CHECK(h.local.files.calls == 1 && h.local.inputs.calls == 1);
}

// Synthetic authority records only. No model, plugin, process or device launch.
namespace ipc = brl::brt::ppc_round;
TEST(w6_ipc_both_roles_require_a_separate_ordered_image_pin) {
    for (auto family : {ernie, glm}) {
        Fixture f(family);
        ipc::Source s{family, {}, {}, {}, f.approved};
        CHECK(!s.pinned());
        s.manifest_pin = f.ctl.d.ids.plugins;
        REQUIRE(s.pinned());
        for (auto& hash : s.approved) {
            hash[0] ^= 1;
            CHECK(!s.pinned());
            hash[0] ^= 1;
        }
        std::swap(s.approved.front(), s.approved.back());
        CHECK(!s.pinned());
        s.approved = f.approved;
        s.manifest_pin[0] ^= 1;
        CHECK(!s.pinned());
        s.manifest_pin = f.ctl.d.ids.plugins;
        s.family = family == glm ? ernie : glm;
        CHECK(!s.pinned());
    }
}

TEST(w6_ipc_projection_requires_independent_manifest_and_exact_generation) {
    for (auto family : {ernie, glm}) {
        Fixture f(family);
        ipc::detail::Record r{};
        REQUIRE(ipc::detail::encode(f.a, r));
        ag::Authority decoded;
        const auto accept = [&] {
            return ipc::detail::decode(r, f.ctl.d, family, f.approved, decoded);
        };
        REQUIRE(accept());
        CHECK(decoded.family == family && decoded.generation == f.a.generation &&
              decoded.inputs == f.a.inputs && decoded.files == f.a.files);
        const auto valid = r;
        const auto reject = [&] {
            CHECK(!accept());
            CHECK(decoded.family == Family::Unsupported && decoded.files.bytes.empty());
            r = valid;
        };
        r.version = 0;
        reject();
        r.bytes = sizeof r - 1;
        reject();
        r.count = r.count.get() - 1;
        reject();
        r.family = static_cast<unsigned>(family == glm ? ernie : glm);
        reject();
        r.inputs[0] ^= 1;
        reject();
        r.generation[0] ^= 1;
        reject();
        r.images = {};
        reject();
        std::swap(r.observed[0], r.observed[1]);
        reject();
        if (family == glm) {
            r.observed.back()[0] = 1;
            reject();
        }
        std::swap(f.approved[0], f.approved[1]);
        reject();
        // Even a matching pair of reordered lists must agree with the
        // independently sealed descriptor's ordered manifest identity.
        std::swap(r.observed[0], r.observed[1]);
        reject();
        std::swap(f.approved[0], f.approved[1]);
        for (auto i = 0; i < 4; ++i) {
            auto& born = f.ctl.d.ranks[i].process.created;
            const auto saved = born;
            born = born.get() + 1;
            reject();
            born = saved;
        }
        CHECK(accept());
    }
}

TEST(w6_ipc_decoded_supervisor_enters_held_vote_on_every_rank) {
    for (auto family : {ernie, glm}) for (int i = 0; i < 4; ++i) {
        Fixture f(family, i);
        ipc::detail::Record r{};
        REQUIRE(ipc::detail::encode(f.a, r));
        f.a = {};
        REQUIRE(ipc::detail::decode(r, f.ctl.d, family, f.approved, f.a));
        Held held(f);
        REQUIRE(held.run().error == Error::Ok);
        CHECK(held.visits == 1 && held.loads == 1);
        CHECK(ag::detail::settled(f.round.cleanup(), held.closed));
        CHECK(held.finish().complete());
    }
}

TEST(w6_ipc_section_round_trip_and_read_only_child_access) {
    Fixture f;
    ipc::detail::Record sent{}, got{};
    REQUIRE(ipc::detail::encode(f.a, sent));
    ipc::detail::Channel channel;
    const auto child = channel.create();
    REQUIRE(child);
    DWORD flags{};
    CHECK(GetHandleInformation(child, &flags) && (flags & HANDLE_FLAG_INHERIT));
    CHECK(!channel.create());
    REQUIRE(channel.seal(sent));
    CHECK(!channel.seal(sent));
    CHECK(GetHandleInformation(child, &flags) && !(flags & HANDLE_FLAG_INHERIT));
    auto* write = MapViewOfFile(child, FILE_MAP_WRITE, 0, 0, sizeof sent);
    CHECK(!write);
    if (write) CHECK(UnmapViewOfFile(write));
    REQUIRE(ipc::detail::read(child, got));
    CHECK(got == sent);
    CHECK(channel.finish());
}

TEST(w6_ipc_all_four_rank_rows_must_retire_after_ident) {
    Fixture f;
    auto& h = f.ctl.h;
    CHECK(!ipc::detail::rows(h, false));
    for (int i = 0; i < 4; ++i) h.rank[i].state.store(ppc::kRankNone);
    CHECK(ipc::detail::rows(h, false));
    CHECK(!ipc::detail::rows(h, true));
    for (int i = 0; i < 4; ++i) {
        h.rank[i].state.store(ppc::kRankDone);
        h.rank[i].cfg_hash.store(42);
        CHECK(ipc::detail::rows(h, true) == (i == 3));
    }
    for (int i = 0; i < 4; ++i) {
        auto& row = h.rank[i];
        row.cfg_hash.store(43);
        CHECK(!ipc::detail::rows(h, true));
        row.cfg_hash.store(42);
        row.state.store(ppc::kRankAgreeing);
        CHECK(!ipc::detail::rows(h, true));
        row.state.store(ppc::kRankDone);
        row.exit_code.store(1);
        CHECK(!ipc::detail::rows(h, true));
        row.exit_code.store(0);
    }
    h.stop.store(1);
    CHECK(!ipc::detail::rows(h, true));
    h.stop.store(0);
    h.abort.store(1);
    CHECK(!ipc::detail::rows(h, true));
}

#if defined(BRL_BRT_PPC_CONSUME)
TEST(w6_ipc_unlinked_entry_cannot_reach_selection) {
    Fixture f;
    ipc::detail::Record sent{};
    REQUIRE(ipc::detail::encode(f.a, sent));
    ipc::detail::Channel channel;
    const auto child = channel.create();
    REQUIRE(child && channel.seal(sent));
    HANDLE copy{};
    const auto self = GetCurrentProcess();
    REQUIRE(DuplicateHandle(self, child, self, &copy, FILE_MAP_READ, FALSE, 0));
    ppc::RankLink absent;
    bool called = false;
    const auto sample = [](void* c, const rad::Config&, wire::RankFacts&) {
        *static_cast<bool*>(c) = true;
        return false;
    };
    const auto visit = [](void* c, const brl::brt::ppc_consume::Selected&) {
        *static_cast<bool*>(c) = true;
        return wire::Result{};
    };
    const ipc::Source source{ernie, {}, {}, {}, f.approved};
    const auto result = ipc::dispatch(absent, ipc::Handle(copy), self, source, seed, sample, visit, &called);
    CHECK(!called && !result.complete() && result.result.error == Error::Incomplete);
    CHECK(channel.finish());
}
#endif
}  // namespace

RAD_TEST_MAIN()
#endif
