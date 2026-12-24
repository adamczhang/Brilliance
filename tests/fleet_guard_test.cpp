/* fleet_guard_test.cpp -- Behavioral & white-box refusal/reload/swap-hold/host-fill tests
 * against Fleet's real implementation (core/fleet/fleet.cpp), compiled once instead of five times. */
#include "rad_test.h"
#include "engine_priv.h"
#include "server/server.h"
#include "../core/fleet/fleet.cpp"
#include "cpp-httplib/httplib.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <thread>

namespace rad {
struct EngineMemoryTestAccess {
    static RadStream init(Engine& e) {
        auto rank = std::make_unique<Engine::Rank>();
        CtxDesc desc; desc.program = &rank->program;
        if (rank->ctx.init(desc) < 0) return nullptr;
        auto stream = rank->ctx.stream();
        e.ranks_.push_back(std::move(rank));
        return stream;
    }
};
}  // namespace rad

namespace rad::fleet {
namespace {

struct FleetConfigCheckTestAccess {
    static void exercise() {
        const std::string original = "models:\n  primary:\n    model: /m/primary.rad\n";
        const std::string path = radtest::tmp_path("fleet-config-check.yaml");
        std::ofstream(path) << original;
        FleetConfig config;
        REQUIRE_EQ(parse(original, path, &config), RAD_OK);
        Fleet fleet(config);
        auto on_disk = [&] { std::stringstream s; s << std::ifstream(path).rdbuf(); return s.str(); };
        auto unchanged = [&] {
            CHECK_EQ(on_disk(), original);
            CHECK_EQ(fleet.models_.size(), (size_t)1);
            CHECK(fleet.find("primary") != nullptr);
            CHECK(fleet.find("secondary") == nullptr);
            CHECK_EQ(fleet.fc_.models.size(), (size_t)1);
        };

        FleetConfig nf;
        CHECK_EQ(fleet.check(original + "  secondary:\n    model: /m/secondary.rad\n", path, &nf), "");
        CHECK_EQ(nf.models.size(), (size_t)2);
        unchanged();

        const std::string typo = fleet.check(original + "    max-num-seq: 2\n", "<request body>", &nf);
        CHECK(typo.rfind("the file does not load: <request body>:4:", 0) == 0);
        CHECK(typo.find("max-num-seq") != std::string::npos);
        unchanged();

        CHECK_EQ(fleet.check("server:\n  port: 9999\n" + original, path, &nf),
                 "server: and cards: changes need a restart");
        CHECK_EQ(fleet.check("server:\n  read-timeout: 120\n" + original, path, &nf),
                 "server: and cards: changes need a restart");
        CHECK_EQ(fleet.check("server:\n  max-body-mib: 64\n" + original, path, &nf),
                 "server: and cards: changes need a restart");
        CHECK_EQ(fleet.check("server:\n  trusted-proxy: [127.0.0.1/32]\n" + original, path, &nf),
                 "server: and cards: changes need a restart");
        CHECK_EQ(fleet.check("server:\n  cors-origin: https://app.example\n" + original, path, &nf),
                 "server: and cards: changes need a restart");
        CHECK_EQ(fleet.check("scheduler:\n  keepalive: 5s\n" + original, path, &nf),
                 "server: and cards: changes need a restart");
        CHECK(!fleet.check("memory:\n  host-mib: 4096\n" + original, path, &nf).empty());
        CHECK(!fleet.check("memory:\n  queue-reserve: 4\n" + original, path, &nf).empty());
        unchanged();

        const std::string bad_utf8 = original + "    metadata:\n      note: \"caf\xe9\"\n";
        CHECK(!fleet.check(bad_utf8, "<request body>", &nf).empty());
        unchanged();
    }
};

/* A runtime adapter's pageable copy asks its broker for room under its own margin. */
struct FleetHostFloorTestAccess {
    static void reclaim_host_room_evicts_parked_without_reserving() {
        const std::string yaml =
            "models:\n"
            "  primary:\n    model: /m/primary.rad\n"
            "  secondary:\n    model: /m/secondary.rad\n"
            "  pinned:\n    model: /m/pinned.rad\n    pin: true\n";
        FleetConfig cfg;
        REQUIRE_EQ(parse(yaml, "reclaim-host-room.yaml", &cfg), RAD_OK);
        Fleet fleet(cfg);
        for (const auto& e : cfg.models)
            fleet.front_.add(e.name, {}, cfg.load_timeout_ms, false);

        Fleet::Model* primary = fleet.find("primary");
        Fleet::Model* secondary = fleet.find("secondary");
        Fleet::Model* pinned = fleet.find("pinned");
        REQUIRE(primary != nullptr && secondary != nullptr && pinned != nullptr);
        primary->engine = std::make_shared<Engine>(primary->entry.cfg);
        primary->resident = true;
        secondary->engine = std::make_shared<Engine>(secondary->entry.cfg);
        secondary->parked = true;
        secondary->parked_ns = 10;
        pinned->engine = std::make_shared<Engine>(pinned->entry.cfg);
        pinned->parked = true;
        pinned->parked_ns = 20;
        pinned->pinned.store(true, std::memory_order_release);

        Fleet::LoadBroker broker;
        broker.f = &fleet;
        broker.m = primary;

        /* Already fits with zero margin: returns true without touching parked models. */
        CHECK(broker.reclaim_host_room(1, 0));
        CHECK(secondary->engine != nullptr);

        /* Room past what the host has forces eviction of expendable parked models, while keeping
         * the caller, pinned models and load reservations untouched. */
        const int64_t huge = (int64_t)1 << 48;
        CHECK(!broker.reclaim_host_room(huge, (int64_t)4 << 30));
        CHECK(primary->engine != nullptr);
        CHECK(pinned->engine != nullptr);
        CHECK(secondary->engine == nullptr);
        CHECK_EQ(fleet.host_reserve_.load(), 0);
        CHECK_EQ(primary->pools_held.load(), 0);
    }
};

struct FleetHostFillTestAccess {
    static void fill_waits_for_serving() {
        if (!device_is_host() || !VMem::supported()) {
            radtest::skip("needs the host virtual-memory backend");
            return;
        }
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  primary:\n    model: /m/primary.rad\n  secondary:\n    model: /m/secondary.rad\n",
                         "fill-guard.yaml", &config), RAD_OK);
        Fleet fleet(config);
        for (const auto& entry : config.models)
            fleet.front_.add(entry.name, {}, 1000, false);
        server::Server primary(server::Deps{}, server::ServerOptions{});
        fleet.front_.attach("primary", {}, &primary);
        auto* model = fleet.find("secondary");
        REQUIRE(model != nullptr);
        model->engine = std::make_shared<Engine>(model->entry.cfg);
        model->parked = true;
        fleet.front_.set_parked("secondary", true);
        EngineScope owner(model->engine->owner(), "fill-policy-test");
        constexpr int64_t bytes = (int64_t)64 << 20;
        void* page = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
        REQUIRE(page != nullptr);
        struct Cleanup {
            Fleet::Model* model; void* page;
            ~Cleanup() {
                if (model->worker.joinable()) model->worker.join();
                rad_dev_free(page, RAD_MEM_DEVICE);
            }
        } cleanup{model, page};
        dev_page_seal(page);
        dev_page_refilled(page);
        PageOut request;
        PageResult result;
        CHECK_OK(dev_page_out(model->engine->owner(), request, &result));
        const int64_t pending = dev_page_fillable(model->engine->owner());
        REQUIRE(pending >= bytes);
        auto response = fleet.front_.hold_active_job(&primary);
        REQUIRE(bool(response));
        CHECK_EQ(fleet.front_.activity("primary").leases, 1);
        CHECK(fleet.quiet());
        fleet.fill_tick();
        CHECK(!model->worker.joinable());
        CHECK_EQ(dev_page_fillable(model->engine->owner()), pending);
        response.reset();
        CHECK_EQ(fleet.front_.activity("primary").leases, 0);
        fleet.fill_tick();
        CHECK(model->worker.joinable());
        if (model->worker.joinable()) model->worker.join();
    }
};

struct FleetLoadRetryTestAccess {
    static void retry_once() {
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  q: {model: /m/q.rad}\n", "load-retry.yaml", &config), RAD_OK);
        Fleet fleet(config);
        auto* model = fleet.find("q");
        REQUIRE(model != nullptr);
        model->load_again = true;
        REQUIRE(fleet.start_op(*model, Fleet::kFill));
        model->worker.join();
        CHECK_EQ(model->op.load(), (int)Fleet::kIdle);
        CHECK(!model->load_again);
        REQUIRE_EQ(fleet.demands_.size(), 1u);
        CHECK_EQ(fleet.demands_.front(), std::string("q"));
        fleet.demands_.clear();
        REQUIRE(fleet.start_op(*model, Fleet::kFill));
        model->worker.join();
        CHECK(fleet.demands_.empty());
    }
};

struct FleetLoadCancelTestAccess {
    static void exercise() {
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  q: {model: /m/q.rad}\n", "cancel.yaml", &config), RAD_OK);
        Fleet fleet(config);
        fleet.front_.add("q", {}, 200, false);
        auto* model = fleet.find("q");
        REQUIRE(model);
        fleet.demand("q");
        model->held = true;
        CHECK(!fleet.cancel_load("q", true));
        CHECK_EQ(fleet.demands_.size(), 1u);
        model->held = false;
        CHECK(!fleet.cancel_load("q", true));
        CHECK(fleet.demands_.empty());
        CHECK_EQ(fleet.dropped_.size(), 1u);
        model->op = Fleet::kLoad;
        model->pinned = true;
        CHECK(!fleet.cancel_load("q", false));
        model->pinned = false;
        CHECK(fleet.cancel_load("q", true));
        fleet.admin_waits_["q"] = 1;
        CHECK(!fleet.stop_here(*model));
        CHECK(!fleet.cancel_load("q", true));
        fleet.admin_waits_.clear();
        CHECK(fleet.cancel_load("q", true));
        CHECK(fleet.stop_here(*model));
        fleet.admin_waits_["q"] = 1;
        CHECK(fleet.stop_here(*model));
        CHECK(fleet.cancel_load("q", false));
        CHECK_EQ(model->cancel.load(), (int)Fleet::kCancelAlways);
        CHECK(!fleet.load_host_room(*model, 1, 0, true));
        CHECK_EQ(fleet.host_reserve_.load(), 0);
        std::string why;
        bool shortfall = true;
        CHECK_EQ(fleet.make_room_waiting(*model, {}, &why, {}, -1, {}, &shortfall), (int)RAD_E_NOMEM);
        CHECK(!shortfall);
        CHECK(!model->waiting.load());
        model->op = Fleet::kIdle;
        model->load_again = true;
        REQUIRE(fleet.start_op(*model, Fleet::kLoad));
        model->worker.join();
        CHECK_EQ(model->cancels, 1);
        CHECK_EQ(model->cancel.load(), (int)Fleet::kCancelNone);
        CHECK_EQ(model->op.load(), (int)Fleet::kIdle);
        CHECK(fleet.demands_.empty());
        CHECK(!model->load_again);
        CHECK_EQ(model->failures, 0);
        CHECK(fleet.front_.activity("q").state == server::Front::State::Cold);
        model->load_again = true;
        const bool stopped = g_stop.exchange(true);
        const bool started = fleet.start_op(*model, Fleet::kFill);
        if (started) model->worker.join();
        g_stop.store(stopped);
        REQUIRE(started);
        CHECK(fleet.demands_.empty());
    }
};

struct FleetMemoryTestAccess {
#if defined(_WIN32)
    static void budgets(bool reverse) {
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  first: {model: /m/a.rad}\n  second: {model: /m/b.rad}\n", "guard.yaml", &config), RAD_OK);
        Fleet fleet(config);
        auto* first = fleet.find(reverse ? "second" : "first");
        auto* second = fleet.find(reverse ? "first" : "second");
        REQUIRE(first && second);
        const auto baseline = fleet.host_held();
        constexpr int64_t gib = int64_t{1} << 30;
        hb::Snapshot snapshot;
        snapshot.visible = 1;
        snapshot.ram_total = hb::Bytes::known(64 * gib);
        snapshot.shared_budget = hb::Bytes::known(hb::Policy{}.pin_margin);
        fleet.set_host_budget(snapshot);
        fleet.read_available_ = [] { return int64_t{16} << 30; };
        CHECK_EQ(fleet.host_budget_, int64_t{0});
        CHECK(!fleet.load_host_room(*first, 1, 0, true));
        snapshot.shared_budget = hb::Bytes::known(baseline + 8 * gib + hb::Policy{}.pin_margin);
        fleet.set_host_budget(snapshot);
        fleet.read_available_ = [] { return int64_t{-1}; };
        CHECK(!fleet.load_host_room(*first, 1, 0, true));
        CHECK_EQ(fleet.host_room(), int64_t{0});
        fleet.read_available_ = [] { return int64_t{16} << 30; };
        CHECK_EQ(fleet.host_room(), 8 * gib);
        const auto amount = (reverse ? 5 : 3) * gib;
        {
            Fleet::Unreserve release{&fleet.host_reserve_, &first->pools_held};
            REQUIRE(fleet.load_host_room(*first, amount, 0, true));
            CHECK(fleet.load_host_room(*first, amount, amount));
            CHECK_EQ(fleet.host_room(), 8 * gib - amount);
            {
                Fleet::Unreserve release_other{&fleet.host_reserve_, &second->pools_held};
                REQUIRE(fleet.load_host_room(*second, 8 * gib - amount, 0, true));
                CHECK_EQ(fleet.host_room(true), int64_t{0});
                CHECK_EQ(fleet.host_held(), baseline + 8 * gib);
            }
            CHECK_EQ(fleet.host_held(), baseline + amount);
        }
        CHECK_EQ(fleet.host_held(), baseline);
    }
#endif
    static void passive_card_status() {
        if (!device_is_host()) SKIP("needs deterministic host VRAM accounting");
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  a: {model: /m/a.rad}\n", "idle.yaml", &config), RAD_OK);
        Fleet fleet(config);
        const std::string dev = radtest::make_tmp_dir("idle-card");
        std::filesystem::create_directory(dev + "/power");
        ::write_file(dev + "/gpu_busy_percent", "75\n");
        RadDeviceProps p{};
        CHECK_OK(rad_dev_set(0));
        CHECK_OK(rad_dev_props(0, &p));
        fleet.cards_ = {0};
        fleet.inventory_[0] = {p.arch, p.name, dev, p.vram_bytes, "", false};

        /* Even with no model, a different user of the device changes history's free bytes. */
        const auto before = fleet.status(false)["cards"][0]["free_bytes"].get<int64_t>();
        constexpr int64_t bytes = 1 << 20;
        void* page = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
        REQUIRE(page);
        const json sample = fleet.status(false)["cards"][0];
        const auto after = sample["free_bytes"].get<int64_t>();
        rad_dev_free(page, RAD_MEM_DEVICE);
        CHECK_EQ(before - after, bytes);
        CHECK_EQ(sample["used_bytes"].get<int64_t>(), p.vram_bytes - after);
        CHECK(!sample.contains("process_bytes"));  /* no KFD attribution on the host backend */

        for (const char* state : {"suspending", "suspended"}) {
            ::write_file(dev + "/power/runtime_status", state);
            const json card = fleet.status()["cards"][0];
            CHECK(card["suspended"].get<bool>());
            CHECK_EQ(card["busy"].get<double>(), 0.0);
            CHECK_EQ(card["free_bytes"].get<int64_t>(), before);
        }
        ::write_file(dev + "/power/runtime_status", "active");
#if !defined(_WIN32)   /* Brilliance: Windows reads the busy share through ADL, not sysfs */
        CHECK_EQ(fleet.status()["cards"][0]["busy"].get<double>(), 0.75);
#endif
    }

    /* A load on another card can temporarily prevent the last unload from trimming. Its
     * eventual placement must not cause a retry to tear down a new resident's card. */
    static void deferred_reclaim() {
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  a:\n    model: /m/a.rad\n  b:\n    model: /m/b.rad\n",
                         "reclaim.yaml", &config), RAD_OK);
        Fleet fleet(config);
        auto* a = fleet.find("a");
        auto* b = fleet.find("b");
        REQUIRE(a && b);
        b->op.store(Fleet::kLoad);
        a->engine = std::make_shared<Engine>(a->entry.cfg);
        a->cards = {0};
        REQUIRE(fleet.unload(*a, 0, "last engine leaves during another load"));
        fleet.reclaim_tick();
        CHECK(fleet.pending_reclaim_.count(0));
        b->engine = std::make_shared<Engine>(b->entry.cfg);
        b->cards = {0};
        b->op.store(Fleet::kIdle);
        CHECK(!fleet.card_quiet(0, nullptr));
        fleet.reclaim_tick();
        CHECK(fleet.pending_reclaim_.empty());
        b->parked = true;
        CHECK(fleet.card_quiet(0, nullptr));
        CHECK(!fleet.card_empty(0, nullptr));
        a->op.store(Fleet::kUnload);
        REQUIRE(fleet.unload(*b, 0, "concurrent unload"));
        CHECK(fleet.pending_reclaim_.count(0));
        a->op.store(Fleet::kIdle);
        fleet.reclaim_tick();
        CHECK(fleet.pending_reclaim_.empty());
        CHECK(fleet.card_empty(0, nullptr));
    }

    static void exercise() {
        const std::string original = "models:\n  primary:\n    model: /m/primary.rad\n  secondary:\n    model: /m/secondary.rad\n";
        FleetConfig config;
        REQUIRE_EQ(parse(original, "guard.yaml", &config), RAD_OK);
        const std::string path = radtest::tmp_path("fleet-guard.yaml");
        std::ofstream(path).close();
        REQUIRE(std::filesystem::exists(path));
        config.path = path;
        Fleet fleet(config);
        for (const auto& entry : config.models)
            fleet.front_.add(entry.name, entry.aliases, 1000, false);
        auto* model = fleet.find("secondary");
        REQUIRE(model != nullptr);
        model->engine = std::make_shared<Engine>(model->entry.cfg);
        model->claim = 8192; model->charge = 4096;
        model->resident = true;
        model->entry.park.ram = ParkSpec::Ram::Never;
        fleet.front_.set_parked("secondary", true);
        Engine* before = model->engine.get();
        RadStream stream = EngineMemoryTestAccess::init(*before);
        REQUIRE(stream != nullptr);
        void* gate = nullptr;
        REQUIRE_EQ(rad_stream_gate(stream, &gate), RAD_OK);
        struct Cleanup {
            void*& gate;
            ~Cleanup() { if (gate) rad_gate_open(gate); }
        } cleanup{gate};
        CHECK_EQ(before->prepare_unload(), RAD_E_STATE);
        CHECK(!fleet.unload(*model, 0, "test refused unload"));
        CHECK(!fleet.take_from(*model, {}, "test refused eviction"));
        auto unchanged = [&] {
            CHECK(fleet.find("secondary") == model);
            CHECK(model->engine.get() == before);
            CHECK_EQ(model->claim, 8192);
            CHECK_EQ(model->charge, 4096);
            CHECK(model->resident);
            CHECK_EQ(model->unloads, 0);
            CHECK(fleet.front_.activity("secondary").state == server::Front::State::Parked);
        };
        unchanged();
        auto write = [&](const std::string& yaml) { std::ofstream file(path); file << yaml; };
        write("models:\n  primary:\n    model: /m/primary.rad\n");
        CHECK(!fleet.reload().empty());
        unchanged();
        write(original + "    max-num-seqs: 2\n");
        const auto old_args = model->entry.args;
        CHECK(!fleet.reload().empty());
        CHECK(model->entry.args == old_args);
        unchanged();
        CHECK_OK(rad_gate_open(gate)); gate = nullptr;
        CHECK(fleet.unload(*model, 0, "test recovered unload"));
        CHECK(!model->engine);
        CHECK(!model->resident);
        CHECK_EQ(model->unloads, 1);
        CHECK(fleet.unload(*model, 0, "idempotent unload"));
        CHECK_EQ(model->unloads, 1);
        write("models:\n  primary:\n    model: /m/primary.rad\n");
        CHECK(fleet.reload().empty());
        CHECK(fleet.find("secondary") == nullptr);
    }
};

struct FleetWaitOrderTestAccess {
    static void order() {
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  first: {model: /m/a.rad}\n  second: {model: /m/b.rad}\n"
                         "  third: {model: /m/c.rad}\n", "wait-order.yaml", &config), RAD_OK);
        Fleet fleet(config);
        auto* first = fleet.find("first");
        auto* second = fleet.find("second");
        auto* third = fleet.find("third");
        REQUIRE(first && second && third);
        first->wait_since_ns = 1;
        second->wait_since_ns = 2;
        third->wait_since_ns = 3;
        first->waiting_host = second->waiting_host = true;
        CHECK(!fleet.host_wait_ahead(*first));
        CHECK(fleet.host_wait_ahead(*second));
        CHECK(fleet.host_wait_ahead(*third));
        first->waiting_host = false;
        CHECK(!fleet.host_wait_ahead(*second));
        CHECK(fleet.host_wait_ahead(*third));
        third->wait_since_ns = 2;
        third->waiting_host = true;
        CHECK(fleet.host_wait_ahead(*second) != fleet.host_wait_ahead(*third));
        second->waiting_host = false;
        CHECK(!fleet.host_wait_ahead(*third));
        first->waiting_pools = true;
        third->held = true;
        CHECK(fleet.host_wait_ahead(*first));
        CHECK(!fleet.host_wait_ahead(*third));
        third->held = false;
        first->held = true;
        CHECK(fleet.host_wait_ahead(*third));
        CHECK(!fleet.host_wait_ahead(*first));
    }
#if defined(_WIN32)
    static void finite_wait() {
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  first: {model: /m/a.rad}\n  second: {model: /m/b.rad}\n",
                         "wait-timeout.yaml", &config), RAD_OK);
        config.load_timeout_ms = 200;
        Fleet fleet(config);
        auto* first = fleet.find("first");
        auto* second = fleet.find("second");
        REQUIRE(first && second);
        constexpr int64_t pool = 64 * kMiB;
        fleet.pin_cap_ = hb::Bytes::known(fleet.host_held() + 2 * pool);
        fleet.read_available_ = [] { return kHostFloor + pool; };
        first->wait_since_ns = 1;
        first->waiting_host = true;
        first->pools_held = pool;
        fleet.host_reserve_ = pool;
        CHECK(!fleet.load_host_room(*second, pool, 0, true));
        CHECK(second->room_retry.exchange(false));
        CHECK(!second->waiting_host.load());
        first->held = true;
        CHECK(!fleet.load_host_room(*second, 2 * pool, 0, true));
        CHECK(!second->room_retry.load());
        CHECK(!second->no_room.empty());
        first->held = first->waiting_host = false;
        CHECK(!fleet.load_host_room(*second, pool, 0, true));
        CHECK(second->no_room.empty());
        CHECK(!second->waiting_host.load());
        CHECK_EQ(second->wait_since_ns.load(), 0u);
        CHECK_EQ(second->pools_held.load(), 0);
        CHECK_EQ(fleet.host_reserve_.load(), pool);
        fleet.host_reserve_ = first->pools_held = 0;
        CHECK(fleet.load_host_room(*second, pool, 0, true));
        CHECK_EQ(fleet.host_reserve_.load(), pool);
    }
#endif
};

struct FleetReloadTestAccess {
    static void reload_restates_metadata() {
        const std::string path = radtest::tmp_path("fleet-reload-metadata.yaml");
        const std::string head = "server: {host: 127.0.0.1, port: 0}\nmodels:\n";
        FleetConfig cfg;
        REQUIRE_EQ(parse(head + "  q: {model: /m/q.rad, aliases: [chat], metadata: {tier: slow}}\n",
                         "reload-metadata.yaml", &cfg), RAD_OK);
        cfg.path = path;
        Fleet fleet(cfg);
        for (const auto& e : cfg.models)
            fleet.front_.add(e.name, e.aliases, cfg.load_timeout_ms, false, {}, false,
                             e.cfg.max_ctx, false, {}, {}, e.metadata);
        std::thread serve([&] { fleet.front_.run(); });
        for (int i = 0; i < 200 && !fleet.front_.port(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        REQUIRE(fleet.front_.port() > 0);
        httplib::Client client("127.0.0.1", fleet.front_.port());
        auto metadata = [&](const char* id) {
            const auto r = client.Get(std::string("/v1/models/") + id);
            if (!r || r->status != 200) return std::string("unanswered");
            const json card = json::parse(r->body, nullptr, false);
            return card.contains("metadata") ? card["metadata"].dump() : std::string();
        };
        CHECK_EQ(metadata("chat"), "{\"tier\":\"slow\"}");

        std::ofstream(path) << head << "  q: {model: /m/q.rad, aliases: [chat], metadata: {tier: fast}}\n"
                                       "  coding: {pool: [q], metadata: {tier: any},"
                                       " request-defaults: {num_inference_steps: 4}}\n";
        CHECK(fleet.reload().empty());
        CHECK_EQ(metadata("chat"), "{\"tier\":\"fast\"}");
        CHECK_EQ(metadata("coding"), "{\"tier\":\"any\"}");
        if (const auto r = client.Get("/v1/models/coding"))
            CHECK_EQ(json::parse(r->body, nullptr, false)["request_defaults"].dump(),
                     "{\"num_inference_steps\":4}");
        else CHECK(false);

        std::ofstream(path) << head << "  q: {model: /m/q.rad, aliases: [chat]}\n";
        CHECK(fleet.reload().empty());
        CHECK_EQ(metadata("q"), "");
        fleet.front_.stop();
        serve.join();
    }
};

struct FleetSwapHoldTestAccess {
    struct Fixture {
        std::unique_ptr<Fleet> fleet;
        std::unique_ptr<server::Server> srv;
        Fleet::Model* primary = nullptr;
        Fleet::Model* secondary = nullptr;
    };

    static void init_fixture(const std::string& extra_scheduler, Fixture* f) {
        std::string yaml;
        if (!extra_scheduler.empty()) yaml += "scheduler: {" + extra_scheduler + "}\n";
        yaml += "models:\n  primary:\n    model: /m/primary.rad\n  secondary:\n    model: /m/secondary.rad\n";
        FleetConfig config;
        REQUIRE_EQ(parse(yaml, "swap-hold.yaml", &config), RAD_OK);
        f->fleet = std::make_unique<Fleet>(config);
        for (const auto& entry : config.models)
            f->fleet->front_.add(entry.name, {}, config.load_timeout_ms, false);
        f->srv = std::make_unique<server::Server>(server::Deps{}, server::ServerOptions{});
        f->fleet->front_.attach("primary", {}, f->srv.get());
        f->primary = f->fleet->find("primary");
        f->secondary = f->fleet->find("secondary");
        f->fleet->admin_waits_["secondary"] = 1;
        REQUIRE(f->primary != nullptr);
        REQUIRE(f->secondary != nullptr);
        f->primary->engine = std::make_shared<Engine>(f->primary->entry.cfg);
        f->primary->resident = true;
        f->primary->cards = { 0 };
        f->primary->on_ns = 1;
    }

    static void orphan_keeps_busy() {
        Fixture fixture;
        init_fixture("", &fixture);
        auto& fleet = *fixture.fleet;
        fleet.admin_waits_.clear();
        fleet.fc_.groups.push_back({ "one", Group::Kind::Exclusive, { "primary", "secondary" } });
        auto lease = fleet.front_.hold_active_job(fixture.srv.get());
        REQUIRE(bool(lease));
        const auto residents = fleet.residents(fixture.secondary);
        REQUIRE_EQ(residents.size(), 1u);
        CHECK(residents.front().keep);
        std::string why;
        bool shortfall = true;
        CHECK_EQ(fleet.make_room(*fixture.secondary, {}, &why, &shortfall), (int)RAD_E_NOMEM);
        CHECK(!shortfall);
        CHECK(why.find("exclusive") != std::string::npos);
        CHECK(!fleet.make_host_room(INT64_MAX / 2, fixture.secondary, true, true, true));
        CHECK(fixture.primary->resident);
        REQUIRE(fixture.primary->engine);
        CHECK(!fleet.finish_cancel(*fixture.primary, Fleet::kCancelUnwanted));
        fixture.primary->parked = true;
        fleet.front_.loading("primary");
        CHECK(fleet.finish_cancel(*fixture.primary, Fleet::kCancelStopped));
        CHECK(fleet.front_.activity("primary").state == server::Front::State::Parked);
        REQUIRE(fixture.primary->engine);
    }

    static void off_by_default() {
        Fixture f;
        init_fixture("", &f);
        auto lease = f.fleet->front_.hold_active_job(f.srv.get());
        REQUIRE(bool(lease));
        const uint64_t now = rad_mono_ns();
        const auto act = f.fleet->front_.activity("primary");
        CHECK_EQ(act.leases, 1);
        CHECK(!f.fleet->in_quantum(*f.primary, act, now));
        CHECK(!f.fleet->swap_held(*f.primary, act, f.secondary, now));
        const std::vector<Resident> res = f.fleet->residents(f.secondary);
        REQUIRE_EQ(res.size(), 1u);
        CHECK(res[0].busy);
        CHECK(!res[0].keep);
        CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 0);
    }

    static void holds_busy_until_idle_or_limit() {
        Fixture f;
        init_fixture("swap-hold: 5s", &f);
        auto lease = f.fleet->front_.hold_active_job(f.srv.get());
        REQUIRE(bool(lease));
        {
            const uint64_t now = rad_mono_ns();
            const auto act = f.fleet->front_.activity("primary");
            CHECK(f.fleet->swap_held(*f.primary, act, f.secondary, now));
            const std::vector<Resident> res = f.fleet->residents(f.secondary);
            REQUIRE_EQ(res.size(), 1u);
            CHECK(res[0].keep);
            CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 2);
        }
        {
            const uint64_t now = rad_mono_ns();
            f.secondary->wait_since_ns.store(now - 4000000000ull, std::memory_order_relaxed);
            const auto act = f.fleet->front_.activity("primary");
            CHECK(f.fleet->swap_held(*f.primary, act, f.secondary, now));
            CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 2);
        }
        {
            const uint64_t now = rad_mono_ns();
            f.secondary->wait_since_ns.store(now - 5000000000ull, std::memory_order_relaxed);
            const auto act = f.fleet->front_.activity("primary");
            CHECK(!f.fleet->swap_held(*f.primary, act, f.secondary, now));
            const std::vector<Resident> res = f.fleet->residents(f.secondary);
            REQUIRE_EQ(res.size(), 1u);
            CHECK(!res[0].keep);
            CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 0);
        }
        {
            const uint64_t now = rad_mono_ns();
            f.secondary->wait_since_ns.store(now - 1000000000ull, std::memory_order_relaxed);
            lease.reset();
            const auto act = f.fleet->front_.activity("primary");
            CHECK_EQ(act.leases, 0);
            CHECK(!f.fleet->swap_held(*f.primary, act, f.secondary, now));
            const std::vector<Resident> res = f.fleet->residents(f.secondary);
            REQUIRE_EQ(res.size(), 1u);
            CHECK(!res[0].busy);
            CHECK(!res[0].keep);
            CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 0);
        }
    }

    static void holds_queued_waiters_without_lease() {
        Fixture f;
        init_fixture("swap-hold: 5s", &f);
        const uint64_t now = rad_mono_ns();
        f.secondary->wait_since_ns.store(now - 1000000000ull, std::memory_order_relaxed);
        server::Front::Activity queued{};
        queued.leases = 0;
        queued.waiting = 1;
        CHECK(f.fleet->swap_held(*f.primary, queued, f.secondary, now));
        f.secondary->wait_since_ns.store(now - 5000000000ull, std::memory_order_relaxed);
        CHECK(!f.fleet->swap_held(*f.primary, queued, f.secondary, now));
    }

    static void skips_pinned_and_parked() {
        Fixture f;
        init_fixture("swap-hold: 5s", &f);
        auto lease = f.fleet->front_.hold_active_job(f.srv.get());
        REQUIRE(bool(lease));
        const uint64_t now = rad_mono_ns();
        const auto act = f.fleet->front_.activity("primary");
        f.primary->entry.pin = true;
        f.primary->pinned.store(true, std::memory_order_release);
        CHECK(!f.fleet->swap_held(*f.primary, act, f.secondary, now));
        CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 0);
        f.primary->entry.pin = false;
        f.primary->pinned.store(false, std::memory_order_release);
        f.primary->parked = true;
        CHECK(!f.fleet->swap_held(*f.primary, act, f.secondary, now));
        f.primary->parked = false;
        CHECK(!f.fleet->swap_held(*f.primary, act, nullptr, now));
    }

    static void make_host_room_honors_swap_hold() {
        Fixture f;
        init_fixture("swap-hold: 5s", &f);
        auto lease = f.fleet->front_.hold_active_job(f.srv.get());
        REQUIRE(bool(lease));
        const uint64_t now = rad_mono_ns();
        f.secondary->wait_since_ns.store(now - 1000000000ull, std::memory_order_relaxed);
        const int64_t huge = (int64_t)1 << 50;
        CHECK(!f.fleet->make_host_room(huge, f.secondary, true, true, true));
        CHECK(f.primary->resident);
        CHECK(f.primary->engine != nullptr);
        f.secondary->wait_since_ns.store(now - 5000000000ull, std::memory_order_relaxed);
        CHECK(!f.fleet->make_host_room(huge, f.secondary, true, true, true));
        CHECK(!f.primary->resident);
    }

    static void reload_updates_swap_hold() {
        const std::string path = radtest::tmp_path("fleet-swap-hold-reload.yaml");
        auto make_yaml = [](const std::string& sched) {
            return "scheduler: {" + sched + "}\n"
                   "models:\n  primary:\n    model: /m/primary.rad\n"
                   "  secondary:\n    model: /m/secondary.rad\n";
        };
        FleetConfig cfg;
        REQUIRE_EQ(parse(make_yaml("swap-hold: 0"), "swap-hold-reload.yaml", &cfg), RAD_OK);
        cfg.path = path;
        Fleet fleet(cfg);
        for (const auto& entry : cfg.models)
            fleet.front_.add(entry.name, entry.aliases, cfg.load_timeout_ms, false);
        CHECK_EQ(fleet.fc_.swap_hold_ms, 0);
        { std::ofstream(path) << make_yaml("swap-hold: 15s"); }
        CHECK(fleet.reload().empty());
        CHECK_EQ(fleet.fc_.swap_hold_ms, 15000);
    }

    static void wait_clock_reentrant_across_sequential_waits() {
        std::atomic<uint64_t> stamp{ 0 };
        {
            std::optional<WaitClock> outer;
            outer.emplace(stamp);
            const uint64_t first = stamp.load(std::memory_order_relaxed);
            CHECK(first > 0);
            { const WaitClock phase1(stamp); CHECK_EQ(stamp.load(std::memory_order_relaxed), first); }
            CHECK_EQ(stamp.load(std::memory_order_relaxed), first);
            { const WaitClock phase2(stamp); CHECK_EQ(stamp.load(std::memory_order_relaxed), first); }
            CHECK_EQ(stamp.load(std::memory_order_relaxed), first);
        }
        CHECK_EQ(stamp.load(std::memory_order_relaxed), 0u);
    }

    static void together_group_preserves_keep_from_non_first_member() {
        const std::string yaml =
            "scheduler: {swap-hold: 5s}\n"
            "groups:\n  pair: {together: [primary, secondary]}\n"
            "models:\n  primary:\n    model: /m/primary.rad\n"
            "  secondary:\n    model: /m/secondary.rad\n"
            "  tertiary:\n    model: /m/tertiary.rad\n";
        FleetConfig config;
        REQUIRE_EQ(parse(yaml, "together-keep.yaml", &config), RAD_OK);
        Fleet fleet(config);
        for (const auto& entry : config.models)
            fleet.front_.add(entry.name, {}, config.load_timeout_ms, false);
        server::Server srv1(server::Deps{}, server::ServerOptions{});
        server::Server srv2(server::Deps{}, server::ServerOptions{});
        fleet.front_.attach("primary", {}, &srv1);
        fleet.front_.attach("secondary", {}, &srv2);
        Fleet::Model* primary = fleet.find("primary");
        Fleet::Model* secondary = fleet.find("secondary");
        Fleet::Model* tertiary = fleet.find("tertiary");
        REQUIRE(primary != nullptr && secondary != nullptr && tertiary != nullptr);
        primary->engine = std::make_shared<Engine>(primary->entry.cfg);
        primary->resident = true; primary->cards = { 0 }; primary->on_ns = 1;
        secondary->engine = std::make_shared<Engine>(secondary->entry.cfg);
        secondary->resident = true; secondary->cards = { 0 }; secondary->on_ns = 1;
        auto lease = fleet.front_.hold_active_job(&srv2);
        REQUIRE(bool(lease));
        const std::vector<Resident> res = fleet.residents(tertiary);
        REQUIRE_EQ(res.size(), 1u);
        CHECK_EQ(res[0].members.size(), 2u);
        CHECK(res[0].busy);
        CHECK(res[0].keep);
    }

    /* Audit 51 (50857d73): make_host_room() MUST NEVER unload parked models that are pinned,
     * higher priority than `keep`, or `together` partners of `keep`. */
    static void make_host_room_protects_pinned_high_priority_and_together_parked() {
        const std::string yaml =
            "groups:\n  pair: {together: [requester, partner]}\n"
            "models:\n"
            "  requester:\n    model: /m/req.rad\n    priority: 5\n"
            "  partner:\n    model: /m/part.rad\n    priority: 1\n"
            "  vip:\n    model: /m/vip.rad\n    priority: 10\n"
            "  pinned:\n    model: /m/pin.rad\n    priority: 1\n    pin: true\n"
            "  expendable:\n    model: /m/exp.rad\n    priority: 1\n";
        FleetConfig cfg;
        REQUIRE_EQ(parse(yaml, "host-room-protect.yaml", &cfg), RAD_OK);
        Fleet fleet(cfg);
        for (const auto& e : cfg.models)
            fleet.front_.add(e.name, {}, cfg.load_timeout_ms, false);

        auto setup_parked = [&](const char* name, uint64_t parked_ns) -> Fleet::Model* {
            Fleet::Model* m = fleet.find(name);
            if (!m) { CHECK(m != nullptr); return nullptr; }
            m->engine = std::make_shared<Engine>(m->entry.cfg);
            m->resident = false;
            m->parked = true;
            m->parked_ns = parked_ns;
            m->pinned.store(m->entry.pin, std::memory_order_release);
            return m;
        };
        Fleet::Model* req     = fleet.find("requester");
        Fleet::Model* partner = setup_parked("partner", 10);
        Fleet::Model* vip     = setup_parked("vip", 20);
        Fleet::Model* pinned  = setup_parked("pinned", 30);
        Fleet::Model* exp     = setup_parked("expendable", 40);
        REQUIRE(req != nullptr && partner != nullptr && vip != nullptr &&
                pinned != nullptr && exp != nullptr);

        const int64_t huge = (int64_t)1 << 50;
        (void)fleet.make_host_room(huge, req, /*force=*/true, /*unload_parked=*/true, /*unload_live=*/false);
        CHECK(partner->engine != nullptr);  /* together partner protected */
        CHECK(vip->engine != nullptr);      /* higher priority protected */
        CHECK(pinned->engine != nullptr);   /* pinned model protected */
        CHECK(exp->engine == nullptr);      /* expendable parked model unloaded */
    }

    /* Audit 51 (50857d73): make_room() must refuse destructive emptying when another model holds
     * an active Reservation touching the requested card. */
    static void make_room_refuses_empty_when_other_reservation_exists() {
        Fixture f;
        init_fixture("", &f);
        f.fleet->cards_ = { 0 };
        Fleet::Model* other = f.fleet->find("secondary");
        REQUIRE(other != nullptr);
        {
            std::lock_guard<std::mutex> lk(f.fleet->mu_);
            Fleet::Reservation r;
            r.m = f.primary;
            r.claim = (int64_t)1 << 30;
            r.cards = { 0 };
            f.fleet->reserved_.push_back(r);
        }
        std::string why;
        bool shortfall = false;
        const int rc = f.fleet->make_room(*other, { { 0, (int64_t)1 << 50 } }, &why, &shortfall);
        CHECK(shortfall);
        CHECK_EQ(rc, (int)RAD_E_NOMEM);
        CHECK(f.primary->resident);
        CHECK(f.primary->engine != nullptr);
    }

    /* Audit 51 (50857d73): concurrent last_used_ns / on_ns updates ahead of `now` must not
     * underflow uint64_t subtraction in ttl_tick() and prematurely evict live models. */
    static void ttl_tick_survives_future_timestamps_without_underflow() {
        const std::string yaml =
            "models:\n"
            "  primary:\n    model: /m/p.rad\n    ttl: 60s\n";
        FleetConfig cfg;
        REQUIRE_EQ(parse(yaml, "ttl-underflow.yaml", &cfg), RAD_OK);
        Fleet fleet(cfg);
        fleet.front_.add("primary", {}, cfg.load_timeout_ms, false);
        server::Server srv(server::Deps{}, server::ServerOptions{});
        fleet.front_.attach("primary", {}, &srv);
        Fleet::Model* m = fleet.find("primary");
        REQUIRE(m != nullptr);
        m->engine = std::make_shared<Engine>(m->entry.cfg);
        m->resident = true;
        m->cards = { 0 };
        /* Stamp on_ns far in the future to exercise unsigned underflow guard. */
        m->on_ns = rad_mono_ns() + 60000000000ull;
        fleet.ttl_tick();
        CHECK(m->resident);
        CHECK(m->engine != nullptr);
    }

    static void grant_caps_oversized_kv_one_and_ignores_parked_models() {
        RadDeviceProps p{};
        if (rad_dev_props(0, &p) != RAD_OK || p.vram_bytes <= (4ll << 30)) {
            radtest::skip("needs a device with >4 GiB reported VRAM");
            return;
        }
        Fixture f;
        init_fixture("", &f);
        f.fleet->cards_ = { 0 };
        /* Leave primary parked on card 0; a parked model holds no VRAM and must not block
         * try_empty_card_cap() when secondary's kv_one pushes claim past physical VRAM. */
        f.primary->resident = false;
        f.primary->parked = true;
        f.primary->cards = { 0 };
        f.secondary->warm.store(true);

        const int64_t hard = std::min<int64_t>(p.vram_bytes / 4, 2ll << 30);
        VramAsk ask;
        ask.cards = { 0 };
        ask.kv_fixed = 0;
        ask.kv_one = p.vram_bytes;
        ask.kv_ceiling = p.vram_bytes;
        ask.need = hard + ask.kv_one;
        ask.want = ask.need;

        int64_t granted = 0;
        std::string why;
        const int rc = f.fleet->grant(*f.secondary, ask, &granted, &why);
        CHECK_EQ(rc, (int)RAD_OK);
        CHECK(granted > hard);
        CHECK(granted <= p.vram_bytes);
        CHECK(!f.secondary->room_retry.load());
    }

    static void grant_does_not_retry_when_hard_floor_exceeds_card() {
        RadDeviceProps p{};
        if (rad_dev_props(0, &p) != RAD_OK || p.vram_bytes <= (4ll << 30)) {
            radtest::skip("needs a device with >4 GiB reported VRAM");
            return;
        }
        Fixture f;
        init_fixture("", &f);
        f.fleet->cards_ = { 0 };
        f.primary->starting.store(true);
        {
            std::lock_guard<std::mutex> lk(f.fleet->mu_);
            Fleet::Reservation r;
            r.m = f.primary;
            r.claim = 1ll << 30;
            r.cards = { 0 };
            f.fleet->reserved_.push_back(r);
        }
        f.secondary->warm.store(true);

        VramAsk ask;
        ask.cards = { 0 };
        ask.need = p.vram_bytes + (4ll << 30);
        ask.want = ask.need;

        int64_t granted = 0;
        std::string why;
        const int rc = f.fleet->grant(*f.secondary, ask, &granted, &why);
        CHECK_EQ(rc, (int)RAD_E_NOMEM);
        CHECK(!f.secondary->room_retry.load());
    }
};

}  // namespace
}  // namespace rad::fleet

TEST(check_validates_candidate_text_without_touching_file_or_fleet) {
    rad::fleet::FleetConfigCheckTestAccess::exercise();
}
#if defined(_WIN32)
TEST(fleet_host_reservations_restore_room_in_either_load_order) {
    rad::fleet::FleetMemoryTestAccess::budgets(false);
    rad::fleet::FleetMemoryTestAccess::budgets(true);
}
#endif

TEST(reclaim_host_room_evicts_parked_without_reserving) {
    rad::fleet::FleetHostFloorTestAccess::reclaim_host_room_evicts_parked_without_reserving();
}
TEST(automatic_host_fill_waits_for_active_responses_then_resumes_when_idle) {
    rad::fleet::FleetHostFillTestAccess::fill_waits_for_serving();
}
TEST(load_retry_is_published_once_when_idle) {
    rad::fleet::FleetLoadRetryTestAccess::retry_once();
}
TEST(load_cancel_drops_queue_respects_demand_and_suppresses_retry_on_shutdown) {
    rad::fleet::FleetLoadCancelTestAccess::exercise();
}
TEST(orphan_keeps_busy_exclusive_partner_and_abandoned_restore_stays_parked) {
    rad::fleet::FleetSwapHoldTestAccess::orphan_keeps_busy();
}
TEST(idle_history_tracks_vram_and_skips_sensors_during_suspend) {
    rad::fleet::FleetMemoryTestAccess::passive_card_status();
}
TEST(deferred_card_reclaim_rechecks_ownership_after_concurrent_operations) {
    rad::fleet::FleetMemoryTestAccess::deferred_reclaim();
}
TEST(refused_unload_preserves_fleet_ownership_and_reload_configuration) {
    rad::fleet::FleetMemoryTestAccess::exercise();
}
TEST(host_waiters_progress_in_order_with_a_single_tie_winner) {
    rad::fleet::FleetWaitOrderTestAccess::order();
}
#if defined(_WIN32)
TEST(host_wait_yields_or_times_out_without_leaking_reservations) {
    rad::fleet::FleetWaitOrderTestAccess::finite_wait();
}
#endif
TEST(reload_restates_metadata) {
    rad::fleet::FleetReloadTestAccess::reload_restates_metadata();
}
TEST(swap_hold_off_by_default) { rad::fleet::FleetSwapHoldTestAccess::off_by_default(); }
TEST(swap_hold_keeps_busy_model_until_idle_or_limit) { rad::fleet::FleetSwapHoldTestAccess::holds_busy_until_idle_or_limit(); }
TEST(swap_hold_holds_queued_waiters_without_lease) { rad::fleet::FleetSwapHoldTestAccess::holds_queued_waiters_without_lease(); }
TEST(swap_hold_skips_pinned_and_parked) { rad::fleet::FleetSwapHoldTestAccess::skips_pinned_and_parked(); }
TEST(swap_hold_make_host_room_honors_hold_then_unloads) { rad::fleet::FleetSwapHoldTestAccess::make_host_room_honors_swap_hold(); }
TEST(swap_hold_reload_updates_duration) { rad::fleet::FleetSwapHoldTestAccess::reload_updates_swap_hold(); }
TEST(wait_clock_is_reentrant_across_sequential_waits) { rad::fleet::FleetSwapHoldTestAccess::wait_clock_reentrant_across_sequential_waits(); }
TEST(together_group_preserves_keep_from_non_first_member) { rad::fleet::FleetSwapHoldTestAccess::together_group_preserves_keep_from_non_first_member(); }
TEST(make_host_room_protects_pinned_high_priority_and_together_parked) {
    rad::fleet::FleetSwapHoldTestAccess::make_host_room_protects_pinned_high_priority_and_together_parked();
}
TEST(make_room_refuses_empty_when_other_reservation_exists) {
    rad::fleet::FleetSwapHoldTestAccess::make_room_refuses_empty_when_other_reservation_exists();
}
TEST(ttl_tick_survives_future_timestamps_without_underflow) {
    rad::fleet::FleetSwapHoldTestAccess::ttl_tick_survives_future_timestamps_without_underflow();
}
TEST(grant_caps_oversized_kv_one_and_ignores_parked_models) {
    rad::fleet::FleetSwapHoldTestAccess::grant_caps_oversized_kv_one_and_ignores_parked_models();
}
TEST(grant_does_not_retry_when_hard_floor_exceeds_card) {
    rad::fleet::FleetSwapHoldTestAccess::grant_does_not_retry_when_hard_floor_exceeds_card();
}

RAD_TEST_MAIN()
