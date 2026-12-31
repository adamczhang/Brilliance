/* fleet_config_test.cpp -- the YAML configuration (core/fleet/config.h, docs/MULTIMODEL.md §4).
 *
 *   Taken     each level's keys reach the Config an engine is built from, with the YAML path as
 *             their source in the startup report
 *   Merged    defaults sit under every model; a model's own key wins; anchors and merge keys work
 *   Refused   unknown, misplaced, duplicated and contradictory keys stop the load by name
 *   Migrated  a command line turns into a YAML file that loads to the same Config
 *   Placed    card choice, eviction order and the flex claim (core/fleet/policy.h), from plain
 *             numbers
 *
 * No device, no model, no container: text in, a FleetConfig out.
 */
#include "rad_test.h"

#include "rad_core.h"
#include "fleet/config.h"
#include "fleet/policy.h"
#if defined(_WIN32)
#include "os/host_budget.h"
#endif
#include "plugin/registry.h"
#include "util/json.h"

#include <sys/stat.h>
#include <unistd.h>

#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace rad;

namespace {

int yload(const std::string& text, fleet::FleetConfig* out) { return fleet::parse(text, "fleet.yaml", out); }

bool refused(const std::string& text) {
    fleet::FleetConfig fc;
    return yload(text, &fc) != RAD_OK;
}

/* The YAML file a command line becomes. */
std::string yaml_of(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (std::string& a : args) argv.push_back(a.data());
    return fleet::yaml_from_args((int)argv.size(), argv.data());
}

}  // namespace

/* ------------------------------------------------------------------ taken */

TEST(fleet_process_per_card_is_auto_unless_the_file_says) {
    const std::string models = "models:\n  a: {model: /m/a.rad, tp: 2}\n";
    fleet::FleetConfig c;
    REQUIRE_EQ(yload(models, &c), RAD_OK);
    CHECK(c.models[0].cfg.ppc_auto && !c.models[0].cfg.process_per_card);
    for (const char* v : { "true", "false", "auto" }) {
        fleet::FleetConfig f;
        REQUIRE_EQ(yload("server: {process-per-card: " + std::string(v) + "}\n" + models, &f), RAD_OK);
        CHECK_EQ(f.models[0].cfg.process_per_card, std::string(v) == "true");
        CHECK_EQ(f.models[0].cfg.ppc_auto, std::string(v) == "auto");
    }
    CHECK(refused("server: {process-per-card: 2}\n" + models));
}

/* The command line's bare flag, and each value, in the file it turns into. */
TEST(fleet_a_bare_process_per_card_migrates_to_true) {
    for (const std::vector<std::string>& ppc : std::vector<std::vector<std::string>>{
             { "--process-per-card" }, { "--process-per-card", "true" }, { "--process-per-card", "false" },
             { "--process-per-card", "auto" } })
        for (const bool last : { false, true }) {
            std::vector<std::string> args = { "radiance", "--model", "/m/a.rad", "--tp", "2" };
            args.insert(last ? args.end() : args.begin() + 1, ppc.begin(), ppc.end());
            const std::string y = yaml_of(args);
            fleet::FleetConfig f;
            REQUIRE_EQ(yload(y, &f), RAD_OK);
            const Config& c = f.models[0].cfg;
            CHECK_EQ(c.tp, 2);
            CHECK_EQ(c.process_per_card, ppc.back() != "false" && ppc.back() != "auto");
            CHECK_EQ(c.ppc_auto, ppc.back() == "auto");
            if (ppc.size() == 1) CHECK(y.find("  process-per-card: true\n") != std::string::npos);
        }
}

#if defined(_WIN32)
TEST(fleet_configured_memory_cannot_bypass_the_pin_cap_or_park_reserve) {
    fleet::FleetConfig config;
    REQUIRE_EQ(yload("memory: {host-mib: 4096}\nmodels:\n  a: {model: /m/a.rad}\n", &config), RAD_OK);
    using hb::Bytes;
    constexpr int64_t gib = int64_t{1} << 30;
    const auto host = Bytes::known(64 * gib);
    const auto unlimited = Bytes::unbounded();
    CHECK(hb::fleet_budget(host, unlimited, config.host_mib, Bytes::known(0)) == Bytes::known(0));
    CHECK(hb::fleet_budget(host, unlimited, config.host_mib, Bytes::unknown()) == Bytes::unknown());
    const auto capacity = hb::fleet_budget(host, unlimited, config.host_mib, unlimited);
    CHECK(capacity == Bytes::known(4 * gib));
    CHECK(hb::fleet_room(capacity, 0, Bytes::unknown(), 0) == Bytes::unknown());
    CHECK(hb::fleet_room(capacity, 0, Bytes::known(8 * gib + 1), 0) == Bytes::known(1));
}
#endif

TEST(one_model_is_an_engine_config) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("models:\n  qwen:\n    model: /m/q.rad\n    tp: 2\n    max-num-seqs: 8\n", &fc), RAD_OK);
    REQUIRE_EQ(fc.models.size(), 1u);
    const fleet::ModelEntry& m = fc.models[0];
    CHECK_EQ(m.name, "qwen");
    CHECK_EQ(m.cfg.model, "/m/q.rad");
    CHECK_EQ(m.cfg.tp, 2);
    CHECK_EQ(m.cfg.max_seqs, 8);
    CHECK_EQ(m.cfg.served_model_name, "qwen");
    CHECK_EQ(m.cfg.given.at("--tp"), "models.qwen.tp");
    CHECK_EQ(m.cfg.given.at("--served-model-name"), "models.qwen");
}

/* A UTF-8 byte-order mark may begin the file (YAML 1.2): Windows editors and PowerShell 5.1's
 * `Set-Content -Encoding UTF8` write one before the first comment or key. */
TEST(a_byte_order_mark_may_begin_the_file) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("\xEF\xBB\xBF# a comment first\nmodels:\n  qwen:\n    model: /m/q.rad\n", &fc), RAD_OK);
    CHECK_EQ(fc.models.size(), 1u);
    CHECK_EQ(fc.models[0].cfg.model, "/m/q.rad");
    fleet::FleetConfig fd;
    CHECK_EQ(yload("\xEF\xBB\xBFmodels:\n  qwen:\n    model: /m/q.rad\n", &fd), RAD_OK);
    CHECK_EQ(fd.models[0].name, "qwen");
}

TEST(cold_card_capabilities_are_typed_and_specific_to_the_model) {
    fleet::FleetConfig fc;
    REQUIRE_EQ(yload("models:\n  video:\n    model: /models/video.rad\n"
                     "    capabilities:\n      video_generation: true\n"
                     "      video_max_frames: 345\n      video_max_ref_videos: 0\n"
                     "  unknown:\n    model: /models/unknown.rad\n", &fc), RAD_OK);
    REQUIRE_EQ(fc.models.size(), 2u);
    const Json caps = Json::parse(fc.models[0].capabilities);
    CHECK(caps["video_generation"].is_boolean() && caps["video_generation"].get<bool>());
    CHECK_EQ(caps["video_max_frames"].get<int64_t>(), 345);
    CHECK_EQ(caps["video_max_ref_videos"].get<int64_t>(), 0);
    CHECK(fc.models[1].capabilities.empty());
    CHECK(refused("models: {a: {model: /a.rad, capabilities: true}}\n"));
}

TEST(server_and_memory_keys_reach_every_model) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("server:\n  host: \"::\"\n  port: 8123\n  log: debug\n  allow-host: [a.example, b.example]\n"
                  "  cors-origin: [https://a.example, http://127.0.0.1:3000]\n"
                  "memory:\n  gpu-headroom-mib: 160\n  host-mib: 4096\n  disk-tier: /var/cache/r\n"
                  "models:\n  a:\n    model: /m/a.rad\n  b:\n    model: /m/b.rad\n", &fc), RAD_OK);
    CHECK_EQ(fc.models.size(), 2u);
    for (const fleet::ModelEntry& m : fc.models) {
        CHECK_EQ(m.cfg.host, "::");
        CHECK_EQ(m.cfg.port, 8123);
        CHECK_EQ(m.cfg.allow_hosts.size(), 2u);
        CHECK_EQ(m.cfg.cors_origins.size(), 2u);
        CHECK_EQ(m.cfg.gpu_headroom_mib, 160);
        CHECK_EQ(m.cfg.given.at("--port"), "server.port");
        CHECK_EQ(m.cfg.given.at("--gpu-headroom-mib"), "memory.gpu-headroom-mib");
    }
    CHECK(fc.log == Log::Debug);
    CHECK_EQ(fc.host_mib, 4096);
    CHECK_EQ(fc.disk_tier, "/var/cache/r");
    CHECK(fc.card_headroom_mib.empty());
    CHECK_EQ(fc.queue_reserve, 0);   /* unset: fleet.cpp's own default stands */
}

/* server.DO_NOT_USE_UNLESS_YOU_KNOW_WHAT_YOU_ARE_DOING_enable_remote_dashboard_access_without_apikey: reaches every model's Config, and is refused beside
 * server.api-key. */
TEST(keyless_remote_access_key) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("server:\n  DO_NOT_USE_UNLESS_YOU_KNOW_WHAT_YOU_ARE_DOING_enable_remote_dashboard_access_without_apikey: true\nmodels:\n  a: {model: /m/a.rad}\n  b: {model: /m/b.rad}\n", &fc),
             RAD_OK);
    for (const fleet::ModelEntry& m : fc.models) CHECK(m.cfg.keyless_remote_access);
    CHECK_EQ(yload("models:\n  a: {model: /m/a.rad}\n", &fc), RAD_OK);
    CHECK(!fc.models.front().cfg.keyless_remote_access);
    CHECK(refused("server:\n  DO_NOT_USE_UNLESS_YOU_KNOW_WHAT_YOU_ARE_DOING_enable_remote_dashboard_access_without_apikey: true\n  api-key: k\n"
                  "models:\n  a: {model: /m/a.rad}\n"));
}

/* memory.queue-reserve: the hardware queues a card keeps ready, for a fleet whose entries claim
 * whole cards (docs/MULTIMODEL.md §7.1). Its bound is the device's ceiling on queues a card holds
 * ahead of its streams, so 24 is the last accepted number and 25 is refused by name. */
TEST(queue_reserve_key) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("memory:\n  queue-reserve: 2\nmodels:\n  a:\n    model: /m/a.rad\n", &fc), RAD_OK);
    CHECK_EQ(fc.queue_reserve, 2);
    CHECK(refused("memory:\n  queue-reserve: 0\nmodels:\n  a:\n    model: /m/a.rad\n"));
    CHECK(refused("memory:\n  queue-reserve: 25\nmodels:\n  a:\n    model: /m/a.rad\n"));
    CHECK(refused("memory:\n  queue-reserve: eight\nmodels:\n  a:\n    model: /m/a.rad\n"));
}

/* memory.card-headroom-mib: one card's reserve by ordinal, the others keep gpu-headroom-mib. */
TEST(a_card_keeps_its_own_headroom) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("memory:\n  gpu-headroom-mib: 160\n  card-headroom-mib: {0: 4096, 2: 0}\n"
                   "models:\n  a: {model: /m/a.rad}\n", &fc), RAD_OK);
    CHECK_EQ(fc.card_headroom_mib.size(), 2u);
    CHECK_EQ(fc.card_headroom_mib.at(0), 4096);
    CHECK_EQ(fc.card_headroom_mib.at(2), 0);
    CHECK_EQ(fc.models.front().cfg.gpu_headroom_mib, 160);
    CHECK(refused("memory:\n  card-headroom-mib: 4096\nmodels:\n  a: {model: /m/a.rad}\n"));
    CHECK(refused("memory:\n  card-headroom-mib: {gpu0: 4096}\nmodels:\n  a: {model: /m/a.rad}\n"));
    CHECK(refused("memory:\n  card-headroom-mib: {0: -1}\nmodels:\n  a: {model: /m/a.rad}\n"));
    CHECK(refused("server:\n  card-headroom-mib: {0: 1}\nmodels:\n  a: {model: /m/a.rad}\n"));
}

/* Brilliance (2026-12-06): a model's own card-headroom-mib, over the memory level's for that model
 * alone, so a fleet of profiles (the Sandbox) keeps each one's reserve: a -b32 entry keeps bus 32
 * lighter and the others do not. It is not an engine flag, so `args` do not carry it. */
TEST(a_load_counts_every_ranks_host_pool) {
    rad::Config c;
    c.tp = 4;
    c.host_pool_mib = 100;
    CHECK_EQ(rad::fleet::pool_bytes(c), (int64_t)400 << 20);
    c.ppc_rank = 0;   /* the leader of a process-per-card job counts for all of its processes */
    CHECK_EQ(rad::fleet::pool_bytes(c), (int64_t)400 << 20);
    c.tp = 0;
    CHECK_EQ(rad::fleet::pool_bytes(c), (int64_t)100 << 20);
}

TEST(a_model_keeps_its_own_card_headroom) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("memory:\n  gpu-headroom-mib: 160\n  card-headroom-mib: {0: 512}\n"
                   "models:\n  a: {model: /m/a.rad, card-headroom-mib: {3: 1120}}\n"
                   "  b: {model: /m/b.rad}\n", &fc), RAD_OK);
    REQUIRE_EQ(fc.models.size(), 2u);
    const fleet::ModelEntry& a = fc.models[0].name == "a" ? fc.models[0] : fc.models[1];
    const fleet::ModelEntry& b = fc.models[0].name == "a" ? fc.models[1] : fc.models[0];
    CHECK_EQ(a.card_headroom_mib.size(), 1u);
    CHECK_EQ(a.card_headroom_mib.count(3), 1u);
    CHECK_EQ(a.card_headroom_mib.count(3) ? a.card_headroom_mib.at(3) : 0, 1120);
    CHECK(b.card_headroom_mib.empty());
    CHECK_EQ(fc.card_headroom_mib.size(), 1u);
    for (const std::string& s : a.args) CHECK(s.find("card-headroom") == std::string::npos);
    /* A default reaches every model; a model's own replaces it. */
    CHECK_EQ(yload("defaults:\n  card-headroom-mib: {1: 64}\n"
                   "models:\n  a: {model: /m/a.rad, card-headroom-mib: {3: 1120}}\n"
                   "  b: {model: /m/b.rad}\n", &fc), RAD_OK);
    for (const fleet::ModelEntry& e : fc.models) {
        if (e.name == "a") { CHECK_EQ(e.card_headroom_mib.size(), 1u); CHECK_EQ(e.card_headroom_mib.count(3), 1u); }
        else               { CHECK_EQ(e.card_headroom_mib.size(), 1u); CHECK_EQ(e.card_headroom_mib.count(1), 1u); }
    }
    CHECK(refused("models:\n  a: {model: /m/a.rad, card-headroom-mib: 4096}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, card-headroom-mib: {gpu0: 1}}\n"));
    /* What each engine runs with (card_headroom_for): the fleet's load and an offline run alike
     * (Brilliance, 2026-12-06: a --kld-record run had none, and bus 32 peaked at 30.60 GiB). */
    CHECK_EQ(yload("memory:\n  card-headroom-mib: {0: 512, 3: 64}\n"
                   "models:\n  a: {model: /m/a.rad, card-headroom-mib: {3: 1120}}\n"
                   "  b: {model: /m/b.rad}\n", &fc), RAD_OK);
    for (const fleet::ModelEntry& e : fc.models) {
        const std::map<int, int64_t> h = fleet::card_headroom_for(fc, e);
        CHECK_EQ(h.size(), 2u);
        CHECK_EQ(h.count(0) ? h.at(0) : -1, (int64_t)512);
        CHECK_EQ(h.count(3) ? h.at(3) : -1, (int64_t)(e.name == "a" ? 1120 : 64));
    }
    CHECK_EQ(yload("models:\n  a: {model: /m/a.rad}\n", &fc), RAD_OK);
    CHECK(fleet::card_headroom_for(fc, fc.models.front()).empty());
    CHECK(refused("models:\n  a: {model: /m/a.rad, card-headroom-mib: {0: -1}}\n"));
}

/* Brilliance, PPC-1: a rank process sees one card and calls it card 0; the file's numbers are one
 * process's. Each setting keyed by a card number keeps this rank's entry, as card 0's, and nothing
 * of the other ranks'. */
TEST(a_rank_process_keeps_its_own_cards_settings) {
    const std::string yaml = "server: {}\n"
                             "memory:\n  card-headroom-mib: {0: 512, 3: 64}\n"
                             "models:\n  a: {model: /m/a.rad, card-headroom-mib: {3: 1120}, cards: [3, 1, 0, 2]}\n";
    for (int card = 0; card < 4; ++card) {
        fleet::FleetConfig fc;
        REQUIRE_EQ(yload(yaml, &fc), RAD_OK);
        CHECK(fleet::cards_for(fc, fc.models[0]) == std::vector<int>({ 3, 1, 0, 2 }));
        /* The supervisor's view of the same file: every card, in the file's own numbers. */
        const Config job = fleet::job_configs(fc).at(0);
        CHECK(job.devices == std::vector<int>({ 3, 1, 0, 2 }));
        CHECK(job.card_headroom_mib == (std::map<int, int64_t>{ { 0, 512 }, { 3, 1120 } }));
        CHECK_EQ(job.model, "/m/a.rad");
        fleet::keep_rank_card(&fc, card);
        const std::map<int, int64_t> h = fleet::card_headroom_for(fc, fc.models[0]);
        const int64_t want = card == 3 ? 1120 : card == 0 ? 512 : -1;
        CHECK_EQ(h.size(), want < 0 ? 0u : 1u);
        CHECK_EQ(h.count(0) ? h.at(0) : -1, want);
        CHECK(fleet::cards_for(fc, fc.models[0]) == std::vector<int>({ 0 }));
        CHECK_EQ(fc.models[0].cfg.ppc_card, card);
    }
    fleet::FleetConfig none;
    REQUIRE_EQ(yload("models:\n  a: {model: /m/a.rad}\n", &none), RAD_OK);
    fleet::keep_rank_card(&none, 3);
    CHECK(fleet::card_headroom_for(none, none.models[0]).empty());
    CHECK(fleet::cards_for(none, none.models[0]).empty());
}

/* memory.pinned-numa-node: the node pinned host memory prefers, -1 (unset) for each card's own. */
TEST(pinned_host_memory_can_name_its_node) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("memory:\n  host-mib: 4096\n  pinned-numa-node: 1\n"
                   "models:\n  a: {model: /m/a.rad}\n", &fc), RAD_OK);
    CHECK_EQ(fc.pinned_numa_node, 1);
    CHECK_EQ(yload("models:\n  a: {model: /m/a.rad}\n", &fc), RAD_OK);
    CHECK_EQ(fc.pinned_numa_node, -1);
    CHECK(refused("memory:\n  pinned-numa-node: -1\nmodels:\n  a: {model: /m/a.rad}\n"));
    CHECK(refused("memory:\n  pinned-numa-node: 1024\nmodels:\n  a: {model: /m/a.rad}\n"));
    CHECK(refused("memory:\n  pinned-numa-node: node0\nmodels:\n  a: {model: /m/a.rad}\n"));
    /* The fleet's own key: a model entry that names it is the misplaced message, not a misspelling. */
    CHECK(refused("models:\n  a: {model: /m/a.rad, pinned-numa-node: 0}\n"));
}

/* memory.pinned-numa-policy: prefer (default, MPOL_PREFERRED) or bind (MPOL_BIND). */
TEST(pinned_host_memory_policy_is_prefer_or_bind) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("models:\n  a: {model: /m/a.rad}\n", &fc), RAD_OK);
    CHECK(!fc.pinned_numa_bind);
    CHECK_EQ(yload("memory:\n  pinned-numa-node: 1\n  pinned-numa-policy: bind\n"
                   "models:\n  a: {model: /m/a.rad}\n", &fc), RAD_OK);
    CHECK(fc.pinned_numa_bind);
    CHECK_EQ(yload("memory:\n  pinned-numa-policy: prefer\n"
                   "models:\n  a: {model: /m/a.rad}\n", &fc), RAD_OK);
    CHECK(!fc.pinned_numa_bind);
    CHECK(refused("memory:\n  pinned-numa-policy: interleave\nmodels:\n  a: {model: /m/a.rad}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, pinned-numa-policy: bind}\n"));
}

TEST(adaptive_vram_is_a_model_setting) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("memory:\n  gpu-memory-mib: 14336\nmodels:\n  q:\n    model: /m/q.rad\n"
                   "    placement: expert_tiered\n    adaptive-vram-mib: 512\n", &fc), RAD_OK);
    REQUIRE_EQ(fc.models.size(), 1u);
    CHECK_EQ(fc.models[0].cfg.adaptive_vram_mib, 512);
    CHECK_EQ(fc.models[0].cfg.gpu_memory_mib, 14336);
}

TEST(keep_token_accepts_a_scalar_or_an_ordered_list) {
    const std::string prefix = "models:\n  q:\n    model: /m/q.rad\n    keep-token: ";
    fleet::FleetConfig fc;
    REQUIRE_EQ(yload(prefix + "['<td>', '</td>', '<tr>', '</tr>']\n", &fc), RAD_OK);
    const std::vector<std::string> tokens{"<td>", "</td>", "<tr>", "</tr>"};
    CHECK(fc.models.at(0).cfg.keep_tokens == tokens);
    fleet::FleetConfig single;
    REQUIRE_EQ(yload(prefix + "'<td>'\n", &single), RAD_OK);
    REQUIRE_EQ(single.models.at(0).cfg.keep_tokens.size(), 1u);
    CHECK_EQ(single.models.at(0).cfg.keep_tokens.front(), "<td>");
    fleet::FleetConfig repeated;
    REQUIRE_EQ(yload(prefix + "['a', 'b', 'a']\n", &repeated), RAD_OK);
    const std::vector<std::string> ordered{"a", "b", "a"};
    CHECK(repeated.models.at(0).cfg.keep_tokens == ordered);
    for (const auto* bad : {"[null]", "['a', null]", "['']", "[['nested']]", "{foo: bar}"}) {
        fleet::FleetConfig invalid;
        CHECK(yload(prefix + bad + "\n", &invalid) != RAD_OK);
    }
}

TEST(structured_values_are_spelled_for_their_flag) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("models:\n  q:\n    model: /m/q.rad\n"
                  "    weights-disk-tier: true\n"
                  "    deterministic: false\n"
                  "    chat-template-kwargs: {enable_thinking: false, style: \"terse\"}\n"
                  "    lora: {sql: /a/sql, chat: /a/chat}\n"
                  "    reasoning-effort-map: {minimal: low}\n"
                  "    reasoning-effort-budgets:\n"
                  "      low: {min-tokens: 32, max-tokens: 256}\n"
                  "      high: {min-tokens: 128}\n"
                  "    temp: 0.7\n"
                  "    thinking-temperature: 0.25\n", &fc), RAD_OK);
    const Config& c = fc.models[0].cfg;
    CHECK(c.weights_disk_tier);
    CHECK(!c.deterministic);
    CHECK_EQ(c.chat_template_kwargs.at("enable_thinking"), "false");
    CHECK_EQ(c.chat_template_kwargs.at("style"), "\"terse\"");
    REQUIRE_EQ(c.lora.adapters.size(), 2u);
    CHECK_EQ(c.lora.adapters[0].first, "sql");
    CHECK_EQ(c.reasoning_effort_map.at("minimal"), "low");
    CHECK_EQ(c.reasoning_effort_budgets.at("low").min_tokens, 32);
    CHECK_EQ(c.reasoning_effort_budgets.at("low").max_tokens, 256);
    CHECK_EQ(c.reasoning_effort_budgets.at("high").min_tokens, 128);
    CHECK_EQ(c.reasoning_effort_budgets.at("high").max_tokens, -1);
    CHECK(c.sample_temp > 0.69f && c.sample_temp < 0.71f);
    CHECK_EQ(c.sample_thinking_temp.value_or(-1), 0.25f);
}

/* The diagnose mode is a model key like the KL mode's: the entry's Config is what main() tests to
 * run it offline, and a sequence spells the sweeps' lists. */
TEST(the_diagnose_keys_are_model_keys) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("models:\n  qwen:\n    model: /m/q.rad\n    diagnose: /out\n    diagnose-runs: 5\n"
                  "    diagnose-concurrency: [1, 2]\n    diagnose-prefill: [1024, 4096]\n", &fc), RAD_OK);
    REQUIRE_EQ(fc.models.size(), 1u);
    const Config& c = fc.models[0].cfg;
    CHECK(c.diagnose_mode());
    CHECK_EQ(c.diagnose, "/out");
    CHECK_EQ(c.diagnose_runs, 5);
    CHECK_EQ(c.diagnose_concurrency.size(), 2u);
    CHECK_EQ(c.diagnose_prefill.size(), 2u);
    CHECK_EQ(c.given.at("--diagnose"), "models.qwen.diagnose");
    CHECK(refused("models:\n  qwen:\n    model: /m/q.rad\n    diagnose-runs: 5\n    diagnose: /out\n"
                  "    kld-ref: /r\n"));
    CHECK(refused("models:\n  qwen:\n    model: /m/q.rad\n    diagnose-baseline: /b.json\n"));
}

TEST(model_ids_may_hold_dots) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("models:\n  qwen3.8-27b:\n    model: /m/q.rad\n    tp: 2\n", &fc), RAD_OK);
    CHECK_EQ(fc.models[0].name, "qwen3.8-27b");
    CHECK_EQ(fc.models[0].cfg.tp, 2);
    CHECK_EQ(fc.models[0].cfg.given.at("--tp"), "models.qwen3.8-27b.tp");
}

/* A model stating its part of the card replaces the memory level's card pair; the others keep it. */
TEST(a_model_divides_its_card_with_gpu_memory_mib) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("memory: {gpu-headroom-mib: 160}\n"
                   "models:\n  a: {model: /m/a.rad, gpu-memory-mib: 12000}\n  b: {model: /m/b.rad}\n", &fc),
             RAD_OK);
    CHECK_EQ(fc.models[0].cfg.gpu_memory_mib, 12000);
    CHECK(!fc.models[0].cfg.given.count("--gpu-headroom-mib"));
    CHECK_EQ(fc.models[0].cfg.given.at("--gpu-memory-mib"), "models.a.gpu-memory-mib");
    CHECK_EQ(fc.models[1].cfg.gpu_headroom_mib, 160);
    CHECK(!fc.models[1].cfg.given.count("--gpu-memory-mib"));
}

/* Card choice and eviction (fleet/policy.h): a model goes where it displaces least, models leave
 * lowest priority first and idle before busy, and pinned, kept and higher-priority models stay. */
TEST(a_model_loads_where_it_displaces_least) {
    using fleet::CardRoom;
    using fleet::Resident;
    const int64_t G = (int64_t)1 << 30;
    fleet::RoomPlan p;
    std::string why;
    /* Room on card 1 already: nothing leaves. */
    std::vector<CardRoom> cards = { { 0, 2 * G }, { 1, 20 * G } };
    std::vector<Resident> res = { { 0, { 0 }, 28 * G, 0, false, false, false, 10, 5 } };
    CHECK(fleet::plan_room(cards, res, 1, 10 * G, 0, {}, {}, nullptr, &p, &why));
    CHECK(p.cards == std::vector<int>({ 1 }) && p.victims.empty());
    /* Two cards needed: the resident on card 0 leaves. */
    CHECK(fleet::plan_room(cards, res, 2, 10 * G, 0, {}, {}, nullptr, &p, &why));
    CHECK(p.cards == std::vector<int>({ 0, 1 }) && p.victims == std::vector<size_t>({ 0 }));
    /* It may not leave for a lower-priority model, nor when pinned. */
    CHECK(!fleet::plan_room(cards, res, 2, 10 * G, -1, {}, {}, nullptr, &p, &why));
    res[0].pin = true;
    CHECK(!fleet::plan_room(cards, res, 2, 10 * G, 5, {}, {}, nullptr, &p, &why));
    res[0].pin = false;
    /* The idle one leaves before the busy one, then the cheaper one to bring back. */
    cards = { { 0, 0 } };
    res = { { 0, { 0 }, 10 * G, 0, false, false, true, 100, 5 },
            { 1, { 0 }, 10 * G, 0, false, false, false, 10, 5 },
            { 2, { 0 }, 10 * G, 0, false, false, false, 10, 1 } };
    CHECK(fleet::plan_room(cards, res, 1, 10 * G, 0, {}, {}, nullptr, &p, &why));
    CHECK(p.victims == std::vector<size_t>({ 2 }));
    CHECK(fleet::plan_room(cards, res, 1, 25 * G, 0, {}, {}, nullptr, &p, &why));
    CHECK(p.victims == std::vector<size_t>({ 2, 1, 0 }));
    /* A parked model leaves last, after every resident one. */
    {
        std::vector<Resident> pr = { { 0, { 0 }, 1 * G, 0, false, false, false, 1000, 5 },
                                     { 1, { 0 }, 10 * G, 0, false, false, true, 1, 5 } };
        pr[0].parked = true;
        CHECK(fleet::plan_room(cards, pr, 1, 10 * G, 0, {}, {}, nullptr, &p, &why));
        CHECK(p.victims == std::vector<size_t>({ 1 }));
    }
    /* Lower priority leaves first whatever its idle time. */
    res[0].priority = -5;
    CHECK(fleet::plan_room(cards, res, 1, 10 * G, 0, {}, {}, nullptr, &p, &why));
    CHECK(p.victims == std::vector<size_t>({ 0 }));
    /* A forced member (exclusive group) leaves even when there is room. */
    cards = { { 0, 30 * G } };
    CHECK(fleet::plan_room(cards, res, 1, 10 * G, 0, { 1 }, {}, nullptr, &p, &why));
    CHECK(p.victims == std::vector<size_t>({ 1 }));
    /* With room everywhere, the card no model is on. */
    cards = { { 0, 30 * G }, { 1, 30 * G } };
    res = { { 0, { 0 }, 2 * G, 0, false, false, false, 10, 5 } };
    CHECK(fleet::plan_room(cards, res, 1, 10 * G, 0, {}, {}, nullptr, &p, &why));
    CHECK(p.cards == std::vector<int>({ 1 }) && p.victims.empty());
    /* Among equal sets, the cards it was on before. */
    cards = { { 0, 30 * G }, { 1, 30 * G } };
    CHECK(fleet::plan_room(cards, {}, 1, 10 * G, 0, {}, { 1 }, nullptr, &p, &why));
    CHECK(p.cards == std::vector<int>({ 1 }));
    /* A unit (a together group) gives back each member's bytes on its own card, and its members
     * leave together. */
    cards = { { 0, 0 }, { 1, 0 } };
    res = { { 7, { 0, 1 }, 0, 0, false, false, false, 10, 5, false, { 6 * G, 2 * G }, { 7, 8 } } };
    CHECK(fleet::plan_room(cards, res, 1, 5 * G, 0, {}, {}, nullptr, &p, &why));
    CHECK(p.cards == std::vector<int>({ 0 }) && p.victims == std::vector<size_t>({ 7, 8 }));
    CHECK(!fleet::plan_room(cards, res, 1, 7 * G, 0, {}, {}, nullptr, &p, &why));
    /* A unit is forced out when any member is, not only the one that names it. */
    cards = { { 0, 30 * G }, { 1, 30 * G } };
    CHECK(fleet::plan_room(cards, res, 1, G, 0, { 8 }, {}, nullptr, &p, &why));
    CHECK(p.victims == std::vector<size_t>({ 7, 8 }));
    cards = { { 0, 0 }, { 1, 0 } };
    /* Too few cards. */
    CHECK(!fleet::plan_room(cards, {}, 3, G, 0, {}, {}, nullptr, &p, &why));
    /* A returning model of two ranks, all out on card 1 and mostly still on card 0: card 0 needs
     * only its own part, so the model on card 1 leaves and the one on card 0 stays. */
    {
        cards = { { 0, 4 * G }, { 1, 2 * G } };
        res = { { 0, { 0 }, 8 * G, 0, false, false, false, 10, 5 },
                { 1, { 1 }, 20 * G, 0, false, false, false, 10, 5 } };
        const std::vector<int> both = { 0, 1 };
        const std::map<int, int64_t> need = { { 0, 3 * G }, { 1, 20 * G } };
        CHECK(!fleet::plan_room(cards, res, 2, 20 * G, 0, {}, {}, &both, &p, &why));
        CHECK(fleet::plan_room(cards, res, 2, 20 * G, 0, {}, {}, &both, &p, &why, &need));
        CHECK(p.victims == std::vector<size_t>({ 1 }));
    }
}

/* The claim: need, raised by the flex floors, never above want. */
TEST(a_claim_is_the_need_raised_by_the_flex_floor) {
    const int64_t M = (int64_t)1 << 20;
    /* kv: 100 MiB fixed state, 900 MiB for 9000 tokens; one context (1000 tokens) = 200 MiB. */
    CHECK_EQ(fleet::flex_claim(1000 * M, 5000 * M, 100 * M, 1000 * M, 200 * M, 9000, 0, 0, -1, -1),
             1000 * M);
    CHECK_EQ(fleet::flex_claim(1000 * M, 5000 * M, 100 * M, 1000 * M, 200 * M, 9000, 0, 0, 4500, -1),
             1000 * M + 350 * M);
    CHECK_EQ(fleet::flex_claim(1000 * M, 1100 * M, 100 * M, 1000 * M, 200 * M, 9000, 0, 0, 9000, -1),
             1100 * M);
    CHECK_EQ(fleet::flex_claim(1000 * M, 9000 * M, 0, 0, 0, 0, 4000 * M, 1000 * M, -1, 3000),
             3000 * M);
}

TEST(fleet_keys_on_a_model) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("models:\n  q:\n    model: /m/q.rad\n    aliases: [default, chat]\n    priority: 100\n"
                  "    pin: true\n    ttl: 30m\n"
                  "    flex: {kv: {min-tokens: 200000, weight: 2}, experts: {max-mib: 4096}}\n"
                  "    park: {vram: statics, ram: required, restore: live}\n", &fc), RAD_OK);
    const fleet::ModelEntry& m = fc.models[0];
    CHECK_EQ(m.aliases.size(), 2u);
    CHECK_EQ(m.priority, 100);
    CHECK(m.pin);
    CHECK_EQ(m.ttl_ms, 30 * 60 * 1000);
    CHECK_EQ(m.flex.kv_min_tokens, 200000);
    CHECK(m.flex.kv_weight == 2.0);
    CHECK_EQ(m.flex.experts_max_mib, 4096);
    {
        /* 0 keeps a tiered model's experts at its claim: no growth into free VRAM. */
        fleet::FleetConfig z;
        CHECK_EQ(yload("models:\n  q:\n    model: /m/q.rad\n    flex: {experts: {max-mib: 0}}\n", &z), RAD_OK);
        CHECK_EQ(z.models[0].flex.experts_max_mib, 0);
    }
    CHECK(m.park.vram == fleet::ParkSpec::Vram::Statics);
    CHECK(m.park.ram == fleet::ParkSpec::Ram::Required);
    CHECK(m.park.restore == fleet::ParkSpec::Restore::Live);
    CHECK(fc.find("chat") == &m);
    CHECK(fc.find("default") == &m);
    CHECK(fc.find("nope") == nullptr);

    CHECK_EQ(yload("models:\n  q:\n    model: /m/q.rad\n    park: {vram: 2048}\n", &fc), RAD_OK);
    CHECK(fc.models[0].park.vram == fleet::ParkSpec::Vram::Mib);
    CHECK_EQ(fc.models[0].park.vram_mib, 2048);
    CHECK(fc.models[0].park.restore == fleet::ParkSpec::Restore::Auto);
    CHECK_EQ(yload("models:\n  q:\n    model: /m/q.rad\n    park: {restore: full}\n", &fc), RAD_OK);
    CHECK(fc.models[0].park.restore == fleet::ParkSpec::Restore::Full);
    CHECK(refused("models:\n  q:\n    model: /m/q.rad\n    park: {restore: whole}\n"));
    CHECK(fc.models[0].park.weights == fleet::ParkSpec::Weights::Container);
    CHECK_EQ(yload("models:\n  q:\n    model: /m/q.rad\n    park: {ram: required, weights: ram}\n", &fc), RAD_OK);
    CHECK(fc.models[0].park.weights == fleet::ParkSpec::Weights::Ram);
    CHECK(fc.models[0].park.ram == fleet::ParkSpec::Ram::Required);
    CHECK(refused("models:\n  q:\n    model: /m/q.rad\n    park: {weights: disk}\n"));
}

/* metadata: is the operator's, passed through as JSON: any YAML values under a mapping, on a
 * model or a virtual id, outside the engine's flag list so a change to it reconfigures nothing. */
TEST(metadata_is_carried_as_json) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("models:\n  q:\n    model: /m/q.rad\n    metadata:\n      display_name: Qwen 27B\n"
                   "      rank: 2\n      hidden: false\n      tags: [chat, coding]\n"
                   "      speed: {tok_s: 1.5}\n      note: \"10\"\n"
                   "  plain: {model: /m/p.rad, metadata: {}}\n"
                   "  coding: {pool: [q, plain], metadata: {display_name: Coding}}\n", &fc), RAD_OK);
    CHECK_EQ(fc.models[0].metadata, "{\"display_name\":\"Qwen 27B\",\"rank\":2,\"hidden\":false,"
                                    "\"tags\":[\"chat\",\"coding\"],\"speed\":{\"tok_s\":1.5},\"note\":\"10\"}");
    CHECK_EQ(fc.models[1].metadata, "");                        /* empty: no field on the card */
    CHECK_EQ(fc.virtuals.size(), 1u);
    if (!fc.virtuals.empty()) CHECK_EQ(fc.virtuals[0].metadata, "{\"display_name\":\"Coding\"}");

    fleet::FleetConfig a, b;
    CHECK_EQ(yload("models:\n  q: {model: /m/q.rad, metadata: {tier: fast}}\n", &a), RAD_OK);
    CHECK_EQ(yload("models:\n  q: {model: /m/q.rad, metadata: {tier: slow}}\n", &b), RAD_OK);
    CHECK(a.models[0].args == b.models[0].args);

    CHECK(refused("models:\n  q: {model: /m/q.rad, metadata: fast}\n"));
    CHECK(refused("models:\n  q: {model: /m/q.rad, metadata: [fast]}\n"));
    CHECK(refused("models:\n  q:\n    model: /m/q.rad\n    metadata:\n      tier: a\n      tier: b\n"));
    CHECK(refused("defaults: {metadata: {tier: fast}}\nmodels:\n  q: {model: /m/q.rad}\n"));
}

/* request-defaults: request fields as the JSON a request carries, typed and range-checked at
 * load, on a model or a virtual id, outside the engine's flag list like metadata. */
TEST(request_defaults_are_checked_and_carried_as_json) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("models:\n  q:\n    model: /m/q.rad\n    request-defaults:\n"
                   "      num_inference_steps: 30\n      guidance_scale: 3\n      size: 1024x768\n"
                   "      rebalance: balanced\n"
                   "  v: {model: /m/v.rad, request-defaults: {latent_upscale: 2, upscale_refine_steps: 3}}\n"
                   "  q-fast:\n    pool: [q]\n    request-defaults:\n"
                   "      loras: [{name: style/fast, weight: 0.8}, {name: detail}]\n"
                   "      num_inference_steps: 4\n      guidance_scale: 1\n", &fc), RAD_OK);
    CHECK_EQ(fc.models[0].request_defaults, "{\"num_inference_steps\":30,\"guidance_scale\":3.0,"
                                            "\"size\":\"1024x768\",\"rebalance\":\"balanced\"}");
    CHECK_EQ(fc.models[1].request_defaults, "{\"latent_upscale\":2.0,\"upscale_refine_steps\":3}");
    CHECK_EQ(fc.virtuals.size(), 1u);
    if (!fc.virtuals.empty())
        CHECK_EQ(fc.virtuals[0].request_defaults,
                 "{\"loras\":[{\"name\":\"style/fast\",\"weight\":0.8},{\"name\":\"detail\"}],"
                 "\"num_inference_steps\":4,\"guidance_scale\":1.0}");

    fleet::FleetConfig a, b;
    CHECK_EQ(yload("models:\n  q: {model: /m/q.rad, request-defaults: {rebalance: true}}\n", &a), RAD_OK);
    CHECK_EQ(yload("models:\n  q: {model: /m/q.rad}\n", &b), RAD_OK);
    CHECK_EQ(a.models[0].request_defaults, "{\"rebalance\":true}");
    CHECK(a.models[0].args == b.models[0].args);
    fleet::FleetConfig t;
    CHECK_EQ(yload("models:\n  q: {model: /m/q.rad, request-defaults: {shift_terminal: 0}}\n", &t), RAD_OK);
    CHECK_EQ(t.models[0].request_defaults, "{\"shift_terminal\":0.0}");
    fleet::FleetConfig k;
    CHECK_EQ(yload("models:\n  q: {model: /m/q.rad, request-defaults: {sampler: er_sde, scheduler: beta}}\n", &k), RAD_OK);
    CHECK_EQ(k.models[0].request_defaults, "{\"sampler\":\"er_sde\",\"scheduler\":\"beta\"}");

    const std::string m = "models:\n  q: {model: /m/q.rad, request-defaults: ";
    CHECK(refused(m + "{steps: 4}}\n"));
    CHECK(refused(m + "{num_inference_steps: 0}}\n"));
    CHECK(refused(m + "{num_inference_steps: 4.5}}\n"));
    CHECK(refused(m + "{guidance_scale: -1}}\n"));
    CHECK(refused(m + "{size: 1024}}\n"));
    CHECK(refused(m + "{size: 1024x768x2}}\n"));
    CHECK(refused(m + "{rebalance: strong}}\n"));
    CHECK(refused(m + "{latent_upscale: 0.5}}\n"));
    CHECK(refused(m + "{shift_terminal: 1}}\n"));
    CHECK(refused(m + "{loras: style/fast}}\n"));
    CHECK(refused(m + "{loras: [style/fast]}}\n"));
    CHECK(refused(m + "{loras: [{weight: 1}]}}\n"));
    CHECK(refused(m + "{loras: [{name: a, strength: 1}]}}\n"));
    CHECK(refused(m + "[4]}\n"));
    CHECK(refused(m + "{recommended_steps: [8, 4]}}\n"));
    CHECK(refused(m + "{recommended_steps: [4]}}\n"));
    CHECK(refused(m + "{recommended_steps: [0, 4]}}\n"));
    CHECK(refused(m + "{recommended_guidance: [1, 200]}}\n"));

    fleet::FleetConfig r;
    CHECK_EQ(yload("models:\n  q: {model: /m/q.rad, request-defaults: {recommended_steps: [4, 8], "
                   "recommended_guidance: [1, 1.5]}}\n", &r), RAD_OK);
    CHECK_EQ(r.models[0].request_defaults,
             "{\"recommended_steps\":[4,8],\"recommended_guidance\":[1.0,1.5]}");
    CHECK(refused("defaults: {request-defaults: {num_inference_steps: 4}}\nmodels:\n  q: {model: /m/q.rad}\n"));

    /* A negative prompt is text, the empty one included; a bare key names none. */
    fleet::FleetConfig n;
    CHECK_EQ(yload("models:\n  q: {model: /m/q.rad, request-defaults: {guidance_scale: 3, "
                   "negative_prompt: 'blurry, low quality'}}\n"
                   "  e: {model: /m/e.rad, request-defaults: {negative_prompt: \"\"}}\n", &n), RAD_OK);
    CHECK_EQ(n.models[0].request_defaults,
             "{\"guidance_scale\":3.0,\"negative_prompt\":\"blurry, low quality\"}");
    CHECK_EQ(n.models[1].request_defaults, "{\"negative_prompt\":\"\"}");
    CHECK(refused(m + "{negative_prompt: }}\n"));
    CHECK(refused(m + "{negative_prompt: [a, b]}}\n"));
}

/* A model's own cards: a list among the fleet's, long enough for its ranks. They are not part of
 * the engine's flag list, so two entries that differ only in them configure the same engine. */
TEST(a_model_names_the_cards_it_may_use) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("models:\n  a: {model: /m/a.rad, cards: [1]}\n  b: {model: /m/b.rad, tp: 2, cards: [1, 0]}\n"
                  "  c: {model: /m/c.rad}\n  d: {model: /m/d.rad, cards: all}\n", &fc), RAD_OK);
    REQUIRE_EQ(fc.models[0].cards.size(), 1u);
    CHECK_EQ(fc.models[0].cards[0], 1);
    REQUIRE_EQ(fc.models[1].cards.size(), 2u);
    CHECK_EQ(fc.models[1].cards[0], 1);
    CHECK(fc.models[2].cards.empty());
    CHECK(fc.models[3].cards.empty());
    fleet::FleetConfig plain;
    CHECK_EQ(yload("models:\n  a: {model: /m/a.rad}\n", &plain), RAD_OK);
    CHECK(plain.models[0].args == fc.models[0].args);

    CHECK_EQ(yload("cards: [0, 2]\nmodels:\n  a: {model: /m/a.rad, cards: [2]}\n", &fc), RAD_OK);
    /* outside the fleet's cards, fewer than its ranks, twice, not a list, under defaults */
    CHECK(refused("cards: [0, 2]\nmodels:\n  a: {model: /m/a.rad, cards: [1]}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, tp: 2, cards: [1]}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, cards: [1, 1]}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, cards: 1}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, cards: []}\n"));
    CHECK(refused("defaults: {cards: [0]}\nmodels:\n  a: {model: /m/a.rad}\n"));
}

TEST(scheduler_cards_and_groups) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("cards: [0, 1]\nscheduler: {load-timeout: 90s, drain-timeout: 500ms, keepalive: 5s}\n"
                  "models:\n  a: {model: /m/a.rad}\n  b: {model: /m/b.rad}\n  c: {model: /m/c.rad}\n"
                  "groups:\n  rag: {together: [a, b]}\n  big: {exclusive: [a, c]}\n", &fc), RAD_OK);
    CHECK_EQ(fc.cards.size(), 2u);
    CHECK_EQ(fc.load_timeout_ms, 90000);
    CHECK_EQ(fc.drain_timeout_ms, 500);
    CHECK_EQ(fc.keepalive_ms, 5000);
    CHECK_EQ(fc.stuck_exit_ms, 60000);   /* a minute unless the file says otherwise */
    CHECK(fc.warm_up);   /* on unless the file turns it off */
    REQUIRE_EQ(fc.groups.size(), 2u);
    CHECK(fc.groups[1].kind == fleet::Group::Kind::Exclusive);
    fleet::FleetConfig off;
    CHECK_EQ(yload("scheduler: {stuck-exit: 0}\nmodels:\n  a: {model: /m/a.rad}\n", &off), RAD_OK);
    CHECK_EQ(off.stuck_exit_ms, 0);
    CHECK_EQ(off.swap_hold_ms, 0);
    fleet::FleetConfig hold;
    CHECK_EQ(yload("scheduler: {load-timeout: 15m, swap-hold: 10m}\nmodels:\n  a: {model: /m/a.rad}\n", &hold), RAD_OK);
    CHECK_EQ(hold.swap_hold_ms, 600000);
    CHECK_EQ(yload("scheduler: {swap-hold: 0}\nmodels:\n  a: {model: /m/a.rad}\n", &hold), RAD_OK);
    CHECK_EQ(hold.swap_hold_ms, 0);
    CHECK(refused("scheduler: {swap-hold: forever}\nmodels:\n  a: {model: /m/a.rad}\n"));
    CHECK(refused("scheduler: {swap-hold: 120s}\nmodels:\n  a: {model: /m/a.rad}\n"));
    CHECK(refused("scheduler: {load-timeout: 30s, swap-hold: 60s}\nmodels:\n  a: {model: /m/a.rad}\n"));
    fleet::FleetConfig slow;
    CHECK_EQ(yload("scheduler: {stuck-exit: 5m}\nmodels:\n  a: {model: /m/a.rad}\n", &slow), RAD_OK);
    CHECK_EQ(slow.stuck_exit_ms, 300000);
    CHECK_EQ(yload("cards: all\nmodels:\n  a: {model: /m/a.rad}\n", &fc), RAD_OK);
    CHECK(fc.cards.empty());
    CHECK_EQ(yload("scheduler: {warm-up: false}\nmodels:\n  a: {model: /m/a.rad}\n", &fc), RAD_OK);
    CHECK(!fc.warm_up);
    CHECK(refused("scheduler: {warm-up: soon}\nmodels:\n  a: {model: /m/a.rad}\n"));
}

/* ------------------------------------------------------------------ merged */

TEST(defaults_sit_under_models) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("defaults:\n  kv-cache-dtype: i8\n  max-model-len: 65536\n  priority: 5\n"
                  "models:\n  a:\n    model: /m/a.rad\n  b:\n    model: /m/b.rad\n    max-model-len: 4096\n", &fc), RAD_OK);
    CHECK_EQ(fc.models[0].cfg.kv_cache_dtype, "i8");
    CHECK_EQ(fc.models[0].cfg.max_ctx, 65536);
    CHECK_EQ(fc.models[0].cfg.given.at("--max-model-len"), "defaults.max-model-len");
    CHECK_EQ(fc.models[1].cfg.max_ctx, 4096);
    CHECK_EQ(fc.models[1].cfg.given.at("--max-model-len"), "models.b.max-model-len");
    CHECK_EQ(fc.models[0].priority, 5);
    CHECK_EQ(fc.models[1].priority, 5);
}

/* Admission aging is a model key like any other: defaults set it fleet-wide. */
TEST(sched_max_wait_is_a_model_key) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("defaults:\n  sched-max-wait-ms: 1200000\n"
                   "models:\n  a:\n    model: /m/a.rad\n  b:\n    model: /m/b.rad\n    sched-max-wait-ms: 300000\n", &fc),
             RAD_OK);
    CHECK_EQ(fc.models[0].cfg.sched_max_wait_ms, 1200000);
    CHECK_EQ(fc.models[1].cfg.sched_max_wait_ms, 300000);
}

/* One model of a fleet holds slots and another none: the flag is per model like any other. */
TEST(control_vector_slots_are_per_model) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("models:\n  a:\n    model: /m/a.rad\n    control-vector-slots: 4\n"
                   "    control-vector-variant: vector\n  b:\n    model: /m/b.rad\n", &fc),
             RAD_OK);
    CHECK_EQ(fc.models[0].cfg.control_vector_slots, 4);
    CHECK_EQ(fc.models[0].cfg.control_vector, "off");
    CHECK_EQ(fc.models[0].cfg.control_vector_variant, "vector");
    CHECK_EQ(fc.models[1].cfg.control_vector_slots, 0);
    CHECK_EQ(fc.models[1].cfg.control_vector, "disabled");
}

/* The variant's name is listed per model, as MODEL:NAME, so one name under defaults: gives every
 * model a variant of its own without a collision: the switch for a whole fleet at once. */
TEST(a_control_vector_variant_under_defaults_reaches_every_model) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("defaults:\n  control-vector: off\n  control-vector-variant: uncensored\n"
                   "models:\n  a:\n    model: /m/a.rad\n  b:\n    model: /m/b.rad\n", &fc), RAD_OK);
    CHECK_EQ(fc.models[0].cfg.control_vector_variant, "uncensored");
    CHECK_EQ(fc.models[1].cfg.control_vector_variant, "uncensored");
    CHECK_EQ(fc.models[1].cfg.given.at("--control-vector-variant"),
             "defaults.control-vector-variant");
}

/* One model names its vector file and another discovers: the key is per model like any other, and
 * a named file turns that model's feature on with the default off while its sibling stays off. */
TEST(control_vector_file_is_per_model) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("models:\n  a:\n    model: /m/a.rad\n    control-vector-file: /v/a.gguf\n"
                   "  b:\n    model: /m/b.rad\n", &fc), RAD_OK);
    CHECK_EQ(fc.models[0].cfg.control_vector_file, "/v/a.gguf");
    CHECK_EQ(fc.models[0].cfg.control_vector, "off");
    CHECK(fc.models[1].cfg.control_vector_file.empty());
    CHECK_EQ(fc.models[1].cfg.control_vector, "disabled");
}

/* A per-model key under defaults reaches every model, and one model overrides it: per-card-budget
 * is a plain string option on the config table, so the YAML loader's key of the same name carries
 * `off` into that model and an explicit `on` overrides it. */
TEST(per_card_budget_is_a_model_key) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("defaults:\n  per-card-budget: off\n"
                   "models:\n  a:\n    model: /m/a.rad\n  b:\n    model: /m/b.rad\n    per-card-budget: on\n",
                   &fc), RAD_OK);
    CHECK_EQ(fc.models[0].cfg.per_card_budget, "off");
    CHECK_EQ(fc.models[0].cfg.given.at("--per-card-budget"), "defaults.per-card-budget");
    CHECK_EQ(fc.models[1].cfg.per_card_budget, "on");
    CHECK_EQ(fc.models[1].cfg.given.at("--per-card-budget"), "models.b.per-card-budget");
}

TEST(anchors_and_merge_keys) {
    fleet::FleetConfig fc;
    /* Top-level keys starting with x- are ignored, so they can hold anchors. */
    CHECK_EQ(yload("x-common: &common\n  tp: 2\n  max-num-seqs: 4\n"
                  "models:\n  a:\n    <<: *common\n    model: /m/a.rad\n", &fc), RAD_OK);
    CHECK_EQ(fc.models[0].cfg.tp, 2);
    CHECK_EQ(yload("defaults: &d\n  max-num-seqs: 4\n"
                  "models:\n  a:\n    <<: *d\n    model: /m/a.rad\n    tp: 2\n", &fc), RAD_OK);
    CHECK_EQ(fc.models[0].cfg.max_seqs, 4);
    CHECK_EQ(fc.models[0].cfg.tp, 2);
}

TEST(args_order_is_stable_for_reload) {
    fleet::FleetConfig a, b;
    CHECK_EQ(yload("models:\n  q:\n    model: /m/q.rad\n    tp: 2\n    max-num-seqs: 8\n", &a), RAD_OK);
    CHECK_EQ(yload("models:\n  q:\n    max-num-seqs: 8\n    tp: 2\n    model: /m/q.rad\n", &b), RAD_OK);
    CHECK(a.models[0].args == b.models[0].args);
}

/* Brilliance (fast-loop): a reload's change, split into what a loaded engine takes in place (the
 * drafting rule, --draft-suffix, --max-num-seqs) and what still reloads the model; every warm key
 * is an option, so a renamed flag cannot leave one that nothing matches. */
TEST(a_reloads_changes_split_into_warm_and_cold_keys) {
    const std::string base =
        "models:\n  q:\n    model: /m/q.rad\n    tp: 2\n    max-num-seqs: 16\n    num-speculative-tokens: 5\n"
        "    draft-coupling: on\n    draft-verify: traversal\n    draft-depth: adaptive\n"
        "    draft-depth-stop: 0.85\n    draft-depth-load: on\n";
    fleet::FleetConfig a, b, c, d;
    CHECK_EQ(yload(base, &a), RAD_OK);
    CHECK_EQ(yload(base, &b), RAD_OK);
    CHECK(fleet::diff_args(a.models[0].args, b.models[0].args).empty());

    /* Warm only: the stop, the sequence cap and a key added. */
    std::string w = base;
    w.replace(w.find("draft-depth-stop: 0.85"), 22, "draft-depth-stop: 0.9");
    w.replace(w.find("max-num-seqs: 16"), 16, "max-num-seqs: 8");
    w += "    draft-depth-max: 4\n";
    CHECK_EQ(yload(w, &c), RAD_OK);
    const fleet::ArgDiff dw = fleet::diff_args(a.models[0].args, c.models[0].args);
    CHECK(dw.cold.empty());
    CHECK_EQ(dw.warm.size(), (size_t)3);
    bool stop = false, seqs = false, max = false;
    for (const std::string& s : dw.warm) {
        stop |= s == "--draft-depth-stop 0.85 -> 0.9";
        seqs |= s == "--max-num-seqs 16 -> 8";
        max  |= s == "--draft-depth-max (unset) -> 4";
    }
    CHECK(stop && seqs && max);

    /* A cold key beside a warm one: both reported, each on its side. */
    std::string x = w;
    x.replace(x.find("num-speculative-tokens: 5"), 25, "num-speculative-tokens: 3");
    CHECK_EQ(yload(x, &d), RAD_OK);
    const fleet::ArgDiff dx = fleet::diff_args(a.models[0].args, d.models[0].args);
    CHECK_EQ(dx.cold.size(), (size_t)1);
    CHECK(dx.cold.front() == "--num-speculative-tokens 5 -> 3");
    CHECK_EQ(dx.warm.size(), (size_t)3);

    /* What sizes or declares stays cold. */
    for (const char* k : { "--num-speculative-tokens", "--draft-coupling", "--draft-verify", "--tp",
                           "--max-num-batched-tokens", "--max-model-len", "--draft-depth-lag",
                           "--draft-depth-stat", "--draft-window" })
        CHECK(!fleet::warm_key(k));
    size_t n = 0;
    const ConfigFlag* f = config_flags(&n);
    for (const char* k : { "--max-num-seqs", "--draft-depth", "--draft-depth-max", "--draft-depth-min",
                           "--draft-depth-stop", "--draft-depth-load", "--draft-depth-load-from",
                           "--draft-depth-load-min", "--draft-depth-load-late", "--draft-depth-load-calib",
                           "--draft-depth-load-tok-ms", "--draft-depth-load-row-ms",
                           "--draft-depth-load-round-ms", "--draft-depth-load-jump-ms", "--draft-suffix",
                           "--draft-suffix-min-match", "--draft-suffix-max", "--draft-suffix-min-score" }) {
        CHECK(fleet::warm_key(k));
        bool found = false;
        for (size_t i = 0; i < n; ++i) found |= std::string(k) == f[i].name;
        if (!found) radtest::fail(__FILE__, __LINE__, std::string(k) + " is not an option");
    }
}

/* ------------------------------------------------------------------ refused */

TEST(refusals) {
    CHECK(refused(""));
    CHECK(refused("server: {port: 8000}\n"));                                     /* no models */
    CHECK(refused("models: {}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, max-num-seq: 8}\n"));           /* unknown key */
    CHECK(refused("models:\n  a: {model: /m/a.rad, port: 9000}\n"));               /* server key on a model */
    CHECK(refused("models:\n  a: {model: /m/a.rad, served-model-name: x}\n"));
    CHECK(refused("server: {tp: 2}\nmodels:\n  a: {model: /m/a.rad}\n"));          /* model key on server */
    CHECK(refused("tp: 2\nmodels:\n  a: {model: /m/a.rad}\n"));                    /* model key at the top */
    CHECK(refused("models:\n  a:\n    model: /m/a.rad\n    tp: 2\n    tp: 4\n"));  /* given twice */
    CHECK(refused("models:\n  a: {model: /m/a.rad, tp: 0}\n"));                    /* config_parse refuses */
    CHECK(refused("models:\n  a: {tp: 2}\n"));                                     /* no model source */
    CHECK(refused("models:\n  \"a:b\": {model: /m/a.rad}\n"));                    /* ':' is base:adapter */
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  b: {model: /m/b.rad, aliases: [a]}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, weights-disk-tier: yes}\n"));   /* true or false */
    CHECK(refused("models:\n  a: {model: /m/a.rad, tp: [1, 2]}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, ttl: soon}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, park: {ram: maybe}}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, park: {restore: soon}}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, flex: {kv: {min-tokens: 9, max-tokens: 3}}}\n"));
    CHECK(refused("defaults: {aliases: [x]}\nmodels:\n  a: {model: /m/a.rad}\n"));
    CHECK(refused("server: {log: loud}\nmodels:\n  a: {model: /m/a.rad}\n"));
    CHECK(refused("cards: [0, 0]\nmodels:\n  a: {model: /m/a.rad}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad}\ngroups:\n  g: {together: [a, nope]}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  b: {model: /m/b.rad}\n"
                  "groups:\n  g: {together: [a, b]}\n  h: {exclusive: [b, a]}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad}\ngroups:\n  g: {together: [a]}\n"));
    CHECK(refused("models:\n  a: [unclosed\n"));                                   /* YAML syntax */
    CHECK(refused("---\nmodels: {a: {model: /m/a.rad}}\n---\nmodels: {b: {model: /m/b.rad}}\n"));
}

/* ------------------------------------------------------------------ migrated */

TEST(command_line_becomes_yaml) {
    std::vector<std::string> args{ "radiance", "--model", "/models/q38-27b.rad", "--host", "::", "--port", "8000",
                                   "--tp", "2", "--kv-cache-dtype", "i8", "--gpu-headroom-mib", "160",
                                   "--weights-disk-tier", "--allow-host", "a.example", "--allow-host", "b.example",
                                   "--chat-template-kwargs", "{\"enable_thinking\": false}", "-v" };
    const std::string y = yaml_of(args);
    fleet::FleetConfig fc;
    CHECK_EQ(yload(y, &fc), RAD_OK);
    REQUIRE_EQ(fc.models.size(), 1u);
    const fleet::ModelEntry& m = fc.models[0];
    CHECK_EQ(m.name, "q38-27b");
    CHECK_EQ(m.cfg.model, "/models/q38-27b.rad");
    CHECK_EQ(m.cfg.host, "::");
    CHECK_EQ(m.cfg.tp, 2);
    CHECK_EQ(m.cfg.kv_cache_dtype, "i8");
    CHECK_EQ(m.cfg.gpu_headroom_mib, 160);
    CHECK(m.cfg.weights_disk_tier);
    CHECK_EQ(m.cfg.allow_hosts.size(), 2u);
    CHECK_EQ(m.cfg.chat_template_kwargs.at("enable_thinking"), "false");
    CHECK(fc.log == Log::Debug);
    CHECK(fc.log_set);

    /* A cache this release refuses is written as the command line gave it, with what replaces it
     * as a comment beside it; the file still loads as YAML, and the refusal comes from the key. */
    const std::string packed = yaml_of({ "radiance", "--model", "/m/a.rad", "--kv-cache-dtype", "k6_v4" });
    CHECK(packed.find("kv-cache-dtype: k6_v4   # not served: i8 is the 8-bit cache") != std::string::npos);
    const std::string e4m3 = yaml_of({ "radiance", "--model", "/m/a.rad", "--kv-cache-dtype", "fp8" });
    CHECK(e4m3.find("kv-cache-dtype: fp8   # served for few models") != std::string::npos);
    fleet::FleetConfig fe;
    CHECK_EQ(yload(e4m3, &fe), RAD_OK);
    CHECK_EQ(fe.models[0].cfg.kv_cache_dtype, "fp8");
    CHECK(y.find('#') == std::string::npos);
}

TEST(entry_name_keeps_a_checkpoint_name_whole) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload(yaml_of({ "radiance", "--model", "/hf/Qwen3.8-27B-FP8", "--tp", "1" }), &fc), RAD_OK);
    CHECK_EQ(fc.models[0].name, "Qwen3.8-27B-FP8");
    CHECK(!fc.log_set);
}

TEST(durations) {
    int64_t ms = 0;
    CHECK(fleet::parse_duration_ms("250ms", &ms) && ms == 250);
    CHECK(fleet::parse_duration_ms("30", &ms) && ms == 30000);
    CHECK(fleet::parse_duration_ms("2h", &ms) && ms == 7200000);
    CHECK(!fleet::parse_duration_ms("", &ms));
    CHECK(!fleet::parse_duration_ms("1.5s", &ms));
    CHECK(!fleet::parse_duration_ms("5d", &ms));
}

/* ------------------------------------------------------------------ the launcher's overrides */

/* Brilliance: win\serve.ps1's -Listen, -Port and -ApiKey reach the engine as BRILLIANCE_SERVER_*,
 * which this reader applies over the file's server: block whatever its layout. These are the
 * layouts the launcher's old line rewrite misread (a flow mapping, a commented key line, an anchor,
 * a block at the end of the file without a final newline, no block at all). */
namespace {

struct ServerEnv {
    ServerEnv(const char* host, const char* port, const char* key) {
        put("BRILLIANCE_SERVER_HOST", host);
        put("BRILLIANCE_SERVER_PORT", port);
        put("BRILLIANCE_SERVER_API_KEY", key);
    }
    ~ServerEnv() {
        unsetenv("BRILLIANCE_SERVER_HOST");
        unsetenv("BRILLIANCE_SERVER_PORT");
        unsetenv("BRILLIANCE_SERVER_API_KEY");
    }
    static void put(const char* n, const char* v) {
        if (v) setenv(n, v, 1);
        else   unsetenv(n);
    }
};

const char* const kLayouts[] = {
    /* block, comments beside and between the keys */
    "# a profile\nserver:\n  host: 127.0.0.1   # loopback\n  # port: 1\n  port: 8001\n  api-key: file-key\n"
    "models:\n  a:\n    model: /m/a.rad\n",
    /* a flow mapping on the server: line, with a comment after it */
    "server: {host: 127.0.0.1, port: 8001, api-key: file-key}  # inline\nmodels:\n  a:\n    model: /m/a.rad\n",
    /* `server:` with a trailing comment */
    "server:   # the listener\n  host: 127.0.0.1\n  port: 8001\n  api-key: file-key\nmodels:\n  a:\n    model: /m/a.rad\n",
    /* an anchor and a merge key */
    "x-net: &net\n  host: 127.0.0.1\n  port: 8001\nserver:\n  <<: *net\n  api-key: file-key\n"
    "models:\n  a:\n    model: /m/a.rad\n",
    /* the server block last, no newline at the end */
    "models:\n  a:\n    model: /m/a.rad\nserver:\n  host: 127.0.0.1\n  port: 8001\n  api-key: file-key",
};

}  // namespace

TEST(the_launchers_draft_off_clears_coupled_and_prompt_lookup_settings) {
    const std::string yaml =
        "models:\n  a:\n    model: /m/a.rad\n    tp: 2\n    num-speculative-tokens: 5\n"
        "    draft-model: /m/draft.rad\n    draft-coupling: on\n    draft-verify: traversal\n"
        "    draft-depth: adaptive\n    draft-depth-load: on\n    checkpoint-draft-window: true\n"
        "  b:\n    model: /m/b.rad\n    spec-ngram: 6\n    spec-ngram-min: 3\n";
    fleet::FleetConfig per_model, all_models;
    setenv("BRILLIANCE_MODEL_DRAFT", "a=off", 1);
    const int per_model_status = yload(yaml, &per_model);
    unsetenv("BRILLIANCE_MODEL_DRAFT");
    setenv("BRILLIANCE_MODEL_SPECULATION", "off", 1);
    const int all_models_status = yload(yaml, &all_models);
    unsetenv("BRILLIANCE_MODEL_SPECULATION");

    REQUIRE_EQ(per_model_status, RAD_OK);
    REQUIRE_EQ(all_models_status, RAD_OK);
    REQUIRE_EQ(per_model.models.size(), 2u);
    REQUIRE_EQ(all_models.models.size(), 2u);
    const Config& a = per_model.models[0].cfg;
    CHECK_EQ(a.tp, 2);
    CHECK_EQ(a.n_spec, 0);
    CHECK(a.draft_model.empty());
    CHECK(!a.draft_coupling);
    CHECK(!a.draft_verify_traversal);
    CHECK(!a.draft_depth_adaptive);
    CHECK(!a.draft_depth_load);
    CHECK(!a.checkpoint_draft_window);
    CHECK(!a.given.count("--draft-verify"));
    CHECK_EQ(a.given.at("--num-speculative-tokens"), "environment (BRILLIANCE_MODEL_DRAFT)");
    CHECK_EQ(per_model.models[1].cfg.spec_ngram, 6);
    CHECK_EQ(all_models.models[0].cfg.n_spec, 0);
    CHECK(!all_models.models[0].cfg.draft_coupling);
    CHECK_EQ(all_models.models[1].cfg.n_spec, 0);
    CHECK_EQ(all_models.models[1].cfg.spec_ngram, 0);
    CHECK(!all_models.models[1].cfg.given.count("--spec-ngram-min"));
}

/* Brilliance (plugload-2612): serve.ps1 hands radiance a Looper adapter it found in the model folder or
 * fetched, when the profile's looper-adapter: path is not there. It replaces only the file's own key. */
TEST(the_launchers_adapter_replaces_the_looper_adapter_the_model_sets) {
    const std::string yaml =
        "models:\n  a:\n    model: /m/a.rad\n    plugin-options:\n      qwen4exp_fp8:\n"
        "        looper-mode: hc-cascade\n        looper-adapter: D:/models/hf/x/y/ad.safetensors\n"
        "  b:\n    model: /m/b.rad\n";
    fleet::FleetConfig fc;
    setenv("BRILLIANCE_MODEL_ADAPTER", "a=C:/store/x/y/ad.safetensors", 1);
    const int st = yload(yaml, &fc);
    REQUIRE_EQ(st, RAD_OK);
    REQUIRE_EQ(fc.models.size(), 2u);
    const auto& opts = fc.models[0].cfg.plugin_options.at("qwen4exp_fp8");
    CHECK_EQ(opts.at("looper-adapter").value, "C:/store/x/y/ad.safetensors");
    CHECK_EQ(opts.at("looper-adapter").path, "BRILLIANCE_MODEL_ADAPTER");
    CHECK_EQ(opts.at("looper-mode").value, "hc-cascade");
    CHECK(fc.models[1].cfg.plugin_options.empty());

    /* A model with no looper-adapter: is refused, not given one; 'off' is refused too. */
    fleet::FleetConfig none, off;
    setenv("BRILLIANCE_MODEL_ADAPTER", "b=C:/store/x/y/ad.safetensors", 1);
    CHECK(yload(yaml, &none) != RAD_OK);
    setenv("BRILLIANCE_MODEL_ADAPTER", "a=off", 1);
    CHECK(yload(yaml, &off) != RAD_OK);
    unsetenv("BRILLIANCE_MODEL_ADAPTER");
}

TEST(the_listener_defaults_to_loopback_and_keeps_an_explicit_host) {
    ServerEnv none(nullptr, nullptr, nullptr);
    fleet::FleetConfig defaulted;
    REQUIRE_EQ(yload("models: {a: {model: /m/a.rad}}\n", &defaulted), RAD_OK);
    REQUIRE_EQ(defaulted.models.size(), 1u);
    const Config& c = defaulted.models[0].cfg;
    CHECK_EQ(c.host, "127.0.0.1");
    CHECK_EQ(c.port, 8000);
    CHECK(c.api_key.empty());
    CHECK(!c.given.count("--host"));

    fleet::FleetConfig explicit_host;
    REQUIRE_EQ(yload("server: {host: 0.0.0.0}\nmodels: {a: {model: /m/a.rad}}\n",
                     &explicit_host), RAD_OK);
    REQUIRE_EQ(explicit_host.models.size(), 1u);
    CHECK_EQ(explicit_host.models[0].cfg.host, "0.0.0.0");
    CHECK_EQ(explicit_host.models[0].cfg.given.at("--host"), "server.host");
}

TEST(the_file_is_read_whatever_its_layout) {
    ServerEnv none(nullptr, nullptr, nullptr);
    for (const char* text : kLayouts) {
        fleet::FleetConfig fc;
        CHECK_EQ(yload(text, &fc), RAD_OK);
        if (fc.models.empty()) continue;
        const Config& c = fc.models[0].cfg;
        CHECK_EQ(c.host, "127.0.0.1");
        CHECK_EQ(c.port, 8001);
        CHECK_EQ(c.api_key, "file-key");
    }
}

TEST(the_launcher_overrides_replace_the_file_s_server_keys) {
    setenv("RAD_FLEET_TEST_KEY", "env-key", 1);
    {
        ServerEnv over("0.0.0.0", "8004", "env:RAD_FLEET_TEST_KEY");
        for (const char* text : kLayouts) {
            fleet::FleetConfig fc;
            CHECK_EQ(yload(text, &fc), RAD_OK);
            if (fc.models.empty()) continue;
            const Config& c = fc.models[0].cfg;
            CHECK_EQ(c.host, "0.0.0.0");
            CHECK_EQ(c.port, 8004);
            CHECK_EQ(c.api_key, "env-key");
            CHECK_EQ(c.api_key_env, "RAD_FLEET_TEST_KEY");
            CHECK_EQ(c.given.at("--host"), "environment (BRILLIANCE_SERVER_HOST)");
            CHECK_EQ(c.given.at("--port"), "environment (BRILLIANCE_SERVER_PORT)");
            CHECK_EQ(c.given.at("--api-key-env"), "environment (BRILLIANCE_SERVER_API_KEY)");
            CHECK(!c.given.count("--api-key"));
        }
    }
    {
        /* off: no key at all, whichever spelling the file used */
        ServerEnv off(nullptr, nullptr, "off");
        for (const char* text : kLayouts) {
            fleet::FleetConfig fc;
            CHECK_EQ(yload(text, &fc), RAD_OK);
            if (fc.models.empty()) continue;
            CHECK(fc.models[0].cfg.api_key.empty());
            CHECK_EQ(fc.models[0].cfg.port, 8001);   /* what is not overridden stays the file's */
            CHECK_EQ(fc.models[0].cfg.given.at("--port"), "server.port");
        }
        fleet::FleetConfig fc;
        CHECK_EQ(yload("server:\n  api-key-env: RAD_FLEET_TEST_UNSET_VAR\nmodels:\n  a:\n    model: /m/a.rad\n", &fc), RAD_OK);
        CHECK(fc.models[0].cfg.api_key.empty());
    }
    unsetenv("RAD_FLEET_TEST_KEY");
}

TEST(the_launcher_overrides_need_no_server_block) {
    ServerEnv over("0.0.0.0", "8004", nullptr);
    fleet::FleetConfig fc;
    CHECK_EQ(yload("models:\n  a:\n    model: /m/a.rad\n  b:\n    model: /m/b.rad\n", &fc), RAD_OK);
    for (const fleet::ModelEntry& m : fc.models) {
        CHECK_EQ(m.cfg.host, "0.0.0.0");
        CHECK_EQ(m.cfg.port, 8004);
    }
}

/* A reload rereads the file with the same variables, so an unchanged listener compares equal and a
 * model-level edit applies (Fleet::reload refuses only server: and cards: changes). */
TEST(a_reload_sees_the_same_overrides) {
    ServerEnv over("0.0.0.0", "8004", "off");
    fleet::FleetConfig a, b;
    CHECK_EQ(yload("server:\n  port: 8000\nmodels:\n  a:\n    model: /m/a.rad\n    max-num-seqs: 4\n", &a), RAD_OK);
    CHECK_EQ(yload("server:\n  port: 8000\nmodels:\n  a:\n    model: /m/a.rad\n    max-num-seqs: 8\n", &b), RAD_OK);
    CHECK_EQ(a.models[0].cfg.host, b.models[0].cfg.host);
    CHECK_EQ(a.models[0].cfg.port, b.models[0].cfg.port);
    CHECK_EQ(a.models[0].cfg.api_key, b.models[0].cfg.api_key);
    CHECK_EQ(b.models[0].cfg.max_seqs, 8);
    CHECK(a.models[0].args != b.models[0].args);
}

TEST(the_launcher_overrides_refuse_a_key_itself) {
    {
        ServerEnv bad(nullptr, nullptr, "sk-a-real-key");
        CHECK(refused("models:\n  a:\n    model: /m/a.rad\n"));
    }
    {
        ServerEnv bad(nullptr, nullptr, "env:");
        CHECK(refused("models:\n  a:\n    model: /m/a.rad\n"));
    }
    {
        ServerEnv bad(nullptr, "eighty", nullptr);
        CHECK(refused("models:\n  a:\n    model: /m/a.rad\n"));
    }
    {
        /* empty is unset */
        ServerEnv empty("", "", "");
        fleet::FleetConfig fc;
        CHECK_EQ(yload("server:\n  port: 8001\nmodels:\n  a:\n    model: /m/a.rad\n", &fc), RAD_OK);
        CHECK_EQ(fc.models[0].cfg.port, 8001);
    }
}

/* Every key the loader places at the server and memory levels is an option in the table, so a
 * renamed flag cannot leave a level key that nothing accepts. */
TEST(level_keys_are_options) {
    size_t n = 0;
    const ConfigFlag* f = config_flags(&n);
    for (const char* level : { "server", "memory" }) {
        CHECK(!fleet::level_keys(level).empty());
        for (const std::string& k : fleet::level_keys(level)) {
            bool found = false;
            for (size_t i = 0; i < n; ++i) found |= ("--" + k) == f[i].name;
            if (!found) radtest::fail(__FILE__, __LINE__, std::string(level) + "." + k + " is not an option");
        }
    }
}

/* ------------------------------------------------------------------ virtual ids (§8.5) */

namespace {
const char* const kPair =
    "models:\n"
    "  flashnext: {model: /m/a.rad}\n"
    "  qwen: {model: /m/b.rad}\n"
    "  coding: {pool: [flashnext, qwen], aliases: [assist]}\n"
    "groups:\n"
    "  pair: {exclusive: [flashnext, qwen]}\n";
}

TEST(a_pooled_entry_is_a_virtual_id_not_a_model) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload(kPair, &fc), RAD_OK);
    CHECK_EQ(fc.models.size(), 2u);
    CHECK_EQ(fc.virtuals.size(), 1u);
    if (fc.virtuals.size() != 1) return;
    const fleet::VirtualEntry& v = fc.virtuals[0];
    CHECK_EQ(v.name, "coding");
    CHECK(v.members == std::vector<std::string>({"flashnext", "qwen"}));   /* preference order */
    CHECK(v.aliases == std::vector<std::string>({"assist"}));
    CHECK(fc.find("coding") == nullptr);                         /* not a model to the fleet */
    /* A pool needs no group at all: routing and residency coupling are separate keys, and the
     * members may sit in any groups, or none. */
    fleet::FleetConfig p;
    CHECK_EQ(yload("models:\n  a: {model: /m/a.rad}\n  b: {model: /m/b.rad}\n"
                   "  g: {model: /m/g.rad}\n  coding: {pool: [g, b, a]}\n"
                   "groups:\n  pair: {exclusive: [a, b]}\n", &p),
             RAD_OK);
    CHECK_EQ(p.virtuals.size(), 1u);
    if (!p.virtuals.empty())
        CHECK(p.virtuals[0].members == std::vector<std::string>({"g", "b", "a"}));
    /* A virtual id may be listed before the models it pools: the file is checked after the
     * last entry, and routing reads names only when a request routes. */
    fleet::FleetConfig f;
    CHECK_EQ(yload("models:\n  coding: {pool: [m]}\n  m: {model: /m/m.rad}\n", &f), RAD_OK);
    CHECK_EQ(f.virtuals.size(), 1u);
    CHECK_EQ(f.models.size(), 1u);
    /* Two virtual ids may pool the same models, in any order each. */
    fleet::FleetConfig o;
    CHECK_EQ(yload("models:\n  a: {model: /m/a.rad}\n  b: {model: /m/b.rad}\n"
                   "  one: {pool: [a, b]}\n  two: {pool: [b, a]}\n", &o), RAD_OK);
    CHECK_EQ(o.virtuals.size(), 2u);
    /* pool-spill is off unless set, and belongs to a pool alone. */
    CHECK_EQ(v.spill, 0);
    fleet::FleetConfig sp;
    CHECK_EQ(yload("models:\n  a: {model: /m/a.rad}\n  b: {model: /m/b.rad}\n"
                   "  v: {pool: [a, b], pool-spill: 2}\n", &sp), RAD_OK);
    if (!sp.virtuals.empty()) CHECK_EQ(sp.virtuals[0].spill, 2);
    CHECK(refused("models:\n  a: {model: /m/a.rad, pool-spill: 2}\n"));
    CHECK(refused("defaults: {pool-spill: 2}\nmodels:\n  a: {model: /m/a.rad}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  v: {pool: [a], pool-spill: -1}\n"));
}

TEST(virtual_ids_that_could_never_route_are_refused) {
    /* A pool is a non-empty list of ids. */
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  v: {pool: []}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  v: {pool: a}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  v: {pool: [a, a]}\n"));
    /* Members are model ids: not unknown names, not aliases, not other virtual ids. */
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  v: {pool: [nope]}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, aliases: [x]}\n  v: {pool: [x]}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  v: {pool: [a]}\n  w: {pool: [v]}\n"));
    /* The entry configures no engine of its own. */
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  v: {model: /m/v.rad, pool: [a]}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  v: {pool: [a], tp: 2}\n"));
    /* An alias may not collide; a pool cannot be a default; group: names residency coupling
     * now, not routing -- it is no key of a models: entry. */
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  v: {pool: [a], aliases: [a]}\n"));
    CHECK(refused("defaults: {pool: [a]}\nmodels:\n  a: {model: /m/a.rad}\n  v: {pool: [a]}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  b: {model: /m/b.rad}\n  v: {group: [a, b]}\n"
                  "groups:\n  pair: {exclusive: [a, b]}\n"));
    /* The aliases of a virtual id hold no ':' and no whitespace, as a model's aliases do; and
     * a pool on an entry that names a model belongs to a virtual id, not to it. */
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  v: {pool: [a], aliases: [\"x y\"]}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, pool: [a]}\n"));
    /* A pool is a list of ids: not a map, not a nested list, not an empty string. */
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  v: {pool: {a: 1}}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  v: {pool: [[a]]}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  v: {pool: [\"\"]}\n"));
    /* A file of only virtual ids routes among nothing: there is no model in it to boot. */
    CHECK(refused("models:\n  v: {pool: [w]}\n  w: {pool: [v]}\n"));
    /* A group couples the residency of models; a virtual id has no residency of its own. */
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  v: {pool: [a]}\n"
                  "groups:\n  g: {together: [v, a]}\n"));
    /* Names collide across the kinds in both directions: a virtual id cannot take a model's
     * alias for its name, and a model cannot take a virtual id's name for an alias. */
    CHECK(refused("models:\n  a: {model: /m/a.rad, aliases: [x]}\n  x: {pool: [a]}\n"));
    CHECK(refused("models:\n  x: {pool: [a]}\n  a: {model: /m/a.rad, aliases: [x]}\n"));
}

TEST(a_virtual_id_may_balance_its_pool) {
    /* Off unless asked: a pool is a preference order. */
    fleet::FleetConfig plain;
    CHECK_EQ(yload(kPair, &plain), RAD_OK);
    if (plain.virtuals.size() == 1) CHECK(!plain.virtuals[0].balance);
    fleet::FleetConfig fc;
    CHECK_EQ(yload("models:\n  a: {model: /m/a.rad, cards: [0]}\n  b: {model: /m/a.rad, cards: [1]}\n"
                   "  v: {pool: [a, b], balance: true, aliases: [w]}\n", &fc),
             RAD_OK);
    CHECK_EQ(fc.virtuals.size(), 1u);
    if (fc.virtuals.size() == 1) {
        CHECK(fc.virtuals[0].balance);
        CHECK(fc.virtuals[0].members == std::vector<std::string>({"a", "b"}));
    }
    /* A boolean, beside a pool only: not on a model, not a default. */
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  v: {pool: [a], balance: maybe}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, balance: true}\n"));
    CHECK(refused("defaults: {balance: true}\nmodels:\n  a: {model: /m/a.rad}\n  v: {pool: [a]}\n"));
}

TEST(preload_controls_startup_loading_per_model_and_via_defaults) {
    using P = fleet::ModelEntry::Preload;
    {
        fleet::FleetConfig fc;
        CHECK_EQ(yload("models:\n  solo: {model: /m/a.rad}\n", &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), 1u);
        CHECK(fc.models[0].preload == P::Auto);
        CHECK(fc.models[0].preloads(1));
        CHECK(!fc.models[0].preloads(2));
    }
    {
        fleet::FleetConfig fc;
        CHECK_EQ(yload("models:\n  solo: {model: /m/a.rad, preload: false}\n", &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), 1u);
        CHECK(fc.models[0].preload == P::No);
        CHECK(!fc.models[0].preloads(1));
    }
    {
        fleet::FleetConfig fc;
        CHECK_EQ(yload("defaults: {preload: false}\nmodels:\n"
                       "  a: {model: /m/a.rad}\n"
                       "  b: {model: /m/b.rad, preload: true}\n"
                       "  c: {model: /m/c.rad, preload: auto}\n"
                       "  d: {model: /m/d.rad, pin: true}\n", &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), 4u);
        CHECK(fc.models[0].preload == P::No);
        CHECK(!fc.models[0].preloads(4));
        CHECK(fc.models[1].preload == P::Yes);
        CHECK(fc.models[1].preloads(4));
        CHECK(fc.models[2].preload == P::Auto);
        CHECK(!fc.models[2].preloads(4));
        CHECK(fc.models[3].preload == P::No);
        CHECK(fc.models[3].preloads(4));  /* pin always preloads */
    }
    CHECK(refused("models:\n  a: {model: /m/a.rad, preload: maybe}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad}\n  v: {pool: [a], preload: true}\n"));
}

TEST(plan_room_keep_fixed_tiebreak_and_flex_claim_boundaries) {
    /* Resident::keep blocks eviction even at lower priority and is named in *why. */
    {
        const std::vector<fleet::CardRoom> cards = { { 0, 100 } };
        fleet::Resident r;
        r.id = 0;
        r.cards = { 0 };
        r.charge = 900;
        r.priority = 0;
        r.keep = true;
        r.idle_s = 100.0;
        r.restore_s = 1.0;
        fleet::RoomPlan plan;
        std::string why;
        CHECK(!fleet::plan_room(cards, { r }, /*tp=*/1, /*need=*/500, /*priority=*/10,
                                /*forced=*/{}, /*prefer=*/{}, /*fixed=*/nullptr, &plan, &why));
        CHECK(why.find("staying: #0") != std::string::npos);
    }

    /* fixed naming a card absent from cards returns false with clear reason. */
    {
        const std::vector<fleet::CardRoom> cards = { { 0, 1000 } };
        const std::vector<int> fixed = { 3 };
        fleet::RoomPlan plan;
        std::string why;
        CHECK(!fleet::plan_room(cards, {}, /*tp=*/1, /*need=*/500, /*priority=*/0,
                                /*forced=*/{}, /*prefer=*/{}, &fixed, &plan, &why));
        CHECK(why.find("not all available") != std::string::npos);
    }

    /* leaves_before clamps restore_s == 0.0 (no div-by-zero/NaN) and breaks ties by lower id. */
    {
        fleet::Resident a, b;
        a.id = 1; a.cards = { 0 }; a.charge = 100; a.idle_s = 10.0; a.restore_s = 0.0;
        b.id = 2; b.cards = { 0 }; b.charge = 100; b.idle_s = 10.0; b.restore_s = 0.0;
        CHECK(fleet::leaves_before(a, b));
        CHECK(!fleet::leaves_before(b, a));
    }

    /* flex_claim clamps kv_min_tokens > max_tokens, ignores kv < kv_one, and clamps experts_min. */
    {
        const int64_t MiB = 1LL << 20;
        /* kv_min_tokens (200) > max_tokens (100): clamped to max_tokens -> need + (kv_ceiling - kv_one) = 1900. */
        CHECK_EQ(fleet::flex_claim(/*need=*/1000, /*want=*/2000, /*kv_fixed=*/0,
                                   /*kv_ceiling=*/1000, /*kv_one=*/100, /*max_tokens=*/100,
                                   /*experts=*/0, /*expert_floor=*/0,
                                   /*kv_min_tokens=*/200, /*experts_min_mib=*/-1),
                 1900LL);
        /* kv_ceiling (50) < kv_one (100): no negative delta -> stays at need (1000). */
        CHECK_EQ(fleet::flex_claim(/*need=*/1000, /*want=*/2000, /*kv_fixed=*/0,
                                   /*kv_ceiling=*/50, /*kv_one=*/100, /*max_tokens=*/100,
                                   /*experts=*/0, /*expert_floor=*/0,
                                   /*kv_min_tokens=*/10, /*experts_min_mib=*/-1),
                 1000LL);
        /* experts_min_mib (20) > experts (10 MiB): clamped to experts (10 MiB) -> need + 10 MiB. */
        CHECK_EQ(fleet::flex_claim(/*need=*/10 * MiB, /*want=*/30 * MiB, /*kv_fixed=*/0,
                                   /*kv_ceiling=*/0, /*kv_one=*/0, /*max_tokens=*/0,
                                   /*experts=*/10 * MiB, /*expert_floor=*/0,
                                   /*kv_min_tokens=*/-1, /*experts_min_mib=*/20),
                 20 * MiB);
    }
}

TEST(scheduler_max_in_flight_is_parsed_and_bounded) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload(
        "scheduler:\n"
        "  max-in-flight: 6\n"
        "models:\n"
        "  m:\n"
        "    model: /tmp/m.gguf\n",
        &fc), RAD_OK);
    CHECK_EQ(fc.max_in_flight, 6);

    CHECK(refused(
        "scheduler:\n"
        "  max-in-flight: 0\n"
        "models:\n"
        "  m:\n"
        "    model: /tmp/m.gguf\n"));
    CHECK(refused(
        "scheduler:\n"
        "  max-in-flight: 5000\n"
        "models:\n"
        "  m:\n"
        "    model: /tmp/m.gguf\n"));
}

/* Brilliance: --expert-history is a Preview feature, off by default, and may be set per model or
 * under defaults: in YAML; only on and off are legal. */
TEST(fleet_expert_history_is_preview_off_by_default_and_inherits) {
    fleet::FleetConfig fc;
    REQUIRE_EQ(yload("models:\n  a: {model: /m/a.rad}\n"
                     "  b: {model: /m/b.rad, expert-history: on}\n"
                     "  c: {model: /m/c.rad, expert-history: off}\n", &fc), RAD_OK);
    CHECK(!fc.models[0].cfg.expert_history);
    CHECK(fc.models[1].cfg.expert_history);
    CHECK(!fc.models[2].cfg.expert_history);
    CHECK_EQ(fc.models[1].cfg.given.at("--expert-history"),
             std::string("models.b.expert-history"));

    /* An inherited `on` is opted out by a model's explicit `off`. */
    REQUIRE_EQ(yload("defaults:\n  expert-history: on\n"
                     "models:\n  a: {model: /m/a.rad}\n"
                     "  b: {model: /m/b.rad, expert-history: off}\n", &fc), RAD_OK);
    CHECK(fc.models[0].cfg.expert_history);
    CHECK_EQ(fc.models[0].cfg.given.at("--expert-history"),
             std::string("defaults.expert-history"));
    CHECK(!fc.models[1].cfg.expert_history);
    CHECK_EQ(fc.models[1].cfg.given.at("--expert-history"),
             std::string("models.b.expert-history"));

    REQUIRE_EQ(yload("defaults:\n  expert-history: off\n"
                     "models:\n  a: {model: /m/a.rad}\n"
                     "  b: {model: /m/b.rad, expert-history: on}\n", &fc), RAD_OK);
    CHECK(!fc.models[0].cfg.expert_history);
    CHECK_EQ(fc.models[0].cfg.given.at("--expert-history"),
             std::string("defaults.expert-history"));
    CHECK(fc.models[1].cfg.expert_history);
    CHECK_EQ(fc.models[1].cfg.given.at("--expert-history"),
             std::string("models.b.expert-history"));

    CHECK(refused("models:\n  a: {model: /m/a.rad, expert-history: true}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, expert-history: auto}\n"));

    for (const char* val : { "on", "off" }) {
        const std::string y = yaml_of({ "radiance", "--model", "/m/a.rad",
                                        "--expert-history", val });
        CHECK(y.find(std::string("    expert-history: ") + val + "\n") != std::string::npos);
        fleet::FleetConfig f;
        REQUIRE_EQ(yload(y, &f), RAD_OK);
        CHECK_EQ(f.models[0].cfg.expert_history, std::string(val) == "on");
    }
}

/* Brilliance: a relative expert-profile names a file beside the configuration; an absolute one,
 * or a configuration with no folder part, is left alone. Both the Config and the flag list. */
TEST(fleet_expert_profile_is_taken_beside_the_configuration) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("models:\n  a:\n    model: /m/a.rad\n    expert-profile: a-profile.json\n"
                   "  b:\n    model: /m/b.rad\n    expert-profile: D:/p/b.json\n", &fc), RAD_OK);
    fleet::resolve_beside("C:\\pkg\\profiles\\x.yaml", &fc);
    const std::string want = "C:\\pkg\\profiles\\a-profile.json";
    CHECK_EQ(fc.models[0].cfg.expert_profile, want);
    bool in_args = false;
    for (size_t i = 0; i + 1 < fc.models[0].args.size(); ++i)
        if (fc.models[0].args[i] == "--expert-profile") in_args = fc.models[0].args[i + 1] == want;
    CHECK(in_args);
    CHECK_EQ(fc.models[1].cfg.expert_profile, std::string("D:/p/b.json"));
    fleet::FleetConfig fd;
    CHECK_EQ(yload("models:\n  a:\n    model: /m/a.rad\n    expert-profile: a-profile.json\n", &fd), RAD_OK);
    fleet::resolve_beside("x.yaml", &fd);
    CHECK_EQ(fd.models[0].cfg.expert_profile, std::string("a-profile.json"));
}

/* Regression for #737: docs/MULTIMODEL.md documents scalar shorthands for park: (ram|disk|unload)
 * and flex: (true|false) alongside their mapping forms. */
TEST(park_and_flex_accept_documented_scalar_shorthands) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload(
        "models:\n"
        "  a:\n"
        "    model: /m/a.rad\n"
        "    park: unload\n"
        "    flex: true\n"
        "  b:\n"
        "    model: /m/b.rad\n"
        "    park: ram\n"
        "    flex: false\n"
        "  c:\n"
        "    model: /m/c.rad\n"
        "    park: disk\n",
        &fc), RAD_OK);
    REQUIRE_EQ(fc.models.size(), 3u);
    CHECK(fc.models[0].park.vram == fleet::ParkSpec::Vram::None);
    CHECK(fc.models[0].park.ram == fleet::ParkSpec::Ram::Never);
    CHECK(fc.models[0].park.restore == fleet::ParkSpec::Restore::Auto);
    CHECK_EQ(fc.models[0].flex.kv_max_tokens, -1);
    CHECK_EQ(fc.models[0].flex.experts_max_mib, -1);

    CHECK(fc.models[1].park.ram == fleet::ParkSpec::Ram::Required);
    CHECK_EQ(fc.models[1].flex.kv_max_tokens, 0);
    CHECK_EQ(fc.models[1].flex.experts_max_mib, 0);

    CHECK(fc.models[2].park.ram == fleet::ParkSpec::Ram::Allowed);

    CHECK(refused("models:\n  a: {model: /m/a.rad, park: bogus}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, flex: maybe}\n"));
}

/* Heterogeneous fleet configuration: a fleet spanning four cards can assign disjoint card groups
 * (e.g. RDNA4 [0, 1] and Vega 20 [2, 3]) to separate engines in one process. */
TEST(heterogeneous_fleet_config_parses) {
    fleet::FleetConfig fc;
    CHECK_EQ(yload("cards: [0, 1, 2, 3]\n"
                   "models:\n"
                   "  model_a:\n"
                   "    model: /m/qwen.rad\n"
                   "    cards: [0, 1]\n"
                   "    tp: 2\n"
                   "    pin: true\n"
                   "  model_b:\n"
                   "    model: /m/qwen.rad\n"
                   "    cards: [2, 3]\n"
                   "    tp: 2\n"
                   "    pin: true\n",
                   &fc),
             RAD_OK);
    CHECK(fc.cards == std::vector<int>({ 0, 1, 2, 3 }));
    REQUIRE_EQ(fc.models.size(), 2u);
    CHECK_EQ(fc.models[0].name, "model_a");
    CHECK(fc.models[0].cards == std::vector<int>({ 0, 1 }));
    CHECK_EQ(fc.models[0].cfg.tp, 2);
    CHECK_EQ(fc.models[1].name, "model_b");
    CHECK(fc.models[1].cards == std::vector<int>({ 2, 3 }));
    CHECK_EQ(fc.models[1].cfg.tp, 2);
}

/* Two shared Registries bound to different GPU devices filter kernel plugins independently without
 * dropping another architecture's device rows from the shared plugin set. */
TEST(shared_registries_filter_code_device_independently) {
    Registry base;
    CHECK_EQ(base.code_device(), -1);

    /* Unloaded share independence: each shared Registry owns its own code_device_. */
    {
        auto a = base.share();
        auto b = base.share();
        a->set_code_device(0);
        b->set_code_device(2);
        CHECK_EQ(base.code_device(), -1);
        CHECK_EQ(a->code_device(), 0);
        CHECK_EQ(b->code_device(), 2);
    }

    const std::string dir = home() + "/testkernels";
    struct stat st {};
    if (stat((dir + "/radtest_over.so").c_str(), &st) != 0 ||
        stat((dir + "/radtest_base.so").c_str(), &st) != 0)
        return;

    /* Load both plugins once into the shared set: radtest_over ahead of radtest_base. */
    CHECK_EQ(base.load_dir(dir, { "radtest_over", "radtest_base" }), RAD_OK);

    /* Simulate heterogeneous cards: radtest_over runs only on device 0 (e.g. gfx1201) and
     * radtest_base runs only on device 2 (e.g. gfx906). */
    base.set_device_code_probe([](const Plugin& p, int dev, std::string* why) -> bool {
        if (p.name == "radtest_over") {
            if (dev == 0) return true;
            if (why) *why = "mock: radtest_over built only for device 0";
            return false;
        }
        if (p.name == "radtest_base") {
            if (dev == 2) return true;
            if (why) *why = "mock: radtest_base built only for device 2";
            return false;
        }
        return true;
    });

    auto r_dev0 = base.share();
    auto r_dev2 = base.share();
    r_dev0->set_code_device(0);
    r_dev2->set_code_device(2);

    CHECK_EQ(base.code_device(), -1);
    CHECK_EQ(r_dev0->code_device(), 0);
    CHECK_EQ(r_dev2->code_device(), 2);

    Geometry norm_g;
    norm_g.set_i("M", 4);
    norm_g.set_i("n", 4096);
    norm_g.set_s("dtype", "bf16");

    Geometry gemm_g;
    gemm_g.set_i("M", 8);
    gemm_g.set_i("N", 4096);
    gemm_g.set_i("K", 4096);
    gemm_g.set_s("dtype", "bf16");

    /* Unfiltered parent still sees the full hierarchy. */
    const KernelRow* base_norm = base.select("t_norm", norm_g, RAD_DOMAIN_DEVICE);
    REQUIRE(base_norm != nullptr);
    CHECK_EQ(std::string(base_norm->info->name), "t_over_norm");

    /* Device 0 selects radtest_over for t_norm, has no device row for t_gemm, and keeps host rows. */
    const KernelRow* d0_norm = r_dev0->select("t_norm", norm_g, RAD_DOMAIN_DEVICE);
    REQUIRE(d0_norm != nullptr);
    CHECK_EQ(std::string(d0_norm->info->name), "t_over_norm");
    CHECK(r_dev0->select("t_gemm", gemm_g, RAD_DOMAIN_DEVICE) == nullptr);
    CHECK(r_dev0->select_in("radtest_base", "t_norm", norm_g, RAD_DOMAIN_DEVICE) == nullptr);

    const KernelRow* d0_gemm_host = r_dev0->select("t_gemm", gemm_g, RAD_DOMAIN_HOST);
    REQUIRE(d0_gemm_host != nullptr);
    CHECK_EQ(std::string(d0_gemm_host->info->name), "t_gemm_host");
    CHECK(r_dev0->row_runs_on_device(*d0_norm));
    CHECK(r_dev0->row_runs_on_device(*d0_gemm_host));

    /* Device 2 skips radtest_over (despite order 0) and selects radtest_base on device. */
    const KernelRow* d2_norm = r_dev2->select("t_norm", norm_g, RAD_DOMAIN_DEVICE);
    REQUIRE(d2_norm != nullptr);
    CHECK_EQ(std::string(d2_norm->info->name), "t_norm_specialised");
    const KernelRow* d2_gemm = r_dev2->select("t_gemm", gemm_g, RAD_DOMAIN_DEVICE);
    REQUIRE(d2_gemm != nullptr);
    CHECK_EQ(std::string(d2_gemm->info->name), "t_gemm_m16");
    CHECK(!r_dev2->row_runs_on_device(*d0_norm));
    CHECK(r_dev2->row_runs_on_device(*d2_norm));
    CHECK(!r_dev0->row_runs_on_device(*d2_norm));

    /* Bucket tables follow each registry's own code_device_. */
    Geometry gemm_base;
    gemm_base.set_i("N", 4096);
    gemm_base.set_i("K", 4096);
    gemm_base.set_s("dtype", "bf16");
    const auto d0_bands = r_dev0->build_bands("t_gemm", "M", 1, 256, gemm_base);
    REQUIRE(!d0_bands.empty());
    CHECK(!d0_bands[0].dom[RAD_DOMAIN_DEVICE]);
    CHECK(static_cast<bool>(d0_bands[0].dom[RAD_DOMAIN_HOST]));

    const auto d2_bands = r_dev2->build_bands("t_gemm", "M", 1, 256, gemm_base);
    REQUIRE_EQ(d2_bands.size(), 3u);
    CHECK_EQ(std::string(d2_bands[0].dom[RAD_DOMAIN_DEVICE].row->info->name), "t_gemm_m16");
    CHECK_EQ(std::string(d2_bands[1].dom[RAD_DOMAIN_DEVICE].row->info->name), "t_gemm_m64");
    CHECK_EQ(std::string(d2_bands[2].dom[RAD_DOMAIN_DEVICE].row->info->name), "t_gemm_any");

    /* Closing one engine's shared Registry leaves the peer engine's Registry intact. */
    r_dev0->close();
    const KernelRow* d2_after = r_dev2->select("t_norm", norm_g, RAD_DOMAIN_DEVICE);
    REQUIRE(d2_after != nullptr);
    CHECK_EQ(std::string(d2_after->info->name), "t_norm_specialised");
}


/* Heterogeneous engines sharing one loaded plugin set must never share or leak TuneCache rows
 * across devices: binding a shared Registry to a card clears inherited rows from device 0, and
 * each card loads its own machine-key cache independently (e.g. RDNA3.5 vs RDNA3 under libhalo). */
TEST(shared_registries_isolate_tune_cache_per_device) {
    const std::string base_dir = home() + "/testkernels";
    const std::string extra_dir = base_dir + "/extra";
    struct stat st {};
    if (stat((base_dir + "/radtest_base.so").c_str(), &st) != 0 ||
        stat((extra_dir + "/radtest_extra.so").c_str(), &st) != 0)
        return;

    Registry base;
    CHECK_EQ(base.load_dirs({ base_dir, extra_dir }, { "radtest_base", "radtest_extra" }), RAD_OK);

    Geometry wide;
    wide.set_i("M", 64);
    wide.set_i("N", 2048);
    wide.set_i("K", 4096);
    const std::string gkey = base.resolve("t_tune", wide, RAD_DOMAIN_DEVICE).geom_key;
    REQUIRE(!gkey.empty());

    std::string tmpl = radtest::tmpdir() + "/radtest_het_tune_XXXXXX";
    char* tmp_root = mkdtemp(tmpl.data());
    REQUIRE(tmp_root != nullptr);
    const std::string tmp_home(tmp_root);

    auto write_cache = [&](const std::string& machine, const std::string& choice,
                           const std::string& ts) {
        TuneCache tc;
        tc.set_machine(machine);
        TuneRow r;
        r.kernel = "t_tune_picky";
        r.plugin = "radtest_extra";
        r.choice = choice;
        r.geom = gkey;
        r.us = 10.0;
        r.measured = ts;
        tc.put(r);
        REQUIRE_EQ(tc.save(tmp_home), RAD_OK);
    };
    const std::string k_card0 = "gfx1201-x1-Card0";
    const std::string k_card1 = "gfx1100-x1-Card1";
    const std::string k_card2 = "gfx1151-x1-Card2";
    write_cache(k_card0, "bn=128", "2026-12-02T01:00:00Z");
    write_cache(k_card1, "bn=64",  "2026-12-02T02:00:00Z");
    /* k_card2 intentionally has no cache file on disk. */

    /* Load card 0's cache onto the root registry (simulating rad_tools_load). */
    CHECK_EQ(base.load_tune(tmp_home, k_card0), 1);

    auto r0 = base.share();
    auto r1 = base.share();
    auto r2 = base.share();
    r0->set_code_device(0);
    r1->set_code_device(1);
    r2->set_code_device(2);

    /* Binding to a specific device immediately isolates from the root cache until loaded. */
    CHECK(r1->tune().empty());
    CHECK(r2->tune().empty());

    CHECK_EQ(r0->load_tune(tmp_home, k_card0), 1);
    CHECK_EQ(r1->load_tune(tmp_home, k_card1), 1);
    CHECK_EQ(r2->load_tune(tmp_home, k_card2), 0);

    auto resolve_bn = [&](Registry& reg, std::string* src) -> long long {
        const Resolved res = reg.resolve("t_tune", wide, RAD_DOMAIN_DEVICE);
        CHECK(res.row != nullptr);
        if (!res.row) return -1ll;
        if (src) *src = res.tune_source;
        long long bn = 0;
        CHECK(res.geom.get_i("bn", &bn));
        return bn;
    };
    std::string s_base, s0, s1, s2;
    CHECK_EQ(resolve_bn(base, &s_base), 128ll);
    CHECK_EQ(resolve_bn(*r0, &s0), 128ll);
    CHECK_EQ(s0, std::string("tuned 2026-12-02T01:00:00Z"));
    CHECK_EQ(resolve_bn(*r1, &s1), 64ll);
    CHECK_EQ(s1, std::string("tuned 2026-12-02T02:00:00Z"));
    CHECK_EQ(resolve_bn(*r2, &s2), 64ll);
    CHECK_EQ(s2, std::string("axis defaults")); /* never inherits card 0's bn=128 */

    /* Cleanup temp directory. */
    std::remove((tmp_home + "/" + TuneCache::rel_path(k_card0)).c_str());
    std::remove((tmp_home + "/" + TuneCache::rel_path(k_card1)).c_str());
    rmdir((tmp_home + "/tune").c_str());
    rmdir(tmp_home.c_str());
}

TEST(handoff_mixed_quant_fleet_config_parses) {
    fleet::FleetConfig fc;
    REQUIRE_EQ(yload(
        "models:\n"
        "  pre:\n"
        "    model: /tmp/pre-iq8r.rad\n"
        "    handoff-pool-mib: 4096\n"
        "  dec:\n"
        "    model: /tmp/dec-s4.rad\n"
        "    prefill-model: pre\n"
        "    handoff-mixed-quant: true\n",
        &fc), RAD_OK);
    REQUIRE_EQ(fc.models.size(), (size_t)2);
    CHECK(!fc.models[0].cfg.handoff_mixed_quant);
    CHECK(fc.models[1].cfg.handoff_mixed_quant);
}

TEST(dp_prefill_virtual_pool_fleet_config_parses_and_rejects_self) {
    fleet::FleetConfig fc;
    REQUIRE_EQ(yload(
        "models:\n"
        "  pre0:\n"
        "    model: /tmp/pre.rad\n"
        "    handoff-pool-mib: 4096\n"
        "  pre1:\n"
        "    model: /tmp/pre.rad\n"
        "    handoff-pool-mib: 4096\n"
        "  pre-pool:\n"
        "    pool: [pre0, pre1]\n"
        "  dec:\n"
        "    model: /tmp/dec.rad\n"
        "    prefill-model: pre-pool\n",
        &fc), RAD_OK);
    REQUIRE_EQ(fc.virtuals.size(), (size_t)1);
    REQUIRE_EQ(fc.models.size(), (size_t)3);
    CHECK_EQ(fc.models[2].cfg.prefill_model, std::string("pre-pool"));

    /* A virtual pool containing the decode model itself must be rejected. */
    CHECK(refused(
        "models:\n"
        "  pre0:\n"
        "    model: /tmp/pre.rad\n"
        "    handoff-pool-mib: 4096\n"
        "  bad-pool:\n"
        "    pool: [pre0, dec]\n"
        "  dec:\n"
        "    model: /tmp/dec.rad\n"
        "    prefill-model: bad-pool\n"));
}

TEST(yaml_alias_bomb_deep_nesting_and_nonfinite_numbers_are_refused) {
    /* Exponential alias chain inside anchored blocks must be refused before expansion. */
    CHECK(refused(
        "x-a: &a [1, 1, 1, 1]\n"
        "x-b: &b [*a, *a, *a, *a]\n"
        "models:\n"
        "  m: {model: /m/a.rad}\n"));

    /* Deeply nested metadata mapping (> 64 levels) must be refused cleanly without stack overflow. */
    std::string deep = "models:\n  m:\n    model: /m/a.rad\n    metadata: ";
    for (int i = 0; i < 80; ++i) deep += "{a: ";
    deep += "1";
    for (int i = 0; i < 80; ++i) deep += "}";
    deep += "\n";
    CHECK(refused(deep));

    /* Non-finite numeric values like inf / nan must be rejected by Reader::number(). */
    CHECK(refused("models:\n  m:\n    model: /m/a.rad\n    flex: {kv: {weight: inf}}\n"));
    CHECK(refused("models:\n  m:\n    model: /m/a.rad\n    flex: {kv: {weight: nan}}\n"));

    /* flex.experts min-mib > max-mib must be refused even when max-mib is 0. */
    CHECK(refused("models:\n  m:\n    model: /m/a.rad\n    flex: {experts: {min-mib: 4096, max-mib: 0}}\n"));

    /* Memory budget flags must reject values that would overflow int64_t bytes when shifted. */
    CHECK(refused("models:\n  m:\n    model: /m/a.rad\n    gpu-memory-mib: 17592186044416\n"));
    CHECK(refused("models:\n  m:\n    model: /m/a.rad\n    host-headroom-mib: 17592186044416\n"));

    /* Unquoted YAML integers above LLONG_MAX fall back to double (not string) after strtoll ERANGE. */
    rad::fleet::FleetConfig fc_big;
    CHECK_EQ(yload("models:\n  m:\n    model: /m/a.rad\n    metadata: {big: 10000000000000000000}\n", &fc_big), RAD_OK);
    REQUIRE_EQ(fc_big.models.size(), (size_t)1);
    const rad::Json meta = rad::Json::parse(fc_big.models[0].metadata);
    CHECK(meta.at("big").is_number_float());
}

TEST(plan_room_respects_forced_protections_and_skips_zero_yield) {
    using fleet::CardRoom;
    using fleet::Resident;
    const int64_t G = (int64_t)1 << 30;
    fleet::RoomPlan p;
    std::string why;

    /* A forced exclusive partner that is pinned, kept, or higher priority must not be evicted. */
    std::vector<CardRoom> cards = { { 0, 30 * G } };
    std::vector<Resident> res = { { 1, { 0 }, 10 * G, 0, true, false, false, 10, 5 } };
    CHECK(!fleet::plan_room(cards, res, 1, 10 * G, 0, { 1 }, {}, nullptr, &p, &why));
    res[0].pin = false;
    res[0].keep = true;
    CHECK(!fleet::plan_room(cards, res, 1, 10 * G, 0, { 1 }, {}, nullptr, &p, &why));
    res[0].keep = false;
    res[0].priority = 10;
    CHECK(!fleet::plan_room(cards, res, 1, 10 * G, 0, { 1 }, {}, nullptr, &p, &why));
    res[0].priority = 0;
    CHECK(fleet::plan_room(cards, res, 1, 10 * G, 0, { 1 }, {}, nullptr, &p, &why));
    CHECK(p.victims == std::vector<size_t>({ 1 }));

    /* A resident that yields 0 bytes on every card in the candidate set must not be evicted. */
    cards = { { 0, 0 } };
    res = { { 0, { 0 }, 0, -5, false, false, false, 100, 1 },
            { 1, { 0 }, 10 * G, 0, false, false, false, 10, 5 } };
    CHECK(fleet::plan_room(cards, res, 1, 8 * G, 0, {}, {}, nullptr, &p, &why));
    CHECK(p.victims == std::vector<size_t>({ 1 }));
}

TEST(duration_cap_yaml_fanout_guard_misplaced_queue_reserve_and_yaml12_types) {
    /* Durations exceeding the 100-year cap are rejected so ns conversion cannot overflow. */
    CHECK(refused("scheduler: {load-timeout: 999999999999h}\nmodels:\n  a: {model: /m/a.rad}\n"));
    CHECK(refused("models:\n  a: {model: /m/a.rad, ttl: 999999999999h}\n"));

    /* Single-level alias fanout exceeding the 65536 node cap is refused before tree.resolve(). */
    std::string fanout = "x-big: &big [";
    for (int i = 0; i < 1000; ++i) {
        if (i) fanout += ",";
        fanout += "1";
    }
    fanout += "]\nx-ref: [";
    for (int i = 0; i < 80; ++i) {
        if (i) fanout += ",";
        fanout += "*big";
    }
    fanout += "]\nmodels:\n  a: {model: /m/a.rad}\n";
    CHECK(refused(fanout));

    /* Misplaced queue-reserve under models: identifies memory: as its section. */
    {
        bool bad = false;
        const std::string log = stderr_of([&] {
            bad = refused("models:\n  a: {model: /m/a.rad, queue-reserve: 2}\n");
        });
        CHECK(bad);
        CHECK(has(log, "memory:"));
    }

    /* YAML 1.2 bool/null spellings and hex strings in metadata. */
    fleet::FleetConfig fc;
    REQUIRE_EQ(yload(
        "models:\n"
        "  a:\n"
        "    model: /m/a.rad\n"
        "    metadata:\n"
        "      b_true: True\n"
        "      b_false: FALSE\n"
        "      n_upper: NULL\n"
        "      n_tilde: ~\n"
        "      hex_str: 0x10\n", &fc), RAD_OK);
    REQUIRE_EQ(fc.models.size(), (size_t)1);
    const Json meta = Json::parse(fc.models[0].metadata);
    CHECK(meta.at("b_true").is_boolean() && meta.at("b_true").get<bool>());
    CHECK(meta.at("b_false").is_boolean() && !meta.at("b_false").get<bool>());
    CHECK(meta.at("n_upper").is_null());
    CHECK(meta.at("n_tilde").is_null());
    CHECK(meta.at("hex_str").is_string() && meta.at("hex_str").get<std::string>() == "0x10");

    /* Anchor-on-alias node (`&x1 *x0`) must be rejected before tree.resolve() expansion. */
    CHECK(refused("x0: &x0 [1, 2, 3, 4]\nx1: &x1 *x0\nx2: [*x1, *x1]\nmodels:\n  a: {model: /m/a.rad}\n"));

    /* Large flat metadata map exercises the hashed to_json() path (>48 keys) with duplicate key
     * preservation. */
    std::string wide = "models:\n  a:\n    model: /m/a.rad\n    metadata:\n";
    for (int i = 0; i < 200; ++i)
        wide += "      k" + std::to_string(i) + ": " + std::to_string(i) + "\n";
    fleet::FleetConfig fc_wide;
    REQUIRE_EQ(yload(wide, &fc_wide), RAD_OK);
    const Json wmeta = Json::parse(fc_wide.models[0].metadata);
    CHECK_EQ(wmeta.size(), (size_t)200);
    CHECK_EQ(wmeta.at("k0").get<int>(), 0);
    CHECK_EQ(wmeta.at("k199").get<int>(), 199);
}

/* Portable model references: the shared table tests/portable_model_refs.tsv is read by both
 * this test and win/tests/model_files_test.py (contract in win/SERVER.md). Direct native
 * configuration expands a valid reference against hf_default_download_dir() alone -- no
 * settings, aliases or fallback roots. The Windows manager resolves the syntax over its
 * stores before launch. */
// Windows prefers BRILLIANCE_HF_CACHE. Other hosts use the XDG location.
#if defined(_WIN32)
static const char* portable_root = "/hf/store/";
#else
static const char* portable_root = "/hf/store/radiance/hf/";
#endif

static std::string portable_unescape(std::string s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            if (s[i + 1] == 't') { out.push_back('\t'); ++i; continue; }
            if (s[i + 1] == 's') { out.push_back(' '); ++i; continue; }
        }
        out.push_back(s[i]);
    }
    return out;
}

TEST(portable_model_reference_shares_the_python_component_rules) {
    const radtest::ScopedEnv cache("BRILLIANCE_HF_CACHE", "/hf/store");
    const radtest::ScopedEnv xdg("XDG_CACHE_HOME", "/hf/store");
    std::ifstream in(RAD_CHAT_FIXTURES "/../../portable_model_refs.tsv", std::ios::binary);
    REQUIRE(in.is_open());
    int valid = 0, invalid = 0;
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const size_t tab = line.find('\t');
        REQUIRE(tab != std::string::npos);
        const std::string expected = line.substr(0, tab);
        const std::string relative = portable_unescape(line.substr(tab + 1));
        const std::string ref = "brl://hf/" + relative;
        fleet::FleetConfig fc;
        if (expected == "valid") {
            ++valid;
            REQUIRE_EQ(yload("models:\n  a: {model: '" + ref + "'}\n", &fc), RAD_OK);
            CHECK_EQ(fc.models[0].cfg.model, portable_root + relative);
        } else {
            REQUIRE_EQ(expected, "invalid");
            ++invalid;
            CHECK_EQ(yload("models:\n  a: {model: '" + ref + "'}\n", &fc), RAD_E_INVAL);
        }
    }
    CHECK(valid >= 4);
    CHECK(invalid >= 20);
    /* Exercise control-character rejection without YAML scalar rules in the way. */
    {
        const radtest::ScopedEnv path("BRILLIANCE_MODEL_PATH", "brl://hf/org/m\tr.rad");
        fleet::FleetConfig fc;
        CHECK_EQ(yload("models:\n  a: {model: /m/a.rad}\n", &fc), RAD_E_INVAL);
    }
}

TEST(portable_model_reference_expands_every_model_path_field) {
    const radtest::ScopedEnv cache("BRILLIANCE_HF_CACHE", "/hf/store");
    const radtest::ScopedEnv xdg("XDG_CACHE_HOME", "/hf/store");
    const std::string store = portable_root;
    const std::string yaml =
        "models:\n  alpha:\n"
        "    model: brl://hf/org/model/m.rad\n"
        "    draft-model: brl://hf/org/draft/d.rad\n"
        "    weight-sidecar: brl://hf/org/side/s.rad\n"
        "    override-chat-template: brl://hf/org/chat/t.jinja\n"
        "    plugin-options:\n      qwen4exp_fp8:\n"
        "        looper-adapter: brl://hf/org/adapt/a.safetensors\n"
        "  beta:\n    model: brl://hf/org/beta/rev-2/b.rad\n";
    fleet::FleetConfig fc;
    REQUIRE_EQ(yload(yaml, &fc), RAD_OK);
    REQUIRE_EQ(fc.models.size(), (size_t)2);
    CHECK_EQ(fc.models[0].cfg.model, store + "org/model/m.rad");
    CHECK_EQ(fc.models[0].cfg.draft_model, store + "org/draft/d.rad");
    CHECK_EQ(fc.models[0].cfg.weight_sidecar, store + "org/side/s.rad");
    CHECK_EQ(fc.models[0].cfg.override_chat_template, store + "org/chat/t.jinja");
    CHECK_EQ(fc.models[0].cfg.plugin_options.at("qwen4exp_fp8").at("looper-adapter").value,
             store + "org/adapt/a.safetensors");
    CHECK_EQ(fc.models[1].cfg.model, store + "org/beta/rev-2/b.rad");

    /* A concrete per-model override from the manager wins over the profile's portable entry,
     * and BRILLIANCE_HF_CACHE still pins the one root used for other portable references. */
    {
        const radtest::ScopedEnv name("BRILLIANCE_MODEL_NAME", "beta");
        const radtest::ScopedEnv path("BRILLIANCE_MODEL_PATH", "/other/store/org/beta/other.rad");
        fleet::FleetConfig overridden;
        REQUIRE_EQ(yload(yaml, &overridden), RAD_OK);
        REQUIRE_EQ(overridden.models.size(), (size_t)2);
        CHECK_EQ(overridden.models[0].cfg.model, store + "org/model/m.rad");
        CHECK_EQ(overridden.models[1].cfg.model, "/other/store/org/beta/other.rad");
    }
}

RAD_TEST_MAIN()
