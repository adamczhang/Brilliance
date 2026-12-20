/* ppc_supervise_test.cpp -- PPC-1's supervisor (core/ppc/supervise.h), stage ppc4-procs.
 *
 * The pure pieces (argument quoting, the children's command line, the probe's line, mapping cards
 * back through HIP_VISIBLE_DEVICES, the advisor's verdict and report), then the supervisor's watch
 * over stand-in rank processes: this binary started again as a rank that opens the job's control
 * section and behaves as told (the first Brilliance's ppc_lifecycle_test pattern). Covered: a clean
 * stop (the leader drains and sends STOP; every rank leaves 0), a follower that fails (the job's
 * abort, every rank leaves), a leader that fails, and a rank that does not leave within its grace,
 * which is REPORTED and left running, never ended. CPU only; no device. */
#include "rad_test.h"
#include "ppc/ctl.h"
#include "ppc/supervise.h"
#include "ppc/life.h"
#include "rad_types.h"
#include "rad_core.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include "os/host_budget.h"
#include "util/json.h"
#endif

using namespace rad;
using namespace rad::ppc;

TEST(ppc_probe_bdfs) {
    using namespace rad::ppc;
    const std::string head = "ppc-probe total=3 cards=0,2";
    const std::string legacy = head + " buses=32,10";
    const std::string prefix = legacy + " bdfs=";
    const std::string ids = "0000:20:1f.7,0000:0a:03.2";
    const std::string good = prefix + ids;
    Probe p;
    CHECK(parse_staged_probe("startup\r\n" + good + "\r\n", &p) == RAD_OK);
    CHECK(p.total == 3 && p.budget == -1);
    CHECK((p.cards == std::vector<int>{0, 2}));
    CHECK((p.buses == std::vector<int>{32, 10}));
    CHECK((p.bdfs == std::vector<std::string>{"0000:20:1f.7", "0000:0a:03.2"}));
    std::string why;
    CHECK((physical_cards(p.cards, p.total, "5,4,1", &why) == std::vector<int>{5, 1}));
    CHECK(parse_probe(head + " budget=123 buses=32,10", &p) == RAD_OK);
    CHECK(p.budget == 123 && p.buses.size() == 2 && p.bdfs.empty());
    CHECK(parse_probe(head, &p) == RAD_OK && p.buses.empty() && p.bdfs.empty());
    CHECK(parse_probe(prefix + "0000:20:1f.7", &p) == RAD_OK && p.bdfs.empty());
    const std::string other = prefix + "0001:20:1f.7,0000:0a:03.2";
    CHECK(parse_probe(other, &p) == RAD_OK && p.bdfs.size() == 2 && p.bdfs[0] == "0001:20:1f.7");
    CHECK(parse_staged_probe("ppc-probe total=256 cards=255,0 buses=255,0 "
                             "bdfs=0000:ff:1f.7,0000:00:00.0", &p) == RAD_OK);
    const auto reject = [&](const std::string& line) {
        CHECK(parse_staged_probe(good, &p) == RAD_OK);
        CHECK(parse_staged_probe(line, &p) == RAD_E_DEVICE);
        CHECK(p.total == 0 && p.budget == -1 && p.cards.empty() && p.buses.empty() && p.bdfs.empty());
    };
    reject(legacy);
    reject(head + " bdfs=" + ids);
    reject(prefix);
    reject(prefix + "0000:20:1f.7");
    reject(prefix + ",0000:0a:03.2");
    reject(good + ",");
    reject(good + ",0000:03:00.0");
    reject(good + " bdfs=" + ids);
    reject(good + "\n" + good);
    reject(good + std::string("\0x", 2));
    reject(other);
    reject(prefix + "0000:0a:03.2,0000:20:1f.7");
    reject(head + " buses=32,32 bdfs=0000:20:1f.7,0000:20:1f.7");
    reject(head + " buses=32,32 bdfs=0000:20:1f.7,0000:20:00.0");
    reject("ppc-probe total=3 cards=0,0 buses=32,10 bdfs=" + ids);
    reject("ppc-probe total=2 cards=0,2 buses=32,10 bdfs=" + ids);
    reject("ppc-probe total=3 cards=0,2, buses=32,10 bdfs=" + ids);
    reject(head + " buses=32,10 buses=32,10 bdfs=" + ids);
    for (const char* bad : {"0000:0A:03.2", "0000:0a:20.0", "0000:0a:03.8",
                            "0000:0a:03", "0000:0a:03.2!", "0000:0a:3.2",
                            "0000:0a:03.02", "0000:0a:0g.2", "0000:0a:03/2"})
        reject(prefix + "0000:20:1f.7," + bad);
}

/* ppc6: the abort grace sits between libr4d's W1 bounded wait (30 s) and a rank's own exit bound
 * (45 s by default), so a W1 timeout is not "ranks did not leave" and the supervisor acts first. */
TEST(abort_grace_lies_between_the_w1_bound_and_the_rank_bound) {
    const Policy p;
    CHECK(p.abort_grace_ms > 30000u);
    CHECK(p.abort_grace_ms < exit_grace_ms_from_env());
    CHECK(p.stop_grace_ms >= p.abort_grace_ms);
}

TEST(arguments_are_quoted_for_create_process) {
    CHECK_EQ(quote_arg("plain"), std::string("plain"));
    CHECK_EQ(quote_arg("with space"), std::string("\"with space\""));
    CHECK_EQ(quote_arg("D:\\Serve\\Brilliance 2\\x.yaml"), std::string("\"D:\\Serve\\Brilliance 2\\x.yaml\""));
    CHECK_EQ(quote_arg("a\"b"), std::string("\"a\\\"b\""));
    CHECK_EQ(quote_arg("ends\\ "), std::string("\"ends\\ \""));
    CHECK_EQ(quote_arg(""), std::string("\"\""));
}

TEST(a_childs_command_line_is_the_supervisors_plus_its_rank) {
    char a0[] = "radiance.exe", a1[] = "--config", a2[] = "D:\\p f\\x.yaml", a3[] = "--ppc-rank", a4[] = "9";
    char* argv[] = { a0, a1, a2, a3, a4 };
    CHECK_EQ(child_cmdline("C:\\b\\radiance.exe", 5, argv, 2),
             std::string("C:\\b\\radiance.exe --config \"D:\\p f\\x.yaml\" --ppc-rank 2"));
    CHECK_EQ(rank_log_path("D:\\logs\\srv", 3), std::string("D:\\logs\\srv.rank3.log"));
}

/* ppcdraft-041: the model's own drafter is admitted (num-speculative-tokens); prompt lookup alone
 * and draft coupling are still refused, each naming its setting. */
TEST(the_supervisor_admits_a_drafter_and_refuses_coupling_and_prompt_lookup_alone) {
    Config base;
    base.tp = 4;
    const size_t n0 = config_refusals(base).size();
    auto has = [](const std::vector<std::string>& v, const char* w) {
        for (const std::string& s : v)
            if (s.find(w) != std::string::npos) return true;
        return false;
    };
    Config d = base;
    d.n_spec = 7;
    const std::vector<std::string> rd = config_refusals(d);
    CHECK_EQ(rd.size(), n0);
    CHECK(!has(rd, "drafter"));
    Config g = d;
    g.spec_ngram = 3;
    const std::vector<std::string> rg = config_refusals(g);
    CHECK_EQ(rg.size(), n0 + 1);
    CHECK(has(rg, "--spec-ngram"));
    Config c = d;
    c.draft_coupling = true;
    const std::vector<std::string> rc = config_refusals(c);
    CHECK_EQ(rc.size(), n0 + 1);
    CHECK(has(rc, "--draft-coupling"));
    Config t = d;
    t.draft_verify_traversal = true;
    CHECK(has(config_refusals(t), "--draft-coupling"));
}

TEST(the_probe_line_is_read) {
    Probe p;
    REQUIRE_OK(parse_probe("noise\nppc-probe total=5 cards=1,2,3,4 buses=6,3,9,32\n", &p));
    CHECK_EQ(p.total, 5);
    CHECK(p.cards == std::vector<int>({ 1, 2, 3, 4 }));
    CHECK(p.buses == std::vector<int>({ 6, 3, 9, 32 }));
    REQUIRE_OK(parse_probe("ppc-probe total=2 cards=0,1\n", &p));
    CHECK(p.buses.empty());
    CHECK_EQ(parse_probe("ppc-probe total=2 cards=-\n", &p), (int)RAD_E_DEVICE);
    CHECK_EQ(parse_probe("nothing here", &p), (int)RAD_E_DEVICE);
    CHECK_EQ(parse_probe("ppc-probe total=2 cards=0,x\n", &p), (int)RAD_E_DEVICE);
    /* A bus list of another length is dropped, not misapplied. */
    REQUIRE_OK(parse_probe("ppc-probe total=3 cards=1,2 buses=3\n", &p));
    CHECK(p.buses.empty());
}

TEST(cards_map_back_through_hip_visible_devices) {
    std::string why;
    CHECK(physical_cards({ 0, 1 }, 5, "2,4", &why) == std::vector<int>({ 2, 4 }));
    CHECK(physical_cards({ 1, 3 }, 5, nullptr, &why) == std::vector<int>({ 1, 3 }));
    CHECK(physical_cards({ 2 }, 5, "2,4", &why).empty());
    CHECK(has(why, "not in HIP_VISIBLE_DEVICES"));
    CHECK(physical_cards({ 0 }, 5, "a,b", &why).empty());
}

TEST(the_advisor_recommends_by_card_count) {
    const int64_t G = kGiB;
    MachineInfo m;
    m.ram_total = 125 * G;
    m.ram_avail = 110 * G;
    for (int k = 0; k < 4; ++k) {
        CardInfo c;
        c.name = "R9700";
        c.vram = 32 * G;
        c.shared = 99 * G + G * 7 / 10;   /* the test machine's 99.7 GiB */
        c.bus = k == 0 ? 3 : k == 1 ? 6 : k == 2 ? 9 : 32;
        m.cards.push_back(c);
    }
    CardInfo ig;
    ig.name = "iGPU";
    ig.vram = G / 2;
    ig.integrated = true;
    ig.shared = 50 * G;
    m.cards.push_back(ig);
    const Advice a = advise(m, kDefaultFloor, 100 * G);
    CHECK_EQ(a.n, 4);
    CHECK_EQ(a.budget, 99 * G + G * 7 / 10);
    REQUIRE_EQ(a.one_process_cap.size(), (size_t)4);
    CHECK_EQ(a.one_process_cap[0], one_process_cap(a.budget, 1));
    CHECK_EQ(a.one_process_cap[3], one_process_cap(a.budget, 4));
    CHECK_EQ(a.ppc_room, 125 * G - kWindowsReserve - kDefaultFloor);
    CHECK(has(a.verdict, "4 cards: one process if the profile pins up to 22.92 GiB, else process-per-card (up to 100.00 GiB"));
    CHECK(has(a.verdict, "2 cards:"));
    const std::string t = machine_report_text(m, a);
    CHECK(has(t, "R9700, bus 32"));
    CHECK(has(t, "(integrated)"));
    CHECK(has(t, "4 cards 22.92 GiB"));
    CHECK(has(t, "recommendation:"));
#if defined(_WIN32)
    hb::Snapshot sample;
    sample.shared_budget = hb::Bytes::known(a.budget);
    const std::string j = machine_report_json(m, a, &sample);
#else
    const std::string j = machine_report_json(m, a);
#endif
    CHECK(has(j, "\"one_process_cap\":["));
    CHECK(has(j, "\"integrated\":true"));

    MachineInfo one = m;
    one.cards.resize(1);
    CHECK(has(advise(one, kDefaultFloor, -1).verdict, "one card: one process"));
    MachineInfo none;
    none.ram_total = 64 * G;
    CHECK(has(advise(none, kDefaultFloor, -1).verdict, "no discrete card"));
}

/* BRT W2: the report's versioned facts are additive. The legacy fields keep their order and values, the
 * text report (serve.ps1 and setup.ps1 print it) is unchanged, and unknowns are null with a reason. */
TEST(machine_report_schema_is_additive_and_unknowns_stay_unknown) {
    CHECK_EQ(utc_text(0), std::string("1970-01-01T00:00:00.000Z"));
    CHECK_EQ(utc_text(951782400000), std::string("2000-02-29T00:00:00.000Z"));
    CHECK_EQ(utc_text(1797212345123), std::string("2026-12-14T01:39:05.123Z"));
    CHECK(utc_text(-1).empty());

    const int64_t G = (int64_t)1 << 30;
    MachineInfo m;
    m.ram_total = 125 * G;
    m.ram_avail = 100 * G;
    CardInfo known;
    known.name = "R9700";
    known.vram = 32 * G;
    known.shared = 60 * G;
    known.bus = 3;
    known.vendor = 0x1002;
    known.device = 0x7551;
    CardInfo lost = known;
    lost.bus = -1;
    lost.shared_from_formula = true;
    m.cards = {known, lost};
    const Advice a = advise(m, kDefaultFloor, -1);
    const std::string legacy_text = machine_report_text(m, a);
    CHECK(!has(legacy_text, "schema"));
    CHECK(!has(legacy_text, "pci-bus"));

    const std::string j = machine_report_json(m, a, nullptr, 1797212345123);
    /* Legacy prefix and fields first, byte for byte as before. */
    CHECK(has(j, "{\"ram_total\":" + std::to_string(125 * G) + ",\"ram_avail\":" + std::to_string(100 * G) +
                     ",\"floor\":"));
    CHECK(has(j, "\"bus\":3,\"vram\":" + std::to_string(32 * G)));
    CHECK(has(j, "\"bus\":-1,"));
    CHECK(has(j, "\"recommendation\":"));
    CHECK(j.find("\"schema\":") > j.find("\"recommendation\":"));
    /* The additions. */
    CHECK(has(j, "\"schema\":{\"name\":\"brilliance.machine-report\",\"major\":1,\"minor\":2}"));
    CHECK(has(j, "\"captured_utc\":\"2026-12-14T01:39:05.123Z\""));
    CHECK(has(j, "\"units\":{\"memory\":\"bytes\""));
    CHECK(has(j, "\"id\":\"pci-bus:3\",\"pci\":{\"vendor\":4098,\"device\":30033,\"domain\":null,\"bus\":3,"
                 "\"slot\":null,\"function\":null,\"source\":\"d3dkmt-adapter-address\"}"));
    CHECK(has(j, "\"index\":1,\"id\":null,"));
    CHECK(has(j, "{\"field\":\"card_facts[1].pci.bus\",\"reason\":\"adapter-address-unavailable\"}"));
    CHECK(has(j, "\"source\":\"wddm-formula\""));
    CHECK(has(j, "\"job_limit\":null,\"job_limit_source\":\"unset\""));
    CHECK(has(j, "\"card_vram_other_processes\""));
    CHECK(!has(j, "luid"));

    /* An unread clock and unread RAM are null with a reason, never 0 or a guess. */
    MachineInfo blind;
    blind.cards = {lost};
    const std::string u = machine_report_json(blind, advise(blind, kDefaultFloor, -1), nullptr, -1);
    CHECK(has(u, "\"captured_utc\":null"));
    CHECK(has(u, "{\"field\":\"captured_utc\",\"reason\":\"clock-unavailable\"}"));
    CHECK(has(u, "\"ram\":{\"total\":null,\"available\":null"));
    CHECK(has(u, "{\"field\":\"limits.ppc_room\",\"reason\":\"ram-total-unknown\"}"));
    CHECK(has(u, "\"ppc_room\":null"));
    /* The legacy field keeps its legacy -1. */
    CHECK(has(u, "{\"ram_total\":-1,\"ram_avail\":-1,"));
#if defined(_WIN32)
    const Json doc = Json::parse(j);
    CHECK(doc["schema"]["major"] == kReportMajor);
    CHECK(doc["card_facts"].size() == size_t{2});
    CHECK(doc["card_facts"][1]["pci"]["bus"].is_null());
    CHECK(doc["limits"]["ppc_room"] == a.ppc_room);
    CHECK(Json::parse(u)["captured_utc"].is_null());
#endif
}

/* BRT W2 machine facts (schema 1.2). Each sample keeps its own time; the PCI device and function come from
 * the adapter address already read; DXGI's local reading is labelled as this process's and kept apart from
 * VRAM and the non-local budget; a bus two adapters report names neither; a missing or partial reading is
 * null with a reason, and a real 0 stays 0. */
TEST(machine_report_facts_keep_samples_scopes_and_partial_readings_apart) {
    const int64_t G = (int64_t)1 << 30;
    MachineInfo m;
    m.ram_total = 125 * G;
    m.ram_avail = 100 * G;
    m.read_from_unix_ms = 1797212345000;
    m.read_to_unix_ms = 1797212345007;
    m.others_from_unix_ms = 1797212345010;
    m.others_to_unix_ms = 1797212345090;
    CardInfo full;
    full.name = "R9700";
    full.vram = 32 * G;
    full.shared = 60 * G;
    full.bus = 3;
    full.pci_slot = 0;
    full.pci_function = 0;
    full.vendor = 0x1002;
    full.device = 0x7551;
    full.local_budget = 30 * G;
    full.local_usage = 0;                 /* a real reading: this process holds nothing on the card */
    full.others_vram = 0;                 /* the counters answered: no other process holds memory there */
    CardInfo partial = full;              /* address read but device and function out of range; no local query */
    partial.bus = 9;
    partial.pci_slot = partial.pci_function = -1;
    partial.local_budget = partial.local_usage = partial.others_vram = -1;
    CardInfo twin_a = full, twin_b = full;   /* two adapters report bus 32 (the domain is not read) */
    twin_a.bus = twin_b.bus = 32;
    twin_b.pci_function = 1;
    twin_b.local_budget = -1;             /* DXGI answered with a zero budget: usage known, budget not */
    twin_a.others_vram = twin_b.others_vram = -1;   /* not asked: their address is not unique */
    CardInfo busy = full;                 /* another process holds 720 MiB on bus 6 */
    busy.bus = 6;
    busy.others_vram = 720 << 20;
    m.cards = {full, partial, twin_a, twin_b, busy};
    const Advice a = advise(m, kDefaultFloor, -1);
    const std::string text = machine_report_text(m, a);
    CHECK(!has(text, "process_local"));
    CHECK(!has(text, "samples"));
#if defined(_WIN32)
    hb::Snapshot sample;
    sample.shared_budget = hb::Bytes::known(a.budget);
    const std::string j = machine_report_json(m, a, &sample, 1797212345123);
    CHECK(has(j, "{\"field\":\"samples.budget\",\"reason\":\"budget-sample-supplied-by-caller\"}"));
#else
    const std::string j = machine_report_json(m, a, nullptr, 1797212345123);
    CHECK(has(j, "{\"field\":\"samples.budget\",\"reason\":\"no-budget-block-on-this-platform\"}"));
#endif
    CHECK(has(j, "\"major\":1,\"minor\":2}"));
    CHECK(has(j, "\"captured_utc\":\"2026-12-14T01:39:05.123Z\""));
    CHECK(has(j, "\"samples\":{\"machine\":{\"from\":\"2026-12-14T01:39:05.000Z\",\"to\":\"2026-12-14T01:39:05.007Z\","
                 "\"source\":\"system-clock\",\"covers\":[\"ram\",\"card_facts\",\"limits\"]},"
                 "\"budget\":{\"from\":null,\"to\":null,\"source\":\"system-clock\",\"covers\":[\"budget\"]},"
                 "\"other_processes\":{\"from\":\"2026-12-14T01:39:05.010Z\",\"to\":\"2026-12-14T01:39:05.090Z\","
                 "\"source\":\"system-clock\",\"covers\":[\"card_facts.other_processes\"]}}"));
    CHECK(!has(j, "samples.machine"));
    /* Legacy rows unchanged, including both cards on bus 32. */
    CHECK(has(j, "\"bus\":32,\"vram\":" + std::to_string(32 * G) + ",\"shared_budget\":" + std::to_string(60 * G)));
    /* A full reading. */
    CHECK(has(j, "{\"index\":0,\"id\":\"pci-bus:3\",\"pci\":{\"vendor\":4098,\"device\":30033,\"domain\":null,"
                 "\"bus\":3,\"slot\":0,\"function\":0,\"source\":\"d3dkmt-adapter-address\"}"));
    CHECK(has(j, "\"process_local\":{\"scope\":\"reporting-process\",\"budget\":" + std::to_string(30 * G) +
                 ",\"usage\":0,\"source\":\"dxgi-local-segment\"}"));
    CHECK(has(j, "\"vram\":{\"bytes\":" + std::to_string(32 * G) + ",\"source\":\"dxgi-dedicated-video-memory\"}"));
    CHECK(has(j, "\"shared_budget\":{\"bytes\":" + std::to_string(60 * G) + ",\"source\":\"dxgi-non-local-budget\"}"));
    CHECK(!has(j, "card_facts[0].id"));
    CHECK(!has(j, "card_facts[0].pci.slot"));
    CHECK(!has(j, "card_facts[0].process_local"));
    CHECK(has(j, "{\"field\":\"card_facts[0].pci.domain\",\"reason\":\"not-in-adapter-address\"}"));
    /* A partial reading: null with a reason, never 0. */
    CHECK(has(j, "{\"index\":1,\"id\":\"pci-bus:9\","));
    CHECK(has(j, "\"bus\":9,\"slot\":null,\"function\":null,"));
    CHECK(has(j, "{\"field\":\"card_facts[1].pci.slot\",\"reason\":\"adapter-address-out-of-range\"}"));
    CHECK(has(j, "{\"field\":\"card_facts[1].pci.function\",\"reason\":\"adapter-address-out-of-range\"}"));
    CHECK(has(j, "\"process_local\":{\"scope\":\"reporting-process\",\"budget\":null,\"usage\":null,"
                 "\"source\":\"unavailable\"}"));
    CHECK(has(j, "{\"field\":\"card_facts[1].process_local.usage\",\"reason\":\"dxgi-local-segment-unavailable\"}"));
    CHECK(has(j, "\"process_local\":{\"scope\":\"reporting-process\",\"budget\":null,\"usage\":0,"
                 "\"source\":\"dxgi-local-segment\"}"));
    CHECK(has(j, "{\"field\":\"card_facts[3].process_local.budget\",\"reason\":\"dxgi-local-segment-unavailable\"}"));
    CHECK(!has(j, "card_facts[3].process_local.usage"));
    /* A duplicate bus names neither card; the bus itself is still reported. */
    CHECK(has(j, "{\"index\":2,\"id\":null,"));
    CHECK(has(j, "{\"index\":3,\"id\":null,"));
    CHECK(has(j, "\"bus\":32,\"slot\":0,\"function\":1,"));
    CHECK(has(j, "{\"field\":\"card_facts[2].id\",\"reason\":\"pci-bus-not-unique\"}"));
    CHECK(has(j, "{\"field\":\"card_facts[3].id\",\"reason\":\"pci-bus-not-unique\"}"));
    CHECK(!has(j, "pci-bus:32"));
    /* Other processes' VRAM: a real 0 stays 0, a reading keeps its bytes, an unasked card is null with a reason;
     * totals only, no process name or pid. */
    CHECK(has(j, "\"other_processes\":{\"bytes\":0,\"source\":\"windows-gpu-process-memory-dedicated\"}"));
    CHECK(has(j, "\"other_processes\":{\"bytes\":" + std::to_string(720 << 20) +
                 ",\"source\":\"windows-gpu-process-memory-dedicated\"}"));
    CHECK(has(j, "\"other_processes\":{\"bytes\":null,\"source\":\"unavailable\"}"));
    CHECK(has(j, "{\"field\":\"card_facts[1].other_processes.bytes\",\"reason\":\"pci-address-unknown\"}"));
    CHECK(has(j, "{\"field\":\"card_facts[2].other_processes.bytes\",\"reason\":\"pci-bus-not-unique\"}"));
    CHECK(!has(j, "card_facts[0].other_processes"));
    CHECK(!has(j, "card_vram_other_processes"));
    CHECK(has(j, "\"not_measured\":[\"card_vram_in_use\",\"card_live_local_budget\","));
    CHECK(!has(j, "\"pid\""));
    CHECK(!has(j, "luid"));

    /* A machine read with no time recorded. */
    MachineInfo untimed = m;
    untimed.read_to_unix_ms = -1;
    untimed.others_from_unix_ms = untimed.others_to_unix_ms = -1;
    for (CardInfo& c : untimed.cards) c.others_vram = -1;
    const std::string u = machine_report_json(untimed, a, nullptr, 1797212345123);
    CHECK(has(u, "\"machine\":{\"from\":\"2026-12-14T01:39:05.000Z\",\"to\":null,"));
    CHECK(has(u, "{\"field\":\"samples.machine\",\"reason\":\"machine-read-time-not-recorded\"}"));
    CHECK(has(u, "{\"field\":\"samples.other_processes\",\"reason\":\"gpu-process-counters-not-read\"}"));
    CHECK(has(u, "{\"field\":\"card_facts[0].other_processes.bytes\","
                 "\"reason\":\"gpu-process-counters-unavailable\"}"));
    CHECK(has(u, "\"not_measured\":[\"card_vram_in_use\",\"card_vram_other_processes\","));
#if defined(_WIN32)
    /* With no sample supplied the report times its own budget probe (DXGI and OS memory only, no HIP). */
    const Json own = Json::parse(u);
    CHECK(own["samples"]["budget"]["from"].is_string());
    CHECK(own["samples"]["budget"]["to"].is_string());
    CHECK(own["budget"].is_object());
    const Json doc = Json::parse(j);
    CHECK(doc["card_facts"].size() == size_t{5});
    CHECK(doc["card_facts"][0]["other_processes"]["bytes"] == int64_t{0});
    CHECK(doc["card_facts"][2]["other_processes"]["bytes"].is_null());
    CHECK(doc["card_facts"][0]["process_local"]["usage"] == int64_t{0});
    CHECK(doc["card_facts"][0]["process_local"]["budget"] == 30 * G);
    CHECK(doc["card_facts"][1]["process_local"]["usage"].is_null());
    CHECK(doc["card_facts"][2]["id"].is_null());
    CHECK(doc["card_facts"][3]["pci"]["bus"] == int64_t{32});
    CHECK(doc["samples"]["budget"]["from"].is_null());
#endif
}

#if defined(_WIN32)

TEST(machine_budget_distinguishes_zero_unknown_and_override) {
    MachineInfo machine;
    machine.cards.resize(4);
    const auto advice = advise(machine, 9 * kGiB, -1);
    hb::Snapshot sample;
    sample.ram_avail = sample.commit_avail = hb::Bytes::known(64 * kGiB);
    sample.job_object = hb::Bytes::unbounded();
    auto report = [&] { return Json::parse(machine_report_json(machine, advice, &sample))["budget"]; };
    const auto missing = report();
    CHECK(missing["shared_budget"].is_null());
    CHECK(missing["caps"][0]["proc_pin_cap"].is_null());
    CHECK(missing["caps"][0]["pin_room"].is_null());
    CHECK(missing["caps"][0]["limiting"] == "unknown-budget");
    sample.visible = 4;
    hb::set_pin_inputs(sample, {8 * kGiB, 16 * kGiB}, "5");
    const auto block = report();
    CHECK(block["floor"] == 6 * kGiB);
    CHECK(block["ppc_floor"] == 9 * kGiB);
    CHECK(block["fleet_reserve"] == 8 * kGiB);
    CHECK(block["staging_reserve"] == kGiB);
    CHECK(block["misc"] == 8 * kGiB);
    CHECK(block["leader_misc"] == kLeaderMisc);
    CHECK(block["follower_misc"] == kFollowerMisc);
    const auto& caps = block["caps"];
    REQUIRE_EQ(caps.size(), size_t{4});
    CHECK(caps[0]["proc_pin_cap"] == 5 * kGiB);
    CHECK(caps[0]["limiting"] == "pin-override");
    CHECK(caps[1]["visible"] == 2);
    CHECK(caps[1]["proc_pin_cap"] == 2 * kGiB);
    CHECK(caps[1]["pin_room"] == kGiB);
    CHECK(caps[3]["proc_pin_cap"] == 0);
    CHECK(caps[3]["pin_room"] == 0);
    CHECK(caps[3]["limiting"] == "proc-cap");
}

namespace {

std::string self_exe() {
    char p[MAX_PATH * 2];
    const DWORD n = GetModuleFileNameA(nullptr, p, (DWORD)sizeof p);
    return std::string(p, n);
}

/* Start the stand-in ranks of `job`; `how[r]` is rank r's behaviour. */
std::vector<void*> start_ranks(const std::string& job, const std::vector<std::string>& how) {
    std::vector<void*> procs;
    for (size_t r = 0; r < how.size(); ++r) {
        std::string cmd = "\"" + self_exe() + "\" --ppc-rank-standin " + job + " " + std::to_string(r) + " " +
                          std::to_string(how.size()) + " " + how[r];
        STARTUPINFOA si{};
        si.cb = sizeof si;
        PROCESS_INFORMATION pi{};
        if (!CreateProcessA(nullptr, &cmd[0], nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) break;
        CloseHandle(pi.hThread);
        procs.push_back(pi.hProcess);
    }
    return procs;
}

std::string fresh_job() {
    static int n = 0;
    return "s" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(n++);
}

Policy quick() {
    Policy p;
    p.stop_grace_ms = 3000;
    p.abort_grace_ms = 3000;
    p.tick_ms = 50;
    return p;
}

/* A stand-in rank. leader: after `serve` ms (or the job's abort) it writes a STOP frame to every
 * follower, as the leader does once its loop has ended, and exits 0. follow: reads its ring until a
 * STOP frame (exit 0) or the abort (exit 0: it left on the abort, as a rank does). fail: exits 5 at
 * once. lead-fail: exits 7 after 100 ms. stuck: ignores everything for 6 s, then exits 0.
 * plan:<ms>: a --plan-only rank: exits 0 after `ms` with no STOP frame, as a rank does once its plan
 * is admitted (the followers usually leave before the leader). */
int standin(const std::string& job, int rank, int world, const std::string& how) {
    Ctl c;
    if (c.open(job, rank, world) < 0) return 20;
    c.set_state(kRankServing);
    if (how == "fail") return 5;
    if (how == "lead-fail") { Sleep(100); return 7; }
    if (how == "stuck") { Sleep(6000); return 0; }
    if (how.rfind("plan:", 0) == 0) { Sleep((DWORD)std::atoi(how.c_str() + 5)); return 0; }
    if (how.rfind("leader", 0) == 0) {
        const int serve = how.size() > 7 ? std::atoi(how.c_str() + 7) : 200;
        const auto t0 = std::chrono::steady_clock::now();
        while (!c.aborted() && std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(serve)) Sleep(10);
        if (c.aborted()) return 0;
        c.set_stop();
        const char stop[] = "STOP";
        for (int f = 1; f < world; ++f)
            if (c.ring_write(f, kFrameRaw, stop, 4, 2000) < 0) return 21;
        return 0;
    }
    if (how == "follow") {
        for (;;) {
            const uint8_t* p;
            uint16_t ty;
            int64_t n;
            const int st = c.ring_next(&p, &ty, &n, 20000);
            if (st == RAD_E_CANCELLED) return 0;
            if (st < 0) return 22;
            const bool is_stop = n == 4 && !std::memcmp(p, "STOP", 4);
            c.ring_done();
            if (is_stop) return 0;
        }
    }
    return 30;
}

}  /* namespace */

/* Runtime review 2026-12-18, finding 7b: the supervisor's Ctl was reached through a bare pointer
 * from the console's and the service's threads while supervise tore it down. */
namespace {
struct SlowTarget {
    std::atomic<int>  inside{0}, calls{0};
    std::atomic<bool> release{false};
    void request_stop() {
        inside.store(1);
        while (!release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        calls.fetch_add(1);
        inside.store(0);
    }
};
}  /* namespace */

TEST(a_stop_slot_is_not_cleared_under_a_stop_in_progress) {
    StopSlot<SlowTarget> slot;
    CHECK(!slot.request_stop());   /* nothing to ask yet */
    SlowTarget target;
    slot.set(&target);
    std::thread stop([&] { CHECK(slot.request_stop()); });
    while (!target.inside.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    /* The owner leaves while the stop is inside its object: clear() must wait for it. */
    std::atomic<bool> cleared{false};
    std::thread owner([&] {
        slot.clear();
        cleared.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    CHECK(!cleared.load());
    CHECK_EQ(target.inside.load(), 1);
    target.release.store(true);
    stop.join();
    owner.join();
    CHECK(cleared.load());
    CHECK_EQ(target.calls.load(), 1);
    /* After clear() a late stop finds nothing, and never touches the object. */
    CHECK(!slot.request_stop());
    CHECK_EQ(target.calls.load(), 1);
}

TEST(a_missing_leader_is_a_launch_failure) {
    const JobResult r = watch_job({}, nullptr, quick());
    CHECK(r.end == JobEnd::LaunchFailed);
    CHECK_EQ(r.exit_code, 1);
    CHECK(r.codes.empty());
    CHECK_EQ(r.first, -1);
}

TEST(a_clean_stop_ends_every_rank) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 4, 128 << 10, 1));
    const auto procs = start_ranks(job, { "leader:300", "follow", "follow", "follow" });
    REQUIRE_EQ(procs.size(), (size_t)4);
    const JobResult r = watch_job(procs, &sup, quick());
    CHECK(r.end == JobEnd::Clean);
    CHECK_EQ(r.exit_code, 0);
    CHECK(r.lingering.empty());
    for (uint32_t c : r.codes) CHECK_EQ(c, 0u);
    CHECK(!sup.aborted());
    CHECK(sup.stopped());
    /* Any rank may be reaped first: the followers leave as soon as they read STOP. */
    CHECK(r.first >= 0 && r.first < 4);
    for (void* h : procs) CloseHandle((HANDLE)h);
}

TEST(a_failing_follower_aborts_the_job_and_every_rank_leaves) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 3, 128 << 10, 2));
    const auto procs = start_ranks(job, { "leader:20000", "fail", "follow" });
    REQUIRE_EQ(procs.size(), (size_t)3);
    const auto t0 = std::chrono::steady_clock::now();
    const JobResult r = watch_job(procs, &sup, quick());
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10));
    CHECK(r.end == JobEnd::RankFailed);
    CHECK_EQ(r.exit_code, 1);
    CHECK(r.lingering.empty());
    CHECK_EQ(r.first, 1);
    CHECK_EQ(r.codes[1], 5u);
    uint64_t w = 0;
    CHECK(sup.aborted(&w));
    CHECK_EQ((uint32_t)(w >> 32), (uint32_t)2);   /* rank 1 */
    CHECK_EQ((uint32_t)(w & 0xffffffffu), (uint32_t)kAbortRankError);
    CHECK_EQ(sup.header()->rank[1].exit_code.load(), 5);
    CHECK(has(job_result_text(r), "rank 1 left first (exit 5)"));
    for (void* h : procs) CloseHandle((HANDLE)h);
}

TEST(a_failing_leader_ends_the_job_with_its_code) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 128 << 10, 3));
    const auto procs = start_ranks(job, { "lead-fail", "follow" });
    REQUIRE_EQ(procs.size(), (size_t)2);
    const JobResult r = watch_job(procs, &sup, quick());
    CHECK(r.end == JobEnd::LeaderFailed);
    CHECK_EQ(r.exit_code, 7);
    CHECK(r.lingering.empty());
    CHECK_EQ(r.codes[1], 0u);   /* the follower left on the abort */
    for (void* h : procs) CloseHandle((HANDLE)h);
}

TEST(a_rank_that_does_not_leave_is_reported_and_never_ended) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 128 << 10, 4));
    const auto procs = start_ranks(job, { "leader:100", "stuck" });
    REQUIRE_EQ(procs.size(), (size_t)2);
    Policy p = quick();
    p.stop_grace_ms = 500;
    const JobResult r = watch_job(procs, &sup, p);
    CHECK(r.end == JobEnd::Lingering);
    CHECK_EQ(r.exit_code, 3);
    REQUIRE_EQ(r.lingering.size(), (size_t)1);
    CHECK_EQ(r.lingering[0], 1);
    CHECK(has(job_result_text(r), "STILL RUNNING: rank 1"));
    CHECK(has(job_result_text(r), "the operator decides"));   /* ppc5: the last resort is after_watch's, not watch_job's */
    /* Still alive: nothing ended it. It leaves by itself. */
    CHECK_EQ(WaitForSingleObject((HANDLE)procs[1], 0), (DWORD)WAIT_TIMEOUT);
    CHECK_EQ(WaitForSingleObject((HANDLE)procs[1], 15000), (DWORD)WAIT_OBJECT_0);
    DWORD code = 1;
    GetExitCodeProcess((HANDLE)procs[1], &code);
    CHECK_EQ(code, (DWORD)0);
    for (void* h : procs) CloseHandle((HANDLE)h);
}

/* ppc7: a --plan-only job, whose followers leave (exit 0) before the leader, ends clean with a
 * plan-only line and exit 0. It ended "a follower failed (rank 1: a rank's error)", exit 1, with every
 * rank's code 0 (ppc6's session, 2026-11-30). */
TEST(a_plan_only_job_ends_clean_when_followers_leave_first) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 4, 128 << 10, 5));
    const auto procs = start_ranks(job, { "plan:800", "plan:50", "plan:50", "plan:50" });
    REQUIRE_EQ(procs.size(), (size_t)4);
    Policy p = quick();
    p.plan_only = true;
    const JobResult r = watch_job(procs, &sup, p);
    CHECK(r.end == JobEnd::Clean);
    CHECK(r.plan_only);
    CHECK_EQ(r.exit_code, 0);
    CHECK(r.lingering.empty());
    for (uint32_t c : r.codes) CHECK_EQ(c, 0u);
    CHECK(!sup.aborted());
    CHECK(r.first > 0);   /* a follower left first */
    CHECK(has(job_result_text(r), "plan-only: every rank planned and stopped before loading"));
    CHECK(has(job_result_text(r), "exit codes [0 0 0 0]"));
    for (void* h : procs) CloseHandle((HANDLE)h);
}

/* The same early exit outside --plan-only is still a follower that left its serving leader. */
TEST(a_follower_leaving_a_serving_leader_still_fails_the_job) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 128 << 10, 6));
    const auto procs = start_ranks(job, { "leader:20000", "plan:50" });
    REQUIRE_EQ(procs.size(), (size_t)2);
    const JobResult r = watch_job(procs, &sup, quick());
    CHECK(r.end == JobEnd::RankFailed);
    CHECK(!r.plan_only);
    CHECK_EQ(r.exit_code, 1);
    CHECK(sup.aborted());
    CHECK(!has(job_result_text(r), "plan-only"));
    for (void* h : procs) CloseHandle((HANDLE)h);
}

/* A plan-only follower whose plan was refused (exit 1) still fails the job. */
TEST(a_plan_only_follower_that_fails_still_fails_the_job) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 128 << 10, 7));
    const auto procs = start_ranks(job, { "leader:20000", "fail" });
    REQUIRE_EQ(procs.size(), (size_t)2);
    Policy p = quick();
    p.plan_only = true;
    const JobResult r = watch_job(procs, &sup, p);
    CHECK(r.end == JobEnd::RankFailed);
    CHECK(!r.plan_only);
    CHECK_EQ(r.exit_code, 1);
    for (void* h : procs) CloseHandle((HANDLE)h);
}

int main(int argc, char** argv) {
    if (argc >= 6 && !std::strcmp(argv[1], "--ppc-rank-standin"))
        return standin(argv[2], std::atoi(argv[3]), std::atoi(argv[4]), argv[5]);
    return ::radtest::run_all(argc, argv);
}

#else

RAD_TEST_MAIN()

#endif
