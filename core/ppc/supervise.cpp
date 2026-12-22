/* supervise.cpp -- see supervise.h.
 *
 * Reused from the first Brilliance's core/split/supervise.cpp and job.cpp (radiance 1.10, read
 * only): the argument quoting, the probe child and its one-line answer, mapping the probe's ordinals
 * back through an operator's HIP_VISIBLE_DEVICES, BRILLIANCE_VMM=0 for one-card children, a job
 * object that is not kill-on-close, CREATE_SUSPENDED then assign then resume, the environment set
 * around each CreateProcess. Rewritten: the control section and ledger (ctl.h) replace its agreement
 * section, the job pin limit and the combined admission (job.h) replace ppc_pools_fit, per-rank log
 * files, and the watch NEVER terminates: a rank still alive after its grace is reported and left to
 * the operator (termination after a timeout is ppc5's). The link-rate shard weights and card picking
 * are not carried (the cards come from serve.ps1 -Bus). */
#include "ppc/supervise.h"
#include "mem/vram_others.h"
#include "ppc/ctl.h"
#include "ppc/life.h"
#include "engine.h"
#include "device/device.h"
#include "rad_internal.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <climits>
#include <cstdio>
#include <map>
#include <cwchar>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include "os/host_probe.h"
#include "device/pin_cap.h"
#include "brt/ppc_launch.h"
#include "brt/ppc_identity_win32.h"
#include "brt/ppc_release.h"
#include <windows.h>
#include "os/child_handles.h"
#include "os/os.h"
#include "util/json.h"
#endif

namespace rad {
namespace ppc {

/* ------------------------------------------------------------------ small pure pieces */

std::string quote_arg(const std::string& a) {
    if (!a.empty() && a.find_first_of(" \t\"") == std::string::npos) return a;
    std::string q = "\"";
    int bs = 0;
    for (char c : a) {
        if (c == '\\') { ++bs; continue; }
        if (c == '"') { q.append((size_t)(2 * bs + 1), '\\'); q += '"'; bs = 0; continue; }
        q.append((size_t)bs, '\\');
        bs = 0;
        q += c;
    }
    q.append((size_t)(2 * bs), '\\');
    return q + "\"";
}

std::string child_cmdline(const std::string& exe, int argc, char** argv, int rank) {
    std::string cmd = quote_arg(exe);
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], kFlagRank)) { ++i; continue; }   /* never twice */
        cmd += " " + quote_arg(argv[i]);
    }
    return cmd + " " + kFlagRank + " " + std::to_string(rank);
}

std::string rank_log_path(const std::string& base, int rank) {
    return base + ".rank" + std::to_string(rank) + ".log";
}

static std::vector<int> int_list(const char* p, bool* ok) {
    std::vector<int> v;
    *ok = true;
    while (p && *p) {
        char* end = nullptr;
        const long x = std::strtol(p, &end, 10);
        if (end == p || x < 0 || x > 255) { *ok = false; return {}; }
        v.push_back((int)x);
        if (*end != ',') { if (*end && *end != ' ' && *end != '\n' && *end != '\r') *ok = false; break; }
        p = end + 1;
    }
    return v;
}

/* Keep the backend's complete address. Only the legacy bus column is derived from it.
 * The staged launch descriptor further restricts the domain to zero. */
static int bdf_bus(std::string_view a) {
    const auto hex = [](char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    };
    if (a.size() != 12 || a[4] != ':' || a[7] != ':' || a[10] != '.' ||
        (a[8] != '0' && a[8] != '1') || hex(a[9]) < 0 || a[11] < '0' || a[11] > '7') return -1;
    for (size_t i = 0; i < 4; ++i) if (hex(a[i]) < 0) return -1;
    if (hex(a[5]) < 0 || hex(a[6]) < 0) return -1;
    return 16 * hex(a[5]) + hex(a[6]);
}

static std::string probe_line(const Probe& p) {
    std::string line = "ppc-probe total=" + std::to_string(p.total) + " cards=";
    if (p.cards.empty()) line += "-";
    for (size_t i = 0; i < p.cards.size(); ++i) line += (i ? "," : "") + std::to_string(p.cards[i]);
    if (p.budget >= 0) line += " budget=" + std::to_string(p.budget);
    for (size_t i = 0; i < p.buses.size(); ++i) line += (i ? "," : " buses=") + std::to_string(p.buses[i]);
    for (size_t i = 0; i < p.bdfs.size(); ++i) line += (i ? "," : " bdfs=") + p.bdfs[i];
    return line;
}

static bool read_bdfs(std::string_view list, Probe& p) {
    for (int bus : p.buses) {
        const size_t comma = list.find(',');
        const auto a = list.substr(0, comma);
        if (bdf_bus(a) != bus) return false;
        p.bdfs.emplace_back(a);
        if (comma == list.npos) return p.bdfs.size() == p.cards.size();
        list.remove_prefix(comma + 1);
    }
    return false;
}

static int parse_probe_line(const std::string& text, Probe* out, bool staged) {
    *out = Probe{};
    const size_t at = text.find("ppc-probe ");
    if (at == std::string::npos) return RAD_E_DEVICE;
    if (staged && ((at && text[at - 1] != '\n') || text.find("ppc-probe ", at + 1) != std::string::npos))
        return RAD_E_DEVICE;
    std::string line = text.substr(at, text.find('\n', at) - at);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    constexpr char prefix[] = "ppc-probe total=";
    if (line.compare(0, sizeof prefix - 1, prefix) != 0) return RAD_E_DEVICE;
    const char* first = line.c_str() + (sizeof prefix - 1);
    char* end = nullptr;
    const auto t = std::strtoll(first, &end, 10);
    if (end == first || t < 0 || t > INT_MAX || (staged && (t == 0 || t > 256))) return RAD_E_DEVICE;
    Probe p;
    p.total = static_cast<int>(t);
    bool ok = true;
    if (const size_t c = line.find(" cards="); c != std::string::npos) p.cards = int_list(line.c_str() + c + 7, &ok);
    if (!ok || p.cards.empty()) return RAD_E_DEVICE;
    if (const size_t b = line.find(" buses="); b != std::string::npos) {
        p.buses = int_list(line.c_str() + b + 7, &ok);
        if (!ok || p.buses.size() != p.cards.size()) p.buses.clear();
    }
    if (const size_t g = line.find(" budget="); g != std::string::npos)
        p.budget = std::strtoll(line.c_str() + g + 8, nullptr, 10);
    if (const size_t b = line.find(" bdfs="); b != std::string::npos) {
        if (!read_bdfs(std::string_view(line).substr(b + 6), p)) p.bdfs.clear();
    }

    if (staged) {
        /* The reference parser tolerates extra fields and numeric prefixes. Require an exact
         * record here, including separators, unique fields and no hidden suffix after a NUL. */
        if (p.bdfs.size() != p.cards.size() || line != probe_line(p)) return RAD_E_DEVICE;
        bool cards[256]{}, buses[256]{};
        for (size_t i = 0; i < p.cards.size(); ++i) {
            const int c = p.cards[i], b = p.buses[i];
            if (c >= p.total || cards[c] || buses[b] || p.bdfs[i].compare(0, 5, "0000:") != 0)
                return RAD_E_DEVICE;
            cards[c] = buses[b] = true;
        }
    }
    *out = std::move(p);
    return RAD_OK;
}

int parse_probe(const std::string& text, Probe* out) {
    return parse_probe_line(text, out, false);
}

int parse_staged_probe(const std::string& text, Probe* out) {
    return parse_probe_line(text, out, true);
}

std::vector<int> physical_cards(const std::vector<int>& cards, int total, const char* hv, std::string* why) {
    std::vector<int> phys;
    if (hv && *hv) {
        bool ok = true;
        phys = int_list(hv, &ok);
        if (!ok) {
            if (why) *why = std::string("HIP_VISIBLE_DEVICES=") + hv + " is not a list of ordinals";
            return {};
        }
    } else {
        for (int d = 0; d < total; ++d) phys.push_back(d);
    }
    std::vector<int> out;
    for (int c : cards) {
        if (c < 0 || c >= (int)phys.size()) {
            if (why) *why = "card " + std::to_string(c) + " is not in HIP_VISIBLE_DEVICES=" + (hv ? hv : "");
            return {};
        }
        out.push_back(phys[(size_t)c]);
    }
    return out;
}

static uint32_t env_ms(const char* name, uint32_t dflt) {
    const char* e = std::getenv(name);
    if (!e || !*e) return dflt;
    char* end = nullptr;
    const unsigned long v = std::strtoul(e, &end, 10);
    return end != e && !*end && v >= 100 && v <= 3600000ul ? (uint32_t)v : dflt;
}

Policy policy_from_env() {
    Policy p;
    p.stop_grace_ms = env_ms("BRILLIANCE_PPC_STOP_GRACE_MS", p.stop_grace_ms);
    p.abort_grace_ms = env_ms("BRILLIANCE_PPC_ABORT_GRACE_MS", p.abort_grace_ms);
    return p;
}

const char* job_end_name(JobEnd e) {
    switch (e) {
    case JobEnd::Clean:        return "clean";
    case JobEnd::Stopped:      return "stopped";
    case JobEnd::RankFailed:   return "a follower failed";
    case JobEnd::LeaderFailed: return "the leader failed";
    case JobEnd::LaunchFailed: return "a launch failed";
    case JobEnd::Lingering:    return "ranks did not leave";
    }
    return "?";
}

std::string job_result_text(const JobResult& r) {
    std::string s = r.plan_only && r.end == JobEnd::Clean
                        ? std::string("plan-only: every rank planned and stopped before loading")
                        : std::string(job_end_name(r.end));
    if (r.first >= 0) s += "; rank " + std::to_string(r.first) + " left first (exit " + std::to_string(r.first_code) + ")";
    s += "; exit codes [";
    for (size_t i = 0; i < r.codes.size(); ++i)
        s += (i ? " " : "") + (r.codes[i] == 259u ? std::string("running") : std::to_string(r.codes[i]));
    s += "]";
    if (!r.lingering.empty()) {
        s += "; STILL RUNNING:";
        for (int k : r.lingering) s += " rank " + std::to_string(k);
        s += " (not ended: BRILLIANCE_PPC_LAST_RESORT=off, or the last resort could not end them; "
             "the operator decides)";
    }
    return s;
}

/* ------------------------------------------------------------------ the advisor's machine half */

Advice advise(const MachineInfo& m, int64_t floor, int64_t job_limit) {
    Advice a;
    a.floor = floor;
    a.job_limit = job_limit;
    for (const CardInfo& c : m.cards) {
        if (c.integrated) continue;
        ++a.n;
        if (c.shared > 0 && (a.budget < 0 || c.shared < a.budget)) a.budget = c.shared;
    }
    for (int k = 1; k <= a.n; ++k) a.one_process_cap.push_back(one_process_cap(a.budget, k));
    a.ppc_per_card = one_process_cap(a.budget, 1);
    if (m.ram_total > 0) a.ppc_room = std::max<int64_t>(0, m.ram_total - kWindowsReserve - floor);
    if (a.n == 0) {
        a.verdict = "no discrete card: radiance serves on the CPU (serve.ps1 -Cpu); process-per-card "
                    "does not apply";
        return a;
    }
    if (a.n == 1 || a.budget <= 0) {
        a.verdict = a.n == 1 ? "one card: one process (it may pin " + gib_text(a.ppc_per_card) +
                                   "); process-per-card needs two or more cards"
                             : "the cards' shared-memory budget is unknown: one process";
        return a;
    }
    std::string v;
    for (int k = 2; k <= a.n; ++k) {
        const int64_t one = a.one_process_cap[(size_t)k - 1];
        int64_t ppc = (int64_t)k * a.ppc_per_card;
        if (a.ppc_room >= 0) ppc = std::min(ppc, a.ppc_room);
        if (job_limit >= 0) ppc = std::min(ppc, job_limit);
        v += (v.empty() ? "" : "; ") + std::to_string(k) + " cards: ";
        if (ppc > one + 4 * kGiB)
            v += "one process if the profile pins up to " + gib_text(one) + ", else process-per-card (up to " +
                 gib_text(ppc) + " in all)";
        else
            v += "one process (process-per-card adds no pinned room: " + gib_text(ppc) + " against " +
                 gib_text(one) + ")";
    }
    a.verdict = v + "; " + kVisibility;
    return a;
}

std::string machine_report_text(const MachineInfo& m, const Advice& a) {
    std::string s = "machine report (process-per-card advisor, no GPU touched)\n";
    s += "  RAM: " + gib_text(m.ram_total) + " installed, " + gib_text(m.ram_avail) + " available; floor " +
         gib_text(a.floor) + "\n";
    for (const CardInfo& c : m.cards)
        s += "  card: " + c.name + (c.integrated ? " (integrated)" : "") + ", bus " +
             (c.bus >= 0 ? std::to_string(c.bus) : std::string("?")) + ", VRAM " + gib_text(c.vram) +
             ", shared-memory budget " + gib_text(c.shared) +
             (c.shared_from_formula ? " (WDDM's formula; DXGI gave none)" : " (DXGI non-local segment)") + "\n";
    s += "  one process may pin (budget / cards it sees - 2 GiB):";
    for (size_t k = 0; k < a.one_process_cap.size(); ++k)
        s += (k ? "," : "") + std::string(" ") + std::to_string(k + 1) + " card" + (k ? "s " : " ") +
             gib_text(a.one_process_cap[k]);
    s += a.one_process_cap.empty() ? " -\n" : "\n";
    s += "  process-per-card: " + gib_text(a.ppc_per_card) + " a card; the job is held to " +
         (a.ppc_room >= 0 ? gib_text(a.ppc_room) + " (RAM - Windows " + gib_text(kWindowsReserve) + " - floor)"
                          : std::string("an unknown room")) +
         (a.job_limit >= 0 ? " and the job pin limit " + gib_text(a.job_limit) : std::string()) + "\n";
    s += "  recommendation: " + a.verdict + "\n";
    return s;
}

static std::string json_str(const std::string& v) {
    std::string o = "\"";
    for (char c : v) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if ((unsigned char)c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += c;
    }
    return o + "\"";
}

#if defined(_WIN32)
static Json report_budget(hb::Snapshot sample, const Advice& advice) {
    const hb::Policy policy;
    auto number = [](hb::Bytes bytes) { return bytes.state == hb::State::Known ? Json(bytes.v) : Json(nullptr); };
    Json caps = Json::array();
    for (int count = 1; count <= advice.n; ++count) {
        sample.visible = sample.selected = count;
        const auto limits = hb::budget(sample, {}, policy);
        caps.push_back({{"visible", count}, {"proc_pin_cap", number(limits.proc_pin_cap)},
                        {"pin_room", number(limits.pin_room)}, {"limiting", hb::reason_code(limits.limiting)}});
    }
    return {{"floor", policy.floor}, {"ppc_floor", advice.floor}, {"fleet_reserve", policy.fleet_floor},
            {"staging_reserve", policy.staging_reserve}, {"misc", kHostMiscAllowance},
            {"leader_misc", kLeaderMisc}, {"follower_misc", kFollowerMisc},
            {"shared_budget", number(sample.shared_budget)}, {"shared_from_formula", sample.budget_from_formula},
            {"caps", caps}};
}
#endif

std::string utc_text(int64_t unix_ms) {
    if (unix_ms < 0) return {};
    const int64_t secs = unix_ms / 1000, day_secs = secs % 86400;
    /* Days to a civil date (proleptic Gregorian), for days since 1970-01-01 >= 0. */
    const int64_t z = secs / 86400 + 719468, era = z / 146097, doe = z - era * 146097;
    const int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100), mp = (5 * doy + 2) / 153;
    const int64_t day = doy - (153 * mp + 2) / 5 + 1, month = mp < 10 ? mp + 3 : mp - 9;
    const int64_t year = yoe + era * 400 + (month <= 2 ? 1 : 0);
    char b[40];
    std::snprintf(b, sizeof b, "%04lld-%02lld-%02lldT%02lld:%02lld:%02lld.%03lldZ", (long long)year,
                  (long long)month, (long long)day, (long long)(day_secs / 3600), (long long)(day_secs / 60 % 60),
                  (long long)(day_secs % 60), (long long)(unix_ms % 1000));
    return b;
}

/* When the budget block's sample was read: system-clock Unix milliseconds around hb::probe, or -1 with a
 * reason when this report did not take it. */
struct SampleSpan { int64_t from = -1, to = -1; const char* why = "budget-sample-supplied-by-caller"; };

/* The schema 1.1 additions: identity, units, explicit unknowns and where each value came from. 1.2 adds the
 * sample times, the PCI device and function, and the reporting process's DXGI local budget and usage. Values
 * the legacy fields write as -1 or 0 for "not read" are null here. Nothing below is probed again: every
 * value is one machine_read, hb::probe or advise already produced. */
static std::string report_facts(const MachineInfo& m, const Advice& a, int64_t captured_unix_ms,
                                const SampleSpan& budget_span) {
    auto bytes = [](int64_t v) { return v >= 0 ? std::to_string(v) : std::string("null"); };
    std::string unknown;
    auto missing = [&](const std::string& field, const char* reason) {
        unknown += std::string(unknown.empty() ? "" : ",") + "{\"field\":" + json_str(field) +
                   ",\"reason\":" + json_str(reason) + "}";
    };
    const std::string utc = utc_text(captured_unix_ms);
    if (utc.empty()) missing("captured_utc", "clock-unavailable");
    if (m.ram_total < 0) missing("ram.total", "os-memory-query-failed");
    if (m.ram_avail < 0) missing("ram.available", "os-memory-query-failed");
    /* Each sample keeps its own time: the machine reading (RAM and card facts, from which limits are
     * computed) and the budget block's probe are separate reads, and captured_utc is when this report was
     * assembled. */
    auto span = [&](const char* name, int64_t from, int64_t to, const char* why, const char* covers) {
        const std::string f = utc_text(from), t = utc_text(to);
        if (f.empty() || t.empty()) missing(std::string("samples.") + name, why);
        return std::string("\"") + name + "\":{\"from\":" + (f.empty() ? std::string("null") : json_str(f)) +
               ",\"to\":" + (t.empty() ? std::string("null") : json_str(t)) + ",\"source\":\"system-clock\"" +
               ",\"covers\":" + covers + "}";
    };
    const std::string samples = ",\"samples\":{" +
        span("machine", m.read_from_unix_ms, m.read_to_unix_ms, "machine-read-time-not-recorded",
             "[\"ram\",\"card_facts\",\"limits\"]") + "," +
        span("budget", budget_span.from, budget_span.to, budget_span.why, "[\"budget\"]") + "," +
        span("other_processes", m.others_from_unix_ms, m.others_to_unix_ms, "gpu-process-counters-not-read",
             "[\"card_facts.other_processes\"]") + "}";
    bool others_read = false;
    std::string s = ",\"schema\":{\"name\":" + json_str(kReportSchema) + ",\"major\":" +
                    std::to_string(kReportMajor) + ",\"minor\":" + std::to_string(kReportMinor) + "}" +
                    ",\"captured_utc\":" + (utc.empty() ? std::string("null") : json_str(utc)) +
                    ",\"units\":{\"memory\":\"bytes\",\"time\":\"utc-iso8601-ms\"}" +
                    ",\"producer\":{\"command\":\"radiance --machine-report --json\",\"device_runtime\":false}" +
                    ",\"ram\":{\"total\":" + bytes(m.ram_total) + ",\"available\":" + bytes(m.ram_avail) +
                    ",\"source\":\"os-memory-status\"}" + samples + ",\"card_facts\":[";
    for (size_t i = 0; i < m.cards.size(); ++i) {
        const CardInfo& c = m.cards[i];
        const std::string at = "card_facts[" + std::to_string(i) + "]";
        /* Stable across restarts while the card stays in its slot: the same PCI bus serve.ps1 -Bus names.
         * The adapter LUID is per boot and is not an identity. A bus that two adapters report names neither
         * (the domain is not read), so their id is null. */
        bool shared_bus = false;
        for (size_t k = 0; k < m.cards.size(); ++k)
            if (k != i && c.bus >= 0 && m.cards[k].bus == c.bus) shared_bus = true;
        const bool named = c.bus >= 0 && !shared_bus;
        const char* address = c.bus < 0 ? "adapter-address-unavailable" : "adapter-address-out-of-range";
        if (c.bus < 0) missing(at + ".pci.bus", "adapter-address-unavailable");
        if (shared_bus) missing(at + ".id", "pci-bus-not-unique");
        missing(at + ".pci.domain", "not-in-adapter-address");
        if (c.pci_slot < 0) missing(at + ".pci.slot", address);
        if (c.pci_function < 0) missing(at + ".pci.function", address);
        if (c.vendor == 0) missing(at + ".pci.vendor", "adapter-description-empty");
        if (c.local_budget < 0) missing(at + ".process_local.budget", "dxgi-local-segment-unavailable");
        if (c.local_usage < 0) missing(at + ".process_local.usage", "dxgi-local-segment-unavailable");
        if (c.others_vram >= 0) others_read = true;
        if (c.others_vram < 0)
            missing(at + ".other_processes.bytes",
                    c.bus < 0 || c.pci_slot < 0 || c.pci_function < 0 ? "pci-address-unknown"
                    : shared_bus                                        ? "pci-bus-not-unique"
                                                                        : "gpu-process-counters-unavailable");
        auto index_or_null = [](int v) { return v >= 0 ? std::to_string(v) : std::string("null"); };
        s += std::string(i ? "," : "") + "{\"index\":" + std::to_string(i) +
             ",\"id\":" + (named ? json_str("pci-bus:" + std::to_string(c.bus)) : std::string("null")) +
             ",\"pci\":{\"vendor\":" + (c.vendor ? std::to_string(c.vendor) : std::string("null")) +
             ",\"device\":" + (c.vendor ? std::to_string(c.device) : std::string("null")) +
             ",\"domain\":null,\"bus\":" + index_or_null(c.bus) + ",\"slot\":" + index_or_null(c.pci_slot) +
             ",\"function\":" + index_or_null(c.pci_function) + ",\"source\":" +
             json_str(c.bus >= 0 ? "d3dkmt-adapter-address" : "unavailable") + "}" +
             ",\"vram\":{\"bytes\":" + std::to_string(c.vram) + ",\"source\":\"dxgi-dedicated-video-memory\"}" +
             ",\"shared_budget\":{\"bytes\":" + (c.shared > 0 ? std::to_string(c.shared) : std::string("null")) +
             ",\"source\":" + json_str(c.shared <= 0 ? "unavailable"
                                       : c.shared_from_formula ? "wddm-formula" : "dxgi-non-local-budget") + "}" +
             ",\"integrated\":{\"value\":" + (c.integrated ? "true" : "false") +
             ",\"rule\":\"dedicated-below-2GiB\"}" +
             /* What Windows tells this report's own process about the card's local segment. It is not the
              * card's VRAM, its free space, a serving process's budget or any other process's usage. */
             ",\"process_local\":{\"scope\":\"reporting-process\",\"budget\":" + bytes(c.local_budget) +
             ",\"usage\":" + bytes(c.local_usage) + ",\"source\":" +
             json_str(c.local_budget >= 0 || c.local_usage >= 0 ? "dxgi-local-segment" : "unavailable") + "}" +
             ",\"other_processes\":{\"bytes\":" + bytes(c.others_vram) + ",\"source\":" +
             json_str(c.others_vram >= 0 ? "windows-gpu-process-memory-dedicated" : "unavailable") + "}}";
    }
    if (a.n > 0 && a.budget <= 0) missing("limits.shared_budget", "no-discrete-card-budget");
    if (a.ppc_room < 0) missing("limits.ppc_room", "ram-total-unknown");
    s += "],\"limits\":{\"shared_budget\":" + bytes(a.n > 0 ? a.budget : -1) +
         ",\"ppc_per_card\":" + bytes(a.ppc_per_card) + ",\"ppc_room\":" + bytes(a.ppc_room) +
         ",\"job_limit\":" + bytes(a.job_limit) + ",\"job_limit_source\":" +
         json_str(a.job_limit >= 0 ? "env-pin-limit" : "unset") + ",\"discrete_cards\":" + std::to_string(a.n) +
         "}";
    /* Facts this report does not measure: the next ledger stage must not read them as zero. The card's total
     * in-use VRAM has no non-HIP source here (DXGI's local usage is per process); other processes' VRAM is
     * listed only when no card was read; card_live_local_budget means a serving process's budget, not
     * process_local's. */
    s += ",\"unknown\":[" + unknown + "],\"not_measured\":[\"card_vram_in_use\"," +
         (others_read ? "" : "\"card_vram_other_processes\",") +
         "\"card_live_local_budget\",\"profile_identity\",\"requested_layout\",\"effective_layout\","
         "\"tier_counts_and_bytes\"]";
    return s;
}

std::string machine_report_json(const MachineInfo& m, const Advice& a, const hb::Snapshot* sample,
                                int64_t captured_unix_ms) {
    auto now_ms = [] {
        return (int64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    };
    if (captured_unix_ms == kCaptureNow) captured_unix_ms = now_ms();
    SampleSpan budget_span;
    std::string s = "{\"ram_total\":" + std::to_string(m.ram_total) + ",\"ram_avail\":" + std::to_string(m.ram_avail) +
                    ",\"floor\":" + std::to_string(a.floor) + ",\"cards\":[";
    for (size_t i = 0; i < m.cards.size(); ++i) {
        const CardInfo& c = m.cards[i];
        s += std::string(i ? "," : "") + "{\"name\":" + json_str(c.name) + ",\"bus\":" + std::to_string(c.bus) +
             ",\"vram\":" + std::to_string(c.vram) + ",\"shared_budget\":" + std::to_string(c.shared) +
             ",\"shared_from_formula\":" + (c.shared_from_formula ? "true" : "false") +
             ",\"integrated\":" + (c.integrated ? "true" : "false") + "}";
    }
    s += "],\"one_process_cap\":[";
    for (size_t k = 0; k < a.one_process_cap.size(); ++k) s += (k ? "," : "") + std::to_string(a.one_process_cap[k]);
    s += "],\"ppc_per_card\":" + std::to_string(a.ppc_per_card) + ",\"ppc_room\":" + std::to_string(a.ppc_room) +
         ",\"job_limit\":" + std::to_string(a.job_limit) + ",\"recommendation\":" + json_str(a.verdict);
#if defined(_WIN32)
    hb::Snapshot taken;
    if (!sample) {
        budget_span.from = now_ms();
        taken = hb::probe(a.n, a.n);
        budget_span.to = now_ms();
    }
    s += ",\"budget\":" + report_budget(sample ? *sample : taken, a).dump();
#else
    (void)sample;
    budget_span.why = "no-budget-block-on-this-platform";
#endif
    return s + report_facts(m, a, captured_unix_ms, budget_span) + "}\n";
}

/* What the configuration alone shows process-per-card does not carry (audit section 6); the
 * engine checks the rest once the model is declared. */
std::vector<std::string> config_refusals(const Config& c) {
    std::vector<std::string> no;
    if (c.tp < 2 || c.tp > kMaxRanks) no.push_back("it needs tp 2 to 8 (this model has tp " + std::to_string(c.tp) + ")");
    /* ppcdraft-041: the model's own drafter is carried (num-speculative-tokens); the engine
     * refuses the drafter kinds it does not carry once the model is declared (a tree, history). */
    if (c.spec_ngram > 0)
        no.push_back("prompt lookup alone (--spec-ngram) is not carried; serve the model's own "
                     "drafter (num-speculative-tokens) or set spec-ngram: 0");
    bool coupled = false;
#if defined(_WIN32)
    // Config-only preflight. The bound launcher checks the model and
    // hierarchy, and the engine must check the declared DSpark planes.
    coupled = c.n_spec == 5 && c.draft_coupling && c.draft_verify_traversal &&
              c.tp_wire_exact && (c.tp == 2 || c.tp == 4);
#endif
    if ((c.draft_coupling || c.draft_verify_traversal) && !coupled)
        no.push_back("--draft-coupling (and --draft-verify traversal) is not carried; set "
                     "draft-coupling: off");
    if (c.prefix_cache_mib > 0)
        no.push_back("the prefix cache's host tier is not carried yet; set prefix-cache-mib: 0 (the device "
                     "prefix cache stays on)");
    if (c.lora.max_loras > 0 || !c.lora.adapters.empty()) no.push_back("LoRA is not carried");
    if (c.kld() || c.calib() || c.diagnose_mode())
        no.push_back("KL, calibration and diagnose modes run one process");
    if (c.p2p == RAD_P2P_ON) no.push_back("p2p: on cannot hold between processes");
    if (!c.tp_wire_exact) no.push_back("only the exact wire is carried; set tp-wire: exact");
    if (!c.expert_stats.empty()) no.push_back("--expert-stats is per process; not carried yet");
    if (c.control_vector != "disabled") no.push_back("control vectors are not carried");
    return no;
}

#if defined(_WIN32)

int machine_read(MachineInfo* out) {
    return hb::read_machine(*out) ? RAD_OK : RAD_E_DEVICE;
}

/* The JSON report's only extra reading: every other process's dedicated memory per card, from the graphics
 * kernel's counters the engine's startup check already reads (os::gpu_vram_holders; no HIP, no device). A
 * card is asked for only by a full PCI address no other card shares; the rest stay unknown. Totals only: no
 * process name or pid is reported. */
static void read_other_processes(MachineInfo& m) {
    std::vector<std::string> bdfs(m.cards.size());
    for (size_t i = 0; i < m.cards.size(); ++i) {
        const CardInfo& c = m.cards[i];
        if (c.bus < 0 || c.pci_slot < 0 || c.pci_function < 0) continue;
        bool shared_bus = false;
        for (size_t k = 0; k < m.cards.size(); ++k)
            if (k != i && m.cards[k].bus == c.bus) shared_bus = true;
        char bdf[32];
        std::snprintf(bdf, sizeof bdf, "0000:%02x:%02x.%x", (unsigned)c.bus, (unsigned)c.pci_slot,
                      (unsigned)c.pci_function);
        if (!shared_bus) bdfs[i] = bdf;
    }
    const auto now = [] {
        return (int64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    };
    m.others_from_unix_ms = now();
    const auto got = read_vram_holders(bdfs);
    m.others_to_unix_ms = now();
    // The Dashboard compares this reading to the placement charge. Bound shared
    // allocations the same way in both snapshots, including the display-card case.
    for (size_t i = 0; i < m.cards.size(); ++i)
        if (got[i].known)
            m.cards[i].others_vram = vram_holders_total(got[i], m.cards[i].vram);
}

int machine_report_main(bool json, FILE* out) {
    MachineInfo m;
    if (machine_read(&m) < 0) {
        std::fprintf(stderr, "machine report: DXGI could not list the adapters\n");
        return 1;
    }
    std::string fs;
    const int64_t floor = ram_floor(std::getenv(kEnvRamFloor), &fs);
    PinLimitIn pi;
    pi.env = std::getenv(kEnvPinLimit);
    pi.unbounded_caps = true;
    pi.avail = m.ram_avail;
    pi.floor = floor;
    const PinLimit pl = resolve_pin_limit(pi);
    const Advice a = advise(m, floor, pi.env && pl.source != "default" ? pl.bytes : -1);
    if (json) read_other_processes(m);
    const std::string s = json ? machine_report_json(m, a) : machine_report_text(m, a);
    std::fputs(s.c_str(), out);
    if (!json && !fs.empty()) std::fprintf(out, "  note: %s\n", fs.c_str());
    if (!json && !pl.warn.empty()) std::fprintf(out, "  note: %s\n", pl.warn.c_str());
    return 0;
}

/* ------------------------------------------------------------------ the probe child */

int probe_main() {
    Probe p;
    const int s = Engine::usable_cards(&p.cards);
    p.total = std::max(0, rad_dev_count());
    if (s < 0) p.cards.clear();
    for (int c : p.cards) {
        const std::string a = dev_pci_address(c);
        const int bus = bdf_bus(a);
        if (bus < 0) {
            RAD_WARN("process-per-card: missing or invalid full PCI address from dev_pci_address(%d)", c);
            p.buses.clear();
            p.bdfs.clear();
            break;
        }
        p.buses.push_back(bus);
        p.bdfs.push_back(a);
    }
    std::printf("%s\n", probe_line(p).c_str());
    std::fflush(stdout);
    return s < 0 ? 1 : 0;
}

// CreateProcessW accepts a double-NUL terminated, case-insensitively sorted block.
// Build it from a single snapshot so neither a probe nor a rank modifies its parent.
struct ChildEnvironment {
    struct Before {
        bool operator()(const std::wstring& a, const std::wstring& b) const {
            return CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_LESS_THAN;
        }
    };
    std::map<std::wstring, std::wstring, Before> vars;
    bool capture() {
        LPWCH raw = GetEnvironmentStringsW();
        if (!raw) return false;
        struct Free { LPWCH p; ~Free() { FreeEnvironmentStringsW(p); } } guard{raw};
        for (auto p = raw; *p; p += std::wcslen(p) + 1) {
            // Entries such as =C:=... name the drive's current directory.
            const wchar_t* eq = std::wcschr(p + 1, L'=');
            if (!eq || !vars.emplace(std::wstring(p, eq - p), eq + 1).second) return false;
        }
        return !vars.empty();
    }
    std::wstring block() const {
        std::wstring out;
        for (const auto& [k, v] : vars) {
            out.append(k).push_back(L'=');
            out.append(v).push_back(0);
        }
        out.push_back(0);
        return out;
    }
};

// Each GPU process loads its own OpenMP runtime. A short host Engram gather
// otherwise wakes a whole-machine team per rank, which can spin between layers.
// Respect the caller's team and wait controls independently, including libomp's.
static void ds_rank_workers(ChildEnvironment& child, int world) {
    auto& vars = child.vars;
    const bool passive = !vars.count(L"KMP_BLOCKTIME") && !vars.count(L"KMP_LIBRARY") &&
        vars.try_emplace(L"OMP_WAIT_POLICY", L"PASSIVE").second;
    DWORD_PTR allowed = 0, system = 0;
    const int cpus = GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system) && allowed
        ? std::popcount(allowed) : 1;
    const int team = std::max(1, cpus / world);
    const bool sized = vars.try_emplace(L"OMP_NUM_THREADS", std::to_wstring(team)).second;
    RAD_INFO("process-per-card: DS1214 OpenMP per rank: team %s, wait %s",
             sized ? std::to_string(team).c_str() : "inherited",
             passive ? "PASSIVE" : "inherited");
}

namespace launch = brl::brt::ppc_launch;

static bool process_identity(HANDLE process, DWORD pid, launch::Process& out) {
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!pid || GetProcessId(process) != pid ||
        !GetProcessTimes(process, &created, &exited, &kernel, &user)) return false;
    out.pid = pid;
    out.created = (uint64_t{created.dwHighDateTime} << 32) | created.dwLowDateTime;
    return out.created.get() != 0;
}

// Read guards and the physical mask from the exact snapshot that creates
// the children. Reject an explicit invalid override instead of hashing a default.
struct BoundInputs {
    std::string mask, floor, process, limit, ring;

    bool read(const ChildEnvironment& env, double yaml, launch::Guards& g) {
        auto copy = [&](const char* name, std::string& value) {
            const auto it = env.vars.find(os::widen(name));
            if (it == env.vars.end()) return true;
            value = os::narrow(it->second);
            return !value.empty() && os::widen(value) == it->second;
        };
        if (!copy("HIP_VISIBLE_DEVICES", mask) || !copy(kEnvRamFloor, floor) ||
            !copy("BRILLIANCE_PIN_LIMIT_GIB", process) || !copy(kEnvPinLimit, limit) ||
            !copy(kEnvRingMib, ring)) return false;
        if (!ring.empty()) {
            unsigned n = 0;
            auto end = ring.data() + ring.size();
            auto result = std::from_chars(ring.data(), end, n);
            if (result.ec != std::errc{} || result.ptr != end || !n || n > 256) return false;
        }
        auto bytes = [](double gib, launch::U64& out) {
            if (!(gib > 0 && gib <= 1e6)) return false;
            out = static_cast<uint64_t>(gib * kGiB);
            return out.get() != 0;
        };
        auto parse = [&](const std::string& s, launch::U64& out) {
            if (s.empty()) return true;
            char* end = nullptr;
            const double gib = std::strtod(s.c_str(), &end);
            return end == s.data() + s.size() && bytes(gib, out);
        };
        const auto choice = choose_pin_limit(-1, 1, kPinMargin, process.c_str());
        if (choice.invalid || !parse(limit, g.env_limit) || !parse(floor, g.floor) ||
            (!(yaml <= 0) && !bytes(yaml, g.yaml_limit))) return false;
        g.process_override = choice.requested;
        g.floor = ram_floor(floor.c_str());
        return true;
    }
};

static bool bind_devices(launch::Descriptor& d, const MachineInfo& machine,
                         const std::vector<int>& phys, const Probe& pr, const char* process) {
    // The group may be permuted. pr now contains singleton addresses in rank order.
    for (size_t i = 0; i < phys.size(); ++i) {
        const CardInfo* match = nullptr;
        for (const auto& c : machine.cards) {
            if (c.bus != pr.buses[i]) continue;
            if (match || c.integrated || c.shared_from_formula || c.shared <= kPinMargin ||
                c.pci_slot < 0 || c.pci_slot > 31 || c.pci_function < 0 || c.pci_function > 7)
                return false;
            char bdf[16]{};
            std::snprintf(bdf, sizeof bdf, "0000:%02x:%02x.%x", static_cast<unsigned>(c.bus),
                          static_cast<unsigned>(c.pci_slot), static_cast<unsigned>(c.pci_function));
            if (pr.bdfs[i] != bdf) return false;
            match = &c;
        }
        if (!match) return false;
        const auto cap = one_process_cap(match->shared, 1, machine.ram_total, process);
        auto& row = d.ranks[i];
        if (cap <= 0 || !row.bdf.set(pr.bdfs[i])) return false;
        row.physical = static_cast<uint32_t>(phys[i]);
        row.shared = match->shared;
        row.cap = cap;
    }
    return true;
}

/* Preserve the ordinary self-launch. The private host always supplies the absolute
 * application name separately, including for paths with spaces or non-ASCII text.
 * The PPC startup records use only std handles, flags and cb.
 *
 * A CHILD INHERITS ITS THREE STANDARD HANDLES AND NOTHING ELSE (os/child_handles.h): the ones in
 * `si` when it says STARTF_USESTDHANDLES, this process's own otherwise. Inheriting everything gave
 * each rank every inheritable handle the supervisor held at that instant -- the earlier followers'
 * log files, the probe's pipe, whatever a library had open -- for as long as the rank lived. A rank
 * needs none of them: it finds the job's objects by name. A list that cannot be built fails the
 * launch (the error is left in GetLastError) rather than falling back to inheriting all. */
static BOOL launch_child(const std::string& exe, bool staged, std::string& cmd, DWORD flags,
                         STARTUPINFOA& si, PROCESS_INFORMATION& pi, const wchar_t* env) {
    os::ChildHandles hs;
    if (!hs.prepare((si.dwFlags & STARTF_USESTDHANDLES) != 0, si.hStdInput, si.hStdOutput, si.hStdError))
        return FALSE;
    flags |= hs.creation_flags();
    if (!staged) {
        STARTUPINFOEXA ex{};
        ex.StartupInfo = si;
        hs.fill(ex);
        return CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, hs.inherit(),
                              flags | (env ? CREATE_UNICODE_ENVIRONMENT : 0),
                              const_cast<wchar_t*>(env), nullptr, &ex.StartupInfo, &pi);
    }
    STARTUPINFOEXW wide{};
    wide.StartupInfo.dwFlags = si.dwFlags;
    hs.fill(wide);
    std::wstring line = os::widen(cmd);
    return CreateProcessW(os::widen(exe).c_str(), line.data(), nullptr, nullptr, hs.inherit(),
                          flags | CREATE_UNICODE_ENVIRONMENT, const_cast<wchar_t*>(env), nullptr,
                          &wide.StartupInfo, &pi);
}

/* Run `cmd` with stdout on a pipe; the whole exchange bounded by `ms`. A probe that does not answer
 * is NOT ended (it holds HIP on the cards): it is reported and left. */
static int run_probe(const std::string& exe, bool staged, uint32_t ms, Probe* out, const wchar_t* env) {
    /* Neither end is inheritable: launch_child gives the probe a copy of the write end for that one
     * launch, so no other child started meanwhile can hold the pipe open past the probe's exit. */
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, nullptr, 0)) return RAD_E_STATE;
    std::string cmd = quote_arg(exe) + " " + kFlagProbe;
    STARTUPINFOA si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi{};
    const BOOL ok = launch_child(exe, staged, cmd, 0, si, pi, env);
    CloseHandle(wr);
    if (!ok) {
        CloseHandle(rd);
        RAD_ERR("process-per-card: the device probe could not be started (error %lu)", GetLastError());
        return RAD_E_STATE;
    }
    std::string text;
    const auto t0 = std::chrono::steady_clock::now();
    bool done = false;
    while (!done) {
        DWORD avail = 0;
        if (PeekNamedPipe(rd, nullptr, 0, nullptr, &avail, nullptr) && avail) {
            char buf[4096];
            DWORD n = 0;
            if (ReadFile(rd, buf, std::min<DWORD>(avail, sizeof buf), &n, nullptr) && n) text.append(buf, n);
        } else if (WaitForSingleObject(pi.hProcess, 20) == WAIT_OBJECT_0) {
            /* Drain what is left. */
            char buf[4096];
            DWORD n = 0;
            while (PeekNamedPipe(rd, nullptr, 0, nullptr, &avail, nullptr) && avail &&
                   ReadFile(rd, buf, std::min<DWORD>(avail, sizeof buf), &n, nullptr) && n)
                text.append(buf, n);
            done = true;
        }
        if (!done && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(ms)) break;
    }
    CloseHandle(rd);
    if (!done)
        RAD_WARN("process-per-card: the device probe (pid %lu) did not exit in %.0f s; it is left running "
                 "(it holds HIP, and nothing here ends a process on the cards)", pi.dwProcessId, ms / 1000.0);
    DWORD code = 1;
    const bool failed = staged && (!done || !GetExitCodeProcess(pi.hProcess, &code) || code != 0);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (failed) {
        RAD_ERR("process-per-card: staged probe did not exit successfully");
        return RAD_E_DEVICE;
    }
    const int s = staged ? parse_staged_probe(text, out) : parse_probe(text, out);
    if (s < 0 && staged) {
        RAD_ERR("process-per-card: staged probe requires unique ordinals and complete domain-zero "
                "PCI addresses from dev_pci_address matching distinct reported buses");
    } else if (s < 0) {
        RAD_ERR("process-per-card: the device probe named no usable card (it printed: %s)",
                text.empty() ? "nothing" : text.c_str());
    }
    return s;
}

/* ------------------------------------------------------------------ the watch */

JobResult watch_job(const std::vector<void*>& procs, Ctl* ctl, const Policy& p,
                    const std::function<void(const char* phase)>& tick) {
    JobResult r;
    const int n = (int)procs.size();
    r.codes.assign((size_t)n, 259u);
    if (r.codes.empty()) {
        r.end = JobEnd::LaunchFailed;
        return r;
    }
    std::vector<bool> gone((size_t)n, false);
    int left = n;
    enum { kServing, kStopping, kAborting } phase = kServing;
    auto deadline = std::chrono::steady_clock::time_point::max();
    bool leader_failed = false, follower_failed = false, stop_seen = false;
    auto enter = [&](int ph, uint32_t grace) {
        if (phase >= ph) return;
        phase = (decltype(phase))ph;
        deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(grace);
    };
    while (left > 0) {
        std::vector<HANDLE> live;
        std::vector<int> idx;
        for (int k = 0; k < n; ++k)
            if (!gone[(size_t)k]) { live.push_back((HANDLE)procs[(size_t)k]); idx.push_back(k); }
        const DWORD w = WaitForMultipleObjects((DWORD)live.size(), live.data(), FALSE, p.tick_ms);
        if (w >= WAIT_OBJECT_0 && w < WAIT_OBJECT_0 + live.size()) {
            const int k = idx[w - WAIT_OBJECT_0];
            DWORD code = 1;
            GetExitCodeProcess(live[w - WAIT_OBJECT_0], &code);
            gone[(size_t)k] = true;
            --left;
            r.codes[(size_t)k] = code;
            if (ctl && ctl->on()) {
                ctl->header()->rank[k].exit_code.store((int32_t)code);
                ctl->ledger_clear_rank(k);
            }
            if (r.first < 0) { r.first = k; r.first_code = code; }
            if (code != 0) {
                (k == 0 ? leader_failed : follower_failed) = true;
                if (ctl && ctl->on() && !ctl->aborted())
                    ctl->set_abort(k, code == 3 || code > 255 ? kAbortRankDied : kAbortRankError);
                enter(kAborting, p.abort_grace_ms);
            } else if (p.plan_only && k != 0) {
                /* ppc7: a --plan-only follower stops after its admitted plan; the leader follows. */
            } else if (k == 0 || (ctl && ctl->on() && ctl->stopped())) {
                /* The leader drained and told the followers (a follower may be reaped first). */
                enter(kStopping, p.stop_grace_ms);
            } else if (phase == kServing) {
                /* A follower that leaves while its leader serves is a failure of the job. */
                follower_failed = true;
                if (ctl && ctl->on() && !ctl->aborted()) ctl->set_abort(k, kAbortRankError);
                enter(kAborting, p.abort_grace_ms);
            }
            continue;
        }
        if (ctl && ctl->on()) {
            if (ctl->aborted()) enter(kAborting, p.abort_grace_ms);
            if (!stop_seen && link_stop_requested()) stop_seen = true;
        }
        if (tick) tick(phase == kServing ? "serving" : phase == kStopping ? "stopping" : "aborting");
        if (std::chrono::steady_clock::now() > deadline) {
            /* ppc5: a stop not obeyed within its grace becomes the abort, with the abort's grace,
             * before anything else (life.h); past that, after_watch's last resort. */
            if (phase == kStopping) {
                if (ctl && ctl->on()) ctl->set_abort(-1, kAbortStopTimeout);
                enter(kAborting, p.abort_grace_ms);
                continue;
            }
            break;   /* the grace has passed */
        }
    }
    for (int k = 0; k < n; ++k)
        if (!gone[(size_t)k]) r.lingering.push_back(k);
    if (!r.lingering.empty()) r.end = JobEnd::Lingering;
    else if (leader_failed) r.end = JobEnd::LeaderFailed;
    else if (follower_failed) r.end = JobEnd::RankFailed;
    else r.end = stop_seen ? JobEnd::Stopped : JobEnd::Clean;
    r.plan_only = p.plan_only && r.end == JobEnd::Clean;
    r.exit_code = r.end == JobEnd::Clean || r.end == JobEnd::Stopped ? (int)r.codes[0]
                : r.end == JobEnd::Lingering ? 3 : 1;
    if (r.end == JobEnd::LeaderFailed && r.codes[0] != 0 && r.codes[0] != 259u) r.exit_code = (int)r.codes[0];
    return r;
}

/* ------------------------------------------------------------------ the supervisor */

namespace {
/* The job's Ctl for os::on_terminate's function, which Windows' control thread or the service's
 * handler thread calls: held in a StopSlot, so the stop cannot reach a Ctl that supervise_impl is
 * tearing down (it was a bare pointer, read with no lock while ~Ctl closed the stop event). */
StopSlot<Ctl> g_sup_stop;
void on_service_stop(int) { (void)g_sup_stop.request_stop(); }

std::string self_exe() {
    char p[MAX_PATH * 2];
    const DWORD n = GetModuleFileNameA(nullptr, p, (DWORD)sizeof p);
    return std::string(p, n);
}

/* Where followers' logs go: BRILLIANCE_PPC_LOG, else beside the supervisor's stdout file (its name
 * without the extension), else radiance-ppc-<job> in the working directory. */
std::string log_base(const std::string& job) {
    if (const char* e = std::getenv(kEnvLogBase); e && *e) return e;
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    if (h && h != INVALID_HANDLE_VALUE && GetFileType(h) == FILE_TYPE_DISK) {
        char p[MAX_PATH * 2];
        const DWORD n = GetFinalPathNameByHandleA(h, p, (DWORD)sizeof p, FILE_NAME_NORMALIZED);
        if (n > 0 && n < sizeof p) {
            std::string s(p, n);
            if (s.rfind("\\\\?\\", 0) == 0) s = s.substr(4);
            const size_t slash = s.find_last_of("\\/");
            const size_t dot = s.find_last_of('.');
            if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) s.resize(dot);
            return s;
        }
    }
    return "radiance-ppc-" + job;
}

}  /* namespace */

static int supervise_impl(int argc, char** argv, const Config& cfg, const std::string& config_path,
                          bool staged, StagedBinding* binding = nullptr) {
    const int world = cfg.tp;
    const auto no = config_refusals(cfg);
    if (!no.empty()) {
        for (const std::string& w : no) RAD_ERR("process-per-card: %s", w.c_str());
        RAD_ERR("process-per-card: %zu setting(s) in %s are refused; change them or set process-per-card: "
                "false (or BRILLIANCE_PPC=0)", no.size(), config_path.c_str());
        return 2;
    }
    if (!binding && (cfg.draft_coupling || cfg.draft_verify_traversal ||
                     brl::brt::ppc_identity::detail::requires_binding(cfg))) {
        RAD_ERR("process-per-card: DS1214 expert profile, drafting or FP8 requires the bound supervisor%s",
                cfg.n_spec > 0 && cfg.draft_hybrid ? "; it takes a drafting profile only with draft-hybrid: off" : "");
        return 2;
    }
    const char* dev = std::getenv("BRILLIANCE_DEVICE");
    const bool host = dev && !std::strcmp(dev, "host");

    std::string sibling;
    if (staged) {
        // exe_dir() can fall back to ".". Never search the working directory or PATH.
        const std::string self = os::exe_path();
        const auto slash = self.find_last_of("\\/");
        if (slash == std::string::npos || (dev && *dev)) {
            RAD_ERR("process-per-card: staged supervisor needs its image path and GPU ranks");
            return 2;
        }
        // One GPU image for ordinary commands and ranks. Resolve only the
        // packaged runtime\brt supervisor's own installation, never PATH.
        const auto parent = self.substr(0, slash);
        constexpr std::string_view suffix = "\\runtime\\brt";
        if (parent.size() <= suffix.size() ||
            _stricmp(parent.c_str() + parent.size() - suffix.size(), suffix.data())) {
            RAD_ERR("process-per-card: expected supervisor under runtime/brt");
            return 2;
        }
        const std::string dir = parent.substr(0, parent.size() - suffix.size()) + "\\bin";
        sibling = dir + "\\radiance.exe";
        const DWORD d = GetFileAttributesW(os::widen(dir).c_str());
        const DWORD f = GetFileAttributesW(os::widen(sibling).c_str());
        if (d == INVALID_FILE_ATTRIBUTES || !(d & FILE_ATTRIBUTE_DIRECTORY) || (d & FILE_ATTRIBUTE_REPARSE_POINT) ||
            f == INVALID_FILE_ATTRIBUTES || (f & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
            RAD_ERR("process-per-card: required sibling bin/radiance.exe is unavailable or redirected");
            return 2;
        }
    }

    /* The cards, in rank order, as the unrestricted runtime numbers them. */
    std::vector<int> phys;
    Probe pr;
    const auto& buses = pr.buses;
    ChildEnvironment inherited;
    namespace id = brl::brt::ppc_identity::detail;
    const auto model_path = id::path(cfg.model, true);
    const auto model_leaf = id::leaf(model_path);
    const bool ds_workers = !host && (world == 2 || world == 4) &&
        (id::equal(model_leaf, id::kModel) || id::equal(model_leaf, id::kBakonModel));
    const bool private_env = staged || ds_workers;
    if (private_env && !inherited.capture()) {
        RAD_ERR("process-per-card: could not freeze the launch environment");
        return 1;
    }
    const auto selector = inherited.vars.find(L"BRL_BRT_PPC_BOUND");
    if (staged && (binding ? selector == inherited.vars.end() || selector->second != L"1"
                           : selector != inherited.vars.end())) {
        RAD_ERR("process-per-card: invalid or changed BRL_BRT_PPC_BOUND");
        return 2;
    }

    Ctl ctl;
    std::string job;
    BoundInputs inputs;
    launch::Descriptor descriptor{};
    auto create_control = [&] {
        job = make_job_id(GetCurrentProcessId(), GetTickCount64());
        int64_t ring = kDefaultRingBytes;
        const char* e = binding ? inputs.ring.c_str() : std::getenv(kEnvRingMib);
        if (e && *e) {
            const long long v = std::atoll(e);
            if (v >= 1 && v <= 256) ring = v * kMiB;
        }
        return ctl.create(job, world, ring, GetTickCount64()) >= 0;
    };
    if (binding) {
        if (!staged || (world != 2 && world != 4) ||
            inherited.vars.count(L"BRL_BRT_PPC_GENERATION") ||
            !inputs.read(inherited, cfg.ppc_pin_limit_gib, descriptor.budget.guards)) {
            RAD_ERR("process-per-card: invalid bound launch inputs or inherited BRL_BRT_PPC_GENERATION");
            return 2;
        }
        // Prepare the bound launch with its generation. Hardware probes
        // have no rank, control mapping or IDENT role.
        if (!create_control() || !ctl.header()->generation || !descriptor.job.set(job) ||
            !process_identity(GetCurrentProcess(), GetCurrentProcessId(), descriptor.supervisor)) return 1;
        descriptor.implementation = launch::kBrilliance;
        if (!inherited.vars.try_emplace(L"BRL_BRT_RANK_RUNTIME", L"brt-3").second) {
            RAD_ERR("process-per-card: inherited rank runtime identity");
            return 2;
        }
        descriptor.world = static_cast<uint32_t>(world);
        descriptor.generation = ctl.header()->generation;
        inherited.vars[L"BRL_BRT_PPC_GENERATION"] = std::to_wstring(ctl.header()->generation);
        // Freeze the engine's mailbox default before IDENT. The rank watchdog
        // also consults LAST_RESORT independently of the supervisor.
        auto& sections = inherited.vars[L"BRILLIANCE_MAILBOX_SECTIONS"];
        if (sections.empty()) sections = L"1";
        inherited.vars[L"BRILLIANCE_PPC_LAST_RESORT"] = L"off";
    }
    auto probe_env = inherited;
    if (binding) {
        probe_env.vars.erase(L"BRL_BRT_PPC_BOUND");
        probe_env.vars.erase(L"BRL_BRT_PPC_GENERATION");
    }
    const auto group_env = probe_env.block();
    if (binding && !binding->prepare(sibling, inherited.block())) {
        RAD_ERR("process-per-card: bound input or image identity unavailable");
        return 1;
    }
    const char* const mask = binding ? inputs.mask.c_str() : std::getenv("HIP_VISIBLE_DEVICES");
    if (!host) {
        if (run_probe(staged ? sibling : self_exe(), staged,
                      env_ms("BRILLIANCE_PROBE_TIMEOUT_MS", 60000), &pr, staged ? group_env.data() : nullptr) < 0) return 1;
        if ((int)pr.cards.size() < world) {
            const char* hv = mask;
            RAD_ERR("process-per-card: tp %d needs %d cards; %zu are usable%s%s%s", world, world, pr.cards.size(),
                    hv && *hv ? " (HIP_VISIBLE_DEVICES=" : "", hv && *hv ? hv : "", hv && *hv ? ")" : "");
            return 1;
        }
        pr.cards.resize((size_t)world);
        if (!pr.buses.empty()) pr.buses.resize(pr.cards.size());
        if (!pr.bdfs.empty()) pr.bdfs.resize(pr.cards.size());
        std::string why;
        phys = physical_cards(pr.cards, pr.total, mask, &why);
        if (phys.empty()) { RAD_ERR("process-per-card: %s", why.c_str()); return 1; }
        // On Windows a masked HIP inventory can be in hardware order even when
        // the requested list is a permutation. Match each singleton view against
        // the group exactly once before using a PCI address for a rank.
        if (staged) {
            bool seen[256]{};
            for (int d : phys) {
                if (d < 0 || d > 255 || seen[d]) {
                    RAD_ERR("process-per-card: invalid or duplicate staged physical ordinal %d", d);
                    return 1;
                }
                seen[d] = true;
            }
            auto pending = pr.bdfs;
            for (int r = 0; r < world; ++r) {
                auto one = probe_env;
                one.vars[L"HIP_VISIBLE_DEVICES"] = std::to_wstring(phys[r]);
                const auto block = one.block();
                Probe rank;
                if (run_probe(sibling, true, env_ms("BRILLIANCE_PROBE_TIMEOUT_MS", 60000),
                              &rank, block.data()) < 0 || rank.total != 1 || rank.cards.size() != 1)
                    return 1;
                auto it = std::find(pending.begin(), pending.end(), rank.bdfs[0]);
                if (it == pending.end()) {
                    RAD_ERR("process-per-card: rank %d is missing or duplicated in the group probe", r);
                    return 1;
                }
                it->clear();
                pr.bdfs[r] = rank.bdfs[0];
                pr.buses[r] = rank.buses[0];
            }
        }
    }

    /* Memory: the floor, the cards' budgets and the job pin limit. */
    std::string fs;
    const int64_t floor = ram_floor(binding ? inputs.floor.c_str() : std::getenv(kEnvRamFloor), &fs);
    if (!fs.empty()) RAD_INFO("process-per-card: %s", fs.c_str());
    MachineInfo mi;
    const int machine_status = machine_read(&mi);
    int64_t budget = -1;
    for (const CardInfo& c : mi.cards)
        if (!c.integrated && c.shared > 0 && (budget < 0 || c.shared < budget)) budget = c.shared;
    /* Each rank's own cap, as its runtime will set it (core/device/pin_cap.h); 0 is no room. */
    const char* process = binding ? inputs.process.c_str() : std::getenv("BRILLIANCE_PIN_LIMIT_GIB");
    const int64_t cap1 = host ? -1 : one_process_cap(budget, 1, mi.ram_total, process);
    if (binding && (machine_status < 0 || mi.ram_avail <= floor || budget <= kPinMargin ||
                    cap1 <= 0 || cap1 > INT64_MAX / world ||
                    !bind_devices(descriptor, mi, phys, pr, process))) {
        RAD_ERR("process-per-card: missing or ambiguous bound PCI identity or memory budget");
        return 1;
    }
    PinLimitIn pli;
    pli.unbounded_caps = host;
    pli.yaml_gib = cfg.ppc_pin_limit_gib;
    pli.env = binding ? inputs.limit.c_str() : std::getenv(kEnvPinLimit);
    pli.sum_caps = cap1 >= 0 ? (int64_t)world * cap1 : -1;
    pli.avail = mi.ram_avail;
    pli.floor = floor;
    pli.pageable = kLeaderMisc + (int64_t)(world - 1) * kFollowerMisc;
    const PinLimit pl = resolve_pin_limit(pli);
    if (pl.bytes < 0) {
        RAD_ERR("process-per-card: %s; cannot establish the job pin limit", pl.warn.c_str());
        return 1;
    }
    if (!pl.warn.empty()) RAD_WARN("process-per-card: %s", pl.warn.c_str());
    if (mi.ram_avail >= 0 && mi.ram_avail - floor < pli.pageable) {
        RAD_ERR("process-per-card: %s of RAM is available; the %d processes' own allowances (%s) would not "
                "stay above the %s floor", gib_text(mi.ram_avail).c_str(), world, gib_text(pli.pageable).c_str(),
                gib_text(floor).c_str());
        return 1;
    }

    /* A job limit of 0 is no room: every rank registers mailbox sections and pins pools, and the
     * ledger would refuse each one after the ranks had started. Refuse it now, by name. */
    if (pl.bytes == 0) {
        const std::string why =
            pl.source != "default" ? pl.source + " is 0"
            : cap1 == 0 ? "each card's " + gib_text(budget) + " shared-memory budget leaves nothing above the " +
                              gib_text(kPinMargin) + " margin"
                        : gib_text(mi.ram_avail) + " of RAM is available, which leaves nothing above the " +
                              gib_text(floor) + " floor and the processes' own allowances (" +
                              gib_text(pli.pageable) + ")";
        RAD_ERR("process-per-card: the job may pin no host memory: %s", why.c_str());
        return 1;
    }

    /* The job's section, events and ledger, before any rank can look for them. */
    if (!binding && !create_control()) return 1;
    if (binding) {
        auto& b = descriptor.budget;
        b.available = mi.ram_avail;
        b.shared_min = budget;  // preserve the supervisor's all-discrete minimum
        b.projected_cap = cap1;
        b.job_limit = pl.bytes;
        if (!launch::detail::budget_ok(b, descriptor.world.get())) {
            RAD_ERR("process-per-card: bound limits disagree with admission");
            return 1;
        }
    }
    ctl.ledger_set_limit(pl.bytes);   /* -1: none; never 0 here (refused above) */
    ctl.ledger()->floor.store(floor);
    g_sup_stop.set(&ctl);
    struct Detach {
        ~Detach() { g_sup_stop.clear(); }   /* before ~Ctl: declared after it, so destroyed first */
    } detach;

    /* Ctrl-C and Ctrl-Break are the leader's (it drains, then stops the followers); a service stop
     * or the console's closing becomes the job's stop event. Order matters: Windows calls the
     * handler registered last first, so the shield (registered after os::on_terminate's handler)
     * answers Ctrl-C and Ctrl-Break, and on_terminate's sees only a close, log-off or shut-down. */
    os::on_terminate(on_service_stop);
    shield_console_interrupt();

    const auto vmm = inherited.vars.find(L"BRILLIANCE_VMM");
    const bool vmm_set = binding ? vmm != inherited.vars.end() && !vmm->second.empty()
                                : std::getenv("BRILLIANCE_VMM") && *std::getenv("BRILLIANCE_VMM");
    const std::string base = log_base(job);
    const std::string exe = staged ? sibling : self_exe();
    std::vector<void*> procs;
    std::vector<HANDLE> threads;
    std::string said;
    std::vector<std::wstring> prepared;
    if (private_env) {
        if (ds_workers) ds_rank_workers(inherited, world);
        for (int r = 0; r < world; ++r) {
            auto child = inherited;
            child.vars[L"HIP_VISIBLE_DEVICES"] = std::to_wstring(phys[r]);
            if (!vmm_set) child.vars[L"BRILLIANCE_VMM"] = L"0";
            child.vars[os::widen(kEnvJob)] = os::widen(job);
            child.vars[os::widen(kEnvRank)] = std::to_wstring(r);
            child.vars[os::widen(kEnvWorld)] = std::to_wstring(world);
            child.vars[os::widen(kEnvSupervisor)] = std::to_wstring(GetCurrentProcessId());
            prepared.push_back(child.block());
        }
    }
    const auto blocks = std::move(prepared);
    if (binding && !binding->freeze(blocks)) {
        RAD_ERR("process-per-card: inconsistent bound child settings or file identity");
        return 1;
    }

    // Nothing can allocate between successful creation and owning both handles.
    procs.reserve(world);
    threads.reserve(world);
    struct Handles {
        std::vector<void*>& processes;
        std::vector<HANDLE>& threads;
        HANDLE job, stop;
        ~Handles() {
            for (auto h : processes) CloseHandle(h);
            for (auto h : threads) CloseHandle(h);
            if (job) CloseHandle(job);
            if (stop) CloseHandle(stop);
        }
    } handles{procs, threads, nullptr, nullptr};
    HANDLE jobh = handles.job = CreateJobObjectA(nullptr, nullptr);  // no kill-on-close
    if (binding) {
        handles.stop = OpenEventA(SYNCHRONIZE, FALSE, object_name(job, "stop").c_str());
        if (!jobh || !handles.stop) {
            RAD_ERR("process-per-card: cannot guard the bound job");
            return 1;
        }
    }
    int failed_at = -1;
    for (int r = 0; r < world; ++r) try {
        if (!private_env) {
            if (!host) SetEnvironmentVariableA("HIP_VISIBLE_DEVICES", std::to_string(phys[(size_t)r]).c_str());
            if (!vmm_set && !host) SetEnvironmentVariableA("BRILLIANCE_VMM", "0");
            SetEnvironmentVariableA(kEnvJob, job.c_str());
            SetEnvironmentVariableA(kEnvRank, std::to_string(r).c_str());
            SetEnvironmentVariableA(kEnvWorld, std::to_string(world).c_str());
            SetEnvironmentVariableA(kEnvSupervisor, std::to_string(GetCurrentProcessId()).c_str());
        }
        STARTUPINFOA si{};
        si.cb = sizeof si;
        std::string lp;
        /* A FOLLOWER'S LOG IS OPEN HERE ONLY UNTIL THE FOLLOWER HAS IT. The supervisor never writes
         * to it, so its handle is closed as soon as the launch returns, and it is not inheritable:
         * launch_child passes the rank a copy made for that one launch. Kept open for the life of
         * the job, each log was also inherited by every rank started after it. The leader (rank 0)
         * writes where the supervisor does and gets the supervisor's own standard handles. */
        struct Log {
            HANDLE h = INVALID_HANDLE_VALUE;
            ~Log() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
        } log;
        if (r > 0) {
            lp = rank_log_path(base, r);
            HANDLE lf = log.h = CreateFileA(lp.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                            nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (lf == INVALID_HANDLE_VALUE) {
                RAD_ERR("process-per-card: could not open rank %d's log %s (error %lu)", r, lp.c_str(), GetLastError());
                failed_at = r;
                break;
            }
            si.dwFlags = STARTF_USESTDHANDLES;
            si.hStdOutput = lf;
            si.hStdError = lf;
            si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        }
        std::string cmd = child_cmdline(exe, argc, argv, r);
        PROCESS_INFORMATION pi{};
        const char* fail = std::getenv("BRILLIANCE_TEST_PPC_FAIL_LAUNCH");
        const bool test_fail = fail && *fail && std::atoi(fail) == r;
        if (test_fail || !launch_child(exe, staged, cmd, CREATE_SUSPENDED, si, pi,
                                       private_env ? blocks[r].data() : nullptr)) {
            RAD_ERR("process-per-card: could not start rank %d (%s)", r,
                    test_fail ? "BRILLIANCE_TEST_PPC_FAIL_LAUNCH" : ("error " + std::to_string(GetLastError())).c_str());
            failed_at = r;
            break;
        }
        procs.push_back(pi.hProcess);
        threads.push_back(pi.hThread);
        const bool assigned = jobh && AssignProcessToJobObject(jobh, pi.hProcess);
        ctl.header()->rank[r].pid.store(pi.dwProcessId);
        if (binding) {
            if (!assigned || !process_identity(pi.hProcess, pi.dwProcessId, descriptor.ranks[r].process)) {
                RAD_ERR("process-per-card: cannot bind suspended rank %d (pid %lu)", r, pi.dwProcessId);
                failed_at = r;
                break;
            }
        } else {
            ResumeThread(pi.hThread);
        }
        said += (said.empty() ? "" : "; ") + std::string("rank ") + std::to_string(r) + " pid " +
                std::to_string(pi.dwProcessId) +
                (host ? std::string(" (host backend)")
                      : " card " + std::to_string(phys[(size_t)r]) +
                            (buses.size() > (size_t)r ? " bus " + std::to_string(buses[(size_t)r]) : std::string())) +
                (r ? ", log " + lp : std::string(", log: this console"));
    } catch (...) {
        if (!binding) throw;
        failed_at = r;
        break;
    }
    if (binding) {
        auto publish = [&] {
            if (!binding->identities(descriptor.ids) ||
                launch::seal(descriptor, ctl.layout()) != launch::Error::Ok) return false;
            for (HANDLE proc : procs)
                if (WaitForSingleObject(proc, 0) != WAIT_TIMEOUT) return false;
            if (WaitForSingleObject(handles.stop, 0) != WAIT_TIMEOUT ||
                launch::publish(ctl, descriptor) != launch::Error::Ok) return false;
            std::fprintf(stderr, "brt-bound job=%s gen=%llu published world=%d\n",
                         descriptor.job.bytes.data(),
                         static_cast<unsigned long long>(descriptor.generation.get()), world);
            std::fflush(stderr);
            return true;
        };
        auto fault = [&]() noexcept { ctl.set_abort(-1, kAbortLaunch); };
        auto resume = [&](size_t r) noexcept {
            const DWORD count = ResumeThread(threads[r]);
            if (count == 1) return true;
            fault();
            // Retry a failed API call once in fault. Never decrement another
            // owner's suspension count. watch_job reports any lingering PID.
            if (count == DWORD(-1)) (void)ResumeThread(threads[r]);
            return false;
        };
        if (!brl::brt::release_ranks(threads.size(), static_cast<size_t>(world), failed_at < 0,
                                     publish, fault, resume)) {
            RAD_ERR("process-per-card: bound staging, publication or resume failed");
            if (failed_at < 0) failed_at = world;
        }
    }
    if (!private_env) {
        for (const char* v : { kEnvJob, kEnvRank, kEnvWorld, kEnvSupervisor }) SetEnvironmentVariableA(v, nullptr);
        if (!vmm_set && !host) SetEnvironmentVariableA("BRILLIANCE_VMM", nullptr);
        if (!host) SetEnvironmentVariableA("HIP_VISIBLE_DEVICES", nullptr);
    }

    if (!binding || failed_at < 0)
        RAD_INFO("process-per-card: job %s, %d processes (%s); rank 0 serves", job.c_str(), world, said.c_str());
    RAD_INFO("process-per-card: each process may pin %s (its one card's budget less 2 GiB); the job may pin %s "
             "(%s), the host keeps a %s floor", cap1 >= 0 ? gib_text(cap1).c_str() : "an unknown amount",
             pl.bytes > 0 ? gib_text(pl.bytes).c_str() : "what its ranks may", pl.source.c_str(),
             gib_text(floor).c_str());

    /* ppc5's end of the job (life.h): the fault record, the last resort for a rank past its grace. */
    LastResortIn lri;
    lri.procs = procs;
    lri.jobs.assign(procs.size(), (void*)jobh);
    lri.ctl = &ctl;
    lri.enabled = !binding && last_resort_enabled();
    lri.stacks_base = base;
    for (int r = 0; r < (int)procs.size(); ++r)
        lri.cards.push_back(host ? std::string("the host (rank ") + std::to_string(r) + ")"
                                 : "HIP device " + std::to_string(phys[(size_t)r]) +
                                       (buses.size() > (size_t)r ? " (bus " + std::to_string(buses[(size_t)r]) + ")"
                                                                  : std::string()));
    JobResult jr;
    Policy pol = policy_from_env();
    pol.plan_only = cfg.plan_only;
    if (failed_at >= 0) {
        /* The ranks already started leave by themselves on the abort; none is ended from here. */
        ctl.set_abort(-1, kAbortLaunch);
        // A missing first child leaves no leader exit code for watch_job to read.
        if (procs.empty()) jr.end = JobEnd::LaunchFailed;
        else jr = watch_job(procs, &ctl, pol);
        (void)after_watch(&jr, lri);
        if (jr.end != JobEnd::Lingering) { jr.end = JobEnd::LaunchFailed; jr.exit_code = 1; }
    } else {
        jr = watch_job(procs, &ctl, pol);
        (void)after_watch(&jr, lri);
    }
    if (jr.end != JobEnd::Clean) jr.plan_only = false;   /* after_watch may have changed the end */
    const bool bad = jr.end != JobEnd::Clean && jr.end != JobEnd::Stopped;
    if (bad) RAD_ERR("process-per-card: the job ended: %s", job_result_text(jr).c_str());
    else RAD_INFO("process-per-card: the job ended: %s", job_result_text(jr).c_str());
    for (int k : jr.lingering)
        RAD_ERR("process-per-card: rank %d (pid %u, state %s, consumed frame %llu) is still running after its "
                "grace; it is left for the operator", k, (unsigned)ctl.header()->rank[k].pid.load(),
                rank_state_name(ctl.header()->rank[k].state.load()),
                (unsigned long long)ctl.status(k)->consumed_seq.load());
    return jr.exit_code;
}

int supervise(int argc, char** argv, const Config& cfg, const std::string& config_path) {
    return supervise_impl(argc, argv, cfg, config_path, false);
}

#if !defined(RAD_HAVE_HIP)
int supervise_staged(int argc, char** argv, const Config& cfg, const std::string& config_path,
                     StagedBinding* binding) {
    return supervise_impl(argc, argv, cfg, config_path, true, binding);
}
#endif

#else   /* !_WIN32 */

int machine_read(MachineInfo*) { return RAD_E_UNSUPPORTED; }
int machine_report_main(bool, FILE*) { return 1; }
int probe_main() { return 1; }
JobResult watch_job(const std::vector<void*>&, Ctl*, const Policy&, const std::function<void(const char*)>&) {
    JobResult r;
    r.end = JobEnd::LaunchFailed;
    return r;
}
int supervise(int, char**, const Config&, const std::string&) {
    RAD_ERR("process-per-card is a Windows feature");
    return 2;
}

#endif

}  /* namespace ppc */
}  /* namespace rad */
