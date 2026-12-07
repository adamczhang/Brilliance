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
#include "ppc/ctl.h"
#include "ppc/life.h"
#include "engine.h"
#include "device/device.h"
#include "rad_internal.h"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winternl.h>
#include <d3dkmthk.h>
#include <dxgi1_4.h>
#include "os/os.h"
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "gdi32.lib")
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

int parse_probe(const std::string& text, Probe* out) {
    *out = Probe{};
    const size_t at = text.find("ppc-probe ");
    if (at == std::string::npos) return RAD_E_DEVICE;
    const std::string line = text.substr(at, text.find('\n', at) - at);
    int t = 0;
    if (std::sscanf(line.c_str(), "ppc-probe total=%d", &t) != 1 || t < 0) return RAD_E_DEVICE;
    out->total = t;
    bool ok = true;
    if (const size_t c = line.find(" cards="); c != std::string::npos) out->cards = int_list(line.c_str() + c + 7, &ok);
    if (!ok) return RAD_E_DEVICE;
    if (const size_t b = line.find(" buses="); b != std::string::npos) {
        out->buses = int_list(line.c_str() + b + 7, &ok);
        if (!ok || out->buses.size() != out->cards.size()) out->buses.clear();
    }
    if (const size_t g = line.find(" budget="); g != std::string::npos)
        out->budget = std::strtoll(line.c_str() + g + 8, nullptr, 10);
    return out->cards.empty() ? RAD_E_DEVICE : RAD_OK;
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
        if (job_limit > 0) ppc = std::min(ppc, job_limit);
        v += (v.empty() ? "" : "; ") + std::to_string(k) + " cards: ";
        if (ppc > one + 4 * kGiB)
            v += "one process if the profile pins up to " + gib_text(one) + ", else process-per-card (up to " +
                 gib_text(ppc) + " in all)";
        else
            v += "one process (process-per-card adds no pinned room: " + gib_text(ppc) + " against " +
                 gib_text(one) + ")";
    }
    a.verdict = v;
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
         (a.job_limit > 0 ? " and the job pin limit " + gib_text(a.job_limit) : std::string()) + "\n";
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

std::string machine_report_json(const MachineInfo& m, const Advice& a) {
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
         ",\"job_limit\":" + std::to_string(a.job_limit) + ",\"recommendation\":" + json_str(a.verdict) + "}\n";
    return s;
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
    if (c.draft_coupling || c.draft_verify_traversal)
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

/* WDDM's own rule for the shared budget when DXGI states none (hipnative.cpp, pin_limit_locked). */
static int64_t wddm_shared(int64_t total) {
    return total > 0 ? std::min(total / 5 * 4, std::max(total - ((int64_t)16 << 30), total / 2)) : -1;
}

static int adapter_bus(LUID luid) {
    D3DKMT_OPENADAPTERFROMLUID o{};
    o.AdapterLuid = luid;
    if (D3DKMTOpenAdapterFromLuid(&o) != 0) return -1;
    D3DKMT_ADAPTERADDRESS a{};
    D3DKMT_QUERYADAPTERINFO q{};
    q.hAdapter = o.hAdapter;
    q.Type = KMTQAITYPE_ADAPTERADDRESS;
    q.pPrivateDriverData = &a;
    q.PrivateDriverDataSize = sizeof a;
    const bool ok = D3DKMTQueryAdapterInfo(&q) == 0 && a.BusNumber != ~0u;
    D3DKMT_CLOSEADAPTER c{ o.hAdapter };
    (void)D3DKMTCloseAdapter(&c);
    return ok ? (int)(a.BusNumber & 0xff) : -1;
}

int machine_read(MachineInfo* out) {
    *out = MachineInfo{};
    const os::MemInfo mi = os::mem_info();
    out->ram_total = mi.total;
    out->ram_avail = mi.avail;
    IDXGIFactory1* f = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**)&f)) || !f) return RAD_E_DEVICE;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* a1 = nullptr;
        if (f->EnumAdapters1(i, &a1) == DXGI_ERROR_NOT_FOUND) break;
        if (!a1) break;
        DXGI_ADAPTER_DESC1 d{};
        if (FAILED(a1->GetDesc1(&d)) || (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) { a1->Release(); continue; }
        CardInfo c;
        char name[256];
        WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, name, sizeof name, nullptr, nullptr);
        c.name = name;
        c.vram = (int64_t)d.DedicatedVideoMemory;
        c.vendor = d.VendorId;
        c.device = d.DeviceId;
        c.luid = (uint64_t)d.AdapterLuid.LowPart | ((uint64_t)(uint32_t)d.AdapterLuid.HighPart << 32);
        /* An integrated GPU carves a little dedicated memory out of RAM (512 MiB on the test machine's). */
        c.integrated = c.vram < 2 * kGiB;
        IDXGIAdapter3* a3 = nullptr;
        if (SUCCEEDED(a1->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&a3)) && a3) {
            DXGI_QUERY_VIDEO_MEMORY_INFO q{};
            if (SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &q)) && q.Budget)
                c.shared = (int64_t)q.Budget;
            a3->Release();
        }
        if (c.shared <= 0) {
            c.shared = wddm_shared(mi.total);
            c.shared_from_formula = true;
        }
        c.bus = adapter_bus(d.AdapterLuid);
        out->cards.push_back(c);
        a1->Release();
    }
    f->Release();
    return RAD_OK;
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
    pi.avail = m.ram_avail;
    pi.floor = floor;
    const PinLimit pl = resolve_pin_limit(pi);
    const Advice a = advise(m, floor, pi.env && pl.source != "default" ? pl.bytes : -1);
    const std::string s = json ? machine_report_json(m, a) : machine_report_text(m, a);
    std::fputs(s.c_str(), out);
    if (!json && !fs.empty()) std::fprintf(out, "  note: %s\n", fs.c_str());
    if (!json && !pl.warn.empty()) std::fprintf(out, "  note: %s\n", pl.warn.c_str());
    return 0;
}

/* ------------------------------------------------------------------ the probe child */

int probe_main() {
    std::vector<int> cards;
    const int s = Engine::usable_cards(&cards);
    const int total = rad_dev_count();
    std::string cl, bl;
    bool buses = true;
    for (int c : cards) {
        cl += (cl.empty() ? "" : ",") + std::to_string(c);
        const std::string a = dev_pci_address(c);   /* "0000:03:00.0" */
        unsigned dom = 0, bus = 0, dev = 0, fn = 0;
        if (std::sscanf(a.c_str(), "%x:%x:%x.%x", &dom, &bus, &dev, &fn) == 4) bl += (bl.empty() ? "" : ",") + std::to_string(bus);
        else buses = false;
    }
    std::printf("ppc-probe total=%d cards=%s%s%s\n", total < 0 ? 0 : total, s < 0 || cl.empty() ? "-" : cl.c_str(),
                buses && !bl.empty() ? " buses=" : "", buses ? bl.c_str() : "");
    std::fflush(stdout);
    return s < 0 ? 1 : 0;
}

/* Run `cmd` with stdout on a pipe; the whole exchange bounded by `ms`. A probe that does not answer
 * is NOT ended (it holds HIP on the cards): it is reported and left. */
static int run_probe(const std::string& exe, uint32_t ms, Probe* out) {
    SECURITY_ATTRIBUTES sa{ sizeof sa, nullptr, TRUE };
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return RAD_E_STATE;
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    std::string cmd = quote_arg(exe) + " " + kFlagProbe;
    STARTUPINFOA si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessA(nullptr, &cmd[0], nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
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
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    const int s = parse_probe(text, out);
    if (s < 0) RAD_ERR("process-per-card: the device probe named no usable card (it printed: %s)",
                       text.empty() ? "nothing" : text.c_str());
    return s;
}

/* ------------------------------------------------------------------ the watch */

JobResult watch_job(const std::vector<void*>& procs, Ctl* ctl, const Policy& p,
                    const std::function<void(const char* phase)>& tick) {
    JobResult r;
    const int n = (int)procs.size();
    r.codes.assign((size_t)n, 259u);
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
Ctl* g_sup_ctl = nullptr;
void on_service_stop(int) {
    if (g_sup_ctl) g_sup_ctl->request_stop();
}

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

int supervise(int argc, char** argv, const Config& cfg, const std::string& config_path) {
    const int world = cfg.tp;
    const auto no = config_refusals(cfg);
    if (!no.empty()) {
        for (const std::string& w : no) RAD_ERR("process-per-card: %s", w.c_str());
        RAD_ERR("process-per-card: %zu setting(s) in %s are refused; change them or set process-per-card: "
                "false (or BRILLIANCE_PPC=0)", no.size(), config_path.c_str());
        return 2;
    }
    const char* dev = std::getenv("BRILLIANCE_DEVICE");
    const bool host = dev && !std::strcmp(dev, "host");

    /* The cards, in rank order, as the unrestricted runtime numbers them. */
    std::vector<int> phys;
    std::vector<int> buses;
    if (!host) {
        Probe pr;
        if (run_probe(self_exe(), env_ms("BRILLIANCE_PROBE_TIMEOUT_MS", 60000), &pr) < 0) return 1;
        if ((int)pr.cards.size() < world) {
            const char* hv = std::getenv("HIP_VISIBLE_DEVICES");
            RAD_ERR("process-per-card: tp %d needs %d cards; %zu are usable%s%s%s", world, world, pr.cards.size(),
                    hv && *hv ? " (HIP_VISIBLE_DEVICES=" : "", hv && *hv ? hv : "", hv && *hv ? ")" : "");
            return 1;
        }
        pr.cards.resize((size_t)world);
        if (pr.buses.size() >= (size_t)world) buses.assign(pr.buses.begin(), pr.buses.begin() + world);
        std::string why;
        phys = physical_cards(pr.cards, pr.total, std::getenv("HIP_VISIBLE_DEVICES"), &why);
        if (phys.empty()) { RAD_ERR("process-per-card: %s", why.c_str()); return 1; }
    }

    /* Memory: the floor, the cards' budgets and the job pin limit. */
    std::string fs;
    const int64_t floor = ram_floor(std::getenv(kEnvRamFloor), &fs);
    if (!fs.empty()) RAD_INFO("process-per-card: %s", fs.c_str());
    MachineInfo mi;
    (void)machine_read(&mi);
    int64_t budget = -1;
    for (const CardInfo& c : mi.cards)
        if (!c.integrated && c.shared > 0 && (budget < 0 || c.shared < budget)) budget = c.shared;
    const int64_t cap1 = host ? -1 : one_process_cap(budget, 1);
    PinLimitIn pli;
    pli.yaml_gib = cfg.ppc_pin_limit_gib;
    pli.env = std::getenv(kEnvPinLimit);
    pli.sum_caps = cap1 >= 0 ? (int64_t)world * cap1 : -1;
    pli.avail = mi.ram_avail;
    pli.floor = floor;
    pli.pageable = kLeaderMisc + (int64_t)(world - 1) * kFollowerMisc;
    const PinLimit pl = resolve_pin_limit(pli);
    if (!pl.warn.empty()) RAD_WARN("process-per-card: %s", pl.warn.c_str());
    if (mi.ram_avail >= 0 && mi.ram_avail - floor < pli.pageable) {
        RAD_ERR("process-per-card: %s of RAM is available; the %d processes' own allowances (%s) would not "
                "stay above the %s floor", gib_text(mi.ram_avail).c_str(), world, gib_text(pli.pageable).c_str(),
                gib_text(floor).c_str());
        return 1;
    }

    /* The job's section, events and ledger, before any rank can look for them. */
    const std::string job = make_job_id(GetCurrentProcessId(), GetTickCount64());
    int64_t ring = kDefaultRingBytes;
    if (const char* e = std::getenv(kEnvRingMib); e && *e) {
        const long long v = std::atoll(e);
        if (v >= 1 && v <= 256) ring = v * kMiB;
    }
    Ctl ctl;
    if (ctl.create(job, world, ring, GetTickCount64()) < 0) return 1;
    ctl.ledger_set_limit(pl.bytes > 0 ? pl.bytes : 0);
    ctl.ledger()->floor.store(floor);
    g_sup_ctl = &ctl;

    /* Ctrl-C and Ctrl-Break are the leader's (it drains, then stops the followers); a service stop
     * or the console's closing becomes the job's stop event. Order matters: Windows calls the
     * handler registered last first, so the shield (registered after os::on_terminate's handler)
     * answers Ctrl-C and Ctrl-Break, and on_terminate's sees only a close, log-off or shut-down. A
     * second Ctrl-Break therefore never reaches the default handler that would end the supervisor. */
    os::on_terminate(on_service_stop);
    shield_console_interrupt();

    HANDLE jobh = CreateJobObjectA(nullptr, nullptr);   /* NOT kill-on-close (supervise.h) */
    const bool vmm_set = std::getenv("BRILLIANCE_VMM") && *std::getenv("BRILLIANCE_VMM");
    const std::string base = log_base(job);
    const std::string exe = self_exe();
    std::vector<void*> procs;
    std::vector<HANDLE> threads, logs;
    std::string said;
    int failed_at = -1;
    for (int r = 0; r < world; ++r) {
        if (!host) SetEnvironmentVariableA("HIP_VISIBLE_DEVICES", std::to_string(phys[(size_t)r]).c_str());
        if (!vmm_set && !host) SetEnvironmentVariableA("BRILLIANCE_VMM", "0");
        SetEnvironmentVariableA(kEnvJob, job.c_str());
        SetEnvironmentVariableA(kEnvRank, std::to_string(r).c_str());
        SetEnvironmentVariableA(kEnvWorld, std::to_string(world).c_str());
        SetEnvironmentVariableA(kEnvSupervisor, std::to_string(GetCurrentProcessId()).c_str());
        STARTUPINFOA si{};
        si.cb = sizeof si;
        std::string lp;
        if (r > 0) {
            lp = rank_log_path(base, r);
            SECURITY_ATTRIBUTES sa{ sizeof sa, nullptr, TRUE };
            HANDLE lf = CreateFileA(lp.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                    CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (lf == INVALID_HANDLE_VALUE) {
                RAD_ERR("process-per-card: could not open rank %d's log %s (error %lu)", r, lp.c_str(), GetLastError());
                failed_at = r;
                break;
            }
            logs.push_back(lf);
            si.dwFlags = STARTF_USESTDHANDLES;
            si.hStdOutput = lf;
            si.hStdError = lf;
            si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        }
        std::string cmd = child_cmdline(exe, argc, argv, r);
        PROCESS_INFORMATION pi{};
        const char* fail = std::getenv("BRILLIANCE_TEST_PPC_FAIL_LAUNCH");
        const bool test_fail = fail && *fail && std::atoi(fail) == r;
        if (test_fail || !CreateProcessA(nullptr, &cmd[0], nullptr, nullptr, TRUE, CREATE_SUSPENDED, nullptr,
                                         nullptr, &si, &pi)) {
            RAD_ERR("process-per-card: could not start rank %d (%s)", r,
                    test_fail ? "BRILLIANCE_TEST_PPC_FAIL_LAUNCH" : ("error " + std::to_string(GetLastError())).c_str());
            failed_at = r;
            break;
        }
        if (jobh) AssignProcessToJobObject(jobh, pi.hProcess);
        ResumeThread(pi.hThread);
        procs.push_back(pi.hProcess);
        threads.push_back(pi.hThread);
        ctl.header()->rank[r].pid.store(pi.dwProcessId);
        said += (said.empty() ? "" : "; ") + std::string("rank ") + std::to_string(r) + " pid " +
                std::to_string(pi.dwProcessId) +
                (host ? std::string(" (host backend)")
                      : " card " + std::to_string(phys[(size_t)r]) +
                            (buses.size() > (size_t)r ? " bus " + std::to_string(buses[(size_t)r]) : std::string())) +
                (r ? ", log " + lp : std::string(", log: this console"));
    }
    for (const char* v : { kEnvJob, kEnvRank, kEnvWorld, kEnvSupervisor }) SetEnvironmentVariableA(v, nullptr);
    if (!vmm_set && !host) SetEnvironmentVariableA("BRILLIANCE_VMM", nullptr);
    if (!host) SetEnvironmentVariableA("HIP_VISIBLE_DEVICES", nullptr);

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
    lri.enabled = last_resort_enabled();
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
        jr = watch_job(procs, &ctl, pol);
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
    for (void* h : procs) CloseHandle((HANDLE)h);
    for (HANDLE h : threads) CloseHandle(h);
    for (HANDLE h : logs) CloseHandle(h);
    if (jobh) CloseHandle(jobh);
    g_sup_ctl = nullptr;
    return jr.exit_code;
}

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
