/* Private Windows PPC child. One capture per process, kept through engine
 * teardown. No backend selection, supervisor work or plugin loading here. */
#pragma once

#if defined(_WIN32)
#include "rad_internal.h"
#include "brt/brt.h"
#include "brt/ppc_identity_win32.h"
#include "ppc/life.h"
#include "place/xstats.h"
#include <tlhelp32.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>

#if defined(_MSC_VER)
#pragma comment(lib, "bcrypt.lib")
#pragma comment(lib, "psapi.lib")
#endif

namespace brl::brt::ppc_rank {
namespace job = rad::ppc;
namespace id = ppc_identity;
namespace wire = ppc_launch;
using wire::Error;
using std::uint64_t;

inline constexpr char kBound[] = "BRL_BRT_PPC_BOUND";
inline constexpr char kGeneration[] = "BRL_BRT_PPC_GENERATION";

// An empty or unreadable marker also routes to strict validation. Check both
// views before any CLI verb can bypass the hosted entry (again after service init).
inline bool marker(const char* key) {
    if (std::getenv(key)) return true;
    const DWORD saved = GetLastError();
    SetLastError(ERROR_SUCCESS);
    const bool present = GetEnvironmentVariableA(key, nullptr, 0) || GetLastError() != ERROR_ENVVAR_NOT_FOUND;
    SetLastError(saved);
    return present;
}
inline bool requested() { return marker(kBound) || marker(kGeneration); }
inline bool command(int argc, const char* const* argv) {
    return argc == 5 && !std::strcmp(argv[1], "--config") && *argv[2] && argv[2][0] != '-' &&
           !std::strcmp(argv[3], job::kFlagRank) && argv[4][0] >= '0' && argv[4][0] <= '3' && !argv[4][1];
}

template<class T>
inline bool decimal(std::string_view value, T& out) {
    if (value.empty() || value.front() < '0' || value.front() > '9' ||
        (value.size() > 1 && value.front() == '0')) return false;
    const auto end = value.data() + value.size();
    T n{};
    const auto result = std::from_chars(value.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end) return false;
    out = n;
    return true;
}

inline bool gib(double n, wire::U64& bytes) {
    if (!(n > 0 && n <= 1e6)) return false;
    bytes = static_cast<uint64_t>(n * job::kGiB);
    return bytes.get() != 0;
}
inline bool gib(std::string_view s, wire::U64& bytes) {
    if (s.empty() || s.front() == '.' || s.back() == '.' ||
        s.find_first_not_of("0123456789.") != s.npos) return false;
    double n{};
    const auto end = s.data() + s.size();
    const auto r = std::from_chars(s.data(), end, n, std::chars_format::fixed);
    return r.ec == std::errc{} && r.ptr == end && gib(n, bytes);
}

// Only launch inputs. Reject duplicate keys (including rank-local keys excluded
// from the common digest), lossy conversions and differences from the CRT view.
struct Inputs {
    std::map<std::string, std::string> values;
    bool operator==(const Inputs&) const = default;
    std::string_view get(const char* key) const {
        const auto it = values.find(key);
        return it == values.end() ? std::string_view{} : it->second;
    }
    bool read() {
        const char* keys[] = {kBound, kGeneration, kRankRuntime, job::kEnvRank, job::kEnvWorld,
            job::kEnvJob, job::kEnvSupervisor, job::kEnvPpc, job::kEnvPinLimit, job::kEnvRamFloor,
            job::kEnvRingMib, "BRILLIANCE_PIN_LIMIT_GIB", "BRILLIANCE_MAILBOX_SECTIONS",
            "HIP_VISIBLE_DEVICES", "BRILLIANCE_DEVICE", "RADIANCE_PIPE_STAGE",
            "RADIANCE_PIPE_REQUIRED", "BRILLIANCE_PPC_SEAM", "ROCR_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"};
        struct Block {
            wchar_t* p = GetEnvironmentStringsW();
            ~Block() { if (p) FreeEnvironmentStringsW(p); }
        } block;
        if (!block.p) return false;
        for (const wchar_t* p = block.p; *p;) {
            const std::wstring_view line(p);
            p += line.size() + 1;
            const auto split = line.find(L'=');
            if (!split || split == line.npos) continue;
            for (const char* key : keys) {
                if (split != std::strlen(key)) continue;
                const std::wstring name(key, key + split);
                if (!id::detail::equal(line.substr(0, split), name)) continue;
                const auto text = line.substr(split + 1);
                if (text.empty() || text.size() > 128 ||
                    std::any_of(text.begin(), text.end(), [](wchar_t c) { return c > 127; }) ||
                    !values.emplace(key, std::string(text.begin(), text.end())).second) return false;
                break;
            }
        }
        for (const char* key : keys) {
            const auto* v = std::getenv(key);
            if (values.contains(key) != (v != nullptr) || (v && get(key) != v)) return false;
        }
        return true;
    }
};

inline bool process(HANDLE h, DWORD pid, wire::Process& out) {
    FILETIME born{}, exit{}, kernel{}, user{};
    if (!pid || !h || GetProcessId(h) != pid || !GetProcessTimes(h, &born, &exit, &kernel, &user) ||
        WaitForSingleObject(h, 0) != WAIT_TIMEOUT) return false;
    out = {pid, (uint64_t{born.dwHighDateTime} << 32) | born.dwLowDateTime};
    return out.created.get() != 0;
}

inline bool parent_is(DWORD pid) {
    HANDLE raw = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (raw == INVALID_HANDLE_VALUE) return false;
    id::detail::Handle snapshot(raw);
    PROCESSENTRY32W row{};
    row.dwSize = sizeof row;
    if (!Process32FirstW(raw, &row)) return false;
    do {
        if (row.th32ProcessID == GetCurrentProcessId()) return row.th32ParentProcessID == pid;
    } while (Process32NextW(raw, &row));
    return false;
}

inline bool eligible(const rad::Config& c) {
    if (id::detail::layout(c))
        return !c.debug_graph && !c.pipe_remote_drafter &&
               (c.devices.empty() || (c.devices.size() == 1 && c.devices.front() == 0)) &&
               job::config_refusals(c).empty();
    return id::detail::ds1214(c) && c.tp_wire_exact && c.p2p == rad::RAD_P2P_OFF &&
           c.deterministic && c.ngram_placement == rad::TablePlacement::Disk &&
           !c.debug_graph && !c.pipe_remote_drafter && !c.kv_resident && !c.kv_streams &&
           (c.devices.empty() || (c.devices.size() == 1 && c.devices.front() == 0)) &&
           job::config_refusals(c).empty();
}

struct Launch {
    Inputs inputs;
    id::Frozen frozen;
    id::detail::Handle supervisor;
    rad::fleet::FleetConfig profile;
    wire::RankFacts facts;
    wire::Descriptor packet;
    uint64_t hash = 0;
    HMODULE hip = nullptr;
    enum class Phase { Entry, Frozen, Joined, Observing, Agreed, Failed };
    std::atomic<Phase> phase{Phase::Entry};

    // Emit one complete line per verified event. The supervisor and leader share stderr.
    void receipt(const char* event) const noexcept {
        std::fprintf(stderr, "brt-bound job=%s gen=%llu rank=%d pid=%lu %s\n",
                     packet.job.bytes.data(), static_cast<unsigned long long>(packet.generation.get()),
                     facts.rank, GetCurrentProcessId(), event);
        std::fflush(stderr);
    }
    card_file::MainReceipt mapping;

    // The template can be read concurrently with DLL staging. The loader
    // must reject a failed observation immediately, before using the object.
    std::atomic<bool> model_read{false}, template_read{false};
    std::atomic<bool> rejected{false};
    std::vector<std::wstring> pending_stages;  // serial Registry loader only

    bool environment() {
        if (!inputs.read() || inputs.get(kBound) != "1" || inputs.get(kRankRuntime) != "brt-3")
            return false;
        for (auto key : {"BRILLIANCE_DEVICE", "RADIANCE_PIPE_STAGE", "RADIANCE_PIPE_REQUIRED",
                         "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"})
            if (inputs.values.contains(key)) return false;
        const auto seam = inputs.get("BRILLIANCE_PPC_SEAM");
        if (!seam.empty() && seam != "0" && seam != "off" && seam != "false") return false;
        const auto mb = inputs.get("BRILLIANCE_MAILBOX_SECTIONS");
        facts.mailbox_sections = mb == "1" || mb == "on";
        auto* host = process_host();
        if (!facts.mailbox_sections || !host || host->state() != State::Running || device_reached())
            return false;
        const auto selected = host->selection();
        if (!selected.error.empty() || selected.impl != Impl::Brilliance ||
            selected.source != "default")
            return false;
        facts.implementation = wire::kBrilliance;
        facts.protocol = wire::kProtocol;
        DWORD pid{};
        unsigned physical{};
        if (!decimal(inputs.get(job::kEnvRank), facts.rank) ||
            !decimal(inputs.get(job::kEnvWorld), facts.world) ||
            (facts.world != 2 && facts.world != 4) || facts.rank >= facts.world ||
            !decimal(inputs.get(kGeneration), facts.generation) || !facts.generation ||
            !facts.job.set(inputs.get(job::kEnvJob)) || !wire::detail::job_ok(facts.job.view()) ||
            !decimal(inputs.get("HIP_VISIBLE_DEVICES"), physical) || physical > 255 ||
            !decimal(inputs.get(job::kEnvSupervisor), pid) || !pid || !parent_is(pid)) return false;
        facts.self.physical = physical;
        supervisor.reset(OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid));
        if (!process(supervisor.get(), pid, facts.supervisor) ||
            !process(GetCurrentProcess(), GetCurrentProcessId(), facts.self.process) ||
            facts.supervisor.created.get() > facts.self.process.created.get()) return false;
        auto& g = facts.guards;
        g.floor = job::kDefaultFloor;
        if (inputs.values.contains(job::kEnvRamFloor) &&
            (!gib(inputs.get(job::kEnvRamFloor), g.floor) || g.floor.get() < job::kDefaultFloor)) return false;
        if (inputs.values.contains(job::kEnvPinLimit) &&
            !gib(inputs.get(job::kEnvPinLimit), g.env_limit)) return false;
        if (inputs.values.contains("BRILLIANCE_PIN_LIMIT_GIB")) {
            uint64_t n{};
            if (!decimal(inputs.get("BRILLIANCE_PIN_LIMIT_GIB"), n) || !n || n > (INT64_MAX >> 30))
                return false;
            g.process_override = n * job::kGiB;
        }
        return true;
    }

    // Use the exact matched handle as the byte source. The profile and
    // template have the same small bound in Frozen. Never read model bytes here.
    bool read_text(id::Input which, const std::string& path, std::string& out) const {
        if (which != id::Input::Profile && which != id::Input::Template) return false;
        auto file = id::detail::open(id::detail::path(path, which == id::Input::Profile));
        LARGE_INTEGER size{};
        if (!file || !frozen.matches_reader(which, file.get()) ||
            !GetFileSizeEx(file.get(), &size) || size.QuadPart <= 0 ||
            uint64_t(size.QuadPart) > id::detail::kText) return false;
        std::string text(static_cast<size_t>(size.QuadPart), '\0');
        DWORD got{};
        if (!ReadFile(file.get(), text.data(), static_cast<DWORD>(text.size()), &got, nullptr) ||
            got != text.size() || !frozen.matches_reader(which, file.get())) return false;
        out = std::move(text);
        return true;
    }

    bool load(const std::string& path, int rank, rad::fleet::FleetConfig& fleet) {
        std::string text;
        // Same parse and relative-path pass as fleet::load.
        if (phase != Phase::Entry || !environment() || facts.rank != rank ||
            frozen.lock_profile(path) != id::Error::Ok || !read_text(id::Input::Profile, path, text) ||
            rad::fleet::parse(text, path, &fleet) != RAD_OK) return false;
        rad::fleet::resolve_beside(path, &fleet);
        if (fleet.models.size() != 1 || !fleet.virtuals.empty() || !fleet.models.front().preloads(1))
            return false;
        auto& c = fleet.models.front().cfg;
        std::string bad;
        if (c.ppc_rank != -1 || c.tp != facts.world ||
            !job::ppc_wanted(c.process_per_card, std::getenv(job::kEnvPpc), nullptr, &bad) ||
            !bad.empty()) return false;
        c.process_per_card = true;  // match the supervisor's validated effective override
        id::detail::default_hybrid_off(c);  // and its default
        if (!eligible(c)) return false;
        const bool no_limit = !c.given.count("--ppc-pin-limit-gib") &&
                              (c.ppc_pin_limit_gib == -1 || c.ppc_pin_limit_gib == 0);
        if (!no_limit && !gib(c.ppc_pin_limit_gib, facts.guards.yaml_limit)) return false;
        if (frozen.rank(fleet) != id::Error::Ok || frozen.identities(facts.ids) != id::Error::Ok)
            return false;
        profile = fleet;
        facts.exact_wire = c.tp_wire_exact;
        id::detail::Inventory files;
        const auto& exe = frozen.executable();
        if (!id::detail::inventory(id::detail::path(c.radiance_home),
                                   exe.substr(0, exe.rfind(L'\\')), files)) return false;
        for (const auto& f : files)
            if (f.role != id::detail::Role::Adjacent && f.role != id::detail::Role::Hip)
                pending_stages.push_back(f.name);
        phase = Phase::Frozen;
        return true;
    }

    // Return only fixed labels. Never emit environment values or control data.
    const char* input_mismatch() const {
        Inputs now;
        if (!now.read() || now != inputs) return "activation environment";
        if (WaitForSingleObject(supervisor.get(), 0) != WAIT_TIMEOUT) return "activation supervisor";
        return nullptr;
    }
    bool current() const { return input_mismatch() == nullptr; }

    Error join(job::Ctl& ctl, const rad::fleet::FleetConfig& fleet) {
        if (phase != Phase::Frozen || !current() || !ctl.on() || !ctl.header() ||
            ctl.rank() != facts.rank || ctl.world() != facts.world || ctl.job() != facts.job.view() ||
            ctl.header()->generation != facts.generation) return Error::Job;
        if (const auto e = wire::snapshot(ctl, packet); e != Error::Ok) return e;
        unsigned ring = static_cast<unsigned>(job::kDefaultRingBytes / job::kMiB);
        if ((inputs.values.contains(job::kEnvRingMib) && !decimal(inputs.get(job::kEnvRingMib), ring)) ||
            ring < 1 || ring > 256 || ctl.layout().ring_bytes != ring * job::kMiB) return Error::Control;
        const auto& expected = packet.ranks[static_cast<size_t>(facts.rank)];
        if (packet.implementation.get() != facts.implementation) return Error::Implementation;
        if (packet.supervisor != facts.supervisor || expected.process != facts.self.process)
            return Error::Process;
        if (expected.physical != facts.self.physical) return Error::Device;
        if (packet.budget.guards != facts.guards) return Error::Budget;
        if (packet.ids != facts.ids || frozen.check_settings(fleet) != id::Error::Ok) return Error::Identity;
        phase = Phase::Joined;
        return Error::Ok;
    }

    const char* launch_mismatch(const job::Ctl& ctl) const {
        if (const auto* why = input_mismatch()) return why;
        if (ctl.aborted() || job::link_stop_requested()) return "activation abort or stop";
        wire::Descriptor now{};
        if (wire::snapshot(ctl, now) != Error::Ok || std::memcmp(&packet, &now, sizeof now))
            return "activation descriptor";
        wire::Identities ids{};
        if (frozen.identities(ids) != id::Error::Ok || ids != facts.ids)
            return "activation frozen identities";
        return nullptr;
    }
    bool unchanged(const job::Ctl& ctl) const { return launch_mismatch(ctl) == nullptr; }
};

// Published before Fleet starts workers. The rank owns this guard to process
// exit, including failure returns. Never share this state with a plugin DLL.
inline std::unique_ptr<Launch> active;

// Windows entry point for Engine::expert_profile_load in place of
// xs_profile_load. DS1214 must not reopen a path after IDENT. Other profiles
// retain the existing loader, including the separate TP4 matrix.
inline int load_expert(const rad::Config& c, std::vector<RadFileProfile>* out, int32_t* trunk) {
    if (!out || !trunk) return RAD_E_INVAL;
    if (active) {
        if (active->profile.models.size() != 1 || active->phase != Launch::Phase::Agreed ||
            active->rejected.load()) return RAD_E_STATE;
        const auto& agreed = active->profile.models.front().cfg;
        if (id::detail::ds1214(agreed)) {
            if (c.model != agreed.model || c.ppc_rank != active->facts.rank || c.tp != agreed.tp ||
                c.expert_profile != agreed.expert_profile) return RAD_E_STATE;
            const auto* bytes = active->frozen.expert(c.expert_profile);
            std::vector<RadFileProfile> parsed;
            int32_t n = -1;
            if (!bytes || rad::xs_profile_parse(c.expert_profile, *bytes, &parsed, &n) != RAD_OK ||
                n != 40 || parsed.empty()) return RAD_E_INVAL;
            *trunk = n;
            out->swap(parsed);
            return RAD_OK;
        }
    }
    if ((active || c.ppc_rank >= 0) && id::detail::requires_binding(c)) return RAD_E_STATE;
    return rad::xs_profile_load(c.expert_profile, out, trunk);
}

// Callback for RadFile::open_checked. Keep the mapping receipt in the
// process owner so it survives both startup refusal and engine destruction.
[[nodiscard]] inline bool check_model(void* owner, int fd, std::int64_t bytes) noexcept {
    if (!active) return false;
    auto& a = *active;
    const auto h = fd >= 0 ? _get_osfhandle(fd) : -1;
    if (active.get() != owner || a.phase != Launch::Phase::Observing || h == -1 || h == -2 ||
        bytes != a.frozen.model_bytes() ||
        !a.frozen.matches_reader(id::Input::Model, reinterpret_cast<HANDLE>(h)) ||
        a.model_read.exchange(true)) {
        a.rejected.store(true);
        return false;
    }
    return true;
}

// Replace only the bound ifstream read. Preserve Windows text-mode CRLF
// conversion and leave trailing newline stripping and validation to load_vocab.
[[nodiscard]] inline bool read_template(const std::string& path, std::string& out) noexcept try {
    if (!active) return false;
    auto& a = *active;
    std::string text;
    if (a.phase != Launch::Phase::Observing || !a.read_text(id::Input::Template, path, text) ||
        text.find('\x1a') != text.npos || text.find('\0') != text.npos || a.template_read.exchange(true)) {
        a.rejected.store(true);
        return false;
    }
    size_t n = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\r' && i + 1 < text.size() && text[i + 1] == '\n') continue;
        text[n++] = text[i];
    }
    text.resize(n);
    out = std::move(text);
    return true;
} catch (...) {
    active->rejected.store(true);
    return false;
}

[[nodiscard]] inline bool stage(HMODULE handle) noexcept try {
    if (!active) return true;
    auto& a = *active;
    // The Looper option schema scan precedes engine registration.
    // Verify these modules too, without consuming the engine's stage list.
    if (a.phase == Launch::Phase::Frozen && !a.profile.models.front().cfg.plugin_options.empty() &&
        a.frozen.verify_stage(handle) == id::Error::Ok) return true;
    if (a.phase == Launch::Phase::Observing && a.frozen.verify_stage(handle) == id::Error::Ok) {
        const auto name = id::detail::module_path(handle);
        auto& pending = a.pending_stages;
        const auto it = std::find_if(pending.begin(), pending.end(),
            [&](const auto& p) { return id::detail::equal(name, p); });
        if (it != pending.end()) {
            pending.erase(it);
            return true;
        }
    }
    a.rejected.store(true);
    return false;
} catch (...) {
    active->rejected.store(true);
    return false;
}

inline int fail(job::Ctl& ctl, const char* where, Error error, int who = -1, int status = 0) {
    if (active) active->phase = Launch::Phase::Failed;
    RAD_ERR("process-per-card: rank %d launch refused at %s (error %d, peer %d, status %d)",
            ctl.rank(), where, static_cast<int>(error), who, status);
    return job::rank_fault(ctl, status < 0 ? status : RAD_E_STATE, job::kStartStep);
}
}  // namespace brl::brt::ppc_rank
#endif
