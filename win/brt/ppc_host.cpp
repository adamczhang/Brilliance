/* Packaged Windows PPC supervisor. Link only against the host build of rad_core.
 * The staged HIP executable owns all device work, including the probe. */
#if !defined(_WIN32) || defined(RAD_HAVE_HIP)
#error brt_ppc_host requires the Windows host build
#endif

#include "brt/brt.h"
#include "fleet/fleet.h"
#include "os/os.h"
#include "ppc/supervise.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <tlhelp32.h>
#include "brt/ppc_identity_win32.h"
#pragma comment(lib, "bcrypt.lib")
#pragma comment(lib, "psapi.lib")

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <string>

namespace {

namespace id = brl::brt::ppc_identity::detail;

// The staged supervisor must never map a rank DLL or any amdhip64 version.
// No LoadLibrary or device call. A partial snapshot cannot establish absence.
bool hip_absent(const char* phase) {
    const DWORD pid = GetCurrentProcessId();
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, pid);
    const char* result = "unknown";
    if (snapshot != INVALID_HANDLE_VALUE) {
        MODULEENTRY32W mod{};
        mod.dwSize = sizeof mod;
        if (Module32FirstW(snapshot, &mod)) {
            for (;;) {
                if (id::rank_dll(mod.szModule)) {
                    std::fprintf(stderr, "brt-ppc-host pid=%lu phase=%s unexpected rank DLL\n", pid, phase);
                    break;
                }
                if (_wcsnicmp(mod.szModule, L"amdhip64", 8) == 0) {
                    result = "loaded";
                    break;
                }
                if (!Module32NextW(snapshot, &mod)) {
                    if (GetLastError() == ERROR_NO_MORE_FILES) result = "absent";
                    break;
                }
            }
        }
        CloseHandle(snapshot);
    }
    std::fprintf(stderr, "brt-ppc-host pid=%lu phase=%s hip=%s\n", pid, phase, result);
    std::fflush(stderr);
    return std::strcmp(result, "absent") == 0;
}

namespace launch = brl::brt::ppc_launch;

// Frozen::supervisor binds module_path(nullptr), which is the wrong executable
// in a split host. Use the same readers, framing and inventory with the exact
// lpApplicationName. Only a rank can check its own mapped image and modules.
class BoundFiles final : public rad::ppc::StagedBinding {
    using Role = id::Role;
    const rad::fleet::FleetConfig& fleet_;
    uint64_t left_ = id::kTotal;
    id::File profile_, model_, chat_, exe_;
    id::Companions companions_;
    std::wstring home_, bin_;
    id::Inventory list_;
    std::vector<id::File> images_;
    id::Environment env_;
    launch::Digest effective_{};
    launch::Identities ids_{};
    bool frozen_ = false;

    bool stable() const {
        id::Inventory now;
        if (!profile_.stable() || !model_.stable() || !companions_.stable(chat_) || !exe_.stable() ||
            !id::inventory(home_, bin_, now) || now != list_) return false;
        for (const auto& f : images_) if (!f.stable()) return false;
        return true;
    }

public:
    explicit BoundFiles(const rad::fleet::FleetConfig& fleet) : fleet_(fleet) {}

    bool lock_profile(std::string& path, rad::fleet::FleetConfig& out) {
        // Parse the exact guarded handle, even if a directory alias changes.
        if (!profile_.acquire(Role::Profile, id::path(path, true), left_)) return false;
        path = rad::os::narrow(profile_.name);
        if (id::path(path) != profile_.name) return false;
        std::string text(static_cast<size_t>(profile_.stamp.bytes), '\0');
        const HANDLE file = profile_.handle.get();
        DWORD got = 0;
        if (!SetFilePointerEx(file, LARGE_INTEGER{}, nullptr, FILE_BEGIN) ||
            !ReadFile(file, text.data(), static_cast<DWORD>(text.size()), &got, nullptr) ||
            got != text.size() || !profile_.stable() ||
            rad::fleet::parse(text, path, &out) != RAD_OK) return false;
        rad::fleet::resolve_beside(path, &out);
        return true;
    }

    bool prepare(const std::string& sibling, const std::wstring& probe) override {
        id::Environment inherited;
        launch::Digest check{};
        if (!id::parse_environment(probe, inherited) || !id::settings(fleet_, inherited, check) ||
            id::path(fleet_.path) != profile_.name) return false;
        const auto& c = fleet_.models.front().cfg;
        const auto exe = id::path(sibling);
        if (!id::equal(id::leaf(exe), L"radiance.exe") || exe != rad::os::widen(sibling) ||
            !companions_.acquire(c, model_, chat_, left_) ||
            !exe_.acquire(Role::Exe, exe, left_)) return false;
        home_ = inherited.home;
        bin_ = exe.substr(0, exe.rfind(L'\\'));
        if (!id::inventory(home_, bin_, list_, companions_.draft != nullptr)) return false;
        for (const auto& e : list_) {
            auto& f = images_.emplace_back();
            if (!f.acquire(e.role, e.name, left_)) return false;
            if (e.role == Role::Hip) ids_.runtime = f.sha;
        }
        ids_.executable = exe_.sha;
        return id::manifest(images_, home_, ids_.plugins) && stable();
    }

    bool freeze(const std::vector<std::wstring>& blocks) override {
        if (frozen_ || blocks.size() != static_cast<size_t>(fleet_.models.front().cfg.tp) ||
            !id::parse_environment(blocks.front(), env_) || home_ != env_.home ||
            !id::settings(fleet_, env_, effective_)) return false;
        for (size_t i = 1; i < blocks.size(); ++i) {
            id::Environment other;
            if (!id::parse_environment(blocks[i], other) || other.digest != env_.digest ||
                other.legacy != env_.legacy) return false;
        }
        frozen_ = id::configuration(exe_, profile_, model_, chat_, effective_, ids_.config, &companions_) && stable();
        return frozen_;
    }

    bool identities(launch::Identities& out) const override {
        launch::Digest now{};
        if (!frozen_ || !stable() || id::path(fleet_.path) != profile_.name ||
            !id::settings(fleet_, env_, now) || now != effective_) return false;
        out = ids_;
        return true;
    }
};

bool selector(bool& bound) {
    // The CRT can erase the distinction between absent and explicitly empty.
    wchar_t value[2]{};
    SetLastError(ERROR_SUCCESS);
    const DWORD n = GetEnvironmentVariableW(L"BRL_BRT_PPC_BOUND", value, 2);
    if (!n && GetLastError() == ERROR_ENVVAR_NOT_FOUND) return true;
    if (n != 1 || value[0] != L'1') return false;
    const auto* host = brl::brt::process_host();
    if (!host || host->selection().impl != brl::brt::Impl::Brilliance) return false;
    bound = true;
    return true;
}

int run(int argc, char** argv) {
    bool bound = false;
    if (!selector(bound)) {
        RAD_ERR("brt-ppc-host requires BRL_BRT_PPC_BOUND unset or exactly 1 with Brilliance Runtime");
        return 2;
    }
    if (argc != 3 || std::strcmp(argv[1], "--config") || !*argv[2] || argv[2][0] == '-') {
        RAD_ERR("brt-ppc-host accepts only --config FILE");
        return 2;
    }
    for (const char* key : {rad::ppc::kEnvJob, rad::ppc::kEnvRank, rad::ppc::kEnvWorld,
                            rad::ppc::kEnvSupervisor, rad::ppc::kEnvRankCard, "RADIANCE_PIPE_STAGE", "RADIANCE_PIPE_REQUIRED"}) {
        if (std::getenv(key)) {
            RAD_ERR("brt-ppc-host refuses an inherited rank or pipeline role (%s)", key);
            return 2;
        }
    }
    if (const char* device = std::getenv("BRILLIANCE_DEVICE"); device && *device) {
        RAD_ERR("brt-ppc-host needs GPU ranks, unset BRILLIANCE_DEVICE");
        return 2;
    }
    if (const char* seam = std::getenv("BRILLIANCE_PPC_SEAM");
        seam && *seam && std::strcmp(seam, "0") && std::strcmp(seam, "off") && std::strcmp(seam, "false")) {
        RAD_ERR("brt-ppc-host refuses the in-process seam");
        return 2;
    }
    if (const char* mb = std::getenv("BRILLIANCE_MAILBOX_SECTIONS");
        mb && (!std::strcmp(mb, "0") || !std::strcmp(mb, "off"))) {
        RAD_ERR("brt-ppc-host requires section mailboxes");
        return 2;
    }

    rad::os::process_init();
    std::string path = argv[2];
    rad::fleet::FleetConfig fleet;
    BoundFiles files(fleet);
    if (bound) {
        if (!files.lock_profile(path, fleet)) {
            RAD_ERR("brt-ppc-host could not lock and parse the bound profile");
            return 2;
        }
    } else if (rad::fleet::load(path, &fleet) != RAD_OK) return 2;
    if (fleet.log_set) rad::log_set_level(fleet.log);
    if (const auto unsupported = rad::fleet::unsupported(fleet); !unsupported.empty()) {
        RAD_ERR("%s: this build does not act on %s yet", path.c_str(), unsupported.c_str());
        return 2;
    }
    if (bound && (fleet.models.size() != 1 || !fleet.virtuals.empty())) {
        RAD_ERR("brt-ppc-host's bound launch requires one real model and no virtual models");
        return 2;
    }
    const auto& entry = fleet.models.front();
    auto& cfg = fleet.models.front().cfg;
    std::string bad;
    if (!rad::ppc::ppc_wanted(cfg.process_per_card, std::getenv(rad::ppc::kEnvPpc), nullptr, &bad) ||
        !bad.empty()) {
        RAD_ERR("brt-ppc-host requires effective process-per-card and a valid BRILLIANCE_PPC override");
        return 2;
    }
    // The launcher can enable PPC on an otherwise threaded YAML profile.
    // Freeze the effective value on both sides before computing identities.
    if (bound) cfg.process_per_card = true;
    const bool matrix = bound && id::layout(cfg);
    if (bound && !id::supports_binding(cfg)) {
        RAD_ERR("brt-ppc-host bound launch requires DS1214 with its template or a supported TP4 profile");
        return 2;
    }
    // Attribute check here. Bound launches later guard model metadata without reading weights.
    if (bound && (!entry.preloads(1) || cfg.ppc_rank != -1 || cfg.debug_graph ||
                  !cfg.prefill_model.empty() || !rad::os::is_file(cfg.model))) {
        RAD_ERR("brt-ppc-host's bound launch requires a preloaded local model file without graph dump or "
                "prefill handoff");
        return 2;
    }
    // The plugin options are checked against what the plugins declare, which means loading them. This
    // process stays free of device libraries, so each rank checks them before it loads its model.
    if (bound && !matrix && !cfg.plugin_options.empty()) {
        RAD_ERR("brt-ppc-host's bound launch cannot validate plugin-options without loading rank plugins");
        return 2;
    }
    if (!hip_absent("prelaunch")) return 2;
    // supervise_impl performs config_refusals before probing and owns the entire job.
    char* child_argv[] = {argv[0], argv[1], path.data(), nullptr};
    return rad::ppc::supervise_staged(argc, child_argv, rad::fleet::job_configs(fleet), path, bound ? &files : nullptr);
}

}  // namespace

int main(int argc, char** argv) {
    int rc = 2;
    if (hip_absent("before")) {
        try {
            rad::os::set_log_sink(&rad::log_line_at);
            std::string why;
            if (brl::brt::process_bootstrap("brt-ppc-host", &why)) rc = run(argc, argv);
            else RAD_ERR("%s", why.c_str());
        } catch (...) {
            std::fputs("brt-ppc-host: unhandled supervisor exception\n", stderr);
        }
        brl::brt::process_stop();
    }
    if (!hip_absent("after") && rc == 0) return 2;
    return rc;
}
