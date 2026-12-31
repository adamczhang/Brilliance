#include "entry.h"

#if !defined(BRL_BRT_CARD_CLI)
#include "fleet/fleet.h"
#include "ppc/job.h"

#if defined(_WIN32)
#include "brt/ppc_rank_win32.h"
namespace bound_rank = brl::brt::ppc_rank;
#include "device/device.h"   /* Brilliance: dev_host_only, for BRILLIANCE_DEVICE=host */
#include "device/before_start.h"   /* Brilliance: Available RAM before the first model */
#include "os/os.h"
#include <brl_gpu_cpu_defaults.h>   /* Brilliance: a GPU server's OpenMP defaults */
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace rad::entry {

#if defined(_WIN32)
Exit Invocation::select_device() {
    /* Brilliance: BRILLIANCE_DEVICE=host (win\serve.ps1 -Cpu): this process uses no GPU. As
     * rad-convert does, before anything can start HIP: every device is hidden from the HIP runtime
     * and backend selection takes the host backend without asking HIP for a single device, so no
     * card is touched. It is asked for, never a fallback: serve.ps1 sets it only for -Cpu. */
    const char* device = std::getenv("BRILLIANCE_DEVICE");
    if (device && *device) {
        if (std::strcmp(device, "host") != 0) {
            RAD_ERR("BRILLIANCE_DEVICE takes host (serve on the CPU, no GPU touched), not '%s'", device);
            return 2;
        }
        host_only = true;
        _putenv_s("HIP_VISIBLE_DEVICES", "-1");
        rad::dev_host_only();
    }
    return std::nullopt;
}
#endif

Exit Invocation::load(fleet::FleetConfig& fleet) const {
#if defined(_WIN32)
    if (bound_rank::active) {
        if (!bound_rank::active->load(path, ppc_rank, fleet)) {
            RAD_ERR("process-per-card: bound rank %d could not freeze its launch inputs", ppc_rank);
            return 2;
        }
    } else
#endif
    if (rad::fleet::load(path, &fleet) != RAD_OK) return 2;
    if (fleet.log_set) rad::log_set_level(fleet.log);
    if (plan_child)
        for (rad::fleet::ModelEntry& m : fleet.models) {
            m.cfg.plan_only = true;
            m.preload = rad::fleet::ModelEntry::Preload::Yes;
        }

    /* Keys the file may set that this build does not act on yet are refused rather than
     * ignored. */
    if (const std::string u = rad::fleet::unsupported(fleet); !u.empty()) {
        RAD_ERR("%s: this build does not act on %s yet; remove them", path.c_str(), u.c_str());
        return 2;
    }
    /* plugin-options are checked against what the plugins declare before anything is served or
     * loaded, so a misspelt key stops the process here, as it does at --check. */
    if (rad::fleet::check_plugin_options(fleet, check) != RAD_OK) return 2;
    return std::nullopt;
}

Exit Invocation::select_mode(const fleet::FleetConfig& fleet) {
    /* An offline mode (KL scoring, calibration, the diagnose workload) or the graph dump runs one
     * engine to its end and serves nothing; every other configuration is served by the fleet. */
    for (const rad::fleet::ModelEntry& m : fleet.models)
        offline |= m.cfg.kld() || m.cfg.calib() || m.cfg.diagnose_mode() ||
                   m.cfg.autodiagnose_mode() || m.cfg.debug_graph;
    if (offline && !check && fleet.models.size() != 1) {
        RAD_ERR("%s: an offline mode or the graph dump runs one model; the file names %zu",
                path.c_str(), fleet.models.size());
        return 2;
    }
    return std::nullopt;
}

#if defined(_WIN32)
void Invocation::apply_defaults(const fleet::FleetConfig& fleet) const {
    /* Brilliance: Available RAM before this server takes any, for the first model's host check
     * (device/before_start.h). A job's is its supervisor's. */
    if (!check && ppc_rank < 0 && !std::getenv(rad::ppc::kEnvRank))
        rad::process_before_start.set(rad::os::mem_info().avail, rad::rad_mono_ns());
    /* Brilliance: this process serves every rank itself on GPUs. Before a kernel library can start
     * the OpenMP runtime, give it what the process-per-card supervisor gives its rank processes
     * (win/compat/include/brl_gpu_cpu_defaults.h): idle workers sleep instead of spinning, and
     * with several ranks each rank thread's team is its part of the CPUs. A rank process has its
     * supervisor's settings already, and a CPU-only server computes on those teams. */
    if (!check && ppc_rank < 0 && !std::getenv(rad::ppc::kEnvRank) && !host_only) {
        int ranks = 1;
        for (const auto& m : fleet.models) ranks = std::max(ranks, m.cfg.tp);
        bool had_team = false;
        const brl::GpuCpuDefaults d = brl::apply_gpu_cpu_defaults(ranks, &had_team);
        RAD_INFO("server: OpenMP in this process (%d rank%s): team %s, wait %s", ranks,
                 ranks == 1 ? "" : "s", brl::gpu_cpu_team_said(d, had_team).c_str(),
                 brl::gpu_cpu_wait_said(d));
    }
}
#endif

}  // namespace rad::entry
#endif
