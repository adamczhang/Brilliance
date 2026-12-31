#include "entry.h"

#if !defined(BRL_BRT_CARD_CLI)
#include "fleet/fleet.h"
#include "server/server.h"
#include "ppc/advise.h"
#include "ppc/job.h"
#include "ppc/supervise.h"

#if defined(_WIN32)
#include "os/os.h"
#include <filesystem>
#endif
#include <cstdlib>

namespace rad::entry {

Exit Invocation::diagnostics(fleet::FleetConfig& fleet) const {
#if defined(_WIN32)
    if (estimate_bus >= 0) {
        if (fleet.models.size() != 1 || !fleet.virtuals.empty()) {
            RAD_ERR("GPU memory estimate requires a single-model profile");
            return 2;
        }
        auto& model = fleet.models.front();
        auto& c = model.cfg;
        std::string bad;
        const bool ppc = rad::ppc::ppc_wanted(c.process_per_card, std::getenv(rad::ppc::kEnvPpc), nullptr, &bad);
        if (c.tp != 1 || ppc || !bad.empty() || std::getenv(rad::ppc::kEnvRank) || c.plan_only ||
            c.kld() || c.calib() || c.diagnose_mode() || c.autodiagnose_mode() || c.debug_graph ||
            !c.prefill_model.empty() ||
            model.preload == rad::fleet::ModelEntry::Preload::No) {
            RAD_ERR("GPU memory estimate requires a TP1 serving profile that preloads its local model");
            return 2;
        }
        const std::filesystem::path file(rad::os::widen(c.model));
        std::error_code ec;
        const char* figures = std::getenv(rad::ppc::kEnvPlanFigures);
        if (!file.is_absolute() || !std::filesystem::is_regular_file(file, ec) || !figures || !*figures) {
            RAD_ERR("GPU memory estimate requires an existing local model and a plan figures destination");
            return 2;
        }
        c.plan_only = true;
        c.plan_profile_label = path.substr(path.find_last_of("/\\") + 1);
        c.plan_estimate_bus = estimate_bus;   /* the plan report's command and card (rad_core.h) */
        return rad::fleet::run(fleet, estimate_bus);
    }
#endif
    /* Brilliance, PPC-1 ppc6: the advisor's profile half reads the plan-only figures in DIR
     * (win\serve.ps1 -Advise wrote them) with the machine and this configuration; no card. */
    if (!advise_dir.empty()) {
        if (fleet.models.size() != 1) {
            RAD_ERR("%s: --ppc-advise reads a profile of one model; the file names %zu", path.c_str(),
                    fleet.models.size());
            return 2;
        }
        return rad::ppc::advise_main(advise_dir, fleet.models.front().cfg, path, json, stdout);
    }
    return std::nullopt;
}

void Invocation::report_machine(bool supervisor) const {
    if (machine_report)
        (void)rad::ppc::machine_report_main(supervisor ? false : json, supervisor ? stderr : stdout);
}

int Invocation::check_config(const fleet::FleetConfig& fleet) const {
    /* Brilliance: the terms-of-use file too (server/terms.cpp), as a start would read it. */
    if (rad::server::load_terms_page(fleet.models.front().cfg.terms_file) < 0) return 2;
    for (const rad::fleet::ModelEntry& m : fleet.models)
        RAD_INFO("%s: model %s = %s, tp %d", path.c_str(), m.name.c_str(), m.cfg.model.c_str(),
                 m.cfg.tp);
    /* Brilliance: the listener and key as this parser read them -- the file's, or the
     * launcher's BRILLIANCE_SERVER_* over it (fleet/config.cpp) -- each with its source, so
     * win\serve.ps1 shows what a start would apply, even at a quieter log level.
     * A key itself is never printed. */
    const rad::Config& c = fleet.models.front().cfg;
    auto src = [&c](const char* flag) {
        const auto g = c.given.find(flag);
        return g != c.given.end() ? g->second : std::string("default");
    };
    const std::string key = c.api_key.empty()       ? std::string("none")
                          : !c.api_key_env.empty()  ? "env " + c.api_key_env + " (" + src("--api-key-env") + ")"
                                                    : "in the file (" + src("--api-key") + ")";
    rad::log_emit(rad::Log::Info, __FILE__, __LINE__,
                  "%s: server host %s (%s), port %d (%s), api key %s", path.c_str(), c.host.c_str(),
                  src("--host").c_str(), c.port, src("--port").c_str(), key.c_str());
    /* Brilliance: what serve.ps1 -Cpu and -Model apply over the file (BRILLIANCE_SERVER_KERNELS,
     * BRILLIANCE_MODEL_SPECULATION, BRILLIANCE_MODEL_PATH), with the source of each. */
    std::string kernels;
    for (const std::string& k : c.kernel_hierarchy) kernels += (kernels.empty() ? "" : ",") + k;
#if defined(_WIN32)
    if (host_only)
        RAD_INFO("%s: device host: the CPU only, HIP not asked (environment (BRILLIANCE_DEVICE))", path.c_str());
#endif
    RAD_INFO("%s: kernels %s (%s)", path.c_str(), kernels.empty() ? "every library found" : kernels.c_str(),
             src("--kernels").c_str());
    for (const rad::fleet::ModelEntry& m : fleet.models) {
        auto msrc = [&m](const char* flag) {
            const auto g = m.cfg.given.find(flag);
            return g != m.cfg.given.end() ? g->second : std::string("default");
        };
        /* Name each configured companion file and its source in the model summary. */
        std::string companions = m.cfg.draft_model.empty() ? std::string()
            : ", draft-model " + m.cfg.draft_model + " (" + msrc("--draft-model") + ")";
        if (!m.cfg.weight_sidecar.empty())
            companions += ", weight-sidecar " + m.cfg.weight_sidecar + " (" + msrc("--weight-sidecar") + ")";
        if (!m.cfg.override_chat_template.empty())
            companions += ", override-chat-template " + m.cfg.override_chat_template + " (" +
                          msrc("--override-chat-template") + ")";
        RAD_INFO("%s: model %s: model from %s, num-speculative-tokens %s (%s)%s", path.c_str(),
                 m.name.c_str(), msrc("--model").c_str(),
                 m.cfg.n_spec < 0 ? "auto" : std::to_string(m.cfg.n_spec).c_str(),
                 msrc("--num-speculative-tokens").c_str(), companions.c_str());
    }
    return 0;
}

}  // namespace rad::entry
#endif
