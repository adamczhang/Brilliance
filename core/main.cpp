/* main.cpp -- the entry point: turns a YAML file into engine.h's startup sequence and a status
 * into an exit code. The file's format is fleet/config.h (docs/MULTIMODEL.md §4).
 */
#include "engine.h"
#include "device/device.h"
#include "fleet/config.h"
#include "fleet/fleet.h"
#include "hf_model.h"
#include "server/server.h"
#include "ppc/job.h"         /* Brilliance, PPC-1: the process-per-card switch */
#include "ppc/supervise.h"
#include "ppc/advise.h"     /* Brilliance, PPC-1 ppc6: --ppc-advise */
#include "ppc/ctl.h"           /* Brilliance, PPC-1: a rank process joins its job first */
#include "util/stallwatch.h"
#include "util/stoplog.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

#if defined(_WIN32)
#include "device/device.h"   /* Brilliance: dev_host_only, for BRILLIANCE_DEVICE=host */
#include "device/list_cards.h"   /* Brilliance (issue #7): radiance --list-cards */
#include "os/os.h"

#include <cstdlib>
#endif

namespace {

/* The command line before 2.0 configured one model with flags. It is refused with the same
 * settings written as a file, so moving over is a copy. */
int refuse_flags(int argc, char** argv) {
    RAD_ERR("radiance takes its settings from a YAML file: radiance --config FILE "
            "(radiance --help lists the keys). This command line as a file:");
    fprintf(stderr, "\n%s\n", rad::fleet::yaml_from_args(argc, argv).c_str());
    return 2;
}

}  // namespace

#if defined(_WIN32)
/* Brilliance: radiance's main, entered through the main() at the end of this file, which runs it
 * as a Windows service when the command line says --service (win/os/service.h). */
static int radiance_main(int argc, char** argv) {
#else
int main(int argc, char** argv) {
#endif
    std::string path;
    int first_arg = 1;
#if defined(_WIN32)
    int estimate_bus = -1;
    // This entry point accepts exactly one plan invocation. Never reparse it as a server command.
    if (argc > 1 && !std::strcmp(argv[1], "--estimate-gpu-memory")) {
        char* end = nullptr;
        const long bus = argc == 5 ? std::strtol(argv[2], &end, 10) : -1;
        if (bus < 0 || bus > 255 || end == argv[2] || *end || std::strcmp(argv[3], "--config")) {
            RAD_ERR("usage: radiance --estimate-gpu-memory PCI-BUS --config FILE");
            return 2;
        }
        estimate_bus = (int)bus;
        path = argv[4];
        first_arg = argc;
        const char* visible = std::getenv("HIP_VISIBLE_DEVICES");
        const std::string mask = visible ? visible : "";
        const char* device = std::getenv("BRILLIANCE_DEVICE");
        if (mask.empty() || mask.find_first_not_of("0123456789") != std::string::npos ||
            (device && *device)) {
            RAD_ERR("GPU memory estimate requires a single-device HIP visibility mask");
            return 2;
        }
    }
#endif
    bool check = false;
    bool plan_only_flag = false;
    bool machine_report = false, json = false;
    std::string advise_dir;   /* Brilliance, PPC-1 ppc6: --ppc-advise DIR (core/ppc/advise.h) */
    int ppc_rank = -1;   /* Brilliance, PPC-1: --ppc-rank r, a job's rank process (core/ppc/job.h) */
    for (int i = first_arg; i < argc; ++i) {
        /* Brilliance, PPC-1 (core/ppc/supervise.h): the supervisor's probe child names the cards;
         * the advisor's machine report reads RAM and the cards' budgets with no GPU touched. */
        if (!std::strcmp(argv[i], "--ppc-probe")) return rad::ppc::probe_main();
        if (!std::strcmp(argv[i], "--machine-report")) { machine_report = true; continue; }
        if (!std::strcmp(argv[i], "--ppc-advise") && i + 1 < argc) { advise_dir = argv[++i]; continue; }
        if (!std::strcmp(argv[i], "--json") && (machine_report || !advise_dir.empty())) { json = true; continue; }
        if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) {
            rad::fleet::print_reference(stdout);
            return 0;
        }
        if (!std::strcmp(argv[i], "--ppc-rank") && i + 1 < argc) {
            char* end = nullptr;
            const long r = std::strtol(argv[++i], &end, 10);
            if (!end || *end || r < 0 || r >= 64) {
                RAD_ERR("--ppc-rank takes a rank number, not '%s'", argv[i]);
                return 2;
            }
            ppc_rank = (int)r;
            continue;
        }
        if (!std::strcmp(argv[i], "--check")) { check = true; continue; }
        if (!std::strcmp(argv[i], "--plan-only")) { plan_only_flag = true; continue; }
        if (!std::strcmp(argv[i], "--config") && i + 1 < argc && path.empty()) { path = argv[++i]; continue; }
        return refuse_flags(argc, argv);
    }
    if (machine_report && path.empty()) return rad::ppc::machine_report_main(json, stdout);
    if (!advise_dir.empty() && path.empty()) {
        RAD_ERR("--ppc-advise DIR needs --config FILE (the profile the figures in DIR were planned from)");
        return 2;
    }
    if (path.empty()) {
        if (argc > 1) return refuse_flags(argc, argv);
        rad::fleet::print_reference(stderr);
        return 2;
    }
    if (plan_only_flag) {
        RAD_ERR("--plan-only is a YAML setting. Copy the configuration with only the model you "
                "want to plan, and add 'plan-only: true' to that model's entry. Run "
                "radiance --config FILE with the copy and expose only the intended cards "
                "to the GPU runtime.");
        return 2;
    }

#if defined(_WIN32)
    /* Brilliance: BRILLIANCE_DEVICE=host (win\serve.ps1 -Cpu): this process uses no GPU. As
     * rad-convert does, before anything can start HIP: every device is hidden from the HIP runtime
     * and backend selection takes the host backend without asking HIP for a single device, so no
     * card is touched. It is asked for, never a fallback: serve.ps1 sets it only for -Cpu. */
    const char* host_only = std::getenv("BRILLIANCE_DEVICE");
    if (host_only && *host_only) {
        if (std::strcmp(host_only, "host") != 0) {
            RAD_ERR("BRILLIANCE_DEVICE takes host (serve on the CPU, no GPU touched), not '%s'", host_only);
            return 2;
        }
        _putenv_s("HIP_VISIBLE_DEVICES", "-1");
        rad::dev_host_only();
    }
#endif

    rad::fleet::FleetConfig fleet;
    if (rad::fleet::load(path, &fleet) != RAD_OK) return 2;
    if (fleet.log_set) rad::log_set_level(fleet.log);

    /* Keys the file may set that this build does not act on yet are refused rather than
     * ignored. */
    if (const std::string u = rad::fleet::unsupported(fleet); !u.empty()) {
        RAD_ERR("%s: this build does not act on %s yet; remove them", path.c_str(), u.c_str());
        return 2;
    }
    /* plugin-options are checked against what the plugins declare before anything is served or
     * loaded, so a misspelt key stops the process here, as it does at --check. */
    if (rad::fleet::check_plugin_options(fleet, check) != RAD_OK) return 2;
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
            c.kld() || c.calib() || c.diagnose_mode() || c.debug_graph || !c.prefill_model.empty() ||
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
    /* Brilliance, PPC-1: with process-per-card (or BRILLIANCE_PPC=1) this process is the job's
     * supervisor: it never loads HIP and starts one rank process a card (core/ppc/supervise.h). A
     * rank process (the supervisor set BRILLIANCE_PPC_RANK) runs on below as the engine's. */
    {
        const rad::Config& c0 = fleet.models.front().cfg;
        std::string said, bad;
        const bool ppc = rad::ppc::ppc_wanted(c0.process_per_card, std::getenv(rad::ppc::kEnvPpc), &said, &bad);
        if (!bad.empty()) RAD_WARN("%s", bad.c_str());
        const bool rank_process = std::getenv(rad::ppc::kEnvRank) != nullptr;
        if (ppc && check)
            RAD_INFO("%s: process-per-card on (%s): a supervisor and %d rank processes; job pin limit %s",
                     path.c_str(), said.c_str(), c0.tp,
                     c0.ppc_pin_limit_gib > 0 ? (std::to_string(c0.ppc_pin_limit_gib) + " GiB (ppc-pin-limit-gib)").c_str()
                                              : "the job's default");
        if (ppc && !check && !rank_process) {
            if (fleet.models.size() != 1) {
                RAD_ERR("%s: process-per-card serves one model; the file names %zu", path.c_str(),
                        fleet.models.size());
                return 2;
            }
            if (machine_report) (void)rad::ppc::machine_report_main(false, stderr);
            return rad::ppc::supervise(argc, argv, c0, path);
        }
    }
    if (machine_report) (void)rad::ppc::machine_report_main(json, stdout);
    /* Brilliance, PPC-1 (ppc4-engine): a rank process holds rank `ppc_rank` of the job. The leader
     * (rank 0) serves through the fleet like any one-model start; a follower has no listener: it
     * starts its engine and follows the leader's steps (Engine::follow) until the job stops. */
    if (ppc_rank >= 0) {
        if (fleet.models.size() != 1) {
            RAD_ERR("%s: a process-per-card job serves one model; the file names %zu", path.c_str(),
                    fleet.models.size());
            return 2;
        }
        fleet.models[0].cfg.ppc_rank = ppc_rank;
        /* The job link first (core/ppc/ctl.h), before the fleet builds the server: the server
         * refuses media per request when a link is up (server.cpp), and the engine finds the link
         * made. */
        if (!check) {
            const char* job = std::getenv(rad::ppc::kEnvJob);
            if (!job || !*job) {
                RAD_ERR("--ppc-rank %d: %s does not name a job (the supervisor sets it)", ppc_rank,
                        rad::ppc::kEnvJob);
                return 2;
            }
            if (const int ls = rad::ppc::link_start(job, ppc_rank, fleet.models[0].cfg.tp); ls < 0) {
                RAD_ERR("process-per-card: rank %d could not join job %s: %s", ppc_rank, job,
                        rad_strerror(ls));
                return 2;
            }
        }
        if (ppc_rank > 0 && !check) {
            rad::Config fc = fleet.models[0].cfg;
            if (!rad::resolve_hf_model(fc)) return 1;
            rad::Engine follower(std::move(fc));
            auto watch = std::make_unique<rad::StallWatch>("startup", 120000);
            int fs = follower.start();
            watch.reset();   /* startup ends here; following has no bound of its own */
            /* Brilliance (ppc6): a --plan-only job stops every rank after its admitted plan, as one
             * process does; that is the mode's success, not a failure to report. */
            if (fs == RAD_E_CANCELLED && follower.plan_only_admitted()) {
                RAD_INFO("--plan-only: rank %d stopped before loading (admitted)", ppc_rank);
                return 0;
            }
            if (fs >= 0) fs = follower.follow();
            if (fs < 0 && fs != RAD_E_CANCELLED)
                RAD_ERR("process-per-card: rank %d stopped: %s", ppc_rank, rad_strerror(fs));
            rad::stoplog::note("process.main_return", "ppc rank %d status %d", ppc_rank, fs);
            return fs < 0 ? 1 : 0;
        }
    }
    if (check) {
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
        if (host_only && *host_only)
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

    /* An offline mode (KL scoring, calibration, the diagnose workload) or the graph dump runs one
     * engine to its end and serves nothing; every other configuration is served by the fleet. */
    bool offline = false;
    for (const rad::fleet::ModelEntry& m : fleet.models)
        offline |= m.cfg.kld() || m.cfg.calib() || m.cfg.diagnose_mode() || m.cfg.debug_graph;
    if (!offline) {
        const int rc = rad::fleet::run(fleet);
        /* Brilliance: the stop journal's last record from the server's own code (util/stoplog.h);
         * its CLOSE at exit follows, then the runtime libraries unload. */
        rad::stoplog::note("process.main_return", "status %d", rc);
#if defined(_WIN32)
        return rc;
#else
        rad::rad_dev_flush_stamps();
        fflush(nullptr);
        std::_Exit(rc);
#endif
    }
    if (fleet.models.size() != 1) {
        RAD_ERR("%s: an offline mode or the graph dump runs one model; the file names %zu",
                path.c_str(), fleet.models.size());
        return 2;
    }

    rad::Config cfg = std::move(fleet.models[0].cfg);
    /* Brilliance: the per-card reserves the fleet's load gives a served model (memory. and the
     * model's own card-headroom-mib); an offline run has no fleet, and went without them. */
    cfg.card_headroom_mib = rad::fleet::card_headroom_for(fleet, fleet.models[0]);
    if (cfg.proceed_incompatible) rad::Engine::print_unsupported_banner();

    if (!rad::resolve_hf_model(cfg)) return 1;   /* a repo id: fetched, and `model` points at it */

    int rc = 0;
    {
    rad::Engine engine(std::move(cfg));

    /* A startup that stops logging reports where it waits (util/stallwatch.h). Two minutes
     * comfortably covers the slowest normal step, such as a container read from a slow disk. The
     * watch goes on into serve() and ends when the server listens. */
    auto watch = std::make_unique<rad::StallWatch>("startup", 120000);
    int s = engine.start();
    if (s < 0 || engine.config().debug_graph) watch.reset();
    if (s < 0) {
        /* start() logged the error; the report adds the machine and the decisions made so far. */
        engine.print_startup_report(s);
        rc = 1;
        goto out;
    }

    if (engine.config().debug_graph) {
        rc = engine.dump();
    } else {
        s = engine.serve(std::move(watch));
        if (s < 0) {
            /* serve() can also refuse before listening (e.g. a template default the template
             * rejects, an unholdable thinking budget). */
            if (!engine.startup_report_printed()) engine.print_startup_report(s);
            rc = 1;
        }
    }
    out:
        ;
    }
#if defined(_WIN32)
    rad::stoplog::note("process.main_return", "status %d", rc);
    return rc != 0 ? 1 : 0;
#else
    /* ~Engine() has now run: the device fences drained, the stats files and reports are closed.
     * Returning through exit() runs libamdhip64's atexit destructors, which can deadlock on a
     * runtime mutex held by parked HIP worker threads after a tiered model run. Since the engine
     * already fenced the devices and the OS reclaims device state on fd close, flush buffered
     * RADIANCE_AQL_STAMP rows and stdio here and exit directly. */
    rad::rad_dev_flush_stamps();
    fflush(nullptr);
    std::_Exit(rc != 0 ? 1 : 0);
#endif
}

#if defined(_WIN32)
/* Brilliance: `radiance --service NAME --config FILE ...` is what the Service Control Manager
 * starts; it runs radiance_main on the service's thread and turns a service stop into the drain
 * Ctrl-Break starts (win/SERVICE.md). Every other command line is radiance_main's, unchanged. */
int main(int argc, char** argv) {
    /* Brilliance (issue #7): the native calls win\tools\stop-server.ps1, serve.ps1's card probe
     * and serve.ps1 -Install used to compile into PowerShell (Add-Type), which antivirus heuristics
     * flag in the package. Each is the whole command line's first word and runs before anything
     * else here: no priority change, no service, no engine. */
    if (argc >= 2) {
        const int i = 1;
        if (!std::strcmp(argv[i], "--send-ctrl-break")) return rad::os::send_ctrl_break_main(argc, argv);
        if (!std::strcmp(argv[i], "--list-cards")) return rad::list_cards_main(argc, argv);
        if (!std::strcmp(argv[i], "--service-config")) return rad::os::service_config_main(argc, argv);
    }
    /* process_init's W lines through the logger, so the startup report's FINDINGS counts them. */
    rad::os::set_log_sink(&rad::log_line_at);
    /* A service runs process_init itself, once its --env-from-file values are set: its
     * BRILLIANCE_PRIORITY and BRILLIANCE_CPUS count, and what they did goes to its log. */
    if (rad::os::service_wanted(argc, argv)) return rad::os::service_main(argc, argv, radiance_main);
    /* Above Normal priority, power throttling off, a 1 ms timer (os.h), before anything starts:
     * the HIP runtime's own submit threads inherit the class, and a build or test run beside the
     * server at Normal then cannot starve them. */
    rad::os::process_init();
    return radiance_main(argc, argv);
}
#endif
