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
#include "ppc/life.h"
#include "ppc/supervise.h"
#include "ppc/refusals.h"
#include "ppc/advise.h"     /* Brilliance, PPC-1 ppc6: --ppc-advise */
#include "ppc/auto.h"       /* Brilliance: process-per-card: auto */
#include "mem/vram_others.h"
#include "ppc/ctl.h"           /* Brilliance, PPC-1: a rank process joins its job first */
#include "util/stallwatch.h"
#include "util/stoplog.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

#if defined(_WIN32)
#include "device/device.h"   /* Brilliance: dev_host_only, for BRILLIANCE_DEVICE=host */
#include "device/before_start.h"   /* Brilliance: Available RAM before the first model */
#include "device/list_cards.h"   /* Brilliance (issue #7): radiance --list-cards */
#include "os/os.h"
#include "brt/brt.h"   /* Brilliance (BRT W1): the process's runtime host */
#include <brl_gpu_cpu_defaults.h>   /* Brilliance: a GPU server's OpenMP defaults */

#if !defined(BRL_BRT_CARD_CLI)
#include "brt/ppc_rank_win32.h"
namespace bound_rank = brl::brt::ppc_rank;
#include "brt/ppc_mailbox_win32.h"

// The private rank owns the immutable packet through process teardown. The
// release of Phase::Agreed publishes it to the declaration workers.
extern "C" __declspec(dllexport) int32_t __cdecl
brl_brt_ppc_check_mailbox_v1(const BrlBrtMailboxV1* e) noexcept {
    auto* a = bound_rank::active.get();
    if (!a) return -1;
    try {
        auto* ctl = rad::ppc::link_ctl();
        const auto live = [&] {
            return a->phase.load(std::memory_order_acquire) == bound_rank::Launch::Phase::Agreed &&
                   !a->rejected.load() && ctl && ctl->on() && ctl->header() &&
                   !ctl->aborted() && !ctl->stopped() && !rad::ppc::link_stop_requested() &&
                   !rad::ppc::link_abort_requested() &&
                   WaitForSingleObject(a->supervisor.get(), 0) == WAIT_TIMEOUT;
        };
        brl::brt::ppc_launch::Descriptor now{};
        if (live() && bound_rank::requested() &&
            brl::brt::ppc_launch::snapshot(*ctl, now) == bound_rank::Error::Ok &&
            !std::memcmp(&now, &a->packet, sizeof now) &&
            bound_rank::valid_join(a->packet, ctl->rank(), ctl->world(), GetCurrentProcessId(), e) &&
            live()) {
            char message[64];
            std::snprintf(message, sizeof message, "mailbox=%lld accepted",
                          static_cast<long long>(e->ordinal));
            a->receipt(message);
            return 0;
        }
    } catch (...) {}
    a->rejected.store(true);
    return -1;
}
#endif

#if defined(BRL_BRT_CARD_CLI)
// Linked only into win/tests' explicit HIP qualification executable.
bool brt_card_cli_init();
int brt_card_cli_run(const std::string& path);
#endif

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

#if defined(BRL_BRT_CARD_CLI)
static int radiance_main(int argc, char** argv) {
#else
static int radiance_main(int argc, char** argv, rad::ppc::RankLink& rank_link) {
#endif
    std::string path;
    int first_arg = 1;
#if !defined(BRL_BRT_CARD_CLI)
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
    bool plan_child = false;   /* Brilliance: the plan `process-per-card: auto` asks for (ppc/supervise.h) */
    bool machine_report = false, json = false;
    std::string advise_dir;   /* Brilliance, PPC-1 ppc6: --ppc-advise DIR (core/ppc/advise.h) */
    int ppc_rank = -1;   /* Brilliance, PPC-1: --ppc-rank r, a job's rank process (core/ppc/job.h) */
#endif
    for (int i = first_arg; i < argc; ++i) {
#if !defined(BRL_BRT_CARD_CLI)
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
        if (!std::strcmp(argv[i], "--ppc-plan")) { plan_child = true; continue; }
#endif
        if (!std::strcmp(argv[i], "--config") && i + 1 < argc && path.empty()) { path = argv[++i]; continue; }
        return refuse_flags(argc, argv);
    }
#if defined(BRL_BRT_CARD_CLI)
    // Use the parsed path once. The attempt owns Fleet validation inside
    // the provisional session, before dispatch or plugin loading.
    return brt_card_cli_run(path);
#else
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
    /* An offline mode (KL scoring, calibration, the diagnose workload) or the graph dump runs one
     * engine to its end and serves nothing; every other configuration is served by the fleet. */
    bool offline = false;
    for (const rad::fleet::ModelEntry& m : fleet.models)
        offline |= m.cfg.kld() || m.cfg.calib() || m.cfg.diagnose_mode() ||
                   m.cfg.autodiagnose_mode() || m.cfg.debug_graph;
    if (offline && !check && fleet.models.size() != 1) {
        RAD_ERR("%s: an offline mode or the graph dump runs one model; the file names %zu",
                path.c_str(), fleet.models.size());
        return 2;
    }

#if defined(_WIN32)
    /* Brilliance: what `process-per-card: auto` chose here, for the launch that has to take the other shape. */
    bool by_auto = false;
    std::vector<rad::Config> jobs;
    std::string plan_file;   /* named once, before the GPU runtime adds variables of its own (supervise.h) */
    rad::ppc::StartFacts facts;
    rad::ppc::StartChoice chosen;
    const rad::ppc::PlanFn plan_afresh = [&](rad::ppc::PlanFigures* f, std::string* why) {
        return rad::ppc::plan_afresh(path, plan_file, f, why);
    };
    /* The ranks, and a reload, read the shape as they read an operator's word. */
    auto take_shape = [&](bool split, const std::string& why) {
        _putenv_s(rad::ppc::kEnvPpc, split ? "1" : "0");
        _putenv_s(rad::ppc::kEnvShape, why.c_str());
    };
#endif
    /* Brilliance, PPC-1: with process-per-card (or BRILLIANCE_PPC=1) this process is the job's
     * supervisor: it never loads HIP and starts one rank process a card (core/ppc/supervise.h). A
     * rank process (the supervisor set BRILLIANCE_PPC_RANK) runs on below as the engine's. */
    {
        const rad::Config& c0 = fleet.models.front().cfg;
        std::string said, bad;
        bool ppc = rad::ppc::ppc_wanted(c0.process_per_card, std::getenv(rad::ppc::kEnvPpc), &said, &bad);
        if (!bad.empty()) RAD_WARN("%s", bad.c_str());
        const bool rank_process = std::getenv(rad::ppc::kEnvRank) != nullptr;
#if defined(_WIN32)
        std::string shape = "set by " + said;
        if (c0.ppc_auto && said != rad::ppc::kEnvPpc && !rank_process && ppc_rank < 0) {
            /* A plan or a graph dump is itself what a plan would run. */
            const bool plans = std::any_of(fleet.models.begin(), fleet.models.end(), [](const auto& m) {
                return m.cfg.plan_only || m.cfg.debug_graph; });
            jobs = rad::fleet::job_configs(fleet);
            facts = rad::ppc::start_facts();
            const rad::ppc::PlanFn kept = [&](rad::ppc::PlanFigures* f, std::string*) {
                return rad::ppc::plan_kept(plan_file, f);
            };
            const bool may_plan = !check && !plans;
            if (may_plan && jobs.size() == 1) plan_file = rad::ppc::plan_file(path, jobs.front());
            chosen = rad::ppc::choose_start(jobs, facts, may_plan ? plan_afresh : nullptr,
                                            may_plan ? kept : nullptr);
            by_auto = may_plan;
            said = "auto";
            shape = chosen.text();
            ppc = chosen.choice.shape == rad::ppc::Shape::Split;
            if (chosen.in.cards > 1) RAD_INFO("%s: process-per-card: %s", path.c_str(), shape.c_str());
            take_shape(ppc, shape);
        } else if (!rank_process) {
            _putenv_s(rad::ppc::kEnvShape, shape.c_str());
        }
#endif
        /* One card is one process already: it pins what a rank process would. */
        if (ppc && !rank_process && ppc_rank < 0 &&
            std::all_of(fleet.models.begin(), fleet.models.end(), [](const auto& m) { return m.cfg.tp < 2; })) {
            RAD_INFO("%s: process-per-card (%s): one card is one process, so this one serves it",
                     path.c_str(), said.c_str());
            for (auto& m : fleet.models) m.cfg.process_per_card = false;
#if defined(_WIN32)
            _putenv_s(rad::ppc::kEnvPpc, "0");
            _putenv_s(rad::ppc::kEnvShape, "one card is one process");
#endif
            ppc = false;
        }
#if defined(_WIN32)
        if (ppc_rank >= 0 && ppc && !check && !rank_process) {
            RAD_ERR("process-per-card: refusing supervisor dispatch for an incomplete rank invocation");
            return 2;
        }
        if (bound_rank::active && (!ppc || !rank_process || !bad.empty() ||
            !bound_rank::active->current() || ppc_rank != bound_rank::active->facts.rank)) {
            RAD_ERR("process-per-card: bound rank settings changed before joining");
            return 2;
        }
#endif
        if (ppc && check)
            RAD_INFO("%s: process-per-card on (%s): a supervisor and %d rank processes; job pin limit %s",
                     path.c_str(), said.c_str(), c0.tp,
                     c0.ppc_pin_limit_gib > 0 ? (std::to_string(c0.ppc_pin_limit_gib) + " GiB (ppc-pin-limit-gib)").c_str()
                                              : "the job's default");
        if (ppc && !check && !rank_process) {
            if (machine_report) (void)rad::ppc::machine_report_main(false, stderr);
#if defined(_WIN32)
            rad::ppc::Handover turn;
            const int rc = rad::ppc::supervise(argc, argv, rad::fleet::job_configs(fleet), path, &turn);
            if (!by_auto || chosen.kept_unix_s <= 0 || !turn.no_memory) return rc;
            /* A kept plan gives figures, never a refusal: planned afresh, once, and that decides. A stop from
             * here on is the fleet's to take. */
            rad::os::on_terminate(rad::fleet::note_stop);
            rad::ppc::shield_console_interrupt(false);
            rad::os::on_reload(rad::fleet::note_reload);
            if (rad::ppc::take_reload()) rad::fleet::note_reload(1);
            RAD_WARN("process-per-card: the job found no memory, and its shape came from a kept plan: that plan is "
                     "discarded and the model planned afresh");
            rad::ppc::plan_forget(plan_file);
            facts = rad::ppc::start_facts();
            chosen = rad::ppc::choose_start(jobs, facts, plan_afresh);
            if (rad::fleet::stop_requested()) return 0;
            if (chosen.choice.shape != rad::ppc::Shape::One) {
                RAD_ERR("process-per-card: a fresh plan chooses the same (%s): the refusal above stands",
                        chosen.text().c_str());
                return rc;
            }
            RAD_WARN("process-per-card: this launch goes on in one process: %s", chosen.text().c_str());
            take_shape(false, chosen.text());
#else
            return rad::ppc::supervise(argc, argv, rad::fleet::job_configs(fleet), path);
#endif
        }
    }
#if defined(_WIN32)
    /* Brilliance: Available RAM before this server takes any, for the first model's host check
     * (device/before_start.h). A job's is its supervisor's. */
    if (!check && ppc_rank < 0 && !std::getenv(rad::ppc::kEnvRank))
        rad::process_before_start.set(rad::os::mem_info().avail, rad::rad_mono_ns());
    /* Brilliance: this process serves every rank itself on GPUs. Before a kernel library can start
     * the OpenMP runtime, give it what the process-per-card supervisor gives its rank processes
     * (win/compat/include/brl_gpu_cpu_defaults.h): idle workers sleep instead of spinning, and
     * with several ranks each rank thread's team is its part of the CPUs. A rank process has its
     * supervisor's settings already, and a CPU-only server computes on those teams. */
    if (!check && ppc_rank < 0 && !std::getenv(rad::ppc::kEnvRank) && !(host_only && *host_only)) {
        int ranks = 1;
        for (const auto& m : fleet.models) ranks = std::max(ranks, m.cfg.tp);
        bool had_team = false;
        const brl::GpuCpuDefaults d = brl::apply_gpu_cpu_defaults(ranks, &had_team);
        RAD_INFO("server: OpenMP in this process (%d rank%s): team %s, wait %s", ranks,
                 ranks == 1 ? "" : "s", brl::gpu_cpu_team_said(d, had_team).c_str(),
                 brl::gpu_cpu_wait_said(d));
    }
#endif
    if (machine_report) (void)rad::ppc::machine_report_main(json, stdout);
    /* Brilliance, PPC-1 (ppc4-engine): a rank process holds rank `ppc_rank` of the job. The leader
     * (rank 0) serves through the fleet like any one-model start; a follower has no listener: it
     * starts its engine and follows the leader's steps (Engine::follow) until the job stops. */
    if (ppc_rank >= 0) {
        /* The supervisor says which card every process has; from that and the file each works out
         * which rank of which model is its own (fleet::rank_view). Without it (a bound launch, a rank
         * started by hand), and in an offline run, which has no fleet to open a session, the job is one
         * model on the job's own link. */
        const std::vector<int> cards = rad::ppc::parse_card_list(std::getenv(rad::ppc::kEnvCards));
        int world = fleet.models[0].cfg.tp;
        bool sessions = !cards.empty() && !offline;
#if defined(_WIN32)
        if (bound_rank::active) sessions = false;
#endif
        if (sessions) {
            std::string why;
            if (!rad::fleet::rank_view(&fleet, ppc_rank, cards,
                                       rad::ppc::parse_card_list(std::getenv(rad::ppc::kEnvUsable)), &why)) {
                RAD_ERR("%s: %s", path.c_str(), why.c_str());
                return 2;
            }
            world = (int)cards.size();
        } else {
            if (fleet.models.size() != 1) {
                RAD_ERR("%s: --ppc-rank %d: %s does not list the job's cards, and the file names %zu models",
                        path.c_str(), ppc_rank, rad::ppc::kEnvCards, fleet.models.size());
                return 2;
            }
            fleet.models[0].cfg.ppc_rank = ppc_rank;
            /* The file's card numbers are the ones one process counts; this rank's is the supervisor's
             * to say. */
            if (const char* card = std::getenv(rad::ppc::kEnvRankCard); card && *card)
                rad::fleet::keep_rank_card(&fleet, std::atoi(card));
        }
        /* The models named by repository: the supervisor fetched them once for every rank. */
        for (rad::fleet::ModelEntry& m : fleet.models)
            rad::ppc::hand_model(&m.cfg, m.name, std::getenv(rad::ppc::kEnvModels));
        /* The job link first (core/ppc/ctl.h), before the fleet builds the server: the fleet and the
         * engine find it made. */
        if (!check) {
            const char* job = std::getenv(rad::ppc::kEnvJob);
            if (!job || !*job) {
                RAD_ERR("--ppc-rank %d: %s does not name a job (the supervisor sets it)", ppc_rank,
                        rad::ppc::kEnvJob);
                return 2;
            }
            if (const int ls = rank_link.start(job, ppc_rank, world); ls < 0) {
                RAD_ERR("process-per-card: rank %d could not join job %s: %s", ppc_rank, job,
                        rad_strerror(ls));
                return 2;
            }
#if defined(_WIN32)
            auto* ctl = rad::ppc::link_ctl();
            if (!ctl) return 2;
            if (auto* launch = bound_rank::active.get()) {
                const auto e = launch->join(*ctl, fleet);
                if (e != bound_rank::Error::Ok) {
                    bound_rank::fail(*ctl, "descriptor", e);
                    return 2;
                }
            } else if (ctl->header()->launch_bytes.load(std::memory_order_acquire)) {
                bound_rank::fail(*ctl, "unbound descriptor", bound_rank::Error::Implementation);
                return 2;
            }
#endif
        }
        if (ppc_rank > 0 && !check && sessions) return rad::fleet::follow(fleet);
        if (ppc_rank > 0 && !check) {
            rad::Config fc = fleet.models[0].cfg;
            /* What the leader's fleet gives its engine: the reserves, and the card they name. */
            fc.card_headroom_mib = rad::fleet::card_headroom_for(fleet, fleet.models[0]);
            if (!fc.card_headroom_mib.empty()) fc.devices.assign(1, 0);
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
            /* Record the start before leaving. The supervisor still posts the abort on exit.
             * A cancelled peer is already leaving because of the job's stop or abort. */
            if (fs < 0 && fs != RAD_E_CANCELLED)
                if (auto* ctl = rad::ppc::link_ctl()) ctl->post_error(fs, rad::ppc::kStartStep);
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

    if (!offline) {
#if defined(_WIN32)
        if (by_auto) rad::ppc::one_check.room = chosen.check_room;
#endif
        const int rc = rad::fleet::run(fleet);
#if defined(_WIN32)
        if (rc != 0 && rad::ppc::one_check.over() && !rad::fleet::stop_requested()) {
            /* The start had the exact figure and pinned nothing (ppc/auto.h, OneCheck). The figure is kept, so
             * the next start takes the right shape at once. */
            rad::ppc::PlanFigures exact;
            exact.shape = "one";
            exact.world = jobs.front().tp;
            exact.admitted = true;
            exact.pins = rad::ppc::one_check.pins;
            exact.kv_pins = rad::ppc::one_check.kv;
            exact.spare_pins = rad::ppc::one_check.spare;
            const bool written = rad::ppc::plan_keep(plan_file, exact);
            /* What the next start of this file will choose, with what was written. */
            const bool next_splits = rad::ppc::choose_start(jobs, facts, {}, [&](rad::ppc::PlanFigures* f, std::string*) {
                *f = exact;
                return written;
            }).choice.shape == rad::ppc::Shape::Split;
            const rad::ppc::StartChoice now = rad::ppc::choose_planned(jobs.front(), facts, exact);
            RAD_WARN("process-per-card: auto counted on one process pinning %s (%s), and the model needs %s of the %s "
                     "it may pin: nothing was pinned, and this launch goes on with one process per card",
                     rad::ppc::gib_text(chosen.choice.pins).c_str(),
                     chosen.kept_unix_s > 0 ? "a kept plan" : chosen.in.planned ? "its plan" : "an estimate",
                     rad::ppc::gib_text(now.choice.pins).c_str(), rad::ppc::gib_text(now.choice.room).c_str());
            /* This process has the GPU runtime loaded and keeps it: each rank's plan counts what that holds. */
            std::vector<rad::StayedCard> stayed;
            std::vector<std::string> bdfs;
            for (int d = 0; d < rad_dev_count(); ++d) bdfs.push_back(rad::dev_pci_address(d));
            const std::vector<rad::VramHolders> held = rad::read_vram_holders(bdfs);
            for (int d = 0; d < (int)bdfs.size(); ++d) {
                RadDeviceProps p{};
                if (rad::device_is_host() || rad::dev_integrated(d) || rad_dev_props(d, &p) < 0) continue;
                if (!held[(size_t)d].known) {
                    RAD_WARN("process-per-card: card %d (%s): what this first process still holds of it could not "
                             "be read; the ranks' plans go by the free reading alone", d, bdfs[(size_t)d].c_str());
                    continue;
                }
                const int64_t self = held[(size_t)d].self;
                stayed.push_back({ bdfs[(size_t)d], self, std::max<int64_t>(p.vram_bytes - p.vram_free - self, 0) });
                RAD_INFO("process-per-card: card %d (%s): this first process still holds %.1f MiB of it until it "
                         "exits; the rank's plan counts that. %s", d, bdfs[(size_t)d].c_str(),
                         (double)self / (1 << 20),
                         next_splits ? "The next start holds none"
                                     : "The next start cannot go by this one's figures and can hold as much again");
            }
            _putenv_s(rad::ppc::kEnvStayed, rad::stayed_text(stayed).c_str());
            take_shape(true, now.text());
            rad::ppc::Handover turn;
            turn.stopped = rad::fleet::stop_requested;
            turn.reload = rad::fleet::take_reload;
            /* A journal named as one file is rank 0's from here on. */
            rad::stoplog::finish("this launch goes on with one process per card; rank 0 keeps the journal");
            return rad::ppc::supervise(argc, argv, jobs, path, &turn);
        }
#endif
        /* Brilliance, PPC-1: every model has left; now the follower processes may. After a failure
         * they leave on the supervisor's abort. */
        if (rad::ppc::Ctl* job = ppc_rank == 0 ? rad::ppc::link_ctl() : nullptr;
            job && std::getenv(rad::ppc::kEnvCards)) {
            if (rc == 0 && !job->aborted()) rad::ppc::leader_stopped(*job);
            rad::ppc::rank_leaving(*job, rc != 0);
        }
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

    rad::Config cfg = std::move(fleet.models[0].cfg);
    /* Brilliance: the per-card reserves the fleet's load gives a served model (memory. and the
     * model's own card-headroom-mib); an offline run has no fleet, and went without them. */
    cfg.card_headroom_mib = rad::fleet::card_headroom_for(fleet, fleet.models[0]);
    if (ppc_rank >= 0 && !cfg.card_headroom_mib.empty()) cfg.devices.assign(1, 0);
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
#endif  // BRL_BRT_CARD_CLI
}

#if !defined(BRL_BRT_CARD_CLI)
static int radiance_entry(int argc, char** argv) {
#if defined(_WIN32)
    const bool bound = bound_rank::requested();
#endif
    return rad::ppc::run_rank_entry([&](rad::ppc::RankLink& link) {
#if defined(_WIN32)
        if (bound) {
            if (bound_rank::command(argc, argv) && !bound_rank::active &&
                !std::getenv("BRILLIANCE_DEVICE")) {
                bound_rank::active = std::make_unique<bound_rank::Launch>();
                const int rc = radiance_main(argc, argv, link);
                const auto& launch = *bound_rank::active;
                if (rc == 0 && (launch.phase != bound_rank::Launch::Phase::Agreed ||
                                launch.rejected.load() || !launch.mapping.complete())) {
                    RAD_ERR("process-per-card: incomplete bound agreement or container release");
                    return 1;
                }
                if (rc == 0) launch.receipt("released");
                return rc;
            }
            RAD_ERR("process-per-card: invalid bound rank invocation");
            return 2;
        }
#endif
        return radiance_main(argc, argv, link);
    }, [&](rad::ppc::Ctl* ctl) {
#if defined(_WIN32)
        if (bound) {
            RAD_ERR("process-per-card: bound rank startup exception");
            if (ctl) bound_rank::fail(*ctl, "exception", bound_rank::Error::Incomplete);
            return;
        }
#endif
        if (!ctl && !std::getenv(rad::ppc::kEnvRank)) throw;
        RAD_ERR("process-per-card: rank startup exception");
    });
}
#endif

#if !defined(_WIN32)
int main(int argc, char** argv) {
    return radiance_entry(argc, argv);
}
#else
/* Brilliance (BRT W1, win/brt/brt.h): radiance_main inside the process's one runtime host. The
 * host starts before anything can reach the device -- on the console, on a service's thread once
 * its --env-from-file values are set, and in every process-per-card rank (the same entry) -- so
 * a stale implementation override is refused here, exit 2, before any device or model work. The host stops at every return;
 * a stop is safe to repeat. Nothing here runs per request or per token. */
static int radiance_hosted(int argc, char** argv) {
    std::string why;
    if (!brl::brt::process_bootstrap("radiance", &why)) {
        RAD_ERR("%s", why.c_str());
        brl::brt::process_stop();
        return 2;
    }
#if defined(BRL_BRT_CARD_CLI)
    // No probe, rank, supervisor or other verb may run in this image.
    // On dispatch the attempt owns stop, including its post-stop ledger check.
    if (argc == 3 && !std::strcmp(argv[1], "--config") && *argv[2]) {
        try { return radiance_main(argc, argv); }
        catch (...) {}  // keep parser exceptions off the observation channel
    }
    brl::brt::process_stop();
    return 2;
#else
    struct HostStop {
        ~HostStop() { brl::brt::process_stop(); }
    } host_stop;
    return radiance_entry(argc, argv);
#endif
}

#if !defined(BRL_BRT_CARD_CLI)
/* Brilliance (BRT W1): `radiance --list-cards` is its own process entry and asks the HIP runtime
 * directly (win/device/list_cards.cpp), not through dispatch's gate, so its host starts here,
 * before the command line is read and before any HIP call. A stale override
 * exits 2 before writing the card list to stdout or to a file. */
static int list_cards_hosted(int argc, char** argv) {
    std::string why;
    if (!brl::brt::process_bootstrap("radiance --list-cards", &why)) {
        std::fprintf(stderr, "%s\n", why.c_str());
        std::fflush(stderr);
        brl::brt::process_stop();
        return 2;
    }
    const int rc = rad::list_cards_main(argc, argv);
    brl::brt::process_stop();
    return rc;
}
#endif

/* Brilliance: `radiance --service NAME --config FILE ...` is what the Service Control Manager
 * starts; it runs radiance_main on the service's thread and turns a service stop into the drain
 * Ctrl-Break starts (win/SERVICE.md). Every other command line is radiance_main's, unchanged. */
int main(int argc, char** argv) {
#if defined(BRL_BRT_CARD_CLI)
    // Isolate diagnostics and arm the native monitor even before bootstrap.
    // The shared attempt applies process_init once after the lease checks.
    if (!brt_card_cli_init()) return 2;
#else
    if (bound_rank::requested() && !bound_rank::command(argc, argv)) {
        std::fputs("process-per-card: bound launch requires --config FILE --ppc-rank N\n", stderr);
        return 2;
    }
    /* Brilliance (issue #7): the native calls win\tools\stop-server.ps1, serve.ps1's card probe
     * and serve.ps1 -Install used to compile into PowerShell (Add-Type), which antivirus heuristics
     * flag in the package. Each is the whole command line's first word and runs before anything
     * else here: no priority change, no service, no engine. --list-cards alone reaches the device,
     * so it alone starts the runtime host first (list_cards_hosted); the other two touch no card. */
    if (argc >= 2) {
        const int i = 1;
        if (!std::strcmp(argv[i], "--send-ctrl-break")) return rad::os::send_ctrl_break_main(argc, argv);
        if (!std::strcmp(argv[i], "--list-cards")) return list_cards_hosted(argc, argv);
        if (!std::strcmp(argv[i], "--service-config")) return rad::os::service_config_main(argc, argv);
    }
    /* process_init's W lines through the logger, so the startup report's FINDINGS counts them. */
    rad::os::set_log_sink(&rad::log_line_at);
    /* A service runs process_init itself, once its --env-from-file values are set: its
     * BRILLIANCE_PRIORITY and BRILLIANCE_CPUS count, and what they did goes to its log. */
    if (rad::os::service_wanted(argc, argv)) return rad::os::service_main(argc, argv, radiance_hosted);
    /* Above Normal priority, power throttling off, a 1 ms timer (os.h), before anything starts:
     * the HIP runtime's own submit threads inherit the class, and a build or test run beside the
     * server at Normal then cannot starve them. */
    rad::os::process_init();
#endif
    return radiance_hosted(argc, argv);
}
#endif
