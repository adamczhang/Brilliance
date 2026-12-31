#include "entry.h"
#include "fleet/config.h"
#include "ppc/supervise.h"

#include <cstdlib>
#include <cstring>

namespace rad::entry {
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
int card_arguments(int argc, char** argv) {
    std::string path;
#else
Exit Invocation::parse() {
    bool plan_only_flag = false;
#endif
    int first_arg = 1;
#if defined(_WIN32) && !defined(BRL_BRT_CARD_CLI)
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
    return std::nullopt;
#endif
}

}  // namespace rad::entry
