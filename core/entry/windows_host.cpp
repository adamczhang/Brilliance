#include "entry.h"
#include "rad_internal.h"
#include "brt/brt.h"
#include "device/list_cards.h"
#include "os/os.h"
#if !defined(BRL_BRT_CARD_CLI)
#include "device/device.h"
#include "util/stoplog.h"
#endif

#include <cstdio>
#include <cstring>

namespace rad::entry {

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
        try { return card_arguments(argc, argv); }
        catch (...) {}  // keep parser exceptions off the observation channel
    }
    brl::brt::process_stop();
    return 2;
#else
    struct HostStop {
        ~HostStop() {
            // DLL atexit runs under the loader lock. Drain the paging cache
            // while the device is live and join the journal watcher here,
            // leaving their idempotent exit handlers with no work.
            (void)rad::dev_page_trim_scratch();
            brl::brt::process_stop();
            rad::stoplog::finish("engine return");
        }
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
    struct ListStop {
        ~ListStop() { brl::brt::process_stop(); }
    } list_stop;
    return rad::list_cards_main(argc, argv);
}

Exit early_verb(int argc, char** argv) {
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
    return std::nullopt;
}
#endif

/* Brilliance: `radiance --service NAME --config FILE ...` is what the Service Control Manager
 * starts; it runs radiance_main on the service's thread and turns a service stop into the drain
 * Ctrl-Break starts (win/SERVICE.md). Every other command line is radiance_main's, unchanged. */
int windows_host(int argc, char** argv) {
#if !defined(BRL_BRT_CARD_CLI)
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

}  // namespace rad::entry
