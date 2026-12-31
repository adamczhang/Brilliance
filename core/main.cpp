/* main.cpp -- the entry point: turns a YAML file into engine.h's startup sequence and a status
 * into an exit code. The file's format is fleet/config.h (docs/MULTIMODEL.md §4).
 */
#include "entry/entry.h"

#if defined(_WIN32)
#include <cstdio>
#if !defined(BRL_BRT_CARD_CLI)
#include <cstdint>
#define BRL_PRIVATE_ABI(symbol) extern "C" std::uint32_t symbol(std::uint32_t) noexcept;
#include "rank_modules.h"
#undef BRL_PRIVATE_ABI
#endif
#endif

#if !defined(BRL_BRT_CARD_CLI)
namespace rad::entry {

int radiance_main(int argc, char** argv, ppc::RankLink& rank_link) {
    Invocation cmd(argc, argv);
    if (auto rc = cmd.parse()) return *rc;
#if defined(_WIN32)
    if (auto rc = cmd.select_device()) return *rc;
#endif
    fleet::FleetConfig fleet;
    if (auto rc = cmd.load(fleet)) return *rc;
    if (auto rc = cmd.diagnostics(fleet)) return *rc;
    if (auto rc = cmd.select_mode(fleet)) return *rc;

    PpcPlan plan;
    if (auto rc = cmd.coordinate(fleet, plan)) return *rc;
#if defined(_WIN32)
    cmd.apply_defaults(fleet);
#endif
    cmd.report_machine();
    if (auto rc = cmd.join_rank(fleet, rank_link)) return *rc;
    if (cmd.check) return cmd.check_config(fleet);
    if (!cmd.offline) return cmd.run_fleet(fleet, plan);
    return cmd.run_offline(fleet);
}

}  // namespace rad::entry
#endif

#if defined(_WIN32) && !defined(BRL_BRT_CARD_CLI)
// Only the Windows server has a launcher. Keep exceptions inside the engine
// and pass only the original CRT arguments and exit status across its C ABI.
extern "C" __declspec(dllexport) int __cdecl brl_engine_main_v1(int argc, char** argv) noexcept try {
#else
int main(int argc, char** argv) {
#endif
    using namespace rad::entry;
#if !defined(_WIN32)
    return radiance_entry(argc, argv);
#else
#if defined(BRL_BRT_CARD_CLI)
    // Isolate diagnostics and arm the native monitor even before bootstrap.
    // The shared attempt applies process_init once after the lease checks.
    if (!brt_card_cli_init()) return 2;
#else
    // No module starts a service, touches a device or owns a process host.
    // Bind every import even when a feature is unused by this invocation.
#define BRL_PRIVATE_ABI(symbol) \
    if (symbol(sizeof(std::uint32_t)) != 1u) { \
        std::fputs("radiance: incompatible private module " #symbol "\n", stderr); \
        return 2; \
    }
#include "rank_modules.h"
#undef BRL_PRIVATE_ABI
    if (invalid_bound_command(argc, argv)) {
        std::fputs("process-per-card: bound launch requires --config FILE --ppc-rank N\n", stderr);
        return 2;
    }
    if (auto rc = early_verb(argc, argv)) return *rc;
#endif
    return windows_host(argc, argv);
#endif
}
#if defined(_WIN32) && !defined(BRL_BRT_CARD_CLI)
catch (...) {
    std::fputs("radiance: unhandled engine exception\n", stderr);
    return 2;
}
#endif
