// Private to the engine and the explicit card qualification target.
#pragma once

#include <optional>
#include <string>

#if defined(BRL_BRT_CARD_CLI)
// Linked only into win/tests' explicit HIP qualification executable.
bool brt_card_cli_init();
int brt_card_cli_run(const std::string& path);
#else
#include "fleet/config.h"
#if defined(_WIN32)
#include "ppc/auto.h"
#endif
namespace rad::ppc { class RankLink; }
#endif

namespace rad::entry {

// A stage can finish the command with any exit code, including zero.
// Only nullopt means the caller should continue to the next stage.
using Exit = std::optional<int>;

#if defined(_WIN32)
int windows_host(int argc, char** argv);
#if !defined(BRL_BRT_CARD_CLI)
bool invalid_bound_command(int argc, char** argv);
Exit early_verb(int argc, char** argv);
#endif
#endif

#if defined(BRL_BRT_CARD_CLI)
int card_arguments(int argc, char** argv);
#else
int radiance_entry(int argc, char** argv);
int radiance_main(int argc, char** argv, ppc::RankLink& rank_link);

// Keep the initial choice and its inputs until a possible fleet fallback.
struct PpcPlan {
#if defined(_WIN32)
    bool by_auto = false;
    std::vector<rad::Config> jobs;
    std::string plan_file;   /* named once, before the GPU runtime adds variables of its own (supervise.h) */
    rad::ppc::StartFacts facts;
    rad::ppc::StartChoice chosen;
#endif
};

struct Invocation {
    Invocation(int argc, char** argv) : argc(argc), argv(argv) {}
    int argc;
    char** argv;
    std::string path;
    bool check = false;
    bool plan_child = false;
    bool machine_report = false, json = false;
    std::string advise_dir;
    int ppc_rank = -1;
#if defined(_WIN32)
    int estimate_bus = -1;
    bool host_only = false;
#endif
    bool offline = false;

    Exit parse();
#if defined(_WIN32)
    Exit select_device();
    void apply_defaults(const fleet::FleetConfig& fleet) const;
    bool bound_settings_changed(bool ppc, bool rank_process, const std::string& bad) const;
#endif
    Exit load(fleet::FleetConfig& fleet) const;
    Exit diagnostics(fleet::FleetConfig& fleet) const;
    Exit select_mode(const fleet::FleetConfig& fleet);
    Exit coordinate(fleet::FleetConfig& fleet, PpcPlan& plan) const;
    void report_machine(bool supervisor = false) const;
    Exit join_rank(fleet::FleetConfig& fleet, ppc::RankLink& rank_link) const;
    int check_config(const fleet::FleetConfig& fleet) const;
#if defined(_WIN32)
    Exit fallback(int rc, PpcPlan& plan) const;
#endif
    int run_fleet(fleet::FleetConfig& fleet, PpcPlan& plan) const;
    int run_offline(fleet::FleetConfig& fleet) const;
};
#endif

}  // namespace rad::entry
