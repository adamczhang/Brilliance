/* fleet/fleet.h -- the models of one configuration, served by one process (docs/MULTIMODEL.md).
 *
 * Every model the YAML names is known to the Front (server/front.h) from the start and loaded when
 * a request first needs it: the fleet's scheduler thread builds its Engine on cards it chooses,
 * making room by unloading models the policy lets go (fleet/policy.h). A model with an idle `ttl`
 * is unloaded after that long without requests; a pinned one is loaded at start and never leaves;
 * a one-model configuration loads its model at start, as a process of one model always has.
 *
 * Engines start one after another, since bring-up loads plugins and declares against process-wide
 * tables; they serve side by side. Unloading destroys the engine; its hardware queues stay with the
 * process for the next engine on that card (core/device/aql.cpp, g_spare) until the card is left
 * empty or a model needs their memory.
 *
 * Signals: SIGINT and SIGTERM drain and stop every model; SIGHUP re-reads the file (§10).
 */
#pragma once
#include "fleet/config.h"

#include <string>

namespace rad::fleet {

/* Serve until stopped. With an explicit PCI bus, run just the preloaded model's plan. */
int run(FleetConfig& fc, int estimate_bus = -1);

/* Brilliance: a stop for run(), before it or after it as well: run() returns without serving, and a launch
 * that would go on in the other shape (main.cpp, process-per-card: auto) does not. */
void note_stop(int sig);
bool stop_requested();
/* The same for a reload (os::on_reload): note_reload keeps it for run()'s loop, take_reload takes it back. */
void note_reload(int sig);
bool take_reload();

/* Brilliance, PPC-1: a follower process of a process-per-card job, in place of run(): the ranks of
 * every model its leader loads, one session each (core/ppc/session.h), until the job stops. `fc` is
 * this process's view of the file (rank_view). Returns the process's exit code. */
int follow(const FleetConfig& fc);

/* Check every model's plugin-options against what the plugins declare, reading the declarations
 * from each model's radiance-home and kernels as the engine will (rad_tools_scan_plugin_options),
 * without opening a plugin. RAD_OK, or RAD_E_INVAL after logging the setting that is wrong with its
 * file and line. With `print`, logs each model's resolved options (the model's value, else the
 * server-wide one, else the plugin's default). A file that sets no plugin option is not checked and
 * reads no plugin: RAD_OK without scanning. */
/* With `allow_dlopen == false` (used by HTTP dry-run validation), validates against already-loaded
 * plugins in the process registry without calling dlopen() on any directory. */
int check_plugin_options(const FleetConfig& fc, bool print, bool allow_dlopen = true);

/* The keys this build reads but does not act on yet, as one message naming them by YAML path, or
 * "". A file setting them is refused rather than half-honoured. */
std::string unsupported(const FleetConfig& fc);

}  // namespace rad::fleet
