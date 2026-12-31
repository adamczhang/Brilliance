#include "entry.h"

#if !defined(BRL_BRT_CARD_CLI)
#include "device/device.h"
#include "engine.h"
#include "fleet/fleet.h"
#include "hf_model.h"
#include "ppc/life.h"
#include "util/stallwatch.h"
#include "util/stoplog.h"

#include <cstdlib>

namespace rad::entry {

int Invocation::run_fleet(fleet::FleetConfig& fleet, PpcPlan& plan) const {
#if defined(_WIN32)
    if (plan.by_auto) rad::ppc::one_check.room = plan.chosen.check_room;
#else
    (void)plan;
#endif
    const int rc = rad::fleet::run(fleet);
#if defined(_WIN32)
    if (auto result = fallback(rc, plan)) return *result;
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

int Invocation::run_offline(fleet::FleetConfig& fleet) const {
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
}

}  // namespace rad::entry
#endif
