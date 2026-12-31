#include "entry.h"

#if !defined(BRL_BRT_CARD_CLI)
#include "engine.h"
#include "fleet/fleet.h"
#include "hf_model.h"
#include "ppc/life.h"
#include "util/stallwatch.h"
#include "util/stoplog.h"

#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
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

namespace rad::entry {

#if defined(_WIN32)
bool invalid_bound_command(int argc, char** argv) {
    return bound_rank::requested() && !bound_rank::command(argc, argv);
}

bool Invocation::bound_settings_changed(bool ppc, bool rank_process, const std::string& bad) const {
    return bound_rank::active && (!ppc || !rank_process || !bad.empty() ||
           !bound_rank::active->current() || ppc_rank != bound_rank::active->facts.rank);
}
#endif

int radiance_entry(int argc, char** argv) {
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

Exit Invocation::join_rank(fleet::FleetConfig& fleet, ppc::RankLink& rank_link) const {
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
    return std::nullopt;
}

}  // namespace rad::entry
#endif
