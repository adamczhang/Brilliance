#include "entry.h"

#if !defined(BRL_BRT_CARD_CLI)
#include "device/device.h"
#include "fleet/fleet.h"
#include "ppc/advise.h"
#include "ppc/ctl.h"
#include "ppc/refusals.h"
#include "ppc/supervise.h"
#include "util/stoplog.h"

#if defined(_WIN32)
#include "mem/vram_others.h"
#include "os/os.h"
#endif

#include <algorithm>
#include <cstdlib>

namespace rad::entry {

#if defined(_WIN32)
/* The ranks, and a reload, read the shape as they read an operator's word. */
static void take_shape(bool split, const std::string& why) {
    _putenv_s(rad::ppc::kEnvPpc, split ? "1" : "0");
    _putenv_s(rad::ppc::kEnvShape, why.c_str());
}
#endif

Exit Invocation::coordinate(fleet::FleetConfig& fleet, PpcPlan& plan) const {
#if defined(_WIN32)
    auto& [by_auto, jobs, plan_file, facts, chosen] = plan;
    const rad::ppc::PlanFn plan_afresh = [&](rad::ppc::PlanFigures* f, std::string* why) {
        return rad::ppc::plan_afresh(path, plan_file, f, why);
    };
#else
    (void)plan;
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
        if (bound_settings_changed(ppc, rank_process, bad)) {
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
            report_machine(true);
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
    return std::nullopt;
}

#if defined(_WIN32)
Exit Invocation::fallback(int rc, PpcPlan& plan) const {
    auto& [by_auto, jobs, plan_file, facts, chosen] = plan;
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
    return std::nullopt;
}
#endif

}  // namespace rad::entry
#endif
