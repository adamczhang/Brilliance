/* advise.cpp -- see advise.h. */
#include "ppc/advise.h"
#if defined(_WIN32)
#include "os/host_budget.h"
#endif
#include "ppc/auto.h"
#include "ppc/job.h"
#include "ppc/supervise.h"
#include "rad_core.h"
#include "util/json.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace rad {
namespace ppc {

/* ------------------------------------------------------------------ the figures file */

static std::string jstr(const std::string& v) {
    std::string o = "\"";
    for (char c : v) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if ((unsigned char)c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += c;
    }
    return o + "\"";
}
static std::string jnum(int64_t v) { return std::to_string((long long)v); }
static const char* jbool(bool b) { return b ? "true" : "false"; }

std::string plan_figures_json(const PlanFigures& f) {
    std::string s = "{\"shape\":" + jstr(f.shape) + ",\"world\":" + std::to_string(f.world) +
                    ",\"admitted\":" + jbool(f.admitted) + ",\"refusal\":" + jstr(f.refusal) +
                    ",\"proc_cap\":" + jnum(f.proc_cap) + ",\"avail\":" + jnum(f.avail) +
                    ",\"pins\":" + jnum(f.pins) + ",\"prefix_tier\":" + jnum(f.prefix_tier) +
                    ",\"ram_store\":" + jnum(f.ram_store) + ",\"job_known\":" + jbool(f.job_known) +
                    ",\"job_ok\":" + jbool(f.job_ok) + ",\"job_pins\":" + jnum(f.job_pins) +
                    ",\"job_peak\":" + jnum(f.job_peak) + ",\"job_left\":" + jnum(f.job_left) +
                    ",\"job_limit\":" + jnum(f.job_limit) + ",\"job_why\":" + jstr(f.job_why) + ",\"ranks\":[";
    for (size_t i = 0; i < f.ranks.size(); ++i) {
        const RankFigures& r = f.ranks[i];
        s += std::string(i ? "," : "") + "{\"rank\":" + std::to_string(r.rank) + ",\"planned\":" + jbool(r.planned) +
             ",\"pool_budget\":" + jnum(r.pool_budget) + ",\"vram\":" + jnum(r.vram) + ",\"pool\":" + jnum(r.pool) +
             ",\"ram\":" + jnum(r.ram) + ",\"drive\":" + jnum(r.drive) + ",\"mapped\":" + jnum(r.mapped) +
             ",\"units_vram\":" + jnum(r.units_vram) + ",\"units_off\":" + jnum(r.units_off) +
             ",\"ram_budget\":" + jnum(r.ram_budget) + "}";
    }
    s += "]";
    if (f.admitted && f.max_model_len > 0) {
        s += ",\"device_budgets\":{\"version\":1,\"max_model_len\":" + jnum(f.max_model_len) +
             ",\"max_num_seqs\":" + jnum(f.max_num_seqs) + ",\"ranks\":[";
        for (size_t i = 0; i < f.ranks.size(); ++i) {
            const RankFigures& r = f.ranks[i];
            s += std::string(i ? "," : "") + "{\"rank\":" + std::to_string(r.rank) +
                 ",\"bdf\":" + jstr(r.bdf) + ",\"integrated\":" + jbool(r.integrated) +
                 ",\"weights_pool_bytes\":" + jnum(r.weights_pool_bytes) +
                 ",\"kv_budget_bytes\":" + jnum(r.kv_budget_bytes) +
                 ",\"arena_and_scratch_bytes\":" + jnum(r.arena_and_scratch_bytes) +
                 ",\"batch_and_tier_staging_bytes\":" + jnum(r.batch_and_tier_staging_bytes) +
                 ",\"expert_prefetch_bytes\":" + jnum(r.expert_prefetch_bytes) + "}";
        }
        s += "]}";
    }
    if (f.kv_pins >= 0) s += ",\"kv_pins\":" + jnum(f.kv_pins);
    if (f.spare_pins > 0) s += ",\"spare_pins\":" + jnum(f.spare_pins);
    if (f.made_unix_s > 0) s += ",\"made_unix_s\":" + jnum(f.made_unix_s);
    if (plan_figures_keeps_report(f))
        s += ",\"" + std::string(kPlanReportKey) + "\":" + f.report;
    return s + "}\n";
}

bool plan_figures_keeps_report(const PlanFigures& f) {
    /* Json::accept consumes the entire input and rejects trailing values. The braces
     * restrict it to an object. Append its original bytes without rewriting legacy fields. */
    const auto& report = f.report;
    return report.size() >= 2 && report.front() == '{' && report.back() == '}' &&
           report.find_first_of("\r\n\0", 0, 3) == std::string::npos && Json::accept(report);
}

bool plan_figures_parse(const std::string& text, PlanFigures* out, std::string* err) {
    Json j = Json::parse(text, nullptr, false);
    if (j.is_discarded() || !j.is_object() || !j.contains("shape") || !j.contains("ranks")) {
        if (err) *err = "not a plan-figures file";
        return false;
    }
    PlanFigures f;
    f.shape = j.value("shape", "");
    f.world = j.value("world", 0);
    f.admitted = j.value("admitted", false);
    f.refusal = j.value("refusal", "");
    f.proc_cap = j.value("proc_cap", (int64_t)-1);
    f.avail = j.value("avail", (int64_t)-1);
    f.pins = j.value("pins", (int64_t)0);
    f.prefix_tier = j.value("prefix_tier", (int64_t)0);
    f.kv_pins = j.value("kv_pins", (int64_t)-1);
    f.spare_pins = j.value("spare_pins", (int64_t)0);
    f.made_unix_s = j.value("made_unix_s", (int64_t)0);
    f.ram_store = j.value("ram_store", (int64_t)0);
    f.job_known = j.value("job_known", false);
    f.job_ok = j.value("job_ok", false);
    f.job_pins = j.value("job_pins", (int64_t)0);
    f.job_peak = j.value("job_peak", (int64_t)0);
    f.job_left = j.value("job_left", (int64_t)-1);
    f.job_limit = j.value("job_limit", (int64_t)-1);
    f.job_why = j.value("job_why", "");
    if (f.shape != "one" && f.shape != "ppc") {
        if (err) *err = "shape '" + f.shape + "' is neither one nor ppc";
        return false;
    }
    const Json& rs = j["ranks"];
    if (!rs.is_array()) {
        if (err) *err = "ranks is not a list";
        return false;
    }
    for (const Json& r : rs) {
        RankFigures x;
        x.rank = r.value("rank", 0);
        x.planned = r.value("planned", false);
        x.pool_budget = r.value("pool_budget", (int64_t)0);
        x.vram = r.value("vram", (int64_t)0);
        x.pool = r.value("pool", (int64_t)0);
        x.ram = r.value("ram", (int64_t)0);
        x.drive = r.value("drive", (int64_t)0);
        x.mapped = r.value("mapped", (int64_t)0);
        x.units_vram = r.value("units_vram", (int64_t)0);
        x.units_off = r.value("units_off", (int64_t)0);
        x.ram_budget = r.value("ram_budget", (int64_t)0);
        f.ranks.push_back(x);
    }
    *out = std::move(f);
    return true;
}

/* ------------------------------------------------------------------ the advice (pure) */

const char* verdict_name(Verdict v) {
    switch (v) {
    case Verdict::OneProcess:      return "one-process";
    case Verdict::Ppc:             return "process-per-card";
    case Verdict::PpcAfterChanges: return "process-per-card-after-changes";
    case Verdict::Neither:         return "neither";
    default:                       return "unknown";
    }
}

static std::string rank_line(const RankFigures& r) {
    if (!r.planned) return "  rank " + std::to_string(r.rank) + ": not planned (refused before the planner)";
    std::string s = "  rank " + std::to_string(r.rank) + ": experts VRAM " + gib_text(r.vram) + ", pinned pool " +
                    gib_text(r.pool) + " of a " + gib_text(r.pool_budget) + " pool, RAM store " + gib_text(r.ram) +
                    ", drive " + gib_text(r.drive);
    if (r.mapped > 0) s += ", mapped " + gib_text(r.mapped);
    return s;
}

/* Experts a step must copy or read from pageable memory: the RAM store, the drive, the mapping. */
static int64_t unpinned(const RankFigures& r) { return r.ram + r.drive + r.mapped; }

AdviseOut advise_profile(const AdviseIn& in) {
    AdviseOut o;
    auto& L = o.lines;
    const int world = std::max(in.world, 1);
    L.push_back("advise: " + in.profile + ", tp " + std::to_string(in.world) + "; Available RAM " +
                gib_text(in.avail) + ", floor " + gib_text(in.floor) + "; " + kVisibility);

    /* One process. */
    int64_t one_unpinned = -1, one_max_off = -1, one_file = 0;
    bool one_planned = false;
    if (!in.have_one) {
        L.push_back("one process: not planned");
    } else {
        const PlanFigures& f = in.one;
        L.push_back(std::string("one process: ") + (f.admitted ? "admitted" : "refused") +
                    (f.refusal.empty() ? std::string() : " (" + f.refusal + ")") + "; its pools pin " +
                    gib_text(f.pins) + (f.prefix_tier > 0 ? " + the prefix tier " + gib_text(f.prefix_tier) : std::string()) +
                    " of the " + gib_text(in.one_cap >= 0 ? in.one_cap : f.proc_cap) + " a process seeing " +
                    std::to_string(in.world) + " cards may pin");
        int64_t un = 0, mx = 0;
        bool all = !f.ranks.empty();
        for (const RankFigures& r : f.ranks) {
            L.push_back(rank_line(r));
            if (!r.planned) { all = false; continue; }
            un += unpinned(r);
            one_file += r.drive + r.mapped;
            mx = std::max(mx, r.off_card());
        }
        if (all) { one_planned = true; one_unpinned = un; one_max_off = mx; }
        if (all && un > 0)
            L.push_back("  " + gib_text(un) + " of experts are not pinned: a step copies them from RAM or reads "
                        "them from the drive");
    }

    /* Process per card. */
    bool ppc_planned = false, ppc_ok = false;
    int64_t ppc_unpinned = 0, ppc_max_off = 0, ppc_pool = 0, ppc_file = 0;
    const PlanFigures* job = nullptr;
    if (in.world == 1) {
        L.push_back("process per card: one card is one process either way");
    } else if (!in.ppc_refusals.empty()) {
        std::string w;
        for (const std::string& r : in.ppc_refusals) w += (w.empty() ? "" : "; ") + r;
        L.push_back("process per card: refused as written: " + w);
    } else if (!in.have_ppc || in.ppc.empty()) {
        L.push_back("process per card: not planned");
    } else {
        ppc_planned = true;
        ppc_ok = true;
        std::vector<const PlanFigures*> fs;
        for (const PlanFigures& f : in.ppc) fs.push_back(&f);
        std::sort(fs.begin(), fs.end(), [](const PlanFigures* a, const PlanFigures* b) {
            const int ra = a->ranks.empty() ? 0 : a->ranks[0].rank, rb = b->ranks.empty() ? 0 : b->ranks[0].rank;
            return ra < rb;
        });
        std::string why;
        for (const PlanFigures* f : fs) {
            if (!f->admitted) { ppc_ok = false; if (why.empty()) why = f->refusal; }
            if (f->job_known && !job) job = f;
            if (f->job_known && !f->job_ok) { ppc_ok = false; if (why.empty()) why = f->job_why; }
            for (const RankFigures& r : f->ranks) {
                if (!r.planned) { ppc_ok = false; continue; }
                ppc_unpinned += unpinned(r);
                ppc_file += r.drive + r.mapped;
                ppc_max_off = std::max(ppc_max_off, r.off_card());
                ppc_pool += r.pool_budget;
            }
        }
        if ((int)fs.size() < in.world) {
            ppc_ok = false;
            if (why.empty()) why = std::to_string(fs.size()) + " of " + std::to_string(in.world) + " rank processes wrote figures";
        }
        L.push_back(std::string("process per card: ") + (ppc_ok ? "admitted" : "refused") +
                    (why.empty() ? std::string() : " (" + why + ")") + "; a rank process may pin " +
                    gib_text(in.card_cap));
        for (const PlanFigures* f : fs)
            for (const RankFigures& r : f->ranks) L.push_back(rank_line(r));
        if (job) {
            o.est_pins = job->job_pins;
            o.est_peak = job->job_peak;
            L.push_back("  the job pins " + gib_text(job->job_pins) + " of the " +
                        (in.job_limit >= 0 ? gib_text(in.job_limit) + " job limit (" + in.job_limit_source + ")"
                                          : std::string("unbounded job limit")) +
                        "; host peak " + gib_text(job->job_peak) + " leaves " + gib_text(job->job_left) +
                        " of Available RAM, the floor " + gib_text(in.floor) +
                        (job->job_ok ? "" : "; refused: " + job->job_why));
        } else {
            o.est_pins = ppc_pool;
            o.est_peak = ppc_pool + job_misc(world);
        }
        if (ppc_ok && ppc_unpinned > 0)
            L.push_back("  " + gib_text(ppc_unpinned) + " of experts are still not pinned: a larger host-pool-mib "
                        "pins them");
    }

    /* What a process-per-card pool would have to hold, from the one-process plan: every expert off
     * the card, a rank, rounded up to a GiB with at least 512 MiB spare (the plan can move a few
     * experts once the file tier's VRAM buffers go). */
    const int64_t MiB = kMiB;
    auto pool_for = [&](int64_t max_off) {
        const int64_t mib = (max_off + MiB - 1) / MiB + 512;
        return (mib + 1023) / 1024 * 1024;
    };

    /* The verdict. */
    if (ppc_planned && ppc_ok) {
        const bool one_ok = one_planned && in.one.admitted;
        if (one_ok && one_unpinned == 0) {
            o.verdict = Verdict::OneProcess;
            o.verdict_text = "one process: every expert is on the cards or pinned. No expert streaming needed";
        } else if (ppc_unpinned == 0) {
            o.verdict = Verdict::Ppc;
            o.verdict_text = "process per card: every off-card expert pinned (" + gib_text(ppc_max_off) +
                             " at most a rank), the job pins " + gib_text(o.est_pins) + ", host peak " +
                             gib_text(o.est_peak);
        } else if (one_ok && one_file != ppc_file) {
            /* Equal unpinned totals can hide a move from file reads to the RAM store.
             * Prefer fewer file-backed bytes before comparing the total staged bytes. */
            const bool prefer_ppc = ppc_file < one_file;
            o.verdict = prefer_ppc ? Verdict::Ppc : Verdict::OneProcess;
            o.verdict_text = std::string(prefer_ppc ? "process per card" : "one process") +
                             ": fewer file-backed experts (" + gib_text(std::min(one_file, ppc_file)) +
                             " vs " + gib_text(std::max(one_file, ppc_file)) + ")";
        } else if (!one_ok || ppc_unpinned < one_unpinned) {
            o.verdict = Verdict::Ppc;
            o.suggest_pool_mib = (int64_t)world * pool_for(ppc_max_off);
            o.verdict_text = "process per card, with host-pool-mib " + std::to_string((long long)o.suggest_pool_mib) +
                             " to pin the " + gib_text(ppc_unpinned) + " still unpinned. Run -Advise again to check the larger pool";
        } else {
            o.verdict = Verdict::OneProcess;
            o.verdict_text = "one process: process per card pins no more of the experts";
        }
    } else if (ppc_planned) {
        o.verdict = in.have_one && in.one.admitted ? Verdict::OneProcess : Verdict::Neither;
        o.verdict_text = o.verdict == Verdict::OneProcess
                             ? "one process: process per card's plan was refused"
                             : "neither shape was admitted on this machine";
    } else if (one_planned && in.one.admitted && one_unpinned == 0) {
        o.verdict = Verdict::OneProcess;
        o.verdict_text = "one process: every expert is on the cards or pinned";
    } else if (one_planned && one_max_off > 0 && in.world != 1) {
        const int64_t rank_mib = pool_for(one_max_off);
        o.suggest_pool_mib = (int64_t)world * rank_mib;
        o.est_pins = o.suggest_pool_mib * MiB;
        o.est_peak = o.est_pins + job_misc(world);
        std::string no;
#if defined(_WIN32)
        if (in.card_cap < 0) no = "a rank's pin cap could not be read";
        else if (!hb::fits(hb::reading(in.card_cap), 0, 0, rank_mib * MiB))
            no = "a rank's pool past what a rank process may pin (" + gib_text(in.card_cap) + ")";
        else if (!hb::fits(hb::from_pin_limit(in.job_limit), 0, 0, o.est_pins))
            no = "the job's pins past the job limit (" + gib_text(in.job_limit) + ")";
        else if (!hb::fits(hb::reading(in.avail), in.floor, 0, o.est_peak))
            no = "the job's host peak cannot be shown to fit above the floor";
#else
        if (in.card_cap >= 0 && rank_mib * MiB > in.card_cap) no = "a rank's pool past what a rank process may pin (" + gib_text(in.card_cap) + ")";
        else if (in.job_limit >= 0 && o.est_pins > in.job_limit) no = "the job's pins past the job limit (" + gib_text(in.job_limit) + ")";
        else if (in.avail >= 0 && o.est_peak > in.avail - in.floor) no = "the job's host peak past Available less the floor";
#endif
        L.push_back("process per card (estimated from the one-process plan): host-pool-mib " +
                    std::to_string((long long)o.suggest_pool_mib) + " (" + std::to_string((long long)rank_mib) +
                    " MiB a rank), expert-ram-mib: 0, weights-disk-tier: false; the job would pin " +
                    gib_text(o.est_pins) + " with a host peak of " + gib_text(o.est_peak));
        if (no.empty()) {
            o.verdict = Verdict::PpcAfterChanges;
            std::string ch;
            for (const std::string& r : in.ppc_refusals) ch += "; " + r;
            o.verdict_text = "process per card: host-pool-mib " + std::to_string((long long)o.suggest_pool_mib) +
                             ", expert-ram-mib: 0, weights-disk-tier: false" + ch +
                             "; then run -Advise again to plan it";
        } else {
            o.verdict = in.one.admitted ? Verdict::OneProcess : Verdict::Neither;
            o.verdict_text = std::string(in.one.admitted ? "one process" : "neither shape fits") +
                             ": process per card would put " + no;
        }
    } else if (in.have_one && in.one.admitted) {
        o.verdict = Verdict::OneProcess;
        o.verdict_text = "one process";
    } else {
        o.verdict = Verdict::Unknown;
        o.verdict_text = "no plan was admitted; read the plan-only logs";
    }
    L.push_back("recommendation: " + o.verdict_text);
    return o;
}

std::string advise_json(const AdviseIn& in, const AdviseOut& o) {
    std::string s = "{\"profile\":" + jstr(in.profile) + ",\"world\":" + std::to_string(in.world) +
                    ",\"avail\":" + jnum(in.avail) + ",\"floor\":" + jnum(in.floor) + ",\"one_cap\":" +
                    jnum(in.one_cap) + ",\"card_cap\":" + jnum(in.card_cap) + ",\"job_limit\":" + jnum(in.job_limit) +
                    ",\"verdict\":" + jstr(verdict_name(o.verdict)) + ",\"recommendation\":" + jstr(o.verdict_text) +
                    ",\"suggest_host_pool_mib\":" + jnum(o.suggest_pool_mib) + ",\"job_pins\":" + jnum(o.est_pins) +
                    ",\"job_peak\":" + jnum(o.est_peak) + ",\"lines\":[";
    for (size_t i = 0; i < o.lines.size(); ++i) s += (i ? "," : "") + jstr(o.lines[i]);
    return s + "]}\n";
}

/* ------------------------------------------------------------------ the command */

static bool read_text(const std::filesystem::path& p, std::string* out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    *out = ss.str();
    return true;
}

int advise_main(const std::string& dir, const Config& cfg, const std::string& config_path, bool json, FILE* out) {
    namespace fs = std::filesystem;
    AdviseIn in;
    in.profile = config_path;
    in.world = cfg.tp;
    MachineInfo m;
    (void)machine_read(&m);
    in.avail = m.ram_avail;
    in.floor = ram_floor(std::getenv(kEnvRamFloor));
    const Advice a = advise(m, in.floor, -1);
    /* The caps exactly as each process's runtime will set them (core/device/pin_cap.h,
     * process_pin_limit: WDDM's rule when no adapter states a budget, BRILLIANCE_PIN_LIMIT_GIB's
     * lowering); 0 is no room. The architecture review (2026-12-13) found the advisor computing
     * them its own way. */
    const char* proc_env = std::getenv("BRILLIANCE_PIN_LIMIT_GIB");
    in.one_cap = one_process_cap(a.budget, cfg.tp, m.ram_total, proc_env);
    in.card_cap = one_process_cap(a.budget, 1, m.ram_total, proc_env);
    PinLimitIn pi;
    pi.yaml_gib = cfg.ppc_pin_limit_gib;
    pi.env = std::getenv(kEnvPinLimit);
    pi.sum_caps = in.card_cap >= 0 ? in.card_cap * cfg.tp : -1;
    pi.avail = in.avail;
    pi.floor = in.floor;
    pi.pageable = job_misc(cfg.tp);
    const PinLimit pl = resolve_pin_limit(pi);
    in.job_limit = pl.bytes;
    in.job_limit_source = pl.source;
    in.ppc_refusals = config_refusals(cfg);

    std::error_code ec;
    if (!fs::is_directory(dir, ec)) {
        std::fprintf(stderr, "--ppc-advise: %s is not a folder\n", dir.c_str());
        return 2;
    }
    for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
        const std::string name = e.path().filename().string();
        const bool one = name.rfind("plan-one.rank", 0) == 0, ppc = name.rfind("plan-ppc.rank", 0) == 0;
        if ((!one && !ppc) || e.path().extension() != ".json") continue;
        std::string text, err;
        PlanFigures f;
        if (!read_text(e.path(), &text) || !plan_figures_parse(text, &f, &err)) {
            std::fprintf(stderr, "--ppc-advise: %s: %s\n", name.c_str(), err.empty() ? "unreadable" : err.c_str());
            return 1;
        }
        if (one) { in.one = f; in.have_one = true; }
        else     { in.ppc.push_back(f); in.have_ppc = true; }
    }
    AdviseOut o = advise_profile(in);
    if (in.have_one) o.lines.push_back("process-per-card: " + advised_text(cfg, choose_planned(cfg, start_facts(), in.one)));
    if (json) {
        std::fputs(advise_json(in, o).c_str(), out);
    } else {
        for (const std::string& l : o.lines) std::fprintf(out, "%s\n", l.c_str());
        if (!pl.warn.empty()) std::fprintf(out, "note: %s\n", pl.warn.c_str());
    }
    return 0;
}

}  /* namespace ppc */
}  /* namespace rad */
