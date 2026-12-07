/* job.cpp -- see job.h. Pure functions: no HIP, no Win32. */
#include "ppc/job.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rad {
namespace ppc {

std::string object_name(const std::string& job, const std::string& what) {
    return "Local\\Brilliance-" + job + "-" + what;
}

bool valid_job_id(const std::string& job) {
    if (job.empty() || job.size() > 64) return false;
    for (char c : job)
        if (!(std::isalnum((unsigned char)c) || c == '_' || c == '.' || c == '-')) return false;
    return true;
}

std::string make_job_id(uint32_t pid, uint64_t tick) {
    return "j" + std::to_string(pid) + "-" + std::to_string(tick % 100000000ull);
}

bool ppc_wanted(bool yaml_on, const char* env, std::string* said, std::string* bad) {
    auto ieq = [](const char* a, const char* b) {
        for (; *a && *b; ++a, ++b)
            if (std::tolower((unsigned char)*a) != std::tolower((unsigned char)*b)) return false;
        return *a == *b;
    };
    if (env && *env) {
        if (!std::strcmp(env, "1") || ieq(env, "on") || ieq(env, "true")) {
            if (said) *said = "BRILLIANCE_PPC";
            return true;
        }
        if (!std::strcmp(env, "0") || ieq(env, "off") || ieq(env, "false")) {
            if (said) *said = "BRILLIANCE_PPC";
            return false;
        }
        if (bad) *bad = std::string("BRILLIANCE_PPC=") + env + ": expected 1 or 0; ignored";
    }
    if (said) *said = yaml_on ? "process-per-card" : "default";
    return yaml_on;
}

int64_t one_process_cap(int64_t budget, int n_cards) {
    if (budget < 0) return -1;
    if (n_cards < 1) n_cards = 1;
    const int64_t c = budget / n_cards - kPinMargin;
    return c > 0 ? c : 0;
}

/* A positive number of GiB, or -1 when `v` is not one. */
static double parse_gib(const char* v) {
    if (!v || !*v) return -1;
    char* end = nullptr;
    const double d = std::strtod(v, &end);
    if (end == v || *end || !(d > 0) || d > 1e6) return -1;
    return d;
}

int64_t ram_floor(const char* env, std::string* said) {
    if (said) said->clear();
    if (!env || !*env) return kDefaultFloor;
    const double g = parse_gib(env);
    if (g < 0) {
        if (said) *said = std::string(kEnvRamFloor) + "=" + env + " is not a number of GiB; the floor stays " +
                          gib_text(kDefaultFloor);
        return kDefaultFloor;
    }
    const int64_t b = (int64_t)(g * (double)kGiB);
    if (b < kDefaultFloor) {
        if (said) *said = std::string(kEnvRamFloor) + "=" + env + " would lower the floor below " +
                          gib_text(kDefaultFloor) + "; it only raises it, so it stays there";
        return kDefaultFloor;
    }
    if (said) *said = std::string(kEnvRamFloor) + " raises the floor to " + gib_text(b);
    return b;
}

PinLimit resolve_pin_limit(const PinLimitIn& in) {
    PinLimit o;
    /* The default: what the ranks may pin between them, and what RAM leaves a job above its floor
     * and its pageable plan. Either unknown is left out; both unknown leaves no default. */
    int64_t d = -1;
    if (in.sum_caps >= 0) d = in.sum_caps;
    if (in.avail >= 0) {
        const int64_t room = std::max<int64_t>(0, in.avail - in.floor - std::max<int64_t>(0, in.pageable));
        d = d < 0 ? room : std::min(d, room);
    }
    o.deflt = d;
    o.bytes = d;
    o.source = "default";

    /* The operator's two values; the lower wins. */
    int64_t op = -1;
    std::string op_src;
    if (in.yaml_gib > 0) {
        op = (int64_t)(in.yaml_gib * (double)kGiB);
        op_src = "ppc-pin-limit-gib";
    }
    if (in.env && *in.env) {
        const double g = parse_gib(in.env);
        if (g < 0) {
            o.warn = std::string(kEnvPinLimit) + "=" + in.env + " is not a positive number of GiB; ignored";
        } else {
            const int64_t e = (int64_t)(g * (double)kGiB);
            if (op < 0 || e < op) { op = e; op_src = kEnvPinLimit; }
        }
    }
    if (op < 0) return o;
    if (d >= 0 && op > d) {
        o.clamped = true;
        const std::string w = op_src + " " + gib_text(op) + " is above what this job may pin (" +
                              gib_text(d) + "); a job limit only lowers, so " + gib_text(d) + " holds";
        o.warn = o.warn.empty() ? w : o.warn + "; " + w;
        return o;
    }
    o.bytes = op;
    o.source = op_src;
    return o;
}

std::string gib_text(int64_t b) {
    char s[48];
    std::snprintf(s, sizeof s, "%.2f GiB", (double)b / (double)kGiB);
    return s;
}

JobAdmitOut admit_job(const JobAdmitIn& in) {
    JobAdmitOut o;
    const int n = (int)in.ranks.size();
    if (n < 1) {
        o.what = "no-ranks";
        o.why = "process-per-card: no rank posted a plan";
        return o;
    }
    /* What each process has pinned already (its mailbox registrations: Windows charges a section
     * once to EVERY process that registers it, ppc3's finding) counts toward the job's pins, but not
     * toward the new host peak: it is resident already, so Available has already dropped by it. */
    int64_t pins = in.shared, peak = in.shared, other = in.shared, beside = in.shared;
    for (const RankPlan& r : in.ranks) {
        pins += r.pinned_now + r.pool + r.pinned_other;
        peak += r.pool + r.pinned_other + r.ram_store + r.scratch + r.misc;
        other += r.pinned_now + r.pinned_other;
        beside += r.pinned_other + r.ram_store + r.scratch + r.misc;
    }
    o.pins = pins;
    o.peak = peak;
    o.left = in.avail >= 0 ? in.avail - peak : -1;

    /* The largest equal pool a rank that fits every rule. */
    int64_t most = -1;
    auto bound = [&most](int64_t v) {
        v = std::max<int64_t>(0, v);
        most = most < 0 ? v : std::min(most, v);
    };
    for (const RankPlan& r : in.ranks)
        if (r.proc_cap > 0) bound(r.proc_cap - r.pinned_now - r.pinned_other);
    if (in.limit > 0) bound((in.limit - other) / n);
    if (in.avail >= 0) bound((in.avail - in.floor - beside) / n);
    o.max_pool = most;
    const std::string fits = most > 0
        ? "a pinned pool of at most " + gib_text(most) + " a rank fits"
        : std::string("no pool fits beside what the ranks need");

    for (int i = 0; i < n; ++i) {
        const RankPlan& r = in.ranks[(size_t)i];
        if (r.proc_cap > 0 && r.pinned_now + r.pool + r.pinned_other > r.proc_cap) {
            o.what = "proc-cap";
            o.rank = i;
            o.why = "process-per-card: rank " + std::to_string(i) + " would pin " +
                    gib_text(r.pool + r.pinned_other) + " beside the " + gib_text(r.pinned_now) +
                    " it holds, past the " + gib_text(r.proc_cap) + " its process may pin; " + fits;
            return o;
        }
    }
    if (in.limit > 0 && pins > in.limit) {
        o.what = "job-limit";
        o.why = "process-per-card: the job would pin " + gib_text(pins) + ", over the " +
                gib_text(in.limit) + " job limit (ppc-pin-limit-gib / BRILLIANCE_PPC_PIN_LIMIT_GIB); " + fits;
        return o;
    }
    if (in.avail < 0) {
        o.what = "unknown-ram";
        o.why = "process-per-card: the machine's available memory could not be read, so the job's "
                "host peak cannot be shown to fit";
        return o;
    }
    if (peak > in.avail - in.floor) {
        o.what = "host-floor";
        o.why = "process-per-card: the " + std::to_string(n) + " ranks together need " + gib_text(peak) +
                " of host memory (pins, RAM stores, loader transients and each process's allowance), " +
                "which would leave " + gib_text(in.avail - peak) + " of the " + gib_text(in.avail) +
                " available, under the " + gib_text(in.floor) + " floor; " + fits;
        return o;
    }
    o.ok = true;
    return o;
}

}  /* namespace ppc */
}  /* namespace rad */
