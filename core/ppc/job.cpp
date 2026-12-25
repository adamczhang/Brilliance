/* job.cpp -- see job.h. Pure functions: no HIP, no Win32. */
#include "ppc/job.h"
#include "ppc/wire.h"   /* fnv1a */

#include "device/pin_cap.h"
#if defined(_WIN32)
#include "os/host_budget.h"
#endif

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include "os/os.h"
#endif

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

uint64_t file_stamp(const std::string& path) {
#if defined(_WIN32)
    const HANDLE h = CreateFileW(os::widen(path).c_str(), FILE_READ_ATTRIBUTES,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                 FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) return 0;
    BY_HANDLE_FILE_INFORMATION i{};
    const bool ok = GetFileInformationByHandle(h, &i) != 0;
    CloseHandle(h);
    if (!ok) return 0;
    const uint64_t v[] = { i.dwVolumeSerialNumber, i.nFileIndexHigh, i.nFileIndexLow, i.nFileSizeHigh,
                           i.nFileSizeLow, i.ftLastWriteTime.dwHighDateTime, i.ftLastWriteTime.dwLowDateTime };
    const uint64_t s = fnv1a(v, sizeof v);
    return s ? s : 1;
#else
    (void)path;
    return 0;
#endif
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

int64_t one_process_cap(int64_t budget, int n_cards, int64_t ram_total, const char* override_gib) {
#if defined(_WIN32)
    hb::Snapshot machine;
    machine.visible = machine.selected = n_cards;
    machine.ram_total = hb::reading(ram_total);
    hb::set_pin_inputs(machine, {budget}, override_gib);
    return hb::to_legacy_cap(hb::budget(machine, {}).proc_pin_cap);
#else
    return process_pin_limit(budget, ram_total, std::max(n_cards, 1), override_gib).limit;
#endif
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
#if defined(_WIN32)
    hb::Policy policy;
    policy.floor = in.floor;
    const auto caps = in.unbounded_caps ? hb::Bytes::unbounded() : hb::reading(in.sum_caps);
    const auto bound = hb::job_default_limit(caps, hb::reading(in.avail), in.pageable, policy);
    const auto d = hb::to_legacy_cap(bound);
    if (bound.state == hb::State::Unknown) {
        o.source = "default";
        o.warn = in.avail < 0 ? "[unknown-ram] Available RAM could not be read"
                             : "[unknown-budget] the ranks' pin caps could not be read";
        return o;
    }
#else
    /* The default: what the ranks may pin between them, and what RAM leaves a job above its floor
     * and its pageable plan. Either unknown is left out; both unknown leaves no default. */
    int64_t d = -1;
    if (in.sum_caps >= 0) d = in.sum_caps;
    if (in.avail >= 0) {
        const int64_t room = std::max<int64_t>(0, in.avail - in.floor - std::max<int64_t>(0, in.pageable));
        d = d < 0 ? room : std::min(d, room);
    }
#endif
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

#if defined(_WIN32)
static hb::JobVerdict admit_rank_charges(const JobAdmitIn& in, int64_t avail) {
    std::vector<hb::RankCharges> claims;
    claims.reserve(in.ranks.size());
    for (const auto& rank : in.ranks) {
        auto& charge = claims.emplace_back();
        charge.proc_pin_cap = rank.proc_cap == kUnknownRankCap ? hb::Bytes::unknown() : hb::from_pin_limit(rank.proc_cap);
        charge.c.pinned_now = rank.pinned_now;
        charge.c.pins_new = rank.pool;
        charge.c.pins_still = rank.pinned_other;
        charge.c.pageable_new = rank.ram_store + rank.scratch;
        charge.c.misc = rank.misc;
        charge.c.count_staging = false;
    }
    hb::Policy policy;
    policy.floor = in.floor;
    return hb::admit_job(claims, in.shared, hb::from_pin_limit(in.limit), hb::reading(avail), policy);
}
#endif

#if defined(_WIN32)
int64_t system_commit_available() {
    // GlobalMemoryStatusEx can give a process-limited figure. This check
    // spans the whole job, so use the system counters in pages.
    PERFORMANCE_INFORMATION info{};
    if (!GetPerformanceInfo(&info, sizeof info) || !info.PageSize) return -1;
    if (info.CommitTotal >= info.CommitLimit) return 0;
    const auto pages = info.CommitLimit - info.CommitTotal;
    if (pages > INT64_MAX / info.PageSize) return -1;
    return static_cast<int64_t>(pages * info.PageSize);
}

bool load_commit_fits(const std::vector<LoadCommit>& ranks, std::string& detail) {
    int64_t remaining = INT64_MAX, pools = 0, staging = 0, cards = 0;
    auto add = [&](int64_t& sum, int64_t charge) {
        if (charge < 0 || charge > remaining) return false;
        remaining -= charge;
        sum += charge;
        return true;
    };
    if (ranks.empty()) {
        detail = "no ranks posted a Windows commit plan";
        return false;
    }
    for (const auto& r : ranks) {
        if (!add(pools, r.pools) || !add(staging, r.staging) || !add(cards, r.cards) ||
            !add(pools, r.store) || !add(pools, r.table)) {
            detail = "invalid or overflowing Windows commit plan";
            return false;
        }
    }
    const int64_t need = INT64_MAX - remaining;
    // One common reading, never one full machine budget per process.
    const int64_t available = ranks.front().available;
    detail = "planned Windows commit " + gib_text(need) + " across ranks (host pools, stores and tables " +
             gib_text(pools) + ", staging or pending pins " + gib_text(staging) +
             ", hipMalloc pools " + gib_text(cards) + "). Available system commit " +
             (available < 0 ? std::string("unknown") : gib_text(available));
    if (available >= need) return true;
    detail += ". Check system commit and other applications before retrying";
    return false;
}
#endif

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
    int64_t pins = in.shared, peak = in.shared, held = 0, misc = 0;
    for (const RankPlan& rank : in.ranks) {
        pins += rank.pinned_now + rank.pool + rank.pinned_other;
        peak += rank.pool + rank.pinned_other + rank.ram_store + rank.scratch + rank.misc;
        held += rank.held;
        misc += rank.misc;
    }
    /* The processes' allowances only: what else a rank plans under `misc` is still to come. */
    o.taken = allowance_taken(in.before, in.avail, held, std::min(misc, kLeaderMisc + (n - 1) * kFollowerMisc));
    const int64_t avail = in.avail >= 0 ? in.avail + o.taken : -1;
    o.pins = pins;
    o.peak = peak;
    o.left = avail >= 0 ? avail - peak : -1;

#if defined(_WIN32)
    const auto verdict = admit_rank_charges(in, avail);
    o.max_pool = hb::to_legacy_cap(verdict.max_equal_pool);
    if (verdict.why == hb::Reason::UnknownBudget) {
        o.what = hb::reason_code(verdict.why);
        o.rank = verdict.rank;
        o.why = verdict.text;
        return o;
    }
    const int failed_rank = verdict.rank;
    const bool job_short = verdict.why == hb::Reason::JobPinLimit;
    const bool host_short = verdict.why == hb::Reason::HostFloor;
#else
    int64_t other = in.shared, beside = in.shared;
    auto bound = [&o](int64_t value) {
        value = std::max<int64_t>(0, value);
        o.max_pool = o.max_pool < 0 ? value : std::min(o.max_pool, value);
    };
    int failed_rank = -1;
    for (int index = 0; index < n; ++index) {
        const auto& rank = in.ranks[index];
        other += rank.pinned_now + rank.pinned_other;
        beside += rank.pinned_other + rank.ram_store + rank.scratch + rank.misc;
        if (rank.proc_cap < 0) continue;
        const auto room = rank.proc_cap - rank.pinned_now - rank.pinned_other;
        bound(room);
        if (rank.pool > room && failed_rank < 0) failed_rank = index;
    }
    if (in.limit >= 0) bound((in.limit - other) / n);
    if (avail >= 0) bound((avail - in.floor - beside) / n);
    const bool job_short = in.limit >= 0 && pins > in.limit;
    const bool host_short = avail >= 0 && peak > avail - in.floor;
#endif
    const int64_t most = o.max_pool;
    const std::string fits = most > 0
        ? "a pinned pool of at most " + gib_text(most) + " a rank fits"
        : std::string("no pool fits beside what the ranks need");

    if (failed_rank >= 0) {
        const auto& rank = in.ranks[failed_rank];
        o.what = "proc-cap";
        o.rank = failed_rank;
        o.why = "process-per-card: rank " + std::to_string(failed_rank) + " would pin " +
                gib_text(rank.pool + rank.pinned_other) + " beside the " + gib_text(rank.pinned_now) +
                " it holds, past the " + gib_text(rank.proc_cap) + " its process may pin; " + fits;
        return o;
    }
    if (job_short) {
        o.what = "job-limit";
        o.why = "process-per-card: the job would pin " + gib_text(pins) + ", over the " +
                gib_text(in.limit) + " job limit (the lowest of the ranks' caps added up, Available RAM "
                "less the floor and the allowances, and ppc-pin-limit-gib / BRILLIANCE_PPC_PIN_LIMIT_GIB); " + fits;
        return o;
    }
    if (in.avail < 0) {
        o.what = "unknown-ram";
        o.why = "process-per-card: the machine's available memory could not be read, so the job's "
                "host peak cannot be shown to fit";
        return o;
    }
    if (host_short) {
        o.what = "host-floor";
        o.why = "process-per-card: the " + std::to_string(n) + " ranks together need " + gib_text(peak) +
                " of host memory (pins, RAM stores, loader transients and each process's allowance), " +
                "which would leave " + gib_text(o.left) + " of the " + gib_text(in.avail) + " available" +
                (o.taken ? " and the " + gib_text(o.taken) + " the ranks have already taken" : std::string()) +
                ", under the " + gib_text(in.floor) + " floor; " + fits;
        return o;
    }
    o.ok = true;
    return o;
}

}  /* namespace ppc */
}  /* namespace rad */
