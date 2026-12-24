/* host_admit.h -- Brilliance: the host-memory admission for the routed-expert file and RAM tiers.
 *
 * A plan that keeps routed experts off the cards (--weights-file-relayout, --expert-ram-mib) asks
 * the host for three things: the ranks' pinned pools, which Windows charges against a per-process
 * pin limit; ordinary RAM for the experts the RAM store holds; and the transients of loading and
 * relaying them. Bring-up adds them up before any of it is allocated and refuses the plan when the
 * pins would pass the limit, or when the peak would leave less than kHostRamFloor of physical
 * memory available (6 GiB stays free through launch, serving and unload; Brilliance lowered it
 * from upstream's 24 GiB on 2026-11-30).
 *
 * The check is arithmetic on figures the caller measures (os::mem_info, rad_dev_pin_limit,
 * rad_dev_alloc_totals), so a host test can hand it any machine and see the refusal at the floor
 * without allocating anything. There is no option to lower the floor.
 */
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include "../device/before_start.h"
#include "../device/host_policy.h"
#if defined(_WIN32)
#include "../device/host_budget.h"
#endif

namespace rad {

/* Physical memory that stays available beside the engine's peak. */
constexpr int64_t kHostRamFloor = hb::kDefaultHostFloor;

struct HostAdmitIn {
    int64_t avail = -1;          /* physical memory available now; -1 when unreadable */
    int64_t taken = 0;           /* of misc's loader and system allowance, what this start has taken
                                  * already: gone from `avail` (device/before_start.h) */
    int64_t commit_avail = -1;   /* commit room now (RAM plus page file); -1 when unreadable */
    int64_t pin_cap = -1;        /* what this process may pin for its cards; -1: no limit, 0: no room */
    int64_t pinned_now = 0;      /* what it holds pinned already (mailboxes, kernel tables) */
    int64_t pins = 0;            /* the pinned pools still to allocate, every rank's */
    int64_t ram_store = 0;       /* ordinary RAM the RAM store will hold, every rank's */
    int64_t relay_scratch = 0;   /* the relayout threads' input buffers, every rank's */
    int64_t misc = kHostMiscAllowance;
    int64_t floor = kHostRamFloor;
};

struct HostAdmitOut {
    bool        ok = false;
    int64_t     peak = 0;        /* new physical footprint: pins, store, scratch and misc */
    int64_t     left = -1;       /* available and taken less the peak; -1 when availability is unknown */
    std::string why;             /* the refusal, or "" */
};

inline std::string host_admit_gib(int64_t b) {
    char s[48];
    std::snprintf(s, sizeof s, "%.2f GiB", (double)b / (double)((int64_t)1 << 30));
    return s;
}

/* Admits only what it can show fits: unreadable availability is a refusal, not a pass. */
#if defined(_WIN32)
inline HostAdmitOut host_admit(const HostAdmitIn& in, hb::Cap cap) {
    hb::Snapshot machine;
    machine.ram_avail = hb::reading(in.avail < 0 ? in.avail : in.avail + in.taken);
    machine.commit_avail = hb::reading(in.commit_avail);
    machine.job_object = hb::Bytes::unbounded();
    hb::Charges claim;
    claim.count_staging = false;
    claim.pinned_now = in.pinned_now;
    claim.pins_new = in.pins;
    claim.pageable_new = in.ram_store + in.relay_scratch;
    claim.misc = in.misc;
    hb::Policy policy;
    policy.floor = in.floor;
    const auto verdict = hb::admit_capped(machine, claim, cap, policy);
    HostAdmitOut result;
    result.peak = claim.pins_new + claim.pageable_new + claim.misc;
    result.ok = verdict.ok;
    if (in.avail >= 0) result.left = in.avail + in.taken - result.peak;
    if (!result.ok) result.why = hb::refusal(verdict.why, verdict.text);
    return result;
}

inline HostAdmitOut host_admit(const HostAdmitIn& in) {
    return host_admit(in, {hb::from_pin_limit(in.pin_cap), hb::Reason::ProcPinCap});
}
#else
inline HostAdmitOut host_admit(const HostAdmitIn& in) {
    HostAdmitOut o;
    o.peak = in.pins + in.ram_store + in.relay_scratch + in.misc;
    /* A cap of 0 is no room (core/device/pin_cap.h), not "no limit": the device layer refuses
     * every pin at 0, so a plan with pinned pools is refused here, before anything is allocated.
     * A plan with no pools to pin is not refused for what the process holds already. */
    if (in.pin_cap >= 0 && in.pins > 0 && in.pinned_now + in.pins > in.pin_cap) {
        o.why = in.pin_cap == 0
                    ? "the pinned pools need " + host_admit_gib(in.pins) +
                          ", and this process may pin no host memory for its cards (its "
                          "shared-memory budget over the cards it sees leaves nothing above the "
                          "margins); set --host-pool-mib 0, or hide the cards it does not use"
                    : "the pinned pools need " + host_admit_gib(in.pins) + " beside the " +
                          host_admit_gib(in.pinned_now) + " this process holds pinned, past the " +
                          host_admit_gib(in.pin_cap) + " it may pin for its cards; lower --host-pool-mib";
        return o;
    }
    if (in.avail < 0) {
        o.why = "the available physical memory cannot be read, so the " +
                host_admit_gib(in.floor) + " floor cannot be shown to hold";
        return o;
    }
    o.left = in.avail + in.taken - o.peak;
    if (o.left < in.floor) {
        o.why = "the peak (" + host_admit_gib(in.pins) + " pinned pools, " +
                host_admit_gib(in.ram_store) + " expert RAM, " + host_admit_gib(in.relay_scratch) +
                " relayout inputs, " + host_admit_gib(in.misc) + " loader and system) would leave " +
                host_admit_gib(o.left) + " of the " + host_admit_gib(in.avail) +
                " available, under the " + host_admit_gib(in.floor) +
                " floor; lower --expert-ram-mib or --host-pool-mib";
        return o;
    }
    if (in.commit_avail >= 0 && o.peak > in.commit_avail) {
        o.why = "the peak of " + host_admit_gib(o.peak) + " is more than the " +
                host_admit_gib(in.commit_avail) + " the system can still commit";
        return o;
    }
    o.ok = true;
    return o;
}
#endif

}  /* namespace rad */
