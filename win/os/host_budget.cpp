#include "host_budget.h"
#include "../../core/device/pin_cap.h"

#include <cstdio>

namespace rad::hb {

int64_t KvPins::pending(int64_t slot, int64_t count, int64_t disk_ring) const {
    if (slot < 0 || count < 0 || disk_ring < 0) return -1;
    int64_t total = 0;
    for (const auto bytes : {batch, prefix, arenas, handoff, logits}) {
        if (bytes < 0 || bytes > INT64_MAX - total) return -1;
        total += bytes;
    }
    if (!slot || !count) return total;
    if (disk_ring) return disk_ring <= INT64_MAX - total ? total + disk_ring : -1;
    return count <= (INT64_MAX - total) / slot ? total + slot * count : -1;
}

int64_t job_checkpoint_slots(const std::vector<KvRank>& ranks, int64_t requested) {
    if (ranks.empty() || requested < 0) return -1;
    int64_t room = INT64_MAX, pending = 0, slot = 0, ring = 0;
    for (const auto& r : ranks) {
        if (r.available < 0 || r.reserve < kDefaultHostFloor ||
            r.pending < 0 || r.pending > INT64_MAX - pending ||
            r.slot < 0 || r.slot > INT64_MAX - slot ||
            r.ring < 0 || r.ring > INT64_MAX - ring) return -1;
        room = std::min(room, r.available - r.reserve);
        pending += r.pending;
        slot += r.slot;
        ring += r.ring;
    }
    if (pending > room) return -1;
    if (ring > room - pending) return 0;
    return slot ? std::min(requested, (room - pending - ring) / slot) : requested;
}

Bytes min(Bytes left, Bytes right) {
    if (left.state == State::Unknown || right.state == State::Unknown) return Bytes::unknown();
    if (left.state == State::Unbounded) return right;
    if (right.state == State::Unbounded) return left;
    return Bytes::known(std::min(left.v, right.v));
}

Bytes less(Bytes room, int64_t cost) {
    return room.state == State::Known && cost > 0 ? Bytes::known(room.v - cost) : room;
}

int64_t to_legacy_cap(Bytes value) { return value.state == State::Known ? value.v : -1; }
Bytes from_pin_limit(int64_t value) { return value == -1 ? Bytes::unbounded() : Bytes::known(value); }

void set_pin_inputs(Snapshot& snapshot, const std::vector<int64_t>& raw_budgets, const char* override_gib) {
    int64_t measured = -1;
    for (auto raw : raw_budgets)
        if (raw > 0 && (measured < 0 || raw < measured)) measured = raw;
    int64_t used;
    const auto choice = process_pin_limit(measured, to_legacy_cap(snapshot.ram_total), snapshot.visible,
                                          override_gib, &used);
    snapshot.shared_budget = used < 0 ? Bytes::unknown() : Bytes::known(used);
    snapshot.budget_from_formula = measured < 0 && used >= 0;
    snapshot.pin_override = choice.requested;
    snapshot.pin_override_invalid = choice.invalid;
}

const char* reason_code(Reason reason) {
    switch (reason) {
    case Reason::None: return "";
    case Reason::ProcPinCap: return "proc-cap";
    case Reason::PinOverride: return "pin-override";
    case Reason::JobPinLimit: return "job-limit";
    case Reason::HostFloor: return "host-floor";
    case Reason::Commit: return "commit";
    case Reason::JobObject: return "job-object";
    case Reason::PhysicalNow: return "physical-now";
    case Reason::UnknownRam: return "unknown-ram";
    case Reason::UnknownBudget: return "unknown-budget";
    case Reason::NoDevices: return "no-devices";
    }
    return "unknown";
}

namespace {

std::string gib(int64_t value) {
    char text[48];
    std::snprintf(text, sizeof text, "%.2f GiB", double(value) / (int64_t{1} << 30));
    return text;
}

std::string explain(Reason reason, Bytes room, int64_t floor) {
    std::string text;
    switch (reason) {
    case Reason::None: return {};
    case Reason::ProcPinCap:
        text = "the pinned pools exceed what this process may pin for its cards; lower --host-pool-mib or hide the devices this process does not use";
        break;
    case Reason::PinOverride:
        text = "BRILLIANCE_PIN_LIMIT_GIB lowered what this process may pin; lower --host-pool-mib";
        break;
    case Reason::JobPinLimit: text = "the job would pin more than its job limit; lower --host-pool-mib"; break;
    case Reason::HostFloor:
        text = "the peak would leave less than the " + gib(floor) + " floor; lower --expert-ram-mib or --host-pool-mib";
        break;
    case Reason::Commit: text = "the peak cannot be shown to fit in what the system can still commit"; break;
    case Reason::JobObject: text = "the Windows job object's memory limit cannot cover this start; check the limit in whatever started radiance"; break;
    case Reason::PhysicalNow: text = "the pin would leave too little available physical memory"; break;
    case Reason::UnknownRam: return "the available physical memory cannot be read, so the floor cannot be shown to hold";
    case Reason::UnknownBudget: return "the shared-memory budget cannot be read, so the pin limit cannot be shown to hold";
    case Reason::NoDevices: return "no devices are visible to this process";
    }
    if (room.state == State::Known) text += "; room for pins: " + gib(room.v);
    return text;
}

struct Room {
    Bytes left;
    bool over = false;

    void take(int64_t cost) {
        if (cost < 0 || (left.state == State::Known && cost > left.v)) over = true;
        left = less(left, cost);
    }
    bool fits(int64_t cost) const {
        return !over && cost >= 0 && (left.state == State::Unbounded ||
                                      (left.state == State::Known && cost <= left.v));
    }
};

int64_t host_floor(const Policy& policy) { return std::max(policy.floor, kDefaultHostFloor); }

Cap pin_cap(const Snapshot& machine, const Policy& policy) {
    Bytes cap = machine.shared_budget;
    if (cap.state != State::Unbounded && machine.visible <= 0) return {Bytes::unknown(), Reason::NoDevices};
    if (cap.state == State::Unknown) return {cap, Reason::UnknownBudget};
    if (cap.state == State::Known && cap.v > 0)
        cap = Bytes::known(choose_pin_limit(cap.v, machine.visible, std::max<int64_t>(0, policy.pin_margin), nullptr).limit);
    if (!machine.pin_override_invalid && machine.pin_override > 0 &&
        cap.state == State::Known && machine.pin_override < cap.v)
        return {Bytes::known(machine.pin_override), Reason::PinOverride};
    return {cap, Reason::ProcPinCap};
}

Budget evaluate(const Snapshot& machine, const Charges& claim, Cap cap, const Policy& policy, Reason& refusal) {
    Room pins{cap.bytes}, host{machine.ram_avail}, commit{machine.commit_avail}, job{machine.job_object};
    if (claim.count_staging) pins.take(policy.staging_reserve);
    pins.take(claim.pinned_now);
    pins.take(less(Bytes::known(claim.lib_pinned), policy.pin_margin).v);
    pins.take(claim.pins_still);
    host.take(host_floor(policy));
    for (auto cost : {claim.pins_still, claim.pageable_new, claim.misc}) {
        host.take(cost);
        commit.take(cost);
    }
    if (job.left.state == State::Known && machine.process_commit < 0) job.left = Bytes::unknown();
    if (machine.process_commit >= 0) job.take(machine.process_commit);
    job.take(claim.vram_commit);
    job.take(claim.pins_still);

    Budget result{cap.bytes, pins.left, host.left, commit.left, job.left, Bytes::unbounded()};
    auto consider = [&](const Room& room, Reason reason, bool required = true) {
        const auto smallest = min(result.admissible_pins, room.left);
        if (smallest != result.admissible_pins) result.limiting = reason;
        result.admissible_pins = smallest;
        if (required && refusal == Reason::None && !room.fits(claim.pins_new)) refusal = reason;
    };
    consider(pins, cap.reason, claim.pins_new != 0 || claim.pins_still != 0);
    consider(host, host.left.state == State::Unknown ? Reason::UnknownRam : Reason::HostFloor);
    consider(commit, Reason::Commit);
    consider(job, Reason::JobObject);
    return result;
}

Bytes split(Bytes room, int64_t count) {
    return room.state == State::Known ? Bytes::known(room.v / count) : room;
}

}

std::string refusal(Reason reason, const std::string& detail) {
    return std::string("host memory check [") + reason_code(reason) + "]: not enough evidence of fit; " + detail;
}

bool fits(Bytes room, int64_t held, int64_t still, int64_t need) {
    Room remaining{room};
    remaining.take(held);
    remaining.take(still);
    return remaining.fits(need);
}

Cap planning_cap(const Snapshot& machine, const Policy& policy) {
    auto cap = pin_cap(machine, policy);
    cap.bytes = less(cap.bytes, policy.staging_reserve);
    return cap;
}

Budget budget(const Snapshot& machine, const Charges& claim, const Policy& policy) {
    Reason unused = Reason::None;
    return evaluate(machine, claim, pin_cap(machine, policy), policy, unused);
}

Verdict admit(const Snapshot& machine, const Charges& claim, const Policy& policy) {
    return admit_capped(machine, claim, pin_cap(machine, policy), policy);
}

Verdict admit_capped(const Snapshot& machine, const Charges& claim, Cap cap, const Policy& policy) {
    Reason reason = Reason::None;
    const auto result = evaluate(machine, claim, cap, policy, reason);
    auto text = explain(reason, result.admissible_pins, host_floor(policy));
    if (reason == Reason::JobObject && machine.job_object.state == State::Unknown)
        text = "Windows could not report this process's job object or its memory limit; cannot verify that this start fits it";
    else if (reason == Reason::JobObject && machine.process_commit < 0)
        text = "the process's private commit reading is unavailable; cannot verify the Windows job object's memory limit";
    if (reason == Reason::ProcPinCap && result.proc_pin_cap == Bytes::known(0))
        text = "this process may pin no host memory for its cards; set --host-pool-mib 0, or hide the cards it does not use";
    return {reason == Reason::None, reason, text, result};
}

Verdict admit_pin(const Snapshot& machine, const Charges& claim, const Policy& policy) {
    auto cap = pin_cap(machine, policy);
    const bool missing = cap.reason == Reason::UnknownBudget;
    if (missing && machine.pin_override > 0 && !machine.pin_override_invalid)
        cap = {Bytes::known(machine.pin_override), Reason::PinOverride};
    Room pins{cap.bytes}, physical{machine.ram_avail};
    pins.take(claim.pinned_now);
    pins.take(less(Bytes::known(claim.lib_pinned), policy.pin_margin).v);
    physical.take(policy.phys_reserve);
    Budget result{};
    result.proc_pin_cap = cap.bytes;
    result.pin_room = pins.left;
    result.host_room = physical.left;
    result.admissible_pins = min(pins.left, physical.left);
    result.limiting = result.admissible_pins == pins.left ? cap.reason : Reason::PhysicalNow;
    Reason why = Reason::None;
    if (physical.left.state == State::Unknown) why = Reason::UnknownRam;
    else if (!physical.fits(claim.pins_new)) why = Reason::PhysicalNow;
    else if (!pins.fits(claim.pins_new) && (cap.reason != Reason::UnknownBudget || claim.pins_new < 0)) why = cap.reason;
    std::string text = explain(why, result.admissible_pins, host_floor(policy));
    if (missing && why == Reason::None) text = "no DXGI or WDDM shared-memory budget; allowing the live pin";
    return {why == Reason::None, why, text, result};
}

Bytes fleet_budget(Bytes host, Bytes cgroup, int64_t configured_mib, Bytes pin_limit) {
    auto capacity = min(host, cgroup);
    if (configured_mib > (INT64_MAX >> 20)) return Bytes::unknown();
    if (configured_mib > 0) capacity = Bytes::known(configured_mib << 20);
    else if (capacity.state == State::Known) capacity = Bytes::known(capacity.v / 4 * 3);
    return min(capacity, pin_limit);
}

Bytes fleet_room(Bytes capacity, int64_t held, Bytes available, int64_t reserved, const Policy& policy) {
    const auto floor = std::max({host_floor(policy), policy.fleet_floor, Policy{}.fleet_floor});
    return min(less(capacity, held), less(less(available, reserved), floor));
}

Bytes job_default_limit(Bytes sum_caps, Bytes avail, int64_t pageable, const Policy& policy) {
    return min(sum_caps, less(less(avail, host_floor(policy)), pageable));
}

JobVerdict admit_job(const std::vector<RankCharges>& ranks, int64_t shared, Bytes job_limit,
                     Bytes agreed_avail, const Policy& policy) {
    if (ranks.empty()) return {false, Reason::NoDevices, -1, Bytes::unknown(), "process-per-card: no rank posted a plan"};
    Room job{job_limit}, host{agreed_avail};
    job.take(shared);
    host.take(shared);
    host.take(host_floor(policy));
    Reason reason = Reason::None;
    int failed_rank = -1;
    auto maximum = Bytes::unbounded();
    for (size_t index = 0; index < ranks.size(); ++index) {
        const auto& rank = ranks[index];
        const auto& claim = rank.c;
        Room process{rank.proc_pin_cap};
        for (auto held : {claim.pinned_now, claim.lib_pinned}) {
            process.take(held);
            job.take(held);
        }
        for (auto planned : {claim.pins_still, claim.count_staging ? policy.staging_reserve : int64_t{0}}) {
            process.take(planned);
            job.take(planned);
            host.take(planned);
        }
        host.take(claim.pageable_new);
        host.take(claim.misc);
        maximum = min(maximum, process.left);
        if (reason == Reason::None && !process.fits(claim.pins_new)) {
            reason = process.left.state == State::Unknown ? Reason::UnknownBudget : Reason::ProcPinCap;
            failed_rank = static_cast<int>(index);
        }
    }
    const auto count = static_cast<int64_t>(ranks.size());
    maximum = min(maximum, min(split(job.left, count), split(host.left, count)));
    for (const auto& rank : ranks) {
        job.take(rank.c.pins_new);
        host.take(rank.c.pins_new);
    }
    if (reason == Reason::None) {
        if (agreed_avail.state == State::Unknown && job_limit.state == State::Unknown) reason = Reason::UnknownRam;
        else if (!job.fits(0)) reason = Reason::JobPinLimit;
        else if (agreed_avail.state == State::Unknown) reason = Reason::UnknownRam;
        else if (!host.fits(0)) reason = Reason::HostFloor;
    }
    std::string text;
    if (reason != Reason::None) {
        text = "process-per-card: ";
        if (failed_rank >= 0) text += "rank " + std::to_string(failed_rank) + ": ";
        text += explain(reason, Bytes::unknown(), host_floor(policy));
        if (maximum.state == State::Known)
            text += maximum.v ? "; a pinned pool of at most " + gib(maximum.v) + " a rank fits" : "; no pool fits beside what the ranks need";
    }
    return {reason == Reason::None, reason, failed_rank, maximum, text};
}

}
