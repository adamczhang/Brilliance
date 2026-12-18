#pragma once

#include "../../core/device/host_budget.h"

namespace rad::hb {

// The operating reserve applies at every load phase. The smaller physical
// reserve on an individual driver pin is a separate last line of defence.
constexpr int64_t load_floor(int64_t requested, int64_t broker) {
    const int64_t margin = requested > broker ? requested : broker;
    return margin > kDefaultHostFloor ? margin : kDefaultHostFloor;
}

// Outstanding pins only. A RAM store owns all its slots, a disk store only
// its staging ring. An automatic store has no mandatory slots at preflight.
struct KvPins {
    int64_t batch, prefix, arenas, handoff, logits;
    int64_t pending(int64_t slot, int64_t count, int64_t disk_ring = 0) const;
};

// One physical memory reading is shared by all PPC ranks. Each rank has
// a separate pin limit, already applied to its own proposed slot count.
struct KvRank {
    int64_t available, reserve, pending, slot, ring;
};
// -1 if even the mandatory pins cannot fit. Disk slots share one ring per rank.
int64_t job_checkpoint_slots(const std::vector<KvRank>& ranks, int64_t requested);

void set_pin_inputs(Snapshot& snapshot, const std::vector<int64_t>& raw_budgets, const char* override_gib);
Cap planning_cap(const Snapshot&, const Policy& = {});
Budget budget(const Snapshot&, const Charges&, const Policy& = {});
Verdict admit(const Snapshot&, const Charges&, const Policy& = {});
Verdict admit_pin(const Snapshot&, const Charges&, const Policy& = {});
Bytes fleet_budget(Bytes host, Bytes cgroup, int64_t configured_mib, Bytes pin_limit);
Bytes fleet_room(Bytes capacity, int64_t held, Bytes available, int64_t reserved, const Policy& = {});

struct RankCharges { Charges c; Bytes proc_pin_cap; };
struct JobVerdict { bool ok; Reason why; int rank; Bytes max_equal_pool; std::string text; };
JobVerdict admit_job(const std::vector<RankCharges>& ranks, int64_t shared, Bytes job_limit,
                     Bytes agreed_avail, const Policy& = {});
Bytes job_default_limit(Bytes sum_caps, Bytes avail, int64_t pageable, const Policy& = {});

}
