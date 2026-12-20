// Brilliance: the address ranges an elastic-memory commit is working on.
//
// A commit (hip_device.cpp, n_vmem_commit) checks its range under the backend's lock, then leaves
// the lock for the runtime's create, map and access calls, which can take a while, and records the
// mapping when they are done. Between the check and the record the range is in neither map, so a
// second commit over the same pages passed the same check and one mapping's record replaced the
// other's (its handle was never released), and a release of the reservation freed the address
// space under a map call still running.
//
// So the range is claimed before the lock is dropped: an overlapping commit is refused while the
// claim stands, and a release waits for the claims inside its reservation to settle. No HIP here,
// so the host tests cover it (brt_vm_pending_test).
#pragma once

#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>

namespace brl::brt {

class VmPending {
    std::map<uintptr_t, uintptr_t> spans_;   // start -> end, never overlapping
    std::condition_variable        settled_;

    // The claim that meets [a, b), or end().
    std::map<uintptr_t, uintptr_t>::const_iterator meets(uintptr_t a, uintptr_t b) const {
        auto it = spans_.lower_bound(b);
        if (it == spans_.begin()) return spans_.end();
        --it;                                // the last claim that starts below b
        return it->second > a ? it : spans_.end();
    }

public:
    // Every member is called with the owner's lock held; wait_clear releases it while it waits.

    // Claims [a, b). False, with the start of the claim in the way in *at, when one overlaps it.
    bool claim(uintptr_t a, uintptr_t b, uintptr_t* at = nullptr) {
        if (a >= b) return false;
        const auto it = meets(a, b);
        if (it != spans_.end()) {
            if (at) *at = it->first;
            return false;
        }
        spans_.emplace(a, b);
        return true;
    }

    // The claim that starts at `a` is over: its mapping is recorded, or its commit failed.
    void settle(uintptr_t a) {
        if (spans_.erase(a)) settled_.notify_all();
    }

    bool busy(uintptr_t a, uintptr_t b) const { return a < b && meets(a, b) != spans_.end(); }

    // Returns once no claim meets [a, b). `lock` holds the owner's mutex and is held again on
    // return; whatever the owner read under it before the call may have changed.
    void wait_clear(std::unique_lock<std::mutex>& lock, uintptr_t a, uintptr_t b) {
        settled_.wait(lock, [&] { return !busy(a, b); });
    }
};

} // namespace brl::brt
