// The claim an elastic-memory commit holds while it is inside the runtime (brt/vm_pending.h):
// what keeps two commits off the same pages and a release waiting, without loading HIP.
#include "rad_test.h"
#include "brt/vm_pending.h"

#include <atomic>
#include <chrono>
#include <thread>

namespace {
using brl::brt::VmPending;
constexpr uintptr_t kPage = 0x10000;
}  // namespace

TEST(vm_pending_refuses_a_commit_that_overlaps_one_in_flight) {
    VmPending p;
    uintptr_t at = 0;
    CHECK(p.claim(4 * kPage, 8 * kPage));
    // the same range, a part of it, a range around it, and one that only touches a page of it
    CHECK(!p.claim(4 * kPage, 8 * kPage, &at));
    CHECK_EQ(at, 4 * kPage);
    CHECK(!p.claim(5 * kPage, 6 * kPage));
    CHECK(!p.claim(2 * kPage, 12 * kPage));
    CHECK(!p.claim(7 * kPage, 9 * kPage));
    CHECK(!p.claim(3 * kPage, 4 * kPage + 1));
    // neighbours that only share a boundary are separate mappings
    CHECK(p.claim(2 * kPage, 4 * kPage));
    CHECK(p.claim(8 * kPage, 9 * kPage));
    at = 0;
    CHECK(!p.claim(8 * kPage + 1, 20 * kPage, &at));
    CHECK_EQ(at, 8 * kPage);
    // an empty or inverted range claims nothing
    CHECK(!p.claim(kPage, kPage));
    CHECK(!p.claim(2 * kPage, kPage));
    CHECK(!p.busy(kPage, kPage));
    // settled, the pages can be committed again
    p.settle(4 * kPage);
    CHECK(!p.busy(4 * kPage, 8 * kPage));
    CHECK(p.busy(3 * kPage, 5 * kPage));    // the neighbour below is still in flight
    CHECK(p.claim(4 * kPage, 8 * kPage));
    p.settle(12345);                        // not a claim: nothing changes
    CHECK(p.busy(4 * kPage, 8 * kPage));
}

TEST(vm_pending_release_waits_for_the_commits_inside_its_reservation) {
    std::mutex mu;
    VmPending p;
    const uintptr_t base = 64 * kPage, end = 128 * kPage;
    std::atomic<bool> released{false};
    {
        std::lock_guard<std::mutex> lk(mu);
        CHECK(p.claim(base + kPage, base + 2 * kPage));   // commit 1, inside the reservation
        CHECK(p.claim(end - kPage, end));                 // commit 2, its last granule
        CHECK(p.claim(end, end + kPage));                 // another reservation's: not waited for
    }
    std::thread release([&] {
        std::unique_lock<std::mutex> lk(mu);
        p.wait_clear(lk, base, end);
        // The lock is held again here, and nothing of the reservation is in flight.
        CHECK(lk.owns_lock());
        CHECK(!p.busy(base, end));
        released.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    CHECK(!released.load());
    {
        std::lock_guard<std::mutex> lk(mu);
        p.settle(base + kPage);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    CHECK(!released.load());                              // commit 2 is still inside the runtime
    {
        std::lock_guard<std::mutex> lk(mu);
        p.settle(end - kPage);
    }
    release.join();
    CHECK(released.load());
    std::lock_guard<std::mutex> lk(mu);
    CHECK(p.busy(end, end + kPage));                      // the other reservation's commit stands
}

TEST(vm_pending_wait_returns_at_once_when_nothing_is_in_flight) {
    std::mutex mu;
    VmPending p;
    std::unique_lock<std::mutex> lk(mu);
    p.wait_clear(lk, kPage, 2 * kPage);
    CHECK(lk.owns_lock());
}

RAD_TEST_MAIN()
