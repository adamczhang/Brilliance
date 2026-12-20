/* Brilliance (runtime review 2026-12-19, finding 12): two Windows resources that were never given
 * back.
 *
 *   - brl_usleep (win/compat/src/compat_misc.cpp) keeps one high-resolution waitable timer a
 *     thread. It was a bare thread_local HANDLE, so every thread that ever slept left one kernel
 *     handle behind when it exited. Here many short-lived threads sleep once each and the
 *     process's handle count must not grow with them.
 *   - os::amd_lane_widths (win/os/os_win32.cpp) asks AMD's ADL for each card's slot width. It
 *     loads the driver's atiadlxx.dll from System32 only, frees what ADL allocated through its
 *     callback, and unloads the library. Here it is asked twice: the answers are sane, and
 *     the library is not left loaded. A PC without the AMD driver answers with an empty list.
 *     That the load ignores a copy beside the executable is not tested: it would take planting a
 *     library of that name next to the test program.
 *
 * No card, no HIP: ADL is the driver's read-only query library, the one gpu_win32.cpp reads
 * telemetry through. The ADL case takes about 7 s of driver queries, so it is opt-in: it runs
 * only with BRL_ADL_TEST=1 and skips otherwise. */
#include "rad_test.h"

#include "os/os.h"

#include <unistd.h>
#include <windows.h>

#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

DWORD handles() {
    DWORD n = 0;
    return GetProcessHandleCount(GetCurrentProcess(), &n) ? n : 0;
}

void sleepers(int n) {
    for (int i = 0; i < n; ++i) {
        std::thread t([] { brl_usleep(200); });
        t.join();
    }
}

}  // namespace

TEST(a_threads_sleep_timer_is_closed_when_the_thread_exits) {
    brl_usleep(200);   /* this thread's own timer, and whatever the first thread sets up */
    sleepers(8);
    const DWORD before = handles();
    CHECK(before > 0);
    constexpr int kThreads = 400;
    sleepers(kThreads);
    const DWORD after = handles();
    CHECK(after > 0);
    /* One leaked timer a thread would add kThreads; allow the process some noise. */
    if (after > before + kThreads / 8)
        std::fprintf(stderr, "handles: %lu before, %lu after %d sleeping threads\n",
                     (unsigned long)before, (unsigned long)after, kThreads);
    CHECK(after <= before + kThreads / 8);
}

TEST(lane_widths_are_read_from_the_drivers_library_and_it_is_unloaded) {
    const char* opt = std::getenv("BRL_ADL_TEST");
    if (!opt || std::strcmp(opt, "1") != 0) {
        radtest::skip("opt-in: BRL_ADL_TEST=1 (about 7 s of read-only AMD driver queries)");
        return;
    }
    const HMODULE loaded_before = GetModuleHandleW(L"atiadlxx.dll");
    for (int pass = 0; pass < 2; ++pass) {   /* the second: a clean load after an unload */
        const std::vector<rad::os::PciLanes> lanes = rad::os::amd_lane_widths();
        for (size_t i = 0; i < lanes.size(); ++i) {
            CHECK(lanes[i].bus >= 0 && lanes[i].bus < 256);
            CHECK(lanes[i].width >= 1 && lanes[i].width <= 32);
            for (size_t k = 0; k < i; ++k) CHECK(lanes[k].bus != lanes[i].bus);
        }
        /* Loaded for the query only: what was not loaded before is not loaded after. */
        CHECK(GetModuleHandleW(L"atiadlxx.dll") == loaded_before);
    }
}

RAD_TEST_MAIN()
