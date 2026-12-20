/* live_machine_win32.cpp -- WindowsMachineOs (live_machine.h): the operating system's dynamic
 * readings for a live capture, each read again on every call. No HIP, no DXGI, no device call: the
 * budget and the cards are the process's pin inputs, which the caller keeps. */
#include "brt/live_machine.h"

#include "os/os.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <chrono>

namespace brl::brt {

/* The steady clock hb::probe stamps taken_ns with, so a live reading and the process's pin inputs
 * compare on one clock. */
std::uint64_t WindowsMachineOs::now_ns() {
    using namespace std::chrono;
    const auto ns = duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
    return ns > 0 ? static_cast<std::uint64_t>(ns) : 0;
}

/* GlobalMemoryStatusEx through os::mem_info: every field -1 when the call fails. */
MemReading WindowsMachineOs::memory() {
    const rad::os::MemInfo m = rad::os::mem_info();
    MemReading r;
    r.total = m.total;
    r.avail = m.avail;
    r.commit_avail = m.commit_avail;
    return r;
}

/* GetProcessMemoryInfo's PrivateUsage through os::process_commit: -1 when the call fails. */
std::int64_t WindowsMachineOs::process_commit() { return rad::os::process_commit(); }

/* os::job_memory_limit's reading: a failed Windows query is `unknown` there and Failed (Unknown)
 * here, never "no limit". Queried without a handle, Windows answers for the job this process runs
 * in, the innermost when jobs nest. A limit is read only where its flag is set. */
JobReading WindowsMachineOs::job() {
    JobReading r;   /* Failed until a call answers */
    const rad::JobMemoryLimit limit = rad::os::job_memory_limit();
    if (limit.unknown) return r;
    if (!limit.in_job) {
        r.state = JobRead::NotInJob;
        return r;
    }
    r.limit = limit;
    r.state = JobRead::Limits;
    return r;
}

}  // namespace brl::brt
