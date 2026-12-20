/* live_machine.h -- Brilliance Runtime (BRT) W2: the machine portion of a live capture on Windows.
 *
 * LiveSource::read_machine (brt.h) must read the machine NOW for the capture it is given. This is
 * that reading, ready for the device binding's LiveSource to call: it keeps what is fixed for the
 * process and reads again everything the operating system can change between two captures.
 *
 *   kept       from the process's pin inputs (the hb::Snapshot the live pin path holds,
 *              device_pin_snapshot()): the shared budget and whether it came from WDDM's formula,
 *              the visible and selected cards, BRILLIANCE_PIN_LIMIT_GIB's value and whether it was
 *              invalid. Each is carried exactly as given: an Unknown budget stays Unknown, an
 *              Unbounded one (the host backend) stays Unbounded.
 *   read now   through MachineOs, never from the process's snapshot: physical RAM and Available,
 *              commit available (os::mem_info, GlobalMemoryStatusEx), this process's private commit
 *              (os::process_commit, GetProcessMemoryInfo) and the job object's binding memory
 *              limit (IsProcessInJob and QueryInformationJobObject, as os::job_memory_limit), and
 *              taken_ns, restamped from the steady clock hb::probe stamps with.
 *   bound      the ticket of the capture asked for, and only that one; a ticket the host cannot
 *              have issued (id 0) is refused.
 *   backing    the pool backing the caller states (PoolBacking), Unknown unless the caller knows
 *              VMem::supported() for this process; never guessed here.
 *
 * NO FABRICATED FIGURE. A reading the operating system did not give is Unknown, never 0 and never
 * Unbounded: -1 from os::mem_info or os::process_commit stays unread, and a job object whose limits
 * cannot be queried is Unknown (os::job_memory_limit reports that failure as `unknown`, which this
 * file carries as JobRead::Failed). Only a process the operating system says is in
 * no job, or a job with no memory limit, reads Unbounded. A figure that is neither a reading nor
 * "not read" (below -1, Available past the total, a job reported with limits but not in a job, a
 * clock that did not read or ran backwards, a malformed retained input) fails the reading with the
 * reason, and *out is left untouched: no partial machine is ever handed back.
 *
 * Unknown is not refused here: it is carried to the Capacity, where the ledger and hb decide it as
 * they always do (host_budget.cpp: Unknown Available refuses unknown-ram, Unknown commit refuses
 * commit, an Unknown job object refuses job-object, and an unread private commit refuses job-object
 * only under a Known job limit; with no job limit it is not needed).
 *
 * Plain C++20, no HIP and no engine headers; live_machine.cpp is pure. The only operating-system
 * calls are in live_machine_win32.cpp, behind WindowsMachineOs. Nothing calls it in production yet:
 * no LiveSource is bound to the device, and Host::admit_live has no production caller.
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "brt/brt.h"
#include "os/job_limit.h"

namespace brl::brt {

/* One GlobalMemoryStatusEx reading (os::MemInfo's dynamic fields). -1: not read. */
struct MemReading {
    std::int64_t total = -1;          /* physical RAM */
    std::int64_t avail = -1;          /* Available */
    std::int64_t commit_avail = -1;   /* commit still available (RAM + page file) */
};

/* The job object this process runs in, read now. The default is Failed, so a reading left unset is
 * Unknown, never "no job". */
enum class JobRead : std::uint8_t {
    Failed = 0,   /* IsProcessInJob or QueryInformationJobObject failed: the limit is not known */
    NotInJob,     /* the process is in no job: nothing limits it (limit.in_job false, no limits) */
    Limits,       /* in a job, its limits read (limit.in_job true; -1 where a limit is not set) */
};
struct JobReading {
    JobRead              state = JobRead::Failed;
    rad::JobMemoryLimit  limit;
};

/* The operating system's dynamic readings, so a fake can stand in for Windows in win/tests. Each
 * call reads now; none answers from an earlier value. */
class MachineOs {
public:
    virtual ~MachineOs() = default;
    virtual std::uint64_t now_ns() = 0;            /* steady clock, ns since its epoch; 0: not read */
    virtual MemReading    memory() = 0;
    virtual std::int64_t  process_commit() = 0;    /* this process's private commit; -1: not read */
    virtual JobReading    job() = 0;
};

#if defined(_WIN32)
/* The real readings (live_machine_win32.cpp). Stateless: make one where it is needed. */
class WindowsMachineOs final : public MachineOs {
public:
    std::uint64_t now_ns() override;
    MemReading    memory() override;
    std::int64_t  process_commit() override;
    JobReading    job() override;
};
#endif

/* The pool backing from what the binding knows of VMem::supported() in this process: true is
 * VirtualMemory, false HipMalloc, no answer Unknown (charged as hipMalloc by the ledger). */
PoolBacking pool_backing_from_vmem(std::optional<bool> vmem_supported);

/* The machine reading for one capture: `process` supplies only the kept fields (above), `os` every
 * dynamic one, `backing` the pool backing. True with *out filled and stamped with ask.ticket; false
 * with *why (if given) naming the reading that failed, and *out unchanged. Takes no lock and keeps
 * nothing: call it from LiveSource::read_machine, which the host calls without its lock. */
bool read_live_machine(const CaptureAsk& ask, const rad::hb::Snapshot& process, PoolBacking backing,
                       MachineOs& os, LiveMachine* out, std::string* why);

}  // namespace brl::brt
