/* supervise.h -- PPC-1's supervisor, its probe child and the advisor's machine report.
 *
 * Brilliance, stage ppc4-procs. `radiance --config FILE` with `process-per-card: true` (or
 * BRILLIANCE_PPC=1) does not serve: main.cpp hands the start to supervise(), which never loads HIP.
 * A probe child (`radiance --ppc-probe`) names the usable cards by the engine's own rule; the
 * supervisor creates the job's control section (ctl.h) and events, resolves the job pin limit and
 * the floor, and starts one child a card (job.h's contract). Then it waits:
 *   - Ctrl-C / Ctrl-Break reach every process on the console. The supervisor and the followers
 *     shield themselves; the leader drains, then writes STOP into every follower's ring, and the
 *     followers leave after the command in hand.
 *   - A rank that exits with an error, or dies, sets the job's abort; the rest leave by themselves.
 *   - A rank still alive after the grace is REPORTED (its pid, state, last consumed frame) and left
 *     to the operator. ppc4 never terminates a rank (termination after a timeout is ppc5's).
 *
 * The children share a job object that is NOT kill-on-close: a supervisor that dies must not take
 * ranks with work on their cards down with it. Each rank watches the supervisor instead. */
#pragma once
#include "ppc/job.h"
#include "../device/host_budget.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
namespace brl::brt::ppc_launch { struct Identities; }
#endif

namespace rad {
struct Config;
namespace ppc {

/* ------------------------------------------------------------------ the probe child */

/* What the probe child saw: the usable cards as HIP ordinals of this process's view (its
 * HIP_VISIBLE_DEVICES, if any, numbers them), the devices HIP shows in all, the smallest
 * shared-memory budget on the cards' adapters (-1 unknown) and each usable card's PCI identity. */
struct Probe {
    std::vector<int> cards;
    int              total = 0;
    int64_t          budget = -1;
    std::vector<int> buses;           /* parallel to cards; empty when unknown */
    std::vector<std::string> bdfs;    /* same order, complete dddd:bb:dd.f list or empty */
};
/* The child appends bdfs=... to the legacy total/cards/buses line when every address is known.
 * Reference probes can omit either list. Staged probes require both and unique domain-zero buses. */
int probe_main();
int parse_probe(const std::string& text, Probe* out);
int parse_staged_probe(const std::string& text, Probe* out);
/* The cards as the unrestricted runtime numbers them, mapped back through an operator's
 * HIP_VISIBLE_DEVICES (`hv`, may be null). Empty with `why` when one is not in it. */
std::vector<int> physical_cards(const std::vector<int>& cards, int total, const char* hv,
                                std::string* why);

/* ------------------------------------------------------------------ the supervisor */

/* One argument quoted for CreateProcess (the MSVC runtime's rules). */
std::string quote_arg(const std::string& a);
/* A child's command line: `exe` and the supervisor's argv without anything PPC-only, plus
 * `--ppc-rank r`. */
std::string child_cmdline(const std::string& exe, int argc, char** argv, int rank);
/* `<base>.rank<r>.log`. */
std::string rank_log_path(const std::string& base, int rank);

struct Policy {
    uint32_t stop_grace_ms  = 40000;   /* after the leader leaves or a stop, for the rest */
    /* After an abort: above libr4d's W1 bounded wait (30 s, the longest a rank can sit in a collective
     * whose peer has gone), so a W1 timeout is never reported as "ranks did not leave"; below a rank's
     * own exit bound (45 s, life.h), so a living supervisor's last resort comes first (ppc6, 2026-11-30:
     * 30 s tied W1 and a follower fault ended "ranks did not leave" on the cards). */
    uint32_t abort_grace_ms = 40000;
    uint32_t tick_ms        = 1000;
    /* A --plan-only job (cfg.plan_only): every rank stops after its admitted plan, so a follower
     * that leaves with exit 0 before the leader has finished its plan; it is not a failure. */
    bool     plan_only      = false;
};
Policy policy_from_env();             /* BRILLIANCE_PPC_STOP_GRACE_MS, _ABORT_GRACE_MS */

/* How a job ended, for the log line and the exit code. */
enum class JobEnd { Clean, Stopped, RankFailed, LeaderFailed, LaunchFailed, Lingering };
const char* job_end_name(JobEnd e);
struct JobResult {
    JobEnd   end = JobEnd::Clean;
    int      first = -1;               /* the first rank to exit */
    uint32_t first_code = 0;
    std::vector<uint32_t> codes;       /* 259 (STILL_ACTIVE) for a rank still alive */
    std::vector<int> lingering;        /* ranks alive after the grace: reported, never ended */
    int      exit_code = 1;
    bool     plan_only = false;        /* a --plan-only job that ended clean: "plan-only" in the text */
};
std::string job_result_text(const JobResult& r);

/* The supervisor's wait over process handles, the job's ctl and its events, with no engine: the
 * same code tests/ppc_job_test.cpp drives with stand-in CPU processes. `procs` in rank order. */
JobResult watch_job(const std::vector<void*>& procs, class Ctl* ctl, const Policy& p,
                    const std::function<void(const char* phase)>& tick = {});

/* THE OBJECT A STOP FROM ANOTHER THREAD IS DELIVERED TO, while it exists. The supervisor's Ctl
 * lives on supervise's stack, and a service stop or the console's close asks it to stop from
 * Windows' own threads (os::on_terminate) at any time, including the moment supervise returns. One
 * lock holds the pointer and the call made through it: clear() returns only when no request_stop()
 * is inside the object, and a stop that comes after it finds nothing. So the object may be
 * destroyed as soon as clear() has returned. T::request_stop must not come back to the slot. */
template <class T>
class StopSlot {
    std::mutex mu_;
    T*         target_ = nullptr;

public:
    void set(T* target) {
        std::lock_guard<std::mutex> lk(mu_);
        target_ = target;
    }
    void clear() { set(nullptr); }
    /* True when there was an object to ask. */
    bool request_stop() {
        std::lock_guard<std::mutex> lk(mu_);
        if (target_) target_->request_stop();
        return target_ != nullptr;
    }
};

/* main.cpp's entry: run the job for this configuration. Returns the process exit code. */
int supervise(int argc, char** argv, const Config& cfg, const std::string& config_path);
#if defined(_WIN32)
// The private entry owns the file guards for the entire synchronous call.
// Keep the SDK and crypto dependencies out of the engine's launch code.
struct StagedBinding {
    virtual bool prepare(const std::string& sibling, const std::wstring& probe) = 0;
    virtual bool freeze(const std::vector<std::wstring>& blocks) = 0;
    virtual bool identities(brl::brt::ppc_launch::Identities& out) const = 0;
protected:
    ~StagedBinding() = default;
};
#if !defined(RAD_HAVE_HIP)
/* Private host entry only. Both child roles use ranks/radiance.exe beside this image. */
int supervise_staged(int argc, char** argv, const Config& cfg, const std::string& config_path,
                     StagedBinding* binding = nullptr);
#endif
#endif

/* ------------------------------------------------------------------ the advisor's machine half */

using hb::CardInfo;
using hb::MachineInfo;
/* DXGI + GlobalMemoryStatusEx, no HIP. */
int machine_read(MachineInfo* out);

struct Advice {
    int     n = 0;                     /* discrete cards */
    int64_t budget = -1;               /* the smallest discrete card's shared budget */
    std::vector<int64_t> one_process_cap;   /* [k-1]: a process that sees k cards */
    int64_t floor = kDefaultFloor;
    int64_t ppc_room = -1;             /* RAM - Windows - floor */
    int64_t ppc_per_card = -1;         /* a one-card process's cap */
    int64_t job_limit = -1;            /* the resolved job pin limit, when set */
    std::string verdict;               /* the plain recommendation */
};
Advice advise(const MachineInfo& m, int64_t floor, int64_t job_limit);
std::string machine_report_text(const MachineInfo& m, const Advice& a);
/* The JSON report's versioned facts (BRT W2). A report without "schema" is the legacy 1.0 layout. A minor
 * release only adds fields; every legacy field keeps its name, unit (bytes) and value, so an older reader
 * ignores the additions. A reader must refuse a major it does not know. win/dashboard/catalog.py mirrors
 * these three values; dashboard_machine_report_test checks the copy. */
constexpr const char* kReportSchema = "brilliance.machine-report";
constexpr int kReportMajor = 1;
constexpr int kReportMinor = 2;   /* 1.2: sample times, PCI device/function, process_local */
/* captured_unix_ms: kCaptureNow reads the system clock; any other negative value reports an unknown
 * capture time (null), never a guessed one. */
constexpr int64_t kCaptureNow = INT64_MIN;
std::string machine_report_json(const MachineInfo& m, const Advice& a, const hb::Snapshot* sample = nullptr,
                                int64_t captured_unix_ms = kCaptureNow);
/* "2026-12-14T01:39:05.123Z" for Unix milliseconds; empty for a negative time. */
std::string utc_text(int64_t unix_ms);
/* `radiance --machine-report [--json]`. */
int machine_report_main(bool json, FILE* out);

/* What the configuration alone shows process-per-card does not carry (audit section 6), one text a
 * refused setting; empty when the supervisor would start the job. The engine checks the rest once
 * the model is declared. The advisor (advise.h) lists them too. */
std::vector<std::string> config_refusals(const Config& c);

}  /* namespace ppc */
}  /* namespace rad */
