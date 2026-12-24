/* life.h -- how a process-per-card job ends: the ordered stop, the abort and its fault record, and
 * the supervisor's last resort.
 *
 * Brilliance, stage ppc5-life, on ppc4-procs' control section (ctl.h) and job link.
 *
 * STOP (Ctrl-Break from win\tools\stop-server.ps1, which reaches every process on the console; a
 * service stop, which the supervisor turns into the job's `stop` event, Ctl::request_stop):
 *   - the supervisor and the followers shield themselves (shield_console_interrupt);
 *   - the leader drains its in-flight requests as a single process does (os::on_terminate), its
 *     step loop ends, and leader_stopped() writes the STOP word; each follower applies
 *     the records already queued, leaves on its stop record, and calls rank_leaving(). A follower
 *     whose stop record could not be queued leaves on the word instead: once nothing is queued,
 *     ring_next returns RAD_E_CANCELLED for STOP as for an abort, and the follower tells the two
 *     apart with Ctl::aborted() (an abort hands out no queued record; a STOP hands out all);
 *   - the supervisor sees the leader exit 0 and gives the rest the clean grace.
 *
 * ABORT (any rank's error, a W1/C1 fault record the engine's poll found, a rank that died): the
 * failing rank posts its fault record (its STATUS err and step, its state FAILED) and sets the
 * job's abort word and event: the first abort wins and names the rank and the reason. Every ring
 * and agreement wait returns RAD_E_CANCELLED (ctl.cpp); the leader's between-step check
 * (leader_check) also turns a follower's posted error into the abort, so a follower-only fault
 * never leaves the leader serving on a broken job. The supervisor reads the record from every
 * rank's STATUS (read_fault) and logs the failing rank, its step and its error.
 *
 * THE LAST RESORT (a deliberate choice, 2026-11-30: the supervisor may end its own ranks): a rank
 * still alive after its grace is ended by the supervisor, in this order: its stacks are saved
 * (brl-stacks, the TP2-hang grant's procedure), the rank's figures logged, the rank's job object
 * terminated (exit code 3), and the operator's post-checks printed (the cards' power settings, device_test on
 * the rank's card). BRILLIANCE_PPC_LAST_RESORT=off reports instead (ppc4's behaviour): the card
 * tests run with it off, so no test ever terminates a process that has a card.
 *
 * A rank's own bound (audit 9.4, the orphan rule): once its job is aborted or its supervisor is
 * gone, a rank still here after BRILLIANCE_PPC_EXIT_GRACE_MS (45 s, longer than the supervisor's
 * abort grace, so a living supervisor's last resort comes first) saves its own stacks and ends
 * itself with code 3, saying so, unless it is already leaving (since 2026-11-30). The
 * same switch turns it off.
 *
 * Windows only, like the rest of PPC-1; off Windows every entry point is inert. */
#pragma once
#include "ppc/ctl.h"
#include "ppc/supervise.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace rad {
namespace ppc {

/* ------------------------------------------------------------------ the fault record */

/* Exit codes the job uses besides 0 and the leader's own. */
enum : int { kExitFailed = 1, kExitTerminated = 3 };

/* What ended a job, from the abort word and the ranks' STATUS. */
struct Fault {
    bool     any = false;        /* the job was aborted, or a rank posted an error */
    int      rank = -1;          /* the rank the abort word names; -1: the supervisor */
    uint32_t reason = kAbortNone;
    int      err = 0;            /* that rank's posted error (RAD_E_*), 0 none */
    int      step = -1;          /* the step it failed at, -1 unknown */
    int      err_rank = -1;      /* the first rank with an error posted, when the word names none */
};

uint64_t abort_word(int rank, uint32_t reason);   /* as Ctl::set_abort encodes it */
Fault    decode_abort(uint64_t word);
/* The job's fault as every process sees it in the section: the abort word, then the named rank's
 * STATUS, or the first rank with an error posted when the word names the supervisor. A session not
 * aborted itself whose job was gives its own posted error, else the job's fault. */
Fault    read_fault(const Ctl& c);
/* "rank 2 failed at step 17: cancelled (a rank's error)", "the supervisor is gone", "no fault". */
std::string fault_text(const Fault& f);

/* This rank's fault: its STATUS err and step, its state FAILED, then the job's abort (first wins).
 * Returns `err` (negative). Outside a PPC rank (no link), only returns `err`. The engine calls it
 * where a step fails, including when its poll finds a W1/C1 fault record. */
int  rank_fault(int err, int step, uint32_t reason = kAbortRankError);
int  rank_fault(Ctl& c, int err, int step, uint32_t reason = kAbortRankError);
/* The same in a model's session (session.h), and with `job` in its server's job too. The model's other
 * ranks read this reason in the session whichever of the two aborts they see first. */
int  session_fault(Ctl& s, bool job, int err, int step);

/* The job's word for any wait: RAD_E_CANCELLED once the job is aborted, RAD_OK otherwise (and
 * outside a PPC rank). Cheap: one atomic load. For the engine's host waits beside a collective. */
int  abort_check();

/* The leader, between steps: RAD_E_CANCELLED when the job is aborted, or when a follower has
 * posted an error (the leader then sets the job's abort for it, naming that follower, so every rank
 * leaves). `f` (may be null) receives the fault. RAD_OK otherwise. */
int  leader_check(Ctl& c, Fault* f = nullptr);

/* ------------------------------------------------------------------ the ordered stop */

/* The leader, after its drain, once its step loop has ended: state STOPPING, then the STOP word,
 * which wakes every follower (Ctl::set_stop). A follower applies what is queued, then leaves. */
void leader_stopped(Ctl& c);
/* A follower: has the leader written STOP? */
bool stop_seen(const Ctl& c);
/* Any rank, as its main thread leaves: state DONE (or FAILED), and the link stands down. */
void rank_leaving(Ctl& c, bool failed);

/* ------------------------------------------------------------------ a rank's bound */

/* link_start (ctl.cpp) calls it in every rank process: followers shield their console (Ctrl-Break is
 * the leader's), and the rank's own exit bound starts, once a process (above): past it, the rank
 * saves its own stacks (brl-stacks on its own pid, `<log base>.rank<r>.stacks.txt`) and then ends
 * itself with code 3. A later call only refines the settings: `exit_grace_ms` (0: keep; unset, the
 * env), `stacks_exe` (empty: keep; unset, brl-stacks.exe beside this executable). */
void rank_life_start(int rank, uint32_t exit_grace_ms = 0, const std::string& stacks_exe = {});
/* Wake and join the rank exit-bound thread before the job link unmaps its section or exits. */
void rank_life_stop();
/* Whether the last resort (the supervisor's termination, a rank's own bound) is on:
 * BRILLIANCE_PPC_LAST_RESORT, default on; off/0/false reports instead. */
bool last_resort_enabled();
uint32_t exit_grace_ms_from_env();   /* BRILLIANCE_PPC_EXIT_GRACE_MS, default 45000 */

/* ------------------------------------------------------------------ the test hook */

/* BRILLIANCE_PPC_TEST_FAIL=<rank>:<step> (a bare <step> means rank 1): that follower fails its
 * step `step` cooperatively, as a step error would (no kill), for the card test. Rank 0 is refused
 * (the hook is a follower's). `<rank>:follow`: that follower gives up between its start and its first
 * step, and only returns its error: nothing is posted for it. */
struct TestFail {
    int rank = -1;
    int step = -1;
};
bool parse_test_fail(const char* s, TestFail* out, std::string* why = nullptr);
/* A follower, before it applies step `step`: RAD_OK, or (once) the injected fault, already posted
 * with rank_fault. Reads the variable once per process. */
int  test_fail_check(int rank, int step);
/* For tests: forget the cached variable. */
void test_fail_reset();

/* ------------------------------------------------------------------ the supervisor's end of a job
 *
 * supervise.cpp's watch_job (ppc4) waits for the ranks: the stop grace after the leader's orderly
 * exit, the abort grace after a fault, a death or a follower that leaves before STOP, and (ppc5's hook
 * there) a stop not obeyed within its grace becomes the abort with its own grace. after_watch is the
 * hook after it returns. */

struct LastResortIn {
    std::vector<void*> procs;          /* rank order; rank 0 is the leader */
    std::vector<void*> jobs;           /* each rank's job object (one shared handle may repeat; empty or
                                          null: the process alone) */
    Ctl*        ctl = nullptr;         /* the supervisor's (Ctl::create) */
    bool        enabled = true;        /* last_resort_enabled(): false reports the ranks left */
    std::string stacks_exe;            /* brl-stacks.exe; empty: beside this executable */
    std::string stacks_base;           /* `<base>.rank<r>.stacks.txt`; empty: no stacks */
    uint32_t    stacks_timeout_ms = 30000;
    std::vector<std::string> cards;    /* each rank's card, for the post-checks ("HIP device 2 (bus 6)") */
    std::function<void(const std::string& line)> log;   /* default: RAD_ERR */
};

struct LifeEnd {
    Fault       fault;                 /* the job's record, as read_fault gives it */
    bool        stop_requested = false;   /* the job's stop event (a service stop) was set */
    std::vector<int> ended;            /* ranks the last resort terminated */
    std::vector<std::string> stacks;   /* the stacks files it wrote */
    std::string post_checks;           /* the operator's follow-up, printed when a rank was ended */
};

/* After watch_job: name the fault from the section (logged), classify the end by the rank whose fault
 * aborted the job (not by which rank happened to exit first: a leader that leaves because its follower
 * failed is not the failure), Clean -> Stopped when the job's stop event was set, and, for every rank
 * still running, the last resort (or, when it is off, the report). Updates `jr` (codes, lingering,
 * end, exit code: 3 when a rank was terminated). */
LifeEnd after_watch(JobResult* jr, const LastResortIn& in);

/* The last resort over `ranks` (each still running): every one's figures and stacks FIRST (a shared
 * job object ends them all at once), then their job objects (or processes) end with exit code 3, then
 * the post-checks. Returns the ranks that are gone. */
std::vector<int> last_resort(const LastResortIn& in, const std::vector<int>& ranks, LifeEnd* out);

/* The post-checks line for one terminated rank. */
std::string post_check_text(int rank, const std::string& card);

/* Run brl-stacks on `pid`, its output into `path`, bounded; "" and `why` when it could not. */
bool save_stacks(const std::string& exe, uint32_t pid, const std::string& path, uint32_t timeout_ms,
                 std::string* why);

}  /* namespace ppc */
}  /* namespace rad */
