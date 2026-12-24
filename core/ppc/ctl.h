/* ctl.h -- PPC-1's control section: the one shared memory a process-per-card job's ranks talk
 * through.
 *
 * Brilliance, stage ppc4-procs. `Local\Brilliance-<job>-ctl` is pagefile-backed CPU memory the
 * supervisor creates before any rank starts and every rank maps. It is never registered with HIP,
 * so it costs nothing against any card's pinned-memory budget (libr4d's mailboxes have sections of
 * their own, ppc3). Everything in it is fixed-width and at a fixed offset (ctl_layout); no pointer
 * is ever stored in it.
 *
 * Layout (every region 4 KiB aligned):
 *   CtlHeader   4 KiB      magic, version, world, job id, generation, the layout signature, the
 *                          leader's heartbeat, the ABORT word, the STOP word, per-rank pid, state
 *                          and configuration hash
 *   JobLedger   4 KiB      the job pin limit and every rank's planned / pinned / peak bytes
 *   RankStatus  N x 4 KiB  follower -> leader (audit 5.5): what it consumed, its error, heartbeat,
 *                          loan figures, a stats block
 *   RpcSlot     N x 256 B  leader -> follower requests answered between steps (audit 5.6)
 *   AGREE       kAgreeRounds rounds, each world x kAgreeBytes plus a 4 KiB head (audit 5.4)
 *   rings       (N - 1) x ring_bytes, one single-producer ring a follower: the leader's StepCmd
 *               records and sampler packets (core/ppc/wire.h) in order, framed by RingFrame
 *
 * THE RING. The leader appends frames at a monotonic byte offset (write_off, mod ring_bytes); a frame
 * never straddles the end (a WRAP frame sends the reader to offset 0). The follower reads in order
 * and publishes how far it has consumed in its RankStatus (consumed_off / consumed_seq); the leader
 * reuses space only past it. A follower parks on its auto-reset doorbell `cmd-<r>` after a short
 * spin, having set `waiting`; the leader rings it after a publish when it is waiting. Every wait,
 * either side, also ends on the job's abort (the word here or the `abort` event) and on its bound.
 *
 * WHO CALLS WHAT. The supervisor: Ctl::create, the job words, the ledger's limit. A rank: open, its
 * state and heartbeat, the agreements, the ledger's reserve and release. The leader: ring_write and
 * rpc_call per follower. A follower: ring_next / ring_done, post_error, rpc_serve.
 *
 * Off Windows every entry point returns RAD_E_UNSUPPORTED (a PPC job is a Windows feature). */
#pragma once
#include "ppc/job.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace rad {
namespace ppc {

constexpr uint64_t kCtlMagic    = 0x314c544350505242ull;   /* "BRPPCTL1" */
constexpr uint32_t kCtlVersion  = 2;
constexpr int      kAgreeRounds = 512;
constexpr int64_t  kAgreeBytes  = 4096;                    /* a rank's part of one round */
constexpr int      kStatCount   = 128;                     /* RankStatus::stat */

enum RankState : int32_t {
    kRankNone = 0, kRankStarting = 1, kRankAgreeing = 2, kRankLoaded = 3, kRankServing = 4,
    kRankStopping = 5, kRankDone = 6, kRankFailed = 7,
    /* A session's (session.h): this rank's engine is destroyed and its memory given back. */
    kRankClosed = 8,
};
const char* rank_state_name(int s);

/* Why the job was aborted (the low half of the ABORT word; the high half is rank + 1, or 0 for the
 * supervisor). */
enum AbortReason : uint32_t {
    kAbortNone = 0, kAbortRankError = 1, kAbortRankDied = 2, kAbortStartup = 3, kAbortLaunch = 4,
    kAbortSupervisorGone = 5, kAbortRingDamaged = 6, kAbortStopTimeout = 7, kAbortTest = 8,
};
const char* abort_reason_name(uint32_t r);

struct alignas(64) CtlRank {
    std::atomic<uint32_t> pid;
    std::atomic<int32_t>  state;      /* RankState */
    std::atomic<uint64_t> cfg_hash;   /* posted at IDENT; compared by the agreement */
    std::atomic<int32_t>  exit_code;  /* the supervisor's record once the rank has exited */
    uint32_t              rsv[9];
};
static_assert(sizeof(CtlRank) == 64, "CtlRank is a shared layout");

struct alignas(64) CtlHeader {
    uint64_t magic;
    uint32_t version;
    int32_t  world;
    char     job[72];                 /* the job id, NUL-terminated */
    uint64_t generation;              /* the supervisor's start tick: a stale section is refused */
    uint64_t layout_sig;              /* FNV-1a over the layout's figures */
    int64_t  ring_bytes;
    int64_t  total_bytes;
    uint32_t supervisor_pid;
    uint32_t rsv0;
    alignas(64) std::atomic<uint64_t> heartbeat_ns;   /* the leader's, between steps */
    alignas(64) std::atomic<uint64_t> abort;          /* 0, or (rank + 1) << 32 | AbortReason */
    alignas(64) std::atomic<uint32_t> stop;           /* the leader's step loop has ended */
    alignas(64) CtlRank rank[kMaxRanks];

    // Version 2 consumes unused space in this page. The supervisor is the only
    // writer. Zero denotes a legacy launch, UINT32_MAX publication in progress,
    // otherwise this is the exact length of the immutable BRT packet.
    alignas(64) std::atomic<uint32_t> launch_bytes;
    unsigned char launch[1536];
};
static_assert(sizeof(CtlHeader) <= 4096, "CtlHeader fits its 4 KiB region");

struct alignas(64) LedgerRow {
    std::atomic<int64_t> planned;     /* the rank's PINS figure (pool + pinned_other) */
    std::atomic<int64_t> pinned;      /* pinned now */
    std::atomic<int64_t> peak;        /* the most it held pinned */
    int64_t              rsv[5];
};
struct alignas(64) JobLedger {
    std::atomic<int64_t>  limit;      /* the job pin limit; < 0: none (Ctl::create's -1), 0: no room */
    std::atomic<int64_t>  shared;     /* the mailbox sections' pages, counted once */
    std::atomic<int64_t>  total;      /* every rank's pinned + shared */
    std::atomic<uint64_t> refusals;   /* reserves refused past the limit */
    std::atomic<int64_t>  floor;      /* the job's host-RAM floor */
    BeforeStartSlot       before;     /* Available RAM before any rank started; the leader takes it */
    std::atomic<int64_t>  served;     /* 1 once the leader's server listens, for good: no rank's state keeps it */
    LedgerRow             row[kMaxRanks];
};
static_assert(sizeof(JobLedger) <= 4096, "JobLedger fits its 4 KiB region");

/* A failed start has no step. -1 already denotes an unknown step in the running loop. */
constexpr int kStartStep = -2;
constexpr int kFollowStep = -3;   /* a test's: after a follower's start, before its first step */

/* A follower's answer about one host-tier batch (wire.h), in one word so its parts agree. */
struct TierWord {
    uint32_t batch = 0;         /* the low 24 bits of the batch's number */
    int      state = 0;         /* 0 still out, 1 done, -1 failed */
    uint32_t jobs = 0;          /* a restore: the leading jobs that came back */
    static uint64_t pack(uint64_t batch, int state, uint64_t jobs = 0) {
        return (batch & 0xffffff) << 40 | (uint64_t)(uint8_t)(state + 1) << 32 | (uint32_t)jobs;
    }
    static TierWord of(uint64_t w) {
        TierWord t;
        t.batch = (uint32_t)(w >> 40);
        t.state = (int)(uint8_t)(w >> 32) - 1;
        t.jobs = (uint32_t)w;
        return t;
    }
    /* What it says of `number`: 0 while it speaks of an earlier one. */
    int about(uint64_t number) const { return batch == (number & 0xffffff) ? state : 0; }
};

struct alignas(64) RankStatus {
    std::atomic<uint64_t> consumed_seq;   /* the last ring frame this rank finished */
    std::atomic<uint64_t> consumed_off;   /* monotonic ring offset past that frame */
    std::atomic<uint64_t> cmd_seq;        /* the last StepCmd applied (wire.h CmdHdr::seq) */
    std::atomic<uint64_t> samp_seq;       /* the last sampler packet loaded */
    std::atomic<int32_t>  err;            /* a start or step failure (RAD_E_*), 0 none */
    std::atomic<int32_t>  err_step;
    std::atomic<uint32_t> waiting;        /* parked on its doorbell */
    std::atomic<uint32_t> rsv0;
    std::atomic<uint64_t> heartbeat_ns;   /* moves while it waits between frames */
    std::atomic<uint64_t> applied_offer_seq;   /* the KV loan's last offer applied (ppc/loan.h) */
    std::atomic<int64_t>  loan_held;      /* what the slab still holds of it; stored first */
    std::atomic<int64_t>  loan_ceiling;
    std::atomic<uint64_t> faults;         /* local fault count */
    std::atomic<uint64_t> stats_seq;      /* bumped after each stats block write */
    std::atomic<uint64_t> tier_copy;      /* TierWord: the last host-tier copy out */
    std::atomic<uint64_t> tier_restore;   /* TierWord: the last restore, and how much of it came */
    std::atomic<uint64_t> tier_drain;     /* TierWord: the last drain of the transfer stream */
    std::atomic<uint64_t> prefix_file;    /* TierWord: the last save or load of a saved cache's share */
    alignas(64) std::atomic<int64_t> stat[kStatCount];
};
static_assert(sizeof(RankStatus) <= 4096, "RankStatus fits its 4 KiB region");

enum RpcVerb : int32_t {
    kRpcPing = 1, kRpcDrain = 2, kRpcReclaimKv = 3, kRpcStatsNow = 4, kRpcLoanHeld = 5,
    kRpcApplyLoan = 6, kRpcLowerLoan = 7,
    kRpcKept = 8,     /* args: step, byte offset, bytes. A part of the rows that step's KEEP named, into
                       * the follower's lane (rows.h); values: bytes, rows_sum */
};
struct alignas(64) RpcSlot {
    std::atomic<uint64_t> req;        /* the leader bumps it after writing verb and args */
    std::atomic<uint64_t> rep;        /* the follower sets it to req after writing the reply */
    int32_t verb;
    int32_t status;
    int64_t args[4];
    int64_t values[2];
    int64_t rsv[18];
};
static_assert(sizeof(RpcSlot) == 256, "RpcSlot is a shared layout");

enum FrameType : uint16_t { kFrameCmd = 1, kFrameSamp = 2, kFrameWrap = 3, kFrameRaw = 4 };
constexpr uint32_t kFrameMagic = 0x474e5250u;   /* "PRNG" */
struct RingFrame {                  /* 32 B, then `bytes` of payload padded to 64 */
    uint32_t magic;
    uint16_t type;                  /* FrameType */
    uint16_t rsv;
    uint64_t seq;                   /* per ring, from 1 */
    uint64_t bytes;
    uint64_t checksum;              /* FNV-1a of the payload (wire.h's fnv1a) */
};
static_assert(sizeof(RingFrame) == 32, "RingFrame is a shared layout");
struct alignas(64) RingHead {
    std::atomic<uint64_t> write_seq;   /* the last frame published */
    std::atomic<uint64_t> write_off;   /* monotonic offset past it */
    uint8_t rsv[48];
};

/* Where everything is, for a world and ring size. */
struct CtlLayout {
    int64_t header = 0, ledger = 0, status = 0, rpc = 0, agree = 0, agree_round = 0, rings = 0;
    int64_t ring_bytes = 0;         /* the frames' area of one ring (after its RingHead) */
    int64_t ring_stride = 0;
    int64_t total = 0;
    uint64_t sig = 0;
};
CtlLayout ctl_layout(int world, int64_t ring_bytes);

class Ctl {
public:
    Ctl() = default;
    ~Ctl();
    Ctl(const Ctl&) = delete;
    Ctl& operator=(const Ctl&) = delete;

    /* ---- the supervisor */
    /* Create the section (refused if it exists) and its events, stamp the header for `world`
     * ranks; this Ctl keeps them alive. */
    int create(const std::string& job, int world, int64_t ring_bytes, uint64_t generation);

    /* ---- a rank (or a test's second view) */
    /* Open job `job`'s section as `rank` of `world`: the header's magic, version, world, job id and
     * layout signature must match. */
    int  open(const std::string& job, int rank, int world);
    void close();
    bool on() const { return base_ != nullptr; }
    int  rank() const { return rank_; }
    int  world() const { return world_; }
    const std::string& job() const { return job_; }
    const CtlLayout& layout() const { return lay_; }
    /* A model's own section inside a job that serves for longer than the model (session.h): pins
     * stay in the job's one ledger, in this process's row. `held`: what this process had pinned for
     * its other models when the load began. `job` must outlive this. */
    void set_home(Ctl* job, int64_t held = 0) { home_ = job; held_ = held; }
    Ctl* home() const { return home_; }

    CtlHeader*  header() const;
    JobLedger*  ledger() const;
    RankStatus* status(int r) const;
    RpcSlot*    rpc(int r) const;

    /* ---- the job's words */
    /* The first abort wins; sets the `abort` event too. `rank` -1: the supervisor. */
    void set_abort(int rank, uint32_t reason);
    bool aborted(uint64_t* word = nullptr) const;
    void set_stop();
    bool stopped() const;
    void set_state(RankState s);           /* this rank's */
    void beat();                           /* this rank's heartbeat (the leader's in the header too) */

    /* ---- the ring, leader side: append one frame to follower `f`'s ring, waiting up to
     * `timeout_ms` for space. RAD_E_CANCELLED on the job's abort, RAD_E_FULL past the bound (the
     * follower is not consuming), RAD_E_INVAL for a frame larger than half the ring. After the
     * abort every call returns RAD_E_CANCELLED at once, room or not. */
    int ring_write(int f, uint16_t type, const void* src, int64_t bytes, uint32_t timeout_ms);
    /* The same in two steps, for a writer that encodes in place: reserve, fill, publish. */
    int ring_reserve(int f, int64_t bytes, uint8_t** dst, uint32_t timeout_ms);
    int ring_publish(int f, uint16_t type, int64_t bytes);

    /* ---- the ring, follower side: the next frame, in order, waiting up to `timeout_ms` (0: no
     * bound). `idle` runs about every 50 ms while it waits (heartbeat, rpc_serve). RAD_OK with the
     * frame; RAD_E_CANCELLED on the job's abort (at once, even with a frame queued), and on the
     * leader's STOP word once no queued frame remains (queued frames are handed out first; the
     * caller tells the two apart with aborted()); RAD_E_STATE on a damaged frame (bad magic, wrong
     * sequence, a length past the ring, checksum); RAD_E_FULL when the bound passed with nothing. The payload stays valid
     * until ring_done. */
    int  ring_next(const uint8_t** src, uint16_t* type, int64_t* bytes, uint32_t timeout_ms,
                   const std::function<void()>& idle = {});
    void ring_done();

    /* ---- STATUS */
    void post_error(int err, int step);    /* this rank's */
    void startup_exception() noexcept;     /* publish before diagnostics or cleanup */
    /* The first follower that posted an error: RAD_OK when none, else its error, `*who`, `*step`. */
    int  follower_error(int* who, int* step) const;

    /* ---- RPC: the leader asks follower `f` (parked between steps) and waits for its answer. */
    int rpc_call(int f, int32_t verb, const int64_t args[4], int64_t values[2], uint32_t timeout_ms);
    /* The same in two steps, to ask several followers at once: every request posted must be waited
     * for before the next one to that follower. */
    int rpc_post(int f, int32_t verb, const int64_t args[4]);
    int rpc_wait(int f, int64_t values[2], uint32_t timeout_ms);
    /* A follower answers a pending request with `fn`; returns 1 when it answered one, 0 when none
     * was pending, or when a frame published before the request is still unread: that frame is
     * handed out first (ring_next), so an answer always follows everything the leader had
     * published when it asked. */
    int rpc_serve(const std::function<int(int32_t verb, const int64_t* args, int64_t* values)>& fn);

    /* ---- AGREE (audit 5.4). Agreements are numbered by call order, the same in every process;
     * each carries a tag, and a rank that meets another rank's tag or size stops every rank,
     * naming both. Bounded at 15 minutes (load skew) and by the job's abort and stop. Payloads
     * above kAgreeBytes take several rounds. */
    int agree_all(const char* tag, const void* mine, int64_t bytes, void* out /* world x bytes */);
    int agree_min(const char* tag, int64_t v, int64_t* out);
    int agree_max(const char* tag, int64_t v, int64_t* out);
    int agree_sum(const char* tag, int64_t v, int64_t* out);
    int agree_any(const char* tag, bool v, bool* out);
    /* Every rank's `hash` equal; else RAD_E_STATE with the first differing rank in `*who`. */
    int agree_equal(const char* tag, uint64_t hash, int* who = nullptr);
    int agree_rounds() const { return k_; }
    /* False: this rank's next agreements wait without the 15 minutes, for a rank that is itself waiting
     * on something with a bound of its own. The job's abort and stop still end them. */
    void agree_bounded(bool on) { agree_bounded_ = on; }
    /* The PINS agreement (audit 5.4, 7), after each rank's plan and before any pool is pinned:
     * every rank posts `mine` (its Available RAM read here), and every rank runs admit_job on the
     * same set, with the job limit and floor from the ledger and rank 0's readings of Available (now,
     * and `before` as its plan carries it), so every rank reaches the same verdict. `mailbox_bytes` is what THIS process has registered of libr4d's
     * mailbox sections (ppc3: each process that registers a section is charged for it once, so the
     * job counts it once a rank); it is added to `mine.pinned_now` (do not include it there too)
     * and, once admitted, reserved in the job ledger, where the device layer's pins (which do not
     * see libr4d's registrations) join it. In a session, `held` (set_home) joins `pinned_now`, and
     * what processes outside the session have pinned comes off the job's limit. RAD_OK when admitted; RAD_E_NOMEM with `out->why` on
     * every rank when refused. */
    int agree_pins(const RankPlan& mine, int64_t mailbox_bytes, JobAdmitOut* out);

    /* ---- the job pin ledger (audit 7). This rank reserves `bytes` against the job limit before a
     * pin; RAD_E_NOMEM past it, with `why` naming the job's figures. release gives them back. */
    int     ledger_reserve(int64_t bytes, std::string* why = nullptr);
    void    ledger_release(int64_t bytes);
    void    ledger_plan(int64_t planned);              /* this rank's PINS figure */
    int64_t ledger_limit() const;
    /* Read-only, for a reader (win/brt/live_job_room.h): the ledger's limit and total now, each
     * loaded with acquire, the limit first. false, with both left unchanged, when this Ctl maps no
     * section (never opened, closed, or off Windows): the figures are unavailable, which is never
     * "no limit". Two loads, not one cut, and a reading only: ledger_reserve's CAS stays the
     * authority on what is granted. */
    bool    ledger_read(int64_t* limit, int64_t* total) const;
    void    ledger_set_limit(int64_t limit);           /* the supervisor, before any rank starts */
    void    ledger_set_shared(int64_t bytes);
    /* Available RAM before any rank starts: set by the supervisor, taken once, by the leader's first
     * engine (device/before_start.h). Empty when nobody set it or it is taken. */
    void        ledger_set_before(int64_t avail, uint64_t now_ns);
    BeforeStart ledger_take_before();
    void        set_served();                          /* the leader: this job's server listens */
    bool        served() const;
    void    ledger_clear_rank(int r);                  /* the supervisor, for a rank that died */

private:
    void*       map_ = nullptr;       /* the section's handle */
    void*       ev_abort_ = nullptr;
    void*       stop_ev_ = nullptr;   /* the supervisor's: the job's `stop` event */
    std::vector<void*> ev_cmd_;       /* [rank] doorbells; [0] unused */
    std::vector<void*> ev_rpc_;
    char*       base_ = nullptr;
    int         rank_ = -1, world_ = 0;
    bool        owner_ = false;
    int64_t     held_ = 0;
    bool        agree_bounded_ = true;
    Ctl*        home_ = nullptr;      /* whose ledger counts this process's pins; null: this one's */
    std::string job_;
    CtlLayout   lay_{};
    int         k_ = 0;               /* the next agreement round */
    uint64_t    read_seq_ = 0, read_off_ = 0, next_off_ = 0;   /* follower ring position */
    std::vector<uint64_t> pend_off_;  /* leader: per follower, a reserved frame's offset */
    std::vector<int64_t>  pend_need_; /* and its padded size; 0: none reserved */
    int open_events(bool create);
    int agree_round(const char* tag, uint64_t th, int part, const void* mine, int64_t bytes,
                    int64_t total, void* out);
public:
    /* The supervisor: ask the leader to drain (a service stop), as Ctrl-Break would. */
    void request_stop();
};

/* ------------------------------------------------------------------ the process-wide job link
 *
 * One per rank process, from its start: the Ctl it opened (null for none) and a thread that watches
 * the job's stop and abort events and the supervisor's process. On stop the leader is asked to drain
 * (os::request_terminate); on abort or the supervisor's death the job is marked aborted and every
 * wait above returns. Without BRILLIANCE_PPC_SUPERVISOR only the events are watched. */
/* Owned abort watcher for collective gate-opening (core/engine_ppc.cpp). Replaces the detached
 * poller. The owner starts it once and joins after drain, before releasing transport
 * or the section. A callback can request stop but cannot join or destroy its own watch. */
class GateWatch {
public:
    GateWatch() = default;
    ~GateWatch() { stop(); }
    GateWatch(const GateWatch&) = delete;
    GateWatch& operator=(const GateWatch&) = delete;

    void start(Ctl* c, std::function<bool(bool first)> on_abort);
    void stop();
    bool running() const;
private:
    mutable std::mutex      mu_;
    std::condition_variable cv_;
    bool                    stop_ = false;
    bool                    active_ = false;
    std::thread             thread_;
    std::thread::id         joining_;
};

int  link_start(const std::string& job, int rank, int world);
Ctl* link_ctl();                      /* null outside a PPC rank */
bool link_stop_requested();
bool link_abort_requested();
bool link_leaving_requested();
/* Leaving suppresses leader signals. Late aborts still reach the gate watch until drain. */
void link_leaving();
/* Stop and join the rank link watchers, clear link_ctl(), and close the control section. */
void link_stop();

/* Own only a link opened here. In particular an engine borrowing the entry's
 * link must leave it mapped for the entry's startup exception handler. */
class RankLink {
public:
    RankLink() = default;
    RankLink(const RankLink&) = delete;
    RankLink& operator=(const RankLink&) = delete;
    ~RankLink() { if (ctl_) link_stop(); }
    int start(const std::string& job, int rank, int world) {
        const int rc = link_start(job, rank, world);
        if (rc >= 0) ctl_ = link_ctl();
        return rc;
    }
    Ctl* get() const { return ctl_; }
private:
    Ctl* ctl_ = nullptr;
};

/* Keep the link through exception publication, including final launch checks.
 * Release it on every return or unwind, before the caller stops the host. */
template<class Run, class Report>
int run_rank_entry(Run&& run, Report&& report) {
    RankLink link;
    try {
        return run(link);
    } catch (...) {
        if (Ctl* ctl = link.get()) ctl->startup_exception();
        report(link.get());
        return 2;
    }
}

/* A follower's console: Ctrl-C and Ctrl-Break are the leader's to act on (every process of the job
 * shares the console); the supervisor shields itself the same way (supervise.cpp). `on` false takes it
 * away again, for a launch that goes on as the one-process server (main.cpp). */
void shield_console_interrupt(bool on = true);

/* The device layer's hook (win/device/hipnative.cpp, PinLedger): reserve in the job ledger before a
 * pin, release after a free. RAD_OK and no effect outside a PPC rank. */
int  job_pin_reserve(int64_t bytes, std::string* why = nullptr);
void job_pin_release(int64_t bytes);

}  /* namespace ppc */
}  /* namespace rad */
