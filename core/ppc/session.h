/* session.h -- one model's life inside a process-per-card job.
 *
 * In one process a server outlives its models: a model unloads, its memory comes back, and the next
 * request loads it again, beside other models. A job of rank processes does the same with sessions.
 * The rank processes live as long as the server, on the JOB's control section (ctl.h): its stop, its
 * abort, its one pin ledger. Every model load is a SESSION with a control section of its own, named
 * `<job>.s<k>`: its rings, agreements, rank states, statistics, stop and fault.
 *
 *   leader (rank 0, the server)               follower process
 *   Session::open: creates the section,       SessionHost::run: reads OPEN from the job's ring
 *     writes OPEN to each follower's job ring   and gives the session a thread
 *   the engine starts, serves, stops          the engine starts, follows, stops
 *   Session::close: waits for kRankClosed     the engine is destroyed, its caches trimmed, then
 *     from every follower                       Session::finished posts kRankClosed
 *
 * The leader's close is what makes an unload true: when it returns, every card's memory is back.
 *
 * A session that fails to START ends alone; the server goes on, as one process does. What a failure
 * while SERVING means is the engine's to decide (engine_ppc.cpp).
 *
 * Host memory, pageable: a session's section is 2 MiB of agreement rounds a rank and 2 MiB more, and one
 * ring a follower, touched only as used. It goes with the model. */
#pragma once
#include "ppc/ctl.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace rad {
namespace ppc {

/* What a follower process needs to take its part in a load. */
struct SessionOpen {
    uint32_t    id = 0;          /* from 1, in the order the job opened them */
    int32_t     rank = 0;        /* the receiver's rank in this model */
    int32_t     world = 0;       /* the model's ranks */
    bool        sole = false;    /* the job exists for this load: its failed start ends the job */
    std::string name;            /* the session's section (a job id) */
    std::string model;           /* the model's name in the configuration */
    std::string text;            /* the configuration, only when a reload changed it since launch */
    std::string path;            /* what the leader serves: a repository it fetched is a path here */
};
std::vector<uint8_t> encode_session_open(const SessionOpen& o);
/* Every length is checked against `bytes`; false with `why` on anything else. */
bool decode_session_open(const uint8_t* src, int64_t bytes, SessionOpen* out, std::string* why);
/* "<job>.s<id>", or "" when that is not a valid job id. */
std::string session_name(const std::string& job, uint32_t id);

class Session {
public:
    Session() = default;
    ~Session() { close(); }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    /* The leader. `procs[r]` is the job process that holds the model's rank r; procs[0] is this one
     * (0). Creates the section and tells each follower. On an error nothing is left open. */
    int open(Ctl& job, const std::string& model, const std::string& text,
             const std::vector<int>& procs, int64_t ring_bytes, bool sole = false,
             const std::string& path = {});
    /* A follower, from the record it read. */
    int join(Ctl& job, const SessionOpen& o);

    Ctl*     ctl() { return ctl_.on() ? &ctl_ : nullptr; }
    Ctl*     job() const { return job_; }
    uint32_t id() const { return id_; }

    /* A follower, once its engine is destroyed and its memory given back. */
    void finished();
    /* The leader waits for every follower's `finished`, up to `wait_ms`; past it the job is aborted,
     * since a card that keeps its memory cannot take the next load. A session with neither a stop nor
     * a fault yet is aborted first, so that no follower waits for a leader that left. Idempotent; a
     * follower only unmaps. RAD_OK, RAD_E_CANCELLED when the job ended, RAD_E_STATE past the bound. */
    int  close(uint32_t wait_ms = kCloseWaitMs);
    static constexpr uint32_t kCloseWaitMs = 180000;

private:
    Ctl*     job_ = nullptr;
    uint32_t id_ = 0;
    Ctl      own_;               /* the leader's: keeps the section and its events alive */
    Ctl      ctl_;               /* this rank's view */
};

/* A follower process's main loop: every session the leader opens runs `run` on a thread of its own,
 * until the job stops or aborts; then the threads are joined. `run` gets a joined session and returns
 * when that model's engine is gone. RAD_OK on the job's ordered stop, a RAD_E_* otherwise. */
class SessionHost {
public:
    using Run = std::function<void(const SessionOpen&, Session&)>;
    int run(Ctl& job, const Run& body);
    /* Sessions whose engine still lives in this process, the caller's included. */
    static int live();
};

}  /* namespace ppc */
}  /* namespace rad */
