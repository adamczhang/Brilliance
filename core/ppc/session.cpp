/* session.cpp -- see session.h. */
#include "ppc/session.h"
#include "ppc/life.h"
#include "ppc/job.h"
#include "rad_internal.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <list>

namespace rad {
namespace ppc {

namespace {

constexpr uint32_t kOpenMagic = 0x4e504f53u;   /* "SOPN" */
struct OpenHead {
    uint32_t magic, id;
    int32_t  rank, world;
    uint32_t name, model, text, path;          /* lengths of what follows, in this order */
    uint32_t sole;
};
static_assert(sizeof(OpenHead) == 36, "OpenHead is a shared layout");

std::atomic<uint32_t> g_next_id{ 1 };
std::atomic<int>      g_live{ 0 };
std::mutex            g_open_mu;               /* a job ring has one writer at a time */

}  /* namespace */

std::vector<uint8_t> encode_session_open(const SessionOpen& o) {
    OpenHead h{};
    h.magic = kOpenMagic;
    h.id = o.id;
    h.rank = o.rank;
    h.world = o.world;
    h.name = (uint32_t)o.name.size();
    h.model = (uint32_t)o.model.size();
    h.text = (uint32_t)o.text.size();
    h.path = (uint32_t)o.path.size();
    h.sole = o.sole ? 1 : 0;
    std::vector<uint8_t> b(sizeof h);
    std::memcpy(b.data(), &h, sizeof h);
    for (const std::string* s : { &o.name, &o.model, &o.text, &o.path }) b.insert(b.end(), s->begin(), s->end());
    return b;
}

bool decode_session_open(const uint8_t* src, int64_t bytes, SessionOpen* out, std::string* why) {
    auto no = [&](const char* w) { if (why) *why = w; return false; };
    OpenHead h{};
    if (!src || !out || bytes < (int64_t)sizeof h) return no("it is shorter than its head");
    std::memcpy(&h, src, sizeof h);
    if (h.magic != kOpenMagic) return no("it is not an open record");
    if ((uint64_t)sizeof h + h.name + h.model + h.text + h.path != (uint64_t)bytes)
        return no("its lengths do not add up");
    if (h.world < 2 || h.world > kMaxRanks || h.rank < 1 || h.rank >= h.world || !h.id)
        return no("its rank or world is out of range");
    const char* p = (const char*)src + sizeof h;
    SessionOpen o;
    o.id = h.id;
    o.rank = h.rank;
    o.world = h.world;
    o.sole = h.sole != 0;
    o.name.assign(p, h.name);
    o.model.assign(p + h.name, h.model);
    o.text.assign(p + h.name + h.model, h.text);
    o.path.assign(p + h.name + h.model + h.text, h.path);
    if (!valid_job_id(o.name)) return no("its section name is not valid");
    *out = std::move(o);
    return true;
}

std::string session_name(const std::string& job, uint32_t id) {
    const std::string n = job + ".s" + std::to_string(id);
    return valid_job_id(n) ? n : std::string();
}

int Session::open(Ctl& job, const std::string& model, const std::string& text,
                  const std::vector<int>& procs, int64_t ring_bytes, bool sole,
                  const std::string& path) {
    if (ctl_.on() || !job.on() || job.rank() != 0) return RAD_E_STATE;
    const int world = (int)procs.size();
    if (world < 2 || world > kMaxRanks || procs[0] != 0) return RAD_E_INVAL;
    for (int r = 1; r < world; ++r) {
        if (procs[(size_t)r] < 1 || procs[(size_t)r] >= job.world()) return RAD_E_INVAL;
        for (int q = 1; q < r; ++q)
            if (procs[(size_t)q] == procs[(size_t)r]) return RAD_E_INVAL;
    }
    std::lock_guard<std::mutex> lk(g_open_mu);
    SessionOpen o;
    o.id = g_next_id.fetch_add(1);
    o.world = world;
    o.model = model;
    o.text = text;
    o.path = path;
    o.sole = sole;
    o.name = session_name(job.job(), o.id);
    if (o.name.empty()) return RAD_E_INVAL;
    if (const int st = own_.create(o.name, world, ring_bytes, job.header()->generation); st < 0) return st;
    if (const int st = ctl_.open(o.name, 0, world); st < 0) { own_.close(); return st; }
    ctl_.set_home(&job, job.ledger()->row[job.rank()].pinned.load());
    job_ = &job;
    id_ = o.id;
    ctl_.set_state(kRankStarting);
    int told = 1;
    for (; told < world; ++told) {
        o.rank = told;
        const std::vector<uint8_t> b = encode_session_open(o);
        const int st = job.ring_write(procs[(size_t)told], kFrameRaw, b.data(), (int64_t)b.size(), 30000);
        if (st >= 0) continue;
        RAD_ERR("process-per-card: model %s: process %d could not be told to load it: %s",
                model.c_str(), procs[(size_t)told], rad_strerror(st));
        ctl_.set_abort(0, kAbortStartup);
        /* The ranks never told have nothing to close. */
        for (int r = told; r < world; ++r) ctl_.header()->rank[r].state.store(kRankClosed);
        (void)close();
        return st;
    }
    return RAD_OK;
}

int Session::join(Ctl& job, const SessionOpen& o) {
    if (ctl_.on() || !job.on()) return RAD_E_STATE;
    if (const int st = ctl_.open(o.name, o.rank, o.world); st < 0) return st;
    ctl_.set_home(&job, job.ledger()->row[job.rank()].pinned.load());
    job_ = &job;
    id_ = o.id;
    ctl_.set_state(kRankStarting);
    return RAD_OK;
}

void Session::finished() {
    if (ctl_.on() && ctl_.rank() > 0) ctl_.set_state(kRankClosed);
}

int Session::close(uint32_t wait_ms) {
    if (!ctl_.on()) return RAD_OK;
    int rc = RAD_OK;
    if (ctl_.rank() == 0) {
        if (!ctl_.stopped() && !ctl_.aborted()) ctl_.set_abort(0, kAbortStartup);
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 1; r < ctl_.world() && rc == RAD_OK; ++r)
            while (ctl_.header()->rank[r].state.load(std::memory_order_acquire) != kRankClosed) {
                if (job_->aborted()) { rc = RAD_E_CANCELLED; break; }
                if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(wait_ms)) {
                    RAD_ERR("process-per-card: session %u: rank %d has not given its card back after "
                            "%u s (state %s); the job ends", id_, r, wait_ms / 1000,
                            rank_state_name(ctl_.header()->rank[r].state.load()));
                    job_->set_abort(0, kAbortStopTimeout);
                    rc = RAD_E_STATE;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
    }
    ctl_.close();
    own_.close();
    job_ = nullptr;
    return rc;
}

int SessionHost::live() { return g_live.load(std::memory_order_acquire); }

int SessionHost::run(Ctl& job, const Run& body) {
    struct Slot {
        std::thread       thread;
        std::atomic<bool> done{ false };
    };
    std::list<Slot> slots;
    auto sweep = [&](bool all) {
        for (auto it = slots.begin(); it != slots.end();) {
            if (!all && !it->done.load(std::memory_order_acquire)) { ++it; continue; }
            if (it->thread.joinable()) it->thread.join();
            it = slots.erase(it);
        }
    };
    int rc = RAD_OK;
    job.set_state(kRankServing);
    for (;;) {
        const uint8_t* src = nullptr;
        uint16_t type = 0;
        int64_t n = 0;
        int st = job.ring_next(&src, &type, &n, 0, [&] { sweep(false); });
        if (st == RAD_E_CANCELLED) {
            rc = job.aborted() ? st : RAD_OK;
            break;
        }
        SessionOpen o;
        std::string why = "it is not an open record";
        if (st >= 0 && (type != kFrameRaw || !decode_session_open(src, n, &o, &why))) {
            RAD_ERR("process-per-card: process %d refused a record from the leader: %s", job.rank(),
                    why.c_str());
            st = RAD_E_STATE;
        }
        if (st < 0) {
            rc = rank_fault(job, st, -1);
            break;
        }
        job.ring_done();
        slots.emplace_back();
        Slot& s = slots.back();
        g_live.fetch_add(1);
        s.thread = std::thread([&job, &body, &s, o = std::move(o)] {
            struct End {
                Slot& s;
                ~End() { s.done.store(true, std::memory_order_release); }
            } end{ s };
            Session session;
            const int js = session.join(job, o);
            if (js < 0) {
                /* The leader would wait for this rank in its first agreement: end the job. */
                g_live.fetch_sub(1);
                RAD_ERR("process-per-card: process %d could not join session %s: %s", job.rank(),
                        o.name.c_str(), rad_strerror(js));
                (void)rank_fault(job, js, kStartStep);
                return;
            }
            try {
                body(o, session);
            } catch (...) {
                if (Ctl* c = session.ctl()) c->startup_exception();
                RAD_ERR("process-per-card: process %d: model %s ended by an exception", job.rank(),
                        o.model.c_str());
            }
            g_live.fetch_sub(1);
            session.finished();
        });
    }
    sweep(true);
    return rc;
}

}  /* namespace ppc */
}  /* namespace rad */
