/* core/pipe_tokens.h -- the committed tokens of a pipeline-parallel PROTOTYPE's decode, from the
 * engine that holds a model's last layers to the one that holds its first (RADIANCE_PIPE_STAGE).
 *
 * Ported from hugypufy/radiance, branch pp2xtp2 (Apache-2.0), the work of hugypufy; Brilliance
 * (0.4.2) moved it onto Windows: a named section, doorbells, and the bounded waits and ABORT word
 * of arch/common/rad_pipe_link.h.
 *
 * Two engines run the same request at once. The architecture's step hands each step's stream rows
 * forward (arch/common/rad_pipe_relay.h), so the last stage's logits are the model's and the
 * tokens it samples are the ones to go on with; the first stage's are its own layers' alone. So
 * before the first stage commits a step's tokens it takes the last stage's instead: its sequences
 * then carry the tokens the last stage emitted, its caches stay the model's, and the rows it hands
 * forward next are the model's. Its own sampler still runs and still costs a row; nothing of it is
 * kept.
 *
 * The records cross through a second section both processes map, beside the rows'
 * (`Local\Brilliance-pipe-<job>-tok`): a ring of records, record j holding the tokens of the j-th
 * step that produced a logit row and `seq` = j + 1 once written; `taken` in the header counts the
 * records the first stage has read. Both engines count from zero, so the section is new at every
 * start of the pair (serve-pipe.ps1 names a new job each time). Every wait sleeps on a doorbell and
 * is bounded, and ends on the other stage's abort, stop or death (rad_pipe_link.h). */
#ifndef RAD_PIPE_TOKENS_H
#define RAD_PIPE_TOKENS_H

#include <arch/rad_pipe_link.h>
#include "rad_core.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>

namespace rad {

/* The first stage's own copy of a request (Brilliance, 0.4.2; Engine::run_server sets it through
 * SchedulerBridge::set_prep). Its logits are not the model's -- the last stage holds the layers after
 * the cut and the head -- so it cannot compute logprobs, and a request asking for them failed there
 * ("the logprobs of a token it generated could not be computed"). Its answer is never a client's:
 * the proxy answers with the last stage's, which computes them from its own head. Nothing dropped
 * here changes the step: the plan's entries and the request's hash (Engine::pipe_hash) do not read
 * it. */
inline void pipe_first_stage_prep(Request& r) { r.sp.n_probs = -1; }

struct PipeTokens {
    static constexpr uint64_t kMagic = 0x524144544f4b454eull;   /* "RADTOKEN" */
    static constexpr int      kRing  = 64;
    static constexpr int      kMax   = 256;                     /* a step's logit rows at most */
    static constexpr int kDraft = 8; /* a draft chain's maximum length for the next step */
    struct Out {
        int32_t tok;                  /* the token committed after the accepted drafts */
        int32_t acc;                  /* drafts accepted */
        int32_t n_draft;              /* drafts proposed for the next step, at most kDraft */
        int32_t draft[kDraft];
    };
    struct Rec {
        volatile uint64_t seq;        /* j + 1 once record j is written */
        int64_t           n;          /* entries: one a sequence with a logit row */
        Out               e[kMax];
    };
    struct Header {
        uint64_t           magic, ring, max;
        volatile uint64_t  taken;      /* records the first stage has read */
        volatile uint64_t  plan_taken; /* plans the mirror has applied */
    };

    /* ---- the plan of a step, for several requests a step. Two schedulers cannot be left to
     * agree -- a request landing between their decision points is admitted a step apart, and the
     * rows handed forward are wrong from there on -- so the first stage's scheduler decides alone:
     * it publishes each step's plan before it issues the step, and the last stage mirrors it. It
     * parks what arrives over HTTP, and for each plan admits the same requests, in the same order
     * (by a hash of the request), builds its step, and fails it unless the entries match. An entry
     * is one sequence's part in the step: `ord` is its request's admission ordinal (the n-th the
     * planner admitted), so it names the same request in both engines whatever their own ids. */
    static constexpr int kMaxNew   = 16;   /* requests admitted into one step */
    static constexpr int kMaxEnt   = 64;   /* sequences in one step's batch */
    static constexpr int kPlanRing = 16;
    struct Ent {
        uint64_t ord;
        int32_t  n_tokens, ctx_len, n_spec;
        uint32_t flags;              /* bit 0 produces_token, bit 1 is_prefill */
    };
    struct Plan {
        volatile uint64_t seq;       /* n + 1 once plan n is written */
        int64_t  step;               /* the planner's RadBatch::step */
        int32_t  n_new;
        uint32_t n_e;
        /* The batch split (Scheduler::set_split): the group of sequences whose rows the step
         * carries, 0 or 1; -1 when the step carries whatever is running. The mirror plans its own
         * step for that group (Scheduler::mirror_group). */
        int32_t  group;
        /* --prefill-interleave: the step held its prefill rows and admitted nothing (the
         * planner's count is its own: the mirror takes the hold from here). */
        int32_t  hold;
        int32_t  pad[2];
        uint64_t new_hash[kMaxNew];  /* the requests this step admits, in entry order */
        Ent      e[kMaxEnt];
    };

    void*    base  = nullptr;
    size_t   bytes = 0;
    uint64_t mine  = 0;               /* this engine's next record, to write or to read */
    uint64_t plans = 0;               /* this engine's next plan, to write or to read */
    char     why[400] = {0};
    pipe::Link*   link = nullptr;     /* the engine's: the ABORT word, the other stage's standing */
    int           peer = 0;           /* the other stage */
    pipe::Section sec;
    /* Rung after each publish: a record (`tok`), a record read (`tok-taken`), a plan (`plan`), a
     * plan applied (`plan-taken`). One waiter each. */
    pipe::Bell    bell_tok, bell_tok_taken, bell_plan, bell_plan_taken;

    PipeTokens() = default;
    PipeTokens(const PipeTokens&) = delete;
    PipeTokens& operator=(const PipeTokens&) = delete;
    ~PipeTokens() {
        pipe::section_close(&sec);
        pipe::bell_close(&bell_tok);
        pipe::bell_close(&bell_tok_taken);
        pipe::bell_close(&bell_plan);
        pipe::bell_close(&bell_plan_taken);
        base = nullptr;
    }

    /* A bounded wait for the other stage (rad_pipe_link.h): RAD_OK, or negative with `why` said. */
    template <class Pred>
    int wait_or(Pred ready, const pipe::Bell& bell, const char* what, unsigned long long j) {
        return link->wait(ready, &bell, peer, what, j, why, sizeof why);
    }

    Header* h() const { return (Header*)base; }
    Rec*    rec(uint64_t j) const {
        return (Rec*)((uint8_t*)base + sizeof(Header) + (size_t)(j % (uint64_t)kRing) * sizeof(Rec));
    }

    /* Maps the token section and opens its doorbells; `l` is the engine's open link (stage `l->
     * stage()` of two). RAD_OK, or a negative RAD_E code with `why` said. */
    int open(pipe::Link* l) {
        link = l;
        peer = 1 - l->stage();
        bytes = sizeof(Header) + (size_t)kRing * sizeof(Rec) + (size_t)kPlanRing * sizeof(Plan);
        const int rc = pipe::section_open(pipe::object_name("tok"), bytes, &sec, why, sizeof why);
        if (rc < 0) return rc;
        base = sec.base;
        /* Sections and events share one namespace on Windows: a doorbell is never named as a
         * section is (bell-*). */
        if (pipe::bell_open(pipe::object_name("bell-tok"), &bell_tok) < 0 ||
            pipe::bell_open(pipe::object_name("bell-tok-taken"), &bell_tok_taken) < 0 ||
            pipe::bell_open(pipe::object_name("bell-plan"), &bell_plan) < 0 ||
            pipe::bell_open(pipe::object_name("bell-plan-taken"), &bell_plan_taken) < 0) {
            std::snprintf(why, sizeof why, "cannot make the token relay's doorbells");
            return RAD_E_IO;
        }
        if (sec.created && __atomic_load_n(&h()->magic, __ATOMIC_ACQUIRE) == 0) {
            h()->ring = (uint64_t)kRing;
            h()->max  = (uint64_t)kMax;
            __atomic_store_n(&h()->taken, (uint64_t)0, __ATOMIC_RELEASE);
            __atomic_store_n(&h()->plan_taken, (uint64_t)0, __ATOMIC_RELEASE);
            __atomic_store_n(&h()->magic, kMagic, __ATOMIC_RELEASE);
        } else {
            const uint64_t t0 = pipe::now_ms();
            while (__atomic_load_n(&h()->magic, __ATOMIC_ACQUIRE) != kMagic && pipe::now_ms() - t0 < 2000)
                std::this_thread::yield();
        }
        if (h()->magic != kMagic || h()->ring != (uint64_t)kRing || h()->max != (uint64_t)kMax) {
            std::snprintf(why, sizeof why, "%s holds another layout", pipe::object_name("tok").c_str());
            return RAD_E_STATE;
        }
        return RAD_OK;
    }

    Plan* plan(uint64_t n) const {
        return (Plan*)((uint8_t*)base + sizeof(Header) + (size_t)kRing * sizeof(Rec) +
                       (size_t)(n % (uint64_t)kPlanRing) * sizeof(Plan));
    }
    /* The planner: the plan of its next step. */
    int put_plan(const Plan& p) {
        const uint64_t j = plans;
        if (j >= (uint64_t)kPlanRing) {
            const uint64_t need = j - (uint64_t)kPlanRing + 1;
            const int w = wait_or([&] { return __atomic_load_n(&h()->plan_taken, __ATOMIC_ACQUIRE) >= need; },
                                  bell_plan_taken, "the mirror's application of plan %llu", need - 1);
            if (w < 0) return w;
        }
        Plan* r = plan(j);
        std::memcpy((void*)r, &p, sizeof(Plan));
        __atomic_store_n(&r->seq, j + 1, __ATOMIC_RELEASE);
        pipe::bell_ring(bell_plan);
        ++plans;
        return RAD_OK;
    }
    /* The mirror: the plan of its next step into `out` -- RAD_OK once it is there, 1 when it has
     * not come within `max_wait` (nothing is planned while both engines are idle: not a failure),
     * negative when the pipeline was aborted or the planner is stopping or gone (`why` says). */
    int get_plan(uint64_t n, Plan* out, std::chrono::microseconds max_wait) {
        Plan* r = plan(n);
        const auto t0 = std::chrono::steady_clock::now();
        while (__atomic_load_n(&r->seq, __ATOMIC_ACQUIRE) < n + 1) {
            if (std::chrono::steady_clock::now() - t0 >= max_wait) return 1;
            const int pc = link->check_peer(peer, why, sizeof why);
            if (pc < 0) return __atomic_load_n(&r->seq, __ATOMIC_ACQUIRE) >= n + 1 ? RAD_OK : pc;
            pipe::bell_wait(bell_plan, 20);
        }
        std::memcpy(out, (const void*)r, sizeof(Plan));
        return RAD_OK;
    }
    /* The mirror, once the plan's requests are admitted and its copy is kept: the slot is the
     * planner's again. */
    void plan_applied(uint64_t n) {
        __atomic_store_n(&h()->plan_taken, n + 1, __ATOMIC_RELEASE);
        pipe::bell_ring(bell_plan_taken);
    }

    /* The last stage: its next step with a logit row, an entry a sequence -- the committed token,
     * the drafts accepted and, behind the drafter's passes, the drafts proposed (the first stage
     * plans its next step from them, Engine::pipe_draft_step). */
    int put(int64_t n, const Out* e) {
        if (n < 0 || n > kMax || !e) {
            std::snprintf(why, sizeof why, "a step with %lld logit rows (the relay holds %d)",
                          (long long)n, kMax);
            return RAD_E_INVAL;
        }
        const uint64_t j = mine;
        if (j >= (uint64_t)kRing) {
            /* the first stage read record j - ring before it is taken again */
            const uint64_t need = j - (uint64_t)kRing + 1;
            const int w = wait_or([&] { return __atomic_load_n(&h()->taken, __ATOMIC_ACQUIRE) >= need; },
                                  bell_tok_taken, "the first stage's read of record %llu",
                                  (unsigned long long)need - 1);
            if (w < 0) return w;
        }
        Rec* r = rec(j);
        r->n = n;
        std::memcpy((void*)r->e, e, (size_t)n * sizeof(Out));
        __atomic_store_n(&r->seq, j + 1, __ATOMIC_RELEASE);
        pipe::bell_ring(bell_tok);
        ++mine;
        return RAD_OK;
    }
    /* The first stage: the last stage's tokens of its next step with a logit row, `n` of them --
     * the two engines cut the request the same way or this is said. */
    int get(int64_t n, Out* e) {
        const uint64_t j = mine;
        Rec* r = rec(j);
        const int w = wait_or([&] { return __atomic_load_n(&r->seq, __ATOMIC_ACQUIRE) >= j + 1; },
                              bell_tok, "record %llu from the last stage", (unsigned long long)j);
        if (w < 0) return w;
        if (r->n != n || n < 0 || n > kMax) {
            link->set_abort(pipe::kAbortMismatch, "record %llu holds %lld tokens and stage %d's step "
                            "has %lld logit rows", (unsigned long long)j, (long long)r->n,
                            link->stage(), (long long)n);
            std::snprintf(why, sizeof why,
                          "record %llu holds %lld tokens and this stage's step has %lld logit rows: "
                          "the two engines cut the request differently",
                          (unsigned long long)j, (long long)r->n, (long long)n);
            return RAD_E_STATE;
        }
        std::memcpy(e, (const void*)r->e, (size_t)n * sizeof(Out));
        __atomic_store_n(&h()->taken, j + 1, __ATOMIC_RELEASE);
        pipe::bell_ring(bell_tok_taken);
        ++mine;
        return RAD_OK;
    }
};

}  // namespace rad
#endif /* RAD_PIPE_TOKENS_H */
