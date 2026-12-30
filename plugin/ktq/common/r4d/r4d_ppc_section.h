/* r4d_ppc_section.h -- Brilliance: where the ranks of a KTQ all-reduce meet when each card has a
 * process of its own (process-per-card).
 *
 * The KTQ collectives meet in a table of pointers inside one process. In a process-per-card job a
 * peer is another process, so nobody else ever arrives there. This helper gives them libr4d's meeting
 * place instead (vendored unaltered common/r4d/r4d_mbsec.h, with r4d_brt_mailbox.h, from local
 * libr4d/): one named section for each instance, at fixed offsets, that every rank maps and registers
 * for its own card. A peer's buffers are then this rank's own card address plus an offset, and no
 * pointer is published.
 *
 * It follows libr4d's switch, BRILLIANCE_MAILBOX_SECTIONS, which the engine turns on for every rank
 * of a job. With the switch off nothing here runs and the plugin's own meeting is unchanged.
 * On Windows the include is unconditional: a missing or misplaced vendored header must fail the
 * build, not silently disable KTQ_PPC_SECTIONS.
 *
 * THE NAME is `Local\Brilliance-<job>-g<group>-w<world>-<kind>-<key>-<k>`: the instance's own cache
 * key, and <k> the k-th instance of that key this rank has built. Ranks therefore meet by what the
 * instance is, whatever else each of them builds in between.
 *
 * MEMORY TYPE. The whole view is registered hipHostRegisterMapped, which is coherent, the type of
 * the buffers it replaces (hipHostMallocCoherent). The kernels' handshakes need that.
 *
 * THE JOB'S ABORT. open_gates writes every flag and the reserved abort markers so that both
 * sequence and checksum waits can drain on Windows. The plugin exports
 * it as rad_ppc_open_gates, which the engine calls when a job aborts (win/device/transport.cpp).
 *
 * The registration is passed in, so tests/ktq_ppc_section_test.cpp drives all of this without a card. */
#pragma once

#if defined(_WIN32)
#define KTQ_PPC_SECTIONS 1
#include "r4d_ar_abort.h"

#include "r4d_mbsec.h"
#include "rad_abi.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace ktq_ppc {

/* Pins [p, p + bytes) for the current card and gives its card address; false, with why, if it cannot. */
struct Registrar {
    bool (*pin)(void* p, size_t bytes, void** card, std::string* why);
    void (*unpin)(void* p);
};

struct Meeting {
    r4d_mbsec::View   view;
    r4d_mbsec::Layout L;
    char*             card = nullptr;   /* the view's address on this rank's card */
    int               rank = 0;
    std::string       name;
    void (*unpin)(void*) = nullptr;

    int64_t scratch(int r) const { return (int64_t)(uintptr_t)(card + L.sc_off(r)); }
    int64_t flags(int r) const { return (int64_t)(uintptr_t)(card + L.fl_off(r)); }
};

inline bool on() {
    static const bool v = r4d_mbsec::parse_switch(std::getenv("BRILLIANCE_MAILBOX_SECTIONS")) == 1;
    return v;
}

inline std::mutex                       g_mu;
inline std::vector<Meeting*>            g_live;   /* what open_gates writes to */
inline std::map<std::string, long long> g_built;  /* by rank and key: the instances built so far */

inline std::string job() {
    const char* e = std::getenv("BRILLIANCE_PPC_JOB");
    if (e && r4d_mbsec::job_ok(e)) return e;
    return "p" + std::to_string((unsigned long)GetCurrentProcessId());
}

inline void leave(Meeting* m) {
    if (!m) return;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        for (size_t i = 0; i < g_live.size(); ++i)
            if (g_live[i] == m) { g_live.erase(g_live.begin() + (long long)i); break; }
    }
    if (m->card && m->unpin) m->unpin(m->view.v);
    r4d_mbsec::close_view(&m->view);
    delete m;
}

/* Meet the other ranks. `lib` names the plugin in messages, `kind` and `key` the instance. On RAD_OK
 * every rank has registered the section and *out holds this rank's side of it. */
inline int join(Meeting** out, const char* lib, const char* kind, long long group, int world, int rank,
                long long key, long long scratch_bytes, long long flag_bytes, int max_blocks,
                const Registrar& reg, int timeout_ms = 60000) {
    *out = nullptr;
    Meeting* m = new Meeting();
    m->rank = rank;
    m->unpin = reg.unpin;
    if (rank < 0 || rank >= world ||
        !r4d_mbsec::make_layout(&m->L, world, 1, scratch_bytes, flag_bytes, max_blocks, 0,
                                r4d_mbsec::kSlotsCoherent)) {
        delete m;
        return RAD_E_INVAL;
    }
    const std::string id = "g" + std::to_string(group) + "-w" + std::to_string(world) + "-" + kind + "-" +
                           std::to_string(key);
    long long k = 0;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        k = g_built[std::to_string(rank) + "/" + id]++;
    }
    m->name = "Local\\Brilliance-" + job() + "-" + id + "-" + std::to_string(k);

    auto fail = [&](const std::string& why, int rc) {
        std::fprintf(stderr, "[%s] process-per-card: rank %d of %d could not meet the other cards' "
                     "processes for a %s collective (%s): %s\n", lib, rank, world, kind, m->name.c_str(),
                     why.c_str());
        if (m->view.v) {
            r4d_mbsec::Hdr* h = (r4d_mbsec::Hdr*)m->view.v;
            if (rc == RAD_E_NOMEM) h->nomem[rank].store(1u);
            uint32_t z = 0;
            (void)h->abort.compare_exchange_strong(z, (uint32_t)rank + 1u);
        }
        leave(m);
        return rc;
    };
    std::string why = r4d_mbsec::open_view(&m->view, m->name, m->L.total);
    if (!why.empty()) return fail(why, RAD_E_NOMEM);
    r4d_mbsec::Hdr* h = (r4d_mbsec::Hdr*)m->view.v;
    why = r4d_mbsec::claim(h, m->L);
    if (!why.empty()) return fail(why, RAD_E_STATE);
    r4d_mbsec::pretouch(m->view.v, m->L.total);
    void* card = nullptr;
    if (!reg.pin(m->view.v, (size_t)m->L.total, &card, &why) || !card) return fail(why, RAD_E_NOMEM);
    m->card = (char*)card;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_live.push_back(m);
    }
    why = r4d_mbsec::barrier(h, world, 1, timeout_ms);
    if (!why.empty()) return fail(why, RAD_E_STATE);
    *out = m;
    return RAD_OK;
}

/* The job has aborted: end every wait on a flag. Returns the words written. Called again and again,
 * since a peer that still runs can write a flag back. */
inline int open_gates() {
    r4d_mbsec::g_job_abort.store(1u);
    long long n = 0;
    std::lock_guard<std::mutex> lk(g_mu);
    for (const Meeting* m : g_live) {
        const long long words = (m->L.ctl_bytes - r4d_mbsec::kHdrBytes) / 4;
        volatile unsigned int* w = (volatile unsigned int*)(m->view.v + r4d_mbsec::kHdrBytes);
        for (long long i = 0; i < words; ++i) w[i] = ktq_ar::gate;
        uint32_t z = 0;
        (void)((r4d_mbsec::Hdr*)m->view.v)->abort.compare_exchange_strong(z, (uint32_t)m->rank + 1u);
        n += words;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return n > 0x7fffffffLL ? 0x7fffffff : (int)n;
}

#if defined(__HIP__)
inline bool hip_pin(void* p, size_t bytes, void** card, std::string* why) {
    hipError_t e = hipHostRegister(p, bytes, hipHostRegisterMapped);
    if (e != hipSuccess) {
        (void)hipGetLastError();
        *why = std::string("hipHostRegister: ") + hipGetErrorString(e);
        return false;
    }
    e = hipHostGetDevicePointer(card, p, 0);
    if (e == hipSuccess && *card) return true;
    (void)hipGetLastError();
    (void)hipHostUnregister(p);
    *why = std::string("no card address: ") + hipGetErrorString(e);
    return false;
}
inline void hip_unpin(void* p) {
    (void)hipHostUnregister(p);
    (void)hipGetLastError();
}
inline Registrar hip_registrar() { return { hip_pin, hip_unpin }; }
#endif

}  /* namespace ktq_ppc */
#endif
