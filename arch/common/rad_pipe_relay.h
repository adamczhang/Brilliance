/* rad_pipe_relay.h -- the shared slots of the hand-off of a pipeline-parallel PROTOTYPE: the residual stream rows of one
 * prefill piece, from the engine that holds a model's first layers to the engine that holds its
 * last (RADIANCE_PIPE_STAGE=s/S, arch/qwen4exp_fp8/qwen4exp_fp8.cpp).
 *
 * Ported from hugypufy/radiance, branch pp2xtp2 (Apache-2.0), the work of hugypufy; Brilliance
 * (0.4.2) moved it onto Windows: a named section, the cards' own DMA into it, doorbells, and the
 * bounded waits and ABORT word of arch/common/rad_pipe_link.h.
 *
 * Two engines, each a plain TP2 serve on its own pair of cards, run the same prompt at once; each
 * cuts it into the same pieces. The first stage copies the wide stream's rows out after its last
 * layer and publishes them; the last stage waits for them, copies them in where its embedding
 * would have gone, and runs its layers and the head. The stream is replicated across a stage's
 * ranks, so rank 0 of the first stage writes and every rank of the last stage reads.
 *
 * THE SECTION (`Local\Brilliance-pipe-<job>-rows`, rad_pipe_link.h's names). Its layout, fixed by
 * the first open (both engines compute it from the same model):
 *
 *   Header  magic, ring depth, bytes a row, most rows a slot holds, bytes a slot, readers present
 *   Slot    (ring of them)  ready: piece k + 1 once rank 0 of the first stage's copy has landed;
 *                             done[r]: piece k + 1 once rank r of the last stage's copy has landed;
 *                             rows: the piece's row count (the two engines' cuts must agree);
 *                             then rows x rowb bytes, 256-byte aligned.
 *
 * Where the backend can pin a named section (rad_dev_map_shared: Windows' HIP backend) the whole
 * section is registered with HIP in each process, so the first stage's card copies its rows
 * straight into the slot and the last stage's cards copy them straight out: no pinned staging and
 * no CPU copy (`direct`). Elsewhere the section is plain shared memory and each rank keeps pinned
 * slots of its own, the upstream's staged hand-off (a CPU copy between the two).
 *
 * Every step of one sequence crosses, prefill and decode alike (a decode step's rows are the
 * model's only if the first stage went on from the last stage's tokens, which the engines hand
 * back themselves, core/pipe_tokens.h).
 *
 * A producer may not take slot k before every present reader finished piece k - ring, and a reader
 * waits for piece k's `ready`. Each wait sleeps on a doorbell (one a reader rank for `ready`, one
 * for the producer's free slot) and is bounded: rad_pipe_link.h.
 */
#ifndef RAD_PIPE_RELAY_H
#define RAD_PIPE_RELAY_H

#include "rad_device.h"
#include "rad_pipe_link.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#define RAD_PIPE_PAUSE() __builtin_ia32_pause()
#else
#define RAD_PIPE_PAUSE() do {} while (0)
#endif

namespace rad {
namespace arch {

struct PipeRelay {
    static constexpr uint64_t kMagic  = 0x3545504950444152ull;   /* "RADPIPE5" */
    static constexpr int      kReaders = 2;
    struct Slot {
        volatile uint64_t ready;
        volatile uint64_t done[kReaders];
        int64_t           rows;
        int64_t           pad[5];
    };
    struct Header {
        uint64_t magic, ring, rowb, max_rows, slot_bytes, readers;
        volatile uint64_t present;      /* bit r: last-stage rank r has opened the slots */
    };
    static constexpr int64_t kSlotHead = 256;   /* the slot's words, padded to a 256-byte line */
    static constexpr int64_t kHeadBytes = 4096; /* the header's page */

    uint8_t* base      = nullptr;
    size_t   bytes     = 0;
    Header*  h         = nullptr;
    int      ring      = 0;
    int64_t  rowb      = 0, max_rows = 0, slot_bytes = 0;
    int      role      = 0;          /* 0: the first stage (produces), 1: the last (consumes) */
    int      rank      = 0;
    uint64_t pieces    = 0;          /* produced or consumed by this process so far */
    char     why[240] = {0};

    /* Where the section lives: registered with HIP (`direct`) or a plain view. */
    bool          direct = false;
    pipe::Section plain;
    pipe::Link    link;              /* the stages' control: ABORT word, states, liveness */
    pipe::Bell    bell_ready[kReaders];
    pipe::Bell    bell_free;

    /* ---- the staged hand-off (only where the section is not registered). The section's pages
     * are then memory no card may DMA to, so each rank keeps its own pinned slots and a helper
     * thread moves a piece between them and the section while the cards run:
     *   the first stage, rank 0: the card copies piece k into pinned slot k % ring behind the last
     *     layer and an event is recorded after the copy; the helper waits for the event, copies the
     *     slot into section slot k and publishes it (ready). `queued` counts the copies asked for,
     *     `freed` the pinned slots the helper is done with.
     *   the last stage, every rank: the step thread waits for section slot k, copies it into pinned
     *     slot k % ring and has the card copy it into the stream (`taken`). Before a pinned slot is
     *     taken again the copy asked for ring pieces ago has landed, and the section slot of that
     *     piece is released (done).
     * Direct, the pinned slot IS the section slot: the same events, counts and helper, no copy. */
    static constexpr int kMaxRing = 16;
    void*     pin = nullptr;                 /* staged: ring x max_rows x rowb, RAD_MEM_HOST_PINNED */
    RadEvent  ev[kMaxRing] = {};
    int64_t   rows_of[kMaxRing] = {0};
    std::atomic<uint64_t> queued{0}, freed{0}, loaded{0}, taken{0};
    std::atomic<int>      bad{0};
    std::mutex            mu;
    std::condition_variable cv;
    std::thread           helper;

    /* Opens the link (stage `stage` of `stages`), then the slots' section at the size this model
     * needs (an existing section's layout is checked against it), then the doorbells. 0, or a
     * negative RAD_E code with `why` said. */
    int open(int stage, int stages, int role_, int rank_, int64_t rowb_, int64_t max_rows_, int ring_) {
        role = role_; rank = rank_; rowb = rowb_; max_rows = max_rows_; ring = ring_;
        if (rank < 0 || (role == 1 && rank >= kReaders)) {
            std::snprintf(why, sizeof why, "the last stage reads with %d ranks at most (rank %d)",
                          kReaders, rank);
            return RAD_E_INVAL;
        }
        if (link.open(stage, stages, /*claim=*/false) < 0) {
            std::snprintf(why, sizeof why, "%s", link.why());
            return RAD_E_STATE;
        }
        /* The first stage's other ranks hold the same rows on their cards and hand nothing over
         * (pipe_produce returns at once for them): no slots, nothing pinned. */
        if (role == 0 && rank != 0) return 0;
        slot_bytes = (kSlotHead + max_rows * rowb + 255) & ~(int64_t)255;
        bytes      = (size_t)kHeadBytes + (size_t)ring * (size_t)slot_bytes;
        const std::string name = pipe::object_name("rows");
        int created = 0;
        base = (uint8_t*)rad_dev_map_shared(name.c_str(), (int64_t)bytes, &created);
        if (base) {
            direct = true;
        } else {
            const int rc = pipe::section_open(name, bytes, &plain, why, sizeof why);
            if (rc < 0) return rc;
            base = (uint8_t*)plain.base;
            created = plain.created ? 1 : 0;
        }
        h = (Header*)base;
        uint64_t* magic = &h->magic;
        if (created && __atomic_load_n(magic, __ATOMIC_ACQUIRE) == 0) {
            h->ring = (uint64_t)ring; h->rowb = (uint64_t)rowb; h->max_rows = (uint64_t)max_rows;
            h->slot_bytes = (uint64_t)slot_bytes; h->readers = kReaders;
            __atomic_store_n(magic, kMagic, __ATOMIC_RELEASE);
        } else {
            const uint64_t t0 = pipe::now_ms();
            while (__atomic_load_n(magic, __ATOMIC_ACQUIRE) != kMagic && pipe::now_ms() - t0 < 2000)
                RAD_PIPE_PAUSE();
        }
        if (h->magic != kMagic || h->ring != (uint64_t)ring || h->rowb != (uint64_t)rowb ||
            h->max_rows != (uint64_t)max_rows || h->slot_bytes != (uint64_t)slot_bytes) {
            std::snprintf(why, sizeof why, "%s holds another layout (ring %llu, row %llu, rows %llu)",
                          name.c_str(), (unsigned long long)h->ring, (unsigned long long)h->rowb,
                          (unsigned long long)h->max_rows);
            return -2;
        }
        for (int r = 0; r < kReaders; ++r) {
            char t[32];
            std::snprintf(t, sizeof t, "bell-rows-ready-r%d", r);
            if (pipe::bell_open(pipe::object_name(t), &bell_ready[r]) < 0) {
                std::snprintf(why, sizeof why, "no doorbell %s", t);
                return RAD_E_IO;
            }
        }
        if (pipe::bell_open(pipe::object_name("bell-rows-free"), &bell_free) < 0) {
            std::snprintf(why, sizeof why, "no doorbell rows-free");
            return RAD_E_IO;
        }
        if (role == 1) __atomic_fetch_or(&h->present, (uint64_t)1 << rank, __ATOMIC_ACQ_REL);
        return 0;
    }
    void close() {
        if (direct && base) rad_dev_free(base, RAD_MEM_HOST_MAPPED);
        else pipe::section_close(&plain);
        for (auto& b : bell_ready) pipe::bell_close(&b);
        pipe::bell_close(&bell_free);
        link.close();
        base = nullptr; h = nullptr; direct = false;
    }
    Slot*    slot(uint64_t k) const {
        return (Slot*)(base + kHeadBytes + (size_t)(k % (uint64_t)ring) * (size_t)slot_bytes);
    }
    uint8_t* data(uint64_t k) const { return (uint8_t*)slot(k) + kSlotHead; }
    /* Every present reader has finished piece `need` - 1 of slot `s`. */
    bool readers_done(const Slot* s, uint64_t need) const {
        const uint64_t p = __atomic_load_n(&h->present, __ATOMIC_ACQUIRE);
        for (int i = 0; i < kReaders; ++i)
            if ((p >> i) & 1)
                if (__atomic_load_n(&s->done[i], __ATOMIC_ACQUIRE) < need) return false;
        return true;
    }
    /* Publishes piece k (rows in place): ready, then every reader's doorbell. */
    void publish(uint64_t k, int64_t rows) {
        Slot* s = slot(k);
        s->rows = rows;
        __atomic_store_n(&s->ready, k + 1, __ATOMIC_RELEASE);
        for (auto& b : bell_ready) pipe::bell_ring(b);
    }
    /* A reader releases section slot of piece `need` - 1, and rings the producer. */
    void release(uint64_t k_slot, int me, uint64_t need) {
        __atomic_store_n(&slot(k_slot)->done[me], need, __ATOMIC_RELEASE);
        pipe::bell_ring(bell_free);
    }
};

}  // namespace arch
}  // namespace rad

#endif  // RAD_PIPE_RELAY_H
