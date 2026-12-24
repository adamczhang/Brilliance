/* engine_rows.cpp -- Brilliance, PPC-1: what the leader prepares for every card, and what it reads
 * from every card.
 *
 * In one process rank 0 fills a buffer once and copies it to each card, and it reads each card's
 * part of a result from that rank's own memory. In a process-per-card job each follower has its own
 * buffers, laid out as the leader's are, and its card's results are in its own process. The bytes
 * cross through the rows section (core/ppc/rows.h):
 *
 *   rows_send    the leader's bytes into the same buffer of every follower, in step order: the
 *                record's ROWS sections name the pieces, and rows_take copies one. A payload past
 *                half the section goes out in records of its own (POST, which runs nothing) ahead of
 *                the step's, so no size is refused;
 *                Media, control-vector slots, the sampler's think-exit boosts and what a
 *                generator's driver staged go this way;
 *   keep_send    asks followers to hold logits rows of a step, which each copies ahead of its
 *                sampler (keep_issue), and kept_fetch reads them once the step has run.
 *
 * WHAT WAITS FOR WHAT. rows_send waits for the followers to have read earlier pieces, as writing a
 * record waits for them to have read earlier records: a follower reads its ring whatever the cards
 * do. kept_fetch is a request (Ctl::rpc_post), under the rule the KV loan's take-back keeps
 * (engine_ppc.cpp): asked only with no published pass that the leader has not issued itself, so the
 * follower's card can finish what its answer waits for. A follower that died ends either wait by
 * the job's abort; one that only hangs, by its bound. */
#include "engine_priv.h"

#include "device/device.h"
#include "gen/replica.h"
#include "ppc/ctl.h"
#include "ppc/life.h"
#include "ppc/rows.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace rad {

/* Created by the leader and opened by the followers between two agreements, after declare. */
int Engine::rows_open() {
    if (!ppc_) return RAD_OK;
    bool bad = ppc_leader() && rows_.create(ppc_) < 0;
    RAD_TRY(ppc_agree_any("rows.create", &bad));
    if (bad) return RAD_E_NOMEM;
    if (ppc_follower()) bad = rows_.open(ppc_) < 0;
    RAD_TRY(ppc_agree_any("rows.open", &bad));
    return bad ? RAD_E_STATE : RAD_OK;
}

/* ------------------------------------------------------------------ down */

int Engine::rows_send(ppc::RowsTo to, uint32_t arg, const void* src, int64_t bytes, int64_t at) {
    if (!ppc_ || !ppc_leader()) return RAD_E_STATE;
    const auto* p = static_cast<const char*>(src);
    for (int64_t done = 0; done < bytes;) {
        /* The records that name the pieces so far, ahead of the pass they are for. */
        if (rows_.must_send()) RAD_TRY(seam_write(ppc::kCmdPost, nullptr));
        ppc::SecRows s{};
        s.to = to;
        s.arg = arg;
        s.at = at + done;
        s.bytes = std::min<int64_t>(bytes - done, ppc::Rows::kPiece);
        s.sum = ppc::rows_sum(p + done, s.bytes);
        RAD_TRY(rows_.put(p + done, s.bytes, &s.off, kPpcRingWaitMs));
        for (size_t i = 1; i < seam_links_.size(); ++i) seam_links_[i]->pending.rows(s);
        done += s.bytes;
    }
    return RAD_OK;
}

/* The media the last build staged, ahead of the section that uploads it. */
int Engine::rows_media() {
    for (const BatchBuilder::MediaPiece& m : sched_.media_pieces())
        RAD_TRY(rows_send((ppc::RowsTo)m.to, 0, m.src, m.bytes, m.at));
    return RAD_OK;
}

int Engine::rows_take(Rank& r, const ppc::SecRows& p) {
    const uint8_t* src = rows_.at(p.off, p.bytes);
    if (!src) {
        RAD_ERR("rank %d: a piece of %lld bytes at %llu is not in the rows section", r.index,
                (long long)p.bytes, (unsigned long long)p.off);
        return RAD_E_STATE;
    }
    if (ppc::rows_sum(src, p.bytes) != p.sum) {
        RAD_ERR("rank %d: a piece of the rows section does not match its checksum", r.index);
        return RAD_E_STATE;
    }
    int64_t room = 0;
    char* dst = nullptr;
    int st = RAD_OK;
    switch (p.to) {
    case ppc::kRowsMmPlanes:
    case ppc::kRowsEncPixels:
    case ppc::kRowsEncCoords:
    case ppc::kRowsEncBounds:
    case ppc::kRowsEncSegH:
    case ppc::kRowsEncSegW:
        if (fbuild_) dst = fbuild_->media_dst(p.to, &room, &st);
        break;
    case ppc::kRowsCvecSlot:
        if (cvec_slots_ && p.arg < (uint32_t)cvec_slots_->size()) {
            cvec_in_.resize((size_t)cvec_slots_->block_elems());
            dst = reinterpret_cast<char*>(cvec_in_.data());
            room = (int64_t)(cvec_in_.size() * sizeof(float));
        }
        break;
    case ppc::kRowsThinkExit:
        /* As many as the step samples; consumed with its sampler (follow). */
        if (p.at >= 0 && p.bytes > 0 && p.at + p.bytes <= r.te_rows_cap * (int64_t)sizeof(ThinkExitRow) &&
            (p.at + p.bytes) % (int64_t)sizeof(ThinkExitRow) == 0) {
            think_exit_rows_.resize((size_t)(p.at + p.bytes) / sizeof(ThinkExitRow));
            dst = reinterpret_cast<char*>(think_exit_rows_.data());
            room = p.at + p.bytes;
        }
        break;
    case ppc::kRowsGenStage:
        if (greplica_) {
            dst = greplica_->host();
            room = greplica_->bytes();
        }
        break;
    default: break;
    }
    if (st < 0) {
        RAD_ERR("rank %d: waiting for buffer %u to be free: %s", r.index, (unsigned)p.to, rad_strerror(st));
        return st;
    }
    if (!dst || p.at < 0 || p.at > room || p.bytes > room - p.at) {
        RAD_ERR("rank %d: %lld bytes at %lld do not fit this rank's buffer %u (%lld bytes)", r.index,
                (long long)p.bytes, (long long)p.at, (unsigned)p.to, (long long)room);
        return RAD_E_STATE;
    }
    std::memcpy(dst + p.at, src, (size_t)p.bytes);
    rows_.done(p.off, p.bytes);
    if (p.to == ppc::kRowsCvecSlot && p.at + p.bytes == room) {
        /* As quiet_service has it for rank 0: nothing of an earlier step reads the slot any more. */
        std::string why;
        RAD_TRY(drain_streams());
        r.mover.flush_invalidations();
        st = cvec_copy((int)p.arg, cvec_in_, &why);
        if (st < 0) RAD_ERR("control vectors: %s", why.c_str());
        RAD_TRY(rad_dev_set(r.device));
    }
    return st;
}

/* A control-vector slot's rows for every follower, between two steps. Each writes them before the next
 * record, so no request that names the slot reaches a card without them. */
int Engine::cvec_send(int slot, const std::vector<float>& rows, std::string* err) {
    int st = rows_send(ppc::kRowsCvecSlot, (uint32_t)slot, rows.data(),
                       (int64_t)(rows.size() * sizeof(float)));
    if (st >= 0) st = seam_write(ppc::kCmdPost, nullptr);
    if (st >= 0) return RAD_OK;
    *err = fmt("the other cards could not be sent the vector: %s", rad_strerror(st));
    if (!ppc_->aborted()) (void)ppc_fault(st, -1);
    return st;
}

/* ------------------------------------------------------------------ up: a step's logits rows */

int Engine::keep_send(int32_t step, const std::vector<ppc::SecRange>& ranges,
                      const std::vector<char>& want) {
    if (!ppc_ || ranges.empty()) return RAD_E_STATE;
    for (size_t f = 1; f < seam_links_.size() && f < want.size(); ++f)
        if (want[f]) seam_links_[f]->pending.keep(step, ranges);
    return RAD_OK;
}

int Engine::kept_fetch(int32_t step, int64_t n_rows, const std::vector<char>& want,
                       std::vector<std::vector<float>>* out) {
    if (seam_open_.load(std::memory_order_acquire)) {
        RAD_ERR("process-per-card: internal fault, not a setting: rows were asked back while a "
                "published pass was not yet issued on rank 0's card");
        return RAD_E_STATE;
    }
    const int world = cfg_.tp;
    out->resize((size_t)world);
    std::vector<int64_t> size((size_t)world, 0), got((size_t)world, 0);
    for (int f = 1; f < world; ++f) {
        if (!want[(size_t)f]) continue;
        const int64_t n = n_rows * ppc_windows_[(size_t)f - 1].n_local;
        (*out)[(size_t)f].resize((size_t)n);
        size[(size_t)f] = n * (int64_t)sizeof(float);
    }
    int st = RAD_OK;
    for (bool more = true; more && st >= 0;) {
        more = false;
        /* Every card at once, then each answer; a request posted is always waited for. */
        std::vector<int64_t> part((size_t)world, 0);
        for (int f = 1; f < world; ++f) {
            const int64_t left = size[(size_t)f] - got[(size_t)f];
            if (left <= 0) continue;
            const int64_t n = std::min<int64_t>(left, ppc::kRowsUpBytes);
            const int64_t args[4] = { step, got[(size_t)f], n, 0 };
            if (const int rc = ppc_->rpc_post(f, ppc::kRpcKept, args); rc < 0) { st = rc; continue; }
            part[(size_t)f] = n;
        }
        for (int f = 1; f < world; ++f) {
            const int64_t n = part[(size_t)f];
            if (!n) continue;
            int64_t v[2] = { 0, 0 };
            int rc = ppc_->rpc_wait(f, v, kPpcRingWaitMs);
            const uint8_t* lane = rows_.lane(f);
            if (rc >= 0 && (v[0] != n || !lane || ppc::rows_sum(lane, n) != (uint64_t)v[1])) rc = RAD_E_STATE;
            if (rc < 0) {
                if (rc != RAD_E_NOMEM && !ppc_->aborted()) {
                    RAD_ERR("process-per-card: rank %d did not hand over the rows of step %d: %s; the job "
                            "ends", f, (int)step, rad_strerror(rc));
                    (void)ppc_fault(rc, step);
                }
                if (st >= 0 || st == RAD_E_NOMEM) st = rc;
                continue;
            }
            std::memcpy(reinterpret_cast<char*>((*out)[(size_t)f].data()) + got[(size_t)f], lane, (size_t)n);
            got[(size_t)f] += n;
            more |= got[(size_t)f] < size[(size_t)f];
        }
        for (int f = 1; f < world; ++f) more |= got[(size_t)f] < size[(size_t)f];
    }
    return st;
}

/* The rows this follower was asked to hold, copied off the card behind the pass and ahead of the
 * sampler. Memory that cannot be had is the scored requests' failure, not the job's, as it is in one
 * process (stage_scored_rows): the leader is told when it asks. */
int Engine::keep_issue(Rank& r, int32_t step) {
    if (kept_.ask.empty()) return RAD_OK;
    std::vector<ppc::SecRange> ask;
    ask.swap(kept_.ask);
    const rad_buf buf = r.program.logits_buf;
    if (buf == RAD_NULL_HANDLE || (size_t)buf >= r.program.buffers.size()) return RAD_E_STATE;
    const RadBufDecl& d = r.program.buffers[buf].decl;
    const int64_t width = r.sampler.config().n_vocab_local * (int64_t)sizeof(float);
    int64_t rows = 0;
    for (const ppc::SecRange& a : ask) {
        if ((int64_t)a.first + a.count > d.shape[0]) return RAD_E_STATE;
        rows += a.count;
    }
    const char* logits = static_cast<const char*>(r.ctx.buf_ptr(buf));
    if (!logits || width <= 0) return RAD_E_STATE;
    kept_.step = step;
    kept_.bytes = rows * width;
    kept_.st = RAD_OK;
    if (kept_.bytes > kept_.cap) {
        /* The leader has read the last rows before it asks for more. */
        if (kept_.host) rad_dev_free(kept_.host, RAD_MEM_HOST_PINNED);
        kept_.host = static_cast<float*>(rad_dev_alloc(kept_.bytes, RAD_MEM_HOST_PINNED));
        kept_.cap = kept_.host ? kept_.bytes : 0;
        if (!kept_.host) {
            RAD_ERR("rank %d: no pinned memory for %lld logits rows; the leader cancels the requests "
                    "that asked for them", r.index, (long long)rows);
            kept_.st = RAD_E_NOMEM;
            return RAD_OK;
        }
    }
    if (!kept_.ev && rad_event_create_as(&kept_.ev, RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT) < 0)
        return RAD_E_DEVICE;
    char* dst = reinterpret_cast<char*>(kept_.host);
    for (const ppc::SecRange& a : ask) {
        RAD_TRY(rad_memcpy_async(dst, logits + a.first * width, a.count * width, r.ctx.stream()));
        dst += a.count * width;
    }
    return rad_event_record(kept_.ev, r.ctx.stream());
}

int Engine::kept_serve(const int64_t* a, int64_t* v) {
    if (a[0] != kept_.step) return RAD_E_STATE;
    RAD_TRY(kept_.st);
    uint8_t* lane = rows_.lane(cfg_.ppc_rank);
    if (!lane || a[1] < 0 || a[2] <= 0 || a[2] > ppc::kRowsUpBytes || a[1] > kept_.bytes - a[2])
        return RAD_E_STATE;
    RAD_TRY(rad_event_sync(kept_.ev));
    std::memcpy(lane, reinterpret_cast<const char*>(kept_.host) + a[1], (size_t)a[2]);
    v[0] = a[2];
    v[1] = (int64_t)ppc::rows_sum(lane, a[2]);
    return RAD_OK;
}

/* The stream is drained by the caller (~Engine). */
void Engine::kept_free() {
    if (kept_.host) rad_dev_free(kept_.host, RAD_MEM_HOST_PINNED);
    if (kept_.ev) rad_event_destroy(kept_.ev);
    kept_ = Kept{};
}

}  /* namespace rad */
