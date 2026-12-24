/* rows.h -- the bytes a job's ranks hand each other besides the step records: the rows the leader
 * prepared for every card, and the rows a follower's card holds that the leader must read.
 *
 * Brilliance. A step record (wire.h) carries decisions, a few KiB a step. A picture's embedding
 * rows, a control vector or a step's logits are megabytes. They cross here, in one more
 * pagefile-backed section `Local\Brilliance-<job>-rows`, and a record only names them.
 *
 * DOWN, leader to every follower: one area, written once and read by each. The leader puts a piece
 * at a monotonic offset, a record's ROWS section names the offset, and each follower copies the
 * piece where the section says and then posts how far it has read. The leader reuses a byte once
 * every follower is past it. A payload of any size crosses: it goes in pieces, and `must_send` says
 * when the records that name the pieces so far have to go out before the next piece is put, so the
 * leader never waits for bytes no follower has been told of. Nothing is refused for its size.
 *
 * UP, a follower to the leader: one lane each. It has no wait of its own: the leader asks through
 * the control section's request (Ctl::rpc_post, rpc_wait), the follower fills its lane and answers.
 * So a follower that is slow or dead ends the wait exactly as any other request to it does.
 *
 * REPLY, a follower to a thread of the leader that is not its step loop: one cell each, for work a
 * record started that the follower does away from its own step loop (an adapter's load).
 *
 * MEMORY. The section is ordinary pageable memory: never registered with HIP, in no card's pin
 * budget. Its size is fixed by the world alone (rows_section_bytes, job.h), and the job's host plan
 * counts it once.
 *
 * Off Windows every entry point returns RAD_E_UNSUPPORTED, as the control section's do. */
#pragma once
#include "ppc/job.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>

namespace rad {
namespace ppc {

class Ctl;

constexpr uint64_t kRowsMagic = 0x3153574f52505242ull;   /* "BRPROWS1" */

/* A checksum for megabytes: FNV-1a over 64-bit words in four lanes, the tail by bytes. */
uint64_t rows_sum(const void* p, int64_t n);

struct alignas(64) RowsHead {
    uint64_t magic;
    uint64_t generation;               /* the control section's: a stale section is refused */
    int32_t  world;
    int32_t  rsv;
    int64_t  total;
    struct alignas(64) Seen { std::atomic<uint64_t> off; };
    Seen     seen[kMaxRanks];          /* by rank: the offset past the last piece it copied */
};
static_assert(sizeof(RowsHead) <= 4096, "RowsHead fits its 4 KiB region");

struct alignas(64) RowsReply {
    std::atomic<uint64_t> id;          /* the request this answers, stored last */
    int32_t  status;
    int32_t  len;
    char     text[kRowsReplyBytes - 64 - 16];   /* why, when status is an error; cut to fit */
};
static_assert(sizeof(RowsReply) <= (size_t)kRowsReplyBytes, "RowsReply fits its cell");

class Rows {
public:
    Rows() = default;
    ~Rows() { close(); }
    Rows(const Rows&) = delete;
    Rows& operator=(const Rows&) = delete;

    /* The leader, then each follower. `ctl` must outlive this: its abort ends every wait. */
    int  create(Ctl* ctl);
    int  open(Ctl* ctl);
    void close();
    bool on() const { return base_ != nullptr; }

    /* ---- DOWN, the leader */
    static constexpr int64_t kPiece = kRowsDownBytes / 4;    /* the most one piece holds */
    /* Copy `n` bytes (at most kPiece) in, waiting up to `timeout_ms` for every follower to be past
     * the space. `*off` is what the ROWS section names. RAD_E_CANCELLED on the job's abort,
     * RAD_E_FULL past the bound, RAD_E_STATE when must_send() was ignored. */
    int  put(const void* src, int64_t n, uint64_t* off, uint32_t timeout_ms);
    /* Half the area is named only by records not yet sent: send them before the next put. */
    bool must_send() const { return write_ - sent_ >= (uint64_t)kRowsDownBytes / 2; }
    /* Every piece put so far is named by a record the followers have been sent. */
    void sent() { sent_ = write_; }

    /* ---- DOWN, a follower */
    /* The piece at `off`; null when [off, off + n) is not a piece of this area. Valid until done. */
    const uint8_t* at(uint64_t off, int64_t n) const;
    void done(uint64_t off, int64_t n);

    /* ---- UP: follower `f`'s lane, kRowsUpBytes long. */
    uint8_t* lane(int f) const;

    /* ---- REPLY. A follower answers request `id` (from 1, one at a time); the leader looks for the
     * answer: false until it is there. */
    void answer(uint64_t id, int status, const std::string& why);
    bool answered(int f, uint64_t id, int* status, std::string* why) const;

private:
    int  map(void* h, int64_t total);
    RowsHead* head() const { return reinterpret_cast<RowsHead*>(base_); }
    char* down() const { return base_ + 4096; }
    RowsReply* reply(int f) const {
        return reinterpret_cast<RowsReply*>(base_ + 4096 + kRowsDownBytes +
                                            (int64_t)(world_ - 1) * kRowsUpBytes +
                                            (int64_t)(f - 1) * kRowsReplyBytes);
    }
    Ctl*     ctl_ = nullptr;
    void*    map_ = nullptr;
    char*    base_ = nullptr;
    int      rank_ = -1, world_ = 0;
    uint64_t write_ = 0, sent_ = 0;
};

}  /* namespace ppc */
}  /* namespace rad */
