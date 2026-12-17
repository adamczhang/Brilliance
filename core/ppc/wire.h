/* wire.h -- PPC-1's step and sampler messages.
 *
 * Brilliance (ppc2-seam): rank 0 decides every step; a follower applies those decisions to its own
 * card. With the seam on (BRILLIANCE_PPC_SEAM=1) the decisions cross as bytes even inside one
 * process: a step command (StepCmd) written into the follower's command section before each
 * release, and a sampler packet written before the build gate opens. A follower decodes both and
 * applies them on its own thread, against its own memory. ppc3 places the same bytes in named
 * sections; ppc4 puts the follower in its own process.
 *
 * Fixed-width, little-endian, plain structs with static_asserted sizes. Every record carries a
 * magic, a layout version, a per-follower sequence number and an FNV-1a checksum of its payload:
 * a lost, reordered, truncated or damaged record is refused (RAD_E_STATE), never applied.
 *
 * Nothing here holds a pointer. Slots, groups, rows and offsets are numbers every rank shares
 * (rank 0's KV hands out the ids every rank uses); a follower resolves them against its own
 * stores.
 *
 * The shape follows the first Brilliance's core/split/wire.h (radiance 1.10, stage 2): the magic,
 * the header with its checksum, refusal of a wrong sequence, the per-step decisions (clears,
 * restores, saves, the arena level, the KV loan mark). It is rewritten for Radiance 2.4: three
 * release kinds plus POST (issue-ahead is carried, not refused), sections tagged so a record holds
 * only what a step uses, the in-step checkpoint stage, the card-side advance, and a sampler packet
 * whose mask and whitelist rows are cut on rank 0 for each follower's vocabulary window. */
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

struct RadMtpCoupleDraw;

namespace rad {
namespace ppc {

constexpr uint32_t kCmdMagic   = 0x444d4350u;   /* "PCMD" */
constexpr uint32_t kSampMagic  = 0x504d5350u;   /* "PSMP" */
/* 2 (ppcdraft-041): drafter passes are released with records, and a sampler packet may describe a
 * drafter's greedy build (SampHdr::greedy), which version 1 refused. */
/* 3: a coupled ADV_BLOCK carries the query draws. The sampler packet can carry
 * the leader's bound states and traversal topology for the subsequent verify. */
constexpr uint16_t kWireVersion = 3;

/* FNV-1a over `n` bytes, continuing from `h` (the audit's checksum). */
inline uint64_t fnv1a(const void* p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}

/* ------------------------------------------------------------------ the step command */

/* What a release asks a follower to do once its sections are applied. ALL, MODEL and SAMPLER are
 * the engine's three release kinds (kIssueAll / kIssueModel / kIssueSampler); POST carries the
 * work rank 0 does on every rank between a step's join and the next release (the checkpoint saves
 * and the card-side acceptance), applied by the follower on its own stream at that point. IDLE,
 * DRAIN and STOP are reserved for ppc3-ppc5. */
enum CmdKind : uint16_t {
    kCmdAll = 0, kCmdModel = 1, kCmdSampler = 2, kCmdIdle = 3, kCmdDrain = 4, kCmdStop = 5,
    kCmdPost = 6,
};
const char* cmd_kind_name(int kind);

struct CmdHdr {                 /* 64 B */
    uint32_t magic;
    uint16_t version;
    uint16_t kind;              /* CmdKind */
    uint64_t seq;               /* per follower, +1 a record, from 1 */
    int32_t  step;              /* the engine step the release names; -1 for none */
    int32_t  draft_pass;
    uint32_t flags;             /* reserved, 0 */
    uint32_t n_sections;
    uint64_t payload_bytes;     /* after this header */
    uint64_t checksum;          /* FNV-1a of the payload */
    uint8_t  rsv[16];
};
static_assert(sizeof(CmdHdr) == 64, "CmdHdr is a wire layout");

/* Every section: a tag, then `bytes` of payload, padded to 8. Sections are applied in the order
 * they were written, which is the order rank 0 did the same work on its own stream. */
enum SecTag : uint16_t {
    kSecUpload   = 1,   /* SecUpload: this follower's upload of the builder's build */
    kSecArena    = 2,   /* SecArena */
    kSecKvMarks  = 3,   /* SecKvMarks: the leader's KV loan mark (KVManager::follow) */
    kSecClears   = 4,   /* SecClear[]: fresh recurrent slots to zero */
    kSecRestores = 5,   /* SecCkpt records: prefix-hit restores */
    kSecCkptSnap = 6,   /* SecCkptSnap + int32 slots: arm or disarm the in-step stage */
    kSecAdvance  = 7,   /* SecAdvance: one card-side advance */
    kSecSaves    = 8,   /* SecCkpt records: checkpoint saves */
    kSecStageRuns = 9,  /* reserved: KV streaming (refused under the seam) */
    /* ppc4-engine: the build itself, for a follower in another process -- the leader's span
     * bytes and its batch view, which the follower's replica rebases onto its own slab (the
     * audit's SPAN and SCALARS; BatchBuilder::span_record / apply_span). Replaces UPLOAD there. */
    kSecSpan     = 10,
};
const char* sec_tag_name(int tag);

struct SecHdr {                 /* 8 B */
    uint16_t tag;
    uint16_t rsv;
    uint32_t bytes;             /* payload after this header, before padding */
};
static_assert(sizeof(SecHdr) == 8, "SecHdr is a wire layout");

/* The builder's last build, which the follower uploads to its own slab on its own stream. `build`
 * is the builder's build count, so a follower can never upload another build than the one rank 0
 * released. (In one process the bytes are taken from the builder's pinned ring by that count; ppc3
 * carries the span and its block-table ranges inline.) */
struct SecUpload {              /* 16 B */
    uint64_t build;
    uint64_t rsv;
};
static_assert(sizeof(SecUpload) == 16, "SecUpload is a wire layout");

/* The step's arena level (Engine::arena_step), applied per rank: the reclaim, the level, the
 * stager's ring and its next-prefill hint. */
struct SecArena {               /* 32 B */
    int32_t level;
    int32_t first_layer;
    int64_t rows;               /* the level's rows (arena_last_) */
    int64_t n_tok;              /* for the error line */
    uint32_t more;              /* the next step continues a prompt */
    uint32_t rsv;
};
static_assert(sizeof(SecArena) == 32, "SecArena is a wire layout");

struct SecKvMarks {             /* 8 B */
    int64_t loan;               /* the leader's KV loan, KVManager::loan */
};
static_assert(sizeof(SecKvMarks) == 8, "SecKvMarks is a wire layout");

struct SecClear {               /* 8 B */
    int32_t group;
    int32_t slot;
};
static_assert(sizeof(SecClear) == 8, "SecClear is a wire layout");

/* One checkpoint copy (a restore or a save): the host slot, the sequence's state slots (one a
 * KV group) and its window rows. Followed by int32 slots[n_slots] and int32 win[n_win]. */
struct SecCkpt {                /* 16 B */
    int32_t  ck_slot;
    uint32_t inside;            /* saves: the snapshot is in the in-step stage already */
    uint32_t n_slots;
    uint32_t n_win;
};
static_assert(sizeof(SecCkpt) == 16, "SecCkpt is a wire layout");

/* Arm the in-step checkpoint stage with the sequence's state slots, or disarm it. Followed by
 * int32 slots[n_slots]. */
struct SecCkptSnap {            /* 8 B */
    uint32_t armed;
    uint32_t n_slots;
};
static_assert(sizeof(SecCkptSnap) == 8, "SecCkptSnap is a wire layout");

/* One card-side advance (sched/advance.h) against the builder's build `build`. */
struct SecAdvance {             /* 24 B */
    int32_t  mode;              /* ADV_* */
    int32_t  round;
    int32_t  rows;              /* < 0: every row of the build */
    uint32_t from_proposal;
    uint64_t build;
};
static_assert(sizeof(SecAdvance) == 24, "SecAdvance is a wire layout");

/* A checkpoint copy as the writer takes it and the reader returns it. */
struct Ckpt {
    int32_t ck_slot = -1;
    bool    inside = false;
    std::vector<int32_t> slots, win;
};

/* A step command under construction on rank 0: sections appended in the order the work happened,
 * then written into a follower's section by `encode`. */
class CmdWriter {
public:
    void reset();
    bool empty() const { return n_sections_ == 0; }
    int  sections() const { return n_sections_; }
    void upload(uint64_t build);
    void arena(const SecArena& a);
    void kv_marks(int64_t loan);
    void clears(const SecClear* c, size_t n);
    void restore(const Ckpt& c) { ckpt(kSecRestores, c); }
    void save(const Ckpt& c) { ckpt(kSecSaves, c); }
    void ckpt_snap(bool armed, const int32_t* slots, size_t n);
    void advance(const SecAdvance& a);
    /* Same ADVANCE section with exactly a.rows query draws after SecAdvance. */
    bool coupled_advance(const SecAdvance& a, const RadMtpCoupleDraw* draws);
    /* A section of raw bytes the caller laid out (SPAN). */
    void raw(uint16_t tag, const void* p, size_t n) { section(tag, p, n); }
    /* The record: header + sections. Returns the bytes written, or a negative status when `cap`
     * cannot hold it (RAD_E_FULL). */
    int64_t encode(uint8_t* dst, int64_t cap, uint16_t kind, uint64_t seq, int32_t step,
                   int32_t draft_pass) const;
    int64_t bytes() const { return (int64_t)sizeof(CmdHdr) + (int64_t)body_.size(); }

private:
    void section(uint16_t tag, const void* a, size_t na, const void* b = nullptr, size_t nb = 0,
                 const void* c = nullptr, size_t nc = 0);
    void ckpt(uint16_t tag, const Ckpt& c);
    std::vector<uint8_t> body_;
    int n_sections_ = 0;
};

/* A decoded record: the header and its sections, pointing into the record's bytes. */
struct CmdSection {
    uint16_t tag = 0;
    const uint8_t* data = nullptr;
    uint32_t bytes = 0;
};
struct CmdView {
    CmdHdr hdr{};
    std::vector<CmdSection> sec;
};

/* Validate and split a record. RAD_E_STATE on a wrong magic or version, a sequence other than
 * `want_seq` (when non-zero), a checksum mismatch or a section running past the payload; `why`
 * names it. */
int decode_cmd(const uint8_t* src, int64_t cap, uint64_t want_seq, CmdView* out,
               const char** why = nullptr);

/* Section payload readers; false on a malformed payload. */
/* Require exactly the draw count expected from the replicated batch (zero for
 * ordinary advances). Returned bytes are valid only until the ring is released. */
bool read_advance(const CmdSection& s, int64_t draws, SecAdvance* out, const uint8_t** data);
bool read_clears(const CmdSection& s, std::vector<SecClear>* out);
bool read_ckpts(const CmdSection& s, std::vector<Ckpt>* out);
bool read_ckpt_snap(const CmdSection& s, bool* armed, std::vector<int32_t>* slots);
template <class T> bool read_pod(const CmdSection& s, T* out) {
    if (s.bytes != sizeof(T)) return false;
    std::memcpy(out, s.data, sizeof(T));
    return true;
}

/* ------------------------------------------------------------------ the sampler packet */

/* Header of a sampler packet (audit 5.3). The payload follows, in this order, each present only
 * where the flags say: params [n_seq] RadSampleParams; late [n_seq] (any_late); history
 * [n_seq, max_hist] int32 (any_hist); DRY marks [n_seq, max_hist] u8 (any_brk); n-gram pairs
 * [n_seq, 2] int32 (any_ngram); whitelist [n_seq, mask_words] u32 (any_wl); then, for each row
 * with RAD_SP_MASK, its mask [mask_words] u32. Mask and whitelist rows are this follower's own
 * window, cut on rank 0. If traversal is set, append RadMtpCoupleState[n_seq]
 * and int32[n_seq, 2] (parent row, draft token), including unbound and bonus rows.
 *
 * `greedy` (version 2): rank 0 staged a drafter pass's greedy build (Sampler::build_greedy) of
 * n_seq rows. The packet is the header alone; the follower makes the same build itself, into its
 * own greedy stage, so it never writes the stage the step's sampler may still be uploading. */
struct SampHdr {                /* 64 B */
    uint32_t magic;
    uint16_t version;
    int16_t  status;            /* < 0: rank 0's staging failed; the follower skips the sampler */
    uint64_t seq;
    int32_t  step;
    int32_t  n_seq;
    int64_t  max_hist;
    int64_t  mask_words;        /* the follower's window */
    uint8_t  any_late, any_hist, any_brk, any_ngram, any_wl, logprobs, greedy, traversal;
    uint32_t n_masked;          /* rows with RAD_SP_MASK */
    uint32_t payload_bytes;
    uint64_t checksum;
};
static_assert(sizeof(SampHdr) == 64, "SampHdr is a wire layout");

/* Validate a sampler packet's header and checksum. RAD_E_STATE on a wrong magic, version or
 * sequence (when `want_seq` is non-zero), a payload past `cap`, or a checksum mismatch. */
int check_samp(const uint8_t* src, int64_t cap, uint64_t want_seq, SampHdr* out,
               const char** why = nullptr);

}  /* namespace ppc */
}  /* namespace rad */
