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
#include <string>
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
/* 5: the draws are a section of their own (DRAWS), for a head that drafts in rounds as for one that
 * drafts a block; a tree's accepted path is moved from a record (COMPACT); the packet's bound
 * states cross for every coupled verify (SampHdr::coupled). */
/* 7: the prefix cache's host tier and a saved cache (TIER_COPY, TIER_RESTORE, TIER_WAIT, PREFIX_FILE),
 * and what a streamed pass copies (STAGE_RUNS). */
/* 8: KV_MARKS carries the loan's offer to the expert slab, ARENA the level the arena lends at, and
 * an IDLE record lets a follower fill its lent slots until the next one. */
/* 9: rows the leader prepared cross through the rows section (rows.h): ROWS names the pieces, KEEP asks
 * a follower to hold logits rows the leader will read, ENCODER runs a media pass, and LORA loads an
 * adapter. */
/* 10: a generator's pass crosses whole (GENPASS), after the bytes its driver staged (ROWS). */
/* 11: the PINS agreement (job.h, RankPlan) also carries Available RAM before the ranks started and what
 * each process holds pinned. */
/* 12: a video pass's GENPASS carries its continuation state behind its batch (rad_core.h, VideoGenPass),
 * and an image pass the sigma two steps back (Radiance 2.13.0). */
constexpr uint16_t kWireVersion = 12;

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
 * and the card-side acceptance), applied by the follower on its own stream at that point. IDLE runs
 * nothing: the engine has no step, and until the next record the follower fills the slots the
 * cache lends it. DRAIN is reserved. */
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
    kSecStageRuns = 9,  /* SecStageRun[n]: KV streaming, what a staged pass copies from the mirror */
    /* ppc4-engine: the build itself, for a follower in another process -- the leader's span
     * bytes and its batch view, which the follower's replica rebases onto its own slab (the
     * audit's SPAN and SCALARS; BatchBuilder::span_record / apply_span). Replaces UPLOAD there. */
    kSecSpan     = 10,
    kSecDraws    = 15,  /* SecDraws + RadMtpCoupleDraw[n]: a step's coupled draft draws */
    kSecCompact  = 16,  /* SecCompact: a tree drafter's accepted paths into place */
    /* The prefix cache's host tier: rank 0 plans, every rank moves its own shard of the same blocks
     * to or from the same slots of an arena of its own. The answers are status words (ctl.h). */
    kSecTierCopy    = 17,   /* SecTier + rows: VRAM to host */
    kSecTierRestore = 18,   /* SecTier + rows: host to VRAM, in chain order */
    kSecTierWait    = 19,   /* SecTierWait */
    kSecPrefixFile  = 20,   /* SecPrefixFile + int32 slots: this rank's share of a saved cache */
    kSecRows     = 21,  /* SecRows: a piece of the rows section, copied into one of this rank's buffers */
    kSecKeep     = 22,  /* SecKeep + SecRange[n]: logits rows of the step to hold for the leader */
    kSecEncoder  = 23,  /* SecEncoder: an encoder pass over the media rows sent before it */
    kSecLora     = 24,  /* SecLora + the adapter's directory: pack this rank's share into a slot */
    kSecGenPass  = 25,  /* SecGenPass and what it lists: a generator's staged pass (gen/replica.h) */
    kSecTags     = 26,  /* one past the highest tag */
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
    int32_t lend;               /* the level whose spare the slab may fill (Engine::arena_tick) */
};
static_assert(sizeof(SecArena) == 32, "SecArena is a wire layout");

struct SecKvMarks {             /* 24 B */
    int64_t loan;               /* the leader's KV loan, KVManager::loan */
    int64_t offer;              /* what the expert slab may fill of it (ppc/loan.h) */
    uint64_t offer_seq;         /* its number; applied once, and never an older one. 0: none */
};
static_assert(sizeof(SecKvMarks) == 24, "SecKvMarks is a wire layout");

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

/* The coupled draws of step `step`'s drafting rows (--draft-coupling), before any draft pass reads
 * them. `n` counts drafting rows, which is not a pass's row count: a serial head's first pass also
 * carries history rows. Followed by RadMtpCoupleDraw[n]. */
struct SecDraws {               /* 8 B */
    int32_t step;
    int32_t n;
};
static_assert(sizeof(SecDraws) == 8, "SecDraws is a wire layout");

/* A tree drafter's accepted paths (Engine::tree_compact) against the builder's build `build`: the
 * follower moves them in its own card's pools, from its own step slots. */
struct SecCompact {             /* 16 B */
    int32_t  rows;              /* < 0: every row of the build */
    uint32_t rsv;
    uint64_t build;
};
static_assert(sizeof(SecCompact) == 16, "SecCompact is a wire layout");

/* One batch of host-tier jobs, each a row of int32: the host slot, then a block id for each block
 * of an entry. A batch longer than a section's share of the ring goes over several, `more` set on
 * all but the last; the follower starts it when it has the whole of it. */
struct SecTier {                /* 24 B */
    uint64_t batch;             /* counted apart for copies and restores, from 1 */
    uint32_t n_jobs;            /* in this section */
    uint32_t n_blocks;          /* ids a job */
    uint32_t more;
    uint32_t async;             /* a restore the compute stream does not wait for */
};
static_assert(sizeof(SecTier) == 24, "SecTier is a wire layout");
constexpr size_t kTierSectionBytes = 256 << 10;

enum TierWait : uint32_t {
    kTierPoll = 0,              /* look whether what is out has landed */
    kTierLandCopy = 1,          /* wait for the copy that is out */
    kTierDrain = 2,             /* wait for the whole transfer stream, then answer `number` */
};
struct SecTierWait {            /* 16 B */
    uint64_t number;
    uint32_t what;
    uint32_t rsv;
};
static_assert(sizeof(SecTierWait) == 16, "SecTierWait is a wire layout");

/* --prefix-cache-save: write or read this rank's own file, one shard a slot in the order of rank 0's
 * records (PrefixCache::SlotList). A long list goes over several sections, as a tier batch does. The
 * answer is a status word (ctl.h, prefix_file); the file is written beside the steps. */
struct SecPrefixFile {          /* 32 B, then int32 slots[n] */
    uint64_t number;            /* counted from 1 */
    uint64_t set;               /* marks the save the shares belong to */
    uint32_t load;              /* 1 reads the file into the slots, 0 writes it */
    uint32_t n;                 /* slots in this section */
    uint32_t ents;              /* of the whole list, the host-tier slots; snapshot slots follow */
    uint32_t more;
};
static_assert(sizeof(SecPrefixFile) == 32, "SecPrefixFile is a wire layout");

/* One range of a streamed group's blocks (kvstream/stage.h, "Volume"), in blocks: each rank's are as
 * wide as its share. The section lists every range of the step; a group without one copies nothing. */
struct SecStageRun {            /* 24 B */
    int32_t group;
    int32_t rsv;
    int64_t first, n;
};
static_assert(sizeof(SecStageRun) == 24, "SecStageRun is a wire layout");

/* One piece of the rows section for the buffer `to` of the follower that reads it. What the bytes are
 * is the leader's affair: every target is host memory both ranks laid out alike, and the sections
 * after the last piece say what is done with them. */
enum RowsTo : uint32_t {
    kRowsNone = 0,
    /* The batch builder's media staging (BatchBuilder::media_dst). */
    kRowsMmPlanes = 1,          /* the encoder rows a step scatters: the auxiliary planes */
    kRowsEncPixels = 2,         /* an encoder pass's input, whole */
    kRowsEncCoords = 3,
    kRowsEncBounds = 4,
    kRowsEncSegH = 5,
    kRowsEncSegW = 6,
    kRowsCvecSlot = 7,          /* a control-vector slot's rows (arg: the slot); written to the card with
                                 * the last piece, once the steps before it are done */
    kRowsThinkExit = 8,         /* the logit boosts of the record's step (Engine::ThinkExitRow) */
    kRowsGenStage = 9,          /* a generator pass's staging (gen::Replica::host) */
};
struct SecRows {                /* 40 B */
    uint32_t to;                /* RowsTo */
    uint32_t arg;               /* which one, where a target is several */
    int64_t  at;                /* the first byte in the target */
    int64_t  bytes;
    uint64_t off;               /* the piece in the rows section (Rows::put) */
    uint64_t sum;               /* rows_sum of the piece */
};
static_assert(sizeof(SecRows) == 40, "SecRows is a wire layout");

/* The logits rows of step `step` that the leader reads on every card: the follower copies its columns
 * of them before its sampler runs, which may rewrite a row, and hands them over when asked
 * (kRpcKept). Followed by SecRange[n]; the rows are kept in that order. */
struct SecKeep {                /* 8 B */
    int32_t step;
    int32_t n;
};
struct SecRange {               /* 8 B */
    int32_t first;
    int32_t count;
};
static_assert(sizeof(SecKeep) == 8 && sizeof(SecRange) == 8, "SecKeep is a wire layout");

/* An encoder pass: a picture's, clip's or recording's tower. Its input came in the ROWS sections
 * before it (kRowsEnc*), so the pass is as large as the program declares and no record is. */
struct SecEncoder {             /* 32 B */
    int32_t step;
    int32_t enc;                /* RadBatch::enc */
    int64_t n_patch, n_seg;
    int32_t max_seg;
    int32_t rsv;
};
static_assert(sizeof(SecEncoder) == 32, "SecEncoder is a wire layout");

/* A LoRA adapter for slot `slot`, loaded while the job serves. What lands in a card's pools follows from
 * that rank's own weights, so the leader sends no factors: each follower reads the directory (its path
 * follows, UTF-8) and packs its share, away from its step loop, and answers in its reply cell
 * (rows.h). No request names the adapter before every rank has answered. */
struct SecLora {                /* 24 B */
    uint64_t id;                /* what the answer names */
    uint64_t digest;            /* the adapter the leader read (Engine::lora_digest) */
    int32_t  slot;
    int32_t  dir_bytes;
};
static_assert(sizeof(SecLora) == 24, "SecLora is a wire layout");

/* A generator's staged pass (gen::pass_record writes the section, gen::Replica reads it). Followed,
 * each padded to 8 bytes, by SecGenRange[n_used] (the parts of the staging to upload, which the ROWS
 * sections before it filled), the RadBatch, the generator's own batch, RadKVGroupBatch[n_kv] and the
 * host arrays. A pointer in them is a place: the area in its top byte, the offset below. */
struct SecGenPass {             /* 56 B */
    int32_t step;
    int32_t lora_slot;          /* the runtime LoRA slot of every row, -1 for none */
    int32_t own;                /* which generator batch */
    int32_t n_kv;
    int64_t slab_bytes;         /* the leader's staging, which every rank's equals */
    int64_t array_bytes;
    int32_t n_used;
    int32_t batch_bytes, own_bytes, kv_bytes;   /* the structs' sizes in the leader's build */
    int64_t rsv;
};
struct SecGenRange {            /* 16 B */
    int64_t off;
    int64_t bytes;
};
static_assert(sizeof(SecGenPass) == 56 && sizeof(SecGenRange) == 16, "SecGenPass is a wire layout");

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
    void kv_marks(const SecKvMarks& m);
    void clears(const SecClear* c, size_t n);
    void restore(const Ckpt& c) { ckpt(kSecRestores, c); }
    void save(const Ckpt& c) { ckpt(kSecSaves, c); }
    void ckpt_snap(bool armed, const int32_t* slots, size_t n);
    void advance(const SecAdvance& a);
    void tier(uint16_t tag, const SecTier& t, const int32_t* rows) {
        section(tag, &t, sizeof t, rows, (size_t)t.n_jobs * (1 + (size_t)t.n_blocks) * 4);
    }
    void prefix_file(const SecPrefixFile& f, const int32_t* slots) {
        section(kSecPrefixFile, &f, sizeof f, slots, (size_t)f.n * 4);
    }
    /* False, and nothing written, without at least one draw. */
    bool draws(int32_t step, const RadMtpCoupleDraw* d, int n);
    void compact(const SecCompact& c) { section(kSecCompact, &c, sizeof c); }
    void rows(const SecRows& r) { section(kSecRows, &r, sizeof r); }
    void keep(int32_t step, const std::vector<SecRange>& r) {
        const SecKeep h{ step, (int32_t)r.size() };
        section(kSecKeep, &h, sizeof h, r.data(), r.size() * sizeof(SecRange));
    }
    void encoder(const SecEncoder& e) { section(kSecEncoder, &e, sizeof e); }
    void lora(uint64_t id, uint64_t digest, int32_t slot, const std::string& dir) {
        const SecLora h{ id, digest, slot, (int32_t)dir.size() };
        section(kSecLora, &h, sizeof h, dir.data(), dir.size());
    }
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
/* At least one draw, and exactly as many as the section says. The draws' bytes are valid only until
 * the ring is released. */
bool read_draws(const CmdSection& s, SecDraws* out, const uint8_t** data);
/* At least one range, each of at least one row. */
bool read_keep(const CmdSection& s, int32_t* step, std::vector<SecRange>* out);
/* A slot from 0 and a directory. */
bool read_lora(const CmdSection& s, SecLora* out, std::string* dir);
bool read_clears(const CmdSection& s, std::vector<SecClear>* out);
bool read_ckpts(const CmdSection& s, std::vector<Ckpt>* out);
bool read_stage_runs(const CmdSection& s, std::vector<SecStageRun>* out);
bool read_ckpt_snap(const CmdSection& s, bool* armed, std::vector<int32_t>* slots);
/* The rows follow the header in `rows`: n_jobs of 1 + n_blocks. */
bool read_tier(const CmdSection& s, SecTier* out, std::vector<int32_t>* rows);
/* Appends the section's slots. */
bool read_prefix_file(const CmdSection& s, SecPrefixFile* out, std::vector<int32_t>* slots);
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
 * window, cut on rank 0. With kCoupledStates in `coupled`, append RadMtpCoupleState[n_seq], and
 * with kCoupledTree int32[n_seq, 2] (parent row, draft token), including unbound and bonus rows.
 *
 * `greedy` (version 2): rank 0 staged a drafter pass's greedy build (Sampler::build_greedy) of
 * n_seq rows. The packet is the header alone; the follower makes the same build itself, into its
 * own greedy stage, so it never writes the stage the step's sampler may still be uploading. */
enum CoupledPlanes : uint8_t {
    kCoupledStates = 1,         /* the bound states every coupled verify reads */
    kCoupledTree   = 2,         /* and the topology the traversal verify walks */
};
struct SampHdr {                /* 64 B */
    uint32_t magic;
    uint16_t version;
    int16_t  status;            /* < 0: rank 0's staging failed; the follower skips the sampler */
    uint64_t seq;
    int32_t  step;
    int32_t  n_seq;
    int64_t  max_hist;
    int64_t  mask_words;        /* the follower's window */
    uint8_t  any_late, any_hist, any_brk, any_ngram, any_wl, logprobs, greedy, coupled;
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
