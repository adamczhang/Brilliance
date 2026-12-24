/* wire.cpp -- PPC-1's step and sampler messages; see wire.h. */
#include "wire.h"

#include "rad_types.h"
#include "rad_spechub.h"

namespace rad {
namespace ppc {

namespace {
constexpr size_t pad8(size_t n) { return (n + 7) & ~(size_t)7; }
void set_why(const char** why, const char* w) { if (why) *why = w; }
}  /* namespace */

const char* cmd_kind_name(int kind) {
    switch (kind) {
    case kCmdAll:     return "ALL";
    case kCmdModel:   return "MODEL";
    case kCmdSampler: return "SAMPLER";
    case kCmdIdle:    return "IDLE";
    case kCmdDrain:   return "DRAIN";
    case kCmdStop:    return "STOP";
    case kCmdPost:    return "POST";
    default:          return "?";
    }
}

const char* sec_tag_name(int tag) {
    switch (tag) {
    case kSecUpload:    return "UPLOAD";
    case kSecArena:     return "ARENA";
    case kSecKvMarks:   return "KV_MARKS";
    case kSecClears:    return "CLEARS";
    case kSecRestores:  return "RESTORES";
    case kSecCkptSnap:  return "CKPT_SNAP";
    case kSecAdvance:   return "ADVANCE";
    case kSecSaves:     return "SAVES";
    case kSecStageRuns: return "STAGE_RUNS";
    case kSecSpan:      return "SPAN";
    case kSecDraws:     return "DRAWS";
    case kSecCompact:   return "COMPACT";
    case kSecTierCopy:    return "TIER_COPY";
    case kSecTierRestore: return "TIER_RESTORE";
    case kSecTierWait:    return "TIER_WAIT";
    case kSecPrefixFile:  return "PREFIX_FILE";
    case kSecRows:      return "ROWS";
    case kSecKeep:      return "KEEP";
    case kSecEncoder:   return "ENCODER";
    case kSecLora:      return "LORA";
    case kSecGenPass:   return "GENPASS";
    default:            return "?";
    }
}

/* ------------------------------------------------------------------ CmdWriter */

void CmdWriter::reset() {
    body_.clear();
    n_sections_ = 0;
}

void CmdWriter::section(uint16_t tag, const void* a, size_t na, const void* b, size_t nb,
                        const void* c, size_t nc) {
    SecHdr h{};
    h.tag = tag;
    h.bytes = (uint32_t)(na + nb + nc);
    const size_t at = body_.size();
    body_.resize(at + sizeof h + pad8(h.bytes), 0);
    uint8_t* p = body_.data() + at;
    std::memcpy(p, &h, sizeof h);
    p += sizeof h;
    if (na) { std::memcpy(p, a, na); p += na; }
    if (nb) { std::memcpy(p, b, nb); p += nb; }
    if (nc) { std::memcpy(p, c, nc); }
    ++n_sections_;
}

void CmdWriter::upload(uint64_t build) {
    SecUpload u{};
    u.build = build;
    section(kSecUpload, &u, sizeof u);
}

void CmdWriter::arena(const SecArena& a) { section(kSecArena, &a, sizeof a); }

void CmdWriter::kv_marks(const SecKvMarks& m) { section(kSecKvMarks, &m, sizeof m); }

void CmdWriter::clears(const SecClear* c, size_t n) {
    if (n) section(kSecClears, c, n * sizeof(SecClear));
}

void CmdWriter::ckpt(uint16_t tag, const Ckpt& c) {
    SecCkpt h{};
    h.ck_slot = c.ck_slot;
    h.inside  = c.inside ? 1u : 0u;
    h.n_slots = (uint32_t)c.slots.size();
    h.n_win   = (uint32_t)c.win.size();
    section(tag, &h, sizeof h, c.slots.data(), c.slots.size() * 4, c.win.data(), c.win.size() * 4);
}

void CmdWriter::ckpt_snap(bool armed, const int32_t* slots, size_t n) {
    SecCkptSnap h{};
    h.armed = armed ? 1u : 0u;
    h.n_slots = (uint32_t)n;   /* sent armed or not: Ctx::set_ckpt_snap keeps them either way */
    section(kSecCkptSnap, &h, sizeof h, slots, n * 4);
}

void CmdWriter::advance(const SecAdvance& a) { section(kSecAdvance, &a, sizeof a); }

int64_t CmdWriter::encode(uint8_t* dst, int64_t cap, uint16_t kind, uint64_t seq, int32_t step,
                          int32_t draft_pass) const {
    const int64_t need = bytes();
    if (!dst || need > cap) return RAD_E_FULL;
    CmdHdr h{};
    h.magic = kCmdMagic;
    h.version = kWireVersion;
    h.kind = kind;
    h.seq = seq;
    h.step = step;
    h.draft_pass = draft_pass;
    h.n_sections = (uint32_t)n_sections_;
    h.payload_bytes = body_.size();
    h.checksum = fnv1a(body_.data(), body_.size());
    std::memcpy(dst, &h, sizeof h);
    if (!body_.empty()) std::memcpy(dst + sizeof h, body_.data(), body_.size());
    return need;
}

bool CmdWriter::draws(int32_t step, const RadMtpCoupleDraw* d, int n) {
    SecDraws h{ step, n };
    if (!d || n <= 0 || (size_t)n > (UINT32_MAX - sizeof h) / sizeof(*d)) return false;
    section(kSecDraws, &h, sizeof h, d, (size_t)n * sizeof(*d));
    return true;
}

/* ------------------------------------------------------------------ decoding */

int decode_cmd(const uint8_t* src, int64_t cap, uint64_t want_seq, CmdView* out,
               const char** why) {
    if (!src || !out || cap < (int64_t)sizeof(CmdHdr)) { set_why(why, "short record"); return RAD_E_STATE; }
    CmdHdr h;
    std::memcpy(&h, src, sizeof h);
    if (h.magic != kCmdMagic)       { set_why(why, "bad magic");      return RAD_E_STATE; }
    if (h.version != kWireVersion)  { set_why(why, "wrong version");  return RAD_E_STATE; }
    if (want_seq && h.seq != want_seq) { set_why(why, "out of sequence"); return RAD_E_STATE; }
    if (h.kind > kCmdPost)          { set_why(why, "unknown kind");   return RAD_E_STATE; }
    if (h.payload_bytes > (uint64_t)(cap - (int64_t)sizeof h)) {
        set_why(why, "payload past the section");
        return RAD_E_STATE;
    }
    const uint8_t* p = src + sizeof h;
    if (fnv1a(p, (size_t)h.payload_bytes) != h.checksum) { set_why(why, "checksum mismatch"); return RAD_E_STATE; }
    out->hdr = h;
    out->sec.clear();
    size_t at = 0;
    for (uint32_t i = 0; i < h.n_sections; ++i) {
        if (at + sizeof(SecHdr) > h.payload_bytes) { set_why(why, "section header past the payload"); return RAD_E_STATE; }
        SecHdr sh;
        std::memcpy(&sh, p + at, sizeof sh);
        at += sizeof sh;
        if (at + pad8(sh.bytes) > h.payload_bytes) { set_why(why, "section past the payload"); return RAD_E_STATE; }
        CmdSection s;
        s.tag = sh.tag;
        s.data = p + at;
        s.bytes = sh.bytes;
        out->sec.push_back(s);
        at += pad8(sh.bytes);
    }
    if (at != h.payload_bytes) { set_why(why, "bytes after the last section"); return RAD_E_STATE; }
    return RAD_OK;
}

bool read_draws(const CmdSection& s, SecDraws* out, const uint8_t** data) {
    if (s.tag != kSecDraws || !s.data || !out || !data || s.bytes < sizeof(*out)) return false;
    std::memcpy(out, s.data, sizeof(*out));
    if (out->n <= 0 || s.bytes != sizeof(*out) + (uint64_t)out->n * sizeof(RadMtpCoupleDraw))
        return false;
    *data = s.data + sizeof(*out);
    return true;
}

bool read_keep(const CmdSection& s, int32_t* step, std::vector<SecRange>* out) {
    SecKeep h{};
    if (s.tag != kSecKeep || s.bytes < sizeof h) return false;
    std::memcpy(&h, s.data, sizeof h);
    if (h.n <= 0 || s.bytes != sizeof h + (uint64_t)h.n * sizeof(SecRange)) return false;
    out->resize((size_t)h.n);
    std::memcpy(out->data(), s.data + sizeof h, (size_t)h.n * sizeof(SecRange));
    for (const SecRange& r : *out)
        if (r.first < 0 || r.count <= 0 || r.first > INT32_MAX - r.count) return false;
    *step = h.step;
    return true;
}

bool read_lora(const CmdSection& s, SecLora* out, std::string* dir) {
    if (s.tag != kSecLora || s.bytes < sizeof *out) return false;
    std::memcpy(out, s.data, sizeof *out);
    if (out->slot < 0 || out->dir_bytes <= 0 || s.bytes != sizeof *out + (uint64_t)out->dir_bytes)
        return false;
    dir->assign(reinterpret_cast<const char*>(s.data) + sizeof *out, (size_t)out->dir_bytes);
    return true;
}

bool read_clears(const CmdSection& s, std::vector<SecClear>* out) {
    if (s.tag != kSecClears || s.bytes % sizeof(SecClear)) return false;
    out->resize(s.bytes / sizeof(SecClear));
    if (s.bytes) std::memcpy(out->data(), s.data, s.bytes);
    return true;
}

bool read_ckpts(const CmdSection& s, std::vector<Ckpt>* out) {
    if (s.tag != kSecRestores && s.tag != kSecSaves) return false;
    if (s.bytes < sizeof(SecCkpt)) return false;
    SecCkpt h;
    std::memcpy(&h, s.data, sizeof h);
    if (s.bytes != sizeof h + 4ull * ((uint64_t)h.n_slots + h.n_win)) return false;
    Ckpt c;
    c.ck_slot = h.ck_slot;
    c.inside = h.inside != 0;
    c.slots.resize(h.n_slots);
    c.win.resize(h.n_win);
    const uint8_t* p = s.data + sizeof h;
    if (h.n_slots) std::memcpy(c.slots.data(), p, 4ull * h.n_slots);
    if (h.n_win) std::memcpy(c.win.data(), p + 4ull * h.n_slots, 4ull * h.n_win);
    out->push_back(std::move(c));
    return true;
}

bool read_ckpt_snap(const CmdSection& s, bool* armed, std::vector<int32_t>* slots) {
    if (s.tag != kSecCkptSnap || s.bytes < sizeof(SecCkptSnap)) return false;
    SecCkptSnap h;
    std::memcpy(&h, s.data, sizeof h);
    if (s.bytes != sizeof h + 4ull * h.n_slots) return false;
    *armed = h.armed != 0;
    slots->resize(h.n_slots);
    if (h.n_slots) std::memcpy(slots->data(), s.data + sizeof h, 4ull * h.n_slots);
    return true;
}

bool read_stage_runs(const CmdSection& s, std::vector<SecStageRun>* out) {
    if (s.tag != kSecStageRuns || s.bytes % sizeof(SecStageRun)) return false;
    out->resize(s.bytes / sizeof(SecStageRun));
    if (s.bytes) std::memcpy(out->data(), s.data, s.bytes);
    for (const SecStageRun& r : *out)
        if (r.group < 0 || r.first < 0 || r.n <= 0) return false;
    return true;
}

bool read_tier(const CmdSection& s, SecTier* out, std::vector<int32_t>* rows) {
    if ((s.tag != kSecTierCopy && s.tag != kSecTierRestore) || s.bytes < sizeof(SecTier)) return false;
    std::memcpy(out, s.data, sizeof *out);
    const uint64_t n = (uint64_t)out->n_jobs * (1 + (uint64_t)out->n_blocks);
    if (out->n_blocks > s.bytes || s.bytes != sizeof *out + 4 * n) return false;
    rows->resize((size_t)n);
    if (n) std::memcpy(rows->data(), s.data + sizeof *out, (size_t)n * 4);
    return true;
}

bool read_prefix_file(const CmdSection& s, SecPrefixFile* out, std::vector<int32_t>* slots) {
    if (s.tag != kSecPrefixFile || s.bytes < sizeof(SecPrefixFile)) return false;
    std::memcpy(out, s.data, sizeof *out);
    if (s.bytes != sizeof *out + 4 * (uint64_t)out->n || out->load > 1) return false;
    const size_t at = slots->size();
    slots->resize(at + out->n);
    if (out->n) std::memcpy(slots->data() + at, s.data + sizeof *out, (size_t)out->n * 4);
    return out->more || slots->size() >= out->ents;
}

int check_samp(const uint8_t* src, int64_t cap, uint64_t want_seq, SampHdr* out,
               const char** why) {
    if (!src || !out || cap < (int64_t)sizeof(SampHdr)) { set_why(why, "short packet"); return RAD_E_STATE; }
    SampHdr h;
    std::memcpy(&h, src, sizeof h);
    if (h.magic != kSampMagic)      { set_why(why, "bad magic");      return RAD_E_STATE; }
    if (h.version != kWireVersion)  { set_why(why, "wrong version");  return RAD_E_STATE; }
    if (want_seq && h.seq != want_seq) { set_why(why, "out of sequence"); return RAD_E_STATE; }
    if (h.coupled > (kCoupledStates | kCoupledTree) || h.coupled == kCoupledTree ||
        (h.coupled && (h.greedy || h.status || h.n_seq <= 0))) {
        set_why(why, "invalid coupled packet"); return RAD_E_STATE;
    }
    if ((int64_t)h.payload_bytes > cap - (int64_t)sizeof h) { set_why(why, "payload past the section"); return RAD_E_STATE; }
    if (fnv1a(src + sizeof h, h.payload_bytes) != h.checksum) { set_why(why, "checksum mismatch"); return RAD_E_STATE; }
    *out = h;
    return RAD_OK;
}

}  /* namespace ppc */
}  /* namespace rad */
