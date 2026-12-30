/* expert_history.cpp -- versioned, bounded expert-history cache. See expert_history.h.
 *
 * File format (little-endian, no model text or path; offsets derived from constants below):
 *   magic[8]        "BRLEHST1"
 *   version  u32    1
 *   layers   u32
 *   experts  u32
 *   reserved u32    0
 *   key[32]         lowercase hex of the 128-bit identity+dimension hash
 *   checksum u64    FNV-1a over header fields [version, checksum) and payload [header, EOF)
 *   counts[layers * experts] u32, row-major [trunk layer][global expert id]
 *
 * A layer's counts sum to at most kLayerMassCap. Each qualifying session halves the stored counts
 * (floor) and adds that session's decode counts, capped per layer proportionally while keeping
 * nonzero counts >= 1 so no single huge session sticks forever. A sibling .lock file gives a
 * nonblocking exclusive update lock held by RAII; writes replace the file atomically with 0600. */
#include "expert_history.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

#if defined(_WIN32)
#include "os/os.h"
#else
#include <sys/file.h>
#include <sys/stat.h>
#endif

namespace rad {
namespace {

constexpr char kMagic[8] = { 'B', 'R', 'L', 'E', 'H', 'S', 'T', '1' };
constexpr uint32_t kVersion = 1;
constexpr size_t kKeyBytes = 32;
constexpr size_t kOffVersion = sizeof(kMagic);
constexpr size_t kOffLayers = kOffVersion + 4;
constexpr size_t kOffExperts = kOffLayers + 4;
constexpr size_t kOffReserved = kOffExperts + 4;
constexpr size_t kOffKey = kOffReserved + 4;
constexpr size_t kOffChecksum = kOffKey + kKeyBytes;
constexpr size_t kHeaderBytes = kOffChecksum + 8;
constexpr int32_t kMaxLayers = 4096;
constexpr int32_t kMaxExperts = 1 << 20;
constexpr int64_t kMaxCells = 1LL << 21;              /* 2M counts -> <= 8 MiB file */
constexpr size_t kMaxFileBytes = kHeaderBytes + (size_t)kMaxCells * 4;
constexpr uint32_t kLayerMassCap = 1u << 24;          /* 16M decodes per layer */
constexpr uint64_t kMinDecodeTokens = 32;
constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;
constexpr char kHex[] = "0123456789abcdef";

uint64_t fnv1a(uint64_t h, const void* p, size_t n) {
    const auto* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * kFnvPrime;
    return h;
}

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

void put_u32(std::string& s, uint32_t v) {
    for (int i = 0; i < 4; ++i) s.push_back((char)((v >> (i * 8)) & 0xff));
}
void put_u64(std::string& s, uint64_t v) {
    for (int i = 0; i < 8; ++i) s.push_back((char)((v >> (i * 8)) & 0xff));
}
uint32_t get_u32(const std::string& s, size_t off) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= (uint32_t)(uint8_t)s[off + i] << (i * 8);
    return v;
}
uint64_t get_u64(const std::string& s, size_t off) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t)(uint8_t)s[off + i] << (i * 8);
    return v;
}

std::string hash_identity(const std::string& identity, int32_t layers, int32_t experts) {
    static const char kTag[] = "brl-expert-history/1";
    uint64_t a = kFnvOffset;
    uint64_t b = kFnvOffset ^ 0x9e3779b97f4a7c15ULL;
    auto feed = [&](const void* p, size_t n) {
        const auto* bytes = (const uint8_t*)p;
        for (size_t i = 0; i < n; ++i) {
            a = (a ^ bytes[i]) * kFnvPrime;
            b = ((b ^ (uint64_t(bytes[i]) + i)) * 0x100000001b3ULL);
            b = (b << 7) | (b >> 57);
        }
    };
    feed(kTag, sizeof(kTag) - 1);
    feed(identity.data(), identity.size());
    uint64_t dim = ((uint64_t)(uint32_t)layers << 32) | (uint32_t)experts;
    feed(&dim, sizeof(dim));
    a = splitmix64(a ^ splitmix64(b));
    b = splitmix64(b + a + 0x9e3779b97f4a7c15ULL);

    std::string raw;
    put_u64(raw, a);
    put_u64(raw, b);
    std::string hex;
    hex.reserve(kKeyBytes);
    for (unsigned char c : raw) {
        hex.push_back(kHex[c >> 4]);
        hex.push_back(kHex[c & 15]);
    }
    return hex;
}

bool is_absolute(const std::string& s) {
    if (s.empty()) return false;
#if defined(_WIN32)
    if (s.size() >= 3 && ((s[0] >= 'A' && s[0] <= 'Z') || (s[0] >= 'a' && s[0] <= 'z')) &&
        s[1] == ':' && (s[2] == '/' || s[2] == '\\')) return true;
    if (s.size() >= 2 && ((s[0] == '\\' && s[1] == '\\') || (s[0] == '/' && s[1] == '/'))) return true;
    return false;
#else
    return s[0] == '/';
#endif
}

std::string trim_sep(std::string s) {
    while (s.size() > 1 && (s.back() == '/' || s.back() == '\\')) {
        if (s.size() == 3 && s[1] == ':') break;   /* drive root C:/ */
        s.pop_back();
    }
    return s;
}

#if !defined(_WIN32)
std::string env_abs(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return {};
    std::string s(v);
    return is_absolute(s) ? trim_sep(s) : std::string();
}
#endif

std::string history_dir() {
    if (const char* env = std::getenv("BRILLIANCE_EXPERT_HISTORY_DIR")) {
        /* Set means absolute: a relative or malformed override opts out instead of falling back
         * to the user's real cache. */
        std::string s(env);
        return is_absolute(s) ? trim_sep(s) : std::string();
    }
#if defined(_WIN32)
    const std::string local = os::local_app_data();
    if (local.empty()) return {};
    return trim_sep(local) + "/Brilliance/expert-history";
#else
    if (std::string x = env_abs("XDG_CACHE_HOME"); !x.empty())
        return x + "/brilliance/expert-history";
    if (std::string h = env_abs("HOME"); !h.empty())
        return h + "/.cache/brilliance/expert-history";
    return {};
#endif
}

bool valid_history(const ExpertHistory& h) {
    if (!is_absolute(h.path) || h.key.size() != kKeyBytes || h.layers <= 0 || h.experts <= 0 ||
        h.layers > kMaxLayers || h.experts > kMaxExperts ||
        (int64_t)h.layers * h.experts > kMaxCells) return false;
    if (h.path.find('\0') != std::string::npos) return false;
    for (char c : h.key) {
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!hex) return false;
    }
    return true;
}

bool ensure_dir(const std::string& dir) {
    if (dir.empty()) return false;
#if defined(_WIN32)
    return os::make_dirs(dir, true) == 0;
#else
    std::string cur;
    size_t i = 0;
    if (dir[0] == '/') { cur = "/"; i = 1; }
    while (i <= dir.size()) {
        const size_t j = dir.find('/', i);
        const size_t end = (j == std::string::npos) ? dir.size() : j;
        if (end > i) {
            cur += dir.substr(i, end - i);
            if (::mkdir(cur.c_str(), 0700) != 0 && errno != EEXIST) return false;
        }
        if (end == dir.size()) break;
        cur += '/';
        i = end + 1;
    }
    return true;
#endif
}

/* Nonblocking exclusive lock on a sibling file; returns -1 when busy or unavailable. */
int take_lock(const std::string& lock_path) {
#if defined(_WIN32)
    const int fd = os::open_shared_fd(lock_path, true, true);
    if (fd < 0) return -1;
    if (os::flock_fd(fd, os::LockEx | os::LockNb) != 0) {
        close(fd);
        return -1;
    }
    return fd;
#else
    const int fd = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
#endif
}

void release_lock(int fd) {
#if defined(_WIN32)
    (void)os::flock_fd(fd, os::LockUn);
    close(fd);
#else
    (void)::flock(fd, LOCK_UN);
    ::close(fd);
#endif
}

struct UpdateLock {
    int fd = -1;
    explicit UpdateLock(const std::string& path) : fd(take_lock(path)) {}
    ~UpdateLock() { if (fd >= 0) release_lock(fd); }
    UpdateLock(const UpdateLock&) = delete;
    UpdateLock& operator=(const UpdateLock&) = delete;
    bool held() const { return fd >= 0; }
};

/* Bound a layer's counts to `cap` total without overflow even on multiple UINT64_MAX inputs:
 * clamp each entry to cap first (so sum <= nz * cap <= 2^44), then exact integer proportional
 * scaling with a floor of 1 per nonzero entry. (v - 1) * rem <= cap^2 = 2^48, no overflow. */
void cap_layer(std::vector<uint64_t>& row, uint64_t cap) {
    uint64_t sum = 0, nz = 0;
    for (uint64_t& v : row) {
        if (!v) continue;
        if (v > cap) v = cap;
        ++nz;
        sum += v;
    }
    if (sum <= cap || nz == 0) return;
    const uint64_t rem = cap - nz;
    const uint64_t base = sum - nz;   /* > 0: sum > cap >= nz */
    std::vector<uint64_t> out(row.size(), 0);
    for (size_t e = 0; e < row.size(); ++e) {
        if (!row[e]) continue;
        out[e] = 1 + ((row[e] - 1) * rem) / base;
    }
    row.swap(out);
}

/* Checksum over header fields and payload, excluding magic and the checksum field itself. */
uint64_t file_checksum(const std::string& buf) {
    uint64_t h = fnv1a(kFnvOffset, buf.data() + kOffVersion, kOffChecksum - kOffVersion);
    if (buf.size() > kHeaderBytes)
        h = fnv1a(h, buf.data() + kHeaderBytes, buf.size() - kHeaderBytes);
    return h;
}

std::string encode(const ExpertHistory& h, const std::vector<uint32_t>& counts) {
    std::string out;
    out.reserve(kHeaderBytes + counts.size() * 4);
    out.append(kMagic, sizeof(kMagic));
    put_u32(out, kVersion);
    put_u32(out, (uint32_t)h.layers);
    put_u32(out, (uint32_t)h.experts);
    put_u32(out, 0);
    out.append(h.key);
    put_u64(out, 0);
    for (uint32_t c : counts) put_u32(out, c);
    const uint64_t sum = file_checksum(out);
    for (int i = 0; i < 8; ++i) out[kOffChecksum + i] = (char)((sum >> (i * 8)) & 0xff);
    return out;
}

bool decode(const std::string& buf, const ExpertHistory& h, std::vector<uint32_t>* counts) {
    if (buf.size() < kHeaderBytes || buf.size() > kMaxFileBytes) return false;
    if (std::memcmp(buf.data(), kMagic, sizeof(kMagic)) != 0) return false;
    if (get_u32(buf, kOffVersion) != kVersion || get_u32(buf, kOffReserved) != 0) return false;
    if (get_u32(buf, kOffLayers) != (uint32_t)h.layers ||
        get_u32(buf, kOffExperts) != (uint32_t)h.experts) return false;
    if (std::memcmp(buf.data() + kOffKey, h.key.data(), kKeyBytes) != 0) return false;
    if (get_u64(buf, kOffChecksum) != file_checksum(buf)) return false;
    const size_t cells = (size_t)h.layers * (size_t)h.experts;
    if (buf.size() != kHeaderBytes + cells * 4) return false;

    std::vector<uint32_t> parsed(cells);
    for (size_t l = 0; l < (size_t)h.layers; ++l) {
        uint64_t layer_sum = 0;
        const size_t base = l * (size_t)h.experts;
        for (int32_t e = 0; e < h.experts; ++e) {
            const uint32_t c = get_u32(buf, kHeaderBytes + (base + (size_t)e) * 4);
            if (c > kLayerMassCap) return false;
            parsed[base + (size_t)e] = c;
            layer_sum += c;
            if (layer_sum > kLayerMassCap) return false;
        }
    }
    *counts = std::move(parsed);
    return true;
}

bool read_counts(const ExpertHistory& h, std::vector<uint32_t>* counts) {
    std::string buf;
    if (read_text_file(h.path, buf, kMaxFileBytes) != RAD_OK) return false;
    return decode(buf, h, counts);
}

/* Strictly validate trunk shape against h and flatten trunk decode counts. Draft layers past the
 * trunk are ignored and may have different widths. */
bool sample_counts(const ExpertHistory& h, const XsSnapshot& sample, std::vector<uint64_t>* out) {
    if (sample.n_trunk != h.layers || sample.n_layer < h.layers) return false;
    if (sample.layer_experts.size() < (size_t)h.layers) return false;
    if (sample.tokens[kXsDecode] < kMinDecodeTokens) return false;
    const auto& rows = sample.counts[kXsDecode];
    if (rows.size() < (size_t)h.layers) return false;

    out->assign((size_t)h.layers * (size_t)h.experts, 0);
    bool any = false;
    for (int32_t l = 0; l < h.layers; ++l) {
        const int32_t n = sample.layer_experts[l];
        if (n < 0 || n > h.experts || rows[l].size() != (size_t)n) return false;
        for (int32_t e = 0; e < n; ++e) {
            const uint64_t c = rows[l][e];
            if (!c) continue;
            (*out)[(size_t)l * (size_t)h.experts + (size_t)e] = c;
            any = true;
        }
    }
    return any;   /* no decode selections -> nothing to learn */
}

}  /* namespace */

ExpertHistory expert_history_key(const std::string& identity, int32_t layers, int32_t experts) {
    ExpertHistory h;
    if (identity.empty() || identity.find('\0') != std::string::npos) return h;
    if (layers <= 0 || experts <= 0 || layers > kMaxLayers || experts > kMaxExperts ||
        (int64_t)layers * experts > kMaxCells) return h;
    try {
        const std::string dir = history_dir();
        if (dir.empty()) return h;
        h.key = hash_identity(identity, layers, experts);
        h.path = dir + "/" + h.key + ".eh";
        h.layers = layers;
        h.experts = experts;
    } catch (...) {
        return ExpertHistory{};
    }
    return h;
}

bool expert_history_load(const ExpertHistory& h, std::vector<RadFileProfile>* out) {
    if (!out) return false;
    out->clear();
    if (!valid_history(h)) return false;
    try {
        std::vector<uint32_t> counts;
        if (!read_counts(h, &counts)) return false;
        out->reserve(counts.size());
        for (int32_t l = 0; l < h.layers; ++l) {
            const size_t base = (size_t)l * (size_t)h.experts;
            uint64_t layer_sum = 0;
            for (int32_t e = 0; e < h.experts; ++e) layer_sum += counts[base + (size_t)e];
            if (!layer_sum) continue;   /* non-routed trunk layer */
            for (int32_t e = 0; e < h.experts; ++e) {
                const uint32_t c = counts[base + (size_t)e];
                if (!c) continue;
                out->push_back({ l, e, (float)((double)c / (double)layer_sum), 0.0f });
            }
        }
        return true;
    } catch (...) {
        out->clear();
        return false;
    }
}

bool expert_history_update(const ExpertHistory& h, const XsSnapshot& sample) {
    if (!valid_history(h)) return false;
    try {
        std::vector<uint64_t> session;
        if (!sample_counts(h, sample, &session)) return false;

        const size_t slash = h.path.find_last_of("/\\");
        if (slash == std::string::npos || !ensure_dir(h.path.substr(0, slash))) return false;
        UpdateLock lock(h.path + ".lock");
        if (!lock.held()) return false;

        std::vector<uint32_t> prior;
        if (!read_counts(h, &prior)) prior.assign((size_t)h.layers * (size_t)h.experts, 0);

        std::vector<uint32_t> next((size_t)h.layers * (size_t)h.experts, 0);
        std::vector<uint64_t> row((size_t)h.experts);
        std::vector<uint64_t> sess((size_t)h.experts);
        for (int32_t l = 0; l < h.layers; ++l) {
            const size_t base = (size_t)l * (size_t)h.experts;
            std::copy(session.begin() + base, session.begin() + base + h.experts, sess.begin());
            cap_layer(sess, kLayerMassCap);   /* safe even for multiple UINT64_MAX counts */
            bool any = false;
            for (int32_t e = 0; e < h.experts; ++e) {
                const uint32_t p = prior[base + (size_t)e];
                const uint64_t decayed = p / 2;   /* old 1 ages to 0 */
                row[e] = decayed + sess[e];       /* <= kLayerMassCap/2 + kLayerMassCap */
                if (row[e]) any = true;
            }
            if (!any) continue;                   /* non-routed trunk layer */
            cap_layer(row, kLayerMassCap);
            for (int32_t e = 0; e < h.experts; ++e) next[base + (size_t)e] = (uint32_t)row[e];
        }
        return write_file_atomic(h.path, encode(h, next), 0600) == RAD_OK;
    } catch (...) {
        return false;
    }
}

}  /* namespace rad */
