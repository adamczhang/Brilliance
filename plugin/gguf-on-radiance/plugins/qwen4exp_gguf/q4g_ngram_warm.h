/* q4g_ngram_warm.h -- the n-gram table kept resident (B7, switch Q4G_NGRAM).
 *
 * Original to this project. It reads no weights and changes no bytes: it only asks the kernel to
 * keep pages of the table resident, so the gather (Radiance's own embed_lookup_planes or
 * embed_lookup_q) reads exactly what it read before, from RAM instead of from the drive.
 *
 * ============================== WHY ==============================
 *
 * With `ngram-placement: disk` the table is Radiance's mapped tier: a pointer into the container's
 * mmap, advised MADV_RANDOM, and resident only as far as the page cache keeps it. A row the cache
 * dropped costs the gathering thread a synchronous 4 KiB read from the drive for its codes and
 * another for its scales. tools/serve.sh runs the server under `--memory 31g`, and the page cache
 * is charged to that cgroup, so the 26.8 GiB table competes with the 4 GiB pinned host pool and
 * the process's own memory, and with anything the host reads (startup reads the whole 56 GB
 * container through the same cgroup). Over 2 ms a step in four of six profiles (plan item 13).
 *
 * ============================== WHAT ==============================
 *
 * Once, on the first trunk step, a detached thread at low CPU priority:
 *   1. checks that each plane lies inside one file-backed mapping (so a copy in RAM or on the card,
 *      `ngram-placement` ram or vram, is left alone), and counts with mincore() how much is
 *      resident already (logged: this is R3's cold/warm picture in one line);
 *   2. walks the planes smallest first (the scales, 1/8 of the table, serve 409 rows a page against
 *      the codes' 51, so each locked byte saves the most reads), in 256 MiB pieces: it asks for
 *      the piece with MADV_WILLNEED (one large read, not one fault per page, which MADV_RANDOM
 *      would make 65,536 reads a piece), then mlock()s it;
 *   3. before each piece, checks the memory it may still lock: the cgroup's memory.max (or
 *      MemTotal without one) less what cannot be reclaimed (memory.current less its file LRU
 *      pages; locked pages count as not reclaimable) less a margin, default 3 GiB
 *      (Q4G_NGRAM_LOCK_MARGIN_MIB). It stops when the next piece does not fit, at the first
 *      mlock error, or when the table is done, and logs what it locked and how long it took.
 *
 * So the table is locked whole where it fits and partly where it does not; a partial lock keeps
 * the scales and a fixed share of the codes resident whatever else the host reads. Locked pages
 * are released when the mapping goes, with the model. Nothing is unlocked by hand.
 *
 * Risks the host check covers: a margin too small for memory the process allocates after the
 * first step (then the cgroup reclaims the rest of the table's page cache harder, or in the worst
 * case the container is OOM-killed); the warm-up's reads competing with the first requests' own
 * misses for about the time it takes to read the table once.
 */
#ifndef Q4G_NGRAM_WARM_H
#define Q4G_NGRAM_WARM_H

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace q4g {
namespace ngram {

/* Q4G_NGRAM: a comma-separated set of forms. Unset, empty, "0" or "off": none (today's build). */
enum : unsigned { kLock = 1u, kAhead = 2u };

inline unsigned parse_forms(const char* s, std::string* bad) {
    if (!s || !*s || !std::strcmp(s, "0") || !std::strcmp(s, "off")) return 0;
    unsigned f = 0;
    std::string v(s);
    size_t i = 0;
    while (i <= v.size()) {
        const size_t j = v.find(',', i);
        const std::string t = v.substr(i, j == std::string::npos ? std::string::npos : j - i);
        if (t == "lock") f |= kLock;
        else if (t == "ahead") f |= kAhead;
        else if (t == "both") f |= kLock | kAhead;
        else if (!t.empty() && bad) { if (!bad->empty()) *bad += ","; *bad += t; }
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return f;
}

inline unsigned forms() {
    static const unsigned f = parse_forms(std::getenv("Q4G_NGRAM"), nullptr);
    return f;
}

struct Range { uintptr_t p = 0; size_t n = 0; const char* what = ""; };

#if defined(__linux__)

constexpr size_t kPiece = (size_t)256 << 20;

inline size_t page_size() {
    static const size_t ps = (size_t)::sysconf(_SC_PAGESIZE);
    return ps;
}

/* Whether [p, p+n) lies inside one mapping backed by a file (a path, not [anon] or a device). */
inline bool file_backed(uintptr_t p, size_t n, std::string* path) {
    FILE* f = std::fopen("/proc/self/maps", "r");
    if (!f) return false;
    char line[4096];
    bool ok = false;
    while (std::fgets(line, sizeof line, f)) {
        unsigned long lo = 0, hi = 0;
        char perms[8] = {}, dev[16] = {};
        unsigned long off = 0, ino = 0;
        int pos = 0;
        if (std::sscanf(line, "%lx-%lx %7s %lx %15s %lu %n", &lo, &hi, perms, &off, dev, &ino,
                        &pos) < 6)
            continue;
        if (p < lo || p >= hi) continue;
        const char* name = line + pos;
        while (*name == ' ') ++name;
        ok = (p + n <= hi) && ino != 0 && name[0] == '/';
        if (ok && path) {
            *path = name;
            while (!path->empty() && (path->back() == '\n' || path->back() == ' ')) path->pop_back();
        }
        break;
    }
    std::fclose(f);
    return ok;
}

/* Bytes of [p, p+n) the kernel holds in memory now. */
inline size_t resident(uintptr_t p, size_t n) {
    const size_t ps = page_size();
    const uintptr_t a = p & ~(uintptr_t)(ps - 1);
    const size_t len = (p + n) - a;
    const size_t np = (len + ps - 1) / ps;
    std::vector<unsigned char> v(np);
    if (::mincore((void*)a, len, v.data()) != 0) return 0;
    size_t r = 0;
    for (unsigned char c : v) r += (c & 1);
    return r * ps;
}

inline bool read_u64_file(const char* path, uint64_t* out) {
    FILE* f = std::fopen(path, "r");
    if (!f) return false;
    char buf[64] = {};
    const bool ok = std::fgets(buf, sizeof buf, f) != nullptr;
    std::fclose(f);
    if (!ok || !std::strncmp(buf, "max", 3)) return false;
    *out = std::strtoull(buf, nullptr, 10);
    return true;
}

inline uint64_t stat_field(const char* path, const char* key) {
    FILE* f = std::fopen(path, "r");
    if (!f) return 0;
    char k[128];
    unsigned long long v = 0, got = 0;
    while (std::fscanf(f, "%127s %llu", k, &v) == 2)
        if (!std::strcmp(k, key)) { got = v; break; }
    std::fclose(f);
    return got;
}

inline uint64_t meminfo_kib(const char* key) {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    unsigned long long v = 0;
    const size_t kl = std::strlen(key);
    while (std::fgets(line, sizeof line, f))
        if (!std::strncmp(line, key, kl) && line[kl] == ':') {
            std::sscanf(line + kl + 1, "%llu", &v);
            break;
        }
    std::fclose(f);
    return v;
}

/* Where this process's memory limit is read: cgroup v2 (memory.max, memory.current) or v1's
 * memory controller (memory.limit_in_bytes, memory.usage_in_bytes). Empty if neither is found. */
struct Cg { std::string dir; bool v1 = false; };

inline Cg cgroup_mem() {
    Cg out;
    FILE* f = std::fopen("/proc/self/cgroup", "r");
    if (!f) return out;
    char line[4096];
    std::string v2, v1;
    while (std::fgets(line, sizeof line, f)) {
        std::string l(line);
        while (!l.empty() && l.back() == '\n') l.pop_back();
        const size_t a = l.find(':'), b = a == std::string::npos ? a : l.find(':', a + 1);
        if (b == std::string::npos) continue;
        const std::string ctl = l.substr(a + 1, b - a - 1), rel = l.substr(b + 1);
        if (ctl.empty() && l.compare(0, 2, "0:") == 0) v2 = rel;
        else if (ctl == "memory" || ctl.find("memory,") == 0 || ctl.find(",memory") != std::string::npos)
            v1 = rel;
    }
    std::fclose(f);
    auto join = [](const char* root, const std::string& rel) {
        return std::string(root) + (rel == "/" ? std::string() : rel);
    };
    if (!v1.empty()) {
        /* In a container the path in /proc/self/cgroup may name the host's view: try it, then
         * the controller's root, which is the container's own under a cgroup namespace. */
        for (const std::string& d : { join("/sys/fs/cgroup/memory", v1), std::string("/sys/fs/cgroup/memory") })
            if (::access((d + "/memory.limit_in_bytes").c_str(), R_OK) == 0) { out.dir = d; out.v1 = true; return out; }
    }
    for (const std::string& d : { join("/sys/fs/cgroup", v2), std::string("/sys/fs/cgroup") })
        if (::access((d + "/memory.max").c_str(), R_OK) == 0) { out.dir = d; return out; }
    return out;
}

/* Bytes that may still be locked: limit less what cannot be reclaimed, less the margin. */
inline int64_t lock_room(const Cg& cg, int64_t margin) {
    uint64_t limit = 0, cur = 0;
    const char* lim = cg.v1 ? "/memory.limit_in_bytes" : "/memory.max";
    const char* use = cg.v1 ? "/memory.usage_in_bytes" : "/memory.current";
    const int64_t total = (int64_t)meminfo_kib("MemTotal") * 1024;
    /* v1 reports no limit as a huge number: a limit at or above the machine's is none. */
    if (!cg.dir.empty() && read_u64_file((cg.dir + lim).c_str(), &limit) &&
        (total <= 0 || (int64_t)limit < total) &&
        read_u64_file((cg.dir + use).c_str(), &cur)) {
        const std::string st = cg.dir + "/memory.stat";
        const uint64_t lru_file = cg.v1 ? stat_field(st.c_str(), "total_active_file") +
                                              stat_field(st.c_str(), "total_inactive_file")
                                        : stat_field(st.c_str(), "active_file") +
                                              stat_field(st.c_str(), "inactive_file");
        const uint64_t fixed = cur > lru_file ? cur - lru_file : 0;
        return (int64_t)limit - (int64_t)fixed - margin;
    }
    /* No cgroup limit: the machine's. MemAvailable already counts reclaimable cache as free. */
    const int64_t avail = (int64_t)meminfo_kib("MemAvailable") * 1024;
    return avail > 0 ? avail - margin : total / 2 - margin;
}

inline double secs_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

inline void warm_thread(std::vector<Range> rs) {
    /* Low CPU priority for this thread only; the serving threads keep theirs. */
    (void)::setpriority(PRIO_PROCESS, (id_t)::syscall(SYS_gettid), 10);
    const auto t0 = std::chrono::steady_clock::now();
    const char* m = std::getenv("Q4G_NGRAM_LOCK_MARGIN_MIB");
    const int64_t margin = (int64_t)(m && *m ? std::atoll(m) : 3072) << 20;
    const Cg cg = cgroup_mem();
    const size_t ps = page_size();

    size_t total = 0, before = 0;
    for (const Range& r : rs) { total += r.n; before += resident(r.p, r.n); }
    std::fprintf(stderr, "q4g: ngram lock: %.2f GiB in %zu planes, %.1f %% resident at start; "
                         "locking with a %lld MiB margin, %.2f GiB of room (%s)\n",
                 total / 1073741824.0, rs.size(), total ? 100.0 * before / total : 0.0,
                 (long long)(margin >> 20), lock_room(cg, margin) / 1073741824.0,
                 cg.dir.empty() ? "no cgroup limit found" : cg.dir.c_str());

    size_t locked = 0;
    const char* stop = "the whole table";
    int err = 0;
    for (const Range& r : rs) {
        const uintptr_t a0 = r.p & ~(uintptr_t)(ps - 1);
        const uintptr_t end = r.p + r.n;
        for (uintptr_t a = a0; a < end; a += kPiece) {
            const size_t len = (size_t)((end - a) < kPiece ? (end - a) : kPiece);
            const size_t need = len - resident(a, len);
            if (lock_room(cg, margin) < (int64_t)need) { stop = "the memory limit"; goto done; }
            (void)::madvise((void*)a, len, MADV_WILLNEED);
            if (::mlock((void*)a, len) != 0) { err = errno; stop = "an mlock error"; goto done; }
            locked += len;
        }
    }
done:
    std::fprintf(stderr, "q4g: ngram lock: %.2f of %.2f GiB locked in %.1f s, stopped at %s%s%s\n",
                 locked / 1073741824.0, total / 1073741824.0, secs_since(t0), stop,
                 err ? ": " : "", err ? std::strerror(err) : "");
}

/* Starts the thread once per table address (several slots may serve one container). */
inline void start_lock(const Range* in, int n) {
    static std::mutex mu;
    static std::set<uintptr_t> started;
    if (n <= 0 || !in[0].p) return;
    {
        std::lock_guard<std::mutex> g(mu);
        if (!started.insert(in[0].p).second) return;
    }
    std::vector<Range> rs;
    for (int i = 0; i < n; ++i) {
        if (!in[i].p || !in[i].n) continue;
        std::string path;
        if (!file_backed(in[i].p, in[i].n, &path)) {
            std::fprintf(stderr, "q4g: ngram lock: the %s plane is not in a file mapping (a copy "
                                 "in RAM or on the card): left as it is\n", in[i].what);
            continue;
        }
        rs.push_back(in[i]);
    }
    if (rs.empty()) return;
    /* Smallest first: the scales and the codebook before the codes. */
    for (size_t i = 1; i < rs.size(); ++i)
        for (size_t j = i; j > 0 && rs[j].n < rs[j - 1].n; --j) std::swap(rs[j], rs[j - 1]);
    std::thread(warm_thread, std::move(rs)).detach();
}

#else
inline void start_lock(const Range*, int) {}
#endif

}  /* namespace ngram */
}  /* namespace q4g */

#endif /* Q4G_NGRAM_WARM_H */
