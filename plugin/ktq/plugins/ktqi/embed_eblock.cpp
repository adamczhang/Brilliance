/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Dyluhn
 * SPDX-FileCopyrightText: Copyright 2026 RadianceTP4-Lab contributors
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
/* embed_eblock.cpp -- host kernel, schema, shape and layout hooks for `embed_lookup_eblock`. */
#include "embed_eblock.h"
#include "ktq_eblock_codec.h"
#include "rad_plugin.h"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <mutex>
#include <new>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using ktq_eblock::Table;
using ktq_eblock::u16;
using ktq_eblock::u64;
using ktq_eblock::u8;

const RadParamSpec kParams[] = {
    { "M",            RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_embd",       RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_vocab",      RAD_P_INT, RAD_REQUIRED, 0 },
    { "dtype",        RAD_P_STR, RAD_OPTIONAL, 0 },
    { "vocab_offset", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "site",         RAD_P_STR, RAD_OPTIONAL, 0 },
    { "chain",        RAD_P_INT, RAD_OPTIONAL, 0 },
};

const RadOperandSpec kOperands[] = {
    { "tokens", RAD_OPD_IN,     0 },
    { "codes",  RAD_OPD_WEIGHT, 0 },
    { "header", RAD_OPD_WEIGHT, 0 },
    { "exc",    RAD_OPD_WEIGHT, 0 },
    { "x",      RAD_OPD_OUT,    0 },
    { "ahead",  RAD_OPD_IN,     1 },
};

const RadOpSchema kSchema = {
    EMBED_EBLOCK_OP, kParams, 7, kOperands, EMBED_EBLOCK_N_OPD,
    "Host or device gather from a lossless block-packed BF16 table (scheme ktq_eblock), bit-exact; "
    "negative token id writes a zero row, id >= n_vocab fails with RAD_E_INVAL on host. "
    "`ahead` names ids of a later call on disk placement; `site` selects device/ram/vram vs host.",
};

struct Shape {
    int64_t  ne = 0, nv = 0, voff = 0;
    uint32_t out_dt = RAD_BF16;
};

int parse_shape(const RadParam* p, int n_p, Shape* g) {
    g->ne = rad_param_geti(p, n_p, "n_embd", 0);
    g->nv = rad_param_geti(p, n_p, "n_vocab", 0);
    g->voff = rad_param_geti(p, n_p, "vocab_offset", 0);
    const char* dt = rad_param_gets(p, n_p, "dtype", "bf16");
    if (!dt || std::strcmp(dt, "bf16") == 0) g->out_dt = RAD_BF16;
    else if (std::strcmp(dt, "f32") == 0) g->out_dt = RAD_F32;
    else return RAD_E_DTYPE;
    return ktq_eblock_width_ok(g->ne) && g->nv > 0 && g->voff >= 0 ? RAD_OK : RAD_E_SHAPE;
}

/* ------------------------------------------------------------------ reading pages ahead */
/* A page-aligned range [first, second). */
using Run = std::pair<uintptr_t, uintptr_t>;

uintptr_t page_size() {
    static const uintptr_t pg = [] {
        const long v = ::sysconf(_SC_PAGESIZE);
        return v > 0 ? (uintptr_t)v : (uintptr_t)4096;
    }();
    return pg;
}

/* The page runs that hold the blocks of `n` ids, each block once, in address order. */
template <class IdAt>
void block_runs(const Table& t, int64_t n, IdAt&& id_at, std::vector<Run>* out) {
    std::vector<u64> blocks;
    blocks.reserve((size_t)n);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t id = id_at(i);
        if (id >= 0 && (u64)id < t.rows) blocks.push_back((u64)id / KTQ_EBLOCK_ROWS);
    }
    std::sort(blocks.begin(), blocks.end());
    blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
    const uintptr_t pg = page_size();
    out->clear();
    out->reserve(blocks.size());
    for (u64 k : blocks) {
        const uintptr_t a = (uintptr_t)t.block(k);
        const uintptr_t lo = a / pg * pg, hi = (a + t.bytes(k) + pg - 1) / pg * pg;
        if (!out->empty() && lo <= out->back().second) out->back().second = hi;
        else out->emplace_back(lo, hi);
    }
}

/* Starts the reads of [lo, hi) of `runs` and returns. A hint: a page it does not bring in is read by
 * the page fault, and memory that is no file's (a test's vector) needs none. Always asked for: the
 * calls cost a quarter of a lookup whose pages are all cached, and mincore(), which could save them,
 * tells a process that does not own the container that every page is. */
void read_ahead(const std::vector<Run>& runs, size_t lo, size_t hi) {
#ifdef _WIN32
    // PrefetchVirtualMemory accepts disjoint ranges. Submit one batch per worker.
    std::vector<brl_prefetch_range> ranges;
    ranges.reserve(hi - lo);
    for (size_t i = lo; i < hi; ++i)
        ranges.push_back({(void*)runs[i].first, runs[i].second - runs[i].first});
    (void)brl_prefetch_ranges(ranges.data(), ranges.size(), nullptr, 0);
#else
    for (size_t i = lo; i < hi; ++i)
        (void)::madvise((void*)runs[i].first, runs[i].second - runs[i].first, MADV_WILLNEED);
#endif
}

/* One helper thread for the process: reads ahead for later calls and, under placement ram, brings
 * whole tables into memory and locks them there. It only passes addresses to the kernel and never
 * dereferences them, so a table unmapped behind its back is an error return, not a fault. */
class Helper {
public:
    static Helper& get() {
        static Helper h;
        return h;
    }
    ~Helper() { stop(); }

    void ahead(std::vector<Run>&& runs) {
        std::lock_guard<std::mutex> lk(mu_);
        if (hints_.size() >= 16) hints_.pop_front();   /* late already */
        hints_.push_back(std::move(runs));
        wake();
    }

    /* True once the table at `base` is locked in memory; the first call for it starts that. */
    bool hold(const void* base, u64 bytes) {
        const uintptr_t pg = page_size();
        const uintptr_t lo = (uintptr_t)base / pg * pg;
        const uintptr_t hi = ((uintptr_t)base + bytes + pg - 1) / pg * pg;
        const u64 span = (u64)(hi - lo);
        std::lock_guard<std::mutex> lk(mu_);
        for (const Held& h : held_)
            if (h.base == (uintptr_t)base && h.bytes == bytes) return h.done;
        held_.push_back(Held{ (uintptr_t)base, bytes, lo, span });
        wake();
        return false;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
            hints_.clear();
            held_.clear();
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = false;
    }

private:
    struct Held {
        uintptr_t base = 0;
        u64       bytes = 0;
        uintptr_t base_pg = 0;
        u64       span = 0, at = 0;
        bool      done = false, lock = true, failed = false;
    };
    static constexpr u64 kStep = (u64)64 << 20;

    void wake() {   /* under mu_ */
        if (!th_.joinable()) th_ = std::thread([this] { loop(); });
        cv_.notify_all();
    }

    /* Reads the table's next step in and locks it. The step after it is asked for first, so the
     * drive is never idle; the range is MADV_RANDOM, which would otherwise read it page by page. */
    static void step(Held* h) {
        const uintptr_t end = h->base_pg + h->span;
        const uintptr_t lo = h->base_pg + h->at, hi = std::min<uintptr_t>(lo + kStep, end);
        constexpr uintptr_t kAsk = (uintptr_t)2 << 20;
        const uintptr_t from = h->at ? hi : lo;
        for (uintptr_t a = from; a < std::min<uintptr_t>(hi + kStep, end); a += kAsk)
            (void)::madvise((void*)a, std::min(kAsk, end - a), MADV_WILLNEED);
        if (h->lock && ::mlock((void*)lo, hi - lo) != 0) {
            std::fprintf(stderr, "radiance: ktqi: the packed n-gram table cannot be locked in memory "
                                 "(%s; is the memlock limit unlimited?); it is read into the page "
                                 "cache, which may drop it\n", std::strerror(errno));
            h->lock = false;
        }
#ifdef MADV_POPULATE_READ
        if (!h->lock && ::madvise((void*)lo, hi - lo, MADV_POPULATE_READ) != 0) h->failed = true;
#endif
        h->at += hi - lo;
        if (hi < end) return;
        h->done = h->lock && !h->failed;   /* unlocked pages may leave: keep reading ahead */
        std::fprintf(stderr, "radiance: ktqi: packed n-gram table, %.2f GiB, %s\n",
                     (double)h->bytes / (double)(1ull << 30),
                     h->done ? "locked in memory" : "read into the page cache");
    }

    void loop() {
        std::unique_lock<std::mutex> lk(mu_);
        while (!quit_) {
            if (!hints_.empty()) {
                const std::vector<Run> runs = std::move(hints_.front());
                hints_.pop_front();
                lk.unlock();
                read_ahead(runs, 0, runs.size());
                lk.lock();
                continue;
            }
            const auto it = std::find_if(held_.begin(), held_.end(), [](const Held& h) {
                return !h.done && !h.failed && h.at < h.span;
            });
            if (it == held_.end()) {
                cv_.wait(lk);
                continue;
            }
            Held h = *it;
            lk.unlock();
            step(&h);
            lk.lock();
            if (!quit_) *it = h;   /* a list node stays put, and only stop() removes one */
        }
    }

    std::mutex                   mu_;
    std::condition_variable      cv_;
    std::deque<std::vector<Run>> hints_;
    std::list<Held>              held_;
    std::thread                  th_;
    bool                         quit_ = false;
};

/* Placement: the option engram-placement, or for its default "auto" the environment, else disk. */
std::atomic<bool> g_ram{false};
std::atomic<int>  g_instances{0};

/* ------------------------------------------------------------------ the gather */
inline int64_t id_of(const RadTensor* t, int64_t i) {
    return t->dtype == RAD_I32 ? (int64_t)((const int32_t*)t->data)[i] : ((const int64_t*)t->data)[i];
}

/* Persistent process-lifetime worker pool: avoids spawning std::thread instances per gather. */
class Pool {
public:
    static Pool& get() {
        static Pool* p = new Pool();
        return *p;
    }
    template <class F>
    void run(int64_t n, unsigned threads, F&& fn) {
        std::lock_guard<std::mutex> exec(exec_mu_);
        const int64_t t = std::max<int64_t>(1, std::min<int64_t>(threads, n));
        if (t <= 1 || n <= 0) { fn(0, n); return; }
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_.n = n; job_.shards = t; job_.fn = [&fn](int64_t lo, int64_t hi) { fn(lo, hi); };
            job_.next = 1; job_.remaining = (int)(t - 1); ++job_.seq;
        }
        cv_.notify_all();
        fn(0, n / t);
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&] { return job_.remaining == 0; });
    }
private:
    struct Job {
        int64_t n = 0, shards = 1;
        std::function<void(int64_t, int64_t)> fn;
        std::atomic<int> next{1}, remaining{0};
        unsigned seq = 0;
    };
    Pool() {
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        const unsigned workers = std::min(7u, hw > 1 ? hw - 1 : 0);
        for (unsigned i = 0; i < workers; ++i) threads_.emplace_back([this] { loop(); });
    }
    void loop() {
        unsigned seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return job_.seq != seen; });
            seen = job_.seq;
            const int k = job_.next.fetch_add(1);
            if (k >= job_.shards) continue;
            auto fn = job_.fn;
            const int64_t n = job_.n, t = job_.shards;
            lk.unlock();
            fn(n * k / t, n * (k + 1) / t);
            std::lock_guard<std::mutex> lk2(mu_);
            if (--job_.remaining == 0) done_cv_.notify_all();
        }
    }
    std::mutex exec_mu_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    Job job_;
    std::vector<std::thread> threads_;
};

template <class F>
void parallel_for(int64_t n, unsigned threads, F&& fn) {
    Pool::get().run(n, threads, std::forward<F>(fn));
}

/* Work-based threading: stay single-threaded below 16K elements (M=1..16 decode/verify). */
unsigned threads_for(int64_t M, int64_t W, unsigned most) {
    const __int128 work = (__int128)M * W;
    if (work < 16384) return 1;
    const int64_t want = (int64_t)(work / 16384);
    return (unsigned)std::max<int64_t>(1, std::min<int64_t>(want, most));
}

/* RADIANCE_EBLOCK_VERIFY_ONCE=1 (opt-in): cache verified block indices per content-fingerprinted
 * table so immutable mapped containers skip repeat block CRC walks after first verification. */
bool verify_once_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("RADIANCE_EBLOCK_VERIFY_ONCE");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}

u64 verify_fingerprint(const u8* hd, const u8* codes, const u8* exc, u64 exc_bytes) {
    u64 h = 14695981039346656037ull;
    auto mix = [&](const u8* p, size_t n) {
        for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    };
    mix(hd, KTQ_EBLOCK_HEADER_BYTES);
    mix(codes, 16);
    if (exc && exc_bytes >= 1) mix(exc, (size_t)std::min<u64>(16, exc_bytes));
    return h;
}

struct VerifyKey {
    const void* codes;
    const void* exc;
    u64 rows;
    ktq_eblock::u32 width;
    u64 fingerprint;
    bool operator==(const VerifyKey& o) const {
        return codes == o.codes && exc == o.exc && rows == o.rows && width == o.width &&
               fingerprint == o.fingerprint;
    }
};

struct VerifyKeyHash {
    size_t operator()(const VerifyKey& k) const noexcept {
        size_t h = std::hash<const void*>{}(k.codes) ^ (std::hash<const void*>{}(k.exc) << 1);
        h ^= std::hash<u64>{}(k.rows + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
        h ^= std::hash<u64>{}(k.fingerprint + (u64)k.width);
        return h;
    }
};

std::mutex g_verify_mu;
std::unordered_map<VerifyKey, std::unordered_set<u64>, VerifyKeyHash> g_verified;

bool block_verified(const Table& t, u64 k, const VerifyKey& key) {
    if (verify_once_enabled()) {
        std::lock_guard<std::mutex> lk(g_verify_mu);
        auto it = g_verified.find(key);
        if (it != g_verified.end() && it->second.count(k)) return true;
        if (!t.block_ok(k)) return false;
        if (it == g_verified.end()) {
            if (g_verified.size() >= 16) g_verified.clear();
            it = g_verified.emplace(key, std::unordered_set<u64>{}).first;
        }
        it->second.insert(k);
        return true;
    }
    return t.block_ok(k);
}

int gather(const RadArgs* a) {
    Shape g;
    const int grc = parse_shape(a->p, a->n_p, &g);
    if (grc != RAD_OK) return grc;
    const RadTensor* tk  = rad_arg_in(a, EMBED_EBLOCK_TOKENS);
    const RadTensor* cd  = rad_arg_in(a, EMBED_EBLOCK_CODES);
    const RadTensor* hd  = rad_arg_in(a, EMBED_EBLOCK_HEADER);
    const RadTensor* ex  = rad_arg_in(a, EMBED_EBLOCK_EXC);
    const RadTensor* x   = rad_arg_in(a, EMBED_EBLOCK_X);
    const RadTensor* ahd = &a->t[EMBED_EBLOCK_AHEAD];   /* optional */
    if (!tk || !cd || !hd || !ex || !x || !tk->data || !cd->data || !hd->data || !ex->data || !x->data)
        return RAD_E_INVAL;
    if ((tk->dtype != RAD_I32 && tk->dtype != RAD_I64) || cd->dtype != RAD_U11 ||
        hd->dtype != RAD_U8 || ex->dtype != RAD_U8 || (x->dtype != RAD_BF16 && x->dtype != RAD_F32))
        return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(tk) || !rad_tensor_is_contiguous(cd) ||
        !rad_tensor_is_contiguous(hd) || !rad_tensor_is_contiguous(ex))
        return RAD_E_STRIDE;
    const int64_t xn = rad_tensor_numel(x);
    if (rad_tensor_numel(cd) != g.nv * g.ne || rad_tensor_numel(hd) != KTQ_EBLOCK_HEADER_BYTES ||
        xn <= 0 || xn % g.ne)
        return RAD_E_SHAPE;
    const int64_t M = xn / g.ne;
    if (rad_tensor_numel(tk) < M) return RAD_E_SHAPE;
    /* x is [M, n_embd], possibly pitched, or [T, heads * n_embd], contiguous. */
    const int64_t pitch = x->rank == 2 && x->shape[1] == g.ne && x->stride[1] == 1 ? x->stride[0]
                        : rad_tensor_is_contiguous(x)                              ? g.ne
                                                                                   : -1;
    if (pitch < g.ne) return RAD_E_STRIDE;

    ktq_eblock::Header h;
    const int hrc = ktq_eblock::header_read((const u8*)hd->data, &h);
    if (hrc != RAD_OK) return hrc;
    if ((int64_t)h.width != g.ne || h.rows != (u64)g.nv ||
        rad_tensor_numel(ex) != (int64_t)h.exc_cap * (g.ne + 4))
        return RAD_E_SHAPE;
    if (h.rows_done != h.rows) return RAD_E_FORMAT;   /* a conversion that never finished */

    if (g.voff == 0 && a->world_size <= 1)
        for (int64_t m = 0; m < M; ++m)
            if (id_of(tk, m) >= g.nv) return RAD_E_INVAL;

    const Table t(h, cd->data, ex->data, h.rows);
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const unsigned most = std::max(1u, std::min(8u, hw / (unsigned)std::max(1, a->world_size)));
    const unsigned threads = threads_for(M, g.ne, most);
    const VerifyKey vkey{
        cd->data, ex->data, h.rows, h.width,
        verify_once_enabled()
            ? verify_fingerprint((const u8*)hd->data, (const u8*)cd->data, (const u8*)ex->data,
                                 (u64)h.exc_cap * (h.width + 4))
            : 0
    };

    const bool held = g_ram.load(std::memory_order_relaxed) &&
                      Helper::get().hold(cd->data, h.rows * t.row_bytes);
    if (!held) {
        std::vector<Run> runs;
        block_runs(t, M, [&](int64_t m) { return id_of(tk, m) - g.voff; }, &runs);
        parallel_for((int64_t)runs.size(), threads,
                     [&](int64_t lo, int64_t hi) { read_ahead(runs, (size_t)lo, (size_t)hi); });
        if (ahd->data && ahd->dtype == RAD_I32 && rad_tensor_is_contiguous(ahd)) {
            block_runs(t, rad_tensor_numel(ahd), [&](int64_t m) { return id_of(ahd, m) - g.voff; },
                       &runs);
            if (!runs.empty()) Helper::get().ahead(std::move(runs));
        }
    }

    std::atomic<int> rc{RAD_OK};
    const bool f32 = x->dtype == RAD_F32;
    parallel_for(M, threads, [&](int64_t lo, int64_t hi) {
        u16 row[KTQ_EBLOCK_MAX_WIDTH];
        u64 checked_block = UINT64_MAX;
        for (int64_t m = lo; m < hi; ++m) {
            const int64_t id = id_of(tk, m) - g.voff;
            u8* dst = (u8*)x->data + m * pitch * (f32 ? 4 : 2);
            if (id < 0 || id >= g.nv) {
                std::memset(dst, 0, (size_t)(g.ne * (f32 ? 4 : 2)));
                continue;
            }
            const u64 blk = (u64)id / KTQ_EBLOCK_ROWS;
            if (blk != checked_block && !block_verified(t, blk, vkey)) {
                std::fprintf(stderr, "radiance: ktqi: the block of row %lld of a packed n-gram table "
                                     "is not what was written; the container is damaged\n",
                             (long long)id);
                rc.store(RAD_E_FORMAT);
                return;
            }
            checked_block = blk;
            if (!t.row((u64)id, f32 ? row : (u16*)dst)) {
                std::fprintf(stderr, "radiance: ktqi: the block of row %lld of a packed n-gram table "
                                     "is not what was written; the container is damaged\n",
                             (long long)id);
                rc.store(RAD_E_FORMAT);
                return;
            }
            if (f32)
                for (int64_t j = 0; j < g.ne; ++j) {
                    const uint32_t u = (uint32_t)row[j] << 16;
                    std::memcpy(dst + 4 * j, &u, 4);
                }
        }
    });
    return rc.load();
}

}  /* namespace */

extern "C" {

const RadOpSchema* embed_eblock_schema(void) { return &kSchema; }

int embed_eblock_init(const RadParam* p, int n_p, int, int, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    const char* v = rad_param_gets(p, n_p, RAD_OPTION_PARAM_PREFIX "engram-placement", "auto");
    if (!v || std::strcmp(v, "auto") == 0) v = std::getenv("RADIANCE_KTQ_EBLOCK_PLACEMENT");
    if (!v || !*v) v = "disk";
    const bool ram = std::strcmp(v, "ram") == 0;
    const bool vram = std::strcmp(v, "vram") == 0;
    if (!ram && !vram && std::strcmp(v, "disk") != 0) {
        std::fprintf(stderr, "radiance: ktqi: engram-placement '%s' is none of disk, ram or vram\n", v);
        return RAD_E_INVAL;
    }
#ifdef _WIN32
    // A plugin-side VirtualLock of the whole table bypasses the engine's host budget.
    if (ram) {
        std::fprintf(stderr, "radiance: ktqi: packed Engram on Windows needs engram-placement=disk\n");
        return RAD_E_UNSUPPORTED;
    }
#endif
    g_ram.store(ram);
    ++g_instances;
    *out = &g_instances;
    return RAD_OK;
}

/* The last instance ends the helper before the engine unmaps the container. */
void embed_eblock_fini(void* inst) {
    if (inst && --g_instances == 0) Helper::get().stop();
}

int embed_eblock_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    Shape g;
    if (!out || parse_shape(p, n_p, &g) != RAD_OK) return RAD_E_UNSUPPORTED;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    if (M <= 0) return RAD_E_UNSUPPORTED;
    RadOpdDesc d{};
    d.idx_const = -1;
    d.fill = RAD_FILL_INDEX;
    d.rank = 2;
    switch (operand) {
    case EMBED_EBLOCK_TOKENS:
        d.dtype = RAD_I32; d.rank = 1; d.shape[0] = M; d.idx_max = g.nv;
        break;
    case EMBED_EBLOCK_CODES:
        d.dtype = RAD_U11; d.shape[0] = g.nv; d.shape[1] = g.ne;
        break;
    case EMBED_EBLOCK_HEADER:
        d.dtype = RAD_U8; d.shape[0] = 1; d.shape[1] = KTQ_EBLOCK_HEADER_BYTES;
        break;
    case EMBED_EBLOCK_EXC:
        d.dtype = RAD_U8; d.shape[0] = 1; d.shape[1] = g.ne + 4;
        break;
    case EMBED_EBLOCK_X:
        d.dtype = g.out_dt; d.shape[0] = M; d.shape[1] = g.ne; d.fill = RAD_FILL_NORMAL;
        break;
    case EMBED_EBLOCK_AHEAD:
        d.dtype = RAD_I32; d.rank = 1; d.shape[0] = M; d.idx_max = g.nv; d.flags = RAD_OPD_F_ABSENT;
        break;
    default:
        return RAD_E_SHAPE;
    }
    *out = d;
    return RAD_OK;
}

int embed_eblock_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                        const int* sel, const RadTensor*, int, RadLayout*) {
    Shape g;
    if (parse_shape(p, n_p, &g) != RAD_OK) return RAD_E_SHAPE;
    int64_t cols = 0;
    if (!enc || !sel || ktq_eblock_encoding_read(enc, &cols, nullptr) != RAD_OK) return RAD_E_DTYPE;
    const int want = operand == EMBED_EBLOCK_CODES  ? KTQ_EBLOCK_PLANE_CODES
                   : operand == EMBED_EBLOCK_HEADER ? KTQ_EBLOCK_PLANE_HEADER
                   : operand == EMBED_EBLOCK_EXC    ? KTQ_EBLOCK_PLANE_EXC
                                                    : -1;
    if (want < 0 || cols != g.ne || sel[0] != want) return RAD_E_SHAPE;
    return RAD_E_UNSUPPORTED;   /* read as stored */
}

int embed_eblock_host_launch(const RadArgs* a, RadStream) {
    if (!a || !a->t || a->n_t != EMBED_EBLOCK_N_OPD) return RAD_E_INVAL;
    try {
        return gather(a);
    } catch (const std::bad_alloc&) {
        return RAD_E_NOMEM;
    }
}

}  /* extern "C" */
