/* mover.cpp -- the mover's mechanics; mover.h has the design.
 *
 * Everything here runs on the dispatch thread. Transfers run asynchronously on the mover's
 * stream, gated behind an event recorded after the layer's launches, but every table edit is
 * applied by this thread at a layer boundary (see Mover::Move).
 */
#include "mover.h"
#include "../device/device.h"
#include "../runtime/wtab.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <queue>
#include <thread>
#include <unistd.h>
#include <unordered_map>

#if defined(_WIN32)
#include "brt/card_attempt_monitor.h"
#include "brt/rank_backing.h"
#include "brt/rank_mover_file.h"
#endif

namespace rad {

/* ------------------------------------------------------------------ the file tier */
#if defined(_WIN32)
bool Mover::bind_threaded_file(brl::brt::RankMoverFile& owner) noexcept {
    if (file_.owner_) file_.owner_->receipt_.refuse();
    if (backing_) backing_->refuse_untracked();
#if defined(BRL_BRT_THREADED) && BRL_BRT_THREADED == 1
    if (!file_.owner_ && !backing_ && !prog_ && !file_.ok() && owner.receipt_.bind()) {
        file_.owner_ = &owner;
        return true;
    }
#endif
    return owner.receipt_.refuse();
}

bool Mover::bind_threaded_backing(brl::brt::RankBacking& backing) noexcept {
    if (backing_) backing_->refuse_untracked();
#if defined(BRL_BRT_THREADED) && BRL_BRT_THREADED == 1
    if (!backing_ && file_.owner_ && !prog_ && !file_.ok() && !ram_ && relay_in_.empty() &&
        !file_.f_.backing_ && backing.bind(this, &file_.f_)) {
        backing_ = &backing;
        file_.f_.backing_ = &backing;
        return true;
    }
#endif
    backing.refuse_untracked();
    if (file_.owner_) file_.owner_->receipt_.refuse();
    return false;
}

bool Mover::check_threaded_file() noexcept {
    if (file_.owner_ && file_.check_reader()) return true;
    // The receipt already refused the shared guard. Invalidate this rank's
    // backing too, even when no file read or scratch request follows.
    if (backing_) backing_->refuse_untracked();
    return false;
}

bool FileTier::direct_reader() const noexcept {
    return f_.is_open() && f_.direct() && f_.file().valid() &&
           f_.file().flags() == (os::File::Read | os::File::Private | os::File::Direct);
}

bool FileTier::check_reader(bool handoff) noexcept {
    auto& receipt = owner_->receipt_;
    const auto h = f_.file().native();
    const auto live = f_.size();
    return handoff ? receipt.handoff(h, direct_reader(), size_, live)
                   : receipt.check(h, direct_reader(), size_, live);
}

FileTier::~FileTier() {
    if (owner_) close();
}

void FileTier::close() noexcept {
    if (!owner_) return f_.close();
    auto& receipt = owner_->receipt_;
    if (receipt.ended()) return;
    receipt.end(f_.file().native(), direct_reader(), size_, f_.size(),
                [this]() noexcept { return f_.close_mover(); });
    if (!receipt.released() && !receipt.no_open())
        brl::brt::attempt_monitor::report("rank_mover_close", RAD_E_IO);
}
#endif

int FileTier::open(const std::string& path) {
#if defined(_WIN32)
    // Never enter DirectFile::open's implicit replacement with a live file.
    if (owner_ && (!owner_->receipt_.opening() || f_.is_open() || f_.file().valid() ||
                   path.empty() || path.find('\0') != path.npos)) {
        owner_->receipt_.refuse();
        return RAD_E_STATE;
    }
#endif
    /* No RAD_DIO_ALLOW_BUFFERED: a silent buffered fallback would make the tier a page-cache pump
     * that is several times slower, evicts the container's own mapped pages and does not show in
     * a profile. A tier pointed at tmpfs gets an error instead. */
    const int rc = f_.open(path.c_str(), RAD_DIO_READ);
#if defined(_WIN32)
    if (owner_) {
        size_ = f_.size();
        if (rc < 0 || !owner_->receipt_.opened(f_.file().native(), direct_reader(), size_)) {
            owner_->receipt_.refuse();
            close();
            return rc < 0 ? rc : RAD_E_IO;
        }
        return RAD_OK;
    }
#endif
    if (rc < 0)
        RAD_ERR("file tier: cannot open %s with O_DIRECT. The tier needs a filesystem that "
                "supports it -- tmpfs and some overlay mounts do not.", path.c_str());
    else
        size_ = f_.size();
    return rc;
}

int FileTier::read(uint64_t offset, int64_t bytes, void* dst, int64_t dst_cap) {
#if defined(_WIN32)
    if (owner_) {
        // A failed read can return before the next Mover guard check.
        auto refuse = [&](int rc) {
            owner_->receipt_.refuse();
            if (f_.backing_) f_.backing_->refuse_untracked();
            return rc;
        };
        if (!check_reader() || !dst || bytes <= 0 || offset > (uint64_t)size_ ||
            bytes > size_ - (int64_t)offset ||
            (int64_t)offset + bytes > INT64_MAX - DirectFile::alignment())
            return refuse(RAD_E_IO);
        const int rc = read_impl(offset, bytes, dst, dst_cap);
        if (rc < 0) {
            RAD_ERR("W5 direct read at %llu for %lld bytes failed with %d",
                    (unsigned long long)offset, (long long)bytes, rc);
            return refuse(rc);
        }
        return check_reader() ? RAD_OK : refuse(RAD_E_IO);
    }
#endif
    return read_impl(offset, bytes, dst, dst_cap);
}

int FileTier::read_impl(uint64_t offset, int64_t bytes, void* dst, int64_t dst_cap) {
    if (!f_.is_open()) return RAD_E_STATE;
    if (!dst || bytes <= 0 || offset > (uint64_t)INT64_MAX) return RAD_E_INVAL;
    if (size_ >= 0 && ((int64_t)offset > size_ || bytes > size_ - (int64_t)offset)) {
        RAD_ERR("file tier: read of %s at offset %llu exceeds container size %s",
                humanb(bytes).c_str(), (unsigned long long)offset, humanb(size_).c_str());
        return RAD_E_IO;
    }
    if (bytes > dst_cap) {
        RAD_ERR("file tier: a %s read exceeds the %s buffer",
                humanb(bytes).c_str(), humanb(dst_cap).c_str());
        return RAD_E_SCRATCH;
    }
    /* Round up to O_DIRECT alignment for the zero-bounce fast path only when offset and dst are
     * already aligned, dst_cap holds the rounded read, and the rounded extent stays within EOF.
     * Otherwise pass exact `bytes` so DirectFile::read_at() handles sub-weight offsets and
     * unaligned container tails via its bounce buffer without falsely rejecting valid buffers. */
    const int64_t A = DirectFile::alignment();
    if (bytes > INT64_MAX - A) return RAD_E_INVAL;
    const int64_t aligned = direct_align(bytes);
    int64_t want = bytes;
    if (aligned >= bytes && aligned <= dst_cap &&
        (((uintptr_t)dst & (uintptr_t)(A - 1)) == 0) &&
        ((offset & (uint64_t)(A - 1)) == 0) &&
        (size_ < 0 || (int64_t)offset <= size_ - aligned)) {
        want = aligned;
    }
    RAD_TRY(f_.read_at(dst, (int64_t)offset, want));
    return RAD_OK;
}

/* Brilliance: ordinary aligned host memory, for the RAM store and the relayout inputs. */
static void* host_alloc(int64_t align, int64_t bytes) {
    if (bytes <= 0) return nullptr;
#if defined(_WIN32)
    return os::aligned_alloc((size_t)align, (size_t)bytes);
#else
    void* p = nullptr;
    return posix_memalign(&p, (size_t)align, (size_t)bytes) == 0 ? p : nullptr;
#endif
}

static void host_free(void* p) {
    if (!p) return;
#if defined(_WIN32)
    os::aligned_free(p);
#else
    std::free(p);
#endif
}

/* ------------------------------------------------------------------ residency */
void Residency::init(const Program& prog) {
    slot_.assign(prog.weights.size(), WeightSlot{});
    noted_.assign(prog.weights.size(), 0);
    aliases_.assign(prog.weights.size(), {});
    alias_off_.assign(prog.weights.size(), 0);
    for (rad_weight w = 1; (size_t)w < prog.weights.size(); ++w) {
        const WeightInfo& wi = prog.weights[w];
        if (wi.alias_of > 0 && wi.alias_of < prog.weights.size()) {
            aliases_[wi.alias_of].push_back(w);
            alias_off_[w] = wi.alias_byte_off;
        }
    }
    changed_.clear();
    ++epoch_;
}

/* The generation bump is the whole staleness protocol, with no lock: at this point both copies of
 * the bytes are valid (the mover wrote a shadow slot and has not freed the old one), so a reader
 * on either side of the write names correct bytes. The quarantine keeps that true. Why both
 * writers bump: mover.h. */
void Residency::begin_transfer(rad_weight w, void* ptr, RadEvent ready) {
    if ((size_t)w >= slot_.size()) return;
    slot_[w].ptr = ptr;
    slot_[w].ready = ready;
    ++slot_[w].generation;
    note(w);
    for (rad_weight aw : aliases_[w]) {
        slot_[aw].ptr = ptr ? (char*)ptr + alias_off_[aw] : nullptr;
        slot_[aw].ready = ready;
        ++slot_[aw].generation;
        note(aw);
    }
    ++epoch_;
}

void Residency::settle(rad_weight w) {
    if ((size_t)w >= slot_.size()) return;
    slot_[w].ready = nullptr;
    for (rad_weight aw : aliases_[w]) slot_[aw].ready = nullptr;
    ++epoch_;
}

/* ------------------------------------------------------------------ failed device calls */
/* Brilliance (0.4.0; the 11:03 launch failure of 2026-12-05, two Flash-Next loads at once, came out
 * of rank 0's idle lent-slot fill as a bare "device error", naming no call). A failed device call
 * of the mover's is named here: where (the idle fill or a step's swaps), the call, its arguments
 * and the device layer's own reason (rad_dev_last_error: the HIP call and its error). Logged only
 * on a failure, so the step path costs nothing; returns `st`. */
namespace {

int mover_dev_fail(int st, bool idle, const char* call, const std::string& args) {
    if (st >= 0) return st;
    const char* why = rad_dev_last_error();
    RAD_ERR("mover%s: %s(%s) -> %s%s%s", idle ? " (idle lent-slot fill)" : "", call, args.c_str(),
            rad_strerror(st), why && *why ? ": " : "", why && *why ? why : "");
    return st;
}

/* A copy list in a line: its length and bytes, its first and last segment. */
std::string seg_args(const RadCopySeg* segs, size_t n, RadStream s) {
    int64_t total = 0;
    for (size_t i = 0; i < n; ++i) total += segs[i].bytes;
    std::string a = fmt("%zu segment(s), %s, stream %p", n, humanb(total).c_str(), (void*)s);
    if (n > 0)
        a += fmt("; first %p <- %p, %lld bytes", segs[0].dst, segs[0].src, (long long)segs[0].bytes);
    if (n > 1)
        a += fmt("; last %p <- %p, %lld bytes", segs[n - 1].dst, segs[n - 1].src,
                 (long long)segs[n - 1].bytes);
    return a;
}

const char* move_kind_name(int k) {
    static const char* const names[] = { "promote", "demote", "stage", "release", "drop",
                                         "migrate", "admit", "evict", "deposit" };
    return k >= 0 && k < (int)(sizeof(names) / sizeof(names[0])) ? names[k] : "?";
}

}  /* namespace */

/* ------------------------------------------------------------------ read-only expert pools */
const char* host_pools_readonly_refusal(const Plan& plan, bool copyless_residents) {
    if (plan.dynamic)
        return "a dynamic plan, whose mover rewrites pool slots while serving";
    if (copyless_residents)
        return "--copyless-residents, whose host copies the cards write into pool slots";
    if (plan.file_stage_vram > 0 || plan.ram_units > 0)
        return "the file tier, whose reads deposit experts into pool slots while serving";
    for (const MoveUnit& mu : plan.units)
        if (mu.tier == Tier::SSD)
            return "the file tier, whose reads deposit experts into pool slots while serving";
    return nullptr;
}

/* ------------------------------------------------------------------ the mover */
namespace {

/* Lists the prefetch DMA queue may hold before a mover batch goes to the compute stream instead:
 * a soft limit that keeps the ring from filling. The hard one is RAD_XP_NO_WAIT, which refuses a
 * list the ring has no room for. */
constexpr int64_t kDmaBehindMax = 3584;

/* The largest gap a run reads through instead of starting another pread. A routed layer's
 * weights sit together in the container, each on RAD_ALIGN_UNIT, so a gap between two file-tier
 * weights is either alignment padding (cheaper to read than a second pread) or units on another
 * tier (megabytes read for nothing). 256 KiB is above every padding and below every expert this
 * engine serves. */
constexpr int64_t kReadThrough = (int64_t)256 << 10;

/* Quantises heat into 0.05-wide tie-break bands for frontier/recall-edge ordering. */
inline int64_t heat_band(float h) { return (int64_t)std::floor((double)h * 20.0); }

const char* lender_name(int lender) {
    return lender == Mover::kLendKV ? "KV cache" : lender == Mover::kLendArena ? "activation arena"
                                                                               : "fleet's free VRAM";
}

char* align_down_ptr(char* p) {
    const uintptr_t v = (uintptr_t)p;
    return (char*)(v - v % (uintptr_t)RAD_ALIGN_UNIT);
}

template <class T, class Elem, class Get>
std::vector<T*> collect_unique_ptrs(const std::vector<Elem>& items, Get get) {
    std::vector<T*> out;
    for (const Elem& item : items) {
        T* p = get(item);
        if (p && std::find(out.begin(), out.end(), p) == out.end()) out.push_back(p);
    }
    return out;
}

}  /* namespace */

Mover::~Mover() {
    /* BRT M1: the dump's path and identity were built at enable; write_tsv neither allocates
     * nor throws, and the counters are plain copies, so nothing here can throw. */
    if (xtrace_own_ && xtrace_ == xtrace_own_.get() && !xtrace_path_.empty()) {
        xtrace_info_.now = xtrace_counters();
        xtrace_info_.have_counters = true;
        const int rc = xtrace_own_->write_tsv(xtrace_path_.c_str(), &xtrace_info_);
        if (rc != 0)
            RAD_WARN("mover: could not write the residency trace to %s (%s)", xtrace_path_.c_str(),
                     rc == -2 ? "it exists; not overwritten" : "I/O error");
    }
    /* Copies still queued (never issued) may point into memory ~Engine has already released;
     * nothing reads their results once the mover is gone. Drop them, then drain what was already
     * issued. When sharing the compute stream, the engine detaches the mover first
     * (detach_compute); a mover still attached here drains it now without destroying it. */
    move_segs_.clear();
    move_recs_.clear();
    if (stage_stream_) {
        const int sr = rad_stream_sync(stage_stream_);
        rad_stream_destroy(stage_stream_);
        stage_stream_ = nullptr;
        if (sr < 0)
            fatal("mover: refusing to free its memory after its staging copies did not drain (%s)",
                  rad_dev_last_error());
    }
    if (mover_) {
        int rc = dma_wait_on_stream();
        if (const int sr = rad_stream_sync(mover_); rc >= 0) rc = sr;
        if (rc < 0)
            fatal("mover: refusing to free its memory after its copies did not drain (%s)",
                  rad_dev_last_error());
        if (!mover_shared_) rad_stream_destroy(mover_);
    }
    for (Move& m : moves_) if (m.ev) rad_event_destroy(m.ev);
    for (RadEvent e : lead_) if (e) rad_event_destroy(e);
    for (RadEvent e : win_ev_) if (e) rad_event_destroy(e);
    if (stage_read_) rad_event_destroy(stage_read_);
    if (gate_) rad_event_destroy(gate_);
    if (wb_) rad_event_destroy(wb_);
    /* Only what this object allocated; a Pool reservation belongs to the Pool. */
    if (owns_memory_) {
        for (ByteArena* ar : arenas())
            if (ar->base) rad_dev_free(ar->base, RAD_MEM_DEVICE);
        for (HostArena* har : host_arenas())
            if (har->base) rad_dev_free(har->base, RAD_MEM_HOST_PINNED);
        for (ClassPools& c : pools_) {
            if (c.slab_base) rad_dev_free(c.slab_base, RAD_MEM_DEVICE);
            if (c.pool_base) rad_dev_free(c.pool_base, RAD_MEM_HOST_PINNED);
        }
        if (static_vram_) rad_dev_free(static_vram_, RAD_MEM_DEVICE);
        if (stage_) rad_dev_free(stage_, RAD_MEM_HOST_PINNED);
        if (file_vram_) rad_dev_free(file_vram_, RAD_MEM_DEVICE);
        if (windows_) rad_dev_free(windows_, RAD_MEM_HOST_PINNED);
        if (zero_region_) rad_dev_free(zero_region_, RAD_MEM_HOST_PINNED);
    }
    /* The pageable region is always ours: Pools has no pageable pool, since pageable memory is
     * not a device-visible budget and nothing else contends for it. */
    if (pageable_) rad_dev_free(pageable_, RAD_MEM_HOST);
    /* Brilliance: the RAM store and the relayout inputs are ordinary host memory of our own. */
#if defined(_WIN32)
    if (backing_) {
        backing_->free_store(ram_);
        ram_bytes_ = 0;
        ram_at_.clear();
        for (size_t i = 0; i < relay_in_.size(); ++i)
            backing_->free_input(static_cast<int>(i), relay_in_[i].p, relay_in_[i].cap);
        relay_in_.clear();
        backing_->detach_mover();
        backing_ = nullptr;
    } else
#endif
    {
        host_free(ram_);
        for (RelayIn& in : relay_in_) host_free(in.p);
    }
}

/* The one place the mover asks for memory. Device and pinned memory come out of the resolved
 * budgets (spec §6); the direct allocation is for the placement test, which runs without a Pools
 * (init() warns). */
void* Mover::reserve(const char* what, int64_t bytes, int kind, bool readonly) {
    if (bytes <= 0) return nullptr;
    if (budget_) {
        Pool& p = kind == RAD_MEM_DEVICE                         ? budget_->weights()
                  : readonly && budget_->host_readonly().bytes() > 0 ? budget_->host_readonly()
                                                                     : budget_->host_pinned();
        return p.reserve(what, bytes, RAD_ALIGN_UNIT);
    }
    owns_memory_ = true;
    return rad_dev_alloc(bytes, kind);
}

int Mover::init(const Program& prog, const Plan& plan, const MoverConfig& cfg, Pools* budget) {
#if defined(_WIN32)
    if (file_.owner_) {
        // No workers exist during first initialization. A duplicate start
        // refuses without closing the first start's live handle.
        if (!file_.owner_->receipt_.start(plan.rank, plan.world_size)) {
            if (backing_) backing_->fail_start();
            return RAD_E_STATE;
        }
        if (backing_ && !backing_->start(plan.rank, plan.world_size, plan.ram_bytes)) {
            file_.owner_->receipt_.refuse();
            return RAD_E_STATE;
        }
        struct Pending {
            FileTier& file;
            brl::brt::RankBacking* backing;
            bool accepted = false;
            ~Pending() {
                if (!accepted) {
                    file.close();
                    if (backing) backing->fail_start();
                }
            }
        } pending{file_, backing_};
        const int rc = init_impl(prog, plan, cfg, budget);
        if (rc < 0) return rc;
        if (!file_.check_reader(true)) return RAD_E_IO;
        if (backing_ && !backing_->init_ready(relay_threads_)) {
            file_.owner_->receipt_.refuse();
            return RAD_E_STATE;
        }
        pending.accepted = true;
        return RAD_OK;
    }
    if (backing_) {
        backing_->fail_start();
        return RAD_E_STATE;
    }
#endif
    return init_impl(prog, plan, cfg, budget);
}

int Mover::init_impl(const Program& prog, const Plan& plan, const MoverConfig& cfg, Pools* budget) {
    prog_ = &prog;
    plan_ = &plan;
    cfg_ = cfg;
    budget_ = budget;
    stats_ = MoverCounters{};
    protect_ = false;
    no_deposits_ = false;   /* BRT M2 control: a new layout starts with deposits on */
    prot_ = ProtectCounters{};
    seeded_ = false;   /* BRT M2: a new layout's funded host copies are empty until seeded */
    if (!budget_)
        RAD_WARN("mover: no Pools given; allocating the slab and host pool directly (test only)");

    unit_.assign(plan.units.size(), UnitState{});
    copying_.assign(plan.units.size(), 0);
    pool_layer_.assign(plan.classes.size(), {});
    donors_.assign(plan.classes.size(), DonorRank{});
    n_layers_ = 0;
    for (const MoveUnit& mu : plan.units) n_layers_ = std::max(n_layers_, mu.layer + 1);
    fill_added_.assign((size_t)n_layers_ + 1, 0);
    fill_by_layer_.assign((size_t)n_layers_ + 1, {});
    pending_inv_.clear();
    inv_overflow_ = false;
    pools_.clear();
    pools_.resize(plan.classes.size());
    demand_mean_ = 0.0f;
    demand_mean_by_class_.assign(plan.classes.size(), 0.0f);
    turn_boost_ = 0;

    /* ---- how many slots each class needs, counted before anything is allocated ------------- */
    std::vector<int64_t> n_slab(plan.classes.size(), 0), n_pool(plan.classes.size(), 0);
    int64_t static_need = 0, pageable_need = 0;
    for (size_t u = 0; u < plan.units.size(); ++u) {
        const MoveUnit& mu = plan.units[u];
        UnitState& us = unit_[u];
        us.tier = mu.tier;
        us.site = mu.site;
        us.klass = mu.slab_class;
        us.bytes = mu.bytes;
        if (mu.slab_class < 0) continue;
        if (mu.tier == Tier::VRAM && mu.slab_slot >= 0) {
            n_slab[(size_t)mu.slab_class] = std::max(n_slab[(size_t)mu.slab_class],
                                                     (int64_t)mu.slab_slot + 1);
            /* Copyless-resident model (--copyless-residents): only a FUNDED copy claims a pool
             * slot (MoveUnit::copy, set by the planner); an unfunded resident keeps full
             * residency without a slot, and seed_host_copies / the classic demote path key on
             * this same predicate. Classic model (off): only non-resident (HostPinned) units
             * get a pool slot below. The planner sets the flags and the mover counts slots from
             * them, so the two cannot drift into a weights-pool overrun. */
            if (cfg_.copyless_residents && mu.copy) {
                us.pool_slot = n_pool[(size_t)mu.slab_class]++;
                pool_layer_[(size_t)mu.slab_class].push_back(mu.layer);
            }
        } else if (mu.tier == Tier::VRAM) {
            us.static_off = align_up(static_need, RAD_ALIGN_UNIT);
            static_need = us.static_off + mu.bytes;
        } else if (mu.tier == Tier::HostPinned) {
            us.pool_slot = n_pool[(size_t)mu.slab_class]++;
            pool_layer_[(size_t)mu.slab_class].push_back(mu.layer);
        } else if (mu.tier == Tier::HostPageable) {
            us.static_off = align_up(pageable_need, RAD_ALIGN_UNIT);
            pageable_need = us.static_off + mu.bytes;
        }
    }

    /* Brilliance (0.4.0, GitHub #5): a host pool Pools::configure deferred (a static plan with
     * --host-pool-noncoherent on) is allocated here, now that the expert pools' size is known: the
     * pools in read-only memory when nothing writes their slots after the load
     * (host_pools_readonly_refusal), the rest, or the whole pool otherwise, coherent as before. A
     * static plan's pools are exactly n_pool slots a class (no spare slots below). The sizes are
     * the reservations' below, each rounded to the unit as Pool::reserve aligns them. */
    bool ro_pools = false;
    if (budget_ && budget_->host_deferred()) {
        const char* why = host_pools_readonly_refusal(plan, cfg_.copyless_residents);
        int64_t ro_need = 0;
        if (!why)
            for (size_t c = 0; c < plan.classes.size(); ++c)
                if (n_pool[c] > 0)
                    ro_need += align_up(n_pool[c] * plan.classes[c].stride, RAD_ALIGN_UNIT);
        if (!why && ro_need <= 0) why = "no expert is pooled";
        if (!why && ro_need > budget_->host_pinned().bytes())
            why = "the expert pools are larger than the host pool";
        const int rc = budget_->place_host(why ? 0 : ro_need);
        if (rc < 0) {
            RAD_ERR("mover: no pinned host memory for the host pool (the refusal is above)");
            return rc;
        }
        ro_pools = budget_->host_readonly().bytes() > 0;
        if (why) RAD_INFO("%s; not split: %s", budget_->host_line().c_str(), why);
        else     RAD_INFO("%s", budget_->host_line().c_str());
    }

    /* Spare pinned host pool bytes past what every class initially holds become free slots on
     * movable classes, so initial-VRAM donors can demote under active loans without starving the
     * pool or bouncing off donor_slot. */
    int64_t spare_host = 0;
    if (budget_ && plan.dynamic) {
        int64_t planned_pool = 0;
        for (size_t c = 0; c < plan.classes.size(); ++c)
            if (n_pool[c] > 0)
                planned_pool += align_up(n_pool[c] * plan.classes[c].stride, RAD_ALIGN_UNIT);
        /* Subtract pinned host buffers that init() allocates below for the file tier (stage_,
         * windows_, zero_region_) so extra_pool never starves --weights-disk-tier. */
        int64_t widest_ssd = 0;
        for (const MoveUnit& mu : plan.units) {
            if (mu.tier != Tier::SSD || mu.slab_class < 0 ||
                (size_t)mu.slab_class >= plan.classes.size())
                continue;
            widest_ssd = std::max(widest_ssd, plan.classes[(size_t)mu.slab_class].stride);
        }
        const int64_t stage_stride = FileTier::direct_align(widest_ssd);
        if (cfg.stage_slots > 0 && stage_stride > 0)
            planned_pool += align_up((int64_t)cfg.stage_slots * stage_stride, RAD_ALIGN_UNIT);
        if (plan.file_stage_vram > 0) {
            planned_pool += align_up((int64_t)RAD_PLACE_FILE_WINDOWS * RAD_PLACE_FILE_WINDOW_BYTES,
                                     RAD_ALIGN_UNIT);
            planned_pool += align_up((int64_t)file_zero_bytes(), RAD_ALIGN_UNIT);
        }
        /* planned_pool already includes the actual file-tier stage slots, read windows, and zero
         * region added above; subtracting plan.file_stage_reserve again would double-count it. */
        spare_host = std::max<int64_t>(0, budget_->host_pinned().avail() - planned_pool -
                                              RAD_ALIGN_UNIT);
    }

    /* ---- Two-frontier opposing-ends arena per pooled expert kind ---------------------------- */
    std::map<int, std::shared_ptr<ByteArena>> arena_by_kind;
    std::map<int, std::shared_ptr<HostArena>> host_arena_by_kind;
    std::vector<int> arena_side(plan.classes.size(), -1);
    {
        std::map<int, std::vector<size_t>> by_kind;
        for (size_t c = 0; c < plan.classes.size(); ++c)
            if (plan.classes[c].pooled) by_kind[plan.classes[c].kind].push_back(c);

        for (auto& [kind, cls] : by_kind) {
            if (cls.size() != 2) {
                RAD_ERR("mover: pooled kind %d has %zu size classes; opposing-ends arena packs exactly two",
                        kind, cls.size());
                return RAD_E_INVAL;
            }
            /* Side 0 = smaller stride (e.g. 3-bit, left edge); Side 1 = larger stride (4-bit, right). */
            if (plan.classes[cls[0]].stride > plan.classes[cls[1]].stride)
                std::swap(cls[0], cls[1]);
            const size_t c0 = cls[0], c1 = cls[1];
            const SlabClass& sc0 = plan.classes[c0];
            const SlabClass& sc1 = plan.classes[c1];
            arena_side[c0] = 0;
            arena_side[c1] = 1;

            int64_t exact = 0, need = 0, total_res = 0;
            for (size_t c : cls) {
                const SlabClass& sc = plan.classes[c];
                const int64_t sh = plan.dynamic ? sc.n_shadow : 0;
                exact += (n_slab[c] + sh + sc.n_stage) * sc.stride;
                need  += (n_slab[c] + sc.n_stage) * sc.stride;
                total_res += n_slab[c];
            }
            int64_t room = INT64_MAX;
            if (budget_) {
                room = budget_->weights().avail() - align_up(static_need, RAD_ALIGN_UNIT) -
                       align_up(plan.file_stage_vram, RAD_ALIGN_UNIT) - RAD_ALIGN_UNIT;
                for (size_t c = 0; c < plan.classes.size(); ++c) {
                    const SlabClass& sc = plan.classes[c];
                    if (sc.pooled) continue;
                    const int64_t sh = plan.dynamic ? sc.n_shadow : 0;
                    const int64_t sl = n_slab[c] + sh + sc.n_stage;
                    if (sl > 0) room -= align_up(sl * sc.stride + RAD_ALIGN_UNIT, RAD_ALIGN_UNIT);
                }
                if (room < 0) room = 0;
            }
            const int64_t own = std::min(exact, room);
            if (own < need) {
                RAD_ERR("mover: pooled expert arena needs %s for residents+staging, budget leaves %s",
                        humanb(need).c_str(),
                        room == INT64_MAX ? "unbounded" : humanb(room).c_str());
                return RAD_E_NOMEM;
            }
            auto ar = std::make_shared<ByteArena>();
            ar->widest = std::max(sc0.stride, sc1.stride);
            ar->own_bytes = own;
            ar->klass[0] = (int)c0;
            ar->klass[1] = (int)c1;

            /* One shared shadow runway (held once for both classes instead of twice): full
             * RAD_PLACE_SHADOW_SLOTS widest slots so recalls never leave the arena starved. */
            const int64_t sh_slots =
                plan.dynamic
                    ? std::min<int64_t>(RAD_PLACE_SHADOW_SLOTS,
                                        std::max<int64_t>(1, total_res / 4))
                    : 0;
            int64_t mid_sh = sh_slots * ar->widest;
            if (own - need < mid_sh) mid_sh = own - need;
            ar->mid_shadow = mid_sh;
            /* Match one class's turnover ceiling (RAD_PLACE_TURNOVER_SLOTS widest = half of
             * two unpooled classes' 2x turnover), capped at 320 MiB/rank so large unsharded
             * experts on 16 GB cards never dump ~1 GiB of hot lent experts on a transient burst
             * while sharded experts on 32 GB cards still get the full 160-slot ceiling. */
            const int64_t max_turn_bytes =
                std::min<int64_t>(RAD_PLACE_TURNOVER_SLOTS * ar->widest, (int64_t)320 << 20);
            const int64_t turn_cap_slots =
                cfg.copyless_residents
                    ? sh_slots
                    : std::min<int64_t>(std::max(cfg.turnover_slots, 0),
                                        std::max<int64_t>(sh_slots, max_turn_bytes / ar->widest));
            ar->turn_max = plan.dynamic ? turn_cap_slots * ar->widest : 0;
            const int64_t floor_slots = std::min<int64_t>(
                turn_cap_slots, std::max<int64_t>(cfg.turnover_floor / 2, 8));
            ar->turn_now = cfg.turnover_adaptive ? floor_slots * ar->widest : ar->turn_max;

            /* Optimal low-waste lent strip width in [2*widest, 6*widest] minimizing max waste
             * across both strides to keep lent-strip rounding waste low. */
            const int64_t lo_seg = 2 * ar->widest;
            const int64_t hi_seg = 6 * ar->widest;
            int64_t best_seg = align_up(lo_seg, RAD_ALIGN_UNIT);
            double best_waste = 1.0;
            auto try_seg = [&](int64_t raw) {
                const int64_t seg = align_up(raw, RAD_ALIGN_UNIT);
                if (seg < lo_seg || seg > hi_seg) return;
                const double w0 = (double)(seg % sc0.stride) / (double)seg;
                const double w1 = (double)(seg % sc1.stride) / (double)seg;
                const double w = std::max(w0, w1);
                if (w < best_waste - 1e-6 || (std::fabs(w - best_waste) <= 1e-6 && seg < best_seg)) {
                    best_waste = w;
                    best_seg = seg;
                }
            };
            for (int m = 1; m <= 8; ++m) {
                try_seg((int64_t)m * sc0.stride);
                try_seg((int64_t)m * sc1.stride);
            }
            ar->seg_bytes = best_seg;

            ar->base = (char*)reserve("expert arena", own + RAD_ALIGN_UNIT, RAD_MEM_DEVICE);
            if (!ar->base) {
                RAD_ERR("mover: no VRAM for two-frontier expert arena of %s", humanb(own).c_str());
                return RAD_E_NOMEM;
            }
            arena_by_kind[kind] = ar;
            RAD_INFO("mover: two-frontier expert arena %s: side0 %s (%lld res, %s) <- mid %s "
                     "(shadow %s) -> side1 %s (%lld res, %s); lent strip %s (max waste %.2f%%)",
                     humanb(own).c_str(), sc0.name.c_str(), (long long)n_slab[c0],
                     humanb(sc0.stride).c_str(), humanb(own - need).c_str(),
                     humanb(ar->mid_shadow).c_str(), sc1.name.c_str(), (long long)n_slab[c1],
                     humanb(sc1.stride).c_str(), humanb(ar->seg_bytes).c_str(),
                     best_waste * 100.0);

            /* Symmetric two-frontier pinned host arena for this pooled kind: side 0 packs right
             * from `base`, side 1 packs left from `base + own_bytes`. Any spare_host becomes
             * shared host middle buffer, and cross-class swaps self-fund in host RAM even when
             * spare_host == 0 or one side started with 0 host slots. */
            const int64_t host_need = n_pool[c0] * sc0.stride + n_pool[c1] * sc1.stride;
            const int64_t host_max_extra = n_slab[c0] * sc0.stride + n_slab[c1] * sc1.stride;
            const int64_t host_extra = plan.dynamic
                                           ? std::min<int64_t>(host_max_extra, spare_host)
                                           : 0;
            const int64_t host_own = host_need + host_extra;
            auto har = std::make_shared<HostArena>();
            har->widest = ar->widest;
            har->own_bytes = host_own;
            har->klass[0] = (int)c0;
            har->klass[1] = (int)c1;
            if (host_own > 0) {
                har->base = (char*)reserve("expert host arena", host_own, RAD_MEM_HOST_PINNED);
                if (!har->base) {
                    RAD_ERR("mover: no pinned host memory for two-frontier expert host arena (%s)",
                            humanb(host_own).c_str());
                    return RAD_E_NOMEM;
                }
                har->dev = (char*)rad_dev_device_ptr(har->base);
                if (!har->dev) {
                    RAD_WARN("mover: the expert host arena has no device address; zero-copy would fault");
                    har->dev = har->base;
                }
                const int64_t used_extra = std::max<int64_t>(0, host_own - host_need);
                spare_host = std::max<int64_t>(0, spare_host - used_extra - RAD_ALIGN_UNIT);
            }
            host_arena_by_kind[kind] = har;
            RAD_INFO("mover: two-frontier host arena %s: side0 %lld + side1 %lld pooled slots, "
                     "shared host middle %s",
                     humanb(host_own).c_str(), (long long)n_pool[c0], (long long)n_pool[c1],
                     humanb(std::max<int64_t>(0, host_own - host_need)).c_str());
        }
    }

    /* ---- allocate ------------------------------------------------------------------------- */
    int64_t total_shadow = 0, total_turn = 0, total_slab = 0, total_pool = 0;
    for (size_t c = 0; c < plan.classes.size(); ++c) {
        const SlabClass& sc = plan.classes[c];
        ClassPools& cp = pools_[c];
        cp.stride = sc.stride;

        if (sc.pooled) {
            auto ar = arena_by_kind[sc.kind];
            const int side = arena_side[c];
            const bool reserve_stage = plan.dynamic && sc.movable && sc.n_stage > 0;
            const int64_t own_cap = sc.stride > 0 ? ar->own_bytes / sc.stride : 0;
            const int64_t n_init = n_slab[c] + sc.n_stage;
            cp.arena = ar;
            cp.arena_side = side;
            cp.own_cap = own_cap;
            cp.n_own = n_init;
            cp.n_floor = sc.n_stage;          /* residents float freely across the arena */
            cp.n_fixed = own_cap;             /* segment 0 is [0, own_cap); flex is >= own_cap */
            cp.n_work = 0;                    /* shared middle buffer replaces per-class n_work */
            cp.n_turn = 0;
            cp.turn_now = 0;
            cp.strip_idx.assign(1, -1);
            cp.slab.init(n_init, sc.stride, own_cap);
            ar->used[side] = n_init * sc.stride;
            if (reserve_stage) {
                cp.layer_stage_slots.reserve((size_t)sc.n_stage);
                for (int64_t s = n_slab[c]; s < n_init; ++s) cp.layer_stage_slots.push_back(s);
                cp.n_floor = n_init;          /* staging slots pinned until end of stage range */
            }
            total_slab += n_init;
            if (side == 0) {
                const int64_t min_s = std::max<int64_t>(1, sc.stride);
                total_shadow += ar->mid_shadow / min_s;
                total_turn   += ar->turn_max / min_s;
            }
            auto har = host_arena_by_kind[sc.kind];
            cp.host_arena = har;
            cp.pool_own_cap = (har && sc.stride > 0) ? har->own_bytes / sc.stride : 0;
            cp.p_own = n_pool[c];
            total_pool += n_pool[c];
            cp.pool.init(n_pool[c], sc.stride, cp.pool_own_cap);
            if (har) har->used[side] = n_pool[c] * sc.stride;
            continue;
        }

        /* Shadow slots follow the resident ones, so resident indices do not depend on the engine;
         * a static plan has none. Use the plan's count, which the planner budgeted. */
        const int64_t shadow = plan.dynamic ? sc.n_shadow : 0;
        /* In a movable class under a dynamic plan, staging slots are dedicated to LayerStager
         * (never placed in `cp.slab`'s free list) so dynamic promotions/fills can never alias
         * them. In a non-movable class (pure layer_offload), they start in `cp.slab` so exact
         * prefetch (`prefetch_to_op`) can take them, and `reserve_layer_stage()` claims them out
         * of `cp.slab` when LayerStager is active. */
        const bool reserve_stage = plan.dynamic && sc.movable && sc.n_stage > 0;
        const int64_t slab_slots = n_slab[c] + shadow + sc.n_stage;
        const int64_t free_end = reserve_stage ? (slab_slots - sc.n_stage) : slab_slots;
        /* Flex slots are added later by lend_from(), once the lender's memory is carved. */
        cp.n_fixed = slab_slots;
        cp.n_work = reserve_stage ? shadow : (shadow + sc.n_stage);
        /* Copyless-resident drops hold a slot ~1 step (no copy in flight, freed at the next
         * retire), not the ~3 steps a D2H demotion does, so the turnover free slots are sized
         * 1x shadow instead of RAD_PLACE_TURNOVER_SLOTS/SHADOW (5x). The rest is filled with
         * residents, raising the hit rate. Classic model keeps the 3-step sizing. */
        const int64_t turn_cap = cfg.copyless_residents
                                     ? shadow
                                     : shadow * RAD_PLACE_TURNOVER_SLOTS / std::max(cfg.shadow_ref, 1);
        cp.n_turn = std::min<int64_t>(std::max(cfg.turnover_slots, 0), turn_cap);
        /* Under MoverConfig::turnover_adaptive the kept-free count starts at its floor: a fresh
         * placement fills what it can at once, and the first burst of swaps lands in the shadow
         * slots and these while balance() frees the rest. */
        cp.turn_now = cfg.turnover_adaptive
                          ? std::min<int64_t>(cp.n_turn, std::max(cfg.turnover_floor, 0))
                          : cp.n_turn;
        total_turn += cp.n_turn;
        cp.slab.init(slab_slots, sc.stride);
        total_slab += slab_slots;
        int64_t extra_pool = 0;
        if (plan.dynamic && sc.movable && n_pool[c] > 0 && spare_host >= sc.stride) {
            extra_pool = std::min<int64_t>(n_slab[c], spare_host / sc.stride);
            spare_host = std::max<int64_t>(0, spare_host - extra_pool * sc.stride - RAD_ALIGN_UNIT);
        }
        const int64_t pool_slots = n_pool[c] + extra_pool;
        total_pool += pool_slots;
        if (slab_slots > 0) {
            /* Tail padding: a kernel assembling a packed code window from a wide read may read a
             * few bytes past the last slot; without padding that runs off the allocation and
             * faults the card. */
            cp.slab_base = reserve(sc.name.c_str(), slab_slots * sc.stride + RAD_ALIGN_UNIT,
                                   RAD_MEM_DEVICE);
            if (!cp.slab_base) {
                RAD_ERR("mover: no VRAM for the '%s' slab: %lld slots of %s",
                        sc.name.c_str(), (long long)slab_slots, humanb(sc.stride).c_str());
                return RAD_E_NOMEM;
            }
        }
        for (int64_t s = n_slab[c]; s < free_end; ++s) cp.slab.add_free(s);
        if (reserve_stage) {
            cp.layer_stage_slots.reserve((size_t)sc.n_stage);
            for (int64_t s = free_end; s < slab_slots; ++s) cp.layer_stage_slots.push_back(s);
        }
        total_shadow += shadow + sc.n_stage;

        cp.pool.init(pool_slots, sc.stride);
        if (pool_slots > 0) {
            cp.pool_base = reserve(sc.name.c_str(), pool_slots * sc.stride, RAD_MEM_HOST_PINNED,
                                   ro_pools);
            if (!cp.pool_base) {
                RAD_ERR("mover: no pinned host memory for the '%s' pool: %lld slots of %s",
                        sc.name.c_str(), (long long)pool_slots, humanb(sc.stride).c_str());
                return RAD_E_NOMEM;
            }
            /* The pool's base as the card addresses it (equal to the host address on a unified
             * backend). Without one there is no zero-copy tier. */
            cp.pool_dev = rad_dev_device_ptr(cp.pool_base);
            /* Warned, not refused: a pool nothing zero-copies out of is not an error. The host
             * pointer is valid on the device only where the two coincide. A deployment's pool is
             * RAD_MEM_HOST_MAPPED (core/mem/pools.cpp), so this fires only on the test path. */
            if (!cp.pool_dev) {
                RAD_WARN("mover: the '%s' host pool has no device address; a kernel reading it "
                         "zero-copy would fault", sc.name.c_str());
                cp.pool_dev = cp.pool_base;
            }
        }
        for (int64_t g = n_pool[c]; g < pool_slots; ++g) cp.pool.add_free(g);
        /* The pool free list starts empty: every pooled unit occupies its slot. The engine primes
         * off the shadow slots and then alternates, a promotion freeing the pool slot a demotion
         * needs.
         *
         * Nothing is memset; the load phase writes every weight. rad_memset_async on
         * RAD_MEM_HOST fails on a real card but succeeds on the host backend, so use std::memset
         * if a host buffer ever needs clearing. The pool's cache cycle takes slots
         * on demand: a deposit with no free slot relabels the coldest idle unit back to the
         * file tier, copyless. */
    }

    if (static_need > 0) {
        static_vram_ = reserve("static weights", static_need, RAD_MEM_DEVICE);
        if (!static_vram_) {
            /* Log the budget arithmetic too: the slab, with its shadow and staging slots, was
             * reserved first, so this failure means the budget covered the resident set but not
             * the static weights beside it. */
            if (budget_)
                RAD_ERR("mover: the weight budget is %s and the slab already took %s of it, "
                        "leaving %s",
                        humanb(budget_->weights().bytes()).c_str(),
                        humanb(budget_->weights().used()).c_str(),
                        humanb(budget_->weights().avail()).c_str());
            RAD_ERR("mover: no VRAM for the %s of statically placed weights",
                    humanb(static_need).c_str());
            return RAD_E_NOMEM;
        }
        static_bytes_ = static_need;
    }
    if (pageable_need > 0) {
#if defined(_WIN32)
        if (backing_) {
            backing_->refuse_untracked();
            return RAD_E_STATE;
        }
#endif
        pageable_ = rad_dev_alloc(pageable_need, RAD_MEM_HOST);
        if (!pageable_) {
            RAD_ERR("mover: no pageable host memory for %s of weights",
                    humanb(pageable_need).c_str());
            return RAD_E_NOMEM;
        }
        pageable_bytes_ = pageable_need;
    }

    /* ---- the file tier -------------------------------------------------------------------- */
    bool want_file = false;
    for (const MoveUnit& mu : plan.units) if (mu.tier == Tier::SSD) want_file = true;
    if (want_file) {
        if (cfg_.container_path.empty()) {
            RAD_ERR("mover: the plan puts weights on the file tier but no container path was "
                    "given");
            return RAD_E_INVAL;
        }
        RAD_TRY(file_.open(cfg_.container_path));
        /* Brilliance: threads that relay planes or copy held experts into a read window. Half the
         * cores, at most eight: two ranks fill windows at once, and the copies out of a window
         * pace a step as much as the fill. */
        const unsigned hw = std::thread::hardware_concurrency();
        relay_threads_ = (int)std::max(1u, std::min(8u, hw / 2));
        /* Staging slots are sized by the widest unit actually on the file tier, not the widest
         * class. The widest class is usually the embedding table (gigabytes, and never on the
         * file tier), and sizing on it would reserve pinned memory for a weight that never
         * arrives, possibly failing the file tier for lack of memory. */
        int64_t widest = 0;
        for (const MoveUnit& mu : plan.units) {
            if (mu.tier != Tier::SSD || mu.slab_class < 0) continue;
            widest = std::max(widest, plan.classes[(size_t)mu.slab_class].stride);
        }
        stage_stride_ = FileTier::direct_align(widest);
        if (cfg_.stage_slots > 0 && stage_stride_ > 0) {
            stage_ = reserve("file-tier staging", (int64_t)cfg_.stage_slots * stage_stride_, RAD_MEM_HOST_PINNED);
            if (!stage_) {
                RAD_ERR("mover: no pinned memory for the file tier's %d staging slots of %s",
                        cfg_.stage_slots, humanb(stage_stride_).c_str());
                return RAD_E_NOMEM;
            }
        }
    }

    /* ---- the file stager's buffers ---------------------------------------------------------
     *
     * Exactly what the plan charged: two VRAM buffers from the weight budget and the read windows
     * from the host pool's file-staging reserve. The plan sizes them only when a routed unit is
     * on the file tier. */
    if (plan.file_stage_vram > 0) {
        if (!file_.ok()) {
            RAD_ERR("mover: the plan reads routed experts from the container and the file tier "
                    "did not open");
            return RAD_E_STATE;
        }
        file_vram_ = (char*)reserve("file-tier layer buffers", plan.file_stage_vram, RAD_MEM_DEVICE);
        if (!file_vram_) {
            RAD_ERR("mover: no VRAM for the two %s buffers a routed layer is read into from the "
                    "container", humanb(plan.file_layer_max).c_str());
            return RAD_E_NOMEM;
        }
        /* Two halves of what was charged, each at least the largest layer and aligned, so the
         * tail pad the plan added stays past the second buffer's end. */
        file_buf_bytes_ = (plan.file_stage_vram - RAD_ALIGN_UNIT) / 2 / RAD_ALIGN_UNIT * RAD_ALIGN_UNIT;
        if (file_buf_bytes_ < plan.file_layer_max) {
            RAD_ERR("mover: the plan charged %s for two file-tier layer buffers of %s",
                    humanb(plan.file_stage_vram).c_str(), humanb(plan.file_layer_max).c_str());
            return RAD_E_STATE;
        }
        if (plan.file_windows < (int64_t)RAD_PLACE_FILE_WINDOWS * RAD_PLACE_FILE_WINDOW_BYTES) {
            RAD_ERR("mover: the plan reads routed experts from the container but reserved no read "
                    "windows for them");
            return RAD_E_STATE;
        }
        windows_ = (char*)reserve("file-tier read windows",
                                  (int64_t)RAD_PLACE_FILE_WINDOWS * RAD_PLACE_FILE_WINDOW_BYTES,
                                  RAD_MEM_HOST_PINNED);
        if (!windows_) {
            RAD_ERR("mover: no pinned memory for the file tier's %d read windows of %s",
                    RAD_PLACE_FILE_WINDOWS, humanb(RAD_PLACE_FILE_WINDOW_BYTES).c_str());
            return RAD_E_NOMEM;
        }
        n_windows_ = RAD_PLACE_FILE_WINDOWS;

        /* A zeroed region the skipped units' table entries point at. A dead row that reads
         * through a dummy (a scale plane re-read, a dropped slot) sees zeros, which dequantise
         * finite -- pointing it at the staging buffer's base handed it real weight bytes whose
         * reinterpretation produced NaNs. Size to cover the widest file-tier routed weight (and
         * any alias offset) when host budget allows, and translate to a device-visible address. */
        int64_t want_zero = file_zero_bytes();
        std::vector<uint8_t> routed_w(prog.weights.size(), 0);
        for (const MoveUnit& mu : plan.units) {
            if (mu.access != RAD_ACCESS_CONDITIONAL) continue;
            for (rad_weight wi : mu.weights) {
                if (wi > 0 && (size_t)wi < prog.weights.size()) {
                    routed_w[wi] = 1;
                    want_zero = std::max(want_zero, align_up(prog.weights[wi].stored_bytes, RAD_ALIGN_UNIT));
                }
            }
        }
        for (rad_weight w = 1; (size_t)w < prog.weights.size(); ++w) {
            const WeightInfo& wi = prog.weights[w];
            if (wi.alias_of > 0 && wi.alias_of < routed_w.size() && routed_w[wi.alias_of])
                want_zero = std::max(want_zero, align_up(wi.alias_byte_off + wi.stored_bytes, RAD_ALIGN_UNIT));
        }
        int64_t zero_bytes = file_zero_bytes();
        if (want_zero > zero_bytes) {
            if (!budget_ || budget_->host_pinned().avail() >= want_zero)
                zero_bytes = want_zero;
            else
                RAD_WARN("mover: file-tier dummy region wants %s for widest weight/alias, "
                         "clamping to %s to fit host budget",
                         humanb(want_zero).c_str(), humanb(zero_bytes).c_str());
        }
        zero_region_ = (char*)reserve("file-tier dummy region", zero_bytes, RAD_MEM_HOST_PINNED);
        if (!zero_region_) {
            RAD_ERR("mover: no pinned memory for the file tier's dummy region");
            return RAD_E_NOMEM;
        }
        std::memset(zero_region_, 0, (size_t)zero_bytes);
        zero_region_dev_ = (char*)rad_dev_device_ptr(zero_region_);
        if (!zero_region_dev_) zero_region_dev_ = zero_region_;
    }

    /* ---- the file tier's cache cycle (stage_file_units) -------------------------------------
     *
     * The stager covers the plan's file-tier units from the start; it may cover more
     * (cover_file_units). Each layer's file-tier bytes start as the plan's, which the plan sized
     * the stager's buffers for. */
    file_ok_.assign(plan.units.size(), 0);
    layer_file_.assign((size_t)std::max(n_layers_, 1), 0);
    file_cap_ = file_buf_bytes_;
    for (size_t u = 0; u < plan.units.size(); ++u) {
        const MoveUnit& mu = plan.units[u];
        if (mu.tier != Tier::SSD || mu.access != RAD_ACCESS_CONDITIONAL) continue;
        file_ok_[u] = 1;
        if (mu.layer >= 0) layer_file_[(size_t)mu.layer] += align_up(mu.bytes, RAD_ALIGN_UNIT);
    }
    victims_.assign(plan.classes.size(), VictimRank{});

    /* ---- streams, events, move records ------------------------------------------------------ */
    RAD_TRY(rad_stream_create(&mover_, /*high_priority=*/0));
    /* Every event here is local: they order the mover's queue against this card's compute queue
     * and tell the host when a slot is free, and the host never reads the ordered bytes through
     * them. A copy out to host memory carries system scope on its own packets. */
    RAD_TRY(rad_event_create_local(&gate_));
    /* A window's event is waited on by the HOST, before the window is read into again. */
    win_ev_.assign((size_t)n_windows_, nullptr);
    win_rec_.assign((size_t)n_windows_, 0);
    for (RadEvent& e : win_ev_) RAD_TRY(rad_event_create_as(&e, RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT));

    const int lead = std::max(1, cfg_.max_lead_dispatches);
    lead_.assign((size_t)lead + 1, nullptr);
    for (RadEvent& e : lead_) RAD_TRY(rad_event_create_as(&e, RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT));

    /* Two records per free slot (shadow or turnover): a swap is two transfers, and with one
     * record per slot the demotion could never be in flight beside its promotion, so the resident
     * set would only grow. The floor lets a one-shadow plan still hold a swap. */
    const int64_t n_records = std::max<int64_t>(2 * (total_shadow + total_turn), 4);
    moves_.assign((size_t)n_records, Move{});
    for (Move& m : moves_)
        RAD_TRY(rad_event_create_as(&m.ev, RAD_EVENT_LOCAL | RAD_EVENT_ACQUIRE_SYSTEM));

    /* ---- publish the initial addresses ------------------------------------------------------ */
    res_.init(prog);
    for (int32_t u = 0; u < (int32_t)plan.units.size(); ++u) {
        unit_[(size_t)u].slab_slot = plan.units[(size_t)u].slab_slot;
        republish(u);
    }
    publish_gap();

    RAD_INFO("mover: %lld slab slots (%lld shadow, %s%lld more kept free out of a loan%s), %lld "
             "pinned pool slots, %s static vram%s",
             (long long)total_slab, (long long)total_shadow, cfg.turnover_adaptive ? "up to " : "",
             (long long)total_turn, cfg.turnover_adaptive ? " as swaps ask for them" : "",
             (long long)total_pool,
             humanb(static_bytes_).c_str(), file_.ok() ? ", file tier open" : "");
    /* BRT M1: opt-in diagnostic. A bad value or a refused bind leaves the trace off and the
     * load unchanged; it never fails init. */
    if (const char* n = std::getenv("BRILLIANCE_XTRACE_EVENTS"); n && *n) {
        size_t cap = 0;
        if (!ResidencyTrace::parse_count(n, &cap))
            RAD_WARN("mover: BRILLIANCE_XTRACE_EVENTS=%s is not a record count in 1..%llu; "
                     "residency trace off", n, (unsigned long long)ResidencyTrace::kMaxRecords);
        else if (enable_residency_trace(cap, plan_->rank) != RAD_OK)
            RAD_WARN("mover: residency trace refused (over its %llu MiB cap or out of memory); off",
                     (unsigned long long)(ResidencyTrace::kMaxBytes >> 20));
    }
    /* The pageable region is charged to no budget, so this is the only place it is reported. */
    if (pageable_bytes_ > 0)
        RAD_INFO("mover: %s of pageable host memory for the units no tier could hold",
                 humanb(pageable_bytes_).c_str());
    return RAD_OK;
}

int Mover::bind_compute_stream(RadStream s, int device) {
    if (!s) return RAD_E_INVAL;
    compute_ = s;
    device_ = device;
    /* When the card has a prefetch DMA queue (AQL), drop the mover's dedicated compute stream and
     * share the compute stream while sending pinned-host stage copies and swap copies to the DMA
     * engine (dma_copy). A dedicated compute queue parked on an unmet barrier adds latency to
     * every dispatch of a busy queue sharing the same CP pipe, causing reload-dependent speed
     * drops; DMA copies preserve overlap without a second compute queue. */
    bool dma_addrs_ok = true;
    for (const ByteArena* ar : arenas())
        if (ar->base && !rad_dev_device_ptr(ar->base)) dma_addrs_ok = false;
    for (const HostArena* har : host_arenas())
        if (har->base && !rad_dev_device_ptr(har->base)) dma_addrs_ok = false;
    for (const ClassPools& cp : pools_) {
        if (cp.slab_base && !rad_dev_device_ptr(cp.slab_base)) dma_addrs_ok = false;
        if (cp.pool_base && !rad_dev_device_ptr(cp.pool_base)) dma_addrs_ok = false;
    }
    if (device >= 0 && rad_xp_supported(device) != 0 && dma_addrs_ok) {
        const char* no_stage = std::getenv("RADIANCE_NO_STAGER_STREAM");
        const bool want_stage = !(no_stage && no_stage[0] == '1' && !no_stage[1]);
        const bool had_stage = stage_stream_ != nullptr;
        if (mover_ != s) {
            if (mover_ && !mover_shared_) {
                if (want_stage && !stage_stream_) {
                    stage_stream_ = mover_;
                } else {
                    RAD_TRY(rad_stream_sync(mover_));
                    rad_stream_destroy(mover_);
                }
            }
            mover_ = s;
            mover_shared_ = true;
        }
        if (want_stage && !stage_stream_)
            RAD_TRY(rad_stream_create(&stage_stream_, /*high_priority=*/0));
        /* Not RAD_EVENT_LOCAL: its record releases at system scope to flush L2 before DMA reads. */
        if (!wb_) RAD_TRY(rad_event_create_as(&wb_, 0));
        if (!mover_dma_) {
            mover_dma_ = true;
            RAD_INFO("mover: stage and swap copies use the DMA queue");
        }
        if (stage_stream_ && !had_stage)
            RAD_INFO("mover: bulk prefill/file staging keeps its own stream");
    }
    return RAD_OK;
}

void* Mover::unit_base(int32_t unit) const {
    if (unit < 0 || (size_t)unit >= unit_.size()) return nullptr;
    const UnitState& us = unit_[(size_t)unit];
    if (us.klass < 0) return nullptr;
    const ClassPools& cp = pools_[(size_t)us.klass];
    if (us.slab_slot >= 0 && (cp.is_flex(us.slab_slot) || cp.slab_base || cp.arena))
        return cp.slot_ptr(us.slab_slot);
    if (us.tier == Tier::VRAM && us.static_off >= 0 && static_vram_)
        return (char*)static_vram_ + us.static_off;
    if (us.tier == Tier::HostPinned && us.pool_slot >= 0 && cp.has_pool_dev())
        return cp.pool_dev_ptr(us.pool_slot);
    if (us.tier == Tier::HostPageable && us.static_off >= 0 && pageable_)
        return (char*)pageable_ + us.static_off;
    /* An unstaged file-tier unit has no address; a kernel cannot read from disk, so a caller
     * that gets null must stage the unit or refuse. */
    return nullptr;
}

void Mover::republish(int32_t unit) {
    const MoveUnit& mu = plan_->units[(size_t)unit];
    char* base = (char*)unit_base(unit);
    for (size_t i = 0; i < mu.weights.size(); ++i)
        res_.publish(mu.weights[i], base ? base + mu.offset[i] : nullptr);
}

/* Whether a copy into this unit's slot is still in flight. A slot whose staging copy has not
 * landed cannot be released: the quarantine barrier is on the compute stream and says nothing
 * about an H2D copy on the mover's. Only Copying counts; a record past it has its bytes in place,
 * and counting it would hold the slot until the record recycles. */
bool Mover::unit_in_flight(int32_t unit) const {
    return unit >= 0 && (size_t)unit < copying_.size() && copying_[(size_t)unit] > 0;
}

bool Mover::stageable(int32_t unit) const {
    const UnitState& us = unit_[(size_t)unit];
    return us.tier == Tier::HostPinned && us.pool_slot >= 0 && us.slab_slot < 0 && us.klass >= 0 &&
           !unit_in_flight(unit);
}

int Mover::free_move_record() const {
    const size_t n = moves_.size();
    for (size_t k = 0; k < n; ++k) {
        const size_t i = (rec_cursor_ + k) % n;
        if (moves_[i].state == Move::State::Free) { rec_cursor_ = (i + 1) % n; return (int)i; }
    }
    return -1;
}

int Mover::check_compute() const {
    if (!compute_) {
        RAD_ERR("mover: no compute stream bound; a transfer cannot be ordered against the "
                "kernels that read the slot it targets");
        return RAD_E_STATE;
    }
    return RAD_OK;
}

/* The ordering event, recorded on the compute stream once per dispatch and only when a move goes
 * out on a separate transfer stream. Everything the mover issues this dispatch waits on it, and it
 * is downstream of every launch so far; re-recording it per move would restate the same ordering. */
int Mover::record_gate() {
    RAD_TRY(check_compute());
    if (gate_dispatch_ == dispatch_) return RAD_OK;
    RAD_TRY(mover_dev_fail(rad_event_record(gate_, compute_), idle_fill_, "rad_event_record",
                           fmt("the gate %p on the compute stream %p", (void*)gate_,
                               (void*)compute_)));
    gate_dispatch_ = dispatch_;
    return RAD_OK;
}

int Mover::begin_dispatch(int dispatch, HeatEngine* heat) {
    dispatch_ = dispatch;
    heat_ = heat;
    ++stats_.dispatches;
    if (xtrace_) xtrace_->set_dispatch(dispatch);
    RAD_TRY(retire(heat));

    /* The lead gate: a host wait bounding how far ahead of the cards this thread queues work,
     * so quarantine events on the compute stream signal soon enough to recycle slots
     * (MoverConfig::max_lead_dispatches). It never waits on a transfer. */
    if (compute_ && cfg_.max_lead_dispatches > 0) {
        RadEvent old = lead_[(size_t)lead_next_];
        if (stats_.dispatches > (uint64_t)lead_.size()) RAD_TRY(rad_event_sync(old));
        RAD_TRY(rad_event_record(old, compute_));
        lead_next_ = (lead_next_ + 1) % (int)lead_.size();
    }
    return RAD_OK;
}

/* ---- the exact prefetch: layer offload's whole policy -----------------------------------------
 *
 * Declare recorded every op with its weight operands in order, so each staged unit's deadline is
 * known. Transfers start as soon as a slot is free and stop at the first unit that cannot get
 * one rather than skipping ahead: the schedule is in deadline order, and serving a later unit
 * first would turn the prefetch into a cache.
 */
int Mover::prefetch_to_op(int32_t op_index) {
    if (!plan_) return RAD_E_STATE;

    /* A backwards op index means the next step started; the schedule is per step, so the cursor
     * rewinds. */
    if (op_index < last_op_) prefetch_cursor_ = 0;
    last_op_ = op_index;

    /* Release first, so slots this op finished with are free for the units it needs next. A
     * staged unit's slot goes back once its last_use_op has passed; the declared order rules out
     * a read outside [first_use_op, last_use_op]. */
    for (int32_t u = 0; u < (int32_t)unit_.size(); ++u) {
        const UnitState& us = unit_[(size_t)u];
        if (us.site != Site::DeviceStaged || us.slab_slot < 0) continue;
        if (unit_in_flight(u)) continue;   /* its copy has not landed; the slot is not ours yet */
        const MoveUnit& mu = plan_->units[(size_t)u];
        if (mu.last_use_op >= 0 && mu.last_use_op < op_index) release_slot(u);
    }

    while (prefetch_cursor_ < (int32_t)plan_->prefetch.size()) {
        const Plan::Prefetch& pf = plan_->prefetch[(size_t)prefetch_cursor_];
        UnitState& us = unit_[(size_t)pf.unit];
        if (us.slab_slot >= 0) { ++prefetch_cursor_; continue; }   /* already in a slot */
        if (us.klass < 0) { ++prefetch_cursor_; continue; }

        const int64_t slot = slab_take(pools_[(size_t)us.klass], true, true);
        if (slot < 0) { ++stats_.starved_slab; break; }
        const int rc = start_stage(pf.unit, slot);
        if (rc < 0) {
            slab_give(pools_[(size_t)us.klass], slot);
            return rc;
        }
        ++prefetch_cursor_;
    }
    return RAD_OK;
}

int Mover::relayout_weight(rad_weight wi, const uint8_t* const* planes, void* out) const {
    if (!prog_ || !wi || (size_t)wi >= prog_->weights.size() || !planes || !out)
        return RAD_E_INVAL;
    const WeightInfo& w = prog_->weights[wi];
    if (!weight_file_relaid(*prog_, w, prog_->ctx.world_size)) return RAD_E_STATE;
    const RadKernelInfo* ki = weight_layout_kernel(*prog_, w);
    const OpInfo& op = prog_->ops[(size_t)w.lay_op];
    const Resolved& res = op.bands[(size_t)w.lay_band].dom[w.lay_dom];
    RadTensor pt[RAD_ENC_MAX_PLANES];
    weight_planes(w, pt);
    for (int k = 0; k < w.n_sel; ++k) {
        if (!planes[k]) return RAD_E_INVAL;
        pt[k].data = const_cast<uint8_t*>(planes[k]);
    }
    const int rc = ki->relayout(res.geom.params(), res.geom.n_params(), w.lay_operand,
                                &w.enc, w.sel, pt, w.n_sel, out, w.stored_bytes);
    if (rc < 0)
        RAD_ERR("file tier: relayout '%s' via %s failed: %s",
                w.name.c_str(), ki->name, rad_strerror(rc));
    return rc;
}

int Mover::resolve_stage_source(int32_t unit, const void** src_out) {
    const UnitState& us = unit_[(size_t)unit];
    const ClassPools& cp = pools_[(size_t)us.klass];
    const void* src = nullptr;
#if defined(_WIN32)
    if (backing_ && us.tier == Tier::SSD) {
        backing_->refuse_untracked();
        if (file_.owner_) file_.owner_->receipt_.refuse();
        return RAD_E_STATE;
    }
#endif
    if (us.tier == Tier::HostPinned && us.pool_slot >= 0 && cp.has_pool()) {
        src = cp.pool_ptr(us.pool_slot);
    } else if (us.tier == Tier::HostPageable && us.static_off >= 0 && pageable_) {
        src = (const char*)pageable_ + us.static_off;
    } else if (us.tier == Tier::SSD && protect_ && stage_ && xbacked(unit)) {
        /* BRT M2: every stored weight of the unit is in the RAM store, at the bytes a read would
         * have produced (build_ram_store keeps the container's form where it is stored as it
         * lies and the relayout where it is not), so the stage copies the store instead of
         * reading the drive. The ring's reuse fence is the drive path's: once the ring wraps,
         * the copies out of its slots must have left before a slot is overwritten. The store is
         * immutable after the load, so its side needs no fence. */
        if (stage_next_ == 0 && (stats_.ssd_reads > 0 || prot_.stage_ram_units > 0)) {
            if (stage_stream_) RAD_TRY(rad_stream_sync(stage_stream_));
            RAD_TRY(rad_stream_sync(mover_));
        }
        char* stage = (char*)stage_ + (int64_t)stage_next_ * stage_stride_;
        const MoveUnit& mu = plan_->units[(size_t)unit];
        for (size_t k = 0; k < mu.weights.size(); ++k) {
            const WeightInfo& w = prog_->weights[mu.weights[k]];
            if (w.stored_bytes > 0 && w.stored_bytes > stage_stride_ - mu.offset[k])
                return RAD_E_SCRATCH;
        }
        stage_next_ = (stage_next_ + 1) % std::max(1, cfg_.stage_slots);
        for (size_t k = 0; k < mu.weights.size(); ++k) {
            const rad_weight wi = mu.weights[k];
            const WeightInfo& w = prog_->weights[wi];
            if (w.stored_bytes <= 0) continue;
            std::memcpy(stage + mu.offset[k], ram_of(wi), (size_t)w.stored_bytes);
            ++stats_.ram_weights;
            stats_.ram_bytes += (uint64_t)w.stored_bytes;
            if (xtrace_)
                xtrace_->read(unit, (int32_t)wi, w.stored_bytes, XSource::Ram, xtrace_->join(unit));
        }
        ++prot_.stage_ram_units;
        src = stage;
    } else if (us.tier == Tier::SSD) {
        /* A blocking host read inside the dispatch, counted in ssd_reads. */
        if (!file_.ok() || !stage_) return RAD_E_STATE;
        if (protect_) ++prot_.stage_file_units;   /* BRT M2: visible, never silent */
        /* The ring has wrapped: the copies out of its slots may still be queued on the mover or
         * staging stream, and the pread below would overwrite a source they have not read yet. */
        if (stage_next_ == 0 && (stats_.ssd_reads > 0 || prot_.stage_ram_units > 0)) {
            if (stage_stream_) RAD_TRY(rad_stream_sync(stage_stream_));
            RAD_TRY(rad_stream_sync(mover_));
        }
        char* stage = (char*)stage_ + (int64_t)stage_next_ * stage_stride_;
        stage_next_ = (stage_next_ + 1) % std::max(1, cfg_.stage_slots);
        /* Weight by weight, each to its own offset in the unit. A container entry holds a
         * weight's planes at 256-byte alignment while a unit lays weights out at their declared
         * alignment, so one read of the unit's span would misplace every weight after the first. */
        const MoveUnit& mu = plan_->units[(size_t)unit];
        for (size_t k = 0; k < mu.weights.size(); ++k) {
            const rad_weight wi = mu.weights[k];
            const WeightInfo& w = prog_->weights[wi];
            if (w.stored_bytes <= 0) continue;
            if (weight_file_direct(w, prog_->ctx.world_size)) {
                RAD_TRY(file_.read(w.file_offset, w.stored_bytes, stage + mu.offset[k],
                                   stage_stride_ - mu.offset[k]));
                continue;
            }
            if (!weight_file_relaid(*prog_, w, prog_->ctx.world_size)) return RAD_E_STATE;
            if (w.stored_bytes > stage_stride_ - mu.offset[k]) return RAD_E_SCRATCH;
            int64_t total_raw = 0;
            int64_t pb[RAD_ENC_MAX_PLANES] = {0}, poff[RAD_ENC_MAX_PLANES] = {0};
            for (int m = 0; m < w.n_sel; ++m) {
                pb[m] = weight_plane_bytes(w, m);
                if (pb[m] <= 0) return RAD_E_FORMAT;
                poff[m] = total_raw;
                total_raw += FileTier::direct_align(pb[m]);
            }
            const uintptr_t dio_align = (uintptr_t)DirectFile::alignment();
            fraw_.resize((size_t)total_raw + (size_t)dio_align);
            const uintptr_t p0 = (uintptr_t)fraw_.data();
            uint8_t* const fraw_base = (uint8_t*)((p0 + dio_align - 1) & ~(dio_align - 1));
            const uint8_t* ptrs[RAD_ENC_MAX_PLANES] = {nullptr};
            for (int m = 0; m < w.n_sel; ++m) {
                const int64_t cap = FileTier::direct_align(pb[m]);
                RAD_TRY(file_.read(w.file_plane_offset[m], pb[m], fraw_base + poff[m], cap));
                ptrs[m] = fraw_base + poff[m];
            }
            RAD_TRY(relayout_weight(wi, ptrs, stage + mu.offset[k]));
        }
        ++stats_.ssd_reads;
        stats_.ssd_bytes += (uint64_t)us.bytes;
        if (xtrace_) xtrace_->read(unit, -1, us.bytes, XSource::Stage, xtrace_->join(unit));
        src = stage;
    }
    if (!src) return RAD_E_STATE;
    *src_out = src;
    return RAD_OK;
}

int Mover::start_stage(int32_t unit, int64_t slab_slot) {
    const int rec = free_move_record();
    if (rec < 0) { ++stats_.no_record; return RAD_E_FULL; }
    RAD_TRY(check_compute());

    UnitState& us = unit_[(size_t)unit];
    ClassPools& cp = pools_[(size_t)us.klass];
    char* dst = cp.slot_ptr(slab_slot);

    const void* src = nullptr;
    RAD_TRY(resolve_stage_source(unit, &src));

    if (mover_dma_ && us.tier == Tier::HostPinned) {
        /* Now, not at the next flush: the slot is published below, and the run phase waits on
         * the event from then on. A file-tier source stays on the stream: the ring's reuse
         * check above syncs the stream, which does not wait for the engine. */
        note_write(dst, us.bytes);
        const RadCopySeg seg{ src, dst, us.bytes };
        RAD_TRY(dma_copy(&seg, &rec, 1));
    } else {
        if (mover_ != compute_) {
            RAD_TRY(record_gate());
            RAD_TRY(rad_event_wait(mover_, gate_));
        }
        note_write(dst, us.bytes);
        RAD_TRY(rad_memcpy_async(dst, src, us.bytes, mover_));
        RAD_TRY(rad_event_record(moves_[(size_t)rec].ev, mover_));
    }

    Move& m = moves_[(size_t)rec];
    m.state = Move::State::Copying;
    m.kind = Move::Kind::Stage;
    m.unit = unit;
    ++copying_[(size_t)unit];
    m.slab_slot = slab_slot;
    m.pool_slot = -1;
    stats_.h2d_bytes += (uint64_t)us.bytes;
    stats_.prefetch_bytes += (uint64_t)us.bytes;
    ++stats_.prefetched;

    /* Publish the destination now, with the event, not at retire. Staging is the one move whose
     * destination the run phase reads: work already issued uses the old address (the pinned
     * pool), and work issued from here on names the slab slot and waits on `ev` on the compute
     * stream. That wait is the only guard against a race; begin_transfer bumps the generation so
     * the run phase performs it. */
    us.slab_slot = slab_slot;
    char* base = (char*)unit_base(unit);
    const MoveUnit& mu = plan_->units[(size_t)unit];
    for (size_t i = 0; i < mu.weights.size(); ++i)
        res_.begin_transfer(mu.weights[i], base + mu.offset[i], m.ev);
    return RAD_OK;
}

/* ---- staging within a pass (see mover.h) ---------------------------------------------------- */
int Mover::stage_units(const std::vector<int32_t>& units, char* dst, int64_t cap, RadEvent after,
                       RadEvent done, std::vector<int32_t>* staged) {
    const StageSpan one{dst, cap};
    return stage_units(units, &one, 1, after, done, staged);
}

int Mover::stage_units(const std::vector<int32_t>& units, const StageSpan* spans, int n_spans,
                       RadEvent after, RadEvent done, std::vector<int32_t>* staged) {
    if (!plan_ || !spans || n_spans < 1 || n_spans > 2 || !staged || !done) return RAD_E_INVAL;
    for (int k = 0; k < n_spans; ++k)
        if (!spans[k].dst) return RAD_E_INVAL;
    staged->clear();
    stage_picks_.clear();
    for (int32_t u : units) {
        if (u < 0 || (size_t)u >= unit_.size()) return RAD_E_INVAL;
        if (!stageable(u)) continue;
        const UnitState& us = unit_[(size_t)u];
        const ClassPools& cp = pools_[(size_t)us.klass];
        const char* src = cp.pool_ptr(us.pool_slot);
        stage_picks_.push_back(StagePick{src, u, us.bytes, align_up(us.bytes, RAD_ALIGN_UNIT),
                                         nullptr});
    }
    if (stage_picks_.empty()) return RAD_OK;
    /* Spans are filled in pool order, so units on neighbouring pool slots land side by side and
     * go as one copy. A layer's pooled experts were assigned slots together and mostly keep them,
     * so its ~90 units take far fewer copies, each a launch or DMA packet whatever its size. A
     * class's stride is its units' aligned size, so a run's source and destination advance alike.
     * A unit that does not fit the current span starts the next; one that fits no span is read
     * across the link in place. */
    std::sort(stage_picks_.begin(), stage_picks_.end(),
              [](const StagePick& a, const StagePick& b) { return a.src < b.src; });
    int k = 0;
    int64_t off = 0;
    size_t taken = 0;
    for (StagePick& p : stage_picks_) {
        if (off + p.need > spans[k].cap && k + 1 < n_spans && p.need <= spans[k + 1].cap) {
            ++k;
            off = 0;
        }
        if (off + p.need > spans[k].cap) { ++stats_.stage_overflow; continue; }
        p.dst = spans[k].dst + off;
        off += p.need;
        ++taken;
    }
    if (taken == 0) return RAD_OK;
    const RadStream xs = transfer_stream();
    if (after) RAD_TRY(rad_event_wait(xs, after));
    stage_segs_.clear();
    for (const StagePick& p : stage_picks_) {
        if (!p.dst) continue;
        RadCopySeg* run = stage_segs_.empty() ? nullptr : &stage_segs_.back();
        if (run && p.src - (const char*)run->src == p.dst - (char*)run->dst)
            run->bytes = (int64_t)(p.dst - (char*)run->dst) + p.bytes;
        else
            stage_segs_.push_back(RadCopySeg{p.src, p.dst, p.bytes});
        staged->push_back(p.u);
        stats_.h2d_bytes += (uint64_t)p.bytes;
        stats_.staged_bytes += (uint64_t)p.bytes;
    }
    /* Prefill is on the step's critical path. Keep the Windows transfer stream
     * and track its last pool read for CPU deposits and compaction. */
    if (!stage_read_) RAD_TRY(rad_event_create_local(&stage_read_));
    RAD_TRY(rad_memcpy_list_async(stage_segs_.data(), (int)stage_segs_.size(), 0, xs));
    RAD_TRY(rad_event_record(stage_read_, xs));
    RAD_TRY(rad_event_record(done, xs));
    for (const StagePick& p : stage_picks_) {
        if (!p.dst) continue;
        const MoveUnit& mu = plan_->units[(size_t)p.u];
        for (size_t i = 0; i < mu.weights.size(); ++i) res_.publish(mu.weights[i], p.dst + mu.offset[i]);
    }
    ++stats_.stage_layers;
    stats_.staged_units += (uint64_t)staged->size();
    stats_.stage_copies += (uint64_t)stage_segs_.size();
    return RAD_OK;
}

void Mover::unstage_units(const std::vector<int32_t>& staged) {
    for (int32_t u : staged) republish(u);
}

int Mover::reserve_layer_stage(int32_t klass) {
    if (!plan_ || klass < 0 || (size_t)klass >= pools_.size()) return RAD_E_INVAL;
    ClassPools& cp = pools_[(size_t)klass];
    if (!cp.layer_stage_slots.empty()) return RAD_OK;
    const int64_t n_stage = plan_->classes[(size_t)klass].n_stage;
    if (n_stage <= 0) return RAD_E_STATE;
    std::vector<int64_t> taken;
    taken.reserve((size_t)n_stage);
    for (int64_t i = 0; i < n_stage; ++i) {
        const int64_t s = cp.slab.take_where([&](int64_t slot) { return slot < cp.n_fixed; });
        if (s < 0) {
            for (int64_t ret : taken) cp.slab.add_free(ret);
            return RAD_E_FULL;
        }
        taken.push_back(s);
    }
    cp.layer_stage_slots = std::move(taken);
    cp.n_work = std::max<int64_t>(0, cp.n_work - n_stage);
    return RAD_OK;
}

int Mover::stage_layer_unit(int32_t unit, int64_t slab_slot, RadEvent after, RadEvent done) {
    if (!plan_ || unit < 0 || (size_t)unit >= unit_.size() || slab_slot < 0 || !done)
        return RAD_E_INVAL;
    const UnitState& us = unit_[(size_t)unit];
    if (us.klass < 0) return RAD_E_INVAL;
    ClassPools& cp = pools_[(size_t)us.klass];
    if (cp.layer_stage_slots.empty()) RAD_TRY(reserve_layer_stage(us.klass));
    const int64_t slot =
        cp.layer_stage_slots[(size_t)(slab_slot % (int64_t)cp.layer_stage_slots.size())];
    char* dst = cp.slot_ptr(slot);
    if (!dst) return RAD_E_STATE;

    const void* src = nullptr;
    RAD_TRY(resolve_stage_source(unit, &src));

    const RadStream xs = transfer_stream();
    if (after) RAD_TRY(rad_event_wait(xs, after));
    note_write(dst, us.bytes);
    RAD_TRY(rad_memcpy_async(dst, src, us.bytes, xs));
    RAD_TRY(rad_event_record(done, xs));
    stats_.h2d_bytes += (uint64_t)us.bytes;
    stats_.staged_bytes += (uint64_t)us.bytes;
    ++stats_.staged_units;

    const MoveUnit& mu = plan_->units[(size_t)unit];
    for (size_t i = 0; i < mu.weights.size(); ++i)
        res_.publish(mu.weights[i], dst + mu.offset[i]);
    return RAD_OK;
}

/* The same choice of units as stage_units, without a cap. */
int64_t Mover::stage_need(const std::vector<int32_t>& units, int64_t* largest) const {
    int64_t total = 0, most = 0;
    for (int32_t u : units) {
        if (u < 0 || (size_t)u >= unit_.size() || !stageable(u)) continue;
        const int64_t need = align_up(unit_[(size_t)u].bytes, RAD_ALIGN_UNIT);
        total += need;
        most = std::max(most, need);
    }
    if (largest) *largest = most;
    return total;
}

/* ---- a routed layer read from the container (see mover.h) ---------------------------------- */

bool Mover::on_file_tier(const std::vector<int32_t>& units) const {
    for (int32_t u : units) {
        if (u < 0 || (size_t)u >= unit_.size()) continue;
        const UnitState& us = unit_[(size_t)u];
        if (us.tier == Tier::SSD && us.slab_slot < 0 && us.klass >= 0) return true;
    }
    return false;
}

bool Mover::routes_any(const std::vector<int32_t>& units, const int32_t* ecnt,
                       int32_t n_expert) const {
    if (!plan_ || !ecnt) return !units.empty();
    for (int32_t u : units) {
        if (u < 0 || (size_t)u >= plan_->units.size()) continue;
        const int32_t e = plan_->units[(size_t)u].expert;
        if (e < 0 || e >= n_expert || ecnt[e] != 0) return true;
    }
    return false;
}

void Mover::cover_file_units(const std::vector<int32_t>& more) {
    /* A unit whose container bytes are not its kernel's layout cannot be read back. */
    for (int32_t u : more)
        if (u >= 0 && (size_t)u < file_ok_.size() && plan_->units[(size_t)u].file_direct)
            file_ok_[(size_t)u] = 1;
}

/* A full pool's relabel victim for a deposit of class `klass`: its coldest pooled unit that the
 * file stager reads back (Mover::file_ok_), with nothing in flight, outside the `protect` layers,
 * and whose layer's file-tier part still fits the stager's buffer with it. -1 when none, or when
 * that unit is not colder than `below` (the unit being read): trading a pooled unit for a colder
 * one would only make the next step read the warmer one from the drive.
 *
 * The protected layers are the one being read and any whose ops are about to be issued: a
 * relabelled unit's weights are published at the zero region at once, so taking one of theirs
 * would hand the next GEMM zeros for a routed expert. Every other layer is safe: one already
 * issued this pass read the pool slot, which the quarantine keeps until those kernels are done,
 * and a later one is read back by its own trigger, since the stager covers the unit. The
 * routing counts protect nothing here: they are the counts of the layer being read, and indexing
 * them by another layer's expert number protected a random set while a whole-layer read (no
 * counts) protected nothing at all.
 *
 * The cap keeps every read of a layer within the stager's buffer: the plan sized it for the
 * largest layer's file-tier part, and a relabel adds to its victim's. */
int32_t Mover::pick_victim(int32_t klass, const int32_t* protect, int n_protect, float below) {
    if (klass < 0 || (size_t)klass >= victims_.size() || !heat_) return -1;
    const ClassPools& cp = pools_[(size_t)klass];
    const HostArena* har = cp.host_arena.get();
    /* Keep SSD eviction per-class (preventing narrow 3-bit SSD reads from evicting wide 4-bit
     * RAM experts onto slow NVMe), while breaking 0.05-heat ties toward higher pool_slot under
     * HostArena so evictions retreat the host frontier cleanly. */
    VictimRank& vr = victims_[(size_t)klass];
    if (vr.at != dispatch_) {
        vr.at = dispatch_;
        vr.by_heat.clear();
        for (int32_t v = 0; v < (int32_t)unit_.size(); ++v) {
            const UnitState& vs = unit_[(size_t)v];
            if (vs.klass != klass || vs.tier != Tier::HostPinned || vs.pool_slot < 0 ||
                vs.slab_slot >= 0 || !file_ok_[(size_t)v])
                continue;
            vr.by_heat.push_back({ heat_->heat(v), v });
        }
        std::sort(vr.by_heat.begin(), vr.by_heat.end(),
                  [&](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                      if (har) {
                          const int64_t ba = heat_band(a.first), bb = heat_band(b.first);
                          if (ba != bb) return ba > bb;
                          const int64_t sa = unit_[(size_t)a.second].pool_slot;
                          const int64_t sb = unit_[(size_t)b.second].pool_slot;
                          if (sa != sb) return sa < sb;
                          if (a.first != b.first) return a.first > b.first;
                      } else if (a.first != b.first) {
                          return a.first > b.first;
                      }
                      return a.second > b.second;
                  });
    }
    for (size_t k = vr.by_heat.size(); k-- > 0;) {
        const int32_t v = vr.by_heat[k].second;
        if (v < 0) continue;
        const UnitState& vs = unit_[(size_t)v];
        if (vs.klass != klass || vs.tier != Tier::HostPinned || vs.pool_slot < 0 ||
            vs.slab_slot >= 0) {
            vr.by_heat[k].second = -1;
            continue;
        }
        if (copying_[(size_t)v] || heat_->busy(v)) continue;
        const int32_t layer = plan_->units[(size_t)v].layer;
        bool held = layer < 0 || (size_t)layer >= layer_file_.size();
        for (int p = 0; p < n_protect && !held; ++p) held = protect[p] >= 0 && protect[p] == layer;
        if (held) continue;
        if (layer_file_[(size_t)layer] + align_up(vs.bytes, RAD_ALIGN_UNIT) > file_cap_) continue;
        /* Every candidate further in is at least as warm; a two-frontier host arena looks a
         * little past the bar for a slot nearer its frontier (Radiance 2.11). */
        if (!(vr.by_heat[k].first < below)) {
            if (!har || vr.by_heat[k].first >= below + 0.05f) return -1;
            continue;
        }
        /* BRT M2: a protected layout relabels only a victim the RAM store still backs; one whose
         * pool slot is its last in-memory copy stays (it may qualify again on a later dispatch
         * only by gaining a copy, so leave it in the rank). */
        if (protect_ && !copy_survives(v, Home::Pool)) {
            ++prot_.victims_refused;
            continue;
        }
        vr.by_heat[k].second = -1;
        while (!vr.by_heat.empty() && vr.by_heat.back().second < 0) vr.by_heat.pop_back();
        return v;
    }
    return -1;
}

int Mover::stage_file_units(const std::vector<int32_t>& units, char* dst, int64_t cap,
                            RadEvent after, RadEvent done, FileRead* rd, const int32_t* ecnt,
                            int32_t n_expert, const int32_t* protect, int n_protect,
                            bool allow_deposit) {
    if (!plan_ || !dst || !rd || !done) return RAD_E_INVAL;
    if (!file_.ok() || !windows_ || n_windows_ <= 0) return RAD_E_STATE;
#if defined(_WIN32)
    if (backing_ && !backing_->serving_ready()) {
        backing_->refuse_untracked();
        if (file_.owner_) file_.owner_->receipt_.refuse();
        return RAD_E_STATE;
    }
    if ((file_.owner_ || backing_) && !check_threaded_file()) return RAD_E_IO;
#endif

    const RadStream xs = transfer_stream();

    /* The layout in `dst`, unit by unit in the order given after what earlier calls for the
     * layer packed, and every weight's extent. */
    fext_.clear();
    frel_.clear();
    fat_.clear();
    fbase_.clear();
    frec_.clear();
    const size_t staged0 = rd->staged.size(), skipped0 = rd->skipped.size(),
                 promoted0 = rd->promoted.size();
    const int64_t used0 = rd->used;
    auto rollback = [&](int rc) -> int {
        /* Wait for any already-queued DMA copies on xs to land before returning their
         * destination slab/pool slots to the free lists or tearing down staging windows. */
        if (xs) (void)rad_stream_sync(xs);
        frel_.clear();
        for (int32_t rec : frec_) {
            Move& m = moves_[(size_t)rec];
            if (m.unit >= 0 && (size_t)m.unit < unit_.size()) {
                const int32_t u = m.unit;
                UnitState& us = unit_[(size_t)u];
                ClassPools& cp = pools_[(size_t)us.klass];
                if (copying_[(size_t)u] > 0) --copying_[(size_t)u];
                if (m.kind == Move::Kind::Admit) {
                    if (m.slab_slot >= 0) slab_give(cp, m.slab_slot);
                    us.slab_slot = -1;
                    us.hot = false;
                } else if (m.kind == Move::Kind::Deposit) {
                    if (m.pool_slot >= 0) pool_give(cp, m.pool_slot);
                    us.pool_slot = -1;
                    const MoveUnit& mu = plan_->units[(size_t)u];
                    if (mu.layer >= 0 && (size_t)mu.layer < layer_file_.size())
                        layer_file_[(size_t)mu.layer] += align_up(us.bytes, RAD_ALIGN_UNIT);
                }
                us.tier = Tier::SSD;
                us.site = Site::DeviceStaged;
                if (xtrace_) xtrace_->transition(XKind::Rollback, u, us.bytes, xbacked(u));
                if (heat_) {
                    heat_->set_tier(u, Tier::SSD);
                    heat_->set_movable(u, false);
                    heat_->set_evictable(u, false);
                    heat_->set_busy(u, false);
                }
                republish(u);
            }
            m.clear();
        }
        frec_.clear();
        /* Undo residency publications made for staged/skipped units before truncating rd. */
        for (size_t k = staged0; k < rd->staged.size(); ++k) republish(rd->staged[k]);
        for (size_t k = skipped0; k < rd->skipped.size(); ++k) republish(rd->skipped[k]);
        rd->staged.resize(staged0);
        rd->skipped.resize(skipped0);
        rd->promoted.resize(promoted0);
        rd->used = used0;
        return rc;
    };
    int64_t off = rd->used, hot_bytes = 0;
    for (int32_t u : units) {
        if (u < 0 || (size_t)u >= unit_.size()) return rollback(RAD_E_INVAL);
        UnitState& us = unit_[(size_t)u];
        if (us.tier != Tier::SSD || us.slab_slot >= 0 || us.klass < 0) continue;
        const MoveUnit& mu = plan_->units[(size_t)u];
        /* Routing-aware reads: `ecnt` holds the counts of the rows about to run, taken at the
         * layer's trigger behind its router. An expert counted zero has no sorted rows, so no
         * GEMM run names it and nothing reads its weights: leave its bytes on the drive. The
         * dummy publication below keeps every table entry valid for the pass. */
        if (ecnt && mu.expert >= 0 && mu.expert < n_expert && ecnt[mu.expert] == 0) {
            rd->skipped.push_back(u);
            continue;
        }
        /* The hot VRAM cache: heat past the admission bar and a free
         * budgeted slot, and this pass's read lands in the slot and stays there. The read is
         * one the stager makes anyway; the slot is the whole cost, and eviction is
         * bookkeeping (the container is ground truth), so a mistake costs one future
         * re-read. No free slot, no heat, or no move record: the buffer path below, as
         * before. */
        if (plan_->dynamic && heat_ && heat_->admit_hot(u) && !unit_in_flight(u)) {
            ClassPools& cp = pools_[(size_t)us.klass];
            const int rec = free_move_record();
            int64_t slot = -1;
            if (rec < 0) ++stats_.no_record;
            else slot = slab_take(cp, true, false,
                                  [&](int64_t s) { return !cp.is_flex(s); });
            if (slot >= 0 && check_compute() < 0) { slab_give(cp, slot); slot = -1; }
            if (slot >= 0) {
                char* const base = cp.slot_ptr(slot);
                Move& m = moves_[(size_t)rec];
                m.state = Move::State::Copying;
                m.kind = Move::Kind::Admit;
                m.unit = u;
                m.slab_slot = slot;
                m.pool_slot = -1;
                ++copying_[(size_t)u];
                us.slab_slot = slot;
                us.hot = true;
                heat_->set_busy(u, true);
                ++stats_.ssd_promotions;
                for (size_t k = 0; k < mu.weights.size(); ++k)
                    add_ext(mu, k, base + mu.offset[k], true, false);
                if (xtrace_) xtrace_->transition(XKind::Admit, u, us.bytes, xbacked(u));
                rd->promoted.push_back(u);
                fbase_.push_back(base);
                frec_.push_back((int32_t)rec);
                hot_bytes += us.bytes;
                continue;
            }
        }
        /* A free pool slot and this read deposits the unit into the pool: its window's copy list
         * carries it into the slot, and the unit becomes a pool unit -- the GEMM reads it
         * zero-copy this step, heat promotes it at PCIe speed, and its demotion is a copyless
         * drop. The pool is all cache: with no free slot, its coldest unit the stager covers is
         * relabelled back to the file tier, copyless (the container holds every unit's bytes),
         * provided it is colder than this one (pick_victim). The slot it gives up feeds a later
         * deposit after the quarantine; this read takes the buffer path. */
        /* BRT M2 control (set_no_deposit_control): no deposit and so no relabel for one; the
         * unit takes the buffer path below, counted. Hot admission above and swaps are unchanged. */
        if (no_deposits_ && allow_deposit && plan_->dynamic && heat_ && !unit_in_flight(u))
            ++prot_.deposits_withheld;
        if (!no_deposits_ && allow_deposit && plan_->dynamic && heat_ && !unit_in_flight(u)) {
            ClassPools& cp = pools_[(size_t)us.klass];
            const int rec = free_move_record();
            int64_t g = -1;
            if (rec < 0) ++stats_.no_record;
            else if (check_compute() >= 0) g = pool_take(cp);
            if (g < 0 && rec >= 0) {
                /* The deposit's own record is still free (nothing uses it this read), so the
                 * relabel may take the same one. */
                const int r2 = free_move_record();
                const uint64_t refused0 = prot_.victims_refused;   /* BRT M2 */
                const int32_t victim =
                    r2 >= 0 ? pick_victim(us.klass, protect, n_protect, heat_->heat(u)) : -1;
                if (victim >= 0) {
                    UnitState& vs = unit_[(size_t)victim];
                    const MoveUnit& mv = plan_->units[(size_t)victim];
                    Move& m2 = moves_[(size_t)r2];
                    m2.state = Move::State::Published;  /* nothing to copy: the drive has it */
                    m2.kind = Move::Kind::Evict;
                    m2.unit = victim;
                    m2.slab_slot = -1;
                    m2.pool_slot = vs.pool_slot;
                    for (size_t k = 0; k < mv.weights.size(); ++k)
                        res_.publish(mv.weights[k], zero_region_dev_);
                    vs.tier = Tier::SSD;
                    vs.site = Site::DeviceStaged;
                    vs.pool_slot = -1;
                    layer_file_[(size_t)mv.layer] += align_up(vs.bytes, RAD_ALIGN_UNIT);
                    heat_->set_tier(victim, Tier::SSD);
                    /* No pool slot to promote from until a read deposits it again, which makes
                     * it movable once more; its layer's trigger reads it meanwhile. */
                    heat_->set_movable(victim, false);
                    heat_->set_busy(victim, true);
                    ++stats_.pool_evictions;
                    if (protect_) ++prot_.evictions_backed;
                    if (xtrace_)
                        xtrace_->transition(XKind::PoolEvict, victim, vs.bytes, xbacked(victim));
                } else if (protect_ && r2 >= 0 && prot_.victims_refused != refused0) {
                    /* BRT M2: no victim keeps a copy, so this unit takes the buffer path below
                     * and the pool is left as it is. */
                    ++prot_.deposits_to_buffer;
                }
            }
            if (g >= 0) {
                Move& m = moves_[(size_t)rec];
                m.state = Move::State::Copying;
                m.kind = Move::Kind::Deposit;
                m.unit = u;
                m.slab_slot = -1;
                m.pool_slot = g;
                ++copying_[(size_t)u];
                us.pool_slot = g;
                us.tier = Tier::HostPinned;
                us.site = Site::DeviceZeroCopy;
                if (mu.layer >= 0 && (size_t)mu.layer < layer_file_.size())
                    layer_file_[(size_t)mu.layer] -= align_up(us.bytes, RAD_ALIGN_UNIT);
                heat_->set_tier(u, Tier::HostPinned);
                heat_->set_movable(u, true);   /* the slot makes it a PCIe-speed promotion candidate */
                heat_->set_busy(u, true);
                ++stats_.ssd_deposits;
                char* const slot = cp.pool_ptr(g);
                for (size_t k = 0; k < mu.weights.size(); ++k)
                    add_ext(mu, k, slot + mu.offset[k], false, true);
                if (xtrace_) xtrace_->transition(XKind::Deposit, u, us.bytes, xbacked(u));
                for (size_t k = 0; k < mu.weights.size(); ++k)
                    res_.publish(mu.weights[k],
                                 cp.pool_dev_ptr(g) + mu.offset[k]);
                frec_.push_back((int32_t)rec);
                continue;
            }
        }
        const int64_t need = align_up(us.bytes, RAD_ALIGN_UNIT);
        if (off + need > cap) {
            RAD_ERR("file stager: a routed layer's file-tier units need more than the %s buffer "
                    "the plan sized for the largest one", humanb(cap).c_str());
            return rollback(RAD_E_SCRATCH);
        }
        for (size_t k = 0; k < mu.weights.size(); ++k)
            add_ext(mu, k, dst + off + mu.offset[k], false, false);
        rd->staged.push_back(u);
        fat_.push_back(off);
        off += need;
    }
    rd->used = off;

    /* Publish before the reads: nothing resolves these addresses until the caller's layer op,
     * which waits on `done` first. Skipped units' entries must not name stale addresses either:
     * they point at the zero region, which no zero-count expert reads through (a dead row reads
     * zeros and discards them). Published even when EVERY unit of the layer was skipped -- a
     * decode step can route nothing to a layer -- because the kernels still issue the layer's
     * table and a null entry fails the step. The caller nulls them again with the staged units.
     * Hot-cache units publish at their slots and stay published: nothing unstages them, and
     * retire() finishes their admission when the copies land. */
    for (size_t k = skipped0; k < rd->skipped.size(); ++k) {
        const int32_t u = rd->skipped[k];
        const MoveUnit& mu = plan_->units[(size_t)u];
        for (size_t j = 0; j < mu.weights.size(); ++j) res_.publish(mu.weights[j], zero_region_dev_);
        stats_.ssd_skipped_bytes += (uint64_t)unit_[(size_t)u].bytes;
    }
    stats_.ssd_skipped_units += (uint64_t)(rd->skipped.size() - skipped0);
    for (size_t k = staged0; k < rd->staged.size(); ++k) {
        const int32_t u = rd->staged[k];
        const MoveUnit& mu = plan_->units[(size_t)u];
        for (size_t j = 0; j < mu.weights.size(); ++j)
            res_.publish(mu.weights[j], dst + fat_[k - staged0] + mu.offset[j]);
        stats_.ssd_read_bytes += (uint64_t)unit_[(size_t)u].bytes;
    }
    for (size_t k = promoted0; k < rd->promoted.size(); ++k) {
        const int32_t u = rd->promoted[k];
        const MoveUnit& mu = plan_->units[(size_t)u];
        for (size_t j = 0; j < mu.weights.size(); ++j)
            res_.publish(mu.weights[j], fbase_[k - promoted0] + mu.offset[j]);
        stats_.ssd_read_bytes += (uint64_t)unit_[(size_t)u].bytes;
    }
    if (fext_.empty() && frel_.empty()) return RAD_OK;
    /* Container order, so a window is one long run of the drive rather than a seek per weight. */
    std::stable_sort(fext_.begin(), fext_.end(),
                     [](const FileExt& a, const FileExt& b) { return a.foff < b.foff; });
    /* Brilliance: the relay windows likewise, so a relaid weight's planes are read in drive order. */
    std::stable_sort(frel_.begin(), frel_.end(),
                     [](const FileExt& a, const FileExt& b) { return a.foff < b.foff; });

    /* The dashboard's SSD panel and /stats ssd_reads read these: the file tier's container
     * reads are the expert SSD traffic the metric names. The scheduled prefetch path counted
     * its own link reads here; the file stager's were invisible, so the panels showed zero
     * however much the drive streamed. */
    stats_.ssd_reads += (uint64_t)fext_.size();
    for (const FileExt& e : fext_) stats_.ssd_bytes += (uint64_t)e.bytes;
    if (xtrace_)
        for (const FileExt& e : fext_)
            xtrace_->read(e.xunit, (int32_t)e.h, e.bytes, XSource::Direct, e.xj);
    for (const std::vector<FileExt>* v : { &fext_, &frel_ })
        for (const FileExt& e : *v) {
            /* The copies below move the same bytes from the windows to their destination, which
             * crosses the link either way: into the layer buffer when the unit is discarded at the
             * next layer (ssd_staging_bytes), into a hot-cache or host-pool slot when it stays
             * (ssd_promoted_bytes and ssd_deposit_bytes, the kept-copy half of the split). The
             * relay windows' bytes (Brilliance) split the same way; their source is counted in
             * ram_bytes or relaid_bytes, not ssd_bytes. */
            if (e.hot) stats_.ssd_promoted_bytes += (uint64_t)e.bytes;
            else if (e.deposit) stats_.ssd_deposit_bytes += (uint64_t)e.bytes;
            else       stats_.ssd_staging_bytes += (uint64_t)e.bytes;
        }

    if (after) {
        const int rc = rad_event_wait(xs, after);
        if (rc < 0) return rollback(rc);
    }

    const int64_t A = DirectFile::alignment();
    const int64_t W = RAD_PLACE_FILE_WINDOW_BYTES;
    /* Pinned-host deposits have no GPU reader once stage_units has drained (the pool slot already
     * cleared quarantine on compute_), so copying/relayout directly on the CPU avoids bouncing
     * every deposited expert across PCIe twice via mover_. */
    const bool cpu_deposit = !stage_pending();
    struct Seg { int64_t fs = 0, fe = 0, ws = 0; };     /* file [fs, fe) read to window offset ws */
    struct Cp  { int64_t wo = 0, bytes = 0; char* dst = nullptr; bool deposit = false; };
    std::vector<Seg> segs;
    std::vector<Cp>  cps;
    size_t  i = 0;
    int64_t piece = 0;                                  /* bytes of fext_[i] already placed */
    while (i < fext_.size()) {
        const int w = win_next_;
        win_next_ = (win_next_ + 1) % n_windows_;
        char* win = windows_ + (int64_t)w * W;
        if (win_rec_[(size_t)w]) {
            /* The window's copies from the round before must have left it. */
            const auto t0 = std::chrono::steady_clock::now();
            RAD_TRY(rad_event_sync(win_ev_[(size_t)w]));
            stats_.ssd_wait_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now() - t0).count();
            win_rec_[(size_t)w] = 0;
        }

        /* Pack the window: extend the current run while the next weight starts within the
         * read-through gap of its end, start another run otherwise, and split a weight the window
         * cannot finish across this window and the next. */
        segs.clear();
        cps.clear();
        while (i < fext_.size()) {
            const FileExt& e = fext_[i];
            const int64_t fo = e.foff + piece, left = e.bytes - piece;
            int64_t wo;
            if (!segs.empty() && fo >= segs.back().fs && fo <= segs.back().fe + kReadThrough) {
                wo = segs.back().ws + (fo - segs.back().fs);
            } else {
                const int64_t ws = segs.empty()
                    ? 0 : segs.back().ws + align_up(segs.back().fe - segs.back().fs, A);
                const int64_t fs = fo / A * A;
                wo = ws + (fo - fs);
                if (wo >= W) break;
                segs.push_back(Seg{ fs, fs, ws });
            }
            const int64_t take = std::min(left, W - wo);
            if (take <= 0) break;
            Seg& s = segs.back();
            s.fe = std::max(s.fe, fo + take);
            cps.push_back(Cp{ wo, take, e.dst + piece, e.deposit });
            piece += take;
            if (piece == e.bytes) { ++i; piece = 0; }
            if (take < left) break;                     /* the window is full */
        }
        if (cps.empty()) return rollback(RAD_E_STATE);  /* a window that takes nothing cannot end */

        const auto t0 = std::chrono::steady_clock::now();
        for (const Seg& s : segs) {
            const int rc = file_.read((uint64_t)s.fs, s.fe - s.fs, win + s.ws, W - s.ws);
            if (rc < 0) return rollback(rc);
            ++stats_.ssd_preads;
        }
        stats_.ssd_read_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now() - t0).count();
        for (const Cp& c : cps) {
            if (c.deposit && cpu_deposit) {
                std::memcpy(c.dst, win + c.wo, (size_t)c.bytes);
                continue;
            }
            note_write(c.dst, c.bytes);
            const int rc = rad_memcpy_async(c.dst, win + c.wo, c.bytes, xs);
            if (rc < 0) return rollback(rc);
        }
        if (const int rc = rad_event_record(win_ev_[(size_t)w], xs); rc < 0) return rollback(rc);
        win_rec_[(size_t)w] = 1;
    }
    /* Brilliance: the weights held in RAM or relaid from their planes, through the same windows,
     * before `done`, so the one wait covers them too. */
    if (!frel_.empty())
        if (const int rc = stage_relay(cpu_deposit); rc < 0) return rollback(rc);
    if (const int rc = rad_event_record(done, xs); rc < 0) return rollback(rc);
    /* The hot-cache admissions and deposits are copies like the staged units': their records
     * land behind them, so retire() finishes a move when its bytes are in its slot. */
    for (int32_t rec : frec_) {
        if (const int rc = rad_event_record(moves_[(size_t)rec].ev, xs); rc < 0)
            return rollback(rc);
    }
    rd->copied = true;

    ++stats_.ssd_layers;
    stats_.ssd_units += (uint64_t)((rd->staged.size() - staged0) + (rd->promoted.size() - promoted0));
    stats_.h2d_bytes += (uint64_t)(off - used0 + hot_bytes);
    return RAD_OK;
}

/* ---- Brilliance: relaid experts and the RAM store (see Mover::set_file_relayout) ----------- */

/* A weight stored as it lies goes to the direct preads; one held in RAM, or relaid from its
 * planes, to the relay windows. */
void Mover::add_ext(const MoveUnit& mu, size_t k, char* dst, bool hot, bool deposit) {
    const rad_weight h = mu.weights[k];
    const WeightInfo& w = prog_->weights[h];
    if (w.stored_bytes <= 0) return;                  /* nothing to read, and nothing to place */
    FileExt e{ (int64_t)w.file_offset, w.stored_bytes, dst, hot, deposit, nullptr, h };
    if (xtrace_) {
        e.xunit = (int32_t)(&mu - plan_->units.data());
        e.xj = xtrace_->join(e.xunit);
    }
    if (ram_of(h) || !weight_file_direct(w, prog_->ctx.world_size)) {
        e.w = &w;
        frel_.push_back(e);
    } else {
        fext_.push_back(e);
    }
}

/* Container bytes [off, off + bytes) into `in`, through one aligned read: the span is widened to
 * the O_DIRECT block on both sides, `*skew` is where `off` landed in the buffer. Each thread has its
 * own input, so reads on the aligned fast path run at once; the container's last bytes, which
 * DirectFile reads through its single bounce buffer, are read one thread at a time. */
int Mover::read_aligned(int64_t off, int64_t bytes, RelayIn* in, int64_t* skew) {
    if (!in || off < 0 || bytes <= 0) return RAD_E_INVAL;
    const int64_t A = DirectFile::alignment();
    if (bytes > INT64_MAX - off) return RAD_E_INVAL;
    const int64_t a0 = off / A * A;
    if (off + bytes - a0 > INT64_MAX - A) return RAD_E_INVAL;
    const int64_t n = align_up(off + bytes - a0, A);
#if defined(_WIN32)
    // The requested end can fit while the end of its final block does not.
    if ((file_.owner_ || backing_) && n > INT64_MAX - a0) {
        if (backing_) backing_->refuse_untracked();
        if (file_.owner_) file_.owner_->receipt_.refuse();
        return RAD_E_INVAL;
    }
    if (backing_) {
        if (relay_in_.empty() || in < relay_in_.data() ||
            in >= relay_in_.data() + relay_in_.size()) {
            backing_->refuse_untracked();
            if (file_.owner_) file_.owner_->receipt_.refuse();
            return RAD_E_STATE;
        }
        const int slot = static_cast<int>(in - relay_in_.data());
        const int rc = backing_->ensure_input(slot, n, in->p, in->cap);
        if (rc < 0) {
            RAD_ERR("W5 rank %d relay %d needs %lld bytes, has %lld, status %d",
                    plan_->rank, slot, (long long)n, (long long)in->cap, rc);
            if (file_.owner_) file_.owner_->receipt_.refuse();
            return rc;
        }
    } else
#endif
    if (in->cap < n) {
        host_free(in->p);
        in->p = (uint8_t*)host_alloc(A, n);
        in->cap = in->p ? n : 0;
        if (!in->p) {
            RAD_ERR("file tier: no %s of host memory for a relayout's input", humanb(n).c_str());
            return RAD_E_NOMEM;
        }
    }
    *skew = off - a0;
    const int64_t size = file_.size();
    if (size >= 0 && a0 + n > size) {
        std::lock_guard<std::mutex> lk(file_mu_);
        return file_.read((uint64_t)a0, off + bytes - a0, in->p, in->cap);
    }
    return file_.read((uint64_t)a0, off + bytes - a0, in->p, in->cap);
}

/* One weight relaid on the read: its selected planes, whole ranges of the container
 * (WeightInfo::file_plane_offset), read as one span into this thread's input, then the kernel's
 * relayout writes the stored form to `dst`. A weight the RAM store holds is copied from there. */
int Mover::read_relaid(const WeightInfo& w, void* dst, int64_t dst_cap, RelayIn* in) {
    if (w.stored_bytes > dst_cap) {
        RAD_ERR("file tier: '%s' relays to %s and the window has %s for it", w.name.c_str(),
                humanb(w.stored_bytes).c_str(), humanb(dst_cap).c_str());
        return RAD_E_SCRATCH;
    }
    const auto h = (size_t)(&w - prog_->weights.data());
    if (h < ram_at_.size() && ram_at_[h]) {
        std::memcpy(dst, ram_at_[h], (size_t)w.stored_bytes);
        return RAD_OK;
    }
    if (weight_file_direct(w, prog_->ctx.world_size)) {
        /* Stored as it lies, in a unit with relaid weights: read and copied out. */
        int64_t skew = 0;
        RAD_TRY(read_aligned((int64_t)w.file_offset, w.stored_bytes, in, &skew));
        std::memcpy(dst, in->p + skew, (size_t)w.stored_bytes);
        return RAD_OK;
    }
    if (!relayout_ || w.n_sel <= 0) {
        RAD_ERR("file tier: '%s' (%s) is relaid on the read and the mover was given no relayout",
                w.name.c_str(), w.layout_tag.c_str());
        return RAD_E_STATE;
    }
    RadTensor pt[RAD_ENC_MAX_PLANES];
    weight_planes(w, pt);
    int64_t lo = INT64_MAX, hi = 0;
    for (int k = 0; k < w.n_sel; ++k) {
        const int64_t len = pt[k].shape[0] * rad_dtype_bytes(pt[k].dtype, pt[k].shape[1]);
        /* The container's record of the plane must cover the extent the relayout reads: a
         * shorter plane would relay bytes of the next one. */
        if (len <= 0 || w.file_plane_bytes[k] < len) {
            RAD_ERR("file tier: '%s' plane %d is %lld bytes in the container and the relayout "
                    "reads %lld", w.name.c_str(), k, (long long)w.file_plane_bytes[k],
                    (long long)len);
            return RAD_E_FORMAT;
        }
        lo = std::min(lo, (int64_t)w.file_plane_offset[k]);
        hi = std::max(hi, (int64_t)w.file_plane_offset[k] + len);
    }
    if (hi - lo > RAD_PLACE_FILE_WINDOW_BYTES) {
        RAD_ERR("file tier: '%s' reads its planes from a %s span, more than the %s the planner "
                "admitted", w.name.c_str(), humanb(hi - lo).c_str(),
                humanb(RAD_PLACE_FILE_WINDOW_BYTES).c_str());
        return RAD_E_SCRATCH;
    }
    int64_t skew = 0;
    RAD_TRY(read_aligned(lo, hi - lo, in, &skew));
    for (int k = 0; k < w.n_sel; ++k)
        pt[k].data = in->p + skew + ((int64_t)w.file_plane_offset[k] - lo);
    const int st = relayout_(w, pt, dst, w.stored_bytes);
    if (st < 0)
        RAD_ERR("file tier: relaying '%s' (%s) on the read failed: %s", w.name.c_str(),
                w.layout_tag.c_str(), rad_strerror(st));
    return st;
}

/* What build_ram_store keeps of a weight: the bytes a stage would have read -- the container's
 * where it is stored as it lies, the relayout's where it is not. ram_at_ is empty while the store
 * fills, so nothing is copied from a half-filled block. */
int Mover::read_held(const WeightInfo& w, void* dst, int64_t dst_cap, RelayIn* in) {
    if (w.stored_bytes > dst_cap) {
        RAD_ERR("expert ram: '%s' holds %s and its place has %s", w.name.c_str(),
                humanb(w.stored_bytes).c_str(), humanb(dst_cap).c_str());
        return RAD_E_SCRATCH;
    }
    return read_relaid(w, dst, dst_cap, in);
}

#if defined(_WIN32)
// A partial thread launch must join its readers before jobs, relay buffers
// or the file can unwind. Catch worker exceptions on the originating thread.
template<class Work>
static bool guarded_relay(int count, Work& work) noexcept {
    std::atomic<bool> failed{false};
    auto run = [&](int t) noexcept {
        try {
            work(t);
        } catch (...) {
            failed = true;
        }
    };
    try {
        std::vector<std::jthread> readers;
        for (int t = 1; t < count; ++t) readers.emplace_back(run, t);
        run(0);
    } catch (...) {
        return false;
    }
    return !failed;
}
#endif

int Mover::build_ram_store(int64_t* bytes) {
    if (bytes) *bytes = 0;
    if (!plan_ || !prog_ || ram_) return RAD_E_STATE;
#if defined(_WIN32)
    struct BackingFillGuard {
        brl::brt::RankBacking* backing = nullptr;
        brl::brt::RankMoverFile* file_owner = nullptr;
        uint8_t** ram = nullptr;
        int64_t* ram_bytes = nullptr;
        std::vector<const uint8_t*>* ram_at = nullptr;
        bool committed = false;
        ~BackingFillGuard() {
            if (!backing || committed) return;
            if (ram && *ram) backing->free_store(*ram);
            if (ram_bytes) *ram_bytes = 0;
            if (ram_at) ram_at->clear();
            (void)backing->end_fill(false, 0);
            if (file_owner) file_owner->receipt_.refuse();
        }
    } fill_guard{nullptr, file_.owner_, &ram_, &ram_bytes_, &ram_at_, false};
    if (backing_) {
        if (!file_.owner_ || !backing_->begin_fill(plan_->ram_bytes) || !check_threaded_file()) {
            if (file_.owner_) file_.owner_->receipt_.refuse();
            (void)backing_->end_fill(false, 0);
            return RAD_E_STATE;
        }
        fill_guard.backing = backing_;
        // A cold fill sees only the RAM subset. The first routed step may
        // dispatch any disk weight to any worker. Provision the charged
        // maxima while the tracker still permits allocations.
        const auto& cost = backing_->tracker_.cost();
        if (relay_threads_ < 1 || relay_threads_ > brl::brt::rank_tiers::workers)
            return RAD_E_STATE;
        relay_in_.resize(static_cast<size_t>(relay_threads_));
        if (cost.input_max) {
            for (int i = 0; i < relay_threads_; ++i) {
                auto& input = relay_in_[static_cast<size_t>(i)];
                RAD_TRY(backing_->ensure_input(i, cost.input_max, input.p, input.cap));
            }
        }
        if (cost.bounce) RAD_TRY(file_.f_.bounce_ready());
        RAD_INFO("threaded rank %d: prepared %d relay inputs of %lld bytes, EOF bounce %lld",
                 plan_->rank, relay_threads_, (long long)cost.input_max, (long long)cost.bounce);
    }
#endif
    if (plan_->ram_units <= 0) {
#if defined(_WIN32)
        if (backing_) {
            if (plan_->ram_bytes != 0 || !check_threaded_file() || !backing_->end_fill(true, 0))
                return RAD_E_STATE;
            fill_guard.committed = true;
        }
#endif
        return RAD_OK;
    }
    if (!file_.ok()) {
        RAD_ERR("expert ram: the plan holds %lld units in RAM and the container is not open for "
                "the file tier", (long long)plan_->ram_units);
        return RAD_E_STATE;
    }
    const auto t0 = std::chrono::steady_clock::now();

    /* The layout: each held unit at the stager's packing, every weight at its offset in the
     * unit, in plan order. */
    struct Job { const WeightInfo* w; rad_weight h; int64_t off, cap; };
    std::vector<Job> jobs;
    int64_t at = 0, units = 0;
    for (const MoveUnit& mu : plan_->units) {
        if (!mu.ram_held) continue;
        if (mu.tier != Tier::SSD || !mu.file_direct) {
            RAD_ERR("expert ram: a held unit of layer %d is not one the file tier reads",
                    (int)mu.layer);
            return RAD_E_STATE;
        }
        const int64_t need = align_up(mu.bytes, RAD_ALIGN_UNIT);
        for (size_t k = 0; k < mu.weights.size(); ++k) {
            const WeightInfo& w = prog_->weights[mu.weights[k]];
            if (w.stored_bytes <= 0) continue;
            if (mu.offset[k] + w.stored_bytes > need) {
                RAD_ERR("expert ram: '%s' (%s at %s in its unit) runs past the unit's %s",
                        w.name.c_str(), humanb(w.stored_bytes).c_str(),
                        humanb(mu.offset[k]).c_str(), humanb(need).c_str());
                return RAD_E_STATE;
            }
            jobs.push_back(Job{ &w, mu.weights[k], at + mu.offset[k], need - mu.offset[k] });
        }
        at += need;
        ++units;
    }
    /* Exactly what the planner charged and the host admission counted. */
    if (at != plan_->ram_bytes || units != plan_->ram_units) {
        RAD_ERR("expert ram: the plan charged %s for %lld units and they take %s for %lld",
                humanb(plan_->ram_bytes).c_str(), (long long)plan_->ram_units, humanb(at).c_str(),
                (long long)units);
        return RAD_E_STATE;
    }
#if defined(_WIN32)
    if (backing_) ram_ = backing_->alloc_store(at);
    else
#endif
    ram_ = (uint8_t*)host_alloc(RAD_ALIGN_UNIT, at);
    if (!ram_) {
        RAD_ERR("expert ram: no %s of host memory for --expert-ram-mib", humanb(at).c_str());
        return RAD_E_NOMEM;
    }

    if ((int)relay_in_.size() < relay_threads_) relay_in_.resize((size_t)relay_threads_);
    std::atomic<size_t> next_job{ 0 };
    std::atomic<int> failed{ RAD_OK };
    auto work = [&](int t) {
        for (size_t j; failed.load() == RAD_OK && (j = next_job.fetch_add(1)) < jobs.size();) {
            const Job& jb = jobs[j];
            const int rc = read_held(*jb.w, ram_ + jb.off, jb.cap, &relay_in_[(size_t)t]);
            if (rc < 0) failed.store(rc);
        }
    };
#if defined(_WIN32)
    if (file_.owner_) {
        const int nt = (int)std::min<size_t>(relay_threads_, std::max<size_t>(1, jobs.size()));
        if (!guarded_relay(nt, work) || failed.load() < 0 || !check_threaded_file()) {
            file_.owner_->receipt_.refuse();
            if (failed.load() == RAD_OK) failed.store(RAD_E_IO);
        }
    } else
#endif
    {
        std::vector<std::thread> th;
        for (int t = 1; t < relay_threads_ && (size_t)t < jobs.size(); ++t) th.emplace_back(work, t);
        work(0);
        for (std::thread& x : th) x.join();
    }
    if (failed.load() != RAD_OK) {
#if defined(_WIN32)
        if (backing_) backing_->free_store(ram_);
        else
#endif
        {
            host_free(ram_);
            ram_ = nullptr;
        }
        return failed.load();
    }
    ram_at_.assign(prog_->weights.size(), nullptr);
    for (const Job& jb : jobs) ram_at_[(size_t)jb.h] = ram_ + jb.off;
    ram_bytes_ = at;
#if defined(_WIN32)
    if (backing_) {
        if (!check_threaded_file() || !backing_->end_fill(true, at)) return RAD_E_STATE;
        fill_guard.committed = true;
    }
#endif
    if (bytes) *bytes = at;
    RAD_INFO("expert ram: rank %d holds %lld routed units (%zu weights), %s of ordinary RAM, read "
             "and relaid in %.1f s on %d threads; a read copies them into the pinned windows",
             plan_->rank, (long long)units, jobs.size(), humanb(at).c_str(),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
             std::min<int>(relay_threads_, (int)std::max<size_t>(jobs.size(), 1)));
    return RAD_OK;
}

/* The relay windows: frel_'s weights packed into the pinned read windows at their alignment (at
 * least 256 bytes), each window filled on up to relay_threads_ threads -- a memcpy from the RAM
 * store, or a read and a relayout -- then copied to the weights' destinations on the mover's
 * stream with the window's event recorded behind the copies. A window comes round again only
 * after its copies drained, as for the direct preads. */
int Mover::stage_relay(bool cpu_deposit) {
    const RadStream xs = transfer_stream();
    const int64_t W = RAD_PLACE_FILE_WINDOW_BYTES;
    if (!windows_ || n_windows_ <= 0) return RAD_E_STATE;
#if defined(_WIN32)
    if (backing_ && !backing_->serving_ready()) {
        backing_->refuse_untracked();
        if (file_.owner_) file_.owner_->receipt_.refuse();
        return RAD_E_STATE;
    }
    if ((file_.owner_ || backing_) && !check_threaded_file()) return RAD_E_IO;
#endif
    if ((int)relay_in_.size() < relay_threads_) relay_in_.resize((size_t)relay_threads_);
    const auto t_all = std::chrono::steady_clock::now();
    struct Job { size_t r; int64_t wo; };
    std::vector<Job> jobs;
    size_t i = 0;
    while (i < frel_.size()) {
        const int w = win_next_;
        win_next_ = (win_next_ + 1) % n_windows_;
        char* win = windows_ + (int64_t)w * W;
        if (win_rec_[(size_t)w]) {
            const auto t0 = std::chrono::steady_clock::now();
            RAD_TRY(rad_event_sync(win_ev_[(size_t)w]));
            stats_.ssd_wait_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now() - t0).count();
            win_rec_[(size_t)w] = 0;
        }
#if defined(_WIN32)
        // Entry covered the first window. A peer may refuse between windows.
        if (i != 0 && file_.owner_ && !check_threaded_file()) return RAD_E_IO;
#endif
        jobs.clear();
        int64_t used = 0, held_bytes = 0;
        bool all_held = true;
        while (i < frel_.size()) {
            const FileExt& e = frel_[i];
            const int64_t a = std::max<int64_t>(e.w->align > 0 ? e.w->align : RAD_ALIGN_UNIT, 256);
            const int64_t wo = align_up(used, a);
            if (wo + e.bytes > W) break;
            jobs.push_back(Job{ i, wo });
            used = wo + e.bytes;
            if (ram_of(e.h)) held_bytes += e.bytes;
            else all_held = false;
            ++i;
        }
        if (jobs.empty()) {
            RAD_ERR("file tier: '%s' is %s, more than a %s read window", frel_[i].w->name.c_str(),
                    humanb(frel_[i].bytes).c_str(), humanb(W).c_str());
            return RAD_E_SCRATCH;
        }
        std::vector<int> rc(jobs.size(), RAD_OK);
        std::atomic<size_t> next{ 0 };
        auto work = [&](int t) {
            for (size_t j; (j = next.fetch_add(1)) < jobs.size();) {
                const Job& jb = jobs[j];
                rc[j] = read_relaid(*frel_[jb.r].w, win + jb.wo, W - jb.wo, &relay_in_[(size_t)t]);
            }
        };
        /* A few held experts copy faster than a thread starts; a read, a relayout or a full
         * window is worth the threads. */
        const int nt = all_held && held_bytes < ((int64_t)16 << 20)
                           ? 1 : (int)std::min<size_t>((size_t)relay_threads_, jobs.size());
#if defined(_WIN32)
        if (file_.owner_) {
            if (!guarded_relay(nt, work)) {
                if (backing_) backing_->refuse_untracked();
                file_.owner_->receipt_.refuse();
                return RAD_E_IO;
            }
        } else
#endif
        {
            std::vector<std::thread> th;
            for (int t = 1; t < nt; ++t) th.emplace_back(work, t);
            work(0);
            for (std::thread& x : th) x.join();
        }
        for (size_t j = 0; j < jobs.size(); ++j) RAD_TRY(rc[j]);
#if defined(_WIN32)
        if (file_.owner_ && !check_threaded_file()) return RAD_E_IO;
#endif
        for (const Job& jb : jobs) {
            const FileExt& e = frel_[jb.r];
            if (e.deposit && cpu_deposit) {
                std::memcpy(e.dst, win + jb.wo, (size_t)e.bytes);
            } else {
                note_write(e.dst, e.bytes);
                RAD_TRY(rad_memcpy_async(e.dst, win + jb.wo, e.bytes, xs));
            }
            if (ram_of(e.h)) {
                ++stats_.ram_weights;
                stats_.ram_bytes += (uint64_t)e.bytes;
                if (xtrace_) xtrace_->read(e.xunit, (int32_t)e.h, e.bytes, XSource::Ram, e.xj);
            } else {
                ++stats_.relaid_weights;
                stats_.relaid_bytes += (uint64_t)e.bytes;
                /* A drive read like a direct one: the expert SSD traffic ssd_reads names. Its
                 * bytes are what the drive gave, the planes (or the stored form as it lies). */
                const int64_t drive = weight_file_direct(*e.w, prog_->ctx.world_size)
                                          ? e.w->stored_bytes : weight_plane_bytes(*e.w);
                ++stats_.ssd_reads;
                stats_.ssd_bytes += (uint64_t)drive;
                if (xtrace_) xtrace_->read(e.xunit, (int32_t)e.h, drive, XSource::Relaid, e.xj);
            }
        }
        RAD_TRY(rad_event_record(win_ev_[(size_t)w], xs));
        win_rec_[(size_t)w] = 1;
    }
    stats_.relay_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now() - t_all).count();
    return RAD_OK;
}

void Mover::release_slot(int32_t unit) {
    const int rec = free_move_record();
    if (rec < 0) { ++stats_.no_record; return; }
    UnitState& us = unit_[(size_t)unit];
    Move& m = moves_[(size_t)rec];
    m.state = Move::State::Published;    /* nothing to copy; it is already "landed" */
    m.kind = Move::Kind::Release;
    m.unit = unit;
    m.slab_slot = us.slab_slot;
    m.pool_slot = -1;
    us.slab_slot = -1;
    republish(unit);                     /* the pointer stops naming the slot before the barrier */
}

int Mover::issue(const Swap& s, HeatEngine* heat) {
    if (!plan_ || !plan_->dynamic) return RAD_OK;

    /* Hole conservation (EVICT): for a pooled class demotion, heat stays primary; among
     * demotable own-region units within kMiddleTieEps of the victim's heat, prefer the slot
     * nearest the middle frontier (highest slab_slot) so demotions retreat the frontier cleanly
     * with zero migration. Cleanly transfers HeatEngine::busy_ when re-pointing. */
    Swap eff = s;
    if (eff.demote >= 0 && (size_t)eff.demote < unit_.size() && heat) {
        const UnitState& ds = unit_[(size_t)eff.demote];
        if (ds.klass >= 0 && ds.slab_slot >= 0) {
            const ClassPools& cpd = pools_[(size_t)ds.klass];
            if (cpd.arena && !cpd.is_flex(ds.slab_slot)) {
                static constexpr float kMiddleTieEps = 0.05f;
                const float h0 = heat->heat(eff.demote);
                int64_t best_slot = ds.slab_slot;
                int32_t best_u = eff.demote;
                for (int32_t u = 0; u < (int32_t)unit_.size(); ++u) {
                    if (u == eff.demote) continue;
                    const UnitState& us = unit_[(size_t)u];
                    if (us.klass != ds.klass || us.slab_slot <= best_slot ||
                        cpd.is_flex(us.slab_slot) || unit_in_flight(u))
                        continue;
                    if (!heat->can_demote_unit(u)) continue;
                    if (heat->heat(u) <= h0 + kMiddleTieEps) {
                        best_slot = us.slab_slot;
                        best_u = u;
                    }
                }
                if (best_u != eff.demote) {
                    heat->set_busy(eff.demote, false);
                    heat->set_busy(best_u, true);
                    eff.demote = best_u;
                }
            }
        }
    }

    auto one = [&](int32_t unit, bool promote) -> bool {
        if (unit < 0) return false;
        UnitState& us = unit_[(size_t)unit];
        if (us.klass < 0) return false;
        ClassPools& cp = pools_[(size_t)us.klass];

        /* A unit that kept its host copy is dropped, not demoted: its pool slot still holds its
         * bytes, so there is nothing to copy and no second pool slot to take. */
        if (!promote && us.pool_slot >= 0 && us.slab_slot >= 0) return drop(unit, heat) >= 0;

        /* A hot-cache unit has no pool slot to demote into and needs none:
         * the container holds its bytes, so the eviction is bookkeeping — free the slot,
         * publish null, and the file stager reads the expert again if routing asks for it.
         * The quarantine below is the same as any demotion's: kernels issued in earlier
         * layers may still name the slot. */
        if (!promote && us.hot && us.slab_slot >= 0) {
            /* BRT M2: a protected layout drops a hot unit only onto a RAM-store copy. */
            if (protect_ && !copy_survives(unit, Home::Slab)) {
                ++prot_.hot_drops_refused;
                return false;
            }
            const int rec = free_move_record();
            if (rec < 0) { ++stats_.no_record; return false; }
            if (check_compute() < 0) return false;
            Move& m = moves_[(size_t)rec];
            m.state = Move::State::Published;    /* nothing to copy: the drive still has it */
            m.kind = Move::Kind::Evict;
            m.unit = unit;
            m.slab_slot = us.slab_slot;
            m.pool_slot = -1;
            us.slab_slot = -1;
            us.tier = Tier::SSD;
            us.site = Site::DeviceStaged;
            us.hot = false;
            republish(unit);                     /* the pointer stops naming the slot first */
            ++stats_.demotions;
            ++stats_.dropped;                    /* a copyless demotion, like a lent unit's drop */
            if (protect_) ++prot_.hot_drops_backed;
            if (xtrace_) xtrace_->transition(XKind::HotDrop, unit, us.bytes, xbacked(unit));
            if (heat) {
                heat->set_evictable(unit, false);
                heat->set_tier(unit, Tier::SSD);
                heat->set_busy(unit, true);
            }
            return true;
        }

        if (promote) {
            /* Swaps may spend the shared middle buffer down to 0 (allow_shadow=true), matching
             * expert_tiered's shadow-slot semantics, and spill into covered lent strips. */
            const int64_t slot = slab_take(cp, true, true);
            if (slot < 0) {
                ++stats_.starved_slab;
                /* The slots kept free were too few for this step's swaps: all of them, for a
                 * while (balance). */
                if (cfg_.turnover_adaptive) turn_boost_ = kTurnBoost;
                return false;
            }
            if (promote_to(unit, slot) < 0) { slab_give(cp, slot); return false; }
            return true;
        }

        /* Every refusal comes before pool_slot_for, which may take a donor's host copy
         * (donor_slot) that a failed demotion could not give back. */
        if (us.slab_slot < 0) return false;
        const int rec = free_move_record();
        if (rec < 0) { ++stats_.no_record; return false; }
        if (check_compute() < 0) return false;
        const int64_t g = pool_slot_for(unit, heat);
        if (g < 0) { ++stats_.starved_pool; return false; }
        /* D2H out of the slab; the slab layout matches the pool layout, so a straight copy. */
        queue_move_copy(cp.pool_ptr(g), cp.slot_ptr(us.slab_slot), us.bytes,
                        rec);
        Move& m = moves_[(size_t)rec];
        m.kind = Move::Kind::Demote;
        m.slab_slot = us.slab_slot;
        m.pool_slot = g;
        stats_.d2h_bytes += (uint64_t)us.bytes;
        m.state = Move::State::Copying;
        m.unit = unit;
        ++copying_[(size_t)unit];
        return true;
    };

    const bool up = one(eff.promote, true);
    const bool down = one(eff.demote, false);
    /* A half-issued swap is legal: the halves supply each other, so the missing one goes out on
     * a later dispatch. A unit no move will publish must not stay busy, or the heat engine would
     * never consider it again, with no counter showing why. */
    if (heat) {
        if (!up) heat->set_busy(eff.promote, false);
        if (!down) heat->set_busy(eff.demote, false);
    }
    return (up || down) ? RAD_OK : RAD_E_FULL;
}

/* ------------------------------------------------------------------ the loan */

int Mover::lend_from(int lender, const std::vector<LoanStrip>& strips) {
    if (!plan_ || !plan_->dynamic) return RAD_OK;      /* a static plan never moves a unit */
    if (lender < 0 || lender >= kLenders) return RAD_E_INVAL;
    for (const ClassPools& cp : pools_)
        for (const ClassPools::Lent& l : cp.lent)
            if (l.lender == lender) {
                RAD_ERR("mover: lend_from called twice for one lender; its slots are carved once");
                return RAD_E_STATE;
            }
    for (const ByteArena* ar : arenas())
        for (const ByteArena::Lend& l : ar->lend)
            if (l.lender == lender) {
                RAD_ERR("mover: lend_from called twice for one lender; its arena strips are carved once");
                return RAD_E_STATE;
            }

    /* Slots go to classes with promotable units in the pinned pool, in proportion to their
     * bytes, and never more slots than such units, since a slot no unit can fill is wasted.
     * For a two-frontier pooled arena, side 0 acts as the arena representative, claiming whole
     * `ar->seg_bytes` strips shared dynamically between both classes (and never destroyed on recall). */
    const size_t nc = pools_.size();
    std::vector<int64_t> want_bytes(nc, 0), got_bytes(nc, 0);
    for (size_t u = 0; u < unit_.size(); ++u) {
        const UnitState& us = unit_[u];
        if (us.klass < 0 || us.tier != Tier::HostPinned || us.pool_slot < 0) continue;
        if (!plan_->units[u].movable) continue;
        want_bytes[(size_t)us.klass] += pools_[(size_t)us.klass].stride;
    }
    std::vector<double> weight(nc, 0.0);
    for (size_t c = 0; c < nc; ++c) {
        const ClassPools& cp = pools_[c];
        if (cp.arena) {
            if (cp.arena_side != 0) continue;
            const int c1 = cp.arena->klass[1];
            const int64_t btot = want_bytes[c] +
                                 ((c1 >= 0 && (size_t)c1 < nc) ? want_bytes[(size_t)c1] : 0);
            want_bytes[c] = btot;
            weight[c] = (double)btot;
        } else if (cp.stride > 0) {
            weight[c] = (double)want_bytes[c];
        }
    }

    /* Every stretch, top down. Classes take turns in proportion to their weight, so each stretch
     * holds each class's share regardless of the order the stretches arrive in. For a pooled
     * arena, cut low-waste `seg_bytes` strips while they fit, then fall back to `widest` (shared
     * single-slot) and side-0 stride on small KV remainders so no stretch tail is wasted. */
    struct Cut { int64_t need; char* p; int64_t bytes; };
    std::vector<std::vector<Cut>> cuts(nc);
    for (const LoanStrip& st : strips) {
        if (!st.top || st.bytes <= (int64_t)RAD_ALIGN_UNIT || st.unit_bytes <= 0 ||
            st.unit_tokens <= 0)
            continue;
        char* const bottom = st.top - st.bytes;
        /* The top alignment unit stays empty. A kernel assembling a packed code window reads a
         * few bytes past its slot; past the stretch's top is memory that is not the slab's (the
         * next layer's blocks, or at the end of the carve possibly unmapped memory). */
        char* cur = align_down_ptr(st.top - RAD_ALIGN_UNIT);
        for (;;) {
            int best = -1;
            int64_t best_sz = 0;
            double best_k = 0.0;
            for (size_t c = 0; c < nc; ++c) {
                if (weight[c] <= 0.0 || got_bytes[c] >= want_bytes[c]) continue;
                const ClassPools& cp = pools_[c];
                int64_t sz = 0;
                if (cp.arena) {
                    const int64_t avail = cur - bottom;
                    if (avail >= cp.arena->seg_bytes &&
                        align_down_ptr(cur - cp.arena->seg_bytes) >= bottom)
                        sz = cp.arena->seg_bytes;
                    else if (avail >= cp.arena->widest &&
                             align_down_ptr(cur - cp.arena->widest) >= bottom)
                        sz = cp.arena->widest;
                    else if (cp.stride > 0 && avail >= cp.stride &&
                             align_down_ptr(cur - cp.stride) >= bottom)
                        sz = cp.stride;
                } else if (cp.stride > 0 && cur - bottom >= cp.stride &&
                           align_down_ptr(cur - cp.stride) >= bottom) {
                    sz = cp.stride;
                }
                if (sz <= 0) continue;
                const double k = (double)(got_bytes[c] + sz) / weight[c];
                if (best < 0 || k < best_k) { best = (int)c; best_sz = sz; best_k = k; }
            }
            if (best < 0) break;
            char* p = align_down_ptr(cur - best_sz);
            /* The loan that covers this slot reaches its lowest byte. */
            const int64_t depth = st.top - p;
            const int64_t need = (depth + st.unit_bytes - 1) / st.unit_bytes * st.unit_tokens;
            cuts[(size_t)best].push_back(Cut{ need, p, best_sz });
            got_bytes[(size_t)best] += best_sz;
            cur = p;
        }
    }

    /* Smallest loan first, so any loan covers a prefix of the slots and the deepest slot, which
     * the owner wants back first, is given back first. */
    int64_t n_new = 0, bytes_new = 0, n_arena_strips = 0, bytes_arena = 0, arena_slot_records = 0;
    for (size_t c = 0; c < nc; ++c) {
        if (cuts[c].empty()) continue;
        ClassPools& cp = pools_[c];
        std::stable_sort(cuts[c].begin(), cuts[c].end(),
                         [](const Cut& x, const Cut& y) { return x.need < y.need; });
        if (cp.arena) {
            for (const Cut& k : cuts[c]) {
                cp.arena->lend_segment(k.p, lender, k.need, k.bytes);
                bytes_arena += k.bytes;
                arena_slot_records += cp.stride > 0 ? k.bytes / cp.stride : 1;
            }
            n_arena_strips += (int64_t)cuts[c].size();
            continue;
        }
        ClassPools::Lent l;
        l.lender = lender;
        l.seg = cp.slab.add_segment((int64_t)cuts[c].size());
        l.first = cp.slab.seg_lo(l.seg);
        /* Segments are appended in the same order as their pointers, so slot_ptr's
         * `slot - n_fixed` indexes flex_ptr directly. */
        if (l.first != cp.n_fixed + (int64_t)cp.flex_ptr.size()) {
            RAD_ERR("mover: a lent segment starts at slot %lld with %zu lent slots before it",
                    (long long)l.first, cp.flex_ptr.size());
            return RAD_E_STATE;
        }
        for (const Cut& k : cuts[c]) { cp.flex_ptr.push_back(k.p); l.need.push_back(k.need); }
        cp.lent.push_back(std::move(l));
        n_new += (int64_t)cuts[c].size();
        bytes_new += (int64_t)cuts[c].size() * cp.stride;
    }
    if (n_new <= 0 && n_arena_strips <= 0) return RAD_OK;

    /* A record for every lendable slot (including pooled arena lent strip slots so a full loan
     * fills in 1-2 steps without hitting no_record). */
    const int64_t add_recs = n_new + arena_slot_records;
    if (add_recs > 0) {
        const size_t had = moves_.size();
        moves_.resize(had + (size_t)add_recs);
        for (size_t i = had; i < moves_.size(); ++i)
            RAD_TRY(rad_event_create_as(&moves_[i].ev, RAD_EVENT_LOCAL | RAD_EVENT_ACQUIRE_SYSTEM));
    }

    if (n_new > 0)
        RAD_INFO("mover: %lld slots can be lent out of the %s (%s), filled as it lends them",
                 (long long)n_new, lender_name(lender), humanb(bytes_new).c_str());
    if (n_arena_strips > 0)
        RAD_INFO("mover: %lld shared strips can be lent out of the %s into the two-frontier arena (%s)",
                 (long long)n_arena_strips, lender_name(lender), humanb(bytes_arena).c_str());
    count_flex();
    return RAD_OK;
}

int64_t Mover::lendable_bytes() const {
    if (!plan_ || !plan_->dynamic) return 0;
    std::vector<int64_t> n(pools_.size(), 0);
    for (size_t u = 0; u < unit_.size(); ++u) {
        const UnitState& us = unit_[u];
        if (us.klass < 0 || us.tier != Tier::HostPinned || us.pool_slot < 0) continue;
        if (!plan_->units[u].movable) continue;
        ++n[(size_t)us.klass];
    }
    int64_t b = 0;
    for (size_t c = 0; c < pools_.size(); ++c)
        if (pools_[c].stride > 0) b += n[c] * (pools_[c].stride + (int64_t)RAD_ALIGN_UNIT);
    return b > 0 ? b + 2 * (int64_t)RAD_ALIGN_UNIT : 0;
}

int Mover::set_loan(int lender, int64_t amount) {
    if (lender < 0 || lender >= kLenders) return RAD_E_INVAL;
    if (lender == kLendKV && loan_[lender] != std::max<int64_t>(amount, 0)) ++stats_.loan_changes;
    loan_[lender] = amount > 0 ? amount : 0;
    for (ClassPools& cp : pools_) {
        for (const ClassPools::Lent& l : cp.lent) {
            if (l.lender != lender) continue;
            const int64_t n = std::upper_bound(l.need.begin(), l.need.end(), loan_[lender]) -
                              l.need.begin();
            if (cp.slab.target(l.seg) != l.first + n) {
                if (l.first + n < cp.slab.target(l.seg)) cp.strand_check = true;
                cp.slab.set_target(l.seg, l.first + n);
            }
        }
        /* For pooled arena classes, close any claimed lent strip whose `need` now exceeds the
         * loan, immediately releasing idle strips and flagging occupied ones for copyless drop. */
        if (cp.arena) {
            for (int seg = 1; seg < cp.slab.n_segments(); ++seg) {
                const int64_t sidx = (size_t)seg < cp.strip_idx.size() ? cp.strip_idx[(size_t)seg] : -1;
                if (sidx < 0) continue;
                const ByteArena::Lend& l = cp.arena->lend[(size_t)sidx];
                if (l.lender != lender) continue;
                const int64_t lo = cp.slab.seg_lo(seg);
                if (l.need > loan_[lender]) {
                    if (cp.slab.target(seg) > lo) cp.slab.set_target(seg, lo);
                    if (cp.slab.seg_idle(seg)) {
                        cp.strip_idx[(size_t)seg] = -1;
                        cp.arena->release(sidx);
                        ++stats_.pool_returns;
                    } else {
                        cp.strand_check = true;
                    }
                } else {
                    const int64_t full = lo + cp.slab.seg_n(seg);
                    if (cp.slab.target(seg) < full) cp.slab.set_target(seg, full);
                }
            }
        }
    }
    count_flex();
    return RAD_OK;
}

int64_t Mover::loan_held(int lender) const {
    int64_t t = 0;
    for (const ClassPools& cp : pools_)
        for (const ClassPools::Lent& l : cp.lent) {
            if (l.lender != lender) continue;
            const int64_t top = cp.slab.top_held(l.seg);
            if (top >= l.first) t = std::max(t, l.need[(size_t)(top - l.first)]);
        }
    for (const ByteArena* ar : arenas())
        t = std::max(t, ar->lent_held_max(lender));
    return t;
}

int64_t Mover::flex_capacity() const {
    int64_t n = 0;
    for (const ClassPools& cp : pools_) n += (int64_t)cp.flex_ptr.size() * cp.stride;
    for (const ByteArena* ar : arenas()) n += ar->lent_total_capacity();
    return n;
}

int64_t Mover::loan_ceiling(int lender) const {
    int64_t t = 0;
    for (const ClassPools& cp : pools_)
        for (const ClassPools::Lent& l : cp.lent)
            if (l.lender == lender && !l.need.empty()) t = std::max(t, l.need.back());
    for (const ByteArena* ar : arenas())
        t = std::max(t, ar->lent_ceiling(lender));
    return t;
}

void Mover::count_flex() {
    int64_t used = 0, offered = 0;
    for (const ClassPools& cp : pools_) {
        if (cp.arena || cp.flex_ptr.empty()) continue;
        used += cp.slab.held_from(cp.n_fixed) * cp.stride;
        for (const ClassPools::Lent& l : cp.lent)
            offered += (cp.slab.target(l.seg) - l.first) * cp.stride;
    }
    for (const ByteArena* ar : arenas()) {
        used += ar->lent_used_bytes();
        offered += ar->lent_offered_bytes(loan_);
    }
    flex_used_.store(used, std::memory_order_relaxed);
    flex_offered_.store(offered, std::memory_order_relaxed);
}

int Mover::seed_host_copies() {
    if (!cfg_.copyless_residents) return RAD_OK;   /* classic model: nothing to seed */
    /* After load, every resident movable unit holds its bytes in a slab slot but its host copy
     * (the pool slot assigned at init) is still empty. Fill it once, so the first demotion is a
     * copyless drop (drop) rather than a D2H. Copies are host-to-host here (the slab is the load
     * destination, host memory on the test backend and device memory on a card); on a card the
     * slab is device memory, so this is a one-time D2H per resident -- the same bytes the old
     * steady-state demotions copied every swap, paid once instead of forever. */
    int64_t n = 0, bytes = 0;
    RadStream s = mover_ ? mover_ : compute_;
    for (size_t u = 0; u < unit_.size(); ++u) {
        const UnitState& us = unit_[(size_t)u];
        if (us.pool_slot < 0 || us.slab_slot < 0 || us.klass < 0) continue;
        const ClassPools& cp = pools_[(size_t)us.klass];
        char* dst = cp.pool_ptr(us.pool_slot);
        const char* src = cp.slot_ptr(us.slab_slot);
        if (rad_memcpy_async(dst, src, us.bytes, s) < 0) return RAD_E_DEVICE;
        ++n;
        bytes += us.bytes;
    }
    if (n > 0 && s && rad_stream_sync(s) < 0) return RAD_E_DEVICE;
    if (n > 0)
        RAD_INFO("mover: seeded %lld resident host copies (%s) for copyless demotion",
                 (long long)n, humanb(bytes).c_str());
    seeded_ = true;   /* BRT M2: only now is a resident's pool slot a copy of its slab */
    return RAD_OK;
}

int Mover::drop(int32_t unit, HeatEngine* heat) {
    const int rec = free_move_record();
    if (rec < 0) { ++stats_.no_record; return RAD_E_FULL; }
    UnitState& us = unit_[(size_t)unit];
    Move& m = moves_[(size_t)rec];
    m.state = Move::State::Published;       /* nothing to copy: the host copy never went away */
    m.kind = Move::Kind::Drop;
    m.unit = unit;
    m.slab_slot = us.slab_slot;
    m.pool_slot = -1;
    us.slab_slot = -1;
    us.tier = Tier::HostPinned;
    us.site = Site::DeviceZeroCopy;
    republish(unit);                        /* the pointer stops naming the slot before the barrier */
    ++stats_.demotions;
    ++stats_.dropped;
    if (heat) {
        heat->set_tier(unit, Tier::HostPinned);
        heat->set_busy(unit, true);
    }
    return RAD_OK;
}

/* The pool is sized to its units, so it has a free slot only while a promotion passes through
 * quarantine. Without donors a cold budgeted unit stays pinned while swaps drop warmer lent units
 * instead; allowing up to n_turn KV-lent units per class to donate their host copies keeps both
 * regions turning over together.
 *
 * A donor loses its cheap recall: a recall or shrink must move it into a free budgeted slot or
 * back across the link (reclaim, balance). A donation leaves a budgeted slot free, but a later
 * admission can take it before recall. Donors are capped at the turnover slots and come
 * only from the KV cache's loan, so the arena's per-prompt recall stays an address change.
 *
 * The hottest unit (of the victim's layer, when asked) donates, since a donor later demoted needs
 * a pool slot of its own. Its pool slot has no reader: the unit is resident and the copy into the
 * slot waits on the gate. */
int64_t Mover::donor_slot(size_t klass, int32_t layer, HeatEngine* heat) {
    /* Copyless-resident model (--copyless-residents): a funded copy never needs a donor slot (its
     * demotion is a drop, its recall an address change), so donors are reached only by units that
     * own no funded copy - the unfunded residents the planner declined to seed and the classic
     * model's own demotions. Both take a donor exactly as the classic model does. */
    ClassPools& cp = pools_[klass];
    if (cp.n_donated >= cp.n_turn) return -1;
    DonorRank& d = donors_[klass];
    if (d.at != dispatch_) {
        d.at = dispatch_;
        d.by_layer.assign((size_t)std::max(n_layers_, 1), {});
        for (const ClassPools::Lent& l : cp.lent) {
            if (l.lender != kLendKV) continue;
            const int64_t lo = cp.slab.seg_lo(l.seg), hi = cp.slab.target(l.seg);
            for (int32_t u = 0; u < (int32_t)unit_.size(); ++u) {
                const UnitState& us = unit_[(size_t)u];
                if (us.klass != (int32_t)klass || us.slab_slot < lo || us.slab_slot >= hi) continue;
                const int32_t ul = plan_->units[(size_t)u].layer;
                if (ul < 0 || ul >= n_layers_) continue;
                d.by_layer[(size_t)ul].push_back({ heat ? heat->heat(u) : 0.0f, u });
            }
        }
        for (auto& v : d.by_layer) std::sort(v.begin(), v.end());
    }
    for (;;) {
        /* The hottest candidate of the layer asked for, or of every layer. */
        std::vector<std::pair<float, int32_t>>* pick = nullptr;
        if (layer >= 0) {
            if (layer < (int32_t)d.by_layer.size() && !d.by_layer[(size_t)layer].empty())
                pick = &d.by_layer[(size_t)layer];
        } else {
            for (auto& v : d.by_layer)
                if (!v.empty() && (!pick || v.back() > pick->back())) pick = &v;
        }
        if (!pick) return -1;
        const int32_t u = pick->back().second;
        pick->pop_back();
        UnitState& us = unit_[(size_t)u];
        if (us.klass != (int32_t)klass || us.pool_slot < 0 || us.slab_slot < 0) continue;
        if (us.tier != Tier::VRAM || us.site != Site::Device || !cp.slab.covered(us.slab_slot))
            continue;
        if ((heat && heat->busy(u)) || unit_in_flight(u)) continue;
        const int64_t g = us.pool_slot;
        us.pool_slot = -1;
        ++cp.n_donated;
        ++stats_.donated;
        return g;
    }
}

/* The prefill stager copies runs of neighbouring pool slots, and the pool starts in unit order,
 * so a demotion into another layer's slot splits runs in both layers on every later prompt.
 * Prefer a slot the unit's own layer started in, then a same-layer donor, then any free slot,
 * then any donor. */
int64_t Mover::pool_slot_for(int32_t unit, HeatEngine* heat) {
    const UnitState& us = unit_[(size_t)unit];
    ClassPools& cp = pools_[(size_t)us.klass];
    const int32_t layer = plan_->units[(size_t)unit].layer;
    const std::vector<int32_t>& home = pool_layer_[(size_t)us.klass];
    int64_t g = -1;
    if (layer >= 0) {
        g = pool_take(cp, [&](int64_t p) { return (size_t)p < home.size() && home[(size_t)p] == layer; });
        if (g < 0) g = donor_slot((size_t)us.klass, layer, heat);
    }
    if (g < 0) g = pool_take(cp);
    if (g < 0) g = donor_slot((size_t)us.klass, -1, heat);
    return g;
}

bool Mover::migrate(int32_t unit, HeatEngine* heat) {
    UnitState& us = unit_[(size_t)unit];
    ClassPools& cp = pools_[(size_t)us.klass];
    const int64_t to = slab_take(cp, /*allow_shadow=*/true, /*allow_flex=*/false);
    if (to < 0) return false;
    const int rec = free_move_record();
    if (rec < 0 || check_compute() < 0) {
        if (rec < 0) ++stats_.no_record;
        slab_give(cp, to);
        return false;
    }
    queue_move_copy(cp.slot_ptr(to), cp.slot_ptr(us.slab_slot), us.bytes, rec);
    Move& m = moves_[(size_t)rec];
    m.state = Move::State::Copying;
    m.kind = Move::Kind::Migrate;
    m.unit = unit;
    m.slab_slot = us.slab_slot;
    m.pool_slot = -1;
    m.to_slot = to;
    ++copying_[(size_t)unit];
    if (heat) heat->set_busy(unit, true);
    return true;
}

int Mover::promote_to(int32_t unit, int64_t slot) {
    UnitState& us = unit_[(size_t)unit];
    ClassPools& cp = pools_[(size_t)us.klass];
    const int rec = free_move_record();
    if (rec < 0) { ++stats_.no_record; return RAD_E_FULL; }
    RAD_TRY(check_compute());
    if (us.pool_slot < 0) return RAD_E_STATE;
    const void* src = cp.pool_ptr(us.pool_slot);
    Move& m = moves_[(size_t)rec];
    if (idle_fill_)
        RAD_DEBUG("mover (idle lent-slot fill): promote unit %d (layer %d) to slab slot %lld%s: "
                  "%p <- %p (pool slot %lld), %lld bytes", (int)unit,
                  (int)plan_->units[(size_t)unit].layer, (long long)slot,
                  cp.is_flex(slot) ? " (lent)" : "", (void*)cp.slot_ptr(slot), src,
                  (long long)us.pool_slot, (long long)us.bytes);
    queue_move_copy(cp.slot_ptr(slot), src, us.bytes, rec);
    m.kind = Move::Kind::Promote;
    m.slab_slot = slot;
    /* Copyless-resident model (--copyless-residents): a funded copy (MoveUnit::copy, seeded at
     * load) and a unit's own placement copy (a unit that came from the pool tier: the slot is
     * already its budgeted one, keeping it costs nothing) are kept for life, so the later
     * demotion is a copyless drop -- m.pool_slot = -1 means "keep it" (quarantine and retire only
     * free/clear when it is >= 0), exactly as the lent-slot case. An UNFUNDED resident recalled
     * over its host copy is released like the classic model: it stays unfunded, and its next
     * demotion is a classic D2H. */
    bool keep_copy = cfg_.copyless_residents && (plan_->units[(size_t)unit].copy ||
                                                 plan_->units[(size_t)unit].tier != Tier::VRAM);
    if (keep_copy && !cp.is_flex(slot)) {
        /* Keeping a unit's host copy when it promotes into a fixed VRAM slot turns a 1-slot
         * HostPinned unit into a 2-slot holder (fixed VRAM + pinned pool). Never let that spend
         * the budgeted free slots owed to lent-slot donors (cp.n_donated), or reclaim() will
         * find neither a free fixed slot nor a free pool slot and strand them. */
        int64_t pending_budget = 0;
        for (const Move& pm : moves_) {
            if (pm.state == Move::State::Free || pm.unit < 0) continue;
            if (unit_[(size_t)pm.unit].klass != us.klass) continue;
            if ((pm.kind == Move::Kind::Promote || pm.kind == Move::Kind::HostMigrate ||
                 pm.kind == Move::Kind::Evict) && pm.pool_slot >= 0)
                ++pending_budget;
            else if (pm.frees_slab() && pm.slab_slot >= 0 && !cp.is_flex(pm.slab_slot))
                ++pending_budget;
        }
        const int64_t avail_budget = cp.slab.seg_free(0) + cp.pool.n_free() + pending_budget;
        if (avail_budget < cp.n_donated) keep_copy = false;
    }
    m.pool_slot = (keep_copy || cp.is_flex(slot)) ? -1 : us.pool_slot;
    m.state = Move::State::Copying;
    m.unit = unit;
    ++copying_[(size_t)unit];
    stats_.h2d_bytes += (uint64_t)us.bytes;
    return RAD_OK;
}

int Mover::fill(size_t klass, int64_t room, HeatEngine* heat) {
    if (room <= 0) return RAD_OK;
    fill_cand_.clear();
    for (int32_t u = 0; u < (int32_t)unit_.size(); ++u) {
        const UnitState& us = unit_[(size_t)u];
        if (us.klass != (int32_t)klass || us.tier != Tier::HostPinned || us.pool_slot < 0) continue;
        if (!plan_->units[(size_t)u].movable) continue;
        if (heat && heat->busy(u)) continue;
        fill_cand_.push_back(FillCand{ heat ? heat->heat(u) : 0.0f, plan_->units[(size_t)u].layer, u });
    }
    std::stable_sort(fill_cand_.begin(), fill_cand_.end(),
                     [](const FillCand& a, const FillCand& b) { return a.h > b.h; });

    /* Hottest first; on an exact tie, the layer with the fewest resident units. Every promotion
     * here is issued before any retires, so the heat engine's resident count does not move during
     * the batch and `fill_added_` tracks it instead; otherwise a fill of a cold slab (all heats
     * zero) would put the whole batch into whichever layer was thinnest at the start. */
    std::fill(fill_added_.begin(), fill_added_.end(), 0);
    auto lidx = [&](int32_t layer) -> size_t {
        return (layer >= 0 && layer < n_layers_) ? (size_t)layer : (size_t)n_layers_;
    };
    using Key = std::pair<int32_t, int32_t>;                      /* (residents, layer) */
    int64_t issued = 0;
    for (size_t i = 0; i < fill_cand_.size() && issued < room;) {
        size_t j = i;
        while (j < fill_cand_.size() && fill_cand_[j].h == fill_cand_[i].h) ++j;
        fill_layers_.clear();
        for (size_t k = j; k-- > i;) {
            const int32_t l = fill_cand_[k].layer;
            const size_t idx = lidx(l);
            if (fill_by_layer_[idx].empty()) fill_layers_.push_back(l);
            fill_by_layer_[idx].push_back(fill_cand_[k].unit);
        }
        fill_heap_.clear();
        for (int32_t l : fill_layers_) {
            const size_t idx = lidx(l);
            const int32_t rc = heat ? heat->layer_residents(fill_by_layer_[idx].back()) : 0;
            fill_heap_.push_back({ rc + fill_added_[idx], l });
        }
        std::make_heap(fill_heap_.begin(), fill_heap_.end(), std::greater<Key>());
        bool stop = false;
        while (!fill_heap_.empty() && issued < room) {
            std::pop_heap(fill_heap_.begin(), fill_heap_.end(), std::greater<Key>());
            const Key k = fill_heap_.back();
            fill_heap_.pop_back();
            const size_t idx = lidx(k.second);
            std::vector<int32_t>& us = fill_by_layer_[idx];
            const int32_t u = us.back();
            us.pop_back();
            /* A lent slot, never a working one. Shadow and staging slots are what let a swap
             * happen, and a unit filled into one sits in the budgeted range where no loan shrink
             * returns it, so the reserve would be lost. */
            const int64_t slot = pools_[klass].slab.take_at_least(pools_[klass].n_fixed);
            if (slot < 0) { stop = true; break; }
            if (heat) heat->set_busy(u, true);
            if (promote_to(u, slot) < 0) {                   /* no record left: next time */
                pools_[klass].slab.add_free(slot);
                if (heat) heat->set_busy(u, false);
                stop = true;
                break;
            }
            ++issued;
            ++fill_added_[idx];
            if (!us.empty()) {
                fill_heap_.push_back({ k.first + 1, k.second });
                std::push_heap(fill_heap_.begin(), fill_heap_.end(), std::greater<Key>());
            }
        }
        for (int32_t l : fill_layers_) fill_by_layer_[lidx(l)].clear();
        if (stop) return RAD_OK;
        i = j;
    }
    return RAD_OK;
}

/* ---- Two-frontier opposing-ends pool helpers ---------------------------------------------- */
int Mover::class_index(const ClassPools& cp) const {
    for (size_t k = 0; k < pools_.size(); ++k)
        if (&pools_[k] == &cp) return (int)k;
    return -1;
}

std::vector<Mover::ByteArena*> Mover::arenas() const {
    return collect_unique_ptrs<ByteArena>(pools_, [](const ClassPools& cp) { return cp.arena.get(); });
}

void Mover::publish_gap() {
    uint64_t g = 0;
    for (const ByteArena* ar : arenas()) g += (uint64_t)std::max<int64_t>(0, ar->gap());
    stats_.pool_gap_bytes = g;
}

bool Mover::frontier_advance(ClassPools& cp, bool allow_shadow) {
    if (!cp.arena || cp.n_own >= cp.own_cap) return false;
    ByteArena& ar = *cp.arena;
    const int64_t floor = allow_shadow ? 0 : ar.mid_shadow;
    if (ar.gap() - cp.stride < floor) return false;
    ++cp.n_own;
    cp.slab.set_target(0, cp.n_own);
    ar.used[cp.arena_side] += cp.stride;
    ++stats_.pool_claims;
    stats_.pool_claimed_bytes += (uint64_t)cp.stride;
    publish_gap();
    return true;
}

void Mover::frontier_retreat(ClassPools& cp) {
    if (!cp.arena) return;
    const int64_t keep = std::max(cp.n_floor, cp.slab.top_held(0) + 1);
    bool moved = false;
    while (cp.n_own > keep) {
        if (cp.n_donated > 0 && cp.slab.seg_free(0) + cp.pool.n_free() <= cp.n_donated) break;
        --cp.n_own;
        cp.slab.set_target(0, cp.n_own);
        cp.arena->used[cp.arena_side] -= cp.stride;
        ++stats_.pool_returns;
        moved = true;
    }
    if (moved) publish_gap();
}

bool Mover::strip_claim(ClassPools& cp) {
    if (!cp.arena || cp.stride <= 0) return false;
    ByteArena& ar = *cp.arena;
    const int64_t sidx = ar.claim_free(loan_, cp.stride);
    if (sidx < 0) return false;
    const int64_t sbytes = ar.lend[(size_t)sidx].bytes;
    const int64_t per = sbytes / cp.stride;
    if (per <= 0) {
        ar.release(sidx);
        return false;
    }
    int reuse = -1;
    for (int seg = 1; seg < cp.slab.n_segments(); ++seg) {
        if ((size_t)seg < cp.strip_idx.size() && cp.strip_idx[(size_t)seg] < 0 &&
            cp.slab.seg_n(seg) == per) {
            reuse = seg;
            break;
        }
    }
    if (reuse >= 0) {
        cp.strip_idx[(size_t)reuse] = sidx;
        cp.slab.set_target(reuse, cp.slab.seg_lo(reuse) + per);
    } else {
        const int seg = cp.slab.add_segment(per);
        cp.strip_idx.resize((size_t)seg + 1, -1);
        cp.strip_idx[(size_t)seg] = sidx;
        cp.slab.set_target(seg, cp.slab.seg_lo(seg) + per);
    }
    ++stats_.pool_claims;
    stats_.pool_claimed_bytes += (uint64_t)sbytes;
    count_flex();
    return true;
}

void Mover::strip_release(ClassPools& cp, int64_t slot) {
    if (!cp.arena || !cp.is_flex(slot)) return;
    const int seg = cp.slab.seg_at(slot);
    if (seg <= 0 || (size_t)seg >= cp.strip_idx.size()) return;
    const int64_t sidx = cp.strip_idx[(size_t)seg];
    if (sidx < 0) return;
    if (!cp.slab.seg_idle(seg)) return;
    cp.slab.set_target(seg, cp.slab.seg_lo(seg));
    cp.strip_idx[(size_t)seg] = -1;
    cp.arena->release(sidx);
    ++stats_.pool_returns;
    count_flex();
}

int64_t Mover::slab_take(ClassPools& cp, bool allow_shadow, bool allow_flex,
                         const std::function<bool(int64_t)>& where) {
    if (!cp.arena) {
        if (!allow_flex) {
            return cp.slab.take_where([&](int64_t x) {
                return !cp.is_flex(x) && (!where || where(x));
            });
        }
        return where ? cp.slab.take_where(where) : cp.slab.take();
    }
    /* 1. Prefer an in-region hole nearest the outer edge (SlotPool min-heap, segment 0). */
    int64_t s = cp.slab.take_where([&](int64_t x) {
        return !cp.is_flex(x) && (!where || where(x));
    });
    if (s >= 0) return s;
    /* 2. Advance this class's frontier into surplus middle buffer ABOVE mid_shadow. */
    if (frontier_advance(cp, /*allow_shadow=*/false)) {
        s = cp.slab.take_where([&](int64_t x) {
            return !cp.is_flex(x) && (!where || where(x));
        });
        if (s >= 0) return s;
    }
    /* 3. Spill into covered lent strips BEFORE dipping into the core mid_shadow runway, so
     *    swaps while KV/arena memory is lent never erode mid_shadow before a later recall. */
    if (allow_flex) {
        s = cp.slab.take_where([&](int64_t x) {
            return cp.is_flex(x) && (!where || where(x));
        });
        if (s >= 0) return s;
        if (strip_claim(cp)) {
            s = cp.slab.take_where([&](int64_t x) {
                return cp.is_flex(x) && (!where || where(x));
            });
            if (s >= 0) return s;
        }
    }
    /* 4. Last resort: dip into the core mid_shadow runway when no lent slot is available
     *    (or when allow_flex == false, e.g. reclaim/migrate relocating a donor). */
    if (allow_shadow && frontier_advance(cp, /*allow_shadow=*/true)) {
        s = cp.slab.take_where([&](int64_t x) {
            return !cp.is_flex(x) && (!where || where(x));
        });
        if (s >= 0) return s;
    }
    if (allow_shadow) ++stats_.pool_starved_full;
    return -1;
}

void Mover::slab_give(ClassPools& cp, int64_t slot) {
    cp.slab.add_free(slot);
    if (!cp.arena) return;
    if (!cp.is_flex(slot)) frontier_retreat(cp);
    else strip_release(cp, slot);
}

/* Proactive async frontier compaction: moves idle resident units sitting at the frontier down
 * into the lowest in-region free holes via normal quarantined Move::Kind::Migrate (D2D copy).
 * Zero synchronous GPU stalls, zero races, keeps deep holes from pinning the middle buffer. */
int Mover::compact_frontier(ClassPools& cp, int max_moves, HeatEngine* heat) {
    if (!cp.arena || !compute_ || !mover_ || max_moves <= 0) return 0;
    if (cp.n_own <= cp.n_floor || cp.slab.seg_free(0) <= 0) return 0;
    const int klass_id = class_index(cp);
    if (klass_id < 0) return 0;

    /* Index own-region residents near the top for O(1) lookup. */
    const int64_t top0 = cp.n_own - 1;
    const int64_t scan_lo = std::max(cp.n_floor, top0 - (int64_t)max_moves * 2);
    std::vector<int32_t> unit_at((size_t)(top0 - scan_lo + 1), -1);
    for (int32_t u = 0; u < (int32_t)unit_.size(); ++u) {
        const UnitState& us = unit_[(size_t)u];
        if (us.klass == klass_id && us.slab_slot >= scan_lo && us.slab_slot <= top0)
            unit_at[(size_t)(us.slab_slot - scan_lo)] = u;
    }

    int moved = 0;
    for (int64_t slot = top0; slot >= scan_lo && moved < max_moves; --slot) {
        const int32_t u = unit_at[(size_t)(slot - scan_lo)];
        if (u < 0) continue;
        const UnitState& us = unit_[(size_t)u];
        if (us.tier != Tier::VRAM || us.site != Site::Device || unit_in_flight(u)) continue;
        if (heat && heat->busy(u)) continue;
        const int64_t hole = cp.slab.take_where([&](int64_t s) { return s >= 0 && s < slot; });
        if (hole < 0) break;  /* no hole strictly below `slot` */
        const int rec = free_move_record();
        if (rec < 0 || check_compute() < 0) {
            if (rec < 0) ++stats_.no_record;
            slab_give(cp, hole);
            break;
        }
        queue_move_copy(cp.slot_ptr(hole), cp.slot_ptr(slot), us.bytes, rec);
        Move& m = moves_[(size_t)rec];
        m.state = Move::State::Copying;
        m.kind = Move::Kind::Migrate;
        m.unit = u;
        m.slab_slot = slot;
        m.pool_slot = -1;
        m.to_slot = hole;
        ++copying_[(size_t)u];
        if (heat) heat->set_busy(u, true);
        ++stats_.pool_squeezes;
        ++moved;
    }
    return moved;
}

std::vector<Mover::HostArena*> Mover::host_arenas() const {
    return collect_unique_ptrs<HostArena>(pools_,
                                          [](const ClassPools& cp) { return cp.host_arena.get(); });
}

bool Mover::host_frontier_advance(ClassPools& cp) {
    if (!cp.host_arena || cp.p_own >= cp.pool_own_cap) return false;
    HostArena& har = *cp.host_arena;
    if (har.gap() < cp.stride) return false;
    ++cp.p_own;
    cp.pool.set_target(0, cp.p_own);
    har.used[cp.arena_side] += cp.stride;
    ++pool_ranges_epoch_;
    return true;
}

void Mover::host_frontier_retreat(ClassPools& cp) {
    if (!cp.host_arena) return;
    const int64_t keep = cp.pool.top_held(0) + 1;
    bool moved = false;
    while (cp.p_own > keep) {
        if (cp.n_donated > 0 && cp.slab.seg_free(0) + cp.pool.n_free() <= cp.n_donated) break;
        --cp.p_own;
        cp.pool.set_target(0, cp.p_own);
        cp.host_arena->used[cp.arena_side] -= cp.stride;
        moved = true;
    }
    if (moved) ++pool_ranges_epoch_;
}

int64_t Mover::pool_take(ClassPools& cp, const std::function<bool(int64_t)>& where) {
    int64_t g = where ? cp.pool.take_where(where) : cp.pool.take();
    if (g >= 0 || !cp.host_arena) return g;
    if (!where || where(cp.p_own)) {
        if (host_frontier_advance(cp)) {
            g = where ? cp.pool.take_where(where) : cp.pool.take();
            if (g >= 0) return g;
        }
    }
    return -1;
}

void Mover::pool_give(ClassPools& cp, int64_t slot) {
    cp.pool.add_free(slot);
    if (cp.host_arena) host_frontier_retreat(cp);
}

/* Proactive host-arena frontier compaction: copies pinned host weights from near the host
 * frontier into the lowest free host slot (CPU DDR memcpy, zero PCIe traffic), then quarantines
 * the old slot on compute_ via Move::Kind::HostMigrate so no in-flight zero-copy kernel reads it. */
int Mover::compact_host_frontier(ClassPools& cp, int max_moves, HeatEngine* heat) {
    if (!cp.host_arena || !compute_ || max_moves <= 0) return 0;
    /* Defer CPU host-slot compaction while an async prefill stage list may still be reading pool
     * slots, because stage_read_ is not ordered behind compute_'s HostMigrate quarantine. */
    if (stage_pending()) return 0;
    if (cp.p_own <= 0 || cp.pool.seg_free(0) <= 0) return 0;
    const int klass_id = class_index(cp);
    if (klass_id < 0) return 0;

    const int64_t top0 = cp.p_own - 1;
    const int64_t scan_lo = std::max<int64_t>(0, top0 - (int64_t)max_moves * 4);
    std::vector<int32_t> unit_at((size_t)(top0 - scan_lo + 1), -1);
    for (int32_t u = 0; u < (int32_t)unit_.size(); ++u) {
        const UnitState& us = unit_[(size_t)u];
        if (us.klass == klass_id && us.pool_slot >= scan_lo && us.pool_slot <= top0)
            unit_at[(size_t)(us.pool_slot - scan_lo)] = u;
    }

    int moved = 0;
    for (int64_t slot = top0; slot >= scan_lo && moved < max_moves; --slot) {
        const int32_t u = unit_at[(size_t)(slot - scan_lo)];
        if (u < 0) continue;
        UnitState& us = unit_[(size_t)u];
        if (unit_in_flight(u) || (heat && heat->busy(u))) continue;
        const int64_t hole = cp.pool.take_where([&](int64_t s) { return s >= 0 && s < slot; });
        if (hole < 0) break;
        const int rec = free_move_record();
        if (rec < 0) {
            ++stats_.no_record;
            pool_give(cp, hole);
            break;
        }
        std::memcpy(cp.pool_ptr(hole), cp.pool_ptr(slot), (size_t)us.bytes);
        Move& m = moves_[(size_t)rec];
        m.state = Move::State::Published;
        m.kind = Move::Kind::HostMigrate;
        m.unit = u;
        m.slab_slot = -1;
        m.pool_slot = slot;
        m.to_slot = hole;
        us.pool_slot = hole;
        if (us.tier == Tier::HostPinned) republish(u);
        if (heat) heat->set_busy(u, true);
        ++moved;
    }
    return moved;
}

int Mover::balance_arena(ByteArena& ar, HeatEngine* heat, bool* touched) {
    const int k0 = ar.klass[0], k1 = ar.klass[1];
    if (k0 < 0 || k1 < 0) return RAD_OK;
    ClassPools& cp0 = pools_[(size_t)k0];
    ClassPools& cp1 = pools_[(size_t)k1];
    bool drained = false;

    /* 1. Empty any lent strip whose `need` exceeds its lender's current loan (copyless drops). */
    for (int ki : { k0, k1 }) {
        ClassPools& cp = pools_[(size_t)ki];
        if (!cp.strand_check) continue;
        bool left = false;
        for (int32_t u = 0; u < (int32_t)unit_.size(); ++u) {
            const UnitState& us = unit_[(size_t)u];
            if (us.klass != ki || us.slab_slot < 0 || !cp.is_flex(us.slab_slot) ||
                cp.slab.covered(us.slab_slot))
                continue;
            if (us.tier != Tier::VRAM || us.site != Site::Device || (heat && heat->busy(u))) {
                left = true;
                continue;
            }
            if (us.pool_slot >= 0) {
                if (drop(u, heat) < 0) { left = true; break; }
                drained = true;
            } else {
                if (migrate(u, heat)) {
                    drained = true;
                } else {
                    if (heat) heat->set_busy(u, true);
                    Swap s;
                    s.demote = u;
                    if (issue(s, heat) >= 0) drained = true;
                }
                left = true;
            }
        }
        cp.strand_check = left;
        if (drained) *touched = true;
    }

    /* 2. Demand-gated async frontier compaction: let 1-3 interior holes stay as zero-cost
     * landing pads for same-class promotions; only compact when the shared middle gap is low
     * and trapped holes behind a frontier actually need to return to the middle. */
    for (int ki : { k0, k1 }) {
        ClassPools& cp = pools_[(size_t)ki];
        if ((cp.slab.seg_free(0) >= 2 && ar.gap() < ar.mid_shadow) ||
            (cp.slab.seg_free(0) >= 1 && ar.gap() < 4 * ar.widest)) {
            const int n_comp = (ar.gap() < ar.mid_shadow / 2) ? 4 : 2;
            if (compact_frontier(cp, n_comp, heat) > 0) *touched = true;
        }
        if (cp.host_arena &&
            ((cp.pool.seg_free(0) >= 2 && cp.host_arena->gap() < 4 * cp.host_arena->widest) ||
             (cp.pool.seg_free(0) >= 1 && cp.host_arena->gap() < cp.host_arena->widest))) {
            if (compact_host_frontier(cp, 8, heat) > 0) *touched = true;
        }
    }

    /* 3. Compute shared middle + lent runway and adaptive turnover (held ONCE for both classes). */
    int64_t pending_own_bytes = 0, pending_flex_bytes = 0;
    for (const Move& m : moves_) {
        if (m.state == Move::State::Free || m.unit < 0 || m.slab_slot < 0) continue;
        const int32_t uk = unit_[(size_t)m.unit].klass;
        if (uk != k0 && uk != k1) continue;
        const ClassPools& cp = pools_[(size_t)uk];
        if (!m.frees_slab()) continue;
        if (!cp.is_flex(m.slab_slot)) pending_own_bytes += cp.stride;
        else if (cp.slab.covered(m.slab_slot)) pending_flex_bytes += cp.stride;
    }
    if (cfg_.turnover_adaptive) {
        const int64_t floor_b = std::min<int64_t>(
            ar.turn_max, std::max<int64_t>(cfg_.turnover_floor / 2, 8) * ar.widest);
        const int64_t want_b = turn_boost_ > 0
                                   ? ar.turn_max
                                   : std::min<int64_t>(
                                         ar.turn_max,
                                         std::max<int64_t>(floor_b,
                                                           (int64_t)std::lround(3.0f * demand_mean_) *
                                                               ar.widest));
        const int64_t shrink_b = kTurnShrink * ar.widest;
        ar.turn_now = want_b >= ar.turn_now ? want_b : std::max(want_b, ar.turn_now - shrink_b);
    } else {
        ar.turn_now = ar.turn_max;
    }

    const int64_t free_own_bytes =
        cp0.slab.seg_free(0) * cp0.stride + cp1.slab.seg_free(0) * cp1.stride;
    int64_t free_flex_slots_bytes = 0;
    for (int ki : { k0, k1 }) {
        const ClassPools& cp = pools_[(size_t)ki];
        for (int seg = 1; seg < cp.slab.n_segments(); ++seg)
            free_flex_slots_bytes += cp.slab.seg_free(seg) * cp.stride;
    }
    const int64_t free_lent_bytes = ar.lent_free_bytes(loan_);
    const int64_t total_free_bytes =
        ar.gap() + free_own_bytes + free_flex_slots_bytes + free_lent_bytes +
        pending_own_bytes + pending_flex_bytes;

    /* Keep one shared shadow runway + adaptive turnover (only when lent capacity is present),
     * plus a small cross-class floor so neither side starves while free bytes sit in the other's
     * interior holes. */
    const int64_t lent_offered = ar.lent_offered_bytes(loan_);
    const bool has_loans = (lent_offered > 0);
    /* Never let turnover reserve exceed half of currently offered lent memory (so a boost on a
     * tight loan never empties the lent pool). */
    const int64_t eff_turn = has_loans ? std::min<int64_t>(ar.turn_now, lent_offered / 2) : 0;
    const int64_t want_reserve = ar.mid_shadow + eff_turn;
    int64_t short_bytes = want_reserve - total_free_bytes;
    const int64_t cross_free = ar.gap() + free_lent_bytes + pending_flex_bytes;
    if (has_loans && cross_free < 4 * ar.widest)
        short_bytes = std::max(short_bytes, 4 * ar.widest - cross_free);

    /* 4. If below reserve, drop coldest lent units first (copyless). */
    if (short_bytes > 0) {
        drop_cand_.clear();
        for (int32_t u = 0; u < (int32_t)unit_.size(); ++u) {
            const UnitState& us = unit_[(size_t)u];
            if ((us.klass != k0 && us.klass != k1) || us.slab_slot < 0) continue;
            const ClassPools& cp = pools_[(size_t)us.klass];
            if (!cp.is_flex(us.slab_slot) || us.tier != Tier::VRAM || us.site != Site::Device ||
                us.pool_slot < 0)
                continue;
            if ((heat && heat->busy(u)) || unit_in_flight(u)) continue;
            drop_cand_.push_back({ heat ? heat->heat(u) : 0.0f, u });
        }
        std::sort(drop_cand_.begin(), drop_cand_.end(),
                  [&](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                      const int64_t ba = heat_band(a.first), bb = heat_band(b.first);
                      if (ba != bb) return ba < bb;
                      /* Within coldness band, drop highest flex slot first (nearest recall edge). */
                      const int64_t sa = unit_[(size_t)a.second].slab_slot;
                      const int64_t sb = unit_[(size_t)b.second].slab_slot;
                      if (sa != sb) return sa > sb;
                      if (a.first != b.first) return a.first < b.first;
                      return a.second < b.second;
                  });
        for (const auto& [h, u] : drop_cand_) {
            (void)h;
            if (short_bytes <= 0) break;
            if (drop(u, heat) < 0) break;
            short_bytes -= pools_[(size_t)unit_[(size_t)u].klass].stride;
            drained = true;
        }
    }
    /* Keep the budgeted mid_shadow runway intact independently of lent memory so a subsequent
     * KV/arena recall never exposes an empty middle gap. Demote up to 4 coldest near-middle
     * own-region units when below half of mid_shadow, or 1 when recovering the top half. */
    int64_t own_runway = ar.gap() + free_own_bytes + pending_own_bytes;
    if (own_runway < ar.mid_shadow) {
        const int max_dem = (own_runway < ar.mid_shadow / 2) ? 4 : 1;
        for (int d = 0; d < max_dem && own_runway < ar.mid_shadow; ++d) {
            int32_t victim = -1;
            float coldest = 0.0f;
            int64_t best_slot = -1;
            for (int32_t u = 0; u < (int32_t)unit_.size(); ++u) {
                const UnitState& us = unit_[(size_t)u];
                if ((us.klass != k0 && us.klass != k1) || us.slab_slot < 0) continue;
                const ClassPools& cp = pools_[(size_t)us.klass];
                if (cp.is_flex(us.slab_slot) || us.tier != Tier::VRAM || us.site != Site::Device) continue;
                if (!plan_->units[(size_t)u].movable && !us.hot) continue;
                if ((heat && heat->busy(u)) || unit_in_flight(u)) continue;
                if (heat && !heat->can_demote_unit(u)) continue;
                const float h = heat ? heat->heat(u) : 0.0f;
                if (victim < 0 || h < coldest - 0.05f ||
                    (std::fabs(h - coldest) <= 0.05f && us.slab_slot > best_slot)) {
                    victim = u;
                    coldest = h;
                    best_slot = us.slab_slot;
                }
            }
            if (victim < 0) break;
            if (heat) heat->set_busy(victim, true);
            Swap s;
            s.demote = victim;
            if (issue(s, heat) < 0) {
                if (heat) heat->set_busy(victim, false);
                break;
            }
            own_runway += pools_[(size_t)unit_[(size_t)victim].klass].stride;
            drained = true;
            *touched = true;
        }
    }
    if (drained) { *touched = true; return RAD_OK; }

    /* 5. Fast unified fill: promote globally hottest off-card units across BOTH classes into
     * surplus middle buffer AND free covered lent strips (above reserve) in ONE balance() call.
     * Keep own-region holes reserved for mid_shadow intact so Step 5 never refills holes Step 4
     * maintains, preventing D2H/H2D thrashing under active loans. */
    const int64_t total_fill = std::max<int64_t>(
        0, (ar.gap() + free_own_bytes + free_flex_slots_bytes + free_lent_bytes) - want_reserve);
    const int64_t own_fill =
        (has_loans && file_.ok())
            ? std::max<int64_t>(0, (ar.gap() + free_own_bytes) - 4 * ar.widest)
            : 0;
    const int64_t fill_budget = std::max(total_fill, own_fill);
    if (fill_budget < cp0.stride) return RAD_OK;

    fill_cand_.clear();
    for (int32_t u = 0; u < (int32_t)unit_.size(); ++u) {
        const UnitState& us = unit_[(size_t)u];
        if ((us.klass != k0 && us.klass != k1) || us.tier != Tier::HostPinned || us.pool_slot < 0)
            continue;
        if (!plan_->units[(size_t)u].movable) continue;
        if (heat && heat->busy(u)) continue;
        fill_cand_.push_back(FillCand{ heat ? heat->heat(u) : 0.0f, plan_->units[(size_t)u].layer, u });
    }
    if (fill_cand_.empty()) return RAD_OK;
    std::stable_sort(fill_cand_.begin(), fill_cand_.end(),
                     [](const FillCand& a, const FillCand& b) { return a.h > b.h; });

    std::fill(fill_added_.begin(), fill_added_.end(), 0);
    auto lidx = [&](int32_t layer) -> size_t {
        return (layer >= 0 && layer < n_layers_) ? (size_t)layer : (size_t)n_layers_;
    };
    using Key = std::pair<int32_t, int32_t>;
    int64_t bytes_left = fill_budget;
    int64_t flex_left = total_fill;
    int64_t own_surplus = std::max<int64_t>(0, (ar.gap() + free_own_bytes) - ar.mid_shadow);
    for (size_t i = 0; i < fill_cand_.size() && bytes_left >= cp0.stride;) {
        size_t j = i;
        while (j < fill_cand_.size() && fill_cand_[j].h == fill_cand_[i].h) ++j;
        fill_layers_.clear();
        for (size_t k = j; k-- > i;) {
            const int32_t l = fill_cand_[k].layer;
            const size_t idx = lidx(l);
            if (fill_by_layer_[idx].empty()) fill_layers_.push_back(l);
            fill_by_layer_[idx].push_back(fill_cand_[k].unit);
        }
        fill_heap_.clear();
        for (int32_t l : fill_layers_) {
            const size_t idx = lidx(l);
            const int32_t rc = heat ? heat->layer_residents(fill_by_layer_[idx].back()) : 0;
            fill_heap_.push_back({ rc + fill_added_[idx], l });
        }
        std::make_heap(fill_heap_.begin(), fill_heap_.end(), std::greater<Key>());
        bool stop = false;
        while (!fill_heap_.empty() && bytes_left >= cp0.stride) {
            std::pop_heap(fill_heap_.begin(), fill_heap_.end(), std::greater<Key>());
            const Key k = fill_heap_.back();
            fill_heap_.pop_back();
            const size_t idx = lidx(k.second);
            std::vector<int32_t>& us_list = fill_by_layer_[idx];
            const int32_t u = us_list.back();
            us_list.pop_back();
            ClassPools& cp = pools_[(size_t)unit_[(size_t)u].klass];
            if (cp.stride > bytes_left) {
                if (!us_list.empty()) {
                    fill_heap_.push_back({ k.first, k.second });
                    std::push_heap(fill_heap_.begin(), fill_heap_.end(), std::greater<Key>());
                }
                continue;
            }
            const bool own_ok = has_loans && file_.ok() && (ar.gap() - cp.stride >= 4 * ar.widest);
            const bool allow_own = own_ok || (own_surplus >= cp.stride);
            const bool flex_ok = (flex_left >= cp.stride);
            if (!allow_own && !flex_ok) {
                if (!us_list.empty()) {
                    fill_heap_.push_back({ k.first, k.second });
                    std::push_heap(fill_heap_.begin(), fill_heap_.end(), std::greater<Key>());
                }
                continue;
            }
            const std::function<bool(int64_t)> only_flex =
                allow_own ? std::function<bool(int64_t)>{}
                          : std::function<bool(int64_t)>([&](int64_t x) { return cp.is_flex(x); });
            const int64_t slot = slab_take(cp, /*allow_shadow=*/own_ok, /*allow_flex=*/flex_ok,
                                           only_flex);
            if (slot < 0) {
                if (cp.stride <= cp0.stride) break;
                if (!us_list.empty()) {
                    fill_heap_.push_back({ k.first, k.second });
                    std::push_heap(fill_heap_.begin(), fill_heap_.end(), std::greater<Key>());
                }
                continue;
            }
            if (heat) heat->set_busy(u, true);
            if (promote_to(u, slot) < 0) {
                slab_give(cp, slot);
                if (heat) heat->set_busy(u, false);
                stop = true;
                break;
            }
            bytes_left -= cp.stride;
            if (cp.is_flex(slot)) flex_left = std::max<int64_t>(0, flex_left - cp.stride);
            else own_surplus = std::max<int64_t>(0, own_surplus - cp.stride);
            ++fill_added_[idx];
            *touched = true;
            if (!us_list.empty()) {
                fill_heap_.push_back({ k.first + 1, k.second });
                std::push_heap(fill_heap_.begin(), fill_heap_.end(), std::greater<Key>());
            }
        }
        for (int32_t l : fill_layers_) fill_by_layer_[lidx(l)].clear();
        if (stop) return RAD_OK;
        i = j;
    }
    return RAD_OK;
}

int Mover::balance(HeatEngine* heat) {
    if (!plan_ || !plan_->dynamic) return RAD_OK;
    bool touched = false;

    for (ByteArena* ar : arenas())
        RAD_TRY(balance_arena(*ar, heat, &touched));

    for (size_t c = 0; c < pools_.size(); ++c) {
        ClassPools& cp = pools_[c];
        if (cp.arena || cp.flex_ptr.empty()) continue;
        bool drained = false;

        /* ---- Empty what the loan no longer covers, all of it, first: drops cost no link
         * traffic and the lender is waiting. A busy unit is still on its way in and goes on a
         * later call. The sweep walks every unit, so it runs only after a shrink
         * (ClassPools::strand_check). */
        if (cp.strand_check) {
            bool left = false;
            for (int32_t u = 0; u < (int32_t)unit_.size(); ++u) {
                const UnitState& us = unit_[(size_t)u];
                if (us.klass != (int32_t)c || us.slab_slot < 0 || cp.slab.covered(us.slab_slot)) continue;
                /* Anything else past the loan (an unretired promotion, a staged unit) becomes
                 * droppable later, so the sweep must come back for it. */
                if (us.tier != Tier::VRAM || us.site != Site::Device || (heat && heat->busy(u))) {
                    left = true;
                    continue;
                }
                /* A donor has no host copy to drop to: it moves into a free budgeted slot, or
                 * else back across the link, and stays past the loan until the copy lands. */
                if (us.pool_slot < 0) {
                    if (migrate(u, heat)) {
                        drained = true;
                    } else {
                        if (heat) heat->set_busy(u, true);
                        Swap s;
                        s.demote = u;
                        if (issue(s, heat) >= 0) drained = true;
                    }
                    left = true;
                    continue;
                }
                if (drop(u, heat) < 0) { left = true; break; }
                drained = true;
            }
            cp.strand_check = left;
            if (drained) touched = true;
        }

        /* ---- The working reserve. Shadow and staging slots must stay free whatever the loan,
         * or the mover cannot turn over; after a shrink the coldest lent units are dropped to
         * restore them. A slot already on its way back (`pending`) counts as free, or the drain
         * would repeat and empty the slab.
         *
         * The turnover slots are rebuilt the same way. They are the top of the lent range, which
         * a recall takes first, and the loan regrows only a prefill chunk at a time, so the fill
         * alone would leave them gone. A swap whose demotion found no pool slot is completed the
         * same way. */
        int64_t pending = 0;
        for (const Move& m : moves_) {
            if (m.state == Move::State::Free || m.unit < 0 || m.slab_slot < 0) continue;
            if (unit_[(size_t)m.unit].klass != (int32_t)c || !cp.slab.covered(m.slab_slot)) continue;
            if (m.frees_slab()) ++pending;
        }
        if (cfg_.turnover_adaptive) {
            /* Three steps of the mean swaps a step (a swap holds its slot about three steps,
             * RAD_PLACE_TURNOVER_SLOTS), between the floor and the configured count; all of
             * them while a starved promotion is recent. Each class follows its own mean, so an
             * idle class cannot shrink a busy class's reserve. */
            const float dm = demand_mean_by_class_[c];
            const int64_t floor_ = std::min<int64_t>(cp.n_turn, std::max(cfg_.turnover_floor, 0));
            const int64_t want = turn_boost_ > 0 ? cp.n_turn : std::min<int64_t>(
                cp.n_turn, std::max<int64_t>(floor_, (int64_t)std::lround(3.0f * dm)));
            cp.turn_now = want >= cp.turn_now ? want : std::max(want, cp.turn_now - kTurnShrink);
        } else {
            cp.turn_now = cp.n_turn;
        }
        const int64_t turn = cp.turn_now;
        int64_t short_by = cp.n_work + turn - (cp.slab.n_free() + pending);
        if (short_by > 0) {
            drop_cand_.clear();
            for (int32_t u = 0; u < (int32_t)unit_.size(); ++u) {
                const UnitState& us = unit_[(size_t)u];
                if (us.klass != (int32_t)c || us.slab_slot < 0 || !cp.is_flex(us.slab_slot)) continue;
                if (us.tier != Tier::VRAM || us.site != Site::Device || us.pool_slot < 0) continue;
                if ((heat && heat->busy(u)) || unit_in_flight(u)) continue;
                drop_cand_.push_back({ heat ? heat->heat(u) : 0.0f, u });
            }
            /* The coldest first, and on a tie the lower unit, so the choice is the same every run. */
            auto colder = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                return a.first != b.first ? a.first < b.first : a.second < b.second;
            };
            const size_t k = std::min(drop_cand_.size(), (size_t)short_by);
            std::partial_sort(drop_cand_.begin(), drop_cand_.begin() + (ptrdiff_t)k, drop_cand_.end(),
                              colder);
            for (size_t i = 0; i < k; ++i) {
                if (drop(drop_cand_[i].second, heat) < 0) break;
                drained = true;
                --short_by;
            }
        }
        /* With no lent unit left to drop, demote the coldest budgeted unit (a real copy, one per
         * call), for the working reserve only: link traffic to keep turnover slots would cost what
         * they save. A shrinking loan can take the free slots a swap left in the lent range, so
         * the reserve must be rebuildable from the budgeted slots. */
        if (short_by > turn) {
            int32_t victim = -1;
            float coldest = 0.0f;
            for (int32_t u = 0; u < (int32_t)unit_.size(); ++u) {
                const UnitState& us = unit_[(size_t)u];
                if (us.klass != (int32_t)c || us.slab_slot < 0 || cp.is_flex(us.slab_slot)) continue;
                if (us.tier != Tier::VRAM || us.site != Site::Device) continue;
                if (!plan_->units[(size_t)u].movable && !unit_[(size_t)u].hot) continue;
                if ((heat && heat->busy(u)) || unit_in_flight(u)) continue;
                const float h = heat ? heat->heat(u) : 0.0f;
                if (victim < 0 || h < coldest) { victim = u; coldest = h; }
            }
            if (victim >= 0) {
                if (heat) heat->set_busy(victim, true);
                Swap s;
                s.demote = victim;
                if (issue(s, heat) >= 0) drained = true;
            }
        }
        /* A drain and a fill in the same call fight: the fill would take the slots the drain is
         * trying to hand back. */
        if (drained) { touched = true; continue; }

        /* ---- Then fill every free slot past the working reserve and the turnover slots. */
        const int64_t room = cp.slab.n_free() - cp.n_work - turn;
        RAD_TRY(fill(c, room, heat));
        if (room > 0) touched = true;
    }
    if (!touched) return flush_moves();
    count_flex();
    return flush_moves();
}

void Mover::swap_demand(const std::vector<Swap>& proposed) {
    if (!cfg_.turnover_adaptive || !plan_) return;
    demand_mean_ += ((float)proposed.size() - demand_mean_) / kTurnMean;
    for (float& mean : demand_mean_by_class_) mean -= mean / kTurnMean;
    for (const Swap& s : proposed) {
        if (s.promote < 0 || (size_t)s.promote >= plan_->units.size()) continue;
        const int c = plan_->units[(size_t)s.promote].slab_class;
        if (c >= 0 && (size_t)c < demand_mean_by_class_.size())
            demand_mean_by_class_[(size_t)c] += 1.0f / kTurnMean;
    }
    if (turn_boost_ > 0) --turn_boost_;
}

int Mover::idle_tick(HeatEngine* heat) {
    if (!plan_ || !plan_->dynamic) return RAD_OK;
    /* Brilliance (0.4.0): a failed device call below names the idle fill (mover_dev_fail). */
    struct Idle {
        bool& f;
        explicit Idle(bool& x) : f(x) { f = true; }
        ~Idle() { f = false; }
    } idle(idle_fill_);
    RAD_TRY(retire(heat));
    return balance(heat);
}

/* A file-covered expert must also have a usable source for every weight. Match the
 * stager's RAM window, direct read and single-span relayout paths. In particular an
 * unset offset points at the file header, and a planned RAM slot is not a loaded copy. */
bool Mover::reclaim_backing(int32_t unit, bool ram) const {
    const MoveUnit& mu = plan_->units[(size_t)unit];
    if (!mu.file_direct || mu.weights.empty() || (protect_ && !ram)) return false;
    auto extent = [&](uint64_t off, int64_t n) {
        return off > 0 && n > 0 && n <= file_.size() && off <= (uint64_t)(file_.size() - n);
    };
    for (rad_weight h : mu.weights) {
        const WeightInfo& w = prog_->weights[h];
        if (w.stored_bytes <= 0) return false;
        if (ram_of(h)) {
            if (w.stored_bytes > RAD_PLACE_FILE_WINDOW_BYTES) return false;
        } else if (weight_file_direct(w, prog_->ctx.world_size)) {
            if (!extent(w.file_offset, w.stored_bytes)) return false;
        } else {
            if (!mu.file_relaid || !relayout_ || w.stored_bytes > RAD_PLACE_FILE_WINDOW_BYTES ||
                !weight_file_relaid(*prog_, w, prog_->ctx.world_size)) return false;
            int64_t lo = INT64_MAX, hi = 0;
            for (int k = 0; k < w.n_sel; ++k) {
                const int64_t bytes = weight_plane_bytes(w, k);
                if (w.file_plane_bytes[k] < bytes || !extent(w.file_plane_offset[k], bytes)) return false;
                const int64_t off = (int64_t)w.file_plane_offset[k];
                lo = std::min(lo, off);
                hi = std::max(hi, off + bytes);
            }
            if (hi - lo > RAD_PLACE_FILE_WINDOW_BYTES) return false;
        }
    }
    return true;
}

/* Drains in-flight mover copies and compute-stream quarantines, retiring every completed move
 * record before synchronous slot reclamation or park teardown. */
int Mover::drain_and_retire(HeatEngine* heat) {
    RAD_TRY(flush_moves());
    RAD_TRY(dma_wait_on_stream());
    RAD_TRY(sync_transfers());
    RAD_TRY(retire(heat));
    RAD_TRY(rad_stream_sync(compute_));
    return retire(heat);
}

int Mover::reclaim(int lender, int64_t amount, HeatEngine* heat) {
    return reclaim_impl(lender, amount, heat, rad_memcpy_async);
}

/* BRILLIANCE_LOAN_LOG (win/MEMORY-MANAGEMENT.md 4.3): 1 logs every recall, 2 also compares bytes,
 * 3 also fills the slots given back. */
static int loan_log_level() {
    static const int level = [] {
        const char* v = std::getenv("BRILLIANCE_LOAN_LOG");
        return v && *v ? std::atoi(v) : 0;
    }();
    return level;
}

/* A slab slot and the other copy of the same expert: a slab slot, or a host slot the CPU can read. */
struct TwoCopies { const void* card; const void* other; int64_t bytes; bool other_on_host; };

/* How many of `pairs` differ. The card's bytes are read back through `s`. */
static int count_differing(const std::vector<TwoCopies>& pairs, RadStream s, int64_t* unread) {
    std::vector<char> a, b;
    int bad = 0;
    for (const TwoCopies& p : pairs) {
        a.resize((size_t)p.bytes);
        if (!p.other_on_host) b.resize((size_t)p.bytes);
        if (rad_memcpy_async(a.data(), p.card, p.bytes, s) < 0 ||
            (!p.other_on_host && rad_memcpy_async(b.data(), p.other, p.bytes, s) < 0) ||
            rad_stream_sync(s) < 0) {
            ++*unread;
            continue;
        }
        if (std::memcmp(a.data(), p.other_on_host ? p.other : b.data(), (size_t)p.bytes) != 0) ++bad;
    }
    return bad;
}

int Mover::reclaim_impl(int lender, int64_t amount, HeatEngine* heat, decltype(&rad_memcpy_async) copy) {
    const uint64_t t0 = rad_mono_ns();
    const int64_t held_before = loan_held(lender), loan_before = loan_[lender];
    /* For the log and its fill: where the loan ended in each of the lender's segments. */
    const int log_level = loan_log_level();
    struct End { size_t klass; int seg; int64_t slot; };
    std::vector<End> ends;
    if (log_level >= 1)
        for (size_t c = 0; c < pools_.size(); ++c)
            for (const ClassPools::Lent& l : pools_[c].lent)
                if (l.lender == lender) ends.push_back({ c, l.seg, pools_[c].slab.target(l.seg) });
    using Slots = std::vector<std::pair<size_t, int64_t>>;
    /* The slots that were inside the loan and no longer are. The lender may not use them before this
     * returns: its own mark never goes below the loan. */
    auto left_the_loan = [&]() {
        Slots out;
        for (const End& e : ends)
            for (int64_t s = pools_[e.klass].slab.target(e.seg); s < e.slot; ++s) out.push_back({ e.klass, s });
        return out;
    };
    /* All ones is a NaN in every float format a cache or a buffer uses. Whoever takes the memory must
     * write a row before reading it, so this changes no output unless one does not. The lender starts
     * on its own streams: the fills land first. */
    auto fill_slots = [&](const Slots& slots) {
        if (slots.empty()) return;
        int64_t filled = 0;
        for (const auto& f : slots) {
            const ClassPools& cp = pools_[f.first];
            if (rad_memset_async(cp.slot_ptr(f.second), 0xff, cp.stride, mover_) >= 0) ++filled;
        }
        if (const int rc = rad_stream_sync(mover_); rc < 0)
            fatal("mover: the diagnostic fill of recalled slots did not drain (%s)", rad_strerror(rc));
        RAD_INFO("loan recall filled %lld of %zu slots given back by the %s with 0xff", (long long)filled,
                 slots.size(), lender_name(lender));
    };
    RAD_TRY(set_loan(lender, amount));
    if (loan_held(lender) <= loan_[lender]) {
        /* Nothing sits in them, but they may still hold the bytes of an expert that did. */
        if (log_level >= 3 && mover_) fill_slots(left_the_loan());
        return RAD_OK;
    }
    if (!compute_ || !mover_) {
        RAD_ERR("mover: a loan cannot be recalled with no compute stream bound; nothing orders "
                "the kernels that may still read the slots");
        return RAD_E_STATE;
    }
    /* No copy may still be writing a slot, and slots owed to donors below return through
     * quarantine (donor_slot). Nothing goes on the compute stream from here to the end of the
     * recall. */
    RAD_TRY(drain_and_retire(heat));
    if (lane1_ && *lane1_ && *lane1_ != compute_) RAD_TRY(rad_stream_sync(*lane1_));

    /* A later promotion or file deposit can consume the last destination a donation freed.
     * Only on that slow path, find a second copy. No dispatch can start between the drains
     * above and publication below. A unit already moved in this recall still names its OLD
     * address until the final sync, so require the complete, settled home in the table too. */
    auto settled = [&](int32_t v) {
        if (unit_in_flight(v) || (heat && heat->busy(v))) return false;
        const MoveUnit& mu = plan_->units[(size_t)v];
        const char* base = (const char*)unit_base(v);
        if (!base || mu.weights.empty()) return false;
        for (size_t k = 0; k < mu.weights.size(); ++k) {
            const WeightSlot* w = res_.lookup(mu.weights[k]);
            if (!w || w->ready || w->ptr != base + mu.offset[k]) return false;
        }
        return true;
    };
    auto replacement = [&](int32_t donor) -> int32_t {
        if (!heat || heat != heat_ || !plan_->dynamic) return -1;
        const int32_t klass = unit_[(size_t)donor].klass;
        const ClassPools& cp = pools_[(size_t)klass];
        bool staging = file_.ok() && file_vram_ && windows_ && n_windows_ > 0 && zero_region_;
#if defined(_WIN32)
        if (staging && backing_ && !backing_->serving_ready()) staging = false;
        if (staging && (file_.owner_ || backing_) && !check_threaded_file()) staging = false;
#endif
        int32_t best = -1;
        int priority = 0;
        for (int32_t v = 0; v < (int32_t)unit_.size(); ++v) {
            const UnitState& vs = unit_[(size_t)v];
            if (vs.klass != klass) continue;
            const MoveUnit& mu = plan_->units[(size_t)v];
            if (mu.pinned || mu.host_forced || mu.access != RAD_ACCESS_CONDITIONAL ||
                mu.expert < 0 || (!mu.movable && mu.tier != Tier::SSD)) continue;
            const bool fixed = vs.tier == Tier::VRAM && vs.site == Site::Device &&
                               vs.slab_slot >= 0 && !cp.is_flex(vs.slab_slot);
            const bool pool = vs.tier == Tier::HostPinned && vs.site == Site::DeviceZeroCopy &&
                              vs.slab_slot < 0 && vs.pool_slot >= 0;
            if (v != donor && !fixed && !pool) continue;
            if (!settled(v)) continue;

            /* Prefer a retained pool copy, then RAM, then a disk read on the next route.
             * Within a tier keep the warmer units, breaking ties by unit number. */
            int rank;
            if (fixed && vs.pool_slot >= 0) {
                /* A funded slot is empty until load seeds it. */
                if (!cfg_.copyless_residents || !seeded_) continue;
                rank = 1;
            } else {
                /* A hot admission is still charged to its layer. A deposited unit left
                 * that charge behind, so returning it must fit again (as in pick_victim). */
                if (!staging || !file_ok_[(size_t)v] || mu.layer < 0 ||
                    (size_t)mu.layer >= layer_file_.size()) continue;
                const int64_t room = file_cap_ - layer_file_[(size_t)mu.layer];
                if (!vs.hot && align_up(vs.bytes, RAD_ALIGN_UNIT) > room) continue;
                const bool ram = xbacked(v);
                if (fixed && !vs.hot && !ram) continue;  /* keep ordinary disk-only residents */
                if (pool && protect_ && !ram) {
                    ++prot_.victims_refused;
                    continue;
                }
                if (!reclaim_backing(v, ram)) continue;
                if (ram && v == donor) return v;  /* no copy or displacement */
                rank = ram ? 2 : 3;
            }
            if (best < 0 || rank < priority ||
                (rank == priority && heat->heat(v) < heat->heat(best))) {
                best = v;
                priority = rank;
            }
        }
        return best;
    };

    /* A borrowed destination stays held throughout. Commit the old owner's transition only
     * after enqueue succeeds. On submission failure it still owns its slot and publication. */
    auto return_to_file = [&](int32_t v) {
        UnitState& vs = unit_[(size_t)v];
        const MoveUnit& mu = plan_->units[(size_t)v];
        const bool pool = vs.pool_slot >= 0;
        const XKind kind = pool ? XKind::PoolEvict : vs.hot ? XKind::HotDrop : XKind::SlabDrop;
        if (!vs.hot) layer_file_[(size_t)mu.layer] += align_up(vs.bytes, RAD_ALIGN_UNIT);
        if (pool) {
            ++stats_.pool_evictions;
            if (protect_) ++prot_.evictions_backed;
        } else {
            ++stats_.demotions;
            ++stats_.dropped;
            if (protect_) {
                if (vs.hot) ++prot_.hot_drops_backed;
                else ++prot_.slab_drops_backed;
            }
        }
        vs.slab_slot = vs.pool_slot = -1;
        vs.tier = Tier::SSD;
        vs.site = Site::DeviceStaged;
        vs.hot = false;
        for (rad_weight w : mu.weights) res_.publish(w, zero_region_dev_);
        heat->set_movable(v, false);
        heat->set_evictable(v, false);
        heat->set_tier(v, Tier::SSD);
        if (xtrace_) xtrace_->transition(kind, v, vs.bytes, xbacked(v));
    };
    auto return_to_pool = [&](int32_t v) {
        UnitState& vs = unit_[(size_t)v];
        vs.slab_slot = -1;
        vs.tier = Tier::HostPinned;
        vs.site = Site::DeviceZeroCopy;
        republish(v);
        ++stats_.demotions;
        ++stats_.dropped;
        if (heat) {
            heat->set_tier(v, Tier::HostPinned);
            heat->set_busy(v, false);
        }
    };

    /* What the recall's log line says (loan_log_level). Pool slots free before anything moves. */
    int64_t pool_free0 = 0, slab_free0 = 0, unread = 0;
    for (const ClassPools& cp : pools_) {
        pool_free0 += cp.pool.n_free();
        slab_free0 += cp.slab.n_free();
    }
    int to_card = 0, to_pool = 0, to_file = 0, displaced = 0, dropped = 0;
    std::string where;
    auto note_move = [&](int32_t u, int64_t from, const char* what, int64_t slot, int32_t victim) {
        if (victim >= 0) ++displaced;
        if (log_level < 1 || where.size() > 3000) return;
        const MoveUnit& mu = plan_->units[(size_t)u];
        char s[160];
        int n = std::snprintf(s, sizeof s, "%s%d.%d slot %lld to %s %lld", where.empty() ? "" : ", ",
                              mu.layer, mu.expert, (long long)from, what, (long long)slot);
        if (victim >= 0 && n > 0 && n < (int)sizeof s) {
            const MoveUnit& mv = plan_->units[(size_t)victim];
            std::snprintf(s + n, sizeof s - (size_t)n, " (was %d.%d)", mv.layer, mv.expert);
        }
        where += s;
    };
    /* Level 2: what each lent slot being emptied holds, against the host copy it drops to. */
    std::vector<TwoCopies> relocated;
    int64_t compared = 0;
    int stale = 0;
    if (log_level >= 2) {
        std::vector<TwoCopies> lent;
        for (const UnitState& us : unit_) {
            if (us.klass < 0 || us.slab_slot < 0 || us.pool_slot < 0) continue;
            const ClassPools& cp = pools_[(size_t)us.klass];
            if (cp.is_flex(us.slab_slot) && !cp.slab.covered(us.slab_slot))
                lent.push_back({ cp.slot_ptr(us.slab_slot), cp.pool_ptr(us.pool_slot), us.bytes,
                                 true });
        }
        compared = (int64_t)lent.size();
        stale = count_differing(lent, mover_, &unread);
    }

    std::vector<std::pair<size_t, int64_t>> freed;
    std::vector<int32_t> moved;
    int stuck = 0;
    int copy_rc = RAD_OK;
    for (int32_t u = 0; u < (int32_t)unit_.size(); ++u) {
        UnitState& us = unit_[(size_t)u];
        if (us.klass < 0 || us.slab_slot < 0) continue;
        ClassPools& cp = pools_[(size_t)us.klass];
        if (!cp.is_flex(us.slab_slot) || cp.slab.covered(us.slab_slot)) continue;
        if (us.pool_slot < 0) {
            if (us.tier != Tier::VRAM || us.site != Site::Device || us.hot || !settled(u)) {
                ++stuck;
                continue;
            }
            const int64_t from = us.slab_slot;
            int64_t to = cp.slab.take();
            if (to >= cp.n_fixed) {
                cp.slab.add_free(to);
                to = -1;
            }
            int64_t g = to < 0 ? cp.pool.take() : -1;
            int32_t victim = -1;
            if (to < 0 && g < 0) {
                victim = replacement(u);
                if (victim < 0) {
                    ++stuck;
                    continue;
                }
                if (victim == u) {
                    return_to_file(u);
                    ++to_file;
                    note_move(u, from, "file", -1, -1);
                    --cp.n_donated;
                    freed.push_back({ (size_t)us.klass, from });
                    continue;
                }
                const UnitState& vs = unit_[(size_t)victim];
                to = vs.slab_slot;
                if (to < 0) g = vs.pool_slot;
            }
            if (to >= 0) {
                note_write(cp.slot_ptr(to), us.bytes);
                if (const int rc = copy(cp.slot_ptr(to), cp.slot_ptr(from), us.bytes, mover_); rc < 0) {
                    if (victim < 0) cp.slab.add_free(to);
                    copy_rc = rc;
                    break;
                }
                if (victim >= 0) {
                    if (unit_[(size_t)victim].pool_slot >= 0) return_to_pool(victim);
                    else return_to_file(victim);
                }
                us.slab_slot = to;
                ++to_card;
                note_move(u, from, "card slot", to, victim);
                if (log_level >= 2) relocated.push_back({ cp.slot_ptr(from), cp.slot_ptr(to), us.bytes,
                                                            false });
            } else {
                if (const int rc = copy((char*)cp.pool_base + g * cp.stride, cp.slot_ptr(from),
                                        us.bytes, mover_); rc < 0) {
                    if (victim < 0) cp.pool.add_free(g);
                    copy_rc = rc;
                    break;
                }
                if (victim >= 0) return_to_file(victim);
                us.pool_slot = g;
                us.slab_slot = -1;
                us.tier = Tier::HostPinned;
                us.site = Site::DeviceZeroCopy;
                ++to_pool;
                note_move(u, from, "host slot", g, victim);
                if (log_level >= 2) relocated.push_back({ cp.slot_ptr(from), cp.pool_ptr(g), us.bytes, true });
                stats_.d2h_bytes += (uint64_t)us.bytes;
                ++stats_.demotions;
                if (heat) {
                    heat->set_tier(u, Tier::HostPinned);
                    heat->set_busy(u, false);
                }
            }
            --cp.n_donated;
            ++stats_.relocated;
            freed.push_back({ (size_t)us.klass, from });
            moved.push_back(u);
            continue;
        }
        freed.push_back({ (size_t)us.klass, us.slab_slot });
        return_to_pool(u);
        ++dropped;
    }

    if (!moved.empty()) {
        if (stage_stream_) {
            if (const int rc = rad_stream_sync(stage_stream_); rc < 0)
                fatal("mover: staging copies did not drain during reclaim (%s)", rad_strerror(rc));
        }
        if (const int rc = rad_stream_sync(mover_); rc < 0)
            fatal("mover: reclaim copies did not drain (%s); refusing to free source slots or "
                  "publish incomplete relocations", rad_strerror(rc));
        for (int32_t u : moved) republish(u);
    }
    ++(lender == kLendKV ? stats_.recalls_kv : stats_.recalls_arena);
    stats_.recalled_slots += (uint64_t)freed.size();
    if (log_level >= 1) {
        /* Every slot given back: those emptied here, those a finished move still held (its record is
         * cleared below), and those nothing held. With a unit stuck, or after a failed copy, only the
         * emptied ones are known to be free. */
        Slots given = freed;
        int64_t passing = 0;
        if (stuck == 0 && copy_rc >= 0) {
            for (const Move& m : moves_) {
                if (m.state == Move::State::Free || m.unit < 0 || m.slab_slot < 0) continue;
                const int32_t klass = unit_[(size_t)m.unit].klass;
                if (klass < 0) continue;
                const ClassPools& cp = pools_[(size_t)klass];
                if (!cp.is_flex(m.slab_slot) || cp.slab.covered(m.slab_slot) || !m.frees_slab()) continue;
                given.push_back({ (size_t)klass, m.slab_slot });
                ++passing;
            }
            const Slots left = left_the_loan();
            given.insert(given.end(), left.begin(), left.end());
            std::sort(given.begin(), given.end());
            given.erase(std::unique(given.begin(), given.end()), given.end());
        }
        /* No weight may still be read from memory the lender is about to use. */
        std::vector<std::pair<const char*, int64_t>> gone;
        for (const auto& f : given)
            gone.push_back({ pools_[f.first].slot_ptr(f.second), pools_[f.first].stride });
        std::sort(gone.begin(), gone.end());
        int inside = 0;
        for (const MoveUnit& mu : plan_->units)
            for (rad_weight w : mu.weights) {
                const WeightSlot* s = res_.lookup(w);
                const char* p = s ? (const char*)s->ptr : nullptr;
                if (!p) continue;
                auto it = std::upper_bound(gone.begin(), gone.end(), p,
                                           [](const char* v, const auto& g) { return v < g.first; });
                if (it != gone.begin() && p < std::prev(it)->first + std::prev(it)->second) ++inside;
            }
        int torn = 0;
        if (log_level >= 2) torn = count_differing(relocated, mover_, &unread);
        int64_t pool_free1 = 0, slab_free1 = 0;
        for (const ClassPools& cp : pools_) {
            pool_free1 += cp.pool.n_free();
            slab_free1 += cp.slab.n_free();
        }
        RAD_INFO("loan recall %llu: the %s, at mover dispatch %d: loan %lld to %lld, held %lld; "
                 "%zu lent slots emptied: %d experts back to their host copy, %d without one moved "
                 "(%d to a card slot, %d to a host slot, %d to the file tier, %d of them into another "
                 "expert's slot), %d stuck; %lld more held by finished moves, %zu slots given back in all; "
                 "host slots free %lld to %lld, card slots free %lld to %lld; "
                 "%d weights still read from the slots given back; %.1f ms",
                 (unsigned long long)(stats_.recalls_kv + stats_.recalls_arena), lender_name(lender),
                 dispatch_, (long long)loan_before, (long long)loan_[lender], (long long)held_before,
                 freed.size(), dropped, to_card + to_pool + to_file, to_card, to_pool, to_file,
                 displaced, stuck, (long long)passing, given.size(), (long long)pool_free0,
                 (long long)pool_free1, (long long)slab_free0, (long long)slab_free1, inside, (double)(rad_mono_ns() - t0) / 1e6);
        if (!where.empty()) RAD_INFO("loan recall moved (layer.expert): %s", where.c_str());
        if (log_level >= 2)
            RAD_INFO("loan recall bytes: %d of %lld lent slots differ from their host copy, %d of %zu "
                     "moved experts differ from where they were, %lld not read",
                     stale, (long long)compared, torn, relocated.size(), (long long)unread);
        if (log_level >= 3) fill_slots(given);
    }

    /* Both compute lanes drained before reuse. No kernels were issued since, and every
     * relocation has landed and been published before the lender can reuse its memory. */
    for (const auto& f : freed) pools_[f.first].slab.add_free(f.second);

    /* Every record waiting on one of those slots is done: its barrier is behind the drain. A
     * promotion's record has nothing to free (its unit kept the pool slot); a drop's frees the
     * slot it left. */
    for (Move& m : moves_) {
        if (m.state == Move::State::Free || m.unit < 0 || m.slab_slot < 0) continue;
        const int32_t klass = unit_[(size_t)m.unit].klass;
        if (klass < 0) continue;
        ClassPools& cp = pools_[(size_t)klass];
        if (!cp.is_flex(m.slab_slot) || cp.slab.covered(m.slab_slot)) continue;
        if (m.frees_slab()) cp.slab.add_free(m.slab_slot);
        if (heat && m.kind != Move::Kind::Stage && m.kind != Move::Kind::Release)
            heat->set_busy(m.unit, false);
        if (m.state == Move::State::Copying) --copying_[(size_t)m.unit];
        m.clear();
    }
    /* Release any pooled lent strip above the loan that is now idle (including ones claimed
     * before a recall with no unit placed yet). */
    for (ClassPools& cp : pools_) {
        if (!cp.arena) continue;
        for (int seg = 1; seg < cp.slab.n_segments(); ++seg) {
            const int64_t sidx = (size_t)seg < cp.strip_idx.size() ? cp.strip_idx[(size_t)seg] : -1;
            if (sidx < 0) continue;
            const ByteArena::Lend& l = cp.arena->lend[(size_t)sidx];
            if (l.lender == lender && l.need > loan_[lender] && cp.slab.seg_idle(seg)) {
                cp.slab.set_target(seg, cp.slab.seg_lo(seg));
                cp.strip_idx[(size_t)seg] = -1;
                cp.arena->release(sidx);
                ++stats_.pool_returns;
            }
        }
    }
    count_flex();
    if (copy_rc < 0) return copy_rc;
    if (stuck > 0) {
        stats_.stranded += (uint64_t)stuck;
        RAD_ERR("mover: %d unit(s) that gave their host copy away found no free slot to move to; "
                "the %s loan stops at %lld instead of %lld until they move", stuck,
                lender_name(lender), (long long)loan_held(lender),
                (long long)loan_[lender]);
        return RAD_E_FULL;
    }
    if (loan_held(lender) > loan_[lender]) {
        RAD_ERR("mover: recalled the %s loan to %lld and a slot at %lld is still held",
                lender_name(lender), (long long)loan_[lender],
                (long long)loan_held(lender));
        return RAD_E_STATE;
    }
    return RAD_OK;
}

int Mover::drop_slab(HeatEngine* heat, std::vector<std::pair<const void*, int64_t>>* free_ranges) {
    if (pools_.empty()) return RAD_OK;
    if (!compute_ || !mover_) return RAD_OK;   /* nothing ever moved: the slab is as loaded */
    RAD_TRY(drain_and_retire(heat));
    std::vector<std::pair<size_t, int64_t>> freed;
    for (int32_t u = 0; u < (int32_t)unit_.size(); ++u) {
        UnitState& us = unit_[(size_t)u];
        if (us.klass < 0 || us.slab_slot < 0) continue;
        ClassPools& cp = pools_[(size_t)us.klass];
        if (cp.is_flex(us.slab_slot)) continue;   /* the loans were recalled; nothing is here */
        if (us.pool_slot >= 0) {
            us.tier = Tier::HostPinned;
            us.site = Site::DeviceZeroCopy;
        } else if (us.hot || ((size_t)u < file_ok_.size() && file_ok_[(size_t)u])) {
            /* The container is its copy, and the file stager reads it back when routing needs it
             * (a hot-cache unit, or one the stager covers). Native budgeted units are not yet
             * counted in layer_file_, so only drop them while the layer still fits file_cap_. */
            /* BRT M2: a protected layout treats a slot with no RAM-store copy behind it as the
             * unit's only copy, like the branch below: it stays charged and resident. */
            if (protect_ && !copy_survives(u, Home::Slab)) {
                ++prot_.slab_drops_kept;
                continue;
            }
            const bool was_hot = us.hot;
            if (!was_hot) {
                const int32_t layer = plan_->units[(size_t)u].layer;
                const int64_t need = align_up(us.bytes, RAD_ALIGN_UNIT);
                if (layer < 0 || (size_t)layer >= layer_file_.size() ||
                    layer_file_[(size_t)layer] + need > file_cap_)
                    continue;
                layer_file_[(size_t)layer] += need;
            }
            us.tier = Tier::SSD;
            us.site = Site::DeviceStaged;
            us.hot = false;
            if (protect_) ++prot_.slab_drops_backed;
            if (xtrace_) xtrace_->transition(XKind::SlabDrop, u, us.bytes, xbacked(u));
        } else {
            continue;   /* its only copy is this slot */
        }
        freed.push_back({ (size_t)us.klass, us.slab_slot });
        us.slab_slot = -1;
        republish(u);
        ++stats_.dropped;
        if (heat) {
            if (us.tier == Tier::SSD) {
                heat->set_movable(u, false);
                heat->set_evictable(u, false);
            }
            heat->set_tier(u, us.tier);
            heat->set_busy(u, false);
        }
    }
    for (const auto& f : freed) slab_give(pools_[f.first], f.second);
    {
        int64_t kept = 0, gone = 0;
        for (const UnitState& us : unit_)
            if (us.slab_slot >= 0 && us.klass >= 0 && !pools_[(size_t)us.klass].is_flex(us.slab_slot)) kept += us.bytes;
        for (const auto& f : freed) gone += pools_[f.first].stride;
        RAD_INFO("mover: the slab gave back %s for a park; %s stays (units with no other copy)",
                 humanb(gone).c_str(), humanb(kept).c_str());
    }
    /* What stays in a budgeted slot, per class; every other slot's stretch is free. */
    for (const ByteArena* ar : arenas()) {
        if (!ar->base || ar->own_bytes <= 0) continue;
        if (ar->gap() > 0)
            free_ranges->push_back({ ar->base + ar->used[0], ar->gap() });
    }
    for (size_t k = 0; k < pools_.size(); ++k) {
        ClassPools& cp = pools_[k];
        if (cp.arena) {
            if (!cp.arena->base || cp.stride <= 0 || cp.n_own <= 0) continue;
            std::vector<char> used((size_t)cp.n_own, 0);
            for (const UnitState& us : unit_)
                if ((size_t)us.klass == k && us.slab_slot >= 0 && us.slab_slot < cp.n_own) used[(size_t)us.slab_slot] = 1;
            for (int64_t a = 0; a < cp.n_own;) {
                if (used[(size_t)a]) { ++a; continue; }
                int64_t b = a;
                while (b < cp.n_own && !used[(size_t)b]) ++b;
                const int64_t len = (b - a) * cp.stride;
                const char* ptr = cp.arena_side == 0
                                      ? cp.arena->base + a * cp.stride
                                      : cp.arena->base + cp.arena->own_bytes - b * cp.stride;
                free_ranges->push_back({ ptr, len });
                a = b;
            }
            continue;
        }
        if (!cp.slab_base || cp.stride <= 0 || cp.n_fixed <= 0) continue;
        std::vector<char> used((size_t)cp.n_fixed, 0);
        for (const UnitState& us : unit_)
            if ((size_t)us.klass == k && us.slab_slot >= 0 && us.slab_slot < cp.n_fixed) used[(size_t)us.slab_slot] = 1;
        for (int64_t a = 0; a < cp.n_fixed;) {
            if (used[(size_t)a]) { ++a; continue; }
            int64_t b = a;
            while (b < cp.n_fixed && !used[(size_t)b]) ++b;
            free_ranges->push_back({ (char*)cp.slab_base + a * cp.stride, (b - a) * cp.stride });
            a = b;
        }
    }
    count_flex();
    return RAD_OK;
}

void Mover::note_write(const void* dst, int64_t bytes) {
    if (!dst || bytes <= 0) return;
    dev_page_invalidate(dst, bytes);
    if (inv_overflow_) return;
    if (pending_inv_.size() < 65536) {
        pending_inv_.emplace_back(dst, bytes);
    } else {
        pending_inv_.clear();
        inv_overflow_ = true;
    }
}

void Mover::flush_invalidations() {
    if (inv_overflow_) {
        for (const ByteArena* ar : arenas()) {
            if (ar->base && ar->own_bytes > 0) dev_page_invalidate(ar->base, ar->own_bytes);
            for (const ByteArena::Lend& l : ar->lend)
                if (l.base && l.bytes > 0) dev_page_invalidate(l.base, l.bytes);
        }
        for (const ClassPools& cp : pools_) {
            if (cp.slab_base && cp.n_fixed > 0 && cp.stride > 0)
                dev_page_invalidate(cp.slab_base, cp.n_fixed * cp.stride);
            for (char* p : cp.flex_ptr)
                if (p && cp.stride > 0) dev_page_invalidate(p, cp.stride);
        }
        if (file_vram_ && file_buf_bytes_ > 0)
            dev_page_invalidate(file_vram_, 2 * file_buf_bytes_);
        inv_overflow_ = false;
    } else {
        for (const auto& [dst, bytes] : pending_inv_) dev_page_invalidate(dst, bytes);
    }
    pending_inv_.clear();
}

void Mover::queue_move_copy(void* dst, const void* src, int64_t bytes, int rec) {
    note_write(dst, bytes);   /* a parked copy of that slot is stale from here */
    move_segs_.push_back(RadCopySeg{ src, dst, bytes });
    move_recs_.push_back((int32_t)rec);
}

/* Swap copies go to the DMA engine as one list so copy kernels do not compete with the step's
 * compute kernels. Without a process-owned DMA queue, rad_memcpy_list_async falls back to copy
 * kernels. The list yields to the link's collectives. */
int Mover::flush_moves(bool with_held) {
    /* Ordinary swaps share the staging stream. DMA swaps must also wait for its
     * last pool read before reusing the slot or a lent portion of the ring. */
    if (mover_dma_ && !move_segs_.empty()) {
        if (stage_pending()) {
            const int xr = rad_xp_after(device_, stage_read_);
            if (xr != RAD_E_UNSUPPORTED) RAD_TRY(xr);
            else RAD_TRY(wait_stage(compute_));
        }
        const int rc = dma_copy(move_segs_.data(), move_recs_.data(), (int)move_segs_.size());
        move_segs_.clear();
        move_recs_.clear();
        return rc;
    }
    int rc = RAD_OK;
    if (!move_segs_.empty()) {
        /* Held copies inherit this gate when they are later submitted on mover_. */
        if (mover_ && compute_ && mover_ != compute_) {
            RAD_TRY(record_gate());
            RAD_TRY(mover_dev_fail(rad_event_wait(mover_, gate_), idle_fill_, "rad_event_wait",
                                   "ordering mover copies after compute"));
        }
        /* Pacing holds this step's promotion copies (pace_collect); the rest goes out now. */
        size_t keep = 0;
        if (pace_collect_) {
            for (size_t i = 0; i < move_segs_.size(); ++i) {
                Move& m = moves_[(size_t)move_recs_[i]];
                if (m.kind != Move::Kind::Promote) {
                    move_segs_[keep] = move_segs_[i];
                    move_recs_[keep] = move_recs_[i];
                    ++keep;
                    continue;
                }
                m.held = true;
                held_.push_back(Held{ move_segs_[i], move_recs_[i] });
            }
            move_segs_.resize(keep);
            move_recs_.resize(keep);
        }
        if (!move_segs_.empty()) {
            rc = rad_memcpy_list_async(move_segs_.data(), (int)move_segs_.size(), RAD_COPY_YIELD,
                                       mover_);
            mover_dev_fail(rc, idle_fill_, "rad_memcpy_list_async",
                           seg_args(move_segs_.data(), move_segs_.size(), mover_));
            for (int32_t rec : move_recs_) {
                const int er = rad_event_record(moves_[(size_t)rec].ev, mover_);
                if (er < 0)
                    mover_dev_fail(er, idle_fill_, "rad_event_record",
                                   fmt("move record %d's event %p on the mover's stream %p", (int)rec,
                                       (void*)moves_[(size_t)rec].ev, (void*)mover_));
                if (rc >= 0) rc = er;
            }
        }
        move_segs_.clear();
        move_recs_.clear();
    }
    /* While collecting, what is held stays held: it is this step's, for the next pass. */
    if (with_held && !pace_collect_ && pace_held() > 0) {
        stats_.paced_late += (uint64_t)pace_held();
        const int hr = send_held(pace_held());
        if (rc >= 0) rc = hr;
    }
    return rc;
}

/* The next `n` held copies as one list on the mover's stream, behind whatever the stream already
 * waits for, each move's event recorded after it. */
int Mover::send_held(size_t n) {
    n = std::min(n, pace_held());
    if (n == 0) return RAD_OK;
    pace_segs_.clear();
    for (size_t i = 0; i < n; ++i) pace_segs_.push_back(held_[held_next_ + i].seg);
    int rc = rad_memcpy_list_async(pace_segs_.data(), (int)pace_segs_.size(), RAD_COPY_YIELD,
                                   mover_);
    mover_dev_fail(rc, idle_fill_, "rad_memcpy_list_async (held copies)",
                   seg_args(pace_segs_.data(), pace_segs_.size(), mover_));
    for (size_t i = 0; i < n; ++i) {
        Move& m = moves_[(size_t)held_[held_next_ + i].rec];
        const int er = rad_event_record(m.ev, mover_);
        if (rc >= 0) rc = er;
        m.held = false;
    }
    held_next_ += n;
    if (held_next_ == held_.size()) { held_.clear(); held_next_ = 0; }
    return rc;
}

void Mover::pace_begin(int marks_hint) {
    pace_collect_ = false;
    if (pace_marks_ > 0) pace_marks_last_ = pace_marks_;
    const int marks = pace_marks_last_ > 0 ? pace_marks_last_ : std::max(1, marks_hint);
    pace_marks_ = 0;
    const int64_t held = (int64_t)pace_held();
    if (cfg_.pace_units > 0) pace_quota_ = cfg_.pace_units;
    else pace_quota_ = (int)((held + marks - 1) / marks);
}

int Mover::pace_mark(RadStream cs) {
    if (!pacing()) return RAD_OK;
    ++pace_marks_;
    if (pace_held() == 0 || pace_quota_ <= 0 || !mover_) return RAD_OK;
    /* The share goes out behind the next dispatch on the compute stream (a ride: no packet of its
     * own), i.e. once this layer's routed GEMMs are done. Refused while another ride waits on the
     * stream; the share then waits only for the mover's own stream. */
    void* ride = nullptr;
    if (cs && rad_ride(cs, &ride) == RAD_OK && ride) RAD_TRY(rad_ride_wait(mover_, ride));
    const size_t n = std::min((size_t)pace_quota_, pace_held());
    stats_.paced_units += (uint64_t)n;
    ++stats_.paced_marks;
    return send_held(n);
}

int Mover::pace_flush() {
    if (pace_held() == 0) return RAD_OK;
    stats_.paced_late += (uint64_t)pace_held();
    return send_held(pace_held());
}

int Mover::publish_landed(HeatEngine* heat) {
    const uint64_t before = stats_.promotions;
    RAD_TRY(retire(heat, false));
    stats_.early_published += stats_.promotions - before;
    return RAD_OK;
}

/* Brilliance (0.4.0): a move record in a line, for mover_dev_fail. */
std::string Mover::move_args(const Move& m, const char* state) const {
    return fmt("move %d (%s) event %p: a %s of unit %d (layer %d), slab slot %lld, pool slot %lld, "
               "to slot %lld; the mover's stream %p, the compute stream %p",
               (int)(&m - moves_.data()), state, (void*)m.ev, move_kind_name((int)m.kind),
               (int)m.unit, m.unit >= 0 ? (int)plan_->units[(size_t)m.unit].layer : -1,
               (long long)m.slab_slot, (long long)m.pool_slot, (long long)m.to_slot,
               (void*)mover_, (void*)compute_);
}

/* DMA mover path. Each move's event gets a completion word (rad_event_dma), pending from the
 * start, that one weight-table patch on the compute stream sets to 1; the patch dispatch also
 * completes a ride, so it covers every launch before it, as the gate does. Each move is a list on
 * the card's prefetch DMA queue: wait for the ride, copy, write 0 to the word. The compute stream
 * waits on the event only where the run phase reads the slot, and no second compute queue sits on
 * a barrier.
 *
 * Batches of at most kWtabPatch, one patch and one ride each: the ride must complete behind the
 * patch that arms every word its lists will clear, or a list could write its 0 before the 1. A
 * move the engine does not take (no ride spare, a tape recording, a DMA queue kDmaBehindMax lists
 * behind, a ring without room for its list) is copied on the compute stream: its event is
 * recorded there, or, if it was given a word, the word is completed there behind the copy
 * (rad_event_dma_complete).
 *
 * A copy that cannot be queued on the compute stream either leaves a move with no copy and an
 * event nothing completes: the process exits for a restart rather than run on with an unwritten
 * slot or free memory a copy may still reach. */
int Mover::dma_copy(const RadCopySeg* segs, const int32_t* recs, int n) {
    for (int at = 0; at < n; at += kWtabPatch) {
        const int k = std::min(n - at, kWtabPatch);
        int words = 0;
        const int took = dma_batch(segs + at, recs + at, k, &words);
        /* The compute stream is not behind the prefetch engine's wait for the stage lists
         * (flush_moves). */
        if (took < k && wait_stage(compute_) < 0)
            fatal("mover: a copy the DMA engine did not take could not be ordered behind the "
                  "prefill staging (%s); exiting for restart", rad_dev_last_error());
        for (int i = took; i < k; ++i) {
            const RadCopySeg& c = segs[at + i];
            RadEvent ev = moves_[(size_t)recs[at + i]].ev;
            /* An event given a word completes it behind the copy, so the word is not left at 1
             * for good; one never given a word is recorded directly on the compute stream. */
            if (rad_memcpy_async(c.dst, c.src, c.bytes, compute_) < 0 ||
                (i < words ? rad_event_dma_complete(ev, compute_) : rad_event_record(ev, compute_)) < 0)
                fatal("mover: a copy the DMA engine did not take could not go to the compute stream "
                      "either (%s); exiting for restart", rad_dev_last_error());
        }
    }
    return RAD_OK;
}

/* How many moves from the front of the batch the engine took; `*words`, how many from the front
 * were given a completion word, which the compute-stream overflow path must complete
 * (rad_event_dma_complete). */
int Mover::dma_batch(const RadCopySeg* segs, const int32_t* recs, int k, int* words) {
    *words = 0;
    static std::atomic<bool> said{false};
    auto refuse = [&](const char* why) {
        if (!said.exchange(true))
            RAD_INFO("mover: a DMA batch went to the compute stream instead (%s; first of possibly many)", why);
    };
    /* Before anything is armed: the soft limit (kDmaBehindMax). */
    if (rad_xp_behind(device_) + k > kDmaBehindMax) {
        refuse("the DMA queue is too far behind");
        return 0;
    }
    /* The ride first: with another one pending (the common refusal), no event is given a word. A
     * ride not handed to a list completes on the next dispatch, the overflow path's first copy. */
    void* mark = nullptr;
    if (rad_ride(compute_, &mark) < 0 || !mark) {
        refuse("another ride is pending on the compute stream");
        return 0;
    }
    uint32_t* word[kWtabPatch];
    for (int i = 0; i < k; ++i) {
        if (rad_event_dma(moves_[(size_t)recs[i]].ev, compute_, &word[i]) < 0) {
            rad_ride_release(mark, compute_, 1);
            refuse("no completion word");
            return 0;
        }
        *words = i + 1;
    }
    /* The engine reads and writes memory past the L2, in both directions: a source on this card
     * may hold a copy kernel's writes in the L2, and a dirty line of a destination on this card
     * could be written back over the copied bytes later. A system-scope release ahead of the
     * patch the ride completes on writes both back first. */
    if (rad_event_record(wb_, compute_) < 0) {
        rad_ride_release(mark, compute_, 1);
        refuse("the L2 write-back failed");
        return 0;
    }
    WtabPatch arm;
    arm.n = (uint32_t)k;
    for (int i = 0; i < k; ++i) {
        arm.dst[i] = (void**)(void*)word[i];
        arm.val[i] = (void*)(uintptr_t)1;
    }
    if (wtab_patch(arm, compute_) < 0) {
        /* The ride is still pending: it completes on the next dispatch, the overflow copy. */
        rad_ride_release(mark, compute_, 1);
        refuse("the arming patch failed");
        return 0;
    }
    int took = 0;
    for (; took < k; ++took) {
        const uint64_t src = (uint64_t)(uintptr_t)segs[took].src;
        const uint64_t dst = (uint64_t)(uintptr_t)segs[took].dst;
        const uint64_t bytes = (uint64_t)segs[took].bytes;
        /* No yield: the compute stream waits on this copy, and a link hold's release is behind
         * that wait. No wait: a ring without room for the list refuses it before writing anything,
         * and it and the moves after it go to the compute stream. */
        const int xr = rad_xp_list(device_, mark, 1, &src, &dst, &bytes, word[took], 0,
                                   RAD_XP_NO_YIELD | RAD_XP_NO_WAIT);
        if (xr == RAD_E_FULL) {
            refuse("the DMA ring is full");
            break;
        }
        /* Any other refusal may come after part of the list was written, and that part may still
         * write the word: it is not the mover's to complete. */
        if (xr != RAD_OK)
            fatal("mover: the DMA queue failed a list part way (%s); exiting for restart",
                  rad_dev_last_error());
    }
    /* Handed to a list, the backend holds the mark until the engine is past its poll; never
     * handed over, it is reusable once the patch it rode on has run. */
    if (took > 0) rad_ride_release(mark, nullptr, 0);
    else rad_ride_release(mark, compute_, 0);
    return took;
}

/* A copy the engine took is not on the stream: have the stream wait for each one in flight, so a
 * sync after this covers them too. */
int Mover::dma_wait_on_stream() {
    if (!mover_dma_ || !compute_) return RAD_OK;
    for (const Move& m : moves_)
        if (m.state == Move::State::Copying && m.ev) RAD_TRY(rad_event_wait(compute_, m.ev));
    return RAD_OK;
}

bool Mover::stage_pending() const { return stage_read_ && rad_event_query(stage_read_) != 1; }

int Mover::wait_stage(RadStream s) {
    if (!stage_read_) return RAD_OK;
    const int q = rad_event_query(stage_read_);
    if (q < 0) return q;
    return q == 1 ? RAD_OK : rad_event_wait(s, stage_read_);
}

int Mover::sync_transfers() {
    if (stage_stream_) RAD_TRY(rad_stream_sync(stage_stream_));
    return mover_ ? rad_stream_sync(mover_) : RAD_OK;
}

int Mover::drain_dma() {
    if (!mover_dma_ || !compute_) return RAD_OK;
    RAD_TRY(flush_moves());
    return dma_wait_on_stream();
}

int Mover::detach_compute() {
    /* Drop copies still queued (never issued): the compute stream is leaving and nothing will
     * read their results. Wait for any DMA or stream copy already in flight before detaching. */
    move_segs_.clear();
    move_recs_.clear();
    int rc = dma_wait_on_stream();
    if (stage_stream_)
        if (const int sr = rad_stream_sync(stage_stream_); rc >= 0) rc = sr;
    if (mover_)
        if (const int sr = rad_stream_sync(mover_); rc >= 0) rc = sr;
    if (mover_shared_) {
        mover_ = stage_stream_;
        stage_stream_ = nullptr;
        mover_shared_ = false;
    }
    mover_dma_ = false;
    compute_ = nullptr;
    lane1_ = nullptr;
    return rc;
}

int Mover::retire(HeatEngine* heat, bool with_held) {
    RAD_TRY(flush_moves(with_held));
    RadEvent landed = nullptr;   /* a copy that landed, for the acquire below */
    for (Move& m : moves_) {
        if (m.state != Move::State::Copying || m.held) continue;
        const int q = rad_event_query(m.ev);
        if (q < 0) {
            /* The query reports the stream's fault, which may be any earlier work on it: the
             * move named is the first one found unfinished, not necessarily the cause. */
            mover_dev_fail(q, idle_fill_, "rad_event_query", move_args(m, "copying"));
            return RAD_E_DEVICE;
        }
        if (q == 0) continue;
        landed = m.ev;

        --copying_[(size_t)m.unit];
        UnitState& us = unit_[(size_t)m.unit];
        /* The copy has landed: a parked copy of the slot made while it ran is stale too. */
        {
            ClassPools& cp = pools_[(size_t)us.klass];
            if (m.slab_slot >= 0) dev_page_invalidate(cp.slot_ptr(m.slab_slot), cp.stride);
            if (m.to_slot >= 0) dev_page_invalidate(cp.slot_ptr(m.to_slot), cp.stride);
        }
        switch (m.kind) {
            case Move::Kind::Promote:
                us.slab_slot = m.slab_slot;
                /* The source pool slot is freed after quarantine, unless the destination was
                 * lent, in which case the unit keeps it (see promote_to). Under copyless the
                 * unit keeps its pool slot for life, so m.pool_slot is -1 and this is a no-op. */
                if (m.pool_slot >= 0) us.pool_slot = -1;
                us.tier = Tier::VRAM;
                us.site = Site::Device;
                ++stats_.promotions;
                if (heat) heat->set_tier(m.unit, Tier::VRAM);
                break;
            case Move::Kind::Demote:
                /* Out of a lent slot, the unit was a donor (donor_slot): any other unit there is
                 * dropped, not demoted. */
                if (pools_[(size_t)us.klass].is_flex(m.slab_slot)) --pools_[(size_t)us.klass].n_donated;
                us.pool_slot = m.pool_slot;
                us.slab_slot = -1;
                us.tier = Tier::HostPinned;
                /* The unit joins the zero-copy tier: the GEMM streams it from the pinned pool as
                 * it computes. */
                us.site = Site::DeviceZeroCopy;
                ++stats_.demotions;
                if (heat) heat->set_tier(m.unit, Tier::HostPinned);
                break;
            case Move::Kind::Stage:
                /* The destination was published at issue with the event. The copy has landed, so
                 * clear the event and later reads of the staged unit cost no runtime call. No
                 * generation bump: the address did not change, and a bump would make the run
                 * phase wait again on an event that has already signalled. */
                for (rad_weight w : plan_->units[(size_t)m.unit].weights) res_.settle(w);
                /* Straight to Free, skipping quarantine: a staging copy returns no slot (the
                 * later Release does, and is quarantined). Quarantining it would only hold the
                 * record for two more dispatches and stall the prefetch on a real card. */
                m.clear();
                continue;
            case Move::Kind::Admit:
                /* The hot cache's copy landed: like a Stage, the slot was
                 * published at issue and the compute stream waited on the event, which now
                 * clears; and like a Stage it frees nothing, so no quarantine — the slot is
                 * the unit's home from here on. The tier change makes heat rank the unit as
                 * resident (its next miss costs nothing to stream), and evictable: a later
                 * swap frees the slot by bookkeeping (Mover::issue's Evict). */
                for (rad_weight w : plan_->units[(size_t)m.unit].weights) res_.settle(w);
                us.tier = Tier::VRAM;
                us.site = Site::Device;
                ++stats_.promotions;
                if (heat) {
                    heat->set_evictable(m.unit, true);
                    heat->set_tier(m.unit, Tier::VRAM);
                    heat->set_busy(m.unit, false);
                }
                m.clear();
                continue;
            case Move::Kind::Deposit:
                /* The deposit's copy landed: like an Admit, the slot was
                 * published at issue and frees nothing — no quarantine. The tier change at issue
                 * made heat rank the unit as a promotion candidate; the pool slot is the unit's
                 * home, so its demotion is a copyless relabel. */
                for (rad_weight w : plan_->units[(size_t)m.unit].weights) res_.settle(w);
                us.tier = Tier::HostPinned;
                us.site = Site::DeviceZeroCopy;
                if (heat) heat->set_busy(m.unit, false);
                m.clear();
                continue;
            case Move::Kind::Migrate: {
                ClassPools& cp = pools_[(size_t)us.klass];
                if (cp.is_flex(m.slab_slot)) {
                    --cp.n_donated;
                    ++stats_.relocated;
                }
                us.slab_slot = m.to_slot;
                break;
            }
            case Move::Kind::Release:
            case Move::Kind::Drop:
            case Move::Kind::Evict:   /* published at issue, never Copying */
            case Move::Kind::HostMigrate:
                break;
        }
        /* Safe without synchronisation: both copies of the bytes are valid now (see
         * Residency::publish). */
        republish(m.unit);
        m.state = Move::State::Published;
    }

    /* Under DMA copies the engine wrote past the L2, which may still hold the bytes the
     * destination had before. A swap copy is republished above with no wait on the compute
     * stream, and a Stage, Admit or Deposit has its event cleared, so a reader issued from here
     * on waits on nothing. One wait on a landed copy's event (RAD_EVENT_ACQUIRE_SYSTEM, already
     * signalled, so it does not hold the stream) acquires at system scope ahead of every kernel
     * that reads them, on each compute lane: the second lane is not always ordered behind the
     * first. */
    if (mover_dma_ && landed) {
        /* The moves above are published or settled already: a missing acquire cannot be retried. */
        if (rad_event_wait(compute_, landed) < 0 ||
            (lane1_ && *lane1_ && rad_event_wait(*lane1_, landed) < 0))
            fatal("mover: the acquire after a DMA copy could not be queued (%s); exiting for restart",
                  rad_dev_last_error());
    }

    /* Quarantine, as a separate pass. Kernels issued in earlier layers may still name the freed
     * slot. Re-recording the move's event on the compute stream is the barrier: when it signals,
     * every launch made before the publish has retired and the slot is safe to write. It must be
     * downstream of the publish in stream order, so it is not folded into the loop above. */
    for (Move& m : moves_) {
        if (m.state != Move::State::Published) continue;
        if (!compute_) {
            RAD_ERR("mover: no compute stream to quarantine the slot just freed by unit %d",
                    (int)m.unit);
            return RAD_E_STATE;
        }
        RAD_TRY(rad_event_record(m.ev, compute_));
        m.state = Move::State::Quarantine;
        ++stats_.quarantined;
    }

    for (Move& m : moves_) {
        if (m.state != Move::State::Quarantine) continue;
        const int q = rad_event_query(m.ev);
        if (q < 0) {
            /* A quarantine event is recorded on the compute stream: a fault here is a kernel's
             * (or an earlier copy's on that stream), reported at the first quarantined slot. */
            mover_dev_fail(q, idle_fill_, "rad_event_query", move_args(m, "quarantined"));
            return RAD_E_DEVICE;
        }
        if (q == 0) continue;

        /* A Stage record never gets here: it is freed as soon as it lands. */
        ClassPools& cp = pools_[(size_t)unit_[(size_t)m.unit].klass];
        if (m.kind == Move::Kind::Promote) {
            /* Every promotion keeps its pool slot: pool_slot is -1, nothing to free. Under
             * classic, a budgeted promotion frees its source pool slot after quarantine. */
            if (m.pool_slot >= 0) pool_give(cp, m.pool_slot);
        }
        else if (m.kind == Move::Kind::HostMigrate && m.pool_slot >= 0)
            pool_give(cp, m.pool_slot);      /* host-arena compaction: old host slot freed */
        else if (m.kind == Move::Kind::Evict && m.pool_slot >= 0)
            pool_give(cp, m.pool_slot);      /* pool relabel: the slot, named, is freed */
        else if (m.frees_slab())           slab_give(cp, m.slab_slot);
        if (heat && m.kind != Move::Kind::Release) heat->set_busy(m.unit, false);
        m.clear();
    }
    count_flex();
    return RAD_OK;
}

/* ---- BRT M1: residency trace ------------------------------------------------------------- */
std::vector<XUnitDesc> Mover::xtrace_units() const {
    std::vector<XUnitDesc> v;
    if (!plan_) return v;
    v.resize(plan_->units.size());
    for (size_t u = 0; u < plan_->units.size(); ++u) {
        const MoveUnit& mu = plan_->units[u];
        v[u].layer = (int16_t)mu.layer;
        v[u].expert = (int16_t)mu.expert;
        v[u].initial_file = mu.tier == Tier::SSD;
        v[u].initial_ram = mu.tier == Tier::SSD && mu.ram_held;
    }
    return v;
}

int Mover::enable_residency_trace(size_t capacity, int rank) {
    if (!plan_ || capacity == 0) return RAD_E_INVAL;
    if (xtrace_ && xtrace_ != xtrace_own_.get()) return RAD_E_STATE;   /* a caller's is attached */
    try {
        std::unique_ptr<ResidencyTrace> t(new (std::nothrow) ResidencyTrace());
        if (!t || !t->bind(xtrace_units(), capacity, rank)) return RAD_E_NOMEM;
        /* One process-wide instance number, the pid and the session (wall-clock start) keep two
         * movers, ranks, processes or runs from ever writing the same dump. */
        static std::atomic<long long> instances{ 0 };
        xtrace_info_ = XDumpInfo{};
        xtrace_info_.pid = (long long)::getpid();
        xtrace_info_.session = (long long)std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::system_clock::now().time_since_epoch()).count();
        xtrace_info_.instance = instances.fetch_add(1, std::memory_order_relaxed);
        xtrace_info_.device = device_;
        xtrace_path_.clear();
        if (const char* p = std::getenv("BRILLIANCE_XTRACE_FILE"); p && *p)
            xtrace_path_ = fmt("%s.p%lld.s%lld.m%lld.r%d.d%d.tsv", p, xtrace_info_.pid,
                               xtrace_info_.session, xtrace_info_.instance, rank, device_);
        xtrace_ = nullptr;
        xtrace_own_ = std::move(t);
        xtrace_base_ = xtrace_counters();
        xtrace_info_.base = xtrace_base_;
        xtrace_ = xtrace_own_.get();
        RAD_INFO("mover: residency trace on, rank %d, %llu of %llu records kept, %llu KiB",
                 rank, (unsigned long long)xtrace_->capacity(), (unsigned long long)capacity,
                 (unsigned long long)(xtrace_->held_bytes() >> 10));
        return RAD_OK;
    } catch (...) {
        xtrace_ = nullptr;
        xtrace_own_.reset();
        xtrace_path_.clear();
        return RAD_E_NOMEM;
    }
}

XCounters Mover::xtrace_counters() const {
    const MoverStats s = stats_.snapshot();
    XCounters c;
    c.ssd_reads = s.ssd_reads;
    c.ssd_bytes = s.ssd_bytes;
    c.ram_weights = s.ram_weights;
    c.ram_bytes = s.ram_bytes;
    c.pool_evictions = s.pool_evictions;
    return c;
}

bool Mover::xbacked(int32_t unit) const {
    if (!plan_ || unit < 0 || (size_t)unit >= plan_->units.size()) return false;
    const MoveUnit& mu = plan_->units[(size_t)unit];
    for (rad_weight h : mu.weights)
        if (prog_->weights[h].stored_bytes > 0 && !ram_of(h)) return false;
    return !mu.weights.empty();
}

/* ---- BRT M2: last in-memory copy protection ---------------------------------------------- */
bool Mover::copy_survives(int32_t unit, Home losing) const {
    if (!plan_ || unit < 0 || (size_t)unit >= unit_.size()) return false;
    const UnitState& us = unit_[(size_t)unit];
    /* A whole unit in a slab slot that is not the one given up, and not one still being filled. */
    if (losing != Home::Slab && us.slab_slot >= 0 && !copying_[(size_t)unit]) return true;
    /* The pinned pool is a unit's copy only while the unit is served from it (a funded pool slot
     * kept behind a copyless resident is empty until seed_host_copies runs). */
    if (losing != Home::Pool && us.pool_slot >= 0 && us.tier == Tier::HostPinned &&
        !copying_[(size_t)unit])
        return true;
    /* Every stored weight, plane for plane, in the immutable RAM store. */
    return xbacked(unit);
}

bool Mover::fully_backed() const {
    if (!plan_ || !prog_ || !plan_->dynamic) return false;
    bool any = false;
    for (size_t u = 0; u < unit_.size(); ++u) {
        const UnitState& us = unit_[u];
        if (us.klass < 0) continue;
        any = true;
        if (us.slab_slot >= 0 || (us.tier == Tier::HostPinned && us.pool_slot >= 0) ||
            (us.static_off >= 0 && (us.tier == Tier::VRAM || us.tier == Tier::HostPageable)))
            continue;
        if (!xbacked((int32_t)u)) return false;
    }
    return any;
}

int Mover::set_copy_protection(bool on) { return set_protect_mode(on, false); }

/* BRT M2 control: the same protection, eligibility and refusals, with deposits off. */
int Mover::set_no_deposit_control(bool on) { return set_protect_mode(on, on); }

int Mover::set_protect_mode(bool on, bool no_deposits) {
    if (!plan_) return RAD_E_INVAL;
    if (!on) {
        protect_ = false;
        no_deposits_ = false;
        return RAD_OK;
    }
    if (!fully_backed()) {
        RAD_INFO("mover: last-copy protection declined: the plan is not dynamic or a routed unit "
                 "has no in-memory home; the reference policy stays");
        return RAD_E_STATE;
    }
    /* A copyless resident's funded pool slot is empty until seed_host_copies fills it, yet a drop
     * (issue) and a park (drop_slab) give up the slab onto it without asking copy_survives. Until
     * the seed has completed, that slot cannot be shown to be a copy: refuse. */
    if (cfg_.copyless_residents && !seeded_) {
        RAD_INFO("mover: last-copy protection declined: the copyless residents' host copies are "
                 "not seeded; the reference policy stays");
        return RAD_E_STATE;
    }
    protect_ = true;
    no_deposits_ = no_deposits;
    if (no_deposits)
        RAD_INFO("mover: last-copy protection on with deposits off (private no-deposits control, "
                 "not a candidate; heat moves on, rank %d)", plan_->rank);
    else
        RAD_INFO("mover: last-copy protection on (private candidate policy, rank %d)", plan_->rank);
    return RAD_OK;
}

std::string Mover::report() const {
    const double gib = 1.0 / 1073741824.0;
    std::string s = fmt("mover: %llu dispatches, %llu promotions, %llu demotions, %llu prefetches "
                        "(%.2f GiB h2d, %.2f GiB d2h)\n",
                        (unsigned long long)stats_.dispatches,
                        (unsigned long long)stats_.promotions,
                        (unsigned long long)stats_.demotions,
                        (unsigned long long)stats_.prefetched,
                        (double)stats_.h2d_bytes * gib, (double)stats_.d2h_bytes * gib);
    /* The prefill stager's copies (stage_units), which the h2d total above includes; `staged`
     * above counts the next-layer prefetch's units. */
    if (stats_.stage_layers)
        s += fmt("  prefill stager: %llu layer passes staged, %llu units (%.2f GiB) in %llu copies; "
                 "%llu units found no room in the ring and were read in place\n",
                 (unsigned long long)stats_.stage_layers, (unsigned long long)stats_.staged_units,
                 (double)stats_.staged_bytes * gib, (unsigned long long)stats_.stage_copies,
                 (unsigned long long)stats_.stage_overflow);
    /* Supply counters: they separate a mover at its budget from one that never got to spend it. */
    s += fmt("  %llu found no free move record, %llu starved of a slab slot, %llu of a pool "
             "slot; %llu slots quarantined\n",
             (unsigned long long)stats_.no_record, (unsigned long long)stats_.starved_slab,
             (unsigned long long)stats_.starved_pool, (unsigned long long)stats_.quarantined);
    /* The prefill stager (stage_units): the routed layers' pooled units copied into a pass's
     * buffers. Not `prefetched`, which counts the units heat moved into a slab slot: a long-context
     * prefill stages terabytes through here and prefetches nothing, so the promotion line's
     * "staged" read 0 beside /stats's staged bytes (M-16). `overflow` is the units no buffer had
     * room for, read in place: a heavy pooled layer outgrowing the staging ring (M-04). */
    if (stats_.stage_layers || stats_.stage_overflow)
        s += fmt("  stager: %llu routed layers, %llu units staged (%.2f GiB) in %llu copies, %llu "
                 "units no buffer had room for (read in place)\n",
                 (unsigned long long)stats_.stage_layers,
                 (unsigned long long)stats_.staged_units, (double)stats_.staged_bytes * gib,
                 (unsigned long long)stats_.stage_copies,
                 (unsigned long long)stats_.stage_overflow);
    if (stats_.pool_claims || stats_.pool_returns || stats_.pool_squeezes ||
        stats_.pool_starved_full) {
        s += fmt("  two-frontier arena: %llu claims (%.2f GiB), %llu returns, %llu async "
                 "compactions, %llu starved_full, live gap %s\n",
                 (unsigned long long)stats_.pool_claims,
                 (double)stats_.pool_claimed_bytes * gib,
                 (unsigned long long)stats_.pool_returns,
                 (unsigned long long)stats_.pool_squeezes,
                 (unsigned long long)stats_.pool_starved_full,
                 humanb((int64_t)stats_.pool_gap_bytes.load()).c_str());
        for (const ByteArena* ar : arenas()) {
            const ClassPools& cp0 = pools_[(size_t)ar->klass[0]];
            const ClassPools& cp1 = pools_[(size_t)ar->klass[1]];
            s += fmt("  two-frontier vram state: side0 held=%lld free=%lld (%s) | gap=%s | "
                     "side1 held=%lld free=%lld (%s)\n",
                     (long long)cp0.slab.seg_held(0), (long long)cp0.slab.seg_free(0),
                     humanb(ar->used[0]).c_str(), humanb(ar->gap()).c_str(),
                     (long long)cp1.slab.seg_held(0), (long long)cp1.slab.seg_free(0),
                     humanb(ar->used[1]).c_str());
        }
        for (const HostArena* har : host_arenas()) {
            const ClassPools& cp0 = pools_[(size_t)har->klass[0]];
            const ClassPools& cp1 = pools_[(size_t)har->klass[1]];
            int64_t u0 = 0, u1 = 0;
            for (const UnitState& us : unit_) {
                if (us.pool_slot >= 0 && us.klass == har->klass[0]) ++u0;
                else if (us.pool_slot >= 0 && us.klass == har->klass[1]) ++u1;
            }
            s += fmt("  two-frontier host state: side0 held=%lld(u=%lld) free=%lld (%s) | gap=%s | "
                     "side1 held=%lld(u=%lld) free=%lld (%s)\n",
                     (long long)cp0.pool.seg_held(0), (long long)u0, (long long)cp0.pool.seg_free(0),
                     humanb(har->used[0]).c_str(), humanb(har->gap()).c_str(),
                     (long long)cp1.pool.seg_held(0), (long long)u1, (long long)cp1.pool.seg_free(0),
                     humanb(har->used[1]).c_str());
        }
    }
    if (stats_.donated)
        s += fmt("  %llu host copies given by lent units to budgeted victims, %llu such units moved "
                 "by a recall, %llu left past one with no free slot\n",
                 (unsigned long long)stats_.donated, (unsigned long long)stats_.relocated,
                 (unsigned long long)stats_.stranded);
    if (stats_.ssd_reads)
        s += fmt("  file tier: %llu demand reads (%.2f GiB), each a blocking pread in the middle "
                 "of a dispatch. Raise --host-pool-mib.\n",
                 (unsigned long long)stats_.ssd_reads, (double)stats_.ssd_bytes * gib);
    if (stats_.ram_weights || stats_.relaid_weights)
        s += fmt("  expert ram: %llu weights copied from RAM (%.2f GiB) and %llu relaid from the "
                 "drive (%.2f GiB) into the read windows, %.2f s filling them\n",
                 (unsigned long long)stats_.ram_weights, (double)stats_.ram_bytes * gib,
                 (unsigned long long)stats_.relaid_weights, (double)stats_.relaid_bytes * gib,
                 (double)stats_.relay_ns * 1e-9);
    if (stats_.ssd_promotions)
        s += fmt("  hot cache: %llu expert units read into VRAM slots (%.2f GiB) and left there; "
                 "they stream no more\n",
                 (unsigned long long)stats_.ssd_promotions,
                 (double)stats_.ssd_promoted_bytes * gib);
    if (stats_.ssd_deposits)
        s += fmt("  ssd deposits: %llu (%.2f GiB), %llu copyless evictions of cold pool "
                 "units back to the file tier\n",
                 (unsigned long long)stats_.ssd_deposits,
                 (double)stats_.ssd_deposit_bytes * gib,
                 (unsigned long long)stats_.pool_evictions);
    /* The file stager's cost to the issuing thread: read is time in the drive, wait is time on a
     * window whose copies had not drained when it came round again. */
    if (stats_.ssd_layers) {
        const double rs = (double)stats_.ssd_read_ns * 1e-9;
        s += fmt("  file stager: %llu routed layers read, %llu units, %.2f GiB in %llu preads; "
                 "%.2f s reading (%.2f GB/s), %.2f s waiting on windows\n",
                 (unsigned long long)stats_.ssd_layers, (unsigned long long)stats_.ssd_units,
                 (double)stats_.ssd_read_bytes * gib, (unsigned long long)stats_.ssd_preads, rs,
                 rs > 0 ? (double)stats_.ssd_read_bytes / rs * 1e-9 : 0.0,
                 (double)stats_.ssd_wait_ns * 1e-9);
        if (stats_.ssd_skipped_units)
            s += fmt("  file stager: routing-aware reads skipped %llu units (%.2f GiB) whose "
                     "experts were not routed this pass\n",
                     (unsigned long long)stats_.ssd_skipped_units,
                     (double)stats_.ssd_skipped_bytes * gib);
    }
    return s;
}

}  /* namespace rad */
