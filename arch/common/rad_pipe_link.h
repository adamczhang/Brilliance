/* rad_pipe_link.h -- Brilliance: the shared control of the 2xTP2 pipeline prototype's two stages
 * (RADIANCE_PIPE_STAGE; the prototype is hugypufy's pp2xtp2, arch/common/rad_pipe_relay.h and
 * core/pipe_tokens.h), on Windows.
 *
 * Used by both halves: the architecture plugin's row hand-off (a DLL that reaches the engine only
 * through the ABI) and the engine's token and plan relay. Host tests hold all of it without a card
 * (tests/pipe_link_test.cpp). The header declares; the operating system's half is compiled once in
 * each binary by a source that defines RAD_PIPE_LINK_IMPL before including it (core/pipe_link.cpp,
 * arch/qwen4exp_fp8/pipe_link_impl.cpp), so no header here pulls <windows.h> into the sources that
 * include the engine's headers (its macros break them: win/os/os.h says the same).
 *
 * THE NAMES. Every object is `Local\Brilliance-pipe-<job>-<tag>`: <job> is BRILLIANCE_PIPE_JOB
 * (win\tools\serve-pipe.ps1 sets one per pipeline; unset, "default"), <tag> names the object.
 * Sections are pagefile-backed (CreateFileMapping on INVALID_HANDLE_VALUE): they live while any
 * process holds them and leave nothing on disk. Off Windows a section is the upstream's file
 * mapping (RADIANCE_PIPE_SHM, /dev/shm/radiance-pipe by default, plus "-<tag>") and a doorbell is
 * nothing: the waits nap instead.
 *
 * THE CONTROL SECTION (`ctl`). Fixed offsets, no pointers:
 *   magic, version, the stage count;
 *   the ABORT word: 0, or (stage + 1) << 32 | reason -- the first stage to set it wins, and its
 *     text says why. Either stage reads it in every cross-stage wait;
 *   per stage: its pid, its state (starting, serving, leaving, done, failed) and a heartbeat (ms
 *     of the system's tick count, written every 250 ms by a thread of the process).
 *
 * THE WAITS (Link::wait). Every wait for the other stage is bounded and named. It spins briefly,
 * then sleeps on the channel's doorbell -- a named auto-reset event the other stage rings after it
 * publishes -- in slices of at most 20 ms, and after each slice checks: the condition; the ABORT
 * word (RAD_E_CANCELLED, with the aborting stage's reason); the other stage's state (leaving or
 * done: RAD_E_CANCELLED, "stage N is stopping"); whether its process is alive (no: the ABORT word
 * is set, RAD_E_STATE); its heartbeat (older than 15 s with the process alive: set, RAD_E_STATE);
 * and the bound (RADIANCE_PIPE_WAIT_S, 60 s by default: set, RAD_E_STATE, naming the wait). A
 * doorbell is rung after every publish, so a missed ring costs one slice, never a hang. No wait
 * here calls sleep_for: on Windows that sleeps a timer tick (1 to 15.6 ms). */
#ifndef RAD_PIPE_LINK_H
#define RAD_PIPE_LINK_H

#include "rad_types.h"

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#define RAD_PIPE_LINK_PAUSE() __builtin_ia32_pause()
#else
#define RAD_PIPE_LINK_PAUSE() do {} while (0)
#endif

namespace rad {
namespace pipe {

constexpr uint64_t kCtlMagic   = 0x314b4e4c45504950ull;   /* "PIPELNK1" */
constexpr uint32_t kCtlVersion = 1;
constexpr int      kMaxStages  = 4;

enum State : int32_t {
    kStateNone = 0, kStateStarting = 1, kStateServing = 2, kStateLeaving = 3, kStateDone = 4,
    kStateFailed = 5,
};
inline const char* state_name(int32_t s) {
    switch (s) {
        case kStateNone:     return "not started";
        case kStateStarting: return "starting";
        case kStateServing:  return "serving";
        case kStateLeaving:  return "leaving";
        case kStateDone:     return "done";
        case kStateFailed:   return "failed";
        default:             return "unknown";
    }
}

/* Why a stage set the ABORT word (its low half). */
enum Reason : uint32_t {
    kAbortNone = 0, kAbortTimeout = 1, kAbortPeerDied = 2, kAbortStepFailed = 3, kAbortMismatch = 4,
    kAbortPeerHung = 5, kAbortTest = 6,
};
inline const char* reason_name(uint32_t r) {
    switch (r) {
        case kAbortNone:       return "none";
        case kAbortTimeout:    return "a wait for the other stage ran out";
        case kAbortPeerDied:   return "the other stage's process is gone";
        case kAbortStepFailed: return "a step failed";
        case kAbortMismatch:   return "the stages disagree on a step";
        case kAbortPeerHung:   return "the other stage stopped answering";
        case kAbortTest:       return "a test";
        default:               return "unknown";
    }
}

/* ---------------------------------------------------------------- names and environment */

inline std::string job_name() {
    const char* j = std::getenv("BRILLIANCE_PIPE_JOB");
    std::string s = (j && *j) ? j : "default";
    /* A kernel object name takes no backslash; anything odd becomes '_'. */
    for (char& c : s)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' ||
              c == '_' || c == '.'))
            c = '_';
    return s;
}
inline std::string object_name(const char* tag) {
#if defined(_WIN32)
    return "Local\\Brilliance-pipe-" + job_name() + "-" + tag;
#else
    const char* p = std::getenv("RADIANCE_PIPE_SHM");
    return std::string(p && *p ? p : "/dev/shm/radiance-pipe") + "-" + tag;
#endif
}
/* The bound of every cross-stage wait, RADIANCE_PIPE_WAIT_S (5 to 3600; 60 by default). */
inline uint32_t wait_bound_ms() {
    const char* e = std::getenv("RADIANCE_PIPE_WAIT_S");
    long v = e && *e ? std::strtol(e, nullptr, 10) : 60;
    if (v < 5) v = 5;
    if (v > 3600) v = 3600;
    return (uint32_t)v * 1000u;
}
/* The spin before a wait sleeps on its doorbell, RADIANCE_PIPE_SPIN_US (0 to 20000; 500). */
inline uint32_t spin_us() {
    static const uint32_t us = [] {
        const char* e = std::getenv("RADIANCE_PIPE_SPIN_US");
        long v = e && *e ? std::strtol(e, nullptr, 10) : 500;
        if (v < 0) v = 0;
        if (v > 20000) v = 20000;
        return (uint32_t)v;
    }();
    return us;
}

/* ---------------------------------------------------------------- the operating system's half
 * (defined under RAD_PIPE_LINK_IMPL, below) */

uint64_t now_ms();      /* a monotonic millisecond clock (GetTickCount64) */
uint32_t self_pid();
/* Ends this process now with `code` (the watch's last resort, only when the operator turned it
 * on: Engine::pipe_watch_loop). */
[[noreturn]] void self_end(int code);

struct Section {
    void*  base    = nullptr;
    size_t bytes   = 0;
    void*  handle  = nullptr;   /* the section (Windows) */
    bool   created = false;     /* this open made it (zero-filled) */
};
/* Maps the section `name` at `bytes`, creating it when it is not there. RAD_OK, or a negative
 * RAD_E code with `why` said. A section another opener made smaller is refused. */
int  section_open(const std::string& name, size_t bytes, Section* out, char* why, size_t whyn);
void section_close(Section* s);

struct Bell {
    void* h = nullptr;
};
/* An auto-reset event: one waiter a bell (a channel with two readers has a bell each). */
int  bell_open(const std::string& name, Bell* out);
void bell_ring(const Bell& b);
/* Sleeps until rung or `ms` passed (a null bell sleeps `ms`; on POSIX every bell is null). */
void bell_wait(const Bell& b, uint32_t ms);
void bell_close(Bell* b);

/* Is process `pid` alive? 1 yes, 0 no, -1 cannot tell. `cache`/`cache_pid` keep its handle,
 * closed by process_forget. */
int  process_alive(uint32_t pid, void** cache, uint32_t* cache_pid);
void process_forget(void** cache, uint32_t* cache_pid);

/* ---------------------------------------------------------------- the control section */

struct alignas(64) StageRec {
    std::atomic<uint32_t> pid;
    std::atomic<int32_t>  state;
    std::atomic<uint64_t> beat_ms;      /* now_ms() at its last heartbeat */
    std::atomic<uint64_t> boots;        /* how many times a process has claimed this stage */
    char                  pad[64 - 24];
};
static_assert(sizeof(StageRec) == 64, "StageRec is one cache line");

struct Ctl {
    uint64_t              magic;
    uint32_t              version;
    uint32_t              stages;
    std::atomic<uint64_t> abort;        /* 0, or (stage + 1) << 32 | reason; the first wins */
    std::atomic<uint32_t> why_done;     /* the winner's text is in `why` */
    uint32_t              pad0;
    char                  why[240];
    StageRec              st[kMaxStages];
};

inline uint64_t abort_word(int stage, uint32_t reason) {
    return ((uint64_t)(uint32_t)(stage + 1) << 32) | (uint64_t)reason;
}

/* One process's view of the pipeline's control: open() once a component (the plugin's rank and
 * the engine each have one; they map the same section). */
class Link {
public:
    Link() = default;
    Link(const Link&) = delete;
    Link& operator=(const Link&) = delete;
    ~Link() { close(); }

    /* Maps `ctl`, laid out by its first opener. `claim`: this opener publishes the stage's pid
     * and state (the engine does; a plugin rank only reads). RAD_OK or a negative RAD_E code,
     * `why()` said. */
    int open(int stage, int stages, bool claim) {
        stage_ = stage; stages_ = stages;
        if (stages < 2 || stages > kMaxStages || stage < 0 || stage >= stages) {
            std::snprintf(why_, sizeof why_, "stage %d of %d: the link holds 2 to %d stages", stage,
                          stages, kMaxStages);
            return RAD_E_INVAL;
        }
        const int rc = section_open(object_name("ctl"), sizeof(Ctl), &sec_, why_, sizeof why_);
        if (rc < 0) return rc;
        ctl_ = (Ctl*)sec_.base;
        /* Layout once: the first opener writes the shape and only then the magic. A second
         * opener that arrives in between waits for the magic (microseconds). */
        uint64_t* magic = &ctl_->magic;
        if (sec_.created && __atomic_load_n(magic, __ATOMIC_ACQUIRE) == 0) {
            ctl_->version = kCtlVersion;
            ctl_->stages  = (uint32_t)stages;
            __atomic_store_n(magic, kCtlMagic, __ATOMIC_RELEASE);
        } else {
            const uint64_t t0 = now_ms();
            while (__atomic_load_n(magic, __ATOMIC_ACQUIRE) != kCtlMagic && now_ms() - t0 < 2000)
                RAD_PIPE_LINK_PAUSE();
        }
        if (ctl_->magic != kCtlMagic || ctl_->version != kCtlVersion || ctl_->stages != (uint32_t)stages) {
            std::snprintf(why_, sizeof why_, "%s holds another layout (stages %u, version %u)",
                          object_name("ctl").c_str(), ctl_->stages, ctl_->version);
            close();
            return RAD_E_STATE;
        }
        if (claim) {
            StageRec& me = ctl_->st[stage_];
            me.boots.fetch_add(1, std::memory_order_acq_rel);
            me.beat_ms.store(now_ms(), std::memory_order_release);
            me.state.store(kStateStarting, std::memory_order_release);
            me.pid.store(self_pid(), std::memory_order_release);
        }
        return RAD_OK;
    }
    void close() {
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            process_forget(&peer_proc_, &peer_pid_);
        }
        section_close(&sec_);
        ctl_ = nullptr;
    }
    bool        is_open() const { return ctl_ != nullptr; }
    Ctl*        ctl() const { return ctl_; }
    int         stage() const { return stage_; }
    int         stages() const { return stages_; }
    const char* why() const { return why_; }

    void set_state(int32_t s) {
        if (ctl_) ctl_->st[stage_].state.store(s, std::memory_order_release);
    }
    void beat() {
        if (ctl_) ctl_->st[stage_].beat_ms.store(now_ms(), std::memory_order_release);
    }
    /* Sets the ABORT word for this stage, first wins; true when this call won. Its text says why. */
    bool set_abort(uint32_t reason, const char* fmt, ...) {
        if (!ctl_) return false;
        uint64_t expect = 0;
        if (!ctl_->abort.compare_exchange_strong(expect, abort_word(stage_, reason),
                                                 std::memory_order_acq_rel))
            return false;
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(ctl_->why, sizeof ctl_->why, fmt, ap);
        va_end(ap);
        ctl_->why_done.store(1, std::memory_order_release);
        return true;
    }
    uint64_t abort_value() const { return ctl_ ? ctl_->abort.load(std::memory_order_acquire) : 0; }
    /* "stage 1 aborted the pipeline (a wait for the other stage ran out): <its text>", or "". */
    std::string abort_text() const {
        const uint64_t w = abort_value();
        if (!w) return std::string();
        char buf[400];
        const int st = (int)(w >> 32) - 1;
        const uint32_t r = (uint32_t)w;
        /* The winner claims the word first and writes its text right after (set_abort), so a reader
         * can see the word before the text: it waits for the text, a few microseconds normally, up
         * to 200 ms on a loaded machine (the 12-07 suite under -j 12 caught the gap). */
        bool txt = ctl_->why_done.load(std::memory_order_acquire) != 0;
        for (const uint64_t t0 = now_ms(); !txt && now_ms() - t0 < 200;) {
            for (int i = 0; i < 64; ++i) RAD_PIPE_LINK_PAUSE();
            std::this_thread::yield();
            txt = ctl_->why_done.load(std::memory_order_acquire) != 0;
        }
        std::snprintf(buf, sizeof buf, "stage %d aborted the pipeline (%s)%s%s", st, reason_name(r),
                      txt ? ": " : "", txt ? ctl_->why : "");
        return buf;
    }

    /* The other stage's standing, for a wait: RAD_OK (wait on), RAD_E_CANCELLED (aborted, or the
     * other stage is leaving: `why` says which), RAD_E_STATE (its process died, or it stopped
     * beating: the ABORT word is set here). `peer`: the stage waited for. */
    int check_peer(int peer, char* why, size_t whyn) {
        if (!ctl_) { std::snprintf(why, whyn, "the pipeline link is not open"); return RAD_E_STATE; }
        if (abort_value()) {
            std::snprintf(why, whyn, "%s", abort_text().c_str());
            return RAD_E_CANCELLED;
        }
        const StageRec& p = ctl_->st[peer];
        const int32_t ps = p.state.load(std::memory_order_acquire);
        if (ps == kStateLeaving || ps == kStateDone) {
            std::snprintf(why, whyn, "stage %d is stopping (%s)", peer, state_name(ps));
            return RAD_E_CANCELLED;
        }
        if (ps == kStateFailed) {
            std::snprintf(why, whyn, "stage %d failed", peer);
            return RAD_E_CANCELLED;
        }
        const uint32_t pid = p.pid.load(std::memory_order_acquire);
        if (pid != 0) {
            int alive;
            {
                /* The engine asks from its step loop, its mirror and its watch at once. */
                std::lock_guard<std::mutex> lk(peer_mu_);
                alive = process_alive(pid, &peer_proc_, &peer_pid_);
            }
            if (alive == 0) {
                set_abort(kAbortPeerDied, "stage %d's process %u ended while stage %d watched it",
                          peer, pid, stage_);
                std::snprintf(why, whyn, "%s", abort_text().c_str());
                return RAD_E_STATE;
            }
            const uint64_t beat = p.beat_ms.load(std::memory_order_acquire);
            const uint64_t now = now_ms();
            if (alive == 1 && beat != 0 && now > beat && now - beat > hung_ms_) {
                set_abort(kAbortPeerHung, "stage %d's heartbeat is %llu ms old", peer,
                          (unsigned long long)(now - beat));
                std::snprintf(why, whyn, "%s", abort_text().c_str());
                return RAD_E_STATE;
            }
        }
        return RAD_OK;
    }

    /* Waits for `ready()` on the other stage `peer`, sleeping on `bell` (may be null) between
     * checks. RAD_OK once ready; RAD_E_CANCELLED or RAD_E_STATE with `why` said (see the top of
     * this file). `what` (a printf format with one %llu) and `arg` name the wait in that text.
     * `bound_ms` 0: wait_bound_ms(). `local_bad` (may be null): this process's own failure. */
    template <class Pred>
    int wait(Pred ready, const Bell* bell, int peer, const char* what, unsigned long long arg,
             char* why, size_t whyn, uint32_t bound_ms = 0, const std::atomic<int>* local_bad = nullptr) {
        if (ready()) return RAD_OK;
        if (!bound_ms) bound_ms = wait_bound_ms();
        const auto t0 = std::chrono::steady_clock::now();
        const auto spin = std::chrono::microseconds(spin_us());
        while (std::chrono::steady_clock::now() - t0 < spin) {
            for (int i = 0; i < 64; ++i) RAD_PIPE_LINK_PAUSE();
            if (ready()) return RAD_OK;
        }
        const uint64_t m0 = now_ms();
        for (;;) {
            if (ready()) return RAD_OK;
            if (local_bad && local_bad->load(std::memory_order_acquire)) {
                std::snprintf(why, whyn, "this stage's own hand-off failed");
                return RAD_E_STATE;
            }
            const int pc = check_peer(peer, why, whyn);
            if (pc < 0) return ready() ? RAD_OK : pc;
            const uint64_t el = now_ms() - m0;
            if (el >= bound_ms) {
                char w[160];
                std::snprintf(w, sizeof w, what, arg);
                set_abort(kAbortTimeout, "stage %d waited %.0f s for stage %d: %s", stage_,
                          bound_ms / 1000.0, peer, w);
                std::snprintf(why, whyn, "%s", abort_text().c_str());
                return RAD_E_STATE;
            }
            bell_wait(bell ? *bell : Bell{}, bell ? 20 : 1);
        }
    }

    /* A heartbeat older than this, with the process alive, is a hung stage (15 s; tests shorten). */
    void set_hung_ms(uint64_t ms) { hung_ms_ = ms; }

private:
    Section  sec_;
    Ctl*     ctl_ = nullptr;
    int      stage_ = 0, stages_ = 2;
    std::mutex peer_mu_;          /* guards the cached handle below */
    void*    peer_proc_ = nullptr;
    uint32_t peer_pid_ = 0;
    uint64_t hung_ms_ = 15000;
    char     why_[240] = {0};
};

/* The process's heartbeat: a thread that beats `link`'s stage every 250 ms until stop() (the
 * engine starts one; a stopped process stops beating, which the other stage sees after 15 s). */
class Heartbeat {
public:
    ~Heartbeat() { stop(); }
    void start(Link* link) {
        if (th_.joinable()) return;
        link_ = link;
        run_.store(true, std::memory_order_release);
        th_ = std::thread([this] {
            while (run_.load(std::memory_order_acquire)) {
                link_->beat();
                bell_wait(Bell{}, 250);
            }
        });
    }
    void stop() {
        run_.store(false, std::memory_order_release);
        if (th_.joinable()) th_.join();
    }

private:
    Link*             link_ = nullptr;
    std::atomic<bool> run_{false};
    std::thread       th_;
};

}  // namespace pipe
}  // namespace rad

#endif  // RAD_PIPE_LINK_H

/* ================================================================ the operating system's half
 * Compiled once in each binary: a source defines RAD_PIPE_LINK_IMPL and includes this header and
 * nothing of the engine's. */
#if defined(RAD_PIPE_LINK_IMPL) && !defined(RAD_PIPE_LINK_IMPL_DONE)
#define RAD_PIPE_LINK_IMPL_DONE

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace rad {
namespace pipe {

#if defined(_WIN32)
static std::wstring link_widen(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w((size_t)(n > 0 ? n : 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    return w;
}
#endif

uint64_t now_ms() {
#if defined(_WIN32)
    return (uint64_t)GetTickCount64();
#else
    return (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}
uint32_t self_pid() {
#if defined(_WIN32)
    return (uint32_t)GetCurrentProcessId();
#else
    return (uint32_t)getpid();
#endif
}
void self_end(int code) {
    std::fflush(stdout);
    std::fflush(stderr);
#if defined(_WIN32)
    TerminateProcess(GetCurrentProcess(), (UINT)code);
#endif
    std::_Exit(code);
}

int section_open(const std::string& name, size_t bytes, Section* out, char* why, size_t whyn) {
    *out = Section{};
#if defined(_WIN32)
    const uint64_t b = (uint64_t)bytes;
    HANDLE h = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, (DWORD)(b >> 32),
                                  (DWORD)(b & 0xffffffffu), link_widen(name).c_str());
    const DWORD err = GetLastError();
    if (!h) {
        std::snprintf(why, whyn, "cannot make the section %s (%llu bytes): error %lu", name.c_str(),
                      (unsigned long long)bytes, (unsigned long)err);
        return RAD_E_IO;
    }
    void* v = MapViewOfFile(h, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, bytes);
    if (!v) {
        std::snprintf(why, whyn, "cannot map the section %s at %llu bytes (error %lu): another "
                                 "shape of the model made it smaller", name.c_str(),
                      (unsigned long long)bytes, (unsigned long)GetLastError());
        CloseHandle(h);
        return RAD_E_STATE;
    }
    out->base = v; out->bytes = bytes; out->handle = h; out->created = err != ERROR_ALREADY_EXISTS;
    return RAD_OK;
#else
    const int fd = ::open(name.c_str(), O_RDWR | O_CREAT, 0600);
    if (fd < 0) { std::snprintf(why, whyn, "cannot open %s", name.c_str()); return RAD_E_IO; }
    struct stat st{};
    bool created = false;
    if (::fstat(fd, &st) != 0 || (uint64_t)st.st_size < (uint64_t)bytes) {
        created = st.st_size == 0;
        if (::ftruncate(fd, (off_t)bytes) != 0) {
            ::close(fd);
            std::snprintf(why, whyn, "cannot size %s", name.c_str());
            return RAD_E_IO;
        }
    }
    void* m = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED) { std::snprintf(why, whyn, "cannot map %s", name.c_str()); return RAD_E_IO; }
    out->base = m; out->bytes = bytes; out->created = created;
    return RAD_OK;
#endif
}
void section_close(Section* s) {
    if (!s->base) return;
#if defined(_WIN32)
    UnmapViewOfFile(s->base);
    if (s->handle) CloseHandle((HANDLE)s->handle);
#else
    ::munmap(s->base, s->bytes);
#endif
    *s = Section{};
}

int bell_open(const std::string& name, Bell* out) {
#if defined(_WIN32)
    out->h = CreateEventW(nullptr, FALSE, FALSE, link_widen(name).c_str());
    return out->h ? RAD_OK : RAD_E_IO;
#else
    (void)name;
    out->h = nullptr;
    return RAD_OK;
#endif
}
void bell_ring(const Bell& b) {
#if defined(_WIN32)
    if (b.h) SetEvent((HANDLE)b.h);
#else
    (void)b;
#endif
}
void bell_wait(const Bell& b, uint32_t ms) {
#if defined(_WIN32)
    if (b.h) { WaitForSingleObject((HANDLE)b.h, ms); return; }
    Sleep(ms);
#else
    (void)b;
    std::this_thread::sleep_for(std::chrono::microseconds(ms > 1 ? 1000 * (uint64_t)ms : 200));
#endif
}
void bell_close(Bell* b) {
#if defined(_WIN32)
    if (b->h) CloseHandle((HANDLE)b->h);
#endif
    b->h = nullptr;
}

int process_alive(uint32_t pid, void** cache, uint32_t* cache_pid) {
    if (pid == 0) return -1;
#if defined(_WIN32)
    if (*cache && *cache_pid != pid) { CloseHandle((HANDLE)*cache); *cache = nullptr; }
    if (!*cache) {
        *cache = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
        *cache_pid = pid;
        if (!*cache) return GetLastError() == ERROR_INVALID_PARAMETER ? 0 : -1;
    }
    return WaitForSingleObject((HANDLE)*cache, 0) == WAIT_OBJECT_0 ? 0 : 1;
#else
    (void)cache; (void)cache_pid;
    return ::kill((pid_t)pid, 0) == 0 ? 1 : 0;
#endif
}
void process_forget(void** cache, uint32_t* cache_pid) {
#if defined(_WIN32)
    if (*cache) CloseHandle((HANDLE)*cache);
#endif
    *cache = nullptr;
    *cache_pid = 0;
}

}  // namespace pipe
}  // namespace rad

#endif  // RAD_PIPE_LINK_IMPL
