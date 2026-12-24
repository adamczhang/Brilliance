/* life.cpp -- see life.h. */
#include "ppc/life.h"
#include "rad_internal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include "os/os.h"
#endif

namespace rad {
namespace ppc {

/* ------------------------------------------------------------------ the fault record (pure) */

uint64_t abort_word(int rank, uint32_t reason) {
    return ((uint64_t)(uint32_t)(rank + 1) << 32) | reason;
}

Fault decode_abort(uint64_t word) {
    Fault f;
    if (!word) return f;
    f.any = true;
    f.rank = (int)(uint32_t)(word >> 32) - 1;
    f.reason = (uint32_t)(word & 0xffffffffu);
    return f;
}

std::string fault_text(const Fault& f) {
    if (!f.any) return "no fault";
    std::string posted;
    if (f.err_rank >= 0 && f.step == kStartStep) {
        posted = f.err == RAD_E_NOMEM ? fmt("rank %d ran out of memory", f.err_rank)
                                     : fmt("rank %d stopped: %s", f.err_rank, rad_strerror(f.err));
        if (f.rank == f.err_rank && f.reason == kAbortRankError) return posted;
    } else if (f.err_rank >= 0) {
        posted = fmt("rank %d failed", f.err_rank);
        if (f.step >= 0) posted += fmt(" at step %d", f.step);
        if (f.err < 0) posted += fmt(": %s", rad_strerror(f.err));
    }
    if (f.reason == kAbortNone) return posted + " (posted; the job not yet aborted)";
    const std::string why = abort_reason_name(f.reason);
    if (f.rank >= 0 && f.rank == f.err_rank) return posted + " (" + why + ")";
    const std::string word = f.rank >= 0 ? fmt("rank %d: %s", f.rank, why.c_str())
                                         : "aborted by the supervisor: " + why;
    return posted.empty() ? word : posted + "; " + word;
}

/* ------------------------------------------------------------------ the test hook (pure) */

bool parse_test_fail(const char* s, TestFail* out, std::string* why) {
    *out = TestFail{};
    if (!s || !*s) return false;
    auto num = [](const char* b, const char* e, int* v) {
        if (b == e) return false;
        long long x = 0;
        for (const char* p = b; p < e; ++p) {
            if (*p < '0' || *p > '9') return false;
            x = x * 10 + (*p - '0');
            if (x > 1000000000ll) return false;
        }
        *v = (int)x;
        return true;
    };
    const char* end = s + std::strlen(s);
    const char* colon = std::strchr(s, ':');
    TestFail t;
    bool ok;
    if (colon && !std::strcmp(colon, ":follow")) { t.step = kFollowStep; ok = num(s, colon, &t.rank); }
    else if (colon) ok = num(s, colon, &t.rank) && num(colon + 1, end, &t.step);
    else { t.rank = 1; ok = num(s, end, &t.step); }
    if (!ok) {
        if (why) *why = fmt("BRILLIANCE_PPC_TEST_FAIL='%s' is not <rank>:<step> or <rank>:follow", s);
        return false;
    }
    if (t.rank < 1 || t.rank >= kMaxRanks) {
        if (why) *why = fmt("BRILLIANCE_PPC_TEST_FAIL names rank %d: the hook is a follower's (1 to %d)",
                            t.rank, kMaxRanks - 1);
        return false;
    }
    *out = t;
    return true;
}

#if defined(_WIN32)

namespace {

uint32_t env_ms(const char* name, uint32_t dflt) {
    char buf[32] = { 0 };
    const DWORD got = GetEnvironmentVariableA(name, buf, (DWORD)sizeof buf);
    if (got == 0 || got >= sizeof buf) return dflt;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(buf, &end, 10);
    if (end == buf || *end || v > 3600000ull) return dflt;
    return (uint32_t)v;
}

uint64_t now_ms() { return GetTickCount64(); }

}  /* namespace */

/* ------------------------------------------------------------------ the fault record */

Fault read_fault(const Ctl& c) {
    Fault f;
    if (!c.on()) return f;
    f = decode_abort(c.header()->abort.load(std::memory_order_acquire));
    auto take = [&](int r) {
        RankStatus* st = c.status(r);
        if (!st) return false;
        const int e = st->err.load(std::memory_order_acquire);
        if (e >= 0) return false;
        f.err = e;
        f.step = st->err_step.load(std::memory_order_relaxed);
        f.err_rank = r;
        f.any = true;
        return true;
    };
    if (const Ctl* job = c.home(); !f.any && job && job->on() &&
                                   job->header()->abort.load(std::memory_order_acquire) != 0) {
        for (int r = 0; r < c.world(); ++r)
            if (take(r)) {
                f.rank = r;
                f.reason = kAbortRankError;
                return f;
            }
        return read_fault(*job);
    }
    /* The rank the word names first; else the first rank with an error posted. */
    if (f.rank >= 0 && take(f.rank)) return f;
    for (int r = 0; r < c.world(); ++r)
        if (take(r)) break;
    return f;
}

int rank_fault(Ctl& c, int err, int step, uint32_t reason) {
    if (err >= 0) err = RAD_E_STATE;
    if (!c.on() || c.rank() < 0) return err;
    c.post_error(err, step);
    c.set_state(kRankFailed);
    uint64_t before = 0;
    const bool was = c.aborted(&before) && before != 0;
    c.set_abort(c.rank(), reason);
    if (!was)
        RAD_ERR("process-per-card: rank %d failed at step %d (%s); the job is aborted and every rank "
                "leaves", c.rank(), step, rad_strerror(err));
    return err;
}

int session_fault(Ctl& s, bool job, int err, int step) {
    Ctl* const home = job ? s.home() : nullptr;
    if (!home || !home->on() || !s.on() || s.rank() < 0) return rank_fault(s, err, step);
    if (err >= 0) err = RAD_E_STATE;
    /* The job's abort also wakes the session's ranks: the reason is there before it. */
    s.post_error(err, step);
    (void)rank_fault(*home, err, step);
    s.set_state(kRankFailed);
    s.set_abort(s.rank(), kAbortRankError);
    return err;
}

int rank_fault(int err, int step, uint32_t reason) {
    if (Ctl* c = link_ctl()) return rank_fault(*c, err, step, reason);
    return err >= 0 ? RAD_E_STATE : err;
}

int abort_check() {
    if (link_abort_requested()) return RAD_E_CANCELLED;
    Ctl* c = link_ctl();
    CtlHeader* h = c ? c->header() : nullptr;
    if (h && h->abort.load(std::memory_order_acquire) != 0) return RAD_E_CANCELLED;
    return RAD_OK;
}

int leader_check(Ctl& c, Fault* out) {
    if (!c.on()) return RAD_OK;
    uint64_t w = 0;
    if (c.aborted(&w)) {
        if (out) *out = read_fault(c);
        return RAD_E_CANCELLED;
    }
    int who = -1, step = -1;
    const int e = c.follower_error(&who, &step);
    if (e < 0) {
        /* The follower posted its error but its abort has not landed (or it died between the two):
         * the leader aborts for it, naming it. */
        uint64_t want = 0;
        c.header()->abort.compare_exchange_strong(want, abort_word(who, kAbortRankError));
        c.set_abort(who, kAbortRankError);   /* the event and the doorbells; the word stays first's */
        if (out) *out = read_fault(c);
        return RAD_E_CANCELLED;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the ordered stop */

void leader_stopped(Ctl& c) {
    if (!c.on()) return;
    c.set_state(kRankStopping);
    c.set_stop();
}

bool stop_seen(const Ctl& c) { return c.stopped(); }

namespace {
std::atomic<bool> g_rank_leaving{ false };
struct LifeState {
    std::mutex              mu;
    std::condition_variable cv;
    std::string             exe;   /* empty: brl-stacks.exe beside this executable */
    std::thread             thread;
};
/* Heap-allocated so cross-TU static teardown can still call rank_life_stop() safely. */
LifeState& life_state() {
    static auto* const s = new LifeState;
    return *s;
}
}  /* namespace */

void rank_leaving(Ctl& c, bool failed) {
    g_rank_leaving.store(true, std::memory_order_release);
    life_state().cv.notify_all();
    if (c.on()) c.set_state(failed ? kRankFailed : kRankDone);
    link_leaving();
}

/* ------------------------------------------------------------------ a rank's bound */

bool last_resort_enabled() {
    char buf[16] = { 0 };
    const DWORD got = GetEnvironmentVariableA("BRILLIANCE_PPC_LAST_RESORT", buf, (DWORD)sizeof buf);
    if (got == 0 || got >= sizeof buf) return true;
    return !(_stricmp(buf, "off") == 0 || _stricmp(buf, "0") == 0 || _stricmp(buf, "false") == 0 ||
             _stricmp(buf, "no") == 0);
}

uint32_t exit_grace_ms_from_env() { return env_ms("BRILLIANCE_PPC_EXIT_GRACE_MS", 45000); }

namespace {

/* Where a rank's own stacks go: `<base>.rank<r>.stacks.txt`, the base being BRILLIANCE_PPC_LOG, else
 * this process's log file less its extension (a follower's `<base>.rank<r>.log`, the leader's the
 * server log), else `radiance-ppc-<job>` in the working directory. */
std::string own_stacks_path(int rank, const std::string& job) {
    std::string base;
    if (const char* e = std::getenv(kEnvLogBase); e && *e) base = e;
    if (base.empty()) {
        HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
        char p[MAX_PATH * 2];
        if (h && h != INVALID_HANDLE_VALUE && GetFileType(h) == FILE_TYPE_DISK) {
            const DWORD n = GetFinalPathNameByHandleA(h, p, (DWORD)sizeof p, FILE_NAME_NORMALIZED);
            if (n > 0 && n < sizeof p) {
                base.assign(p, n);
                if (base.rfind("\\\\?\\", 0) == 0) base = base.substr(4);
                const size_t slash = base.find_last_of("\\/"), dot = base.find_last_of('.');
                if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) base.resize(dot);
            }
        }
    }
    if (base.empty()) base = "radiance-ppc-" + job;
    const std::string tag = ".rank" + std::to_string(rank);
    if (base.size() < tag.size() || base.compare(base.size() - tag.size(), tag.size(), tag) != 0) base += tag;
    return base + ".stacks.txt";
}

}  /* namespace */

namespace {
std::atomic<bool>     g_life_started{ false };
std::atomic<uint32_t> g_life_grace{ 0 };   /* 0: from the env when the bound starts */
}  /* namespace */

void rank_life_start(int rank, uint32_t exit_grace_ms, const std::string& stacks_exe) {
    /* Settings first: a later call (the engine's, a test's) refines what link_start started. */
    if (exit_grace_ms) g_life_grace.store(exit_grace_ms);
    LifeState& ls = life_state();
    std::lock_guard<std::mutex> lk(ls.mu);
    if (!stacks_exe.empty()) ls.exe = stacks_exe;
    Ctl* c = link_ctl();
    if (!c || g_life_started.load(std::memory_order_acquire)) return;   /* one bound a process */
    g_life_started.store(true, std::memory_order_release);
    g_rank_leaving.store(false, std::memory_order_release);
    if (rank > 0) shield_console_interrupt();
    const bool may_end = last_resort_enabled();
    if (!may_end)
        RAD_INFO("process-per-card: BRILLIANCE_PPC_LAST_RESORT=off: rank %d stays if it hangs", rank);
    const std::string stacks = own_stacks_path(rank, c->job());
    ls.thread = std::thread([rank, may_end, stacks] {
        LifeState& st = life_state();
        /* Driven by the link's flag (ctl.cpp's watcher sets it on the job's abort event and on the
         * supervisor's death, in every rank). This thread never reads the section, which the
         * process unmaps as it leaves. A rank that has announced its leaving (rank_leaving) is not
         * bounded: it is releasing its card. */
        while (!link_abort_requested()) {
            if (g_rank_leaving.load(std::memory_order_acquire)) return;
            std::unique_lock<std::mutex> wlk(st.mu);
            st.cv.wait_for(wlk, std::chrono::milliseconds(100), [] {
                return g_rank_leaving.load(std::memory_order_acquire) || link_abort_requested();
            });
        }
        const uint32_t g = g_life_grace.load();
        const uint32_t grace = g ? g : exit_grace_ms_from_env();
        const uint64_t t0 = now_ms();
        while (now_ms() - t0 < grace) {
            if (g_rank_leaving.load(std::memory_order_acquire)) return;
            std::unique_lock<std::mutex> wlk(st.mu);
            st.cv.wait_for(wlk, std::chrono::milliseconds(100), [] {
                return g_rank_leaving.load(std::memory_order_acquire);
            });
        }
        if (!may_end) {
            RAD_ERR("process-per-card: rank %d is still here %.0f s after its job's abort; "
                    "BRILLIANCE_PPC_LAST_RESORT=off, so it is left running for the operator", rank,
                    grace / 1000.0);
            return;
        }
        /* The owner's rule (2026-11-30): its stacks first, then it ends itself. */
        RAD_ERR("process-per-card: rank %d did not leave within %.0f s of its job's abort; its stacks, then "
                "it ends itself (the last resort)", rank, grace / 1000.0);
        std::string exe;
        {
            std::lock_guard<std::mutex> elk(st.mu);
            exe = st.exe;
        }
        if (exe.empty()) exe = os::exe_dir() + "\\brl-stacks.exe";
        std::string why;
        if (save_stacks(exe, GetCurrentProcessId(), stacks, 30000, &why))
            RAD_ERR("process-per-card: rank %d's stacks: %s", rank, stacks.c_str());
        else
            RAD_ERR("process-per-card: rank %d's stacks were not saved: %s", rank, why.c_str());
        if (g_rank_leaving.load(std::memory_order_acquire)) return;   /* it left while they were read */
        RAD_ERR("%s", post_check_text(rank, "this rank's card").c_str());
        RAD_ERR("process-per-card: rank %d ends itself now (exit code 3)", rank);
        std::fflush(stdout);
        std::fflush(stderr);
        TerminateProcess(GetCurrentProcess(), (UINT)kExitTerminated);
    });
}

void rank_life_stop() {
    g_rank_leaving.store(true, std::memory_order_release);
    LifeState& ls = life_state();
    std::thread t;
    {
        std::lock_guard<std::mutex> lk(ls.mu);
        ls.cv.notify_all();
        t = std::move(ls.thread);
    }
    if (t.joinable()) {
        if (t.get_id() == std::this_thread::get_id()) t.detach();
        else t.join();
    }
    std::lock_guard<std::mutex> lk(ls.mu);
    g_life_started.store(false, std::memory_order_release);
}

/* ------------------------------------------------------------------ the test hook */

namespace {
std::mutex g_tf_mu;
bool       g_tf_read = false, g_tf_fired = false;
TestFail   g_tf;
}  /* namespace */

void test_fail_reset() {
    std::lock_guard<std::mutex> lk(g_tf_mu);
    g_tf_read = g_tf_fired = false;
    g_tf = TestFail{};
}

int test_fail_check(int rank, int step) {
    {
        std::lock_guard<std::mutex> lk(g_tf_mu);
        if (!g_tf_read) {
            g_tf_read = true;
            char buf[64] = { 0 };
            const DWORD got = GetEnvironmentVariableA("BRILLIANCE_PPC_TEST_FAIL", buf, (DWORD)sizeof buf);
            if (got && got < sizeof buf) {
                std::string why;
                if (!parse_test_fail(buf, &g_tf, &why)) RAD_WARN("process-per-card: %s; ignored", why.c_str());
                else if (rank == g_tf.rank && g_tf.step != kFollowStep)
                    RAD_WARN("process-per-card: TEST HOOK: rank %d will fail its step %d on purpose "
                             "(BRILLIANCE_PPC_TEST_FAIL)", g_tf.rank, g_tf.step);
            }
        }
        if (g_tf_fired || g_tf.rank != rank || g_tf.step != step || rank < 1) return RAD_OK;
        g_tf_fired = true;
    }
    if (step == kFollowStep) {
        RAD_ERR("process-per-card: TEST HOOK: rank %d gives up before its first step on purpose", rank);
        return RAD_E_UNSUPPORTED;
    }
    RAD_ERR("process-per-card: TEST HOOK: rank %d fails step %d on purpose", rank, step);
    return rank_fault(RAD_E_CANCELLED, step, kAbortTest);
}

/* ------------------------------------------------------------------ the supervisor's last resort */

bool save_stacks(const std::string& exe, uint32_t pid, const std::string& path, uint32_t timeout_ms,
                 std::string* why) {
    if (GetFileAttributesW(os::widen(exe).c_str()) == INVALID_FILE_ATTRIBUTES) {
        if (why) *why = "no brl-stacks at " + exe;
        return false;
    }
    SECURITY_ATTRIBUTES sa{ sizeof sa, nullptr, TRUE };
    HANDLE f = CreateFileW(os::widen(path).c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        if (why) *why = fmt("cannot write %s (error %lu)", path.c_str(), GetLastError());
        return false;
    }
    std::wstring cmd = os::widen(os::quote_arg(exe) + " " + std::to_string(pid));
    STARTUPINFOW si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = f;
    si.hStdError = f;
    si.hStdInput = nullptr;
    PROCESS_INFORMATION pi{};
    /* Only the file is inherited. */
    SIZE_T attr_bytes = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_bytes);
    std::vector<char> attr_buf(attr_bytes);
    auto* attrs = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buf.data());
    HANDLE inherit[1] = { f };
    const bool list = InitializeProcThreadAttributeList(attrs, 1, 0, &attr_bytes) &&
                      UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit,
                                                sizeof inherit, nullptr, nullptr);
    STARTUPINFOEXW six{};
    six.StartupInfo = si;
    six.StartupInfo.cb = sizeof six;
    six.lpAttributeList = list ? attrs : nullptr;
    const BOOL ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE,
                                   CREATE_NO_WINDOW | (list ? EXTENDED_STARTUPINFO_PRESENT : 0), nullptr,
                                   nullptr, &six.StartupInfo, &pi);
    const DWORD err = ok ? 0 : GetLastError();
    if (list) DeleteProcThreadAttributeList(attrs);
    CloseHandle(f);
    if (!ok) {
        if (why) *why = fmt("brl-stacks did not start (error %lu)", err);
        return false;
    }
    CloseHandle(pi.hThread);
    const DWORD w = WaitForSingleObject(pi.hProcess, timeout_ms);
    DWORD code = 1;
    if (w != WAIT_OBJECT_0) {
        /* The stack reader is a CPU tool of ours with no card: ending it is safe. */
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 5000);
        if (why) *why = fmt("brl-stacks did not finish in %.0f s", timeout_ms / 1000.0);
        CloseHandle(pi.hProcess);
        return false;
    }
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    if (code != 0) {
        if (why) *why = fmt("brl-stacks exited %lu (see %s)", (unsigned long)code, path.c_str());
        return false;
    }
    return true;
}

std::string post_check_text(int rank, const std::string& card) {
    return fmt("process-per-card: POST-CHECKS after rank %d was terminated: check the cards' power, voltage and "
               "clock settings, run device_test on %s, and reboot before measuring anything if either "
               "looks off", rank, card.c_str());
}

std::vector<int> last_resort(const LastResortIn& in, const std::vector<int>& ranks, LifeEnd* out) {
    auto say = [&](const std::string& l) { if (in.log) in.log(l); else RAD_ERR("%s", l.c_str()); };
    auto card_of = [&](int r) {
        return r < (int)in.cards.size() && !in.cards[(size_t)r].empty() ? in.cards[(size_t)r]
                                                                        : fmt("rank %d's card", r);
    };
    auto proc = [&](int r) { return (HANDLE)in.procs[(size_t)r]; };
    auto alive = [&](int r) { return WaitForSingleObject(proc(r), 0) != WAIT_OBJECT_0; };
    std::vector<int> todo;
    for (int r : ranks)
        if (r >= 0 && r < (int)in.procs.size() && alive(r)) todo.push_back(r);
    /* 1. Every rank's figures and stacks, before anything is ended (a shared job object ends every
     *    rank in it at once). */
    for (int r : todo) {
        const uint32_t pid = (uint32_t)GetProcessId(proc(r));
        std::string fig = fmt("pid %lu", (unsigned long)pid);
        if (in.ctl && in.ctl->on()) {
            fig += fmt(", state %s", rank_state_name(in.ctl->header()->rank[r].state.load()));
            if (RankStatus* st = in.ctl->status(r))
                fig += fmt(", last command %llu, last frame %llu, error %d at step %d",
                           (unsigned long long)st->cmd_seq.load(), (unsigned long long)st->consumed_seq.load(),
                           st->err.load(), st->err_step.load());
        }
        say(fmt("process-per-card: rank %d (%s, %s) did not leave within its grace; the last resort: its "
                "stacks, then its job object ends", r, card_of(r).c_str(), fig.c_str()));
        if (in.stacks_base.empty()) continue;
        const std::string exe = in.stacks_exe.empty() ? os::exe_dir() + "\\brl-stacks.exe" : in.stacks_exe;
        const std::string path = fmt("%s.rank%d.stacks.txt", in.stacks_base.c_str(), r);
        std::string why;
        if (save_stacks(exe, pid, path, in.stacks_timeout_ms, &why)) {
            say(fmt("process-per-card: rank %d's stacks: %s", r, path.c_str()));
            if (out) out->stacks.push_back(path);
        } else {
            say(fmt("process-per-card: rank %d's stacks were not saved: %s", r, why.c_str()));
        }
    }
    /* 2. Their job objects (each distinct one once), or the processes that have none. */
    std::vector<HANDLE> done_jobs;
    for (int r : todo) {
        HANDLE j = r < (int)in.jobs.size() ? (HANDLE)in.jobs[(size_t)r] : nullptr;
        bool ok = false;
        if (j) {
            if (std::find(done_jobs.begin(), done_jobs.end(), j) != done_jobs.end()) continue;
            ok = TerminateJobObject(j, (UINT)kExitTerminated) != FALSE;
            if (ok) done_jobs.push_back(j);
        }
        if (!ok && alive(r)) TerminateProcess(proc(r), (UINT)kExitTerminated);
    }
    /* 3. Gone? Then the rank's record, its ledger row and the post-checks. */
    std::vector<int> gone;
    for (int r : todo) {
        const bool g = WaitForSingleObject(proc(r), 10000) == WAIT_OBJECT_0;
        say(fmt("process-per-card: rank %d %s", r,
                g ? "was TERMINATED (exit code 3)" : "was terminated and is STILL PRESENT after 10 s"));
        if (!g) continue;
        gone.push_back(r);
        if (in.ctl && in.ctl->on()) {
            in.ctl->header()->rank[r].exit_code.store(kExitTerminated);
            in.ctl->ledger_clear_rank(r);
        }
        const std::string pc = post_check_text(r, card_of(r));
        say(pc);
        if (out) {
            out->ended.push_back(r);
            out->post_checks += (out->post_checks.empty() ? "" : "\n") + pc;
        }
    }
    return gone;
}

LifeEnd after_watch(JobResult* jr, const LastResortIn& in) {
    LifeEnd le;
    auto say = [&](const std::string& l) { if (in.log) in.log(l); else RAD_ERR("%s", l.c_str()); };
    Ctl* c = in.ctl && in.ctl->on() ? in.ctl : nullptr;
    if (c) {
        /* The fault, by the rank that aborted the job: a leader that leaves because its follower
         * failed is not the failure. */
        le.fault = read_fault(*c);
        if (le.fault.any) say("process-per-card: the job's fault: " + fault_text(le.fault));
        const int who = le.fault.rank >= 0 ? le.fault.rank : le.fault.err_rank;
        const uint32_t why = le.fault.reason;
        const bool by_rank = why == kAbortRankError || why == kAbortRankDied || why == kAbortRingDamaged ||
                             why == kAbortTest || why == kAbortStartup || why == kAbortNone;
        if (le.fault.any && who >= 0 && by_rank &&
            (jr->end == JobEnd::LeaderFailed || jr->end == JobEnd::RankFailed))
            jr->end = who == 0 ? JobEnd::LeaderFailed : JobEnd::RankFailed;
        /* A service stop: the job's stop event. */
        HANDLE stop = OpenEventA(SYNCHRONIZE, FALSE, object_name(c->job(), "stop").c_str());
        if (stop) {
            le.stop_requested = WaitForSingleObject(stop, 0) == WAIT_OBJECT_0;
            CloseHandle(stop);
        }
        if (le.stop_requested && jr->end == JobEnd::Clean) jr->end = JobEnd::Stopped;
    }
    /* The ranks still running: the last resort, or the report. */
    if (!jr->lingering.empty()) {
        if (in.enabled) {
            const std::vector<int> gone = last_resort(in, jr->lingering, &le);
            std::vector<int> still;
            for (int r : jr->lingering)
                if (std::find(gone.begin(), gone.end(), r) == gone.end()) still.push_back(r);
            for (int r : gone) {
                DWORD code = (DWORD)kExitTerminated;
                GetExitCodeProcess((HANDLE)in.procs[(size_t)r], &code);
                if (r < (int)jr->codes.size()) jr->codes[(size_t)r] = (uint32_t)code;
            }
            jr->lingering = still;
        } else {
            for (int r : jr->lingering)
                say(fmt("process-per-card: rank %d (pid %lu) is still running after its grace; "
                        "BRILLIANCE_PPC_LAST_RESORT=off, so it is left for the operator", r,
                        (unsigned long)GetProcessId((HANDLE)in.procs[(size_t)r])));
        }
    }
    /* The exit code: 3 once the last resort was used or a rank is left; else by the end. */
    const uint32_t lead = jr->codes.empty() ? 259u : jr->codes[0];
    if (!le.ended.empty() || !jr->lingering.empty()) {
        jr->end = JobEnd::Lingering;
        jr->exit_code = kExitTerminated;
    } else if (jr->end == JobEnd::Clean || jr->end == JobEnd::Stopped) {
        jr->exit_code = lead == 259u ? kExitFailed : (int)lead;
    } else if (jr->end == JobEnd::LeaderFailed && lead != 0 && lead != 259u) {
        jr->exit_code = (int)lead;
    } else {
        jr->exit_code = kExitFailed;
    }
    return le;
}

#else   /* !_WIN32: a PPC job is a Windows feature */

Fault read_fault(const Ctl&) { return Fault{}; }
int  rank_fault(Ctl&, int err, int, uint32_t) { return err >= 0 ? RAD_E_STATE : err; }
int  rank_fault(int err, int, uint32_t) { return err >= 0 ? RAD_E_STATE : err; }
int  session_fault(Ctl&, bool, int err, int) { return err >= 0 ? RAD_E_STATE : err; }
int  abort_check() { return RAD_OK; }
int  leader_check(Ctl&, Fault*) { return RAD_OK; }
void leader_stopped(Ctl&) {}
bool stop_seen(const Ctl&) { return false; }
void rank_leaving(Ctl&, bool) {}
void rank_life_start(int, uint32_t, const std::string&) {}
void rank_life_stop() {}
bool last_resort_enabled() { return true; }
uint32_t exit_grace_ms_from_env() { return 45000; }
int  test_fail_check(int, int) { return RAD_OK; }
void test_fail_reset() {}
std::string post_check_text(int, const std::string&) { return {}; }
std::vector<int> last_resort(const LastResortIn&, const std::vector<int>&, LifeEnd*) { return {}; }
LifeEnd after_watch(JobResult*, const LastResortIn&) { return LifeEnd{}; }
bool save_stacks(const std::string&, uint32_t, const std::string&, uint32_t, std::string* why) {
    if (why) *why = "Windows only";
    return false;
}

#endif

}  /* namespace ppc */
}  /* namespace rad */
