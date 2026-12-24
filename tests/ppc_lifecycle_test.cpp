/* ppc_lifecycle_test.cpp -- how a process-per-card job ends (core/ppc/life.h, stage ppc5-life), held
 * with STAND-IN rank processes on the CPU.
 *
 * WHY STAND-INS. The paths under test are the ones that must never be tried on the cards to learn
 * whether they work: a rank that never leaves and is terminated, a supervisor that dies, a stop that
 * is not obeyed. A process ended with work on a card has taken the display driver down (the test machine,
 * 2026-10-21 and 2026-11-08). So the supervisor's watch (ppc4's watch_job and ppc5's after_watch, as supervise() runs them), the last resort
 * (ppc::last_resort), the fault record (ppc::rank_fault, ppc::read_fault, ppc::leader_check), the test
 * hook and a rank's own bound run here against processes that hold no card: this executable started
 * again with --brl-ppc5-child, playing a supervisor or a rank in one stated way, over the real
 * control section (ctl.h), its ring, the job link and the console's Ctrl-Break. Only the engine
 * around them is absent.
 *
 * THE CONSOLE. Each case's stand-in supervisor is started with a console of its own (no window), and
 * its ranks share it, as a server's do. Ctrl-Break is sent the way win\tools\stop-server.ps1 sends
 * it: by a shielded process on that console, to every process on it (group 0). The test's own
 * console never sees it.
 *
 * WHAT THIS DOES NOT COVER. No kernel runs, so nothing here says a W1/C1 wait ends on a card, or that
 * HIP releases a card cleanly at exit; a separate session on the cards, run alone, covers
 * those (Ctrl-Break under load, a cooperative follower failure), and it runs with the last resort OFF.
 *
 *   Words       the abort word's encoding, the fault text, BRILLIANCE_PPC_TEST_FAIL's forms
 *   Record      (in process, one section) a follower's fault: STATUS, state FAILED, the first abort
 *               wins; the leader's check turns a posted error into the abort, naming the follower
 *   Clean stop  Ctrl-Break while serving: the followers and the supervisor shield, the leader drains,
 *               writes STOP, every rank exits 0, all within 15 s
 *   Long step   Ctrl-Break during a 3 s step: the leader finishes the step in hand, then stops
 *   Service     the supervisor's stop (Ctl::request_stop): the leader drains as on Ctrl-Break
 *   Fault       BRILLIANCE_PPC_TEST_FAIL=2:3 on four ranks: rank 2 fails step 3, the job ends within
 *               its bound, the record names rank 2 and step 3, and the leader stops serving
 *   Hung        a stand-in that never leaves: after the graces its stacks are saved, its job object
 *               ends it (exit 3) and the post-checks are printed; with the last resort off it is
 *               reported and left
 *   Supervisor  the supervisor dies: every rank sees it and leaves; one that ignores it ends itself
 *               after its own bound (exit 3)
 */
#include "rad_test.h"

#if defined(_WIN32)

#include "ppc/ctl.h"
#include "ppc/job.h"
#include "ppc/life.h"
#include "ppc/supervise.h"
#include "os/os.h"
#include "rad_internal.h"

#include <windows.h>
#include <shellapi.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <algorithm>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace rad;
using namespace rad::ppc;
using radtest::tmp_path;

namespace {

constexpr int64_t kRing = 256 * 1024;
constexpr int kStatSteps = 0;      /* RankStatus::stat[0]: steps done (leader) / applied (follower) */
constexpr int kStatDrain = 1;      /* stat[1]: the leader finished its step in hand after the break */
constexpr int kStatStopFrame = 2;  /* stat[2]: a follower left on the STOP frame */

std::string ev_name(const std::string& job, const char* what) { return object_name(job, what); }

/* ------------------------------------------------------------------ the children */

std::atomic<bool> g_term{ false };

std::string self_cmd(const std::vector<std::string>& args) {
    std::string c = os::quote_arg(os::exe_path()) + " --brl-ppc5-child";
    for (const std::string& a : args) c += " " + os::quote_arg(a);
    return c;
}

/* One stand-in rank. Modes: lead (200 ms steps), long (3 s steps), follow, hung (joins and never
 * leaves, its own bound far off), orphan (ignores the abort; its own bound is 1.5 s). */
int rank_main(const std::string& job, int rank, int world, const std::string& mode) {
    /* The orphan keeps the bound link_start started (its grace from BRILLIANCE_PPC_EXIT_GRACE_MS, which
     * the supervisor-fault case sets); every other stand-in pushes its own far off. */
    const uint32_t own_bound = mode == "orphan" ? 0 : 120000;
    RankLink link;
    if (link.start(job, rank, world) < 0) return 90;
    const char* sx = std::getenv("BRL5T_STACKS");
    rank_life_start(rank, own_bound, sx ? sx : "");
    Ctl* c = link.get();
    RankStatus* me = c->status(rank);
    if (rank == 0) {
        os::on_terminate([](int) { g_term.store(true); });
        c->set_state(kRankServing);
        const uint32_t step_ms = mode == "long" ? 3000 : 200;
        int64_t step = 0;
        for (;;) {
            Fault f;
            if (leader_check(*c, &f) < 0) {
                RAD_ERR("stand-in leader: the job is aborted: %s", fault_text(f).c_str());
                rank_leaving(*c, true);
                return 2;
            }
            if (g_term.load()) break;
            ++step;
            for (int r = 1; r < world; ++r) {
                const int s = c->ring_write(r, kFrameCmd, &step, sizeof step, 2000);
                if (s == RAD_E_CANCELLED) break;
            }
            /* The step: a long one is several slices, and a break mid-step does not cut it short. */
            const bool broke_before = g_term.load();
            for (uint32_t t = 0; t < step_ms; t += 50) {
                if (c->aborted()) break;
                Sleep(50);
            }
            me->stat[kStatSteps].store(step);
            if (!broke_before && g_term.load()) me->stat[kStatDrain].store(1);
        }
        /* Drained: the STOP frame, then the word. */
        static const char stop[] = "STOP";
        for (int r = 1; r < world; ++r) (void)c->ring_write(r, kFrameRaw, stop, 4, 1000);
        leader_stopped(*c);
        rank_leaving(*c, false);
        return 0;
    }
    c->set_state(kRankServing);
    if (mode == "hung" || mode == "orphan") {
        for (;;) Sleep(1000);   /* ends from outside (hung) or by its own bound (orphan) */
    }
    for (;;) {
        const uint8_t* src = nullptr;
        uint16_t type = 0;
        int64_t bytes = 0;
        const int s = c->ring_next(&src, &type, &bytes, 100);
        if (s == RAD_E_CANCELLED) {
            /* The STOP word with nothing queued (ctl.h) is the ordered stop; the abort is not. */
            if (!c->aborted() && stop_seen(*c)) { rank_leaving(*c, false); return 0; }
            rank_leaving(*c, true);
            return 2;
        }
        if (s == RAD_E_FULL) {
            if (stop_seen(*c)) { rank_leaving(*c, false); return 0; }
            continue;
        }
        if (s < 0) { rank_leaving(*c, true); return 3; }
        if (type == kFrameRaw && bytes == 4 && std::memcmp(src, "STOP", 4) == 0) {
            c->ring_done();
            me->stat[kStatStopFrame].store(1);
            rank_leaving(*c, false);
            return 0;
        }
        int64_t step = 0;
        if (bytes == sizeof step) std::memcpy(&step, src, sizeof step);
        if (test_fail_check(rank, (int)step) < 0) { c->ring_done(); rank_leaving(*c, true); return 1; }
        Sleep(10);
        me->cmd_seq.store((uint64_t)step);
        me->stat[kStatSteps].store(step);
        c->ring_done();
    }
}

HANDLE spawn_rank(const std::string& cmd, HANDLE out, HANDLE job) {
    std::wstring w = os::widen(cmd);
    STARTUPINFOW si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = out;
    si.hStdError = out;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi{};
    /* Suspended until it is in its job object; on this console, in this process group. */
    if (!CreateProcessW(nullptr, w.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED, nullptr, nullptr, &si, &pi))
        return nullptr;
    if (job) AssignProcessToJobObject(job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    return pi.hProcess;
}

/* The stand-in supervisor:
 *   sup <job> <modes, comma> <how: break|service|run|die> <stop,clean,abort graces ms> <result> <stacks>
 * Creates the section, shields itself, starts one rank a mode (each in its own job object), and
 * once every rank serves: `break` sends Ctrl-Break to its console when the test sets <job>-go, as
 * stop-server.ps1 does; `service` asks the leader to stop (Ctl::request_stop); `run` only watches;
 * `die` writes the ranks' pids and dies when <job>-go is set. Then watch_job and after_watch, as
 * supervise() runs them, and the result. */
int sup_main(const std::vector<std::string>& a) {
    const std::string job = a[1];
    std::vector<std::string> modes;
    for (std::stringstream ss(a[2]); ss.good();) { std::string m; std::getline(ss, m, ','); modes.push_back(m); }
    const std::string how = a[3];
    unsigned g_stop = 0, g_clean = 0, g_abort = 0;
    std::sscanf(a[4].c_str(), "%u,%u,%u", &g_stop, &g_clean, &g_abort);
    const std::string result = a[5], stacks = a[6];
    const int world = (int)modes.size();

    Ctl ctl;
    if (ctl.create(job, world, kRing, GetTickCount64()) < 0) return 80;
    shield_console_interrupt();
    HANDLE go = CreateEventA(nullptr, TRUE, FALSE, ev_name(job, "go").c_str());
    SetEnvironmentVariableA(kEnvSupervisor, std::to_string(GetCurrentProcessId()).c_str());
    HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
    std::vector<void*> procs, jobs;
    /* One job object a rank, or (BRL5T_SHARED_JOB=1) one for the whole job, as supervise() makes it. */
    const bool shared = std::getenv("BRL5T_SHARED_JOB") != nullptr;
    HANDLE shared_job = shared ? CreateJobObjectA(nullptr, nullptr) : nullptr;
    for (int r = 0; r < world; ++r) {
        HANDLE j = shared ? shared_job : CreateJobObjectA(nullptr, nullptr);   /* not kill-on-close */
        HANDLE p = spawn_rank(self_cmd({ "rank", job, std::to_string(r), std::to_string(world), modes[(size_t)r] }),
                              out, j);
        if (!p) return 81;
        procs.push_back(p);
        jobs.push_back(j);
    }
    /* Every rank serving (bounded), then the trigger. */
    for (int t = 0; t < 400; ++t) {
        int n = 0;
        for (int r = 0; r < world; ++r) n += ctl.header()->rank[r].state.load() == kRankServing;
        if (n == world) break;
        Sleep(25);
    }
    /* ppc4's watch, then ppc5's end of the job: the code supervise() runs. */
    Policy pol;
    pol.stop_grace_ms = g_stop;
    pol.abort_grace_ms = g_abort;
    pol.tick_ms = 100;
    LastResortIn lri;
    lri.procs = procs;
    lri.jobs = jobs;
    lri.ctl = &ctl;
    lri.enabled = last_resort_enabled();
    lri.stacks_base = stacks;
    lri.stacks_exe = std::getenv("BRL5T_STACKS") ? std::getenv("BRL5T_STACKS") : "";
    for (int r = 0; r < world; ++r) lri.cards.push_back(fmt("stand-in card %d", r));
    lri.log = [&](const std::string& l) { std::fprintf(stderr, "%s\n", l.c_str()); std::fflush(stderr); };

    std::atomic<uint64_t> t_event{ 0 };
    std::thread trig;
    if (how == "break" || how == "service") {
        trig = std::thread([&] {
            WaitForSingleObject(go, 30000);
            t_event.store(GetTickCount64());
            if (how == "break") GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, 0);
            else ctl.request_stop();
        });
    } else if (how == "die") {
        FILE* f = std::fopen(result.c_str(), "wb");
        if (!f) return 82;
        for (void* p : procs) std::fprintf(f, "%lu\n", (unsigned long)GetProcessId((HANDLE)p));
        std::fclose(f);
        WaitForSingleObject(go, 30000);
        Sleep(200);
        ExitProcess(9);   /* the supervisor's fault: gone without a word */
    }
    JobResult jr = watch_job(procs, &ctl, pol, [&](const char*) {
        if (!t_event.load() && ctl.aborted()) t_event.store(GetTickCount64());
    });
    if (!t_event.load() && ctl.aborted()) t_event.store(GetTickCount64());   /* no tick before the exits */
    const LifeEnd le = after_watch(&jr, lri);
    const uint64_t t_end = GetTickCount64();
    if (trig.joinable()) trig.join();
    const uint64_t ms = t_event.load() ? t_end - t_event.load() : 0;
    std::fprintf(stderr, "process-per-card: the job ended: %s\n", job_result_text(jr).c_str());

    FILE* f = std::fopen((result + ".tmp").c_str(), "wb");
    if (!f) return 83;
    std::fprintf(f, "end=%d\nexit=%d\nterminated=%d\nms=%llu\n", (int)jr.end, jr.exit_code,
                 le.ended.empty() ? 0 : 1, (unsigned long long)ms);
    std::string codes, term, ling;
    for (uint32_t c : jr.codes) codes += std::to_string(c) + ",";
    for (int r : le.ended) term += std::to_string(r) + ",";
    for (int r : jr.lingering) ling += std::to_string(r) + ",";
    std::fprintf(f, "codes=%s\nterm=%s\nlinger=%s\nstacks=%zu\n", codes.c_str(), term.c_str(), ling.c_str(),
                 le.stacks.size());
    for (size_t i = 0; i < le.stacks.size(); ++i) std::fprintf(f, "stackfile%zu=%s\n", i, le.stacks[i].c_str());
    std::fprintf(f, "fault_any=%d\nfault_rank=%d\nfault_reason=%u\nfault_err_rank=%d\nfault_step=%d\nstop_req=%d\n",
                 le.fault.any ? 1 : 0, le.fault.rank, le.fault.reason, le.fault.err_rank, le.fault.step,
                 le.stop_requested ? 1 : 0);
    for (int r = 0; r < world; ++r)
        std::fprintf(f, "stat%d=%lld,%lld,%lld\n", r, (long long)ctl.status(r)->stat[kStatSteps].load(),
                     (long long)ctl.status(r)->stat[kStatDrain].load(),
                     (long long)ctl.status(r)->stat[kStatStopFrame].load());
    std::string one = job_result_text(jr) + (le.fault.any ? "; " + fault_text(le.fault) : std::string());
    for (char& ch : one) if (ch == '\n') ch = ' ';
    std::fprintf(f, "text=%s\n", one.c_str());
    std::string pc = le.post_checks;
    for (char& ch : pc) if (ch == '\n') ch = '|';
    std::fprintf(f, "post=%s\n", pc.c_str());
    std::fclose(f);
    MoveFileExA((result + ".tmp").c_str(), result.c_str(), MOVEFILE_REPLACE_EXISTING);
    for (void* p : procs) CloseHandle((HANDLE)p);
    std::vector<void*> closed;
    for (void* j : jobs)
        if (j && std::find(closed.begin(), closed.end(), j) == closed.end()) { CloseHandle((HANDLE)j); closed.push_back(j); }
    return jr.exit_code;
}

int child_main(int argc, wchar_t** argv) {
    std::vector<std::string> a;
    for (int i = 2; i < argc; ++i) a.push_back(os::narrow(argv[i]));
    if (a.size() >= 5 && a[0] == "rank")
        return rank_main(a[1], std::atoi(a[2].c_str()), std::atoi(a[3].c_str()), a[4]);
    if (a.size() >= 7 && a[0] == "sup") return sup_main(a);
    return 100;
}

/* ------------------------------------------------------------------ the parent's fixtures */

std::string fresh_job() {
    static int n = 0;
    return fmt("brl5t%lu-%d-%llu", (unsigned long)GetCurrentProcessId(), ++n,
               (unsigned long long)(GetTickCount64() % 100000));
}

std::string find_stacks_exe() {
    const std::string d = os::exe_dir();
    for (const std::string& p : { d + "\\brl-stacks.exe", d + "\\..\\bin\\brl-stacks.exe", d + "\\bin\\brl-stacks.exe" })
        if (GetFileAttributesA(p.c_str()) != INVALID_FILE_ATTRIBUTES) return p;
    return {};
}

struct Run {
    std::map<std::string, std::string> kv;
    uint32_t sup_code = 0;
    uint64_t wall_ms = 0;
    std::string log;
    bool ok = false;
    std::string get(const std::string& k) const { auto i = kv.find(k); return i == kv.end() ? "" : i->second; }
    long long num(const std::string& k) const { return std::atoll(get(k).c_str()); }
};

std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/* Start the stand-in supervisor on a console of its own (no window), its output in a log file. */
HANDLE start_sup(const std::vector<std::string>& args, const std::string& logp) {
    SECURITY_ATTRIBUTES sa{ sizeof sa, nullptr, TRUE };
    HANDLE lf = CreateFileA(logp.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, CREATE_ALWAYS,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
    std::wstring w = os::widen(self_cmd(args));
    STARTUPINFOW si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = lf;
    si.hStdError = lf;
    si.hStdInput = nullptr;
    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessW(nullptr, w.data(), nullptr, nullptr, TRUE,
                                   CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &pi);
    if (lf != INVALID_HANDLE_VALUE) CloseHandle(lf);
    if (!ok) return nullptr;
    CloseHandle(pi.hThread);
    return pi.hProcess;
}

/* One case: the supervisor with `modes`, triggered by `how` after `go_ms`. */
Run run_job_id(const std::string& job, const std::string& modes, const std::string& how,
               const std::string& graces, uint32_t go_ms) {
    Run r;
    const std::string res = tmp_path(job + ".result"), logp = tmp_path(job + ".log"),
                      stacks = tmp_path(job);
    HANDLE go = CreateEventA(nullptr, TRUE, FALSE, ev_name(job, "go").c_str());
    const auto t0 = std::chrono::steady_clock::now();
    HANDLE sup = start_sup({ "sup", job, modes, how, graces, res, stacks }, logp);
    if (!sup) { CloseHandle(go); return r; }
    Sleep(go_ms);
    SetEvent(go);
    const bool done = WaitForSingleObject(sup, 60000) == WAIT_OBJECT_0;
    r.wall_ms = (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
    DWORD code = 0;
    GetExitCodeProcess(sup, &code);
    r.sup_code = code;
    if (!done) {
        /* A stand-in supervisor (no card) that hung the test: end it so the case fails cleanly. */
        TerminateProcess(sup, 99);
        WaitForSingleObject(sup, 5000);
    }
    CloseHandle(sup);
    CloseHandle(go);
    std::stringstream ss(slurp(res));
    for (std::string line; std::getline(ss, line);) {
        const size_t eq = line.find('=');
        if (eq != std::string::npos) r.kv[line.substr(0, eq)] = line.substr(eq + 1);
    }
    r.log = slurp(logp);
    r.ok = done && !r.kv.empty();
    if (!r.ok || r.num("exit") != (long long)r.sup_code) std::fprintf(stderr, "---- supervisor log\n%s----\n", r.log.c_str());
    return r;
}

Run run_job(const std::string& modes, const std::string& how, const std::string& graces, uint32_t go_ms) {
    return run_job_id(fresh_job(), modes, how, graces, go_ms);
}

struct EnvSet {
    std::string name;
    EnvSet(const char* n, const char* v) : name(n) { SetEnvironmentVariableA(n, v); }
    ~EnvSet() { SetEnvironmentVariableA(name.c_str(), nullptr); }
};

}  /* namespace */

/* ------------------------------------------------------------------ pure */

TEST(words_abort_encoding) {
    CHECK_EQ(abort_word(2, kAbortRankError), ((uint64_t)3 << 32) | kAbortRankError);
    const Fault f = decode_abort(abort_word(2, kAbortRankError));
    CHECK(f.any);
    CHECK_EQ(f.rank, 2);
    CHECK_EQ(f.reason, (uint32_t)kAbortRankError);
    const Fault s = decode_abort(abort_word(-1, kAbortSupervisorGone));
    CHECK_EQ(s.rank, -1);
    CHECK(!decode_abort(0).any);
    Fault t = decode_abort(abort_word(3, kAbortRankError));
    t.err_rank = 3; t.err = RAD_E_CANCELLED; t.step = 17;
    const std::string txt = fault_text(t);
    CHECK(txt.find("rank 3 failed at step 17") != std::string::npos);
    CHECK(fault_text(s).find("supervisor") != std::string::npos);
    CHECK_EQ(fault_text(Fault{}), std::string("no fault"));
}

TEST(words_test_fail) {
    TestFail t;
    CHECK(parse_test_fail("2:3", &t));
    CHECK_EQ(t.rank, 2);
    CHECK_EQ(t.step, 3);
    CHECK(parse_test_fail("5", &t));
    CHECK_EQ(t.rank, 1);
    CHECK_EQ(t.step, 5);
    CHECK(parse_test_fail("2:follow", &t));
    CHECK_EQ(t.rank, 2);
    CHECK_EQ(t.step, kFollowStep);
    CHECK(!parse_test_fail("0:follow", &t));
    CHECK(!parse_test_fail("2:following", &t));
    std::string why;
    CHECK(!parse_test_fail("0:3", &t, &why));   /* the leader: refused */
    CHECK(why.find("follower") != std::string::npos);
    CHECK(!parse_test_fail("x:3", &t));
    CHECK(!parse_test_fail("2:", &t));
    CHECK(!parse_test_fail("", &t));
    CHECK(!parse_test_fail(nullptr, &t));
    CHECK(!parse_test_fail("9:1", &t));
}

/* ------------------------------------------------------------------ the record, in one process */

TEST(follower_start_status_names_the_aborting_rank_without_setting_the_abort) {
    const std::string job = fresh_job();
    Ctl sup, lead, f1, f2;
    REQUIRE_OK(sup.create(job, 3, kRing, 1));
    REQUIRE_OK(lead.open(job, 0, 3));
    REQUIRE_OK(f1.open(job, 1, 3));
    REQUIRE_OK(f2.open(job, 2, 3));
    f1.post_error(RAD_E_STATE, kStartStep);
    f2.post_error(RAD_E_NOMEM, kStartStep);
    CHECK(!lead.aborted());
    sup.set_abort(2, kAbortRankError);
    const Fault f = read_fault(lead);
    CHECK_EQ(f.err_rank, 2);
    CHECK_EQ(f.err, RAD_E_NOMEM);
    CHECK_EQ(f.step, kStartStep);
    CHECK_EQ(fault_text(f), std::string("rank 2 ran out of memory"));
    Fault other = f;
    other.err = RAD_E_DEVICE;
    CHECK_EQ(fault_text(other), std::string("rank 2 stopped: device error"));
    int who = -1;
    CHECK_EQ(lead.agree_equal("declare.program", 0, &who), RAD_E_CANCELLED);
    CHECK_EQ(who, -1);
}

TEST(record_follower_fault_and_leader_check) {
    const std::string job = fresh_job();
    Ctl sup, lead, f1, f2;
    CHECK_EQ(sup.create(job, 3, kRing, 1), RAD_OK);
    CHECK_EQ(lead.open(job, 0, 3), RAD_OK);
    CHECK_EQ(f1.open(job, 1, 3), RAD_OK);
    CHECK_EQ(f2.open(job, 2, 3), RAD_OK);
    CHECK_EQ(leader_check(lead), RAD_OK);
    CHECK(!read_fault(sup).any);

    /* A follower posts its error without the abort (as if it died between the two): the leader's
     * check aborts for it, naming it. */
    f2.post_error(RAD_E_STATE, 9);
    Fault got;
    CHECK_EQ(leader_check(lead, &got), RAD_E_CANCELLED);
    CHECK(got.any);
    CHECK_EQ(got.rank, 2);
    CHECK_EQ(got.reason, (uint32_t)kAbortRankError);
    CHECK_EQ(got.step, 9);
    CHECK(sup.aborted());

    /* A fresh job: rank_fault sets STATUS, the state, and the first abort wins. */
    const std::string job2 = fresh_job();
    Ctl s2, a, b, c;
    CHECK_EQ(s2.create(job2, 3, kRing, 2), RAD_OK);
    CHECK_EQ(a.open(job2, 0, 3), RAD_OK);
    CHECK_EQ(b.open(job2, 1, 3), RAD_OK);
    CHECK_EQ(c.open(job2, 2, 3), RAD_OK);
    CHECK_EQ(rank_fault(b, RAD_E_CANCELLED, 4), RAD_E_CANCELLED);
    CHECK_EQ(rank_fault(c, RAD_E_STATE, 5), RAD_E_STATE);
    const Fault f = read_fault(s2);
    CHECK_EQ(f.rank, 1);
    CHECK_EQ(f.err_rank, 1);
    CHECK_EQ(f.step, 4);
    CHECK_EQ(s2.header()->rank[1].state.load(), (int)kRankFailed);
    CHECK_EQ(leader_check(a), RAD_E_CANCELLED);
    /* The rings refuse on the abort: a write with room and a follower's wait (ctl.cpp). */
    int64_t v = 1;
    CHECK_EQ(a.ring_write(1, kFrameCmd, &v, sizeof v, 100), RAD_E_CANCELLED);
    const uint8_t* src = nullptr; uint16_t ty = 0; int64_t by = 0;
    CHECK_EQ(c.ring_next(&src, &ty, &by, 100), RAD_E_CANCELLED);
    CHECK(fault_text(f).find("rank 1 failed at step 4") != std::string::npos);
}

TEST(record_stop_word) {
    const std::string job = fresh_job();
    Ctl sup, lead, f1;
    CHECK_EQ(sup.create(job, 2, kRing, 3), RAD_OK);
    CHECK_EQ(lead.open(job, 0, 2), RAD_OK);
    CHECK_EQ(f1.open(job, 1, 2), RAD_OK);
    CHECK(!stop_seen(f1));
    leader_stopped(lead);
    CHECK(stop_seen(f1));
    CHECK_EQ(sup.header()->rank[0].state.load(), (int)kRankStopping);
    CHECK(!sup.aborted());
}

/* ------------------------------------------------------------------ stand-in jobs */

TEST(clean_stop_ctrl_break) {
    const Run r = run_job("lead,follow,follow", "break", "40000,20000,30000", 1000);
    CHECK(r.ok);
    CHECK_EQ(r.num("end"), (long long)JobEnd::Clean);
    CHECK_EQ(r.num("exit"), 0);
    CHECK_EQ(r.get("codes"), std::string("0,0,0,"));
    CHECK_EQ(r.num("terminated"), 0);
    CHECK_EQ(r.num("fault_any"), 0);
    CHECK(r.num("ms") < 15000);   /* the gate: a clean stop within 15 s */
    const std::string s1 = r.get("stat1");   /* steps,drain,stop-frame */
    CHECK(s1.size() >= 2 && s1.compare(s1.size() - 2, 2, ",1") == 0);   /* left on the STOP frame */
    CHECK_EQ(r.get("linger"), std::string(""));
    CHECK(r.get("text").rfind("clean", 0) == 0);
    std::fprintf(stderr, "  clean stop: %s ms from the break to the last exit\n", r.get("ms").c_str());
}

TEST(ctrl_break_during_long_step) {
    const Run r = run_job("long,follow", "break", "40000,20000,30000", 1200);
    CHECK(r.ok);
    CHECK_EQ(r.num("end"), (long long)JobEnd::Clean);
    CHECK_EQ(r.get("codes"), std::string("0,0,"));
    /* The leader finished the step it was in when the break came, then stopped. */
    CHECK(r.get("stat0").find(",1,") != std::string::npos);
    CHECK(r.num("ms") < 15000);
    std::fprintf(stderr, "  long step: %s ms from the break to the last exit\n", r.get("ms").c_str());
}

TEST(service_stop_request) {
    const Run r = run_job("lead,follow", "service", "40000,20000,30000", 800);
    CHECK(r.ok);
    CHECK_EQ(r.num("end"), (long long)JobEnd::Stopped);
    CHECK_EQ(r.get("codes"), std::string("0,0,"));
    CHECK_EQ(r.num("exit"), 0);
    CHECK(r.num("ms") < 15000);
}

TEST(follower_fault_ends_job) {
    test_fail_reset();
    EnvSet e("BRILLIANCE_PPC_TEST_FAIL", "2:3");
    const Run r = run_job("lead,follow,follow,follow", "run", "40000,20000,30000", 0);
    CHECK(r.ok);
    CHECK_EQ(r.num("end"), (long long)JobEnd::RankFailed);
    CHECK_EQ(r.num("fault_rank"), 2);
    CHECK_EQ(r.num("fault_err_rank"), 2);
    CHECK_EQ(r.num("fault_step"), 3);
    CHECK_EQ(r.num("fault_reason"), (long long)kAbortTest);
    CHECK_EQ(r.num("terminated"), 0);
    CHECK_EQ(r.num("exit"), kExitFailed);
    /* The leader did not go on serving: it left with an error a step or two after the fault. */
    const std::string codes = r.get("codes");
    CHECK(codes.rfind("2,", 0) == 0);
    CHECK(std::atoll(r.get("stat0").c_str()) <= 6);
    CHECK(r.num("ms") < 5000);   /* well inside the abort grace */
    CHECK(r.get("text").find("rank 2 failed at step 3") != std::string::npos);
    std::fprintf(stderr, "  follower fault: the job ended %s ms after it; %s\n", r.get("ms").c_str(),
                 r.get("text").c_str());
}

TEST(short_job_id_follower_fault_ends_job) {
    test_fail_reset();
    const std::string job = fmt("s%lx-%04x", (unsigned long)GetCurrentProcessId(),
                                (unsigned)(GetTickCount64() & 0xffffu));
    /* Stay within MSVC's 15-byte std::string inline buffer so any static-init-order defect
     * on the stand-in link path fails deterministically instead of only on tick wraparound. */
    CHECK(job.size() <= 15);
    CHECK(valid_job_id(job));
    EnvSet e("BRILLIANCE_PPC_TEST_FAIL", "1:2");
    const Run r = run_job_id(job, "lead,follow", "run", "40000,20000,30000", 0);
    CHECK(r.ok);
    CHECK_EQ(r.num("end"), (long long)JobEnd::RankFailed);
    CHECK_EQ(r.num("fault_rank"), 1);
    CHECK_EQ(r.num("fault_err_rank"), 1);
    CHECK_EQ(r.num("fault_step"), 2);
    CHECK_EQ(r.num("fault_reason"), (long long)kAbortTest);
    CHECK_EQ(r.num("terminated"), 0);
    CHECK_EQ(r.num("exit"), kExitFailed);
    CHECK_EQ(r.get("codes"), std::string("2,1,"));
    CHECK(std::atoll(r.get("stat0").c_str()) <= 6);
    CHECK(r.num("ms") < 5000);
    CHECK(r.get("text").find("rank 1 failed at step 2") != std::string::npos);
}

/* The product's shape: one job object for the whole job (supervise.cpp). */
TEST(hung_standin_terminated_after_grace) {
    const std::string sx = find_stacks_exe();
    EnvSet e("BRL5T_STACKS", sx.empty() ? "C:\\nonexistent\\brl-stacks.exe" : sx.c_str());
    EnvSet sh("BRL5T_SHARED_JOB", "1");
    const Run r = run_job("lead,follow,hung", "break", "1500,1500,1500", 1000);
    CHECK(r.ok);
    CHECK_EQ(r.num("terminated"), 1);
    CHECK_EQ(r.get("term"), std::string("2,"));
    CHECK_EQ(r.get("codes"), std::string("0,0,3,"));
    CHECK_EQ(r.num("exit"), kExitTerminated);
    CHECK_EQ(r.num("end"), (long long)JobEnd::Lingering);
    CHECK(r.get("post").find("power, voltage and clock settings") != std::string::npos);
    CHECK(r.get("post").find("device_test on stand-in card 2") != std::string::npos);
    CHECK(r.log.find("did not leave within its grace") != std::string::npos);
    if (!sx.empty()) {
        CHECK_EQ(r.num("stacks"), 1);
        CHECK(r.log.find(".rank2.stacks.txt") != std::string::npos);
        CHECK(r.log.find("stacks were not saved") == std::string::npos);
    } else {
        std::fprintf(stderr, "  note: no brl-stacks.exe beside the test; the stacks step reported its absence\n");
        CHECK(r.log.find("stacks were not saved") != std::string::npos);
    }
    std::fprintf(stderr, "  hung stand-in: %s\n", r.get("text").c_str());
}

/* Two ranks past their grace, each in a job object of its own: both stacks first, then both ended. */
TEST(two_hung_standins_each_job_object) {
    const std::string sx = find_stacks_exe();
    EnvSet e("BRL5T_STACKS", sx.empty() ? "C:\\nonexistent\\brl-stacks.exe" : sx.c_str());
    const Run r = run_job("lead,hung,hung", "break", "1500,1500,1500", 1000);
    CHECK(r.ok);
    CHECK_EQ(r.get("term"), std::string("1,2,"));
    CHECK_EQ(r.get("codes"), std::string("0,3,3,"));
    CHECK_EQ(r.num("exit"), kExitTerminated);
    if (!sx.empty()) {
        CHECK_EQ(r.num("stacks"), 2);
        /* Every rank's stacks are taken before any rank is ended. */
        const size_t s2 = r.log.find("rank 2's stacks"), t1 = r.log.find("rank 1 was TERMINATED");
        CHECK(s2 != std::string::npos && t1 != std::string::npos && s2 < t1);
    }
}

TEST(hung_standin_reported_when_last_resort_off) {
    EnvSet e("BRILLIANCE_PPC_LAST_RESORT", "off");
    const Run r = run_job("lead,hung", "break", "1500,1500,1500", 1000);
    CHECK(r.ok);
    CHECK_EQ(r.num("terminated"), 0);
    CHECK_EQ(r.get("linger"), std::string("1,"));
    CHECK_EQ(r.num("end"), (long long)JobEnd::Lingering);
    CHECK(r.log.find("BRILLIANCE_PPC_LAST_RESORT=off") != std::string::npos);
    /* The stand-in left behind holds no card: the test ends it itself (the codes line has its 259). */
    const std::string codes = r.get("codes");
    CHECK(codes.find("259") != std::string::npos);
    /* Its job object closed with the supervisor (not kill-on-close): it is found by the log's pid. */
    const size_t at = r.log.find("rank 1 (pid ");
    CHECK(at != std::string::npos);
    if (at != std::string::npos) {
        const DWORD pid = (DWORD)std::strtoul(r.log.c_str() + at + 12, nullptr, 10);
        HANDLE p = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, pid);
        CHECK(p != nullptr);
        if (p) { TerminateProcess(p, 3); WaitForSingleObject(p, 5000); CloseHandle(p); }
    }
}

TEST(supervisor_fault_ranks_leave) {
    EnvSet grace("BRILLIANCE_PPC_EXIT_GRACE_MS", "1500");
    const std::string sx = find_stacks_exe();
    EnvSet e("BRL5T_STACKS", sx.empty() ? "C:\\nonexistent\\brl-stacks.exe" : sx.c_str());
    const std::string job = fresh_job();
    const std::string pids = tmp_path(job + ".pids"), logp = tmp_path(job + ".log");
    HANDLE go = CreateEventA(nullptr, TRUE, FALSE, ev_name(job, "go").c_str());
    HANDLE sup = start_sup({ "sup", job, "lead,follow,orphan", "die", "40000,20000,30000", pids, tmp_path(job) }, logp);
    CHECK(sup != nullptr);
    if (!sup) return;
    std::vector<HANDLE> ranks;
    for (int t = 0; t < 400 && ranks.empty(); ++t) {
        Sleep(25);
        std::stringstream ss(slurp(pids));
        std::vector<HANDLE> got;
        for (std::string l; std::getline(ss, l);)
            if (!l.empty()) got.push_back(OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE,
                                                      (DWORD)std::strtoul(l.c_str(), nullptr, 10)));
        if (got.size() == 3) ranks = got;
        else for (HANDLE h : got) if (h) CloseHandle(h);
    }
    CHECK_EQ(ranks.size(), (size_t)3);
    const auto t0 = std::chrono::steady_clock::now();
    SetEvent(go);
    CHECK(WaitForSingleObject(sup, 10000) == WAIT_OBJECT_0);
    DWORD sc = 0;
    GetExitCodeProcess(sup, &sc);
    CHECK_EQ(sc, (DWORD)9);
    std::vector<DWORD> codes;
    for (HANDLE h : ranks) {
        CHECK(h != nullptr);
        if (!h) continue;
        CHECK(WaitForSingleObject(h, 15000) == WAIT_OBJECT_0);
        DWORD c = 0;
        GetExitCodeProcess(h, &c);
        codes.push_back(c);
        CloseHandle(h);
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    CHECK_EQ(codes.size(), (size_t)3);
    if (codes.size() == 3) {
        CHECK_EQ(codes[0], (DWORD)2);   /* the leader: the job aborted, the supervisor gone */
        CHECK_EQ(codes[1], (DWORD)2);   /* a follower: its ring wait cancelled */
        CHECK_EQ(codes[2], (DWORD)kExitTerminated);   /* ignored it: ended itself after its bound */
    }
    CHECK(ms < 10000);
    std::fprintf(stderr, "  supervisor fault: every rank gone %lld ms after the supervisor died\n", (long long)ms);
    const std::string log = slurp(logp);
    CHECK(log.find("ends itself") != std::string::npos);
    /* Its stacks first: the base is the rank's log (the supervisor's here, which it inherits). */
    if (!sx.empty()) {
        CHECK(log.find("rank 2's stacks: ") != std::string::npos);
        CHECK(log.find("rank 2's stacks were not saved") == std::string::npos);
        const size_t st = log.find("rank 2's stacks: "), end = log.find("rank 2 ends itself now");
        CHECK(st != std::string::npos && end != std::string::npos && st < end);
    }
    CloseHandle(sup);
    CloseHandle(go);
}

int main(int argc, char** argv) {
    int n = 0;
    wchar_t** a = CommandLineToArgvW(GetCommandLineW(), &n);
    if (a && n >= 2 && std::wcscmp(a[1], L"--brl-ppc5-child") == 0) {
        const int rc = child_main(n, a);
        LocalFree(a);
        std::fflush(stdout);
        std::fflush(stderr);
        return rc;
    }
    if (a) LocalFree(a);
    return ::radtest::run_all(argc, argv);
}

#else

TEST(ppc_lifecycle_windows_only) { SKIP("process-per-card is Windows only"); }

RAD_TEST_MAIN()

#endif
