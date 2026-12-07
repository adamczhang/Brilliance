/* ppc_supervise_test.cpp -- PPC-1's supervisor (core/ppc/supervise.h), stage ppc4-procs.
 *
 * The pure pieces (argument quoting, the children's command line, the probe's line, mapping cards
 * back through HIP_VISIBLE_DEVICES, the advisor's verdict and report), then the supervisor's watch
 * over stand-in rank processes: this binary started again as a rank that opens the job's control
 * section and behaves as told (the first Brilliance's ppc_lifecycle_test pattern). Covered: a clean
 * stop (the leader drains and sends STOP; every rank leaves 0), a follower that fails (the job's
 * abort, every rank leaves), a leader that fails, and a rank that does not leave within its grace,
 * which is REPORTED and left running, never ended. CPU only; no device. */
#include "rad_test.h"
#include "ppc/ctl.h"
#include "ppc/supervise.h"
#include "ppc/life.h"
#include "rad_types.h"
#include "rad_core.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using namespace rad;
using namespace rad::ppc;

/* ppc6: the abort grace sits between libr4d's W1 bounded wait (30 s) and a rank's own exit bound
 * (45 s by default), so a W1 timeout is not "ranks did not leave" and the supervisor acts first. */
TEST(abort_grace_lies_between_the_w1_bound_and_the_rank_bound) {
    const Policy p;
    CHECK(p.abort_grace_ms > 30000u);
    CHECK(p.abort_grace_ms < exit_grace_ms_from_env());
    CHECK(p.stop_grace_ms >= p.abort_grace_ms);
}

TEST(arguments_are_quoted_for_create_process) {
    CHECK_EQ(quote_arg("plain"), std::string("plain"));
    CHECK_EQ(quote_arg("with space"), std::string("\"with space\""));
    CHECK_EQ(quote_arg("D:\\Serve\\Brilliance 2\\x.yaml"), std::string("\"D:\\Serve\\Brilliance 2\\x.yaml\""));
    CHECK_EQ(quote_arg("a\"b"), std::string("\"a\\\"b\""));
    CHECK_EQ(quote_arg("ends\\ "), std::string("\"ends\\ \""));
    CHECK_EQ(quote_arg(""), std::string("\"\""));
}

TEST(a_childs_command_line_is_the_supervisors_plus_its_rank) {
    char a0[] = "radiance.exe", a1[] = "--config", a2[] = "D:\\p f\\x.yaml", a3[] = "--ppc-rank", a4[] = "9";
    char* argv[] = { a0, a1, a2, a3, a4 };
    CHECK_EQ(child_cmdline("C:\\b\\radiance.exe", 5, argv, 2),
             std::string("C:\\b\\radiance.exe --config \"D:\\p f\\x.yaml\" --ppc-rank 2"));
    CHECK_EQ(rank_log_path("D:\\logs\\srv", 3), std::string("D:\\logs\\srv.rank3.log"));
}

/* ppcdraft-041: the model's own drafter is admitted (num-speculative-tokens); prompt lookup alone
 * and draft coupling are still refused, each naming its setting. */
TEST(the_supervisor_admits_a_drafter_and_refuses_coupling_and_prompt_lookup_alone) {
    Config base;
    base.tp = 4;
    const size_t n0 = config_refusals(base).size();
    auto has = [](const std::vector<std::string>& v, const char* w) {
        for (const std::string& s : v)
            if (s.find(w) != std::string::npos) return true;
        return false;
    };
    Config d = base;
    d.n_spec = 7;
    const std::vector<std::string> rd = config_refusals(d);
    CHECK_EQ(rd.size(), n0);
    CHECK(!has(rd, "drafter"));
    Config g = d;
    g.spec_ngram = 3;
    const std::vector<std::string> rg = config_refusals(g);
    CHECK_EQ(rg.size(), n0 + 1);
    CHECK(has(rg, "--spec-ngram"));
    Config c = d;
    c.draft_coupling = true;
    const std::vector<std::string> rc = config_refusals(c);
    CHECK_EQ(rc.size(), n0 + 1);
    CHECK(has(rc, "--draft-coupling"));
    Config t = d;
    t.draft_verify_traversal = true;
    CHECK(has(config_refusals(t), "--draft-coupling"));
}

TEST(the_probe_line_is_read) {
    Probe p;
    REQUIRE_OK(parse_probe("noise\nppc-probe total=5 cards=1,2,3,4 buses=6,3,9,32\n", &p));
    CHECK_EQ(p.total, 5);
    CHECK(p.cards == std::vector<int>({ 1, 2, 3, 4 }));
    CHECK(p.buses == std::vector<int>({ 6, 3, 9, 32 }));
    REQUIRE_OK(parse_probe("ppc-probe total=2 cards=0,1\n", &p));
    CHECK(p.buses.empty());
    CHECK_EQ(parse_probe("ppc-probe total=2 cards=-\n", &p), (int)RAD_E_DEVICE);
    CHECK_EQ(parse_probe("nothing here", &p), (int)RAD_E_DEVICE);
    CHECK_EQ(parse_probe("ppc-probe total=2 cards=0,x\n", &p), (int)RAD_E_DEVICE);
    /* A bus list of another length is dropped, not misapplied. */
    REQUIRE_OK(parse_probe("ppc-probe total=3 cards=1,2 buses=3\n", &p));
    CHECK(p.buses.empty());
}

TEST(cards_map_back_through_hip_visible_devices) {
    std::string why;
    CHECK(physical_cards({ 0, 1 }, 5, "2,4", &why) == std::vector<int>({ 2, 4 }));
    CHECK(physical_cards({ 1, 3 }, 5, nullptr, &why) == std::vector<int>({ 1, 3 }));
    CHECK(physical_cards({ 2 }, 5, "2,4", &why).empty());
    CHECK(has(why, "not in HIP_VISIBLE_DEVICES"));
    CHECK(physical_cards({ 0 }, 5, "a,b", &why).empty());
}

TEST(the_advisor_recommends_by_card_count) {
    const int64_t G = kGiB;
    MachineInfo m;
    m.ram_total = 125 * G;
    m.ram_avail = 110 * G;
    for (int k = 0; k < 4; ++k) {
        CardInfo c;
        c.name = "R9700";
        c.vram = 32 * G;
        c.shared = 99 * G + G * 7 / 10;   /* the test machine's 99.7 GiB */
        c.bus = k == 0 ? 3 : k == 1 ? 6 : k == 2 ? 9 : 32;
        m.cards.push_back(c);
    }
    CardInfo ig;
    ig.name = "iGPU";
    ig.vram = G / 2;
    ig.integrated = true;
    ig.shared = 50 * G;
    m.cards.push_back(ig);
    const Advice a = advise(m, kDefaultFloor, 100 * G);
    CHECK_EQ(a.n, 4);
    CHECK_EQ(a.budget, 99 * G + G * 7 / 10);
    REQUIRE_EQ(a.one_process_cap.size(), (size_t)4);
    CHECK_EQ(a.one_process_cap[0], one_process_cap(a.budget, 1));
    CHECK_EQ(a.one_process_cap[3], one_process_cap(a.budget, 4));
    CHECK_EQ(a.ppc_room, 125 * G - kWindowsReserve - kDefaultFloor);
    CHECK(has(a.verdict, "4 cards: one process if the profile pins up to 22.92 GiB, else process-per-card (up to 100.00 GiB"));
    CHECK(has(a.verdict, "2 cards:"));
    const std::string t = machine_report_text(m, a);
    CHECK(has(t, "R9700, bus 32"));
    CHECK(has(t, "(integrated)"));
    CHECK(has(t, "4 cards 22.92 GiB"));
    CHECK(has(t, "recommendation:"));
    const std::string j = machine_report_json(m, a);
    CHECK(has(j, "\"one_process_cap\":["));
    CHECK(has(j, "\"integrated\":true"));

    MachineInfo one = m;
    one.cards.resize(1);
    CHECK(has(advise(one, kDefaultFloor, -1).verdict, "one card: one process"));
    MachineInfo none;
    none.ram_total = 64 * G;
    CHECK(has(advise(none, kDefaultFloor, -1).verdict, "no discrete card"));
}

#if defined(_WIN32)

namespace {

std::string self_exe() {
    char p[MAX_PATH * 2];
    const DWORD n = GetModuleFileNameA(nullptr, p, (DWORD)sizeof p);
    return std::string(p, n);
}

/* Start the stand-in ranks of `job`; `how[r]` is rank r's behaviour. */
std::vector<void*> start_ranks(const std::string& job, const std::vector<std::string>& how) {
    std::vector<void*> procs;
    for (size_t r = 0; r < how.size(); ++r) {
        std::string cmd = "\"" + self_exe() + "\" --ppc-rank-standin " + job + " " + std::to_string(r) + " " +
                          std::to_string(how.size()) + " " + how[r];
        STARTUPINFOA si{};
        si.cb = sizeof si;
        PROCESS_INFORMATION pi{};
        if (!CreateProcessA(nullptr, &cmd[0], nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) break;
        CloseHandle(pi.hThread);
        procs.push_back(pi.hProcess);
    }
    return procs;
}

std::string fresh_job() {
    static int n = 0;
    return "s" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(n++);
}

Policy quick() {
    Policy p;
    p.stop_grace_ms = 3000;
    p.abort_grace_ms = 3000;
    p.tick_ms = 50;
    return p;
}

/* A stand-in rank. leader: after `serve` ms (or the job's abort) it writes a STOP frame to every
 * follower, as the leader does once its loop has ended, and exits 0. follow: reads its ring until a
 * STOP frame (exit 0) or the abort (exit 0: it left on the abort, as a rank does). fail: exits 5 at
 * once. lead-fail: exits 7 after 100 ms. stuck: ignores everything for 6 s, then exits 0.
 * plan:<ms>: a --plan-only rank: exits 0 after `ms` with no STOP frame, as a rank does once its plan
 * is admitted (the followers usually leave before the leader). */
int standin(const std::string& job, int rank, int world, const std::string& how) {
    Ctl c;
    if (c.open(job, rank, world) < 0) return 20;
    c.set_state(kRankServing);
    if (how == "fail") return 5;
    if (how == "lead-fail") { Sleep(100); return 7; }
    if (how == "stuck") { Sleep(6000); return 0; }
    if (how.rfind("plan:", 0) == 0) { Sleep((DWORD)std::atoi(how.c_str() + 5)); return 0; }
    if (how.rfind("leader", 0) == 0) {
        const int serve = how.size() > 7 ? std::atoi(how.c_str() + 7) : 200;
        const auto t0 = std::chrono::steady_clock::now();
        while (!c.aborted() && std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(serve)) Sleep(10);
        if (c.aborted()) return 0;
        c.set_stop();
        const char stop[] = "STOP";
        for (int f = 1; f < world; ++f)
            if (c.ring_write(f, kFrameRaw, stop, 4, 2000) < 0) return 21;
        return 0;
    }
    if (how == "follow") {
        for (;;) {
            const uint8_t* p;
            uint16_t ty;
            int64_t n;
            const int st = c.ring_next(&p, &ty, &n, 20000);
            if (st == RAD_E_CANCELLED) return 0;
            if (st < 0) return 22;
            const bool is_stop = n == 4 && !std::memcmp(p, "STOP", 4);
            c.ring_done();
            if (is_stop) return 0;
        }
    }
    return 30;
}

}  /* namespace */

TEST(a_clean_stop_ends_every_rank) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 4, 128 << 10, 1));
    const auto procs = start_ranks(job, { "leader:300", "follow", "follow", "follow" });
    REQUIRE_EQ(procs.size(), (size_t)4);
    const JobResult r = watch_job(procs, &sup, quick());
    CHECK(r.end == JobEnd::Clean);
    CHECK_EQ(r.exit_code, 0);
    CHECK(r.lingering.empty());
    for (uint32_t c : r.codes) CHECK_EQ(c, 0u);
    CHECK(!sup.aborted());
    CHECK(sup.stopped());
    /* Any rank may be reaped first: the followers leave as soon as they read STOP. */
    CHECK(r.first >= 0 && r.first < 4);
    for (void* h : procs) CloseHandle((HANDLE)h);
}

TEST(a_failing_follower_aborts_the_job_and_every_rank_leaves) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 3, 128 << 10, 2));
    const auto procs = start_ranks(job, { "leader:20000", "fail", "follow" });
    REQUIRE_EQ(procs.size(), (size_t)3);
    const auto t0 = std::chrono::steady_clock::now();
    const JobResult r = watch_job(procs, &sup, quick());
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10));
    CHECK(r.end == JobEnd::RankFailed);
    CHECK_EQ(r.exit_code, 1);
    CHECK(r.lingering.empty());
    CHECK_EQ(r.first, 1);
    CHECK_EQ(r.codes[1], 5u);
    uint64_t w = 0;
    CHECK(sup.aborted(&w));
    CHECK_EQ((uint32_t)(w >> 32), (uint32_t)2);   /* rank 1 */
    CHECK_EQ((uint32_t)(w & 0xffffffffu), (uint32_t)kAbortRankError);
    CHECK_EQ(sup.header()->rank[1].exit_code.load(), 5);
    CHECK(has(job_result_text(r), "rank 1 left first (exit 5)"));
    for (void* h : procs) CloseHandle((HANDLE)h);
}

TEST(a_failing_leader_ends_the_job_with_its_code) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 128 << 10, 3));
    const auto procs = start_ranks(job, { "lead-fail", "follow" });
    REQUIRE_EQ(procs.size(), (size_t)2);
    const JobResult r = watch_job(procs, &sup, quick());
    CHECK(r.end == JobEnd::LeaderFailed);
    CHECK_EQ(r.exit_code, 7);
    CHECK(r.lingering.empty());
    CHECK_EQ(r.codes[1], 0u);   /* the follower left on the abort */
    for (void* h : procs) CloseHandle((HANDLE)h);
}

TEST(a_rank_that_does_not_leave_is_reported_and_never_ended) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 128 << 10, 4));
    const auto procs = start_ranks(job, { "leader:100", "stuck" });
    REQUIRE_EQ(procs.size(), (size_t)2);
    Policy p = quick();
    p.stop_grace_ms = 500;
    const JobResult r = watch_job(procs, &sup, p);
    CHECK(r.end == JobEnd::Lingering);
    CHECK_EQ(r.exit_code, 3);
    REQUIRE_EQ(r.lingering.size(), (size_t)1);
    CHECK_EQ(r.lingering[0], 1);
    CHECK(has(job_result_text(r), "STILL RUNNING: rank 1"));
    CHECK(has(job_result_text(r), "the operator decides"));   /* ppc5: the last resort is after_watch's, not watch_job's */
    /* Still alive: nothing ended it. It leaves by itself. */
    CHECK_EQ(WaitForSingleObject((HANDLE)procs[1], 0), (DWORD)WAIT_TIMEOUT);
    CHECK_EQ(WaitForSingleObject((HANDLE)procs[1], 15000), (DWORD)WAIT_OBJECT_0);
    DWORD code = 1;
    GetExitCodeProcess((HANDLE)procs[1], &code);
    CHECK_EQ(code, (DWORD)0);
    for (void* h : procs) CloseHandle((HANDLE)h);
}

/* ppc7: a --plan-only job, whose followers leave (exit 0) before the leader, ends clean with a
 * plan-only line and exit 0. It ended "a follower failed (rank 1: a rank's error)", exit 1, with every
 * rank's code 0 (ppc6's session, 2026-11-30). */
TEST(a_plan_only_job_ends_clean_when_followers_leave_first) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 4, 128 << 10, 5));
    const auto procs = start_ranks(job, { "plan:800", "plan:50", "plan:50", "plan:50" });
    REQUIRE_EQ(procs.size(), (size_t)4);
    Policy p = quick();
    p.plan_only = true;
    const JobResult r = watch_job(procs, &sup, p);
    CHECK(r.end == JobEnd::Clean);
    CHECK(r.plan_only);
    CHECK_EQ(r.exit_code, 0);
    CHECK(r.lingering.empty());
    for (uint32_t c : r.codes) CHECK_EQ(c, 0u);
    CHECK(!sup.aborted());
    CHECK(r.first > 0);   /* a follower left first */
    CHECK(has(job_result_text(r), "plan-only: every rank planned and stopped before loading"));
    CHECK(has(job_result_text(r), "exit codes [0 0 0 0]"));
    for (void* h : procs) CloseHandle((HANDLE)h);
}

/* The same early exit outside --plan-only is still a follower that left its serving leader. */
TEST(a_follower_leaving_a_serving_leader_still_fails_the_job) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 128 << 10, 6));
    const auto procs = start_ranks(job, { "leader:20000", "plan:50" });
    REQUIRE_EQ(procs.size(), (size_t)2);
    const JobResult r = watch_job(procs, &sup, quick());
    CHECK(r.end == JobEnd::RankFailed);
    CHECK(!r.plan_only);
    CHECK_EQ(r.exit_code, 1);
    CHECK(sup.aborted());
    CHECK(!has(job_result_text(r), "plan-only"));
    for (void* h : procs) CloseHandle((HANDLE)h);
}

/* A plan-only follower whose plan was refused (exit 1) still fails the job. */
TEST(a_plan_only_follower_that_fails_still_fails_the_job) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 128 << 10, 7));
    const auto procs = start_ranks(job, { "leader:20000", "fail" });
    REQUIRE_EQ(procs.size(), (size_t)2);
    Policy p = quick();
    p.plan_only = true;
    const JobResult r = watch_job(procs, &sup, p);
    CHECK(r.end == JobEnd::RankFailed);
    CHECK(!r.plan_only);
    CHECK_EQ(r.exit_code, 1);
    for (void* h : procs) CloseHandle((HANDLE)h);
}

int main(int argc, char** argv) {
    if (argc >= 6 && !std::strcmp(argv[1], "--ppc-rank-standin"))
        return standin(argv[2], std::atoi(argv[3]), std::atoi(argv[4]), argv[5]);
    return ::radtest::run_all(argc, argv);
}

#else

RAD_TEST_MAIN()

#endif
