/* pipe_link_test.cpp -- Brilliance (0.4.2): the 2xTP2 pipeline prototype's control and relays on
 * Windows (arch/common/rad_pipe_link.h, core/pipe_tokens.h).
 *
 * The control section's layout and claims; the ABORT word, first wins; a wait woken by its
 * doorbell; every way a wait for the other stage ends -- the ABORT word, the other stage leaving,
 * its process gone (a child of this binary stands in for it), its heartbeat stale, the bound
 * (naming the wait); the token and plan relay through ring wraps in two threads, and a record of
 * the wrong size aborting the pipeline. CPU only: no device, nothing pinned. */
#include "rad_test.h"
#include "pipe_tokens.h"
#include "rad_types.h"

#include <arch/rad_pipe_link.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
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

namespace {

void set_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1); else unsetenv(k);
#endif
}

/* A job of its own for each case: its sections and doorbells are new. */
std::string fresh_job() {
    static std::atomic<int> n{0};
    const std::string j = "t" + std::to_string(pipe::self_pid()) + "-" + std::to_string(n.fetch_add(1));
    set_env("BRILLIANCE_PIPE_JOB", j.c_str());
    return j;
}

double secs_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

#if defined(_WIN32)
std::string self_exe() {
    char p[MAX_PATH * 2];
    const DWORD n = GetModuleFileNameA(nullptr, p, (DWORD)sizeof p);
    return std::string(p, n);
}
/* This binary again, as a stand-in stage: no console window of its own. */
HANDLE spawn(const std::string& args) {
    std::string cmd = "\"" + self_exe() + "\" " + args;
    STARTUPINFOA si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(nullptr, &cmd[0], nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr,
                        &si, &pi))
        return nullptr;
    CloseHandle(pi.hThread);
    return pi.hProcess;
}
#endif

}  // namespace

TEST(the_control_section_is_laid_out_once_and_each_stage_claims_its_record) {
    fresh_job();
    pipe::Link a, b;
    CHECK_EQ(a.open(0, 2, true), RAD_OK);
    CHECK_EQ(b.open(1, 2, true), RAD_OK);
    CHECK_EQ(a.ctl()->magic, pipe::kCtlMagic);
    CHECK_EQ(a.ctl()->stages, 2u);
    CHECK_EQ(a.ctl()->st[0].pid.load(), pipe::self_pid());
    CHECK_EQ(b.ctl()->st[1].pid.load(), pipe::self_pid());
    CHECK_EQ(a.ctl()->st[1].state.load(), (int32_t)pipe::kStateStarting);
    a.set_state(pipe::kStateServing);
    CHECK_EQ(b.ctl()->st[0].state.load(), (int32_t)pipe::kStateServing);   /* one section, two views */
    CHECK(a.ctl() != b.ctl());
}

TEST(a_link_of_another_shape_is_refused) {
    fresh_job();
    pipe::Link a, b;
    CHECK_EQ(a.open(0, 2, true), RAD_OK);
    CHECK_EQ(b.open(0, 3, false), RAD_E_STATE);
    CHECK(std::strstr(b.why(), "another layout") != nullptr);
    pipe::Link c;
    CHECK_EQ(c.open(2, 2, false), RAD_E_INVAL);
}

TEST(the_abort_word_is_the_first_stages) {
    fresh_job();
    pipe::Link a, b;
    CHECK_EQ(a.open(0, 2, true), RAD_OK);
    CHECK_EQ(b.open(1, 2, true), RAD_OK);
    CHECK(b.set_abort(pipe::kAbortStepFailed, "stage %d's step %d failed", 1, 17));
    CHECK(!a.set_abort(pipe::kAbortTimeout, "later"));
    CHECK_EQ(a.abort_value(), pipe::abort_word(1, pipe::kAbortStepFailed));
    const std::string t = a.abort_text();
    CHECK(t.find("stage 1 aborted") != std::string::npos);
    CHECK(t.find("step 17 failed") != std::string::npos);
}

TEST(a_wait_is_woken_by_its_doorbell) {
    fresh_job();
    pipe::Link a, b;
    CHECK_EQ(a.open(0, 2, true), RAD_OK);
    CHECK_EQ(b.open(1, 2, true), RAD_OK);
    pipe::Bell bw, br;   /* two views of one named event */
    CHECK_EQ(pipe::bell_open(pipe::object_name("t-bell"), &bw), RAD_OK);
    CHECK_EQ(pipe::bell_open(pipe::object_name("t-bell"), &br), RAD_OK);
    std::atomic<int> flag{0};
    char why[400] = {0};
    const auto t0 = std::chrono::steady_clock::now();
    std::thread th([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        flag.store(1);
        pipe::bell_ring(bw);
    });
    const int w = a.wait([&] { return flag.load() != 0; }, &br, 1, "the test's flag %llu", 0, why,
                         sizeof why);
    th.join();
    CHECK_EQ(w, RAD_OK);
    CHECK(secs_since(t0) < 3.0);   /* woken by the bell, far inside the bound (a loaded suite: margin) */
    CHECK_EQ(a.abort_value(), 0u);
    pipe::bell_close(&bw);
    pipe::bell_close(&br);
}

TEST(a_wait_ends_on_the_other_stages_abort) {
    fresh_job();
    pipe::Link a, b;
    CHECK_EQ(a.open(0, 2, true), RAD_OK);
    CHECK_EQ(b.open(1, 2, true), RAD_OK);
    char why[400] = {0};
    std::thread th([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        b.set_abort(pipe::kAbortMismatch, "the plans differ");
    });
    const auto t0 = std::chrono::steady_clock::now();
    const int w = a.wait([] { return false; }, nullptr, 1, "never %llu", 0, why, sizeof why);
    th.join();
    CHECK_EQ(w, RAD_E_CANCELLED);
    CHECK(secs_since(t0) < 5.0);
    CHECK(std::strstr(why, "the plans differ") != nullptr);
}

/* The winner claims the word, then writes its text (set_abort); a reader that sees the word first
 * waits for the text (abort_text), so the reason is never lost (12-07: the suite under -j 12 saw the
 * word without its text). Here a reader spins on the word while another thread aborts, many times. */
TEST(the_abort_reason_is_never_read_without_its_text) {
    for (int round = 0; round < 50; ++round) {
        fresh_job();
        pipe::Link a, b;
        CHECK_EQ(a.open(0, 2, true), RAD_OK);
        CHECK_EQ(b.open(1, 2, true), RAD_OK);
        std::string seen;
        std::thread rd([&] {
            while (!a.abort_value()) std::this_thread::yield();
            seen = a.abort_text();
        });
        b.set_abort(pipe::kAbortMismatch, "round %d's reason", round);
        rd.join();
        CHECK(seen.find("'s reason") != std::string::npos);
    }
}

TEST(a_wait_ends_when_the_other_stage_leaves) {
    fresh_job();
    pipe::Link a, b;
    CHECK_EQ(a.open(0, 2, true), RAD_OK);
    CHECK_EQ(b.open(1, 2, true), RAD_OK);
    b.set_state(pipe::kStateLeaving);
    char why[400] = {0};
    const int w = a.wait([] { return false; }, nullptr, 1, "never %llu", 0, why, sizeof why);
    CHECK_EQ(w, RAD_E_CANCELLED);
    CHECK(std::strstr(why, "stage 1 is stopping") != nullptr);
    CHECK_EQ(a.abort_value(), 0u);   /* a stop is not an abort */
}

TEST(a_wait_ends_when_the_other_stage_stops_beating) {
    fresh_job();
    pipe::Link a, b;
    CHECK_EQ(a.open(0, 2, true), RAD_OK);
    CHECK_EQ(b.open(1, 2, true), RAD_OK);
    a.set_hung_ms(300);
    b.ctl()->st[1].beat_ms.store(pipe::now_ms() - 5000);   /* alive (this process), silent 5 s */
    char why[400] = {0};
    const int w = a.wait([] { return false; }, nullptr, 1, "never %llu", 0, why, sizeof why);
    CHECK_EQ(w, RAD_E_STATE);
    CHECK_EQ(a.abort_value(), pipe::abort_word(0, pipe::kAbortPeerHung));
    CHECK(std::strstr(why, "heartbeat") != nullptr);
}

TEST(a_heartbeat_keeps_a_stage_alive) {
    fresh_job();
    pipe::Link a, b;
    CHECK_EQ(a.open(0, 2, true), RAD_OK);
    CHECK_EQ(b.open(1, 2, true), RAD_OK);
    a.set_hung_ms(2000);   /* eight beats' worth: a loaded machine may delay one, not eight */
    pipe::Heartbeat hb;
    hb.start(&b);
    std::atomic<int> flag{0};
    std::thread th([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(3000));   /* past the 2 s staleness */
        flag.store(1);
    });
    char why[400] = {0};
    const int w = a.wait([&] { return flag.load() != 0; }, nullptr, 1, "flag %llu", 0, why, sizeof why);
    th.join();
    hb.stop();
    CHECK_EQ(w, RAD_OK);
    CHECK_EQ(a.abort_value(), 0u);
}

TEST(a_wait_is_bounded_and_names_what_it_waited_for) {
    fresh_job();
    set_env("RADIANCE_PIPE_WAIT_S", "5");
    pipe::Link a, b;
    CHECK_EQ(a.open(0, 2, true), RAD_OK);
    CHECK_EQ(b.open(1, 2, true), RAD_OK);
    pipe::Heartbeat hb;
    hb.start(&b);
    char why[400] = {0};
    const auto t0 = std::chrono::steady_clock::now();
    const int w = a.wait([] { return false; }, nullptr, 1, "record %llu from the last stage", 42, why,
                         sizeof why);
    const double took = secs_since(t0);
    hb.stop();
    set_env("RADIANCE_PIPE_WAIT_S", nullptr);
    CHECK_EQ(w, RAD_E_STATE);
    CHECK(took >= 4.9 && took < 15.0);   /* the bound is 5 s; the upper limit only catches a hang */
    CHECK_EQ(a.abort_value(), pipe::abort_word(0, pipe::kAbortTimeout));
    CHECK(std::strstr(why, "record 42 from the last stage") != nullptr);
}

#if defined(_WIN32)
TEST(a_wait_ends_when_the_other_stages_process_is_gone) {
    const std::string job = fresh_job();
    pipe::Link a;
    CHECK_EQ(a.open(0, 2, true), RAD_OK);
    HANDLE h = spawn("--pipe-child claim " + job + " 1 300");
    CHECK(h != nullptr);
    if (!h) return;
    /* the child claims stage 1, then leaves without a word after 300 ms */
    const uint64_t t0 = pipe::now_ms();
    while (a.ctl()->st[1].pid.load() == 0 && pipe::now_ms() - t0 < 10000)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CHECK(a.ctl()->st[1].pid.load() != 0);
    char why[400] = {0};
    const int w = a.wait([] { return false; }, nullptr, 1, "never %llu", 0, why, sizeof why);
    WaitForSingleObject(h, 10000);
    CloseHandle(h);
    CHECK_EQ(w, RAD_E_STATE);
    CHECK_EQ(a.abort_value(), pipe::abort_word(0, pipe::kAbortPeerDied));
    CHECK(std::strstr(why, "ended") != nullptr);
}

TEST(the_relay_crosses_processes) {
    const std::string job = fresh_job();
    pipe::Link a;
    CHECK_EQ(a.open(0, 2, true), RAD_OK);
    PipeTokens t;
    CHECK_EQ(t.open(&a), RAD_OK);
    const int N = 200;   /* three wraps of the record ring */
    HANDLE h = spawn("--pipe-child give " + job + " 1 " + std::to_string(N));
    CHECK(h != nullptr);
    if (!h) return;
    int bad = 0;
    for (int j = 0; j < N; ++j) {
        PipeTokens::Out e[3];
        const int rc = t.get(3, e);
        if (rc != RAD_OK) { bad = 1000 + j; break; }
        for (int i = 0; i < 3; ++i)
            if (e[i].tok != j * 10 + i || e[i].acc != i) bad = 1;
    }
    DWORD code = 259;
    if (WaitForSingleObject(h, 20000) == WAIT_OBJECT_0) GetExitCodeProcess(h, &code);
    CloseHandle(h);
    CHECK_EQ(bad, 0);
    CHECK_EQ(code, 0u);
}
#endif

TEST(tokens_and_plans_cross_through_ring_wraps) {
    fresh_job();
    pipe::Link a, b;
    CHECK_EQ(a.open(0, 2, true), RAD_OK);
    CHECK_EQ(b.open(1, 2, true), RAD_OK);
    PipeTokens first, last;
    CHECK_EQ(first.open(&a), RAD_OK);
    CHECK_EQ(last.open(&b), RAD_OK);
    const int N = 3 * PipeTokens::kRing + 5, P = 3 * PipeTokens::kPlanRing + 3;
    std::atomic<int> bad{0};
    std::thread giver([&] {
        for (int j = 0; j < N; ++j) {
            PipeTokens::Out e[2];
            std::memset(e, 0, sizeof e);
            e[0].tok = j; e[1].tok = -j; e[1].n_draft = 2; e[1].draft[1] = j + 7;
            if (last.put(2, e) != RAD_OK) { bad.store(1); return; }
        }
        for (int n = 0; n < P; ++n) {
            PipeTokens::Plan p;
            int rc = 1;
            while (rc == 1) rc = last.get_plan((uint64_t)n, &p, std::chrono::microseconds(50000));
            if (rc != RAD_OK || p.step != n * 3) { bad.store(2); return; }
            last.plan_applied((uint64_t)n);
        }
    });
    for (int j = 0; j < N && !bad.load(); ++j) {
        PipeTokens::Out e[2];
        if (first.get(2, e) != RAD_OK) { bad.store(3); break; }
        if (e[0].tok != j || e[1].tok != -j || e[1].draft[1] != j + 7) bad.store(4);
    }
    for (int n = 0; n < P && !bad.load(); ++n) {
        PipeTokens::Plan p;
        std::memset(&p, 0, sizeof p);
        p.step = n * 3;
        if (first.put_plan(p) != RAD_OK) { bad.store(5); break; }
    }
    giver.join();
    CHECK_EQ(bad.load(), 0);
    CHECK_EQ(a.abort_value(), 0u);
}

TEST(a_record_of_another_size_aborts_the_pipeline) {
    fresh_job();
    pipe::Link a, b;
    CHECK_EQ(a.open(0, 2, true), RAD_OK);
    CHECK_EQ(b.open(1, 2, true), RAD_OK);
    PipeTokens first, last;
    CHECK_EQ(first.open(&a), RAD_OK);
    CHECK_EQ(last.open(&b), RAD_OK);
    PipeTokens::Out e[4];
    std::memset(e, 0, sizeof e);
    CHECK_EQ(last.put(4, e), RAD_OK);
    CHECK_EQ(first.get(3, e), RAD_E_STATE);
    CHECK(std::strstr(first.why, "cut the request differently") != nullptr);
    CHECK_EQ(a.abort_value(), pipe::abort_word(0, pipe::kAbortMismatch));
    /* and the other stage's next wait ends on it */
    PipeTokens::Plan p;
    CHECK(last.get_plan(0, &p, std::chrono::microseconds(500000)) < 0);
}

/* Logprobs (the F window of 12-07: every request asking for them failed in stage 0, which computes
 * no head): the first stage's copy of a request asks for none, and nothing else of it changes --
 * the sampling, the stop rules and the prompt, which decide the plan and Engine::pipe_hash, stay. */
TEST(the_first_stage_asks_for_no_logprobs_and_keeps_everything_else) {
    Request r;
    r.prompt = {1, 2, 3, 4};
    r.max_tokens = 64;
    r.sp.temp = 0.0f;
    r.sp.top_p = 0.9f;
    r.sp.top_k = 5;
    r.sp.n_probs = 3;
    r.stop = {"END"};
    r.ignore_eos = true;
    Request c = r;
    pipe_first_stage_prep(c);
    CHECK_EQ(c.sp.n_probs, -1);
    CHECK(c.prompt == r.prompt);
    CHECK_EQ(c.max_tokens, r.max_tokens);
    CHECK_EQ(c.sp.temp, r.sp.temp);
    CHECK_EQ(c.sp.top_p, r.sp.top_p);
    CHECK_EQ(c.sp.top_k, r.sp.top_k);
    CHECK(c.stop == r.stop);
    CHECK_EQ(c.ignore_eos, r.ignore_eos);
    Request none;
    none.sp.n_probs = -1;
    pipe_first_stage_prep(none);
    CHECK_EQ(none.sp.n_probs, -1);
}

/* ------------------------------------------------------------------ the stand-in stage */
#if defined(_WIN32)
static int child_main(int argc, char** argv) {
    const std::string role = argc > 2 ? argv[2] : "";
    if (argc < 5) return 10;
    set_env("BRILLIANCE_PIPE_JOB", argv[3]);
    const int stage = std::atoi(argv[4]);
    pipe::Link l;
    if (l.open(stage, 2, true) < 0) return 11;
    if (role == "claim") {   /* claim the stage, then vanish without a word */
        Sleep((DWORD)(argc > 5 ? std::atoi(argv[5]) : 300));
        TerminateProcess(GetCurrentProcess(), 0);
    }
    if (role == "give") {    /* the last stage's records, through ring wraps */
        pipe::Heartbeat hb;
        hb.start(&l);
        PipeTokens t;
        if (t.open(&l) != RAD_OK) return 12;
        const int n = argc > 5 ? std::atoi(argv[5]) : 10;
        for (int j = 0; j < n; ++j) {
            PipeTokens::Out e[3];
            std::memset(e, 0, sizeof e);
            for (int i = 0; i < 3; ++i) { e[i].tok = j * 10 + i; e[i].acc = i; }
            if (t.put(3, e) != RAD_OK) return 13;
        }
        /* wait until the reader took the last one before the section goes */
        const uint64_t t0 = pipe::now_ms();
        while (__atomic_load_n(&t.h()->taken, __ATOMIC_ACQUIRE) < (uint64_t)n && pipe::now_ms() - t0 < 10000)
            Sleep(1);
        hb.stop();
        return 0;
    }
    return 14;
}
#endif

int main(int argc, char** argv) {
#if defined(_WIN32)
    if (argc > 1 && !std::strcmp(argv[1], "--pipe-child")) return child_main(argc, argv);
#endif
    return ::radtest::run_all(argc, argv);
}
