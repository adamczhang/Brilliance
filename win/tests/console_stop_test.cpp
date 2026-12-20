/* Brilliance (runtime review 2026-12-18, finding 7a): a console event that arrives while a stop
 * is already under way must not end the process.
 *
 * os::on_terminate's handler used to leave every event after the first termination to Windows'
 * default handler, which ends the process on the spot (exit status 0xC000013A). That first
 * termination may also have been os::request_terminate -- a service stop, a process-per-card job's
 * stop -- so even ONE Ctrl-Break after such a stop ended a process in the middle of its drain, with
 * work on a GPU.
 *
 * Each case starts this program again as a child that registers a termination function and then
 * "drains" until the parent lets it go (a file appears). The parent sends Ctrl-Break to the child's
 * process group the way win\tools\stop-server.ps1's sender does, more than once, and the child must
 * live through all of them, call its function once, and leave with its own exit status. No card,
 * no HIP, no model. */
#include "rad_test.h"

#include "os/os.h"

#include <windows.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr const char* kChildFlag = "--brl-console-stop-child";
constexpr int kChildDone = 23;   /* the child's own exit status: neither 0 nor Windows' 0xC000013A */

std::atomic<int> g_calls{0};

void say(const char* line) {
    std::printf("%s\n", line);
    std::fflush(stdout);
}

/* mode "break": the stop is the parent's first Ctrl-Break. mode "asked": the stop is asked from
 * inside, as a service stop or a job's stop asks it, before any console event. */
int child_main(const std::string& mode, const std::string& go) {
    rad::os::on_terminate([](int) { g_calls.fetch_add(1); });
    if (mode == "asked" && !rad::os::request_terminate(SIGTERM)) return 3;
    say("ready");
    for (int i = 0; g_calls.load() == 0; ++i) {
        if (i > 3000) return 4;   /* 30 s with no stop */
        Sleep(10);
    }
    say("draining");
    /* The drain: until the parent, having sent its further events, lets it finish. */
    for (int i = 0; !rad::os::is_file(go); ++i) {
        if (i > 3000) return 5;
        Sleep(10);
    }
    std::printf("done calls=%d\n", g_calls.load());
    std::fflush(stdout);
    return kChildDone;
}

std::string self_path() {
    wchar_t buf[32768];
    const DWORD n = GetModuleFileNameW(nullptr, buf, 32768);
    return rad::os::narrow(std::wstring(buf, n));
}

std::vector<std::string> this_env() {
    std::vector<std::string> env;
    if (wchar_t* block = GetEnvironmentStringsW()) {
        for (const wchar_t* p = block; *p; p += wcslen(p) + 1) {
            const std::string kv = rad::os::narrow(p);
            if (!kv.empty() && kv[0] != '=') env.push_back(kv);
        }
        FreeEnvironmentStringsW(block);
    }
    return env;
}

struct Child {
    rad::os::Captured c;
    std::thread       drain;
    std::mutex        mu;
    std::string       out;

    bool start(const std::string& mode, const std::string& go) {
        if (!c.start({self_path(), kChildFlag, mode, go}, this_env())) return false;
        drain = std::thread([this] {
            char buf[4096];
            for (int64_t n; (n = c.read_some(buf, sizeof buf)) > 0;) {
                std::lock_guard<std::mutex> lk(mu);
                out.append(buf, (size_t)n);
            }
        });
        return true;
    }
    bool says(const std::string& what, int ms) {
        for (int i = 0; i * 20 < ms; ++i) {
            {
                std::lock_guard<std::mutex> lk(mu);
                if (out.find(what) != std::string::npos) return true;
            }
            Sleep(20);
        }
        return false;
    }
    int finish() {
        if (drain.joinable()) drain.join();   /* the child's output ends when it exits */
        c.close_read();
        return c.wait();
    }
    std::string text() {
        std::lock_guard<std::mutex> lk(mu);
        return out;
    }
    ~Child() {
        if (drain.joinable()) drain.join();
    }
};

/* One case: the stop starts (the parent's Ctrl-Break, or the child asking itself), then two more
 * Ctrl-Breaks arrive while it drains. */
void run_case(const std::string& mode, bool first_is_a_break) {
    std::string why;
    if (!rad::os::Captured::can_interrupt(&why)) SKIP("no console to send Ctrl-Break through: %s", why.c_str());
    const std::string go = radtest::tmp_path("console-stop-" + mode + ".go");
    (void)std::remove(go.c_str());
    Child ch;
    REQUIRE(ch.start(mode, go));
    const bool ready = ch.says("ready", 30000);
    CHECK(ready);
    if (ready && first_is_a_break) CHECK(ch.c.interrupt(&why));
    const bool draining = ready && ch.says("draining", 30000);
    CHECK(draining);
    if (draining) {
        /* Events during the drain. Each used to be the default handler's: the process was gone
         * before it could say "done". */
        CHECK(ch.c.interrupt(&why));
        Sleep(300);
        CHECK(ch.c.interrupt(&why));
        Sleep(700);   /* delivered and handled on the child's control thread */
        CHECK(rad::os::process_alive(ch.c.pid()));
    }
    write_file(go, "go\n");
    const int rc = ch.finish();
    const std::string text = ch.text();
    if (rc != kChildDone) std::fprintf(stderr, "child exit 0x%08x, output:\n%s\n", (unsigned)rc, text.c_str());
    CHECK_EQ(rc, kChildDone);                       /* its own status, not 0xC000013A */
    CHECK(has(text, "done calls=1"));               /* the function ran once, however many events */
    CHECK(has(text, "already stopping"));           /* and each later event was answered */
    (void)std::remove(go.c_str());
}

}  // namespace

TEST(a_second_ctrl_break_does_not_end_a_draining_process) { run_case("break", true); }

TEST(a_ctrl_break_after_a_requested_stop_does_not_end_the_process) { run_case("asked", false); }

int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[1]) == kChildFlag) return child_main(argv[2], argv[3]);
    return ::radtest::run_all(argc, argv);
}
