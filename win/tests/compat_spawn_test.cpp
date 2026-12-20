/* Brilliance (runtime review 2026-12-18, finding 10b): the POSIX layer's posix_spawn, posix_spawnp
 * and waitpid (win/compat/src/compat_spawn.cpp).
 *
 *   - a dup2 action naming a descriptor that is not open is EBADF. The CRT's own _get_osfhandle
 *     ended the process on one (0xC0000417);
 *   - a child gets its three standard handles and no other handle of this process, with file
 *     actions and without them. It used to get every inheritable one, the CRT's descriptors among
 *     them;
 *   - two waitpid calls on one child: one gets the child, the other ECHILD. Both used to wait on,
 *     and then close, the same handle;
 *   - posix_spawnp starts `file`, found on the search path; it used to start argv[0].
 *
 * Each case starts this program again as a child. No card, no HIP, no model. */
#include "rad_test.h"

#include "os/os.h"

#include <spawn.h>
#include <sys/wait.h>

#include <windows.h>
#include <shellapi.h>

#include <fcntl.h>
#include <io.h>

#include <cerrno>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr const char* kChildFlag = "--brl-compat-spawn-child";
constexpr int kAbsent = 40;    /* the child did not find the stray file among its handles */
constexpr int kPresent = 41;   /* it did */

std::wstring final_path(HANDLE h) {
    wchar_t buf[1024];
    const DWORD n = GetFinalPathNameByHandleW(h, buf, 1024, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    return n && n < 1024 ? std::wstring(buf, n) : std::wstring();
}

/* Does any handle of this process name the file `want` (its final path)? */
bool holds_file(const std::wstring& want) {
    for (uintptr_t v = 4; v < 0x4000; v += 4) {
        HANDLE h = reinterpret_cast<HANDLE>(v);
        DWORD fl = 0;
        if (!GetHandleInformation(h, &fl) || GetFileType(h) != FILE_TYPE_DISK) continue;
        if (_wcsicmp(final_path(h).c_str(), want.c_str()) == 0) return true;
    }
    return false;
}

void put(DWORD which, const char* text) {
    DWORD wrote = 0;
    HANDLE h = GetStdHandle(which);
    if (h && h != INVALID_HANDLE_VALUE) WriteFile(h, text, static_cast<DWORD>(std::strlen(text)), &wrote, nullptr);
}

/* "stray <final path>": look for the file. "exit <code> <ms>": wait, then leave with the code. */
int child_main(const std::vector<std::wstring>& a) {
    if (a.size() == 4 && a[2] == L"stray") {
        put(STD_OUTPUT_HANDLE, "out from the child\n");
        put(STD_ERROR_HANDLE, "err from the child\n");
        return holds_file(a[3]) ? kPresent : kAbsent;
    }
    if (a.size() == 5 && a[2] == L"exit") {
        Sleep(static_cast<DWORD>(_wtoi(a[4].c_str())));
        return _wtoi(a[3].c_str());
    }
    return 3;
}

std::string self_exe() {
    wchar_t buf[1024];
    const DWORD n = GetModuleFileNameW(nullptr, buf, 1024);
    return rad::os::narrow(std::wstring(buf, n));
}

/* posix_spawn (or posix_spawnp when `file` is given) of this program as a child. */
int spawn_child(pid_t* pid, std::vector<std::string> args, posix_spawn_file_actions_t* fa = nullptr,
                const char* file = nullptr, const char* argv0 = nullptr) {
    const std::string exe = self_exe();
    std::string name = argv0 ? argv0 : exe;
    std::string flag = kChildFlag;
    std::vector<char*> argv{name.data(), flag.data()};
    for (std::string& s : args) argv.push_back(s.data());
    argv.push_back(nullptr);
    return file ? posix_spawnp(pid, file, fa, nullptr, argv.data(), nullptr)
                : posix_spawn(pid, exe.c_str(), fa, nullptr, argv.data(), nullptr);
}

/* A file open through the CRT, the way most of the tree opens one: its handle is inheritable. */
struct Stray {
    std::string path;
    int fd = -1;
    std::wstring name;
    explicit Stray(const char* leaf) : path(radtest::tmp_path(leaf)) {
        fd = _open(path.c_str(), _O_CREAT | _O_TRUNC | _O_WRONLY | _O_BINARY, 0600);
        if (fd >= 0) name = final_path(reinterpret_cast<HANDLE>(_get_osfhandle(fd)));
    }
    ~Stray() {
        if (fd >= 0) _close(fd);
        (void)std::remove(path.c_str());
    }
    bool ok() const {
        DWORD fl = 0;
        return fd >= 0 && !name.empty() && GetHandleInformation(reinterpret_cast<HANDLE>(_get_osfhandle(fd)), &fl) &&
               (fl & HANDLE_FLAG_INHERIT);
    }
};

struct Waited {
    pid_t got = 0;
    int status = -1;
    int err = 0;
};

Waited wait_for(pid_t pid) {
    Waited w;
    errno = 0;
    w.got = waitpid(pid, &w.status, 0);
    w.err = errno;
    return w;
}

/* Two waiters on one child, the first asking for that child or (`any`) for any child: exactly one of
 * them gets the child and its status, the other ECHILD. */
void two_waiters(int code, bool any) {
    pid_t pid = 0;
    REQUIRE(spawn_child(&pid, {"exit", std::to_string(code), "500"}) == 0);
    Waited a, b;
    std::thread ta([&] { a = wait_for(any ? -1 : pid); });
    std::thread tb([&] { b = wait_for(pid); });
    ta.join();
    tb.join();
    const Waited& won = a.got == pid ? a : b;
    const Waited& lost = a.got == pid ? b : a;
    CHECK_EQ(won.got, pid);
    CHECK_EQ(WEXITSTATUS(won.status), code);
    CHECK_EQ(lost.got, (pid_t)-1);
    CHECK_EQ(lost.err, ECHILD);
    /* And it is gone for a later caller too. */
    const Waited again = wait_for(pid);
    CHECK_EQ(again.got, (pid_t)-1);
    CHECK_EQ(again.err, ECHILD);
}

}  // namespace

TEST(a_dup2_of_a_descriptor_that_is_not_open_is_ebadf) {
    for (int fd : {1999, 1 << 20}) {
        posix_spawn_file_actions_t fa;
        REQUIRE(posix_spawn_file_actions_init(&fa) == 0);
        REQUIRE(posix_spawn_file_actions_adddup2(&fa, fd, 1) == 0);
        pid_t pid = 0;
        CHECK_EQ(spawn_child(&pid, {"exit", "0", "0"}, &fa), EBADF);
        posix_spawn_file_actions_destroy(&fa);
    }
    /* One that was open and is closed. */
    const std::string path = radtest::tmp_path("compat-spawn-closed.out");
    const int fd = _open(path.c_str(), _O_CREAT | _O_TRUNC | _O_WRONLY | _O_BINARY, 0600);
    REQUIRE(fd >= 0);
    _close(fd);
    posix_spawn_file_actions_t fa;
    REQUIRE(posix_spawn_file_actions_init(&fa) == 0);
    REQUIRE(posix_spawn_file_actions_adddup2(&fa, fd, 2) == 0);
    pid_t pid = 0;
    CHECK_EQ(spawn_child(&pid, {"exit", "0", "0"}, &fa), EBADF);
    posix_spawn_file_actions_destroy(&fa);
    (void)std::remove(path.c_str());
}

TEST(a_child_started_with_every_handle_holds_the_stray_file) {
    /* The control: started the old way the child does hold it, so the cases below can see a leak. */
    Stray stray("compat-spawn-old.stray");
    REQUIRE(stray.ok());
    std::wstring line = L"\"" + rad::os::widen(self_exe()) + L"\" " + rad::os::widen(kChildFlag) + L" stray \"" +
                        stray.name + L"\"";
    STARTUPINFOW si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    REQUIRE(CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi) != 0);
    DWORD code = 0xdead;
    if (WaitForSingleObject(pi.hProcess, 60000) == WAIT_OBJECT_0) GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    CHECK_EQ((int)code, kPresent);
}

TEST(a_child_spawned_without_file_actions_gets_no_stray_file) {
    Stray stray("compat-spawn-plain.stray");
    REQUIRE(stray.ok());
    pid_t pid = 0;
    REQUIRE(spawn_child(&pid, {"stray", rad::os::narrow(stray.name)}) == 0);
    const Waited w = wait_for(pid);
    CHECK_EQ(w.got, pid);
    CHECK_EQ(WEXITSTATUS(w.status), kAbsent);
}

TEST(a_child_spawned_with_dup2_actions_gets_them_and_no_stray_file) {
    Stray stray("compat-spawn-dup2.stray");
    REQUIRE(stray.ok());
    const std::string out = radtest::tmp_path("compat-spawn-dup2.out");
    const int fd = _open(out.c_str(), _O_CREAT | _O_TRUNC | _O_WRONLY | _O_BINARY | _O_NOINHERIT, 0600);
    REQUIRE(fd >= 0);
    posix_spawn_file_actions_t fa;
    REQUIRE(posix_spawn_file_actions_init(&fa) == 0);
    REQUIRE(posix_spawn_file_actions_adddup2(&fa, fd, 1) == 0);
    REQUIRE(posix_spawn_file_actions_adddup2(&fa, fd, 2) == 0);
    pid_t pid = 0;
    const int rc = spawn_child(&pid, {"stray", rad::os::narrow(stray.name)}, &fa);
    posix_spawn_file_actions_destroy(&fa);
    REQUIRE(rc == 0);
    const Waited w = wait_for(pid);
    _close(fd);
    CHECK_EQ(w.got, pid);
    CHECK_EQ(WEXITSTATUS(w.status), kAbsent);
    const std::string text = read_file(out);
    CHECK(has(text, "out from the child"));
    CHECK(has(text, "err from the child"));
    (void)std::remove(out.c_str());
}

TEST(waitpid_reports_a_child_once) {
    pid_t never = 0x7ffffff0;
    Waited w = wait_for(never);
    CHECK_EQ(w.got, (pid_t)-1);
    CHECK_EQ(w.err, ECHILD);

    pid_t pid = 0;
    REQUIRE(spawn_child(&pid, {"exit", "5", "400"}) == 0);
    int status = -1;
    CHECK_EQ(waitpid(pid, &status, WNOHANG), (pid_t)0);   /* still running */
    w = wait_for(pid);
    CHECK_EQ(w.got, pid);
    CHECK_EQ(WEXITSTATUS(w.status), 5);
    w = wait_for(pid);
    CHECK_EQ(w.got, (pid_t)-1);
    CHECK_EQ(w.err, ECHILD);
    errno = 0;
    CHECK_EQ(waitpid(-1, &status, 0), (pid_t)-1);         /* no child is left */
    CHECK_EQ(errno, ECHILD);
}

TEST(two_waits_on_one_child_one_gets_it_and_the_other_echild) {
    for (int i = 0; i < 4; ++i) two_waiters(7 + i, false);
}

TEST(a_wait_for_any_child_and_a_wait_for_that_child_share_it_safely) {
    for (int i = 0; i < 4; ++i) two_waiters(11 + i, true);
}

TEST(posix_spawnp_starts_the_file_it_is_given) {
    const std::string exe = self_exe();
    const size_t cut = exe.find_last_of("\\/");
    REQUIRE(cut != std::string::npos);
    std::string leaf = exe.substr(cut + 1);              /* found in this program's directory */
    std::string stem = leaf.substr(0, leaf.rfind('.'));  /* and .exe is added to a bare name */
    for (const std::string& file : {leaf, stem, exe}) {
        pid_t pid = 0;
        /* argv[0] names nothing that exists: it is not what gets started. */
        REQUIRE(spawn_child(&pid, {"exit", "9", "0"}, nullptr, file.c_str(), "brl-no-such-program-argv0") == 0);
        const Waited w = wait_for(pid);
        CHECK_EQ(w.got, pid);
        CHECK_EQ(WEXITSTATUS(w.status), 9);
    }
    pid_t pid = 0;
    CHECK_EQ(spawn_child(&pid, {"exit", "9", "0"}, nullptr, "brl-no-such-program-file", self_exe().c_str()), ENOENT);
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == kChildFlag) {
        int n = 0;
        wchar_t** wide = CommandLineToArgvW(GetCommandLineW(), &n);
        std::vector<std::wstring> a;
        for (int i = 0; wide && i < n; ++i) a.emplace_back(wide[i]);
        return child_main(a);
    }
    return ::radtest::run_all(argc, argv);
}
