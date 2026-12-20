/* Brilliance (runtime review 2026-12-18, finding 10a): a child process inherits its three standard
 * handles and nothing else (win/os/child_handles.h).
 *
 * The process-per-card supervisor started every rank with bInheritHandles = TRUE and no handle
 * list, so each rank also held whatever inheritable handle the supervisor had open at that instant
 * -- every earlier follower's log among them -- for as long as it ran.
 *
 * Each case holds an INHERITABLE handle to a file the child has no business with, starts this
 * program again as a child, and the child looks through its own handle table for that file. The
 * first case starts the child the old way and must find the file there: it is what shows the other
 * cases can see a leak. No card, no HIP, no model. */
#include "rad_test.h"

#include "os/child_handles.h"
#include "os/os.h"

#include <windows.h>

#include <string>
#include <vector>

namespace {

constexpr const wchar_t* kChildFlag = L"--brl-child-handles-child";
constexpr const wchar_t* kRelayFlag = L"--brl-child-handles-relay";
constexpr int kAbsent = 40;      /* the child did not find the stray file among its handles */
constexpr int kPresent = 41;     /* it did */
constexpr int kNoConsole = 42;   /* a console child whose standard output is not a console */
constexpr int kRelayBlind = 43;  /* the relay itself has no console to pass on */

std::wstring final_path(HANDLE h) {
    wchar_t buf[1024];
    const DWORD n = GetFinalPathNameByHandleW(h, buf, 1024, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    return n && n < 1024 ? std::wstring(buf, n) : std::wstring();
}

/* Does any handle of this process name the file `want` (its final path)? Handle values are
 * multiples of four; a fresh child's table is small, and the scan goes well past it. */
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

int child_main(const std::wstring& stray, bool console) {
    put(STD_OUTPUT_HANDLE, "out from the child\n");
    put(STD_ERROR_HANDLE, "err from the child\n");
    if (console) {
        DWORD mode = 0;
        if (!GetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), &mode)) return kNoConsole;
    }
    return holds_file(stray) ? kPresent : kAbsent;
}

std::wstring self_exe() {
    wchar_t buf[1024];
    const DWORD n = GetModuleFileNameW(nullptr, buf, 1024);
    return std::wstring(buf, n);
}

std::wstring child_line(const wchar_t* flag, const std::wstring& stray, const wchar_t* more = nullptr) {
    std::wstring line = L"\"" + self_exe() + L"\" " + flag + L" \"" + stray + L"\"";
    if (more) line += std::wstring(L" ") + more;
    return line;
}

int wait_exit(PROCESS_INFORMATION& pi) {
    DWORD code = 0xdead;
    if (WaitForSingleObject(pi.hProcess, 60000) == WAIT_OBJECT_0) GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(code);
}

/* Start the child with the handles `hs` names. -1 when it could not be started. */
int run_listed(const rad::os::ChildHandles& hs, std::wstring line, DWORD flags = 0) {
    STARTUPINFOEXW si{};
    hs.fill(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, line.data(), nullptr, nullptr, hs.inherit(), flags | hs.creation_flags(), nullptr,
                        nullptr, &si.StartupInfo, &pi)) {
        std::fprintf(stderr, "CreateProcessW: error %lu\n", GetLastError());
        return -1;
    }
    return wait_exit(pi);
}

HANDLE open_file(const std::string& path, bool inheritable) {
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, inheritable ? TRUE : FALSE};
    return CreateFileW(rad::os::widen(path).c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                       CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
}

/* The stray: an inheritable handle this process holds while the child is made. */
struct Stray {
    std::string path;
    HANDLE h = INVALID_HANDLE_VALUE;
    std::wstring name;
    explicit Stray(const char* leaf) : path(radtest::tmp_path(leaf)) {
        h = open_file(path, true);
        if (h != INVALID_HANDLE_VALUE) name = final_path(h);
    }
    ~Stray() {
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        (void)std::remove(path.c_str());
    }
    bool ok() const { return h != INVALID_HANDLE_VALUE && !name.empty(); }
};

/* The relay: a process with a console of its own (the parent made it with CREATE_NO_WINDOW) that
 * holds the stray and starts the child on its own standard handles, the way the supervisor starts
 * the job's leader. */
int relay_main(const std::wstring& stray) {
    DWORD mode = 0;
    if (!GetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), &mode)) return kRelayBlind;
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE h = CreateFileW(stray.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, &sa,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return 3;
    rad::os::ChildHandles hs;
    if (!hs.prepare(false, nullptr, nullptr, nullptr)) return 4;
    if (hs.count() == 0) return 5;
    const int rc = run_listed(hs, child_line(kChildFlag, stray, L"console"));
    CloseHandle(h);
    return rc;
}

}  // namespace

TEST(a_child_started_with_every_handle_holds_the_stray_file) {
    Stray stray("child-handles-old.stray");
    REQUIRE(stray.ok());
    STARTUPINFOW si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    std::wstring line = child_line(kChildFlag, stray.name);
    REQUIRE(CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi) != 0);
    CHECK_EQ(wait_exit(pi), kPresent);   /* the leak, and the proof that the child can see one */
}

TEST(a_child_gets_its_standard_handles_and_no_stray_file) {
    Stray stray("child-handles-listed.stray");
    REQUIRE(stray.ok());
    const std::string out = radtest::tmp_path("child-handles-listed.out");
    HANDLE of = open_file(out, true);
    REQUIRE(of != INVALID_HANDLE_VALUE);
    {
        rad::os::ChildHandles hs;
        REQUIRE(hs.prepare(true, nullptr, of, of));
        CHECK_EQ(hs.count(), (size_t)1);   /* one file behind two standard handles is listed once */
        CHECK(hs.in() == nullptr);
        CHECK(hs.out() == of);
        CHECK_EQ(run_listed(hs, child_line(kChildFlag, stray.name)), kAbsent);
    }
    CloseHandle(of);
    const std::string text = read_file(out);
    CHECK(has(text, "out from the child"));
    CHECK(has(text, "err from the child"));
    (void)std::remove(out.c_str());
}

TEST(a_standard_handle_that_is_not_inheritable_still_reaches_the_child) {
    Stray stray("child-handles-dup.stray");
    REQUIRE(stray.ok());
    const std::string out = radtest::tmp_path("child-handles-dup.out");
    HANDLE of = open_file(out, false);
    REQUIRE(of != INVALID_HANDLE_VALUE);
    {
        rad::os::ChildHandles hs;
        REQUIRE(hs.prepare(true, nullptr, of, of));
        CHECK_EQ(hs.count(), (size_t)1);
        CHECK(hs.out() != of);            /* a copy made for this launch */
        CHECK(hs.out() == hs.err());      /* and one copy, not two */
        CHECK_EQ(run_listed(hs, child_line(kChildFlag, stray.name)), kAbsent);
    }
    DWORD fl = 0xff;
    CHECK(GetHandleInformation(of, &fl) != 0);
    CHECK_EQ(fl & HANDLE_FLAG_INHERIT, (DWORD)0);   /* the caller's handle is as it was */
    CloseHandle(of);
    const std::string text = read_file(out);
    CHECK(has(text, "out from the child"));
    CHECK(has(text, "err from the child"));
    (void)std::remove(out.c_str());
}

TEST(handles_that_are_not_handles_pass_as_none) {
    rad::os::ChildHandles hs;
    REQUIRE(hs.prepare(true, nullptr, INVALID_HANDLE_VALUE, reinterpret_cast<HANDLE>((uintptr_t)0x7ffffff0)));
    CHECK_EQ(hs.count(), (size_t)0);
    CHECK(hs.inherit() == FALSE);
    CHECK_EQ(hs.startup_flags(), (DWORD)0);
    CHECK_EQ(hs.creation_flags(), (DWORD)0);
    CHECK(hs.out() == nullptr && hs.err() == nullptr);
    /* Such a child is still made, and inherits nothing. */
    Stray stray("child-handles-none.stray");
    REQUIRE(stray.ok());
    CHECK_EQ(run_listed(hs, child_line(kChildFlag, stray.name)), kAbsent);
}

TEST(this_process_own_standard_handles_pass_to_the_child) {
    Stray stray("child-handles-own.stray");
    REQUIRE(stray.ok());
    rad::os::ChildHandles hs;
    REQUIRE(hs.prepare(false, nullptr, nullptr, nullptr));
    CHECK_EQ(run_listed(hs, child_line(kChildFlag, stray.name)), kAbsent);
}

TEST(a_console_child_keeps_its_console_and_gets_no_stray_file) {
    Stray stray("child-handles-console.stray");
    REQUIRE(stray.ok());
    /* The relay gets a console with no window and nothing of this process's. */
    STARTUPINFOW si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    std::wstring line = child_line(kRelayFlag, stray.name);
    REQUIRE(CreateProcessW(nullptr, line.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si,
                           &pi) != 0);
    const int rc = wait_exit(pi);
    if (rc == kRelayBlind) SKIP("a process made with CREATE_NO_WINDOW has no console handles here");
    CHECK_EQ(rc, kAbsent);   /* 42: the child's standard output was not the console */
}

int wmain(int argc, wchar_t** argv) {
    if (argc >= 3 && std::wstring(argv[1]) == kChildFlag) return child_main(argv[2], argc >= 4);
    if (argc == 3 && std::wstring(argv[1]) == kRelayFlag) return relay_main(argv[2]);
    std::vector<std::string> args;
    for (int i = 0; i < argc; ++i) args.push_back(rad::os::narrow(argv[i]));
    std::vector<char*> ptrs;
    for (std::string& a : args) ptrs.push_back(a.data());
    ptrs.push_back(nullptr);
    return ::radtest::run_all(argc, ptrs.data());
}
