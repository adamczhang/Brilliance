// No HIP or real memory pressure. Use a distinct object per test process.
#include "../brt/load_reservation_win32.h"
#include "../brt/startup_log_win32.h"
#include <fcntl.h>
#include "../../core/place/host_admit.h"
#include <cstdio>
#include <string>

using brl::brt::LoadDomain;
using brl::brt::LoadReservation;

static bool child(const std::wstring& name, const wchar_t* mode) {
    wchar_t exe[32768];
    const DWORD n = GetModuleFileNameW(nullptr, exe, 32768);
    if (!n || n >= 32768) return false;
    std::wstring cmd = L"\"" + std::wstring(exe) + L"\" " + mode + L" " + name;
    STARTUPINFOW si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(exe, cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr,
                        nullptr, &si, &pi)) return false;
    DWORD status = 1;
    CloseHandle(pi.hThread);
    const bool ok = WaitForSingleObject(pi.hProcess, 10000) == WAIT_OBJECT_0 &&
                    GetExitCodeProcess(pi.hProcess, &status) && status == 0;
    CloseHandle(pi.hProcess);
    return ok;
}

#define EXPECT(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int wmain(int argc, wchar_t** argv) {
    if (argc == 3) {
        LoadDomain domain(argv[2]);
        LoadReservation load;
        if (std::wstring(argv[1]) == L"busy") return load.claim(domain) != ERROR_ALREADY_EXISTS;
        if (std::wstring(argv[1]) == L"peer") return load.join(domain) != ERROR_SUCCESS;
        if (std::wstring(argv[1]) == L"exit") {
            EXPECT(load.claim(domain) == ERROR_SUCCESS);
            ExitProcess(0); // no C++ unwinding. Windows must close the handle.
        }
        return 1;
    }
    const std::wstring name = L"Global\\Brilliance.Test.Load." + std::to_wstring(GetCurrentProcessId());
    // A pipe must never wait for a reader to drain the log.
    int ends[2];
    EXPECT(_pipe(ends, 4096, _O_BINARY) == 0);
    auto* writer = _fdopen(ends[1], "wb");
    EXPECT(writer && !brl::brt::flush_startup_log(writer));
    std::fclose(writer);
    _close(ends[0]);
    const auto log_path = "load-reservation-" + std::to_string(GetCurrentProcessId()) + ".tmp";
    auto* log = std::fopen(log_path.c_str(), "w+bTDx");
    EXPECT(log && std::fputs("startup: weights", log) >= 0);
    EXPECT(brl::brt::flush_startup_log(log));
    EXPECT(_filelength(_fileno(log)) == 16);
    std::fclose(log);
    LoadDomain domain(name.c_str());
    constexpr int64_t gib = 1LL << 30;
    rad::HostAdmitIn plan;
    plan.pins = 22 * gib + 276 * (gib >> 10);
    plan.pin_cap = 37 * gib;
    plan.avail = 48 * gib;
    plan.commit_avail = 80 * gib;
    plan.misc = gib;
    EXPECT(rad::host_admit(plan).ok);
    {
        LoadReservation peer;
        EXPECT(peer.join(domain) == ERROR_FILE_NOT_FOUND);
        {
            LoadReservation fleet;
            {
                LoadReservation first;
                EXPECT(first.claim(domain) == ERROR_SUCCESS);
                EXPECT(first.claim(domain) == ERROR_INVALID_STATE);
                EXPECT(fleet.claim(domain) == ERROR_SUCCESS);
                EXPECT(child(name, L"busy"));
                EXPECT(child(name, L"peer"));
            }
            EXPECT(child(name, L"busy")); // second Fleet load still running
            EXPECT(peer.join(domain) == ERROR_SUCCESS);
        }
        EXPECT(child(name, L"busy")); // only the follower remains
    }
    EXPECT(child(name, L"exit"));
    LoadReservation retry;
    EXPECT(retry.claim(domain) == ERROR_SUCCESS);
    plan.avail -= plan.pins; // a settled server is already reflected in Available
    EXPECT(!rad::host_admit(plan).ok);
    plan.avail = plan.pins + plan.misc + plan.floor;
    EXPECT(rad::host_admit(plan).ok);
    return 0;
}
