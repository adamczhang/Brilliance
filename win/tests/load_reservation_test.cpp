// No HIP or real memory pressure. Use a distinct object per test process.
#include "../brt/load_reservation_win32.h"
#include "../brt/startup_log_win32.h"
#include <fcntl.h>
#include "../../core/place/host_admit.h"
#include <aclapi.h>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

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

// An event made the way another account's would look to this one: `sddl` is all this process gets.
static HANDLE held_with(const std::wstring& name, const wchar_t* sddl) {
    brl::brt::LoadSecurity security(sddl);
    if (security.error()) return nullptr;
    return CreateEventW(security.attributes(), TRUE, FALSE, name.c_str());
}

// Scripted stand-in for the Win32 event namespace: each step is the result of one CreateEventW
// followed by the OpenEventW probe when creation is refused. No real denial or pressure needed.
struct ClaimScript {
    std::vector<std::pair<DWORD, DWORD>> steps;
    size_t at = 0;
    static ClaimScript* self;
    static HANDLE create(LPSECURITY_ATTRIBUTES, BOOL, BOOL, LPCWSTR) {
        const size_t i = self->at++;
        const DWORD err = i < self->steps.size() ? self->steps[i].first : ERROR_SUCCESS;
        SetLastError(err);
        // An unnamed event has the same handle semantics as the real one, without a namespace name.
        return err == ERROR_SUCCESS ? CreateEventW(nullptr, TRUE, FALSE, nullptr) : nullptr;
    }
    static HANDLE open(DWORD, BOOL, LPCWSTR) {
        const size_t i = self->at ? self->at - 1 : 0;
        const DWORD err = i < self->steps.size() ? self->steps[i].second : ERROR_SUCCESS;
        SetLastError(err);
        return err == ERROR_SUCCESS ? CreateEventW(nullptr, TRUE, FALSE, nullptr) : nullptr;
    }
    static void pause() {}
    brl::brt::LoadEventApi api() { return { create, open, pause }; }
};
ClaimScript* ClaimScript::self = nullptr;

static bool is_sid(PSID sid, WELL_KNOWN_SID_TYPE type) {
    BYTE buf[SECURITY_MAX_SID_SIZE];
    DWORD n = sizeof buf;
    return CreateWellKnownSid(type, nullptr, buf, &n) && EqualSid(sid, buf);
}

// The reservation's DACL: full access for SYSTEM, Administrators and the owner; SYNCHRONIZE and
// nothing else for other authenticated accounts; no other entry (runtime review finding 11).
static int check_dacl(const std::wstring& name) {
    HANDLE seen = OpenEventW(READ_CONTROL, FALSE, name.c_str());
    EXPECT(seen);
    PACL dacl = nullptr;
    PSECURITY_DESCRIPTOR sd = nullptr;
    EXPECT(GetSecurityInfo(seen, SE_KERNEL_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, &dacl, nullptr,
                           &sd) == ERROR_SUCCESS);
    CloseHandle(seen);
    EXPECT(dacl);
    SECURITY_DESCRIPTOR_CONTROL control = 0;
    DWORD revision = 0;
    EXPECT(GetSecurityDescriptorControl(sd, &control, &revision) && (control & SE_DACL_PROTECTED));
    int others = 0, full = 0;
    for (DWORD i = 0; i < dacl->AceCount; ++i) {
        void* raw = nullptr;
        EXPECT(GetAce(dacl, i, &raw));
        auto* ace = static_cast<ACCESS_ALLOWED_ACE*>(raw);
        EXPECT(ace->Header.AceType == ACCESS_ALLOWED_ACE_TYPE);
        PSID sid = &ace->SidStart;
        if (is_sid(sid, WinAuthenticatedUserSid)) {
            EXPECT(ace->Mask == SYNCHRONIZE);
            ++others;
        } else {
            EXPECT(is_sid(sid, WinLocalSystemSid) || is_sid(sid, WinBuiltinAdministratorsSid) ||
                   is_sid(sid, WinCreatorOwnerRightsSid));
            EXPECT(ace->Mask == EVENT_ALL_ACCESS);
            ++full;
        }
    }
    LocalFree(sd);
    EXPECT(others == 1 && full == 3);
    return 0;
}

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
    EXPECT(check_dacl(name) == 0);
    {
        // ANOTHER ACCOUNT'S RESERVATION, as it looks from here: an event this process may wait on
        // and no more (the owner's rights are cut to the same). CreateEventW is refused; the claim
        // must still read it as busy. It used to return ERROR_ACCESS_DENIED: "cannot reserve".
        const std::wstring other = name + L".other";
        HANDLE h = held_with(other, L"D:P(A;;0x00100000;;;WD)(A;;0x00120000;;;OW)");
        EXPECT(h);
        SetLastError(ERROR_SUCCESS);
        EXPECT(!CreateEventW(nullptr, TRUE, FALSE, other.c_str()) && GetLastError() == ERROR_ACCESS_DENIED);
        LoadDomain theirs(other.c_str());
        LoadReservation mine, follower;
        EXPECT(mine.claim(theirs) == ERROR_ALREADY_EXISTS);
        EXPECT(follower.join(theirs) == ERROR_SUCCESS);
        CloseHandle(h);
    }
    {
        // A name held by an object this process may not even wait on (a reservation another account
        // made with a default DACL, or another program's): refused as ERROR_ACCESS_DENIED, which
        // the engine reports as a load under another account. Free again once its holder is gone.
        const std::wstring closed = name + L".closed";
        HANDLE h = held_with(closed, L"D:P(A;;RC;;;OW)");
        EXPECT(h);
        LoadDomain theirs(closed.c_str());
        {
            LoadReservation mine;
            EXPECT(mine.claim(theirs) == ERROR_ACCESS_DENIED);
        }
        CloseHandle(h);
        LoadReservation mine;
        EXPECT(mine.claim(theirs) == ERROR_SUCCESS);
    }
    {
        // Persistent CreateEvent ACCESS_DENIED + OpenEvent FILE_NOT_FOUND is a denial of the name,
        // not another load holding it; bounded retries must end in ERROR_ACCESS_DENIED.
        ClaimScript script;
        script.steps.assign(brl::brt::kLoadDeniedRetries, { ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND });
        ClaimScript::self = &script;
        LoadDomain probe(name.c_str());
        LoadReservation mine;
        EXPECT(mine.claim(probe, script.api()) == ERROR_ACCESS_DENIED);
        EXPECT(script.at == (size_t)brl::brt::kLoadDeniedRetries);
        ClaimScript::self = nullptr;
    }
    {
        // A real race (the other holder vanished between the two calls) still settles into a claim.
        ClaimScript script;
        script.steps = { { ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND },
                         { ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND } };
        ClaimScript::self = &script;
        LoadDomain probe(name.c_str());
        LoadReservation mine;
        EXPECT(mine.claim(probe, script.api()) == ERROR_SUCCESS);
        EXPECT(script.at == 3);
        ClaimScript::self = nullptr;
    }
    {
        // Another account's reservation appearing during the retry is still reported as busy.
        ClaimScript script;
        script.steps = { { ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND },
                         { ERROR_ACCESS_DENIED, ERROR_SUCCESS } };
        ClaimScript::self = &script;
        LoadDomain probe(name.c_str());
        LoadReservation mine;
        EXPECT(mine.claim(probe, script.api()) == ERROR_ALREADY_EXISTS);
        EXPECT(script.at == 2);
        ClaimScript::self = nullptr;
    }
    plan.avail -= plan.pins; // a settled server is already reflected in Available
    EXPECT(!rad::host_admit(plan).ok);
    plan.avail = plan.pins + plan.misc + plan.floor;
    EXPECT(rad::host_admit(plan).ok);
    return 0;
}
