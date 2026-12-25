// Serialize Windows model bring-up across independent Brilliance processes.
// A kernel name is the reservation. No PID files, stale totals or process polling.
// Fleet already accounts for its own simultaneous loads. They share ownership
// until the last one finishes. PPC followers join only after leader agreement.
#pragma once

#include <windows.h>
#include <sddl.h>
#include <mutex>

namespace brl::brt {

// WHO MAY SEE THE RESERVATION. The name is machine-wide (Global\), so a load in another session or
// under another Windows account -- the service beside a signed-in user's server, an elevated
// console beside a plain one -- has to find this one busy. With no security attributes the event
// took the creator's default DACL, which names only the creator and SYSTEM: every other account's
// CreateEventW was refused with ERROR_ACCESS_DENIED and reported "cannot reserve", not "busy".
//
// So the DACL is explicit: SYSTEM, the Administrators group and the owner have full access, and any
// other authenticated account on this machine may SYNCHRONIZE and nothing more -- enough to open the
// event and learn it is there (claim's probe, a follower's join), not enough to set or reset it or
// to change its security. A kernel object name cannot be reached from another machine.
inline constexpr wchar_t kLoadReservationSddl[] =
    L"D:P(A;;GA;;;SY)(A;;GA;;;BA)(A;;GA;;;OW)(A;;0x00100000;;;AU)";

class LoadSecurity {
    PSECURITY_DESCRIPTOR sd_ = nullptr;
    SECURITY_ATTRIBUTES sa_{};
    DWORD error_ = ERROR_SUCCESS;
public:
    explicit LoadSecurity(const wchar_t* sddl = kLoadReservationSddl) {
        if (ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, SDDL_REVISION_1, &sd_, nullptr)) {
            sa_.nLength = sizeof sa_;
            sa_.lpSecurityDescriptor = sd_;
            sa_.bInheritHandle = FALSE;
        } else {
            error_ = GetLastError() ? GetLastError() : ERROR_GEN_FAILURE;
        }
    }
    ~LoadSecurity() { if (sd_) LocalFree(sd_); }
    LoadSecurity(const LoadSecurity&) = delete;
    LoadSecurity& operator=(const LoadSecurity&) = delete;
    DWORD error() const { return error_; }
    SECURITY_ATTRIBUTES* attributes() { return &sa_; }
};

class LoadDomain {
    friend class LoadReservation;
    const wchar_t* name_;
    std::mutex mu_;
    HANDLE event_ = nullptr;
    unsigned owners_ = 0;
public:
    explicit LoadDomain(const wchar_t* name) : name_(name) {}
};

// The two Win32 calls `claim` makes, plus a short pause between retries. Default is the real
// namespace; a test substitutes a stand-in to reproduce denial and races deterministically.
struct LoadEventApi {
    HANDLE (*create)(LPSECURITY_ATTRIBUTES, BOOL, BOOL, LPCWSTR) = CreateEventW;
    HANDLE (*open)(DWORD, BOOL, LPCWSTR) = OpenEventW;
    void (*pause)() = [] { Sleep(1); };
};

inline constexpr int kLoadDeniedRetries = 4;

inline LoadDomain& machine_load_domain() {
    static LoadDomain domain(L"Global\\Brilliance.HostLoad.v1");
    return domain;
}

class LoadReservation {
    LoadDomain* domain_ = nullptr;
    HANDLE peer_ = nullptr;
public:
    LoadReservation() = default;
    LoadReservation(const LoadReservation&) = delete;
    LoadReservation& operator=(const LoadReservation&) = delete;
    ~LoadReservation() {
        if (peer_) CloseHandle(peer_);
        if (!domain_) return;
        std::lock_guard lock(domain_->mu_);
        if (--domain_->owners_ == 0) {
            CloseHandle(domain_->event_);
            domain_->event_ = nullptr;
        }
    }

    // Never wait under a Fleet or PPC lock. The caller retries with a fresh
    // Available/commit snapshot. A failed namespace lookup also fails closed.
    //
    // ERROR_ALREADY_EXISTS is "another load holds it", whoever's it is. CreateEventW on a name that
    // exists asks for full access to it, which another account's reservation does not give: that
    // refusal (ERROR_ACCESS_DENIED) is followed by opening the event for SYNCHRONIZE alone, which
    // the reservation's DACL does give, and an event found that way is busy like any other.
    // ERROR_ACCESS_DENIED is returned only when even that is refused: the name is taken by an
    // object this account may not wait on, or this account is denied the name itself. Still a
    // refusal; the caller says which.
    //
    // A genuine race can show CreateEventW ACCESS_DENIED followed by OpenEventW FILE_NOT_FOUND
    // (the other holder finished between the two calls). Retry a bounded number of times so that
    // race can settle into a claim, a busy event, or a successful create; persistent denial is
    // reported as ACCESS_DENIED rather than ERROR_ALREADY_EXISTS, which would have the caller
    // retry contention forever.
    DWORD claim(LoadDomain& domain = machine_load_domain(), const LoadEventApi& api = LoadEventApi{}) {
        if (domain_ || peer_) return ERROR_INVALID_STATE;
        std::lock_guard lock(domain.mu_);
        if (!domain.owners_) {
            LoadSecurity security;
            if (security.error()) return security.error();
            for (int tries = 0; ; ++tries) {
                SetLastError(ERROR_SUCCESS);
                HANDLE h = api.create(security.attributes(), TRUE, FALSE, domain.name_);
                const DWORD err = GetLastError();
                if (h) {
                    if (err == ERROR_ALREADY_EXISTS) {
                        CloseHandle(h);
                        return err;
                    }
                    domain.event_ = h;
                    break;
                }
                if (err != ERROR_ACCESS_DENIED) return err ? err : ERROR_GEN_FAILURE;
                HANDLE seen = api.open(SYNCHRONIZE, FALSE, domain.name_);
                if (seen) {
                    CloseHandle(seen);
                    return ERROR_ALREADY_EXISTS;
                }
                const DWORD open_err = GetLastError();
                if (open_err != ERROR_FILE_NOT_FOUND || tries + 1 >= kLoadDeniedRetries)
                    return ERROR_ACCESS_DENIED;
                api.pause();
            }
        }
        ++domain.owners_;
        domain_ = &domain;
        return ERROR_SUCCESS;
    }

    // A separate non-inheritable reference keeps the reservation alive even
    // when a leader exits early. All ranks agree again before starting work.
    DWORD join(LoadDomain& domain = machine_load_domain()) {
        if (domain_ || peer_) return ERROR_INVALID_STATE;
        peer_ = OpenEventW(SYNCHRONIZE, FALSE, domain.name_);
        if (peer_) return ERROR_SUCCESS;
        const DWORD err = GetLastError();
        return err ? err : ERROR_GEN_FAILURE;
    }
};

} // namespace brl::brt
