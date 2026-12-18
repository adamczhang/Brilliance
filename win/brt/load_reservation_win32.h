// Serialize Windows model bring-up across independent Brilliance processes.
// A kernel name is the reservation. No PID files, stale totals or process polling.
// Fleet already accounts for its own simultaneous loads. They share ownership
// until the last one finishes. PPC followers join only after leader agreement.
#pragma once

#include <windows.h>
#include <mutex>

namespace brl::brt {

class LoadDomain {
    friend class LoadReservation;
    const wchar_t* name_;
    std::mutex mu_;
    HANDLE event_ = nullptr;
    unsigned owners_ = 0;
public:
    explicit LoadDomain(const wchar_t* name) : name_(name) {}
};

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
    DWORD claim(LoadDomain& domain = machine_load_domain()) {
        if (domain_ || peer_) return ERROR_INVALID_STATE;
        std::lock_guard lock(domain.mu_);
        if (!domain.owners_) {
            SetLastError(ERROR_SUCCESS);
            HANDLE h = CreateEventW(nullptr, TRUE, FALSE, domain.name_);
            const DWORD err = GetLastError();
            if (!h) return err ? err : ERROR_GEN_FAILURE;
            if (err == ERROR_ALREADY_EXISTS) {
                CloseHandle(h);
                return err;
            }
            domain.event_ = h;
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
