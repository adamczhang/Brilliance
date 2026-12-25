#pragma once
#include <cstdint>

#include "os/host_budget.h"

namespace rad {
/* The allocation ABI returns a pointer and the free ABI returns void. A
 * pass-scoped pin may recover only from a known memory refusal. Clear before
 * the synchronous call and read immediately on the calling thread. */
enum class PinOutcome { Unknown, Refused, CheckingRelease, Released };
inline thread_local PinOutcome pin_outcome = PinOutcome::Unknown;

/* How the device layer's free of one pinned or mapped allocation ended (win/brt/hip_device.cpp,
 * n_free): a hipHostMalloc pin through hipHostFree, a registered view (rad_dev_map_file,
 * rad_dev_map_shared) through hipHostUnregister and UnmapViewOfFile. */
enum class PinFree { HostFreed, HostFreeFailed, ViewReleased, ViewFailed };
struct PinFreeEnd {
    bool       uncharge;   /* give the bytes back to the pin account */
    PinOutcome outcome;    /* pin_outcome afterwards */
};
/* The pin account after a free. A view that could not be unregistered or unmapped may still hold
 * its locked pages, so its charge stays, checked or not: an account that reads low lets the next
 * pin pass the limit. A hipHostFree that failed may still hold its pin too, so its charge stays
 * as well; a retry then releases it once. A checked release (CheckingRelease) is Released only
 * when the release was confirmed, for a view as for a pin. */
constexpr PinFreeEnd pin_free_end(PinFree how, PinOutcome before) {
    const bool checking = before == PinOutcome::CheckingRelease;
    const bool released = how == PinFree::HostFreed || how == PinFree::ViewReleased;
    return { released, checking && released ? PinOutcome::Released : before };
}

/* How the backend's free of one allocation ended for rad_dev_free (core/device/dispatch.cpp).
 * rad_dev_free sets Pending before calling the backend; the Windows native backend's n_free sets
 * Released or Failed, and a backend that does not set it (the host backend) leaves Pending, which
 * rad_dev_free reads as released, its previous behavior. A failed release keeps the dispatch
 * ledger entry and the backend's ownership record, so a retry can release it safely. */
enum class BackendFree { Pending, Released, Failed };
inline thread_local BackendFree backend_free = BackendFree::Pending;
// Internal dispatch boundary. The host regression can supply a failed release
// without asking HIP to fail or changing the selected backend.
void free_with_backend(void* p, int kind, void (*release)(void*, int));

/* How one release attempt on a registered view (map_file, map_shared) ended. */
enum class ViewFree { NotAView, Released, Failed };

/* One release attempt on a view, retryable after a partial failure. `registered` is true while
 * HIP still holds the view registered: the attempt unregisters it first, records that through
 * Api::unregistered, and only then unmaps it. A retry with registered=false (the state persisted
 * after an unmap failure) goes straight to unmapping, never unregistering twice. Api must provide
 * bool unregister(void*), void unregistered(void*), bool unmap(void*), void close_section(void*). */
template<class Api>
class ViewReleaser {
public:
    ViewReleaser(Api& api, bool registered) : api_(api), registered_(registered) {}
    ViewFree release(void* p) {
        if (registered_) {
            if (!api_.unregister(p)) return ViewFree::Failed;
            registered_ = false;
            api_.unregistered(p);
        }
        if (!api_.unmap(p)) return ViewFree::Failed;
        api_.close_section(p);
        return ViewFree::Released;
    }
private:
    Api& api_;
    bool registered_;
};

hb::Snapshot device_pin_snapshot();
hb::Snapshot brt_pin_snapshot();

/* Brilliance, private (BRT W2 pin read): the native backend's pin account (pin_ledger.h), copied in
 * one piece under its pin lock, so engine and lib are one cut. Not exported, not in the backend
 * table, not in rad_device.h.
 *
 *   active     true only when the copy came from the native backend that this process selected.
 *              false: no figure was read (no backend selected yet, the host backend, or a build
 *              without HIP), and every byte field below stays -1. A reader must never use them then,
 *              and must never read an inactive copy as 0.
 *   engine     PinLedger::engine as held: the engine's pins, each charged at reservation
 *   lib        PinLedger::lib as held: what a kernel library has REPORTED. Nothing reports
 *              libr4d's host or section mailboxes today (reserve_lib has no caller), so 0 means no
 *              tracked library pins, not a measurement of the library's pins
 *   allowance  PinLedger::allowance: the part of lib the live limit already leaves room for
 *
 * The raw account, never adjusted: no lib_excess, no rounding. */
struct PinCounters {
    bool    active = false;
    int64_t engine = -1;
    int64_t lib = -1;
    int64_t allowance = -1;
};

/* core/device/dispatch.cpp. The counters when the active backend is the native one; otherwise an
 * inactive copy. It never selects a backend, never reaches the device gate and never calls HIP:
 * before selection it answers inactive. Takes the native backend's pin lock and nothing else.
 * The pin path holds that lock around HIP, DXGI, the log and the PPC job ledger, so call it with
 * no lock held (BRT's LiveSource reads run without the host's lock). */
PinCounters device_pin_counters();

/* win/device/hipnative.cpp. The counters under g_pin_mu, with no other lock taken and no other
 * call made under it: it does not read the pin limit (pin_limit_locked), so it asks HIP and DXGI
 * nothing and logs nothing. Its copy is marked active; reach it only through device_pin_counters,
 * which calls it only for the selected native backend. */
PinCounters brt_pin_counters();
}
