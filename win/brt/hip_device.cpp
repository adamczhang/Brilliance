/* hip_device.cpp -- Brilliance Runtime's Windows HIP operations.
 *
 * BRT binds supported primitives into an empty device table. Basic property
 * queries are shared with the portable core. Windows uses
 * hipStream_t streams, hipEvent_t events, hipMemcpyAsync, pinned memory from hipHostMalloc, and
 * elastic memory from HIP's virtual memory API.
 *
 * A RadStream HERE IS A REAL hipStream_t, so a plugin's hipLaunchKernel on a RadStream goes
 * straight to amdhip64 on that stream, in order with everything this backend enqueues on it.
 *
 * NAMED "brt-hip", NOT "aql". rad_dev_chain_enabled (core/device/dispatch.cpp) turns chained
 * launches on only for a backend named "aql": a chained form reads a record the AQL backend writes
 * into its packets, which a HIP launch never carries. Under any other name every row resolves its
 * plain kernel form.
 *
 * Adapted from Brilliance 0.2.2's core/device/hipnative.cpp, written against radiance 1.10's
 * table, to radiance 2.1's DeviceBackend. Each ROCm-on-Windows workaround is explained where it is
 * applied below. Left out on purpose, with the
 * entries null: recorded passes (HIP graph replay is deferred), the expert
 * prefetch, gates, the DMA lane's list engine and event, the link hold, host-backed mappings and
 * backing swaps. (map_file, null at first, is a file view registered with HIP since 2026-11-17.) dispatch.cpp and the callers above it treat each null as "the
 * backend has none", which is the honest answer here. The stall watch (stuck_ms) reports a
 * device that stopped completing work, and never ends the process (see "the stall watch").
 *
 * Compiles to nothing without RAD_HAVE_HIP, like hip.cpp, and is only in the Windows build
 * (win/cmake/RadWindows.cmake, brl_windows_finalize).
 */
#include "device/device.h"

#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP && defined(_WIN32)

#include "../device/pin_ledger.h"
#include "../device/pin_snapshot.h"
#include "device/tower_pin.h"
#include "../device/stall_watch.h"
#include "../device/coll_trace.h"
#include "../device/transport.h"
#include "../device/stream_card.h"   /* the stream's card, for a view's device address */
#include "device/aql.h"     /* the AQL test hooks this backend answers in aql.cpp's place */
#include "device/cvt.h"     /* rad_cvt::pair_ok, for the converting copy */
#include "rad_format.h"     /* RAD_ALIGN_POOL */
#include "rad_internal.h"
#include "os/os.h"
#include "os/host_probe.h"
#include "ppc/ctl.h"       /* Brilliance, PPC-1: the job-wide pin ledger */
#include "brt/native_card.h"
#include "brt/card_attempt_monitor.h"
#include "brt/card_granule.h"
#include "brt/card_stall.h"
#include "brt/copy_list.h"
#include "brt/vm_pending.h"
#include "brt/packet_history.h"
#include "brt/runtime.h"

#include <windows.h>
#include <io.h>         /* _get_osfhandle: map_file takes a CRT descriptor */
#include <winternl.h>
#include <d3dkmthk.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <unordered_map>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <string>
#include <vector>

/* win/device/hip_copy.hip: copies as kernels on the stream's compute queue (copy_kernels below). */
extern "C" int brl_hip_copy_ranges(void* dst, const void* src, uint64_t prefix,
                                   const RadCopyRange* ranges, int n, void* stream);
extern "C" int brl_hip_copy(void* dst, const void* src, uint64_t bytes, void* stream);
extern "C" int brl_hip_copy2d(void* dst, uint64_t dpitch, const void* src, uint64_t spitch,
                              uint64_t width, uint64_t height, void* stream);
extern "C" int brl_hip_cvt2d(void* dst, uint64_t dpitch, int dst_dtype, const void* src,
                             uint64_t spitch, int src_dtype, uint64_t n, uint64_t height,
                             void* stream);

/* DXGI for the per-process video-memory budgets, gdi32 for the kernel thunks (D3DKMT*) that count
 * every process's use of a card. Named here so the backend carries its own link needs. */
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "gdi32.lib")

namespace rad {
namespace {

/* ------------------------------------------------------------------ errors
 *
 * HIP KEEPS A PER-THREAD "LAST ERROR" that every failing call sets, and the launchers in the core
 * (sched/advance.hip, runtime/wtab.hip) and in the kernel libraries read it right after a launch
 * (hipGetLastError) to see whether THAT launch failed. On Linux the AQL backend owns
 * hipGetLastError and answers for its own launches only; here the runtime answers, so a failure
 * this backend has already handled -- an event not ready yet, a pointer query on memory HIP never
 * saw, an allocation refused -- must not be left behind for the next launch to report as its own.
 * Every handled failure clears it. */
namespace monitor = ::brl::brt::attempt_monitor;
namespace stall { void first_packet_error(const char* phase, int code) noexcept; }

static_assert(monitor::fatal_hip(static_cast<int>(hipErrorLaunchFailure)));

// Only at the specific probe that expects this answer. In particular, never
// excuse a failed regular allocation, current-device query, release or ordinary stream
// creation merely because another call can handle that same status.
enum class HipUse { Required, Poll, Pointer, Optional, Peer, AlreadyEnabled, Move, Fence, Restore, CopySegment };

inline hipError_t observed(const char* phase, hipError_t rc, HipUse use = HipUse::Required) noexcept {
    if (rc == hipSuccess) return rc;
    switch (use) {
        case HipUse::Poll:
            if (rc == hipErrorNotReady) return rc;
            break;
        case HipUse::Pointer:
            if (rc == hipErrorInvalidValue || rc == hipErrorInvalidDevicePointer ||
                rc == hipErrorHostMemoryNotRegistered || rc == hipErrorNotSupported) return rc;
            break;
        case HipUse::Peer:
            if (rc == hipErrorPeerAccessAlreadyEnabled || rc == hipErrorPeerAccessUnsupported) return rc;
            [[fallthrough]];
        case HipUse::Optional:
            if (rc == hipErrorNotSupported || rc == hipErrorInvalidValue) return rc;
            break;
        case HipUse::AlreadyEnabled:
            if (rc == hipErrorPeerAccessAlreadyEnabled) return rc;
            break;
        case HipUse::Move:
            if (rc == hipErrorInvalidHandle) return rc;  // rechecked after hipStreamGetDevice
            break;
        default: break;
    }
    monitor::report(phase, static_cast<int>(rc), use == HipUse::Fence || use == HipUse::Restore);
    // Log numeric status without consuming the thread-local HIP error slot.
    if (use != HipUse::CopySegment && monitor::fatal_hip(static_cast<int>(rc)))
        stall::first_packet_error(phase, static_cast<int>(rc));
    return rc;
}

// Keep exactly the existing per-thread drains. A different pending status
// can itself be the only evidence of a fault. Never query HIP to classify it.
inline void clear_sticky(hipError_t handled = hipSuccess, HipUse use = HipUse::Required) noexcept {
    const auto pending = hipGetLastError();
    if (pending != handled) (void)observed("hip_sticky", pending, use);
}

// For calls whose failure used to be discarded immediately.
inline bool hip_ok(const char* phase, hipError_t rc, HipUse use = HipUse::Required) noexcept {
    if (observed(phase, rc, use) == hipSuccess) return true;
    clear_sticky(rc);
    return false;
}

/* Maps a hipError_t to a coarse RAD_E_* class, as hip.cpp does; the detail goes to
 * rad_dev_last_error(). */
int hip_status(hipError_t e) {
    switch (e) {
        case hipErrorOutOfMemory:      return RAD_E_NOMEM;
        case hipErrorInvalidValue:
        case hipErrorInvalidDevice:
        case hipErrorInvalidHandle:    return RAD_E_INVAL;
        case hipErrorNotSupported:     return RAD_E_UNSUPPORTED;
        default:                       return RAD_E_DEVICE;
    }
}
int hip_fail(hipError_t e, const char* who) {
    clear_sticky(e);
    device_set_error("%s: %s (%s)", who, hipGetErrorString(e), hipGetErrorName(e));
    return hip_status(e);
}
#define HIP_TRY(phase, call, ...)                                                \
    do { hipError_t _e = observed(phase, (call) __VA_OPT__(,) __VA_ARGS__);      \
         if (_e != hipSuccess) return hip_fail(_e, #call); } while (0)
/* For void callers (frees, destroys): a failing teardown is still logged, since it means the
 * pointer was not what the caller thought. */
#define HIP_NOTE(phase, call, ...)                                               \
    do { hipError_t _e = observed(phase, (call) __VA_OPT__(,) __VA_ARGS__);      \
         if (_e != hipSuccess) {                                                 \
             clear_sticky(_e);                                                   \
             RAD_WARN("device: %s: %s", #call, hipGetErrorString(_e));           \
         } } while (0)



bool env_on(const char* name, bool dflt) {
    const char* v = std::getenv(name);
    if (!v || !*v) return dflt;
    return !(v[0] == '0' || _stricmp(v, "off") == 0 || _stricmp(v, "false") == 0 ||
             _stricmp(v, "no") == 0);
}

/* ------------------------------------------------------------------ the runtime's environment
 *
 * Set before the first HIP call (brt_bind_hip runs before any), and only where the
 * operator has not set them: an operator's value always wins. Each has its reason beside
 * it below. Written to the CRT's table, which amdhip64 shares (one /MD CRT for
 * every module, RadWindows.cmake), and to the process block, which PAL may read instead.
 *
 * Deliberately NOT set: AMD_DIRECT_DISPATCH (=1 hung the PAL runtime) and GPU_MAX_HW_QUEUES (the
 * runtime's default measured faster on the R9700 than 8). Both are re-measured in M2. */
void set_env_default(const char* name, const char* value) {
    if (std::getenv(name)) return;
    _putenv_s(name, value);
    SetEnvironmentVariableA(name, value);
}

void runtime_defaults() {
    /* PAL caps a single allocation at a fraction of the card, and radiance's pools are single
     * large allocations. The Linux serve scripts set the same. */
    set_env_default("GPU_MAX_ALLOC_PERCENT", "100");
    set_env_default("GPU_SINGLE_ALLOC_PERCENT", "100");
    set_env_default("GPU_MAX_HEAP_SIZE", "100");
    /* rocm-systems#12571: on gfx1201 a copy issued behind hipEventRecord can run before the kernel
     * it follows when it goes to an SDMA engine. Copies on blit kernels instead are correct and
     * slower. On until a probe on the pinned runtime shows radiance's pattern does not trip it;
     * BRILLIANCE_SDMA=1 keeps the copy engines. With them on, the engine's small copies and the step
     * batch's uploads run as kernels on the compute queue (copy_kernels, below), which keeps the
     * drafters exact; the copy engines then carry only the bulk copies (specdec-sdma, 2026-11-20). */
    if (!env_on("BRILLIANCE_SDMA", false)) set_env_default("PAL_DISABLE_SDMA", "1");
    /* PAL keeps what a hipFree gives back in a resource cache of its own (clr palresource.cpp,
     * ResourceCache::addGpuMemory): every freed allocation smaller than an eighth of the card's
     * memory (3.98 GiB on a 32 GiB R9700), up to that eighth in all, for a later allocation of
     * about the same size. The cache is per card and nothing outside PAL can empty it: only an
     * allocation PAL fails to create frees it, and WDDM pages an oversubscribed one instead of
     * failing it. Windows counts the cached bytes as this process's use (DXGI CurrentUsage), so
     * the free figure the VRAM budget plans against (vram_free, below) loses them. An engine
     * that stops or unloads therefore leaves up to 3.98 GiB a card behind it, and the next load
     * on those cards plans that much less: Flash-Next at TP2, reloaded after an engine stop,
     * measured 4.66 GiB already held a card against 1.11 GiB at the first start, its KV pool,
     * activation arena and step staging, and failed with out of memory. Upstream's
     * fleet gives a backend's kept memory back before every load (trim_spares, vmem_trim); this
     * backend declares that it keeps none (vmem_trim null), and with the cache off that is
     * true. The engine allocates at a load, a park or restore and an elastic pool's change, never
     * on the step path (the allocation record below), and at TP2 no step measurably used the
     * cache.
     *
     * OFF FOR EVERY START, ONE CARD INCLUDED. It was off at first only with more than one device
     * visible, because one card's 4-stream
     * decode had read 3-13% slower with it off.
     * That cost did not reproduce on a rerun: no
     * hipMalloc or hipFree while one card decodes at 4 streams, only two grow-only pins, so nothing
     * is recycled per step, and over three pairs the cache off ran 3.975 against 4.014 ms per token,
     * within noise. With it off one card also reloads with its VRAM (the KV plan does not shrink)
     * and parks in 0.06-0.33 s instead of waiting out the fleet's 2 s free-figure wait. */
    const char* cache_why = std::getenv("GPU_RESOURCE_CACHE_SIZE") ? "the operator's" : "off: the default";
    set_env_default("GPU_RESOURCE_CACHE_SIZE", "0");
    /* The HIP runtime settings this process starts with, as the runtime will read them: the serve
     * log's ENVIRONMENT section names only RADIANCE_* variables, so a run that sets one of these
     * (a queue count, a flush mode) shows here that it reached the process. */
    std::string seen;
    for (const char* k : { "GPU_MAX_HW_QUEUES", "GPU_FLUSH_ON_EXECUTION", "AMD_OPT_FLUSH", "AMD_SERIALIZE_KERNEL",
                           "AMD_SERIALIZE_COPY", "AMD_DIRECT_DISPATCH", "PAL_DISABLE_SDMA",
                           "GPU_RESOURCE_CACHE_SIZE", "HIP_VISIBLE_DEVICES" }) {
        const char* v = std::getenv(k);
        seen += std::string(" ") + k + "=" + (v ? v : "(unset)");
        if (std::strcmp(k, "GPU_RESOURCE_CACHE_SIZE") == 0)
            seen += std::string(" (") + cache_why + ")";
    }
    RAD_INFO("device: HIP runtime settings in this process:%s", seen.c_str());
}

/* ------------------------------------------------------------------ the allocation record
 *
 * Every allocation this backend makes, by address: a free of the wrong kind is caught by name, a
 * pin is given back to the pin account at its free, and a fill or ranged copy into pageable
 * memory is refused as the AQL backend refuses it. Ordered, so an address inside an allocation
 * finds it (a caller hands over interior pointers: a ring's slot, a pool's piece). Read on the
 * step path under a shared lock, written only by allocations, which are never on it. */
struct Rec {
    int64_t bytes;
    int kind;
#if defined(BRL_BRT_THREADED) && BRL_BRT_THREADED
    int owner = 0;
    uint64_t serial = 0; // ordinary allocations and registered views always have zero
#endif
    /* A view registered with hipHostRegister (map_file, map_shared). Unlike every other record, its
     * host address is not the cards' address (kernel_addr below). */
    bool view = false;
};
struct RecState {
    std::shared_mutex        mu;
    std::map<uintptr_t, Rec> recs;
};
RecState& rec_state() {
    static auto* const s = new RecState;
    return *s;
}

void rec_add(void* p, int64_t bytes, int kind, bool view = false) {
    auto& st = rec_state();
    std::unique_lock<std::shared_mutex> lk(st.mu);
    Rec r{ bytes, kind };
    r.view = view;
    st.recs[(uintptr_t)p] = r;
}

bool rec_take(void* p, Rec* out) {
    auto& st = rec_state();
    std::unique_lock<std::shared_mutex> lk(st.mu);
    auto it = st.recs.find((uintptr_t)p);
    if (it == st.recs.end()) return false;
#if defined(BRL_BRT_THREADED) && BRL_BRT_THREADED
    if (it->second.serial) return false;
#endif
    *out = it->second;
    st.recs.erase(it);
    return true;
}

/* The kind of the allocation holding `p`, or -1 when this backend did not make it (a pageable
 * allocation, an elastic range, memory a kernel library took from HIP itself). */
struct RecAt {
    int       kind = -1;         /* -1: not this backend's */
    int64_t   available = -1;    /* bytes from the address to the end of its allocation */
    bool      view = false;      /* a registered view (Rec::view) */
    uintptr_t base = 0;          /* the allocation's first byte */
};
RecAt rec_at(const void* p) {
    RecAt r;
    if (!p) return r;
    const uintptr_t a = (uintptr_t)p;
    auto& st = rec_state();
    std::shared_lock<std::shared_mutex> lk(st.mu);
    auto it = st.recs.upper_bound(a);
    if (it == st.recs.begin()) return r;
    --it;
    const uintptr_t offset = a - it->first;
    if (offset >= (uintptr_t)it->second.bytes) return r;
    r.kind = it->second.kind;
    r.available = it->second.bytes - (int64_t)offset;
    r.view = it->second.view;
    r.base = it->first;
    return r;
}
int rec_kind(const void* p, int64_t* available = nullptr) {
    const RecAt r = rec_at(p);
    if (available) *available = r.available;
    return r.kind;
}

/* ------------------------------------------------------------------ DXGI and the kernel's counters
 *
 * WDDM DOES NOT REFUSE AN ALLOCATION PAST THE CARD: it pages the excess to system memory, and every
 * kernel that touches it then runs at link speed with no error anywhere. So the free figure the
 * planner budgets against, and the room an allocation is checked for, is the smaller of HIP's and
 * DXGI's: the video-memory budget the OS gives this process on this adapter, less what the process
 * already uses. The adapter is found by the LUID HIP reports.
 *
 * FINDING THE ADAPTER ENTERS HIP (hipGetDeviceProperties, for the LUID); READING IT DOES NOT. Only a
 * caller already in the runtime -- props at start-up, an allocation's room check -- finds it
 * (`open`); vram_used, which a dashboard polls beside a running step, only reads what those found.
 * A failure to find it is not remembered: the next caller that may open tries again. */
constexpr int kMaxDev = 64;
std::mutex                  g_dx_mu;             /* serialises finding, never reading */
std::atomic<IDXGIAdapter3*> g_dx[kMaxDev];
std::atomic<uint64_t>       g_luid[kMaxDev];     /* the adapter's LUID; 0 until found */
std::atomic<int>            g_packet_bus[kMaxDev];

// A missing optional DXGI budget is not a HIP failure. Device loss, however,
// must reach the same stop path before a fallback or resample can touch HIP.
inline HRESULT observed_dxgi(HRESULT hr) noexcept {
    if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_HUNG ||
        hr == DXGI_ERROR_DEVICE_RESET || hr == DXGI_ERROR_DRIVER_INTERNAL_ERROR)
        monitor::report("dxgi_device_loss", static_cast<int>(hr), true);
    return hr;
}

uint64_t luid_bits(const LUID& l) { return (uint64_t)l.LowPart | ((uint64_t)(uint32_t)l.HighPart << 32); }

IDXGIAdapter3* adapter_for(int device, bool open) {
    if (device < 0 || device >= kMaxDev) return nullptr;
    IDXGIAdapter3* a = g_dx[device].load(std::memory_order_acquire);
    if (a || !open) return a;
    std::lock_guard<std::mutex> lk(g_dx_mu);
    a = g_dx[device].load(std::memory_order_acquire);
    if (a) return a;
    hipDeviceProp_t p{};
    if (!hip_ok("adapter_props", hipGetDeviceProperties(&p, device))) {
        return nullptr;
    }
    LUID luid;
    static_assert(sizeof luid == sizeof p.luid, "HIP's LUID is Windows' LUID");
    std::memcpy(&luid, p.luid, sizeof luid);
    g_packet_bus[device].store(p.pciBusID, std::memory_order_relaxed);
    if (luid_bits(luid) != 0) g_luid[device].store(luid_bits(luid), std::memory_order_release);
    IDXGIFactory4* f = nullptr;
    if (FAILED(observed_dxgi(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&f))) || !f) return nullptr;
    if (FAILED(observed_dxgi(f->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), (void**)&a)))) a = nullptr;
    f->Release();
    if (a) g_dx[device].store(a, std::memory_order_release);
    return a;
}

/* This process's budget and use of the card's local memory. */
bool dxgi_local(int device, int64_t* budget, int64_t* usage, bool open) {
    IDXGIAdapter3* a = adapter_for(device, open);
    if (!a) return false;
    DXGI_QUERY_VIDEO_MEMORY_INFO mi{};
    if (FAILED(observed_dxgi(a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mi)))) return false;
    *budget = (int64_t)mi.Budget;
    *usage = (int64_t)mi.CurrentUsage;
    return true;
}

/* The shared (system memory) budget Windows gives this process on the adapter, or -1. */
int64_t shared_budget(int device) {
    IDXGIAdapter3* a = adapter_for(device, true);
    if (!a) return -1;
    DXGI_QUERY_VIDEO_MEMORY_INFO mi{};
    if (FAILED(observed_dxgi(a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mi))) || !mi.Budget)
        return -1;
    return (int64_t)mi.Budget;
}

/* EVERY PROCESS'S use of the card's own memory, as the graphics kernel counts it: the bytes resident
 * in each of the adapter's memory segments, apertures (system memory the card sees through the
 * link) left out. The same figure Task Manager's "dedicated GPU memory" shows. A kernel thunk by
 * LUID: it takes no lock of the HIP runtime's. -1 when the kernel does not answer. */
int64_t d3dkmt_local_resident(uint64_t luid) {
    LUID l;
    l.LowPart = (DWORD)luid;
    l.HighPart = (LONG)(uint32_t)(luid >> 32);
    D3DKMT_QUERYSTATISTICS q;
    std::memset(&q, 0, sizeof q);
    q.Type = D3DKMT_QUERYSTATISTICS_ADAPTER;
    q.AdapterLuid = l;
    if (D3DKMTQueryStatistics(&q) != 0) return -1;
    const ULONG n = q.QueryResult.AdapterInformation.NbSegments;
    int64_t sum = 0;
    bool any = false;
    for (ULONG i = 0; i < n; ++i) {
        D3DKMT_QUERYSTATISTICS s;
        std::memset(&s, 0, sizeof s);
        s.Type = D3DKMT_QUERYSTATISTICS_SEGMENT;
        s.AdapterLuid = l;
        s.QuerySegment.SegmentId = i;
        if (D3DKMTQueryStatistics(&s) != 0) return -1;
        const D3DKMT_QUERYSTATISTICS_SEGMENT_INFORMATION& si = s.QueryResult.SegmentInformation;
        if (si.Aperture) continue;
#if (DXGKDDI_INTERFACE_VERSION >= DXGKDDI_INTERFACE_VERSION_WDDM2_9)
        if (si.SegmentProperties.SystemMemory) continue;   /* an integrated GPU's carve-out of RAM */
#endif
        sum += (int64_t)si.BytesResident;
        any = true;
    }
    return any ? sum : -1;
}

/* The card's user-mode driver version as DXGI reports it, packed a.b.c.d as four 16-bit fields
 * from the top (so packed versions compare as the versions do), or 0. */
uint64_t driver_version(int dev) {
    IDXGIAdapter3* a = adapter_for(dev, true);
    LARGE_INTEGER v{};
    if (!a || FAILED(observed_dxgi(a->CheckInterfaceSupport(__uuidof(IDXGIDevice), &v)))) return 0;
    return (uint64_t)v.QuadPart;
}

/* TheRock#7221: drivers before 32.0.32015.2008 (Adrenalin 26.9.2) park an idle card's VRAM in
 * system memory. Brilliance 0.2.2 kept such cards awake with a fill every second; that keep-alive
 * is NOT carried into this port (retired). An older driver is named
 * once instead, so the cause of a slow first request after idling is on record. */
constexpr uint64_t kVramKeptFrom = (32ull << 48) | (0ull << 32) | (32015ull << 16) | 2008ull;

void check_driver(int dev) {
    static std::atomic<uint64_t> told{0};
    if (dev < 0 || dev >= kMaxDev || (told.fetch_or(1ull << dev) >> dev) & 1) return;
    const uint64_t v = driver_version(dev);
    if (v == 0 || v >= kVramKeptFrom) return;
    RAD_WARN("device: card %d's driver %u.%u.%u.%u parks an idle card's VRAM in system memory "
             "(TheRock#7221, fixed in 32.0.32015.2008, Adrenalin 26.9.2); this build does not keep "
             "cards awake, so the first request after an idle spell waits for it to come back. "
             "Update the AMD driver", dev, (unsigned)(v >> 48), (unsigned)(v >> 32) & 0xffff,
             (unsigned)(v >> 16) & 0xffff, (unsigned)v & 0xffff);
}

/* THE ROOM CHECK. The AQL backend refuses an allocation the driver has no room for before the
 * runtime is asked (aql.cpp, card_has_room); this does the same against the smaller of HIP's free
 * figure (for the current card only: hipMemGetInfo answers for no other) and the DXGI budget
 * room. `what` names the call refused.
 *
 * UNKNOWN AND FULL ARE DIFFERENT ANSWERS. A card neither HIP nor DXGI will describe is let through,
 * as the AQL backend lets it through. A DXGI room at or below zero is not unknown: the process is
 * already past its budget and WDDM is paging some of it now, so anything more is refused whatever
 * HIP's own figure says. */
bool card_has_room(int dev, int64_t bytes, const char* what) {
    int cur = -1;
    if (const auto rc = observed("room_get", hipGetDevice(&cur)); rc != hipSuccess) {
        hip_fail(rc, "hipGetDevice before memory budget check");
        return false;
    }
    int64_t avail = -1;   /* -1: no source could say */
    size_t fr = 0, tot = 0;
    if (cur == dev) {
        const auto rc = observed("room_meminfo", hipMemGetInfo(&fr, &tot));
        if (rc == hipSuccess) avail = (int64_t)fr;
        else if (monitor::fatal_hip(static_cast<int>(rc))) {
            hip_fail(rc, "hipMemGetInfo before allocation");
            return false;
        } else clear_sticky(rc);
    }
    int64_t budget = 0, usage = 0;
    const bool dx = dxgi_local(dev, &budget, &usage, true) && budget > 0;
    if (dx) {
        const int64_t room = budget - usage;
        if (room <= 0) {
            device_set_error("%s(%s) on card %d: this process already uses %s of the %s video-memory "
                             "budget Windows gives it on that card, so WDDM is already paging part of "
                             "it to system memory. Anything more would be paged too, without an "
                             "error, so the allocation is refused instead",
                             what, humanb(bytes).c_str(), dev, humanb(usage).c_str(),
                             humanb(budget).c_str());
            return false;
        }
        if (avail < 0 || room < avail) avail = room;
    }
    if (avail < 0) return true;
    constexpr int64_t kUnit = (int64_t)2 << 20;
    const int64_t need = (bytes + kUnit - 1) / kUnit * kUnit;
    if (need <= avail) return true;
    /* Brilliance (issue #1): the figure that clears it. The start plans the card less the headroom,
     * so raising memory.gpu-headroom-mib by the shortfall (or lowering memory.gpu-memory-mib by as
     * much) leaves this allocation its room; more may be taken later, hence "at least". With
     * several cards, this card's own reserve (memory.card-headroom-mib) does the same without
     * taking the room from the others (per-card-vram). */
    const long long short_mib = (long long)((need - avail + ((int64_t)1 << 20) - 1) >> 20);
    device_set_error("%s(%s) on card %d: the driver has %s left to give on it; this process already "
                     "uses %s of it. Windows would page the rest to system memory without an error, "
                     "so the allocation is refused instead. Memory another process took after the "
                     "VRAM budget was measured is the usual cause, and a card that also drives a "
                     "display or runs other GPU applications loses the most. Raise "
                     "memory.gpu-headroom-mib by at least %lld MiB (or lower memory.gpu-memory-mib "
                     "by as much): the plan gives the card up one for one, on every card. With "
                     "several cards, raise only this card's reserve by as much instead, "
                     "memory.card-headroom-mib: {%d: MiB}; the other cards keep theirs",
                     what, humanb(bytes).c_str(), dev, humanb(avail).c_str(),
                     dx ? humanb(usage).c_str() : "an unknown amount", short_mib, dev);
    return false;
}

/* ------------------------------------------------------------------ the pinned-memory limit
 *
 * EVERY PIN COUNTS ONCE FOR EVERY DEVICE THE PROCESS SEES. A portable hipHostMalloc is mapped onto
 * every visible device, and what Windows lets one process pin is the adapter's shared-memory budget
 * (DXGI's non-local segment group, about half to 80% of RAM) divided by that number of devices.
 * Measured by Brilliance 0.2.2 on a 99.7 GiB budget: two R9700s 50 GiB pinned and read, 51 hung;
 * with the integrated GPU visible too 32 read, 33 hung; one card 96 read. PAST IT NOTHING FAILS:
 * the pin succeeds and the first GPU operation after it blocks for good. So the allocation that
 * would cross the line is refused here, by name, before HIP is asked. The ceiling is the tested
 * driver's; another driver may move it.
 *
 * One account for the process (pin_ledger.h), held under one lock: pins are made at start-up and by
 * the pools, never on the step path. The margin is what the limit leaves for HIP's own pins and a
 * kernel library's (libr4d's collectives' mailboxes, which pin through HIP directly). Radiance 2.1's
 * plugin ABI has no hook for a library to report those, so they are covered by the margin alone;
 * the ledger's library side stays at zero until such a hook exists (Brilliance 0.2.2 had one,
 * rad_kernel_pin_hooks, outside the upstream ABI). */
constexpr int64_t kPinMargin = kPinMarginBytes;   /* core/device/pin_cap.h, shared with the PPC advisor */
static_assert(kPinMargin == hb::Policy{}.pin_margin);

struct PinLimit {
    hb::Snapshot machine;
    int64_t limit = -1;
    bool    from_env = false;
    bool    read = false;
};
std::mutex g_pin_mu;
PinLedger  g_pins{ 0, 0, kPinMargin };
PinLimit   g_pin;

/* Read once, under g_pin_mu: the figure the OS states at start, not one that moves with memory
 * pressure. */
const PinLimit& pin_limit_locked() {
    if (g_pin.read) return g_pin;
    g_pin.read = true;
    int devices = 0;
    if (!hip_ok("pin_count", hipGetDeviceCount(&devices))) devices = 0;
    std::vector<int64_t> budgets;
    for (int device = 0; device < devices; ++device) budgets.push_back(shared_budget(device));
    const char* override_gib = std::getenv("BRILLIANCE_PIN_LIMIT_GIB");
    g_pin.machine = hb::probe(devices, devices, budgets, override_gib);
    const auto& machine = g_pin.machine;
    const auto shared = hb::to_legacy_cap(machine.shared_budget);
    const auto cap = hb::budget(machine, {}).proc_pin_cap;
    g_pin.limit = hb::to_legacy_cap(cap);
    if (g_pin.limit < 0 && machine.pin_override > 0) g_pin.limit = machine.pin_override;
    g_pin.from_env = machine.pin_override > 0 && machine.pin_override == g_pin.limit;
    if (machine.pin_override_invalid)
        RAD_WARN("device: BRILLIANCE_PIN_LIMIT_GIB=%s is not a whole number of GiB above 0; it is "
                 "ignored", override_gib);
    if (machine.pin_override > 0 && machine.pin_override > g_pin.limit)
        RAD_WARN("device: BRILLIANCE_PIN_LIMIT_GIB=%s asks for more than Windows lets this process "
                 "pin: %s, the %s shared-memory budget / %d device(s) - %s. Past that budget a pin "
                 "does not fail; the next GPU operation hangs. Using %s: the variable can only "
                 "lower the limit",
                 override_gib, humanb(g_pin.limit).c_str(), humanb(shared).c_str(), devices, humanb(kPinMargin).c_str(),
                 humanb(g_pin.limit).c_str());
    RAD_INFO("device: this process may pin %s of host memory: %s%s shared-memory budget / %d "
             "device(s) - %s for HIP's and the kernel libraries' own pins",
             g_pin.limit >= 0 ? humanb(g_pin.limit).c_str() : "an unknown amount",
             g_pin.from_env ? "BRILLIANCE_PIN_LIMIT_GIB; otherwise the " : "the ",
             humanb(shared).c_str(), devices, humanb(kPinMargin).c_str());
    if (g_pin.limit == 0)
        RAD_WARN("device: the %s shared-memory budget / %d device(s) leaves nothing above the %s "
                 "margin, so this process may pin no host memory: every pinned pool, table and "
                 "staging window is refused, and the plan's host admission refuses them first. "
                 "Hide the devices this process does not use (HIP_VISIBLE_DEVICES), or add RAM",
                 humanb(shared).c_str(), devices, humanb(kPinMargin).c_str());
    /* Brilliance (issue #1): a job object's memory limit caps commit, and WDDM charges VRAM to
     * commit, so it caps the cards' pools as well as the pins. Engine::plan checks the plan
     * against it; this says it is there. */
    if (const JobMemoryLimit j = os::job_memory_limit(); j.binding() >= 0)
        RAD_WARN("device: this process runs in a Windows job object that limits its committed "
                 "memory: %s. WDDM charges VRAM allocated with hipMalloc (every pool when more "
                 "than one card is visible) to commit too, so the limit can cover the cards' pools "
                 "as well as the pinned and ordinary memory",
                 job_limit_which(j).c_str());
    else if (j.unknown)
        RAD_WARN("device: %s; the host memory checks refuse until it can be read",
                 job_limit_unknown_text(j).c_str());
    return g_pin;
}

/* Takes `bytes` of the limit for a pin about to be made, or refuses it. The reservation comes
 * first so two ranks pinning at once cannot both pass on the same room; a failed pin gives it
 * back (unpin). */
bool pin_reserve(int64_t bytes) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    const auto& limit = pin_limit_locked();
    auto machine = limit.machine;
    machine.ram_avail = hb::reading(os::mem_info().avail);
    std::string job_error;
    const auto verdict = g_pins.reserve_engine(machine, bytes, [&] {
        return ppc::job_pin_reserve(bytes, &job_error) == RAD_OK;
    });
    if (verdict.ok) {
        if (!verdict.text.empty()) RAD_WARN("device: %s", verdict.text.c_str());
        return true;
    }
    const auto* reason = hb::reason_code(verdict.why);
    if (verdict.why == hb::Reason::PhysicalNow) {
        device_set_error("rad_dev_alloc(%s pinned) [%s]: only %s of RAM is available now, and a pin "
                         "stays resident, so it would page other memory out to fit (with %s kept "
                         "free); past that the next GPU operation can hang instead of failing, so "
                         "the pin is refused. Another process may have taken the memory since this "
                         "one planned its pins: start one large model at a time, or lower "
                         "--host-pool-mib",
                         humanb(bytes).c_str(), reason, humanb(machine.ram_avail.v).c_str(),
                         humanb(kPinPhysReserve).c_str());
    } else if (verdict.why == hb::Reason::JobPinLimit) {
        device_set_error("rad_dev_alloc(%s pinned) [%s]: process-per-card: %s. Lower --host-pool-mib, or "
                         "raise ppc-pin-limit-gib (never above what the ranks may pin)",
                         humanb(bytes).c_str(), reason, job_error.c_str());
    } else if (verdict.why == hb::Reason::ProcPinCap || verdict.why == hb::Reason::PinOverride) {
        device_set_error("rad_dev_alloc(%s pinned) [%s]: this process already pins %s, and Windows lets a "
                         "process pin about %s for its cards. Past that the next GPU operation hangs "
                         "instead of failing, so the pin is refused. %s",
                         humanb(bytes).c_str(), reason, humanb(g_pins.charged()).c_str(),
                         humanb(limit.limit).c_str(), verdict.text.c_str());
    } else {
        device_set_error("rad_dev_alloc(%s pinned) [%s]: %s", humanb(bytes).c_str(), reason, verdict.text.c_str());
    }
    return false;
}

void unpin(int64_t bytes) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    g_pins.release_engine(bytes);
    ppc::job_pin_release(bytes);   /* Brilliance, PPC-1: nothing outside a job */
}

/* ------------------------------------------------------------------ memory
 *
 * Pinned host memory is hipHostMalloc, portable (every device sees it) and mapped (a kernel reads
 * it in place at the same address). Coherent by default: the Linux backend's pinned pools are
 * fine-grained, and the host-mailbox all-reduce and the zero-copy expert reads were measured against
 * that. BRILLIANCE_PINNED_COHERENT=0 asks for non-coherent memory once a measurement says a pool the
 * device only reads is cheaper so. RAD_MEM_HOST_PINNED and RAD_MEM_HOST_MAPPED are the same memory
 * here: on HIP a mapped pin's device pointer is its host pointer. */
namespace capture {   /* the stall capture's allocation notes, below the streams */
void note_alloc(void* p);
void forget(void* p);
}

/* `readonly`: rad_dev_alloc_host_readonly's pinned memory, non-coherent whatever
 * BRILLIANCE_PINNED_COHERENT says (n_alloc_host_readonly, below). */
void* n_alloc_raw(int64_t bytes, int kind, bool readonly) {
    if (bytes <= 0) {
        device_set_error("rad_dev_alloc(%lld): size must be positive", (long long)bytes);
        return nullptr;
    }
    void* p = nullptr;
    hipError_t e = hipSuccess;
    switch (kind) {
        case RAD_MEM_DEVICE: {
            int dev = 0;
            if (const auto rc = observed("alloc_get", hipGetDevice(&dev)); rc != hipSuccess) {
                hip_fail(rc, "hipGetDevice before allocation");
                return nullptr;
            }
            if (!card_has_room(dev, bytes, "rad_dev_alloc")) return nullptr;
            e = hipMalloc(&p, (size_t)bytes);
            (void)observed("device_alloc", e);
            break;
        }
        case RAD_MEM_HOST_PINNED:
        case RAD_MEM_HOST_MAPPED: {
            if (!pin_reserve(bytes)) {
                pin_outcome = PinOutcome::Refused;
                return nullptr;
            }
            const unsigned coh = !readonly && env_on("BRILLIANCE_PINNED_COHERENT", true)
                                     ? hipHostMallocCoherent
                                     : hipHostMallocNonCoherent;
            e = hipHostMalloc(&p, (size_t)bytes, hipHostMallocPortable | hipHostMallocMapped | coh);
            (void)observed("host_alloc", e);
            if (e == hipErrorOutOfMemory) pin_outcome = PinOutcome::Refused;
            if (e != hipSuccess || !p) unpin(bytes);
            break;
        }
        case RAD_MEM_HOST:
            /* Pageable, page-aligned so the same buffer can be an unbuffered-I/O target. */
            p = os::aligned_alloc(4096, (size_t)((bytes + 4095) / 4096 * 4096));
            if (!p) e = hipErrorOutOfMemory;
            break;
        default:
            device_set_error("rad_dev_alloc: unknown memory kind %d", kind);
            return nullptr;
    }
    if (e != hipSuccess || !p) {
        if (e == hipSuccess) monitor::report("alloc_null", RAD_E_NOMEM);
        hip_fail(e == hipSuccess ? hipErrorOutOfMemory : e, "rad_dev_alloc");
        /* Brilliance (issue #1): the room check above passed, so the card had room. What else
         * refuses VRAM on Windows is commit, which WDDM charges with it, or a job object's memory
         * limit on commit. Say both. */
        if (kind == RAD_MEM_DEVICE) {
            const os::MemInfo mi = os::mem_info();
            const std::string job = job_limit_note(os::job_memory_limit());
            const bool commit = mi.commit_avail >= 0 && mi.commit_avail < bytes;
            device_set_error("rad_dev_alloc(%s): %s, though the card had room for it. Now %s of "
                             "commit is available (RAM + page file, %s in all), which WDDM charges "
                             "this process's VRAM to%s%s%s",
                             humanb(bytes).c_str(),
                             hipGetErrorString(e == hipSuccess ? hipErrorOutOfMemory : e),
                             humanb(mi.commit_avail).c_str(), humanb(mi.commit_limit).c_str(),
                             commit ? ": commit is what ran short; a larger page file raises it" : "",
                             job.empty() ? "" : ". ", job.c_str());
        }
        /* Within the pin limit a pin still needs two things free at the moment: physical memory,
         * since it stays resident, and COMMIT (RAM plus page file), which WDDM also charges with
         * this process's VRAM. The message says which ran short. */
        if (kind == RAD_MEM_HOST_PINNED || kind == RAD_MEM_HOST_MAPPED) {
            const os::MemInfo mi = os::mem_info();
            const bool commit = mi.commit_avail >= 0 && mi.commit_avail < bytes;
            device_set_error("rad_dev_alloc(%s pinned): %s. Now %s of RAM is available and %s of "
                             "commit (RAM + page file, %s in all, which this process's VRAM is "
                             "charged to as well)%s",
                             humanb(bytes).c_str(),
                             hipGetErrorString(e == hipSuccess ? hipErrorOutOfMemory : e),
                             humanb(mi.avail).c_str(), humanb(mi.commit_avail).c_str(),
                             humanb(mi.commit_limit).c_str(),
                             commit ? ": commit is what ran short; a larger page file raises it" : "");
            if (const std::string job = job_limit_note(os::job_memory_limit()); !job.empty())
                device_set_error("%s. %s", rad_dev_last_error(), job.c_str());
        }
        return nullptr;
    }
    return p;
}

void* n_alloc_as(int64_t bytes, int kind, bool readonly) {
    void* p = n_alloc_raw(bytes, kind, readonly);
    if (!p) return nullptr;
    rec_add(p, bytes, kind);
    if (kind == RAD_MEM_HOST_PINNED || kind == RAD_MEM_HOST_MAPPED) capture::note_alloc(p);
    return p;
}

void* n_alloc(int64_t bytes, int kind) { return n_alloc_as(bytes, kind, false); }

/* Brilliance (0.4.0, GitHub #5): rad_dev_alloc_host_readonly. Pinned and mapped like any
 * RAD_MEM_HOST_MAPPED allocation, inside the same pin accounting and freed by n_free as one, but
 * non-coherent: the cards read it without snooping the host's caches. Safe only for memory the host
 * finishes writing before the kernels that read it are queued and that nothing writes while they
 * run (a static plan's expert pools; core/mem/pools.h). The mailboxes, stream control words,
 * staging rings, done flags and every other pin keep the kind n_alloc gives them. */
void* n_alloc_host_readonly(int64_t bytes) { return n_alloc_as(bytes, RAD_MEM_HOST_MAPPED, true); }

enum class ViewFree { NotAView, Released, Failed };
ViewFree unmap_file(void* p);   /* map_file's free, below */

void n_free(void* p, int kind) {
    if (!p) return;
    Rec r{};
    if (!rec_take(p, &r)) {
        monitor::report("free_unknown", RAD_E_INVAL);
        RAD_WARN("rad_dev_free(%p, kind=%d): not an allocation of the device layer; leaked rather "
                 "than freed with the wrong allocator", p, kind);
        return;
    }
    /* Freed by what it is, which the record knows; the caller's kind is only checked. */
    if (r.kind != kind) {
        monitor::report("free_kind", RAD_E_INVAL);
        RAD_WARN("rad_dev_free(%p): freed as kind %d, allocated as kind %d", p, kind, r.kind);
    }
    switch (r.kind) {
        case RAD_MEM_DEVICE:      HIP_NOTE("device_free", hipFree(p)); break;
        case RAD_MEM_HOST_PINNED:
        case RAD_MEM_HOST_MAPPED:
            capture::forget(p);
            {
                /* The account follows what was released (pin_snapshot.h, pin_free_end): a view
                 * that could not be unregistered or unmapped keeps its charge, and a checked
                 * release is Released for a view as for a pin. */
                PinFree how;
                switch (unmap_file(p)) {
                    case ViewFree::Released: how = PinFree::ViewReleased; break;
                    case ViewFree::Failed:   how = PinFree::ViewFailed; break;
                    default:
                        if (pin_outcome == PinOutcome::CheckingRelease) {
                            how = hip_ok("host_free", hipHostFree(p)) ? PinFree::HostFreed
                                                                      : PinFree::HostFreeFailed;
                        } else {
                            HIP_NOTE("host_free", hipHostFree(p));
                            how = PinFree::HostFreed;   /* unchecked: logged, the charge released */
                        }
                        break;
                }
                const PinFreeEnd end = pin_free_end(how, pin_outcome);
                pin_outcome = end.outcome;
                if (end.uncharge) unpin(r.bytes);
            }
            break;
        case RAD_MEM_HOST:        os::aligned_free(p); break;
        default: monitor::report("free_unknown_kind", RAD_E_INVAL); break;
    }
}

/* ------------------------------------------------------------------ map_file
 *
 * [foff, foff + bytes) of a CRT descriptor's file, mapped shared and pinned for every card, as
 * core/device/device.h states the contract: a view of the file's own section (MapViewOfFile), then
 * hipHostRegister, portable and mapped, which locks the view's pages in place. UNLIKE A hipHostMalloc
 * PIN, A REGISTERED VIEW HAS ITS OWN DEVICE ADDRESS on Windows (measured 2026-11-17: the view at
 * 0x209e1e60000, the cards' at 0x20ac00000), where Linux's contract has one address. The engine
 * already asks: the n-gram gather reads rad_dev_device_ptr of the copy (Engine::copy_table's caller
 * in engine_bringup.cpp), and copies take either address. It counts against the pin limit like any
 * pin. Freed by rad_dev_free(p, RAD_MEM_HOST_MAPPED): unregistered, unmapped,
 * the file left alone. For --ngram-placement ram=DIR (core/format/table_share.h), where engines in
 * other processes map the same file. */
struct FileMap { HANDLE section; };
std::mutex                 g_fmap_mu;
std::map<uintptr_t, FileMap> g_fmaps;

/* NotAView: `p` is not a view of map_file or map_shared (a hipHostMalloc pin). Released: the view
 * is unregistered and unmapped. Failed: HIP would not unregister it, or Windows would not unmap it;
 * the caller keeps its pin charge. A view HIP still holds registered stays mapped, with its section
 * and its entry here: the cards may still reach its pages, so nothing is taken from under them. */
ViewFree unmap_file(void* p) {
    FileMap f{};
    {
        std::lock_guard<std::mutex> lk(g_fmap_mu);
        auto it = g_fmaps.find((uintptr_t)p);
        if (it == g_fmaps.end()) return ViewFree::NotAView;
        f = it->second;
    }
    if (const hipError_t e = observed("host_unregister", hipHostUnregister(p)); e != hipSuccess) {
        clear_sticky(e);
        RAD_WARN("rad_dev_free(%p): hipHostUnregister: %s; the view stays mapped and its pin "
                 "charge is kept", p, hipGetErrorString(e));
        return ViewFree::Failed;
    }
    {
        std::lock_guard<std::mutex> lk(g_fmap_mu);
        g_fmaps.erase((uintptr_t)p);
    }
    bool unmapped = true;
    if (!UnmapViewOfFile(p)) {
        const DWORD error = GetLastError();
        unmapped = false;
        monitor::report("file_unmap", RAD_E_DEVICE);
        RAD_WARN("rad_dev_free(%p): UnmapViewOfFile failed (error %lu); its pin charge is kept", p,
                 error);
    }
    if (!CloseHandle(f.section)) monitor::report("file_close", RAD_E_DEVICE);
    return unmapped ? ViewFree::Released : ViewFree::Failed;
}

void* n_map_file(int fd, int64_t foff, int64_t bytes) {
    if (fd < 0 || foff < 0 || bytes <= 0) {
        device_set_error("rad_dev_map_file(%d, %lld, %lld): a file, a non-negative offset and a "
                         "positive size are needed", fd, (long long)foff, (long long)bytes);
        return nullptr;
    }
    const HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) {
        device_set_error("rad_dev_map_file: descriptor %d is not an open file", fd);
        return nullptr;
    }
    const int64_t len = (bytes + 4095) / 4096 * 4096;
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(h, &size) || size.QuadPart < foff + bytes) {
        device_set_error("rad_dev_map_file(%s at +%s): the file holds %s, short of the range",
                         humanb(bytes).c_str(), humanb(foff).c_str(), humanb(size.QuadPart).c_str());
        return nullptr;
    }
    const HANDLE sec = CreateFileMappingW(h, nullptr, PAGE_READWRITE, 0, 0, nullptr);
    if (!sec) {
        device_set_error("rad_dev_map_file(%s): CreateFileMapping failed (error %lu)",
                         humanb(bytes).c_str(), GetLastError());
        return nullptr;
    }
    ULARGE_INTEGER off;
    off.QuadPart = (uint64_t)foff;
    void* p = MapViewOfFile(sec, FILE_MAP_READ | FILE_MAP_WRITE, off.HighPart, off.LowPart, (SIZE_T)bytes);
    if (!p) {
        device_set_error("rad_dev_map_file(%s at +%s): MapViewOfFile failed (error %lu)",
                         humanb(bytes).c_str(), humanb(foff).c_str(), GetLastError());
        if (!CloseHandle(sec)) monitor::report("map_close", RAD_E_DEVICE);
        return nullptr;
    }
    auto undo = [&] {
        if (!UnmapViewOfFile(p)) monitor::report("map_unmap", RAD_E_DEVICE);
        if (!CloseHandle(sec)) monitor::report("map_close", RAD_E_DEVICE);
    };
    if (!pin_reserve(len)) {
        undo();
        return nullptr;
    }
    hipError_t e = hipHostRegister(p, (size_t)len, hipHostRegisterPortable | hipHostRegisterMapped);
    if (e != hipSuccess) {
        (void)observed("file_register", e);
        clear_sticky(e);
        device_set_error("rad_dev_map_file(%s): hipHostRegister of the file's view: %s",
                         humanb(bytes).c_str(), hipGetErrorString(e));
        unpin(len);
        undo();
        return nullptr;
    }
    void* dp = nullptr;
    e = hipHostGetDevicePointer(&dp, p, 0);
    if (e != hipSuccess || !dp) {
        if (e == hipSuccess) monitor::report("file_ptr_null", RAD_E_INVAL);
        (void)observed("file_device_ptr", e);
        clear_sticky(e);
        device_set_error("rad_dev_map_file(%s): the cards have no address for the file's view (%s)",
                         humanb(bytes).c_str(), hipGetErrorString(e == hipSuccess ? hipErrorInvalidValue : e));
        HIP_NOTE("map_unregister", hipHostUnregister(p));
        unpin(len);
        undo();
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(g_fmap_mu);
        g_fmaps[(uintptr_t)p] = FileMap{ sec };
    }
    rec_add(p, len, RAD_MEM_HOST_MAPPED, /*view=*/true);
    capture::note_alloc(p);
    return p;
}

/* ------------------------------------------------------------------ map_shared
 *
 * rad_dev_map_shared (Brilliance 0.4.2, the 2xTP2 pipeline prototype's row hand-off): the named
 * pagefile-backed section `name`, created at `bytes` when no process holds it, mapped and then
 * registered with HIP exactly as map_file registers a file's view (portable, mapped; the pages are
 * locked in place and count against the pin limit). Two processes that map one name each register
 * their own view, so each card copies straight into and out of the memory both see. The section
 * goes away with its last view. Freed by rad_dev_free(p, RAD_MEM_HOST_MAPPED) through unmap_file. */
void* n_map_shared(const char* name, int64_t bytes, int* created) {  // PP2XTP2: Brilliance
    if (created) *created = 0;
    if (!name || !*name || bytes <= 0) {
        device_set_error("rad_dev_map_shared: a name and a positive size are needed");
        return nullptr;
    }
    const int64_t len = (bytes + 4095) / 4096 * 4096;
    const int wn = MultiByteToWideChar(CP_UTF8, 0, name, -1, nullptr, 0);
    std::wstring w((size_t)(wn > 0 ? wn : 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, name, -1, &w[0], wn);
    const HANDLE sec = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                          (DWORD)((uint64_t)len >> 32), (DWORD)((uint64_t)len & 0xffffffffu),
                                          w.c_str());
    const DWORD made = GetLastError();
    if (!sec) {
        device_set_error("rad_dev_map_shared(%s, %s): CreateFileMapping failed (error %lu)", name,
                         humanb(bytes).c_str(), made);
        return nullptr;
    }
    void* p = MapViewOfFile(sec, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, (SIZE_T)len);
    if (!p) {
        device_set_error("rad_dev_map_shared(%s, %s): MapViewOfFile failed (error %lu): another "
                         "process may have made it smaller", name, humanb(bytes).c_str(), GetLastError());
        if (!CloseHandle(sec)) monitor::report("map_close", RAD_E_DEVICE);
        return nullptr;
    }
    auto undo = [&] {
        if (!UnmapViewOfFile(p)) monitor::report("map_unmap", RAD_E_DEVICE);
        if (!CloseHandle(sec)) monitor::report("map_close", RAD_E_DEVICE);
    };
    if (!pin_reserve(len)) {
        undo();
        return nullptr;
    }
    hipError_t e = hipHostRegister(p, (size_t)len, hipHostRegisterPortable | hipHostRegisterMapped);
    if (e != hipSuccess) {
        (void)observed("shared_register", e);
        clear_sticky(e);
        device_set_error("rad_dev_map_shared(%s, %s): hipHostRegister of the section's view: %s",
                         name, humanb(bytes).c_str(), hipGetErrorString(e));
        unpin(len);
        undo();
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(g_fmap_mu);
        g_fmaps[(uintptr_t)p] = FileMap{ sec };
    }
    rec_add(p, len, RAD_MEM_HOST_MAPPED, /*view=*/true);
    capture::note_alloc(p);
    if (created) *created = made != ERROR_ALREADY_EXISTS ? 1 : 0;
    return p;
}

/* hip.cpp's queries can fail harmlessly (a pointer HIP never saw); their answers are final, so
 * the sticky error they leave is cleared. */
void* n_host_ptr(void* p) {
    void* r = brt_hip::d_host_ptr(p);
    clear_sticky(hipSuccess, HipUse::Pointer);
    return r;
}

void* n_device_ptr(void* p) {
    void* r = brt_hip::d_device_ptr(p);
    clear_sticky(hipSuccess, HipUse::Pointer);
    return r;
}

/* ------------------------------------------------------------------ the stall watch
 *
 * dev_stuck_ms for this backend. The AQL backend watches its queues' read indices; HIP hides its
 * queues, so here progress is what the host sees of the device: a blocking wait (stream or event
 * synchronize) that returns, an event query that finds its work done, or a stream's progress
 * beacon that moved (namespace beacon below; the decisions are win/device/stall_watch.h's, which
 * win/tests/stall_watch_test.cpp drives). While some wait is
 * blocked and nothing has made progress for kStallMs, the device is stalled: stuck_ms is the time
 * since the last progress (/health answers 503 past the server's limit), and the verdict is logged
 * once a stall by a watcher thread, since the waiting thread is inside the driver.
 *
 * THE PROCESS IS NOT ENDED ON WINDOWS (scheduler.stuck-exit is reported, not acted on). Reviewed
 * for the port: Windows' own timeout detection and recovery (TDR) resets a GPU that stops
 * answering, and the runtime then fails the waits instead of hanging; and ending a process with
 * work on a card is what took the driver down under Brilliance 0.2.2 (2026-11-08). So the stall is
 * named and /health reports it; a supervisor or a person decides. */
/* THE LIVE STREAMS, for the stall watch's kick below: every stream this backend made, with its card
 * (the HIP index this process sees) and the order it was made in, which is all a log line can name
 * a stream by. */
namespace reload = ::brl::brt::card_stall::detail;
namespace streams {
constexpr int kFrames = 6;
struct Info {
    int      card = -1;
    uint64_t seq = 0;
    bool     high = false;
    void*    made_at[kFrames] = {};   /* the creator's return addresses, innermost first */
};
struct Live : Info {
    reload::KickUsers users;   /* stays in the map, never copied into an Info snapshot */
};
struct State {
    std::mutex                  mu;
    std::condition_variable     idle;
    std::map<hipStream_t, Live> live;
    uint64_t                    next_seq = 0;
};
State& state() {
    static auto* const s = new State;
    return *s;
}

void add(hipStream_t s, bool high) {
    int card = -1;
    (void)hip_ok("stream_get", hipGetDevice(&card));
    Info in;
    in.card = card;
    in.high = high;
    /* Skips this function and n_stream_create; the dispatch layer and its caller follow. */
    (void)CaptureStackBackTrace(2, kFrames, in.made_at, nullptr);
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.mu);
    in.seq = ++st.next_seq;
    st.live[s] = Live{in, {}};
}

/* " module+0xoffset" for each frame, the form win/tools/stacks/resolve-stacks.py names. */
std::string where(void* const* pcs, int n) {
    std::string out;
    for (int i = 0; i < n && pcs[i]; ++i) {
        HMODULE m = nullptr;
        char path[MAX_PATH] = {};
        char b[MAX_PATH + 32];
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                   GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               (LPCSTR)pcs[i], &m) &&
            GetModuleFileNameA(m, path, sizeof path)) {
            const char* base = std::strrchr(path, '\\');
            std::snprintf(b, sizeof b, " %s+0x%llx", base ? base + 1 : path,
                          (unsigned long long)((uintptr_t)pcs[i] - (uintptr_t)m));
        } else {
            std::snprintf(b, sizeof b, " %p", pcs[i]);
        }
        out += b;
    }
    return out;
}

void remove(hipStream_t s) {
    auto& st = state();
    std::unique_lock<std::mutex> lock(st.mu);
    const auto it = st.live.find(s);
    if (it == st.live.end()) return;
    /* No borrowers means we can erase under this same lock. Otherwise keep
     * the node stable until the last kick lets go, before any HIP teardown. */
    if (it->second.users.count) it->second.users.drain(lock, st.idle);
    st.live.erase(it);
}
}  // namespace streams

/* THE STALL CAPTURE (BRILLIANCE_STALL_CAPTURE=1; libr4d's cap_run, r4d_ar_entry.hip): at a stall,
 * libr4d looks for the bytes of a host-mailbox block that matches no check word in every pinned
 * host buffer the engine owns. Those are this backend's: the allocation record holds them all
 * (the expert pool, the KV host tier, the prefix cache's host storage, staging rings), and with the
 * capture on each pinned allocation also keeps its creator's return addresses, taken when it is
 * made (start-up and the pools, never the step path), so the capture can name it. At a stall the
 * list goes to libr4d before the dump (hand_over, from stall::kick). Off, nothing here runs but
 * one test per pinned allocation. */
namespace capture {
constexpr int kFrames = 8;
bool on() {
    static const bool v = env_on("BRILLIANCE_STALL_CAPTURE", false);
    return v;
}
struct State {
    std::mutex                              mu;
    std::map<uintptr_t, std::vector<void*>> made_at;
};
State& state() {
    static auto* const s = new State;
    return *s;
}

void note_alloc(void* p) {
    if (!on() || !p) return;
    std::vector<void*> f(kFrames, nullptr);
    /* Skips this function and n_alloc_as / n_map_file; n_alloc's wrapper (unless inlined), the
     * dispatch layer and its caller follow. */
    (void)CaptureStackBackTrace(2, kFrames, f.data(), nullptr);
    auto& cs = state();
    std::lock_guard<std::mutex> lk(cs.mu);
    cs.made_at[(uintptr_t)p] = std::move(f);
}

void forget(void* p) {
    if (!on() || !p) return;
    auto& cs = state();
    std::lock_guard<std::mutex> lk(cs.mu);
    cs.made_at.erase((uintptr_t)p);
}

void hand_over() {
    if (!on()) return;
    const transport::View hooks;
    const auto fn = hooks->capture;
    if (!fn) {
        RAD_WARN("device: stall capture: libr4d's r4d_win_capture_ranges is not available; its origin "
                 "search will cover the collectives' mailboxes only");
        return;
    }
    std::vector<long long> pairs;
    std::vector<std::string> labels;
    int64_t total = 0;
    {
        auto& rs = rec_state();
        auto& cs = state();
        std::shared_lock<std::shared_mutex> lk(rs.mu);
        std::lock_guard<std::mutex> lk2(cs.mu);
        for (const auto& r : rs.recs) {
            if (r.second.kind != RAD_MEM_HOST_PINNED && r.second.kind != RAD_MEM_HOST_MAPPED) continue;
            pairs.push_back((long long)r.first);
            pairs.push_back((long long)r.second.bytes);
            total += r.second.bytes;
            char b[160];
            std::snprintf(b, sizeof b, "pinned allocation %p (%s, %s), made at", (void*)r.first,
                          humanb(r.second.bytes).c_str(),
                          r.second.kind == RAD_MEM_HOST_PINNED ? "host-pinned" : "host-mapped");
            std::string l = b;
            auto w = cs.made_at.find(r.first);
            l += w != cs.made_at.end() ? streams::where(w->second.data(), (int)w->second.size()) : " (not noted)";
            labels.push_back(std::move(l));
        }
    }
    std::vector<const char*> lp;
    for (const std::string& l : labels) lp.push_back(l.c_str());
    fn(pairs.data(), lp.data(), (int)labels.size());
    RAD_WARN("device: stall capture: %zu pinned host allocation(s), %s in all, handed to libr4d's origin "
             "search", labels.size(), humanb(total).c_str());
}
}  // namespace capture

namespace slog {   /* the stream op log, below the events */
std::string dump_all();
void forget(const void* s);
std::string copy_overlaps();
}

/* THE COLLECTIVES' FAULT RECORDS (fix C1 stage 1; libr4d's r4d_ar_seq.h and r4d_ar_entry.hip). A
 * two-rank host mailbox's block that waited past its deadline (a push that arrived wrong, a flag that
 * never came) records a fault in pinned host memory and ends instead of spinning for ever. The
 * engine polls the records after every step (dev_coll_fault_poll) and logs counters when any moved
 * (from the stall watch's thread, never the step path). */
namespace mbox {

/* r4d_ar_mailbox_counters' entries (libr4d's R4D_AR_MB_COUNTERS): the two-rank host twins' 31, then
 * the four-rank host instances' (W1, the wide loud stop) from 31, then their exchange's (W2/W3, the
 * resend) from 53, then the coded two-shot's (W4) from 81. An older libr4d returns fewer. */
constexpr int kCounters = 87;

int counters(int64_t* out, int n) {
    const transport::View hooks;
    const auto fn = hooks->counters;
    if (!fn || !out || n <= 0) return 0;
    long long v[kCounters] = { 0 };
    const int k = fn(v, n < kCounters ? n : kCounters);
    for (int i = 0; i < k; ++i) out[i] = (int64_t)v[i];
    return k;
}

/* The four-rank half of the minute line (W1): a fault stops the engine, so the line is for the
 * late passes (a push that landed after its flag; harmless, but a link's health shows there first)
 * and for the faults of a run that kept going under injection. Counts are named by source rank, so a
 * rank whose link degrades (GPU 4 on its riser, design section 7) is not hidden in a total. */
void minute_wide(const int64_t* v, int k) {
    static int64_t last[kCounters] = { 0 };
    if (k < 53 || v[31] <= 0) return;
    bool moved = false;
    for (int i = 32; i < k && i < kCounters; ++i) moved = moved || v[i] != last[i];
    if (!moved) return;
    std::memcpy(last, v, sizeof last);
    if (k >= 81 && (v[53] | v[54] | v[55] | v[56])) {
        /* The exchange (W2/W3): a wrong or late block is resent, not stopped on, so this is where a
         * real one shows, named by the rank whose pushes failed and by collective. */
        RAD_WARN("r4d: four-rank host mailbox, since start: %lld block(s) resent (%lld request(s)), "
                 "%lld control re-store(s), %lld ack(s) never came; requests by source rank 0/1/2/3: "
                 "%lld/%lld/%lld/%lld; resends in hc_write %lld, gather_hc_write %lld, exact %lld, "
                 "gather %lld, two-shot %lld, coded two-shot %lld", (long long)v[54], (long long)v[53],
                 (long long)v[55], (long long)v[56], (long long)v[57], (long long)v[58],
                 (long long)v[59], (long long)v[60], (long long)v[62], (long long)v[66],
                 (long long)v[70], (long long)v[74], (long long)v[78], k >= 87 ? (long long)v[82] : 0LL);
    }
    char src[160] = "";
    std::snprintf(src, sizeof src, "by source rank 0/1/2/3: faults %lld/%lld/%lld/%lld, late "
                  "%lld/%lld/%lld/%lld", (long long)v[35], (long long)v[36], (long long)v[37],
                  (long long)v[38], (long long)v[39], (long long)v[40], (long long)v[41],
                  (long long)v[42]);
    char inj[96] = "";
    if (v[34] > 0) std::snprintf(inj, sizeof inj, "; %lld injection(s) that changed bytes", (long long)v[34]);
    RAD_WARN("r4d: four-rank host mailbox, since start over %lld instance(s): %lld fault(s), %lld late "
             "pass(es) (a push that landed after its flag); %s (faults in hc_write %lld, "
             "gather_hc_write %lld, exact %lld, gather %lld, two-shot %lld, coded two-shot %lld)%s",
             (long long)v[31], (long long)v[32], (long long)v[33], src, (long long)v[43],
             (long long)v[44], (long long)v[45], (long long)v[46], (long long)v[47],
             k >= 87 ? (long long)v[85] : 0LL, inj);
}

/* Once a minute, from the stall watch's thread: a line when any counter moved since the last. The
 * resend (fix C1 stages 2 to 4) makes a lost or misdirected line a counted resend instead of a
 * stop, so this line is where a real one shows, with the share of each collective other than
 * ar_hc_write that moved (ar_gather_hc_write, stage 3; the exact all-reduce and the all-gather,
 * stage 4; on tp-wire wht6, the wht6 all-reduce and the wht6 fused writes); under
 * BRILLIANCE_AR_INJECT it names the injections too. */
void minute() {
    static int64_t last[31] = { 0 };
    int64_t v[kCounters] = { 0 };
    const int k = counters(v, kCounters);
    minute_wide(v, k);
    if (k < 6 || v[0] <= 0) return;
    bool moved = false;
    for (int i = 1; i < 31; ++i) moved = moved || v[i] != last[i];
    if (!moved) return;
    std::memcpy(last, v, sizeof last);   /* the two-rank part, v[0..30] */
    char ghc[800] = "";
    static const struct { int at; const char* name; } kShare[] = {
        { 7, "ar_gather_hc_write" }, { 11, "ar_oneshot_2rank_exact" }, { 15, "ar_gather_2rank" },
        { 19, "ar_oneshot_2rank_wht6" }, { 23, "ar_hc_write (wht6)" },
        { 27, "ar_gather_hc_write (wht6)" } };
    size_t gl = 0;
    for (const auto& sh : kShare) {
        const int at = sh.at;
        if (k < at + 4 || !(v[at] | v[at + 1] | v[at + 2] | v[at + 3]) || gl >= sizeof ghc) continue;
        const int w = std::snprintf(ghc + gl, sizeof ghc - gl, " (in %s: %lld resent on %lld request(s), "
                                    "%lld re-stored, %lld ack(s) never came)", sh.name,
                                    (long long)v[at + 1], (long long)v[at], (long long)v[at + 2],
                                    (long long)v[at + 3]);
        if (w > 0) gl += (size_t)w;
    }
    char inj[96] = "";
    if (v[6] > 0) std::snprintf(inj, sizeof inj, "; %lld injected (BRILLIANCE_AR_INJECT)", (long long)v[6]);
    const char* what = (v[1] > 0 || v[3] > 0)
        ? "; GPU->host writes were lost or misdirected (SUPPORT.md, known issue 1)" : "";
    RAD_WARN("r4d: two-rank host mailbox, since start over %lld instance(s): %lld fault(s), %lld "
             "block(s) resent on %lld request(s), %lld control word(s) re-stored, %lld ack(s) "
             "never came%s%s%s", (long long)v[0], (long long)v[1], (long long)v[3], (long long)v[2],
             (long long)v[4], (long long)v[5], ghc, inj, what);
}
}  // namespace mbox

/* THE PROGRESS BEACONS (win/device/stall_watch.h): behind every BRILLIANCE_STALL_BEACONS-th op the
 * engine issues on a stream (default 64; 0 turns them off), the stream writes a fresh serial into
 * its own word of pinned host memory with hipStreamWriteValue64 -- the BRILLIANCE_SLOG_MARK=write
 * mechanism, a command processor write that makes HIP submit nothing -- and the stall watch reads
 * the words with a plain load. A step that keeps the card busy for many seconds (a 32K-token
 * prefill on one card) then shows the watch its progress, where before only the step's final wait
 * returning did, and the watch called it a stall.
 *
 * One pinned block for the process (portable, mapped, coherent: every card writes it, the host
 * sees each write), made with the first stream, never freed: kSlots words a cache line apart. A
 * stream takes a slot when it is made and gives it back when destroyed; a write still queued on a
 * destroyed stream lands in a slot another stream may hold, which reads as one reading of progress
 * at most. Past kSlots live streams, the rest have no beacon (said once). Cost: a lock and one
 * write every `every` ops; nothing on the ops between. */
namespace beacon {
constexpr int    kSlots = 64;
constexpr size_t kStride = 8;   /* uint64_t words: one slot a 64-byte line */
struct State {
    std::mutex                 mu;
    volatile uint64_t*         block = nullptr;
    bool                       failed = false;
    std::vector<int>           free_slots;
    std::map<hipStream_t, int> slot_of;
    std::atomic<uint64_t>      serial{0};
};
State& state() {
    static auto* const s = new State;
    return *s;
}

uint32_t every() {
    static const uint32_t v = [] {
        const char* e = std::getenv("BRILLIANCE_STALL_BEACONS");
        if (!e || !*e) return 64u;
        char* end = nullptr;
        const unsigned long n = std::strtoul(e, &end, 10);
        if (end == e || *end || n > 1000000ul) {
            RAD_WARN("device: BRILLIANCE_STALL_BEACONS=%s is not a whole number of ops (0 turns the "
                     "stall watch's beacons off); 64 is used", e);
            return 64u;
        }
        if (n == 0)
            RAD_WARN("device: the stall watch's progress beacons are off (BRILLIANCE_STALL_BEACONS=0): "
                     "a step that keeps a card busy past 5 s reads as a stall");
        return (uint32_t)n;
    }();
    return v;
}

/* A new stream's slot; the block is made with the first. */
void attach(hipStream_t s) {
    if (every() == 0) return;
    auto& bs = state();
    std::lock_guard<std::mutex> lk(bs.mu);
    if (!bs.block && !bs.failed) {
        void* p = nullptr;
        const hipError_t e = hipHostMalloc(&p, kSlots * kStride * sizeof(uint64_t),
                                           hipHostMallocPortable | hipHostMallocMapped |
                                               hipHostMallocCoherent);
        if (e != hipSuccess || !p) {
            if (e == hipSuccess) monitor::report("beacon_null", RAD_E_NOMEM);
            (void)observed("beacon_alloc", e);
            clear_sticky(e);
            bs.failed = true;
            RAD_WARN("device: the stall watch's progress beacons are off: their pinned block could "
                     "not be made (%s), so a step that keeps a card busy past 5 s reads as a stall",
                     hipGetErrorString(e));
            return;
        }
        std::memset(p, 0, kSlots * kStride * sizeof(uint64_t));
        bs.block = (volatile uint64_t*)p;
        for (int i = kSlots - 1; i >= 0; --i) bs.free_slots.push_back(i);
    }
    if (!bs.block) return;
    if (bs.free_slots.empty()) {
        static bool said = false;
        if (!said) {
            said = true;
            RAD_WARN("device: more than %d live streams: the ones past it have no stall-watch beacon",
                     kSlots);
        }
        return;
    }
    bs.slot_of[s] = bs.free_slots.back();
    bs.free_slots.pop_back();
}

void detach(hipStream_t s) {
    auto& bs = state();
    std::lock_guard<std::mutex> lk(bs.mu);
    const auto it = bs.slot_of.find(s);
    if (it == bs.slot_of.end()) return;
    bs.free_slots.push_back(it->second);
    bs.slot_of.erase(it);
}

/* Forward declarations for hip_tape so beacons and sync/query calls never issue forbidden HIP
 * runtime operations while a stream is actively capturing a HIP Graph. */
bool hip_tape_is_capturing();
void hip_tape_flush_capture();

/* An op the engine issued on `s` (brt_note_launch): a beacon behind every every()-th. */
void on_launch(hipStream_t s) {
    if (hip_tape_is_capturing()) return;
    static thread_local BeaconCadence cadence{ every(), 0 };
    if (!cadence.due()) return;
    auto& bs = state();
    volatile uint64_t* word = nullptr;
    {
        std::lock_guard<std::mutex> lk(bs.mu);
        const auto it = bs.slot_of.find(s);
        if (it == bs.slot_of.end()) return;
        word = bs.block + (size_t)it->second * kStride;
    }
    const uint64_t v = bs.serial.fetch_add(1, std::memory_order_relaxed) + 1;
    const hipError_t r = hipStreamWriteValue64(s, (void*)word, v, 0);
    if (r != hipSuccess) {
        (void)observed("beacon_write", r, HipUse::Optional);
        clear_sticky(r);
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            RAD_WARN("device: a stall-watch beacon could not go on its stream (%s); that stream's "
                     "long steps can read as a stall", hipGetErrorString(r));
    }
}

/* Every slot's word now, into out[kSlots]; 0 when there is no block. */
size_t read(uint64_t* out) {
    auto& bs = state();
    std::lock_guard<std::mutex> lk(bs.mu);
    if (!bs.block) return 0;
    for (int i = 0; i < kSlots; ++i) out[i] = bs.block[(size_t)i * kStride];
    return (size_t)kSlots;
}
}  // namespace beacon

namespace stall {
constexpr int64_t kStallMs = 5000;
struct State {
    std::mutex               mu;
    HipStallWatch            w{kStallMs};          /* under mu */
    reload::Reload           reload_test{w};       /* also under mu */
    reload::WorkerController workers{std::chrono::seconds(1)};
};
State& state() {
    static auto* const s = new State;
    return *s;
}

void stop_watcher() {
    state().workers.stop();
}

reload::WorkerController::RegisterStatus register_shutdown(void*) {
    if (!::brl::brt::runtime_detail::register_process_stop(&stop_watcher))
        return reload::WorkerController::RegisterStatus::Stopped;
    if (std::atexit(&stop_watcher) != 0)
        return reload::WorkerController::RegisterStatus::Failed;
    return reload::WorkerController::RegisterStatus::Ok;
}

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Windows scheduling nodes are independent. A busy copy node on one adapter
// cannot stand in for a quiet compute node on another. Only the watcher queries
// WDDM. A failing HIP call reads a cached snapshot and never waits on a query.
namespace packets {
using History = brl::brt::PacketHistory;
using Sample = brl::brt::PacketSample;
constexpr unsigned max_nodes = 32;
struct Card {
    uint64_t luid = 0;
    int bus = -1;
    unsigned nodes = 0;
    History history[max_nodes];
};
std::mutex mu;
std::unique_ptr<Card> cards[kMaxDev];
bool enabled() {
    static const bool on = env_on("BRILLIANCE_GPU_PACKETS", false);
    return on;
}

void sample() {
    if (!enabled()) return;
    for (int dev = 0; dev < kMaxDev; ++dev) {
        const uint64_t id = g_luid[dev].load(std::memory_order_acquire);
        if (!id) continue;
        const LUID luid{(DWORD)id, (LONG)(id >> 32)};
        D3DKMT_QUERYSTATISTICS adapter{};
        adapter.Type = D3DKMT_QUERYSTATISTICS_ADAPTER;
        adapter.AdapterLuid = luid;
        const ULONG n = D3DKMTQueryStatistics(&adapter) == 0 ?
                        adapter.QueryResult.AdapterInformation.NodeCount : 0;
        Sample samples[max_nodes]{};
        for (unsigned i = 0; i < n && i < max_nodes; ++i) {
            D3DKMT_QUERYSTATISTICS q{};
            q.Type = D3DKMT_QUERYSTATISTICS_PROCESS_NODE;
            q.AdapterLuid = luid;
            q.hProcess = GetCurrentProcess();
            q.QueryProcessNode.NodeId = i;
            if (D3DKMTQueryStatistics(&q) != 0) continue;
            const auto& stats = q.QueryResult.ProcessNodeInformation.PacketStatistics;
            auto& s = samples[i];
            static_assert(D3DKMT_QUERYSTATISTICS_QUEUE_PACKET_TYPE_MAX == Sample{}.queue.size());
            static_assert(D3DKMT_QUERYSTATISTICS_DMA_PACKET_TYPE_MAX == Sample{}.dma.size());
            for (size_t j = 0; j < s.queue.size(); ++j) s.queue[j] = stats.QueuePacket[j].PacketCompleted;
            for (size_t j = 0; j < s.dma.size(); ++j) s.dma[j] = stats.DmaPacket[j].PacketCompleted;
            s.ms = now_ms();
            s.valid = true;
        }
        std::lock_guard lock(mu);
        auto& c = cards[dev];
        if (!c) c.reset(new (std::nothrow) Card{});
        if (!c) continue;
        if (c->luid != id || c->nodes != n) {
            RAD_INFO("gpu-packets pid=%lu bus=%d nodes=%lu interval_ms=1000",
                     GetCurrentProcessId(), g_packet_bus[dev].load(std::memory_order_relaxed), n);
            for (auto& h : c->history) h.push({});
        }
        c->luid = id;
        c->bus = g_packet_bus[dev].load(std::memory_order_relaxed);
        c->nodes = n;
        for (unsigned i = 0; i < n && i < max_nodes; ++i) c->history[i].push(samples[i]);
    }
}

void dump(const char* reason) noexcept {
    if (!enabled()) return;
    const char* rank = std::getenv("BRILLIANCE_PPC_RANK");
    RAD_WARN("gpu-packets pid=%lu ppc_rank=%s reason=%s (cached, diagnostic only)",
             GetCurrentProcessId(), rank ? rank : "none", reason);
    bool any = false;
    for (int dev = 0; dev < kMaxDev; ++dev) {
        struct Reading { History::Delta window, last; int64_t end; } rows[max_nodes];
        unsigned n;
        int bus;
        {
            std::unique_lock lock(mu, std::try_to_lock);
            if (!lock) { RAD_WARN("gpu-packets snapshot busy, readings unknown"); return; }
            const auto* c = cards[dev].get();
            if (!c) continue;
            n = c->nodes;
            bus = c->bus;
            for (unsigned i = 0; i < n && i < max_nodes; ++i) {
                const auto& h = c->history[i];
                rows[i] = {h.delta(), h.delta(true), h.latest().ms};
            }
        }
        any = true;
        if (!n) RAD_WARN("gpu-packets bus=%d nodes=unknown", bus);
        if (n > max_nodes) RAD_WARN("gpu-packets bus=%d reporting first %u of %u nodes", bus, max_nodes, n);
        for (unsigned i = 0; i < n && i < max_nodes; ++i) {
            const auto& r = rows[i];
            const auto& d = r.window;
            if (d.status != History::measured) {
                RAD_WARN("gpu-packets bus=%d node=%u delta=%s", bus, i,
                         d.status == History::reset ? "reset" : d.status == History::baseline ? "baseline" : "unknown");
            } else {
                RAD_WARN("gpu-packets bus=%d node=%u age_ms=%lld span_ms=%lld queue=%llu dma=%llu "
                         "last_ms=%lld last_queue=%llu last_dma=%llu", bus, i,
                         (long long)(now_ms() - r.end), (long long)d.span_ms,
                         (unsigned long long)d.queue, (unsigned long long)d.dma,
                         (long long)r.last.span_ms, (unsigned long long)r.last.queue, (unsigned long long)r.last.dma);
            }
        }
    }
    if (!any) RAD_WARN("gpu-packets no cached adapter sample yet");
}
} // namespace packets

void first_packet_error(const char* phase, int code) noexcept {
    static std::atomic_flag reported{};
    if (reported.test_and_set(std::memory_order_relaxed)) return;
    // No HIP calls or stream queries here. Even a cleanup or polling call can
    // be the first place that reports a fault from earlier asynchronous work.
    RAD_ERR("device: first fatal HIP status observed by Windows backend: %s HIP=%d "
            "pid=%lu tid=%lu (may be asynchronous)", phase, code,
            GetCurrentProcessId(), GetCurrentThreadId());
    packets::dump(phase);
}

/* A reported stall that progress ended: k is its kick's time (HipStallWatch::progress). Only the
 * timing is known here. The markers may have made HIP submit held work, or the stall may have
 * ended on its own (a held stream let go, a slow step finishing, a driver reset); the watch
 * cannot tell which, so the line names no cause (2026-11-20, the held-stream test: let go about
 * 0.15 s after the kick, the line then claimed unsubmitted work). */
void say_resumed(int64_t k, int64_t t) {
    if (k > 0)
        RAD_WARN("device: the device resumed %lld ms after the stall watch's markers (the streams "
                 "named above); the watch does not know what ended the stall",
                 (long long)(t - k));
}

void progress() {
    const int64_t t = now_ms();
    int64_t k = 0;
    {
        auto& st = state();
        std::lock_guard<std::mutex> lk(st.mu);
        k = st.w.progress(t);
    }
    say_resumed(k, t);
}

/* THE KICK. HIP on Windows batches what is queued on a stream and submits it later; work another
 * stream or card waits for (an event, a collective's mailbox) can therefore sit unsubmitted while
 * everything that would submit it waits too -- the device idle, nothing failing (2026-11-16, Flash-
 * Next at TP2: both ranks in hipEventSynchronize, every GPU engine at 0%). On a stall, every live
 * stream is queried, and one with work still queued gets a marker event, either of which makes HIP
 * submit what it holds. Harmless to correct work (a marker orders nothing), and the log says which
 * streams were behind; if the device then resumes, progress() says so. Run on an owned kick worker
 * thread so a slow runtime call cannot silence the watcher while process_stop() and atexit still
 * join it cleanly. Each stream is pinned with KickUse so concurrent hipStreamDestroy waits for the
 * iteration to finish, and shutdown stops further HIP calls and diagnostics early. */
void kick_worker(void*) {
    auto& st = state();
    if (st.workers.stopped()) return;
    auto& sm = streams::state();
    std::vector<std::pair<hipStream_t, streams::Info>> v;
    {
        std::lock_guard<std::mutex> lk(sm.mu);
        v.assign(sm.live.begin(), sm.live.end());
    }
    std::string busy;
    int n_busy = 0;
    size_t queried = 0;
    for (const auto& sv : v) {
        if (st.workers.stopped()) return;
        const reload::KickUse use(true, sm.mu, sm.idle, sm.live, sv.first, sv.second.seq);
        if (!use) continue;
        ++queried;
        const hipError_t q = hipStreamQuery(sv.first);
        if (q == hipSuccess) continue;
        (void)observed("kick_query", q, HipUse::Poll);
        clear_sticky(q);
        if (q != hipErrorNotReady) continue;
        ++n_busy;
        char b[128];
        std::snprintf(b, sizeof b, "\n    #%llu card %d%s, stream %p, made at",
                      (unsigned long long)sv.second.seq, sv.second.card,
                      sv.second.high ? ", high priority" : "", (void*)sv.first);
        busy += b;
        busy += streams::where(sv.second.made_at, streams::kFrames);
        if (sv.second.card < 0) {
            clear_sticky();
            continue;
        }
        if (st.workers.stopped()) return;
        if (!hip_ok("kick_set", hipSetDevice(sv.second.card))) continue;
        hipEvent_t e = nullptr;
        if (!hip_ok("kick_create", hipEventCreateWithFlags(&e, hipEventDisableTiming))) {
            continue;
        }
        (void)hip_ok("kick_record", hipEventRecord(e, sv.first));
        (void)observed("kick_destroy", hipEventDestroy(e));
    }
    if (st.workers.stopped()) return;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        st.w.kicked(now_ms());
    }
    RAD_WARN("device: stall watch: %d of %zu stream(s) still have work queued:%s. Each was queried "
             "and given a marker event, which makes HIP submit what it holds back",
             n_busy, queried, n_busy ? busy.c_str() : " none");
    if (st.workers.stopped()) return;
    /* The stall capture's search list, before the dump starts it (BRILLIANCE_STALL_CAPTURE). */
    capture::hand_over();
    if (st.workers.stopped()) return;
    /* What each rank issued last across ranks: where two ranks' tails differ, they diverged. */
    ctrace::dump();
    if (st.workers.stopped()) return;
    /* Each stream's last records and waits: a wait cycle between streams shows here. */
    RAD_WARN("device: stream op log (R record, W wait, C copy; numbers are each stream's own op "
             "count):%s", slog::dump_all().c_str());
    if (st.workers.stopped()) return;
    /* Whether any copy or memset this backend issued wrote into a collective's host mailbox. */
    const std::string ov = slog::copy_overlaps();
    if (!ov.empty()) RAD_WARN("device: copies into the host mailboxes:%s", ov.c_str());
}

/* The beacons are read first: a word that moved is progress, which a long step that keeps the card
 * busy shows here and nowhere else until its wait returns. */
int64_t stuck_ms() {
    auto& st = state();
    uint64_t words[beacon::kSlots];
    const size_t n = beacon::read(words);
    const int64_t t = now_ms();
    HipStallWatch::Verdict v;
    int64_t k = 0, last_beacon = -1;
    uint64_t moves = 0;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        if (n) k = st.w.observe(words, n, t);
        v = st.reload_test.check(t);
        moves = st.w.beacon_moves();
        last_beacon = st.w.last_beacon();
    }
    say_resumed(k, t);
    if (!v.report) return v.ms;
    char beacons[160];
    if (beacon::every() == 0 || n == 0)
        std::snprintf(beacons, sizeof beacons, "the progress beacons are off, so a step that keeps "
                      "a card busy this long would read the same");
    else if (last_beacon < 0)
        std::snprintf(beacons, sizeof beacons, "no stream's progress beacon has moved since start");
    else
        std::snprintf(beacons, sizeof beacons, "no stream's progress beacon has moved for %lld s "
                      "(%llu readings found one moving before)", (long long)((t - last_beacon) / 1000),
                      (unsigned long long)moves);
    RAD_ERR("device: nothing has completed on the device for %lld s while a host wait is "
            "blocked on it, and %s: a hung kernel, work HIP never submitted, or a device the "
            "driver lost. On Windows the process is not ended for it (scheduler.stuck-exit is not "
            "armed: TDR resets a GPU that stops answering, and ending a process with work on a "
            "card has crashed the driver); /health reports the stall",
            (long long)(v.ms / 1000), beacons);
    (void)st.workers.dispatch_kick(&register_shutdown, nullptr, &kick_worker, nullptr);
    packets::dump("stall");
    return v.ms;
}

void watcher_tick(void*, int tick) {
    auto& st = state();
    if (st.workers.stopped()) return;
    (void)stuck_ms();
    if (!st.workers.stopped()) packets::sample();
    if (tick % 60 == 0 && !st.workers.stopped()) mbox::minute();   /* the mailbox counters, if any moved */
}

/* One blocking wait, from entry to return. The watcher starts with the first wait unless
 * process shutdown has already started. */
struct Wait {
    uint64_t id;
    Wait() {
        auto& st = state();
        if (st.workers.needs_watcher_start()) {
            {
                std::lock_guard<std::mutex> lk(st.mu);
                st.reload_test.watcher_started();
            }
            (void)st.workers.start_watcher(&register_shutdown, nullptr, &watcher_tick, nullptr);
        }
        std::lock_guard<std::mutex> lk(st.mu);
        id = st.w.wait_begin(now_ms());
    }
    ~Wait() {
        const int64_t t = now_ms();
        int64_t k = 0;
        {
            auto& st = state();
            std::lock_guard<std::mutex> lk(st.mu);
            k = st.w.wait_end(id, t);
        }
        say_resumed(k, t);
    }
};
}  // namespace stall

int64_t n_stuck_ms() { return stall::stuck_ms(); }
int n_coll_fault_poll(char* buf, int cap) { return transport::poll(buf, cap); }
int n_coll_counters(int64_t* out, int n) { return mbox::counters(out, n); }

/* ------------------------------------------------------------------ streams
 *
 * Non-blocking: no implicit ordering against the null stream, which the engine never uses
 * (device.h, contract note 2) and plugin bring-up code still does (a synchronous hipMemset). Work a
 * library puts on the null stream is therefore NOT ordered before work on these streams; the
 * library waits for it itself. Stream
 * priorities are asked for so a runtime that honours them gets them; HIP on Windows has accepted
 * and ignored them so far. */
int n_stream_create(RadStream* out, int high_priority) {
    if (!out) return RAD_E_INVAL;
    hipStream_t s = nullptr;
    if (high_priority) {
        int lo = 0, hi = 0;
        if (hip_ok("priority_range", hipDeviceGetStreamPriorityRange(&lo, &hi), HipUse::Optional) &&
            hip_ok("priority_create", hipStreamCreateWithPriority(&s, hipStreamNonBlocking, hi), HipUse::Optional)) {
            streams::add(s, true);
            beacon::attach(s);
            *out = (RadStream)s;
            return RAD_OK;
        }
    }
    HIP_TRY("stream_create", hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    streams::add(s, false);
    beacon::attach(s);
    *out = (RadStream)s;
    return RAD_OK;
}

void n_stream_destroy(RadStream s) {
    if (!s) return;
    streams::remove((hipStream_t)s);
    beacon::detach((hipStream_t)s);
    slog::forget(s);
    HIP_NOTE("stream_destroy", hipStreamDestroy((hipStream_t)s));
}

int n_stream_sync(RadStream s) {
    if (!s) {
        device_set_error("rad_stream_sync: the null stream (the engine never uses it)");
        return RAD_E_INVAL;
    }
    beacon::hip_tape_flush_capture();
    stall::Wait w;
    HIP_TRY("stream_sync", hipStreamSynchronize((hipStream_t)s), HipUse::Fence);
    return RAD_OK;
}

/* ------------------------------------------------------------------ events
 *
 * A host-wait event blocks the waiting thread in the driver (hipEventBlockingSync), as the AQL
 * backend's interrupt waits do, rather than spinning a core per rank thread.
 * BRILLIANCE_EVENT_SPIN=1 spins instead, for the decode latency a sleeping wake-up costs; a
 * measurement decides the default. RAD_EVENT_LOCAL is accepted and ignored: a HIP event's release is
 * system-wide, so there is no cheaper scope to pick (device.h allows exactly that).
 *
 * A HIP EVENT BELONGS TO A CARD. The runtime refuses to record an event made on one card onto
 * another card's stream (hipErrorInvalidHandle), while a RadEvent belongs to no card: the AQL
 * backend's events are signals any queue completes. So an event records the card it was made on,
 * and a record onto another card's stream remakes it there first. That is a slow path taken once
 * per move, never in a steady step, where each event stays with its stream. */
struct NEv {
    hipEvent_t ev = nullptr;
    unsigned   flags = 0;
    int        dev = -1;
    /* Where it was last recorded: the stream and that stream's op number (slog below). */
    std::atomic<void*>    last_stream{nullptr};
    std::atomic<uint64_t> last_serial{0};
};

/* THE STREAM OP LOG, for a stall between streams: each stream's last records, waits and copies,
 * and for a wait, where its event had last been recorded when the wait was made. A stall where
 * stream A waits on a record B made after B's own wait on A is a cycle the log shows directly;
 * one with no such cycle in the log is the runtime binding a wait differently (stall::kick prints
 * it). Kernel launches go to HIP from the plugins and are not here; the collective trace has the
 * collectives. Cheap: a lookup under a lock and a few stores per record, wait or copy. */
namespace slog {
constexpr int kRing = 4096;   /* deep enough that launches (K) leave the step's records in view */
struct Op {
    uint64_t serial = 0;
    char     kind = 0;            /* R record, W wait, C copy, L copy list, G gathered ranges,
                                     K a kernel launch the engine issued (BRILLIANCE_SLOG_LAUNCHES) */
    const void* ev = nullptr;
    const void* rec_stream = nullptr;
    uint64_t rec_serial = 0;
    int64_t  bytes = 0;
    const char* op = nullptr;     /* K: the op's and the kernel's names, which outlive the log */
    const char* kernel = nullptr;
    /* K with completion marks on (mark_mode): the event recorded right behind the launch, or for
     * the "write" mode any non-null value; null where no mark was placed. */
    const void* mark = nullptr;
};
struct Log {
    uint64_t n = 0;
    Op       ring[kRing];
    /* The completion marks' own events, one per ring slot, made on the slot's first marked launch
     * and re-recorded each time a launch lands in that slot again (so a slot's event always
     * belongs to the K op the slot holds). */
    hipEvent_t kev[kRing] = {};
    /* The "write" mode's word in pinned host memory: the serial of the last launch the stream
     * completed, written by the stream itself behind each launch. */
    volatile uint64_t* word = nullptr;
    bool               word_failed = false;
};
struct CopyRec { const void* dst; int64_t bytes; const void* stream; int64_t ms; char kind; };
constexpr int kCopies = 65536;
CopyRec      copies[kCopies];   /* trivially destructible; guarded by state().copy_mu */

struct State {
    std::mutex                 mu;
    std::map<const void*, Log> logs;
    std::mutex                 copy_mu;
    uint64_t                   n_copies = 0;
    std::mutex                 ev_mu;
    std::set<const void*>      ev_live;
};
State& state() {
    static auto* const s = new State;
    return *s;
}

/* THE COMPLETION MARKS. With BRILLIANCE_SLOG_LAUNCHES=1 each launch the engine issues is logged
 * by name (K), and by default a mark goes on the stream right behind it, so a stall dump can name
 * the LAST launch each stream completed and the FIRST it did not. BRILLIANCE_SLOG_MARK picks how:
 *   event (default)  an event recorded behind each launch, one per ring slot, queried by the dump.
 *                    A record also makes HIP submit what it holds (brt_submit), so this
 *                    submits after every launch, as GPU_FLUSH_ON_EXECUTION=1 does;
 *   write            hipStreamWriteValue64 of the launch's serial into a word of pinned host
 *                    memory, one word a stream: the stream's own progress, without an event;
 *   off              names only (the launch log's first form).
 * Off by default with the launch log; nothing here runs unless BRILLIANCE_SLOG_LAUNCHES is set. */
int mark_mode() {
    static const int m = [] {
        const char* v = std::getenv("BRILLIANCE_SLOG_MARK");
        if (!v || !*v || _stricmp(v, "event") == 0 || _stricmp(v, "1") == 0) return 1;
        if (_stricmp(v, "write") == 0) return 2;
        return 0;
    }();
    return m;
}

uint64_t note(const void* s, char kind, const void* ev, const void* rs, uint64_t rser, int64_t bytes) {
    auto& sl = state();
    std::lock_guard<std::mutex> lk(sl.mu);
    Log& L = sl.logs[s];
    const uint64_t k = ++L.n;
    Op& o = L.ring[k % kRing];
    o.serial = k;
    o.kind = kind;
    o.ev = ev;
    o.rec_stream = rs;
    o.rec_serial = rser;
    o.bytes = bytes;
    o.op = nullptr;
    o.kernel = nullptr;
    return k;
}

uint64_t note_launch(const void* s, const char* op, const char* kernel) {
    Log* L = nullptr;
    uint64_t k = 0;
    hipEvent_t ev = nullptr;
    volatile uint64_t* word = nullptr;
    const int mode = mark_mode();
    auto& sl = state();
    {
        std::lock_guard<std::mutex> lk(sl.mu);
        L = &sl.logs[s];
        k = ++L->n;
        Op& o = L->ring[k % kRing];
        o.serial = k;
        o.kind = 'K';
        o.ev = nullptr;
        o.rec_stream = nullptr;
        o.rec_serial = 0;
        o.bytes = 0;
        o.op = op;
        o.kernel = kernel;
        o.mark = nullptr;
        if (mode == 1) ev = L->kev[k % kRing];
        if (mode == 2 && !L->word_failed) word = L->word;
        if (mode == 2 && !L->word && !L->word_failed) {
            void* p = nullptr;
            const auto rc = hipHostMalloc(&p, 64, hipHostMallocMapped);
            if (rc == hipSuccess && p) {
                std::memset(p, 0, 64);
                L->word = word = (volatile uint64_t*)p;
            } else {
                if (rc == hipSuccess) monitor::report("mark_null", RAD_E_NOMEM);
                (void)observed("mark_alloc", rc);
                clear_sticky(rc);
                L->word_failed = true;
            }
        }
    }
    /* The mark goes on the stream outside the lock: a record costs about 15 us, and the ranks'
     * launches would otherwise queue behind each other's. Only the issuing thread touches this
     * slot's event (a stream is issued from one thread). */
    const void* placed = nullptr;
    if (mode == 1) {
        if (!ev && !hip_ok("mark_create", hipEventCreateWithFlags(&ev, hipEventDisableTiming))) {
            ev = nullptr;
        }
        if (!ev) clear_sticky();
        else if (hip_ok("mark_record", hipEventRecord(ev, (hipStream_t)s))) placed = ev;
    } else if (mode == 2 && word) {
        const hipError_t r = hipStreamWriteValue64((hipStream_t)s, (void*)word, k, 0);
        if (r == hipSuccess) placed = (const void*)word;
        else {
            (void)observed("mark_write", r, HipUse::Optional);
            clear_sticky(r);
        }
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            RAD_WARN("device: launch marks (BRILLIANCE_SLOG_MARK=write): the first %s", r == hipSuccess
                     ? "went on its stream" : hipGetErrorString(r));
    } else if (mode == 2) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            RAD_WARN("device: launch marks (BRILLIANCE_SLOG_MARK=write): no pinned word for the "
                     "stream, so no marks");
    }
    if (mode == 1 && !placed) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) RAD_WARN("device: launch marks (event): a record failed");
    }
    if (mode == 1 || placed) {
        std::lock_guard<std::mutex> lk(sl.mu);
        if (mode == 1) L->kev[k % kRing] = ev;
        Op& o = L->ring[k % kRing];
        if (o.serial == k) o.mark = placed;
    }
    return k;
}

/* THE COPY LOG (BRILLIANCE_SLOG_LAUNCHES=1): the destination and size of every copy and memset this
 * backend issues, in one ring for the process, so a stall can test them against the collectives'
 * host mailboxes (r4d_win_mailbox_ranges, libr4d). Kernel writes into host memory are not here. */
bool copy_log_on() {
    static const bool on = env_on("BRILLIANCE_SLOG_LAUNCHES", false);
    return on;
}

void note_copy(const void* dst, int64_t bytes, const void* s, char kind) {
    if (!copy_log_on() || !dst || bytes <= 0) return;
    const int64_t t = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now().time_since_epoch()).count();
    auto& sl = state();
    std::lock_guard<std::mutex> lk(sl.copy_mu);
    copies[sl.n_copies % kCopies] = CopyRec{ dst, bytes, s, t, kind };
    ++sl.n_copies;
}

std::string copy_overlaps() {
    if (!copy_log_on()) return "";
    const transport::View hooks;
    const auto fn = hooks->ranges;
    if (!fn) return " (libr4d's mailbox ranges are not available)";
    long long r[128];
    const int nr = fn(r, 64);
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
    auto& sl = state();
    std::lock_guard<std::mutex> lk(sl.copy_mu);
    const uint64_t from = sl.n_copies > (uint64_t)kCopies ? sl.n_copies - kCopies : 0;
    uint64_t hits = 0;
    std::string out, first;
    char b[200];
    for (uint64_t i = from; i < sl.n_copies; ++i) {
        const CopyRec& c = copies[i % kCopies];
        const uintptr_t d0 = (uintptr_t)c.dst, d1 = d0 + (uintptr_t)c.bytes;
        for (int j = 0; j < nr; ++j) {
            const uintptr_t m0 = (uintptr_t)r[2 * j], m1 = m0 + (uintptr_t)r[2 * j + 1];
            if (d0 < m1 && m0 < d1) {
                if (++hits <= 8) {
                    std::snprintf(b, sizeof b, " [%c %p +%lld into %p+%lld, %lld ms ago]", c.kind,
                                  c.dst, (long long)c.bytes, (void*)m0, (long long)(m1 - m0),
                                  (long long)(now - c.ms));
                    first += b;
                }
                break;
            }
        }
    }
    const int64_t span = sl.n_copies > from ? now - copies[from % kCopies].ms : 0;
    std::snprintf(b, sizeof b, " %llu of the last %llu copies and memsets (%lld ms) wrote into the %d "
                  "mailbox range(s)", (unsigned long long)hits, (unsigned long long)(sl.n_copies - from),
                  (long long)span, nr);
    out = b;
    return out + first;
}

void forget(const void* s) {
    auto& sl = state();
    std::lock_guard<std::mutex> lk(sl.mu);
    auto it = sl.logs.find(s);
    if (it == sl.logs.end()) return;
    for (hipEvent_t& e : it->second.kev)
        if (e) (void)observed("mark_destroy", hipEventDestroy(e));
    if (it->second.word) (void)observed("mark_free", hipHostFree((void*)it->second.word));
    sl.logs.erase(it);
}

/* The last `n` ops of stream `s`, oldest first; streams are named by `name(stream)`. */
template <class Name>
std::string tail(const void* s, int n, const Name& name) {
    auto& sl = state();
    std::lock_guard<std::mutex> lk(sl.mu);
    auto it = sl.logs.find(s);
    if (it == sl.logs.end()) return " (nothing logged)";
    const Log& L = it->second;
    std::string out;
    char b[160];
    const uint64_t from = L.n > (uint64_t)n ? L.n - (uint64_t)n + 1 : 1;
    std::snprintf(b, sizeof b, " %llu op(s);", (unsigned long long)L.n);
    out += b;
    for (uint64_t k = from; k <= L.n; ++k) {
        const Op& o = L.ring[k % kRing];
        if (o.serial != k) continue;
        if (o.kind == 'R')
            std::snprintf(b, sizeof b, " [%llu R ev %p]", (unsigned long long)k, o.ev);
        else if (o.kind == 'W')
            std::snprintf(b, sizeof b, " [%llu W ev %p, recorded on %s at %llu]", (unsigned long long)k,
                          o.ev, name(o.rec_stream).c_str(), (unsigned long long)o.rec_serial);
        else
            std::snprintf(b, sizeof b, " [%llu %c %lld B]", (unsigned long long)k, o.kind,
                          (long long)o.bytes);
        out += b;
    }
    return out;
}

/* Live events, so the dump queries only events that still exist. */
void ev_add(const void* e) { auto& sl = state(); std::lock_guard<std::mutex> lk(sl.ev_mu); sl.ev_live.insert(e); }
void ev_del(const void* e) { auto& sl = state(); std::lock_guard<std::mutex> lk(sl.ev_mu); sl.ev_live.erase(e); }

/* Where stream `s`'s execution stands: the last logged record found complete and the first found
 * pending, judged by records whose event has not been re-recorded since (a re-recorded event says
 * nothing about the older record). 0 where none qualifies. Queries HIP; under `mu`. */
void frontier(const void* s, const Log& L, uint64_t* done, uint64_t* pending) {
    *done = 0;
    *pending = 0;
    const uint64_t from = L.n > (uint64_t)kRing ? L.n - kRing + 1 : 1;
    auto& sl = state();
    std::lock_guard<std::mutex> lk(sl.ev_mu);
    for (uint64_t k = from; k <= L.n; ++k) {
        const Op& o = L.ring[k % kRing];
        if (o.serial != k || o.kind != 'R' || !sl.ev_live.count(o.ev)) continue;
        const NEv* e = (const NEv*)o.ev;
        if (e->last_stream.load() != s || e->last_serial.load() != k) continue;
        /* Not an event a thread may be synchronizing on: HIP holds an event's lock for the whole
         * of hipEventSynchronize, and a query would wait behind the stall it is reporting. */
        if (e->flags & RAD_EVENT_HOST_WAIT) continue;
        const hipError_t q = hipEventQuery(e->ev);
        if (q == hipSuccess) *done = k;
        else {
            (void)observed("log_query", q, HipUse::Poll);
            clear_sticky(q);
            if (!*pending && q == hipErrorNotReady) *pending = k;
        }
    }
}

std::string dump_all() {
    std::vector<std::pair<hipStream_t, streams::Info>> v;
    {
        auto& sm = streams::state();
        std::lock_guard<std::mutex> lk(sm.mu);
        v.assign(sm.live.begin(), sm.live.end());
    }
    auto name = [&](const void* s) -> std::string {
        for (const auto& sv : v)
            if (sv.first == s) return "#" + std::to_string(sv.second.seq);
        char b[32];
        std::snprintf(b, sizeof b, "%p", s);
        return b;
    };
    auto& sl = state();
    std::lock_guard<std::mutex> lk(sl.mu);
    std::map<const void*, std::pair<uint64_t, uint64_t>> fr;
    for (const auto& sv : v) {
        auto it = sl.logs.find(sv.first);
        if (it == sl.logs.end()) continue;
        uint64_t d = 0, p = 0;
        frontier(sv.first, it->second, &d, &p);
        fr[sv.first] = {d, p};
    }
    std::string out;
    char b[200];
    for (const auto& sv : v) {
        auto it = sl.logs.find(sv.first);
        if (it == sl.logs.end()) continue;
        const Log& L = it->second;
        const auto f = fr[sv.first];
        std::snprintf(b, sizeof b, "\n    %s (card %d): %llu op(s); records complete through %llu, "
                      "first pending record at %llu; waits after %llu:",
                      name(sv.first).c_str(), sv.second.card, (unsigned long long)L.n,
                      (unsigned long long)f.first, (unsigned long long)f.second,
                      (unsigned long long)f.first);
        out += b;
        const uint64_t from = L.n > (uint64_t)kRing ? L.n - kRing + 1 : 1;
        int shown = 0;
        for (uint64_t k = std::max(from, f.first + 1); k <= L.n && shown < 16; ++k) {
            const Op& o = L.ring[k % kRing];
            if (o.serial != k || o.kind != 'W') continue;
            const auto src = fr.count(o.rec_stream) ? fr[o.rec_stream] : std::make_pair(0ull, 0ull);
            std::snprintf(b, sizeof b, " [%llu waits on %s's %llu (%s: complete through %llu)]",
                          (unsigned long long)k, name(o.rec_stream).c_str(),
                          (unsigned long long)o.rec_serial,
                          o.rec_serial <= src.first ? "done" : "NOT DONE",
                          (unsigned long long)src.first);
            out += b;
            ++shown;
        }
        if (!shown) out += " none logged";
        /* With launches logged: every op past the last completed record, in order, so the dump
         * names what the stream stopped on (a kernel, a copy, a wait). */
        bool any_k = false;
        for (uint64_t k = from; k <= L.n && !any_k; ++k) any_k = L.ring[k % kRing].kind == 'K';
        if (!any_k) continue;
        /* The stream stopped somewhere between the last record found complete and the first found
         * pending (records whose event was re-recorded since are not judged, so the two can be far
         * apart). The ops just before the first pending record are where it stopped. */
        auto list = [&](uint64_t lo, uint64_t hi) {
            for (uint64_t k = std::max(from, lo); k <= std::min(hi, L.n); ++k) {
                const Op& o = L.ring[k % kRing];
                if (o.serial != k) continue;
                if (o.kind == 'K')
                    std::snprintf(b, sizeof b, " [%llu K %s / %s]", (unsigned long long)k,
                                  o.op ? o.op : "?", o.kernel ? o.kernel : "?");
                else if (o.kind == 'W')
                    std::snprintf(b, sizeof b, " [%llu W %s's %llu]", (unsigned long long)k,
                                  name(o.rec_stream).c_str(), (unsigned long long)o.rec_serial);
                else if (o.kind == 'R')
                    std::snprintf(b, sizeof b, " [%llu R%s]", (unsigned long long)k,
                                  k == f.second ? " FIRST PENDING" : "");
                else
                    std::snprintf(b, sizeof b, " [%llu %c %lld B]", (unsigned long long)k, o.kind,
                                  (long long)o.bytes);
                out += b;
            }
        };
        /* With completion marks: the last launch the stream completed and the first it did not,
         * from the launches' own marks rather than the records'. A stream runs in order, so any
         * marked launch found done past the first pending one is reported as an anomaly. */
        uint64_t k_done = 0, k_pend = 0, n_marked = 0, n_late = 0;
        if (L.word) {
            const uint64_t w = *L.word;
            for (uint64_t k = from; k <= L.n; ++k) {
                const Op& o = L.ring[k % kRing];
                if (o.serial != k || o.kind != 'K' || !o.mark) continue;
                ++n_marked;
                if (k <= w) k_done = k;
                else if (!k_pend) k_pend = k;
            }
        } else {
            for (uint64_t k = from; k <= L.n; ++k) {
                const Op& o = L.ring[k % kRing];
                if (o.serial != k || o.kind != 'K' || !o.mark) continue;
                ++n_marked;
                const hipError_t q = hipEventQuery((hipEvent_t)o.mark);
                if (q == hipSuccess) {
                    k_done = k;
                    if (k_pend) ++n_late;
                } else {
                    (void)observed("mark_query", q, HipUse::Poll);
                    clear_sticky(q);
                    if (!k_pend && q == hipErrorNotReady) k_pend = k;
                }
            }
        }
        if (n_marked) {
            auto kname = [&](uint64_t k) -> std::string {
                if (!k) return "none in the log";
                const Op& o = L.ring[k % kRing];
                char nb[200];
                std::snprintf(nb, sizeof nb, "%llu %s / %s", (unsigned long long)k,
                              o.op ? o.op : "?", o.kernel ? o.kernel : "?");
                return nb;
            };
            out += "\n        LAUNCH MARKS (";
            out += L.word ? "write" : "event";
            out += "): last completed [" + kname(k_done) + "], first NOT completed [" +
                   kname(k_pend) + "]";
            std::snprintf(b, sizeof b, "; %llu marked launch(es) in view, %llu done after the "
                          "first pending%s", (unsigned long long)n_marked,
                          (unsigned long long)n_late, n_late ? " (OUT OF ORDER)" : "");
            out += b;
            if (k_pend || k_done) {
                const uint64_t c = k_pend ? k_pend : k_done;
                out += "\n        ops around it (* completed, ! not):";
                for (uint64_t k = std::max(from, c > 40 ? c - 40 : 1); k <= std::min(c + 8, L.n); ++k) {
                    const Op& o = L.ring[k % kRing];
                    if (o.serial != k) continue;
                    if (o.kind == 'K') {
                        const char* st = !o.mark ? "" : (k <= k_done && (!k_pend || k < k_pend)) ? "*" : "!";
                        std::snprintf(b, sizeof b, " [%llu%s K %s / %s]", (unsigned long long)k, st,
                                      o.op ? o.op : "?", o.kernel ? o.kernel : "?");
                    } else if (o.kind == 'W')
                        std::snprintf(b, sizeof b, " [%llu W %s's %llu]", (unsigned long long)k,
                                      name(o.rec_stream).c_str(), (unsigned long long)o.rec_serial);
                    else if (o.kind == 'R')
                        std::snprintf(b, sizeof b, " [%llu R]", (unsigned long long)k);
                    else
                        std::snprintf(b, sizeof b, " [%llu %c %lld B]", (unsigned long long)k, o.kind,
                                      (long long)o.bytes);
                    out += b;
                }
            }
            continue;
        }
        out += "\n        ops after the last complete record:";
        list(f.first + 1, f.first + 8);
        if (f.second > f.first + 8) {
            out += "\n        ops up to the first pending record:";
            list(std::max(f.first + 9, f.second > 64 ? f.second - 64 : 1), f.second + 4);
        }
    }
    return out;
}
}  // namespace slog

unsigned hip_event_flags(unsigned flags) {
    return ((flags & RAD_EVENT_HOST_WAIT) && !env_on("BRILLIANCE_EVENT_SPIN", false))
               ? hipEventBlockingSync
               : hipEventDefault;
}

int n_event_create(RadEvent* out, unsigned flags) {
    if (!out) return RAD_E_INVAL;
    auto* e = new (std::nothrow) NEv;
    if (!e) return RAD_E_NOMEM;
    e->flags = flags;
    if (const auto rc = observed("event_current", hipGetDevice(&e->dev)); rc != hipSuccess) {
        delete e;
        return hip_fail(rc, "hipGetDevice before event creation");
    }
    const hipError_t r = hipEventCreateWithFlags(&e->ev, hip_event_flags(flags));
    if (r != hipSuccess) {
        (void)observed("event_create", r);
        delete e;
        return hip_fail(r, "hipEventCreateWithFlags");
    }
    slog::ev_add(e);
    *out = (RadEvent)e;
    return RAD_OK;
}

void n_event_destroy(RadEvent ev) {
    auto* e = (NEv*)ev;
    if (!e) return;
    slog::ev_del(e);
    HIP_NOTE("event_destroy", hipEventDestroy(e->ev));
    delete e;
}

/* Remakes `e` on card `dev`. Waits already enqueued on the old event keep the runtime's own
 * reference to its marker, so destroying it here does not release them early.
 *
 * The handle is swapped under the op log's event lock, and the old one destroyed after it: the stall
 * watch's thread queries e->ev under that lock (slog::frontier), and must find either the old
 * handle, still alive, or the new one, never one already destroyed. */
int event_move(NEv* e, int dev) {
    int cur = -1;
    HIP_TRY("event_get", hipGetDevice(&cur));
    if (cur != dev) HIP_TRY("event_set", hipSetDevice(dev));
    hipEvent_t fresh = nullptr;
    const hipError_t r = hipEventCreateWithFlags(&fresh, hip_event_flags(e->flags));
    (void)observed("event_recreate", r);
    if (cur != dev) {
        const auto restored = observed("event_restore", hipSetDevice(cur), HipUse::Restore);
        if (restored != hipSuccess) {
            if (r == hipSuccess && fresh) HIP_NOTE("event_discard", hipEventDestroy(fresh));
            return hip_fail(r != hipSuccess ? r : restored,
                            r != hipSuccess ? "hipEventCreateWithFlags" : "hipSetDevice after event move");
        }
    }
    if (r != hipSuccess) return hip_fail(r, "hipEventCreateWithFlags (moving an event to its stream's card)");
    hipEvent_t old = nullptr;
    {
        auto& sl = slog::state();
        std::lock_guard<std::mutex> lk(sl.ev_mu);
        old = e->ev;
        e->ev = fresh;
        e->dev = dev;
    }
    HIP_NOTE("event_retire", hipEventDestroy(old));
    return RAD_OK;
}

int n_event_record(RadEvent ev, RadStream s);
int n_event_wait(RadStream s, RadEvent ev);

/* ------------------------------------------------------------------ Windows HIP Graph tape
 *
 * Implements DeviceBackend::tape_* over native ROCm 10.2.0 HIP Graphs (hipStreamBeginCapture /
 * hipStreamEndCapture / hipGraphInstantiate / hipGraphLaunch), collapsing ~900 per-step WDDM
 * kernel launches into 1-3 graph launches during steady-state decode.
 *
 * Each unpaused stretch between Ctx::tape_cut() / tape_pause() boundaries (table refreshes,
 * host PLE gather, event records/waits) is captured as a hipGraph_t segment and executed
 * immediately on seal so recording passes produce live outputs and honor host joins. During
 * replay, Ctx::play_pass merges consecutive clean kTapeTable stretches into a single [from, to)
 * range; tape_play() caches a merged super-graph (hipGraphAddChildGraphNode) on the second hit
 * of any multi-segment same-stream range so 39+ clean layers launch in one hipGraphLaunch. */
namespace hip_tape {

enum class RecKind : uint8_t { Graph = 0, EventRecord = 1, EventWait = 2 };

struct Seg {
    RecKind        kind = RecKind::Graph;
    hipStream_t    stream = nullptr;
    hipGraph_t     graph = nullptr;
    hipGraphExec_t exec = nullptr;
    RadEvent       ev = nullptr;
    size_t         n_nodes = 0;
    uint64_t       op_hash = 0;
    uint32_t       launches = 0;
};

struct SuperEntry {
    hipGraph_t     graph = nullptr;
    hipGraphExec_t exec = nullptr;
    hipStream_t    stream = nullptr;
    uint32_t       hits = 0;
    bool           failed = false;
};

struct Tape {
    std::vector<Seg>                         segs;
    std::unordered_map<uint64_t, SuperEntry> supers;
    std::vector<hipStream_t>                 touched_streams;
    hipStream_t                              cap_stream = nullptr;
    bool                                     capturing = false;
    uint64_t                                 cur_hash = 0xcbf29ce484222325ull;
    uint32_t                                 cur_launches = 0;
    std::string                              bad;
};

thread_local Tape* t_tape = nullptr;
thread_local int   t_pause = 0;

inline bool active() { return t_tape && t_pause == 0 && t_tape->bad.empty(); }
inline bool capturing() { return t_tape && t_tape->capturing; }

void touch_stream(Tape* t, hipStream_t s) {
    if (!s) return;
    for (hipStream_t x : t->touched_streams) if (x == s) return;
    t->touched_streams.push_back(s);
}

inline uint64_t fnv_str(uint64_t h, const char* s) {
    if (!s) return h ^ 0x55aa55aa55aa55aaull;
    for (const unsigned char* p = (const unsigned char*)s; *p; ++p) {
        h ^= (uint64_t)*p;
        h *= 0x100000001b3ull;
    }
    return h;
}

inline uint64_t fnv_u64(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 0x100000001b3ull;
    return h;
}

void seal_segment(bool execute) {
    Tape* t = t_tape;
    if (!t || !t->capturing) return;
    hipStream_t s = t->cap_stream;
    t->capturing = false;
    t->cap_stream = nullptr;

    hipGraph_t g = nullptr;
    hipError_t e = hipStreamEndCapture(s, &g);
    if (e != hipSuccess) {
        clear_sticky(e);
        if (g) (void)hipGraphDestroy(g);
        if (t->bad.empty()) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "hipStreamEndCapture failed: %s (%s)",
                          hipGetErrorString(e), hipGetErrorName(e));
            t->bad = buf;
            RAD_WARN("hip tape: %s", t->bad.c_str());
        }
        return;
    }
    if (!g) {
        /* Keep segment index aligned with any prior tape_mark() promise. */
        Seg empty{};
        empty.kind = RecKind::Graph;
        empty.stream = s;
        t->segs.push_back(empty);
        return;
    }
    size_t nn = 0;
    (void)hipGraphGetNodes(g, nullptr, &nn);
    if (nn == 0) {
        (void)hipGraphDestroy(g);
        Seg empty{};
        empty.kind = RecKind::Graph;
        empty.stream = s;
        t->segs.push_back(empty);
        return;
    }
    if (!execute) {
        (void)hipGraphDestroy(g);
        return;
    }
    hipGraphExec_t ex = nullptr;
    e = hipGraphInstantiate(&ex, g, nullptr, nullptr, 0);
    if (e != hipSuccess || !ex) {
        clear_sticky(e);
        (void)hipGraphDestroy(g);
        if (t->bad.empty()) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "hipGraphInstantiate failed (%zu nodes): %s (%s)",
                          nn, hipGetErrorString(e), hipGetErrorName(e));
            t->bad = buf;
            RAD_WARN("hip tape: %s", t->bad.c_str());
        }
        return;
    }
    static const bool kUpload = env_on("BRILLIANCE_HIP_GRAPH_UPLOAD", true);
    if (kUpload) {
        const hipError_t ue = hipGraphUpload(ex, s);
        if (ue != hipSuccess) clear_sticky(ue);
    }
    e = hipGraphLaunch(ex, s);
    if (e != hipSuccess) {
        clear_sticky(e);
        (void)hipGraphExecDestroy(ex);
        (void)hipGraphDestroy(g);
        if (t->bad.empty()) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "hipGraphLaunch(record) failed: %s (%s)",
                          hipGetErrorString(e), hipGetErrorName(e));
            t->bad = buf;
            RAD_WARN("hip tape: %s", t->bad.c_str());
        }
        return;
    }
    Seg seg{};
    seg.kind = RecKind::Graph;
    seg.stream = s;
    seg.graph = g;
    seg.exec = ex;
    seg.n_nodes = nn;
    seg.op_hash = t->cur_hash;
    seg.launches = t->cur_launches;
    t->segs.push_back(seg);
    touch_stream(t, s);
}

void before_submit(hipStream_t s) {
    if (!active() || !s) return;
    Tape* t = t_tape;
    if (t->capturing) {
        if (t->cap_stream == s) return;
        seal_segment(true);
        if (!t->bad.empty()) return;
    }
    hipError_t e = hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal);
    if (e != hipSuccess) {
        clear_sticky(e);
        char buf[256];
        std::snprintf(buf, sizeof buf, "hipStreamBeginCapture failed: %s (%s)",
                      hipGetErrorString(e), hipGetErrorName(e));
        t->bad = buf;
        RAD_WARN("hip tape: %s", t->bad.c_str());
        return;
    }
    t->capturing = true;
    t->cap_stream = s;
    t->cur_hash = 0xcbf29ce484222325ull;
    t->cur_launches = 0;
}

void note_launch(const char* op, const char* kernel) {
    if (!active()) return;
    Tape* t = t_tape;
    t->cur_hash = fnv_str(t->cur_hash, op);
    t->cur_hash = fnv_str(t->cur_hash, kernel);
    ++t->cur_launches;
}

void note_event(RecKind kind, RadEvent ev, hipStream_t s) {
    if (!active()) return;
    Tape* t = t_tape;
    Seg seg{};
    seg.kind = kind;
    seg.stream = s;
    seg.ev = ev;
    seg.n_nodes = 1;
    seg.op_hash = fnv_u64(0xcbf29ce484222325ull, (uint64_t)(uintptr_t)ev);
    t->segs.push_back(seg);
    touch_stream(t, s);
}

void free_tape(Tape* t) {
    if (!t) return;
    for (hipStream_t s : t->touched_streams) {
        (void)hipStreamSynchronize(s);
    }
    for (auto& kv : t->supers) {
        if (kv.second.exec) (void)hipGraphExecDestroy(kv.second.exec);
        if (kv.second.graph) (void)hipGraphDestroy(kv.second.graph);
    }
    for (Seg& seg : t->segs) {
        if (seg.exec) (void)hipGraphExecDestroy(seg.exec);
        if (seg.graph) (void)hipGraphDestroy(seg.graph);
    }
    delete t;
}

int begin(void) {
    if (t_tape) {
        device_set_error("hip tape: a capture is already open on this thread");
        return RAD_E_STATE;
    }
    t_tape = new (std::nothrow) Tape();
    t_pause = 0;
    return t_tape ? RAD_OK : RAD_E_NOMEM;
}

int mark(void) {
    if (!t_tape) return RAD_E_STATE;
    return (int)t_tape->segs.size() + (t_tape->capturing ? 1 : 0);
}

void pause(int on) {
    if (!t_tape) return;
    if (on) {
        if (t_pause == 0 && t_tape->capturing) seal_segment(true);
        ++t_pause;
    } else if (t_pause > 0) {
        --t_pause;
    }
}

RadTape end(int keep) {
    Tape* t = t_tape;
    if (!t) return nullptr;
    if (t->capturing) seal_segment(keep != 0 && t->bad.empty());
    t_tape = nullptr;
    t_pause = 0;
    if (!keep) {
        free_tape(t);
        return nullptr;
    }
    if (!t->bad.empty()) {
        device_set_error("hip tape: %s", t->bad.c_str());
        free_tape(t);
        return nullptr;
    }
    return (RadTape)t;
}

int len(RadTape rt) {
    const Tape* t = (const Tape*)rt;
    return t ? (int)t->segs.size() : RAD_E_INVAL;
}

int record(RadTape rt, int i, int* kind, uint32_t* queue) {
    const Tape* t = (const Tape*)rt;
    if (!t || i < 0 || i >= (int)t->segs.size()) return RAD_E_INVAL;
    const Seg& seg = t->segs[(size_t)i];
    if (kind) *kind = (seg.kind == RecKind::Graph) ? 0 : 1;
    if (queue) *queue = (uint32_t)(((uintptr_t)seg.stream >> 4) & 0xFFFFFFFFu);
    return RAD_OK;
}

int set_overlap(RadTape rt, int i, int on) {
    (void)rt; (void)i; (void)on;
    return RAD_OK;
}

int diff(RadTape ra, RadTape rb, char* why, int cap) {
    const Tape* a = (const Tape*)ra;
    const Tape* b = (const Tape*)rb;
    auto say = [&](int at, const char* msg) {
        if (why && cap > 0) std::snprintf(why, (size_t)cap, "segment %d: %s", at, msg);
        return at;
    };
    if (!a || !b) return say(0, "null tape");
    const size_t n = std::min(a->segs.size(), b->segs.size());
    for (size_t i = 0; i < n; ++i) {
        const Seg& x = a->segs[i];
        const Seg& y = b->segs[i];
        if (x.kind != y.kind || x.stream != y.stream || x.n_nodes != y.n_nodes ||
            x.op_hash != y.op_hash || x.ev != y.ev) {
            char msg[256];
            std::snprintf(msg, sizeof msg,
                          "kind %u vs %u, nodes %zu vs %zu, launches %u vs %u, hash %llx vs %llx",
                          (unsigned)x.kind, (unsigned)y.kind, x.n_nodes, y.n_nodes,
                          x.launches, y.launches,
                          (unsigned long long)x.op_hash, (unsigned long long)y.op_hash);
            return say((int)i, msg);
        }
    }
    if (a->segs.size() != b->segs.size()) {
        char msg[128];
        std::snprintf(msg, sizeof msg, "segment count %zu vs %zu", a->segs.size(), b->segs.size());
        return say((int)n, msg);
    }
    return -1;
}

int play_range_graphs(Tape* t, int a, int b) {
    if (a >= b) return RAD_OK;
    static const bool kSuper = env_on("BRILLIANCE_HIP_GRAPH_SUPER", true);
    if (kSuper && b - a >= 2) {
        hipStream_t s0 = nullptr;
        int non_empty = 0;
        bool same_stream = true;
        for (int i = a; i < b; ++i) {
            const Seg& seg = t->segs[(size_t)i];
            if (seg.kind != RecKind::Graph) { same_stream = false; break; }
            if (!seg.graph || !seg.exec) continue;
            if (!s0) s0 = seg.stream;
            else if (seg.stream != s0) { same_stream = false; break; }
            ++non_empty;
        }
        if (same_stream && non_empty >= 2 && s0) {
            const uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
            SuperEntry& se = t->supers[key];
            if (se.exec) {
                HIP_TRY("graph_launch_super", hipGraphLaunch(se.exec, se.stream));
                return RAD_OK;
            }
            ++se.hits;
            if (!se.failed && se.hits >= 2 && t->supers.size() <= 32) {
                hipGraph_t mg = nullptr;
                hipError_t e = hipGraphCreate(&mg, 0);
                if (e == hipSuccess && mg) {
                    hipGraphNode_t prev = nullptr;
                    for (int i = a; i < b && e == hipSuccess; ++i) {
                        const Seg& seg = t->segs[(size_t)i];
                        if (!seg.graph) continue;
                        hipGraphNode_t node = nullptr;
                        e = hipGraphAddChildGraphNode(&node, mg, prev ? &prev : nullptr,
                                                      prev ? 1 : 0, seg.graph);
                        prev = node;
                    }
                    hipGraphExec_t me = nullptr;
                    if (e == hipSuccess) e = hipGraphInstantiate(&me, mg, nullptr, nullptr, 0);
                    if (e == hipSuccess && me) {
                        se.graph = mg;
                        se.exec = me;
                        se.stream = s0;
                        HIP_TRY("graph_launch_super_new", hipGraphLaunch(se.exec, se.stream));
                        return RAD_OK;
                    }
                    if (me) (void)hipGraphExecDestroy(me);
                    (void)hipGraphDestroy(mg);
                }
                clear_sticky(e);
                se.failed = true;
            }
        }
    }
    for (int i = a; i < b; ++i) {
        const Seg& seg = t->segs[(size_t)i];
        if (seg.exec) {
            HIP_TRY("graph_launch", hipGraphLaunch(seg.exec, seg.stream));
        }
    }
    return RAD_OK;
}

int play(RadTape rt, int from, int to) {
    Tape* t = (Tape*)rt;
    if (!t || from < 0 || to > (int)t->segs.size() || from > to) {
        device_set_error("hip tape: invalid play range [%d, %d)", from, to);
        return RAD_E_INVAL;
    }
    ++t_pause;
    int rc = RAD_OK;
    int i = from;
    while (i < to && rc >= 0) {
        if (t->segs[(size_t)i].kind == RecKind::Graph) {
            int j = i + 1;
            while (j < to && t->segs[(size_t)j].kind == RecKind::Graph) ++j;
            rc = play_range_graphs(t, i, j);
            i = j;
            continue;
        }
        const Seg& seg = t->segs[(size_t)i];
        if (seg.kind == RecKind::EventRecord) {
            rc = n_event_record(seg.ev, (RadStream)seg.stream);
        } else if (seg.kind == RecKind::EventWait) {
            rc = n_event_wait((RadStream)seg.stream, seg.ev);
        }
        ++i;
    }
    --t_pause;
    return rc;
}

void destroy(RadTape rt) {
    free_tape((Tape*)rt);
}

void before_launch(RadStream s) {
    before_submit((hipStream_t)s);
}

}  // namespace hip_tape

namespace beacon {
bool hip_tape_is_capturing() { return hip_tape::capturing(); }
void hip_tape_flush_capture() {
    if (hip_tape::capturing()) hip_tape::seal_segment(true);
}
}  // namespace beacon

int n_event_record(RadEvent ev, RadStream s) {
    auto* e = (NEv*)ev;
    if (!e || !s) {
        device_set_error("rad_event_record: null %s", e ? "stream" : "event");
        return RAD_E_INVAL;
    }
    const bool tape_ev = hip_tape::active();
    if (tape_ev) hip_tape::seal_segment(true);
    const hipError_t r = hipEventRecord(e->ev, (hipStream_t)s);
    if (r != hipSuccess) {
        (void)observed("event_record", r, HipUse::Move);
        // Only the documented cross-card mismatch permits replacing an event.
        // An asynchronous launch failure must never become a successful retry.
        if (r != hipErrorInvalidHandle) return hip_fail(r, "hipEventRecord");
        clear_sticky(r);
        int sd = -1;
        HIP_TRY("event_stream", hipStreamGetDevice((hipStream_t)s, &sd));
        if (sd < 0 || sd == e->dev) {
            (void)observed("event_record", r);
            return hip_fail(r, "hipEventRecord");
        }
        RAD_TRY(event_move(e, sd));
        HIP_TRY("event_rerecord", hipEventRecord(e->ev, (hipStream_t)s));
    }
    const uint64_t k = slog::note(s, 'R', e, s, 0, 0);
    e->last_serial.store(k, std::memory_order_relaxed);
    e->last_stream.store(s, std::memory_order_release);
    if (tape_ev) hip_tape::note_event(hip_tape::RecKind::EventRecord, ev, (hipStream_t)s);
    return RAD_OK;
}

int n_event_wait(RadStream s, RadEvent ev) {
    auto* e = (NEv*)ev;
    if (!e || !s) {
        device_set_error("rad_event_wait: null %s", e ? "stream" : "event");
        return RAD_E_INVAL;
    }
    const bool tape_ev = hip_tape::active();
    if (tape_ev) hip_tape::seal_segment(true);
    HIP_TRY("stream_wait", hipStreamWaitEvent((hipStream_t)s, e->ev, 0));
    (void)slog::note(s, 'W', e, e->last_stream.load(std::memory_order_acquire),
                     e->last_serial.load(std::memory_order_relaxed), 0);
    if (tape_ev) hip_tape::note_event(hip_tape::RecKind::EventWait, ev, (hipStream_t)s);
    return RAD_OK;
}

int n_event_query(RadEvent ev) {
    auto* e = (NEv*)ev;
    if (!e) return RAD_E_INVAL;
    if (hip_tape::capturing()) hip_tape::seal_segment(true);
    const hipError_t r = hipEventQuery(e->ev);
    if (r == hipSuccess) {
        stall::progress();
        return 1;
    }
    if (r == hipErrorNotReady) {
        clear_sticky(r);
        return 0;
    }
    (void)observed("event_query", r);
    return hip_fail(r, "hipEventQuery");
}

int n_event_sync(RadEvent ev) {
    auto* e = (NEv*)ev;
    if (!e) return RAD_E_INVAL;
    if (!(e->flags & RAD_EVENT_HOST_WAIT)) {
        /* The contract every backend keeps (device.h, rad_event_create_as). */
        device_set_error("rad_event_sync: the event was made without RAD_EVENT_HOST_WAIT");
        return RAD_E_INVAL;
    }
    if (hip_tape::capturing()) hip_tape::seal_segment(true);
    stall::Wait w;
    HIP_TRY("event_sync", hipEventSynchronize(e->ev), HipUse::Fence);
    return RAD_OK;
}

int n_event_elapsed_ms(RadEvent a, RadEvent b, float* out) {
    auto* ea = (NEv*)a;
    auto* eb = (NEv*)b;
    if (!ea || !eb || !out) return RAD_E_INVAL;
    HIP_TRY("event_elapsed", hipEventElapsedTime(out, ea->ev, eb->ev));
    return RAD_OK;
}

/* A HIP launch acquires at system scope already, so host writes made before it are visible to it;
 * there is nothing to widen. */
void n_host_wrote(void) {}

/* ------------------------------------------------------------------ copies and fills */

/* False, with the error set, when [p, p + bytes) starts in an elastic reservation and is not backed
 * to its end. Every copy and fill asks it for each end before HIP is called; it is defined with the
 * elastic memory below, which says why. */
bool vm_backed(const void* p, int64_t bytes, const char* what);
/* Whether `p` lies in an elastic reservation, backed or not. */
bool vm_elastic(const void* p, int64_t* available = nullptr);

/* COPIES AS KERNELS WHILE THE RUNTIME'S COPY ENGINES ARE ON (specdec-sdma, 2026-11-20).
 *
 * With BRILLIANCE_SDMA=1 hipMemcpyAsync goes to an SDMA engine, and on gfx1201 with HIP 7.16 a copy
 * issued behind hipEventRecord can run before the kernels ahead of it on the same stream have
 * finished (rocm-systems#12571's class). The engine's per-step metadata lives in single device
 * buffers that stream order alone protects: the step batch's staging slab (sched/batch.h, Set), a
 * plugin's derived buffers (BatchBuilder::run_derivations), the coupled drafter's draws. An upload
 * that overtakes the pass still reading the previous step's values changes that pass's result: a
 * drafter's acceptance read as 0 where the host counted 7 stopped the engine on its first requests.
 * So while the copy engines are on, every copy up to kKernelCopyMax bytes between memory the card
 * reaches (device memory, pinned or mapped host memory) runs as a kernel on the stream's compute
 * queue (win/device/hip_copy.hip), which the queue orders with the kernels around it; larger copies
 * -- the expert mover's uploads, what the copy engines are for -- and copies of pageable memory keep
 * the runtime's. With the copy engines off (the default) the runtime's copies are blit kernels on
 * the compute queue already, and nothing changes.
 *
 * BRILLIANCE_COPY_KERNELS: auto (default, as above), on (also with the copy engines off), off (never;
 * the runtime's copies only, for an A/B). */
constexpr int64_t kKernelCopyMax = 256 << 10;

/* Hybrid SDMA / compute-blit cutoff (BRILLIANCE_SDMA_MIN_KIB, default 4096 KiB = 4 MiB):
 * With BRILLIANCE_SDMA=1, small copies and decode-sized hot-expert swap lists (<= cutoff) run as
 * compute-queue blit kernels (brl_hip_copy), eliminating Windows WDDM SDMA cross-queue sync
 * overhead on decode while preserving full SDMA throughput on bulk prefill/KV staging (> cutoff).
 * Set BRILLIANCE_SDMA_MIN_KIB=0 to restore legacy 256 KiB / always-SDMA list behavior. */
int64_t sdma_min_bytes() {
    static const int64_t lim = [] {
        const char* v = std::getenv("BRILLIANCE_SDMA_MIN_KIB");
        if (!v || !*v) return (int64_t)(4096LL << 10);
        char* end = nullptr;
        const long long kb = std::strtoll(v, &end, 10);
        if (end == v || *end || kb < 0) return (int64_t)(4096LL << 10);
        return kb == 0 ? kKernelCopyMax : (int64_t)kb * 1024LL;
    }();
    return lim;
}

bool copy_kernels() {
    static const bool on = [] {
        const char* v = std::getenv("BRILLIANCE_COPY_KERNELS");
        const char* pal = std::getenv("PAL_DISABLE_SDMA");   /* runtime_defaults has run by now */
        const bool sdma = !(pal && *pal && std::strcmp(pal, "0") != 0);
        const bool forced_on = v && (std::strcmp(v, "on") == 0 || std::strcmp(v, "1") == 0);
        const bool forced_off = v && (std::strcmp(v, "off") == 0 || std::strcmp(v, "0") == 0);
        const bool k = forced_on || (!forced_off && sdma);
        RAD_INFO("device: small copies and the step batch's ranged uploads run as %s (copy engines "
                 "%s; BRILLIANCE_COPY_KERNELS=%s)",
                 k ? "kernels on the stream's compute queue" : "the runtime's hipMemcpyAsync",
                 sdma ? "on" : "off", v && *v ? v : "auto");
        return k;
    }();
    return on;
}

bool list_copy_kernels_on() {
    static const bool on = [] {
        const char* v = std::getenv("BRILLIANCE_SDMA_MIN_KIB");
        if (!v || !*v) return true;
        return std::strtoll(v, nullptr, 10) > 0;
    }();
    return on && copy_kernels();
}

/* Whether the card reaches `p` at all, by some address: device memory, or pinned or mapped host
 * memory. Pageable memory (this backend's RAD_MEM_HOST, or memory HIP never registered) it does
 * not. This admits a copy; it does NOT say a kernel may be handed `p` itself: a registered view's
 * host address is not the cards' (kernel_addr below), and only the runtime's copies take either. */
bool card_reaches(const void* p) {
    const int k = rec_kind(p);
    if (k == RAD_MEM_DEVICE || k == RAD_MEM_HOST_PINNED || k == RAD_MEM_HOST_MAPPED) return true;
    if (k == RAD_MEM_HOST) return false;
    hipPointerAttribute_t a{};
    if (!hip_ok("card_pointer", hipPointerGetAttributes(&a, p), HipUse::Pointer)) {
        return false;
    }
    return a.type == hipMemoryTypeDevice || a.type == hipMemoryTypeHost;
}

/* THE ADDRESS A COPY KERNEL IS GIVEN FOR [p, p + bytes), or null when there is none (the decision
 * is brt/copy_list.h's kernel_address, which win/tests/brt_copy_list_test.cpp drives).
 *
 * A kernel dereferences what it is handed, on the card. hipMalloc memory and a hipHostMalloc pin
 * have one address. A VIEW REGISTERED WITH hipHostRegister (map_file, map_shared) HAS ITS OWN
 * DEVICE ADDRESS on Windows (measured 2026-11-17, map_file above), so its host address handed to a
 * kernel is an address the card never mapped: a GPU page fault. A view is therefore translated
 * here, by HIP's own answer for the view's base on the card the stream is on (a card's address
 * for it is that card's, hipHostGetDevicePointer reads the current card), plus the offset; when
 * HIP gives none, there is no kernel address. Memory this backend did not make is taken as it
 * stands only when HIP says it is device memory, or host memory whose device address is the same.
 * A caller with no kernel address uses the runtime's copy, which takes either address, or refuses
 * (the converting copy, which has no runtime form).
 *
 * `elastic`: the caller has already found `p` in an elastic reservation (vm_elastic), which is
 * device memory at its own address; HIP is not asked again. `lost` (may be null) is set when the
 * card does reach the memory and only the kernel's address is missing. */
const void* kernel_addr(const void* p, int64_t bytes, RadStream s, bool elastic = false,
                        bool* lost = nullptr) {
    using brl::brt::CopyMem;
    brl::brt::CopyEnd e;
    e.host = (uintptr_t)p;
    const RecAt r = rec_at(p);
    e.available = r.available;
    if (elastic && r.kind < 0) {
        e.mem = CopyMem::Device;
    } else if (r.view) {
        e.mem = CopyMem::View;
        e.base = r.base;
        rad::OnStreamCard on((void*)s);
        if (!on.status()) {
            /* The address the engine's own kernels already read a view by (rad_dev_device_ptr, the
             * n-gram gather), checked against hipHostGetDevicePointer: both must answer, alike. */
            void* const by_attr = n_device_ptr((void*)r.base);
            void* by_map = nullptr;
            if (hip_ok("view_device_ptr", hipHostGetDevicePointer(&by_map, (void*)r.base, 0), HipUse::Pointer) &&
                by_attr && by_attr == by_map)
                e.device = (uintptr_t)by_attr;
        }
        /* ~OnStreamCard puts the thread back on its card. */
    } else if (r.kind == RAD_MEM_DEVICE) {
        e.mem = CopyMem::Device;
    } else if (r.kind == RAD_MEM_HOST_PINNED || r.kind == RAD_MEM_HOST_MAPPED) {
        e.mem = CopyMem::Pinned;
    } else if (r.kind == RAD_MEM_HOST) {
        e.mem = CopyMem::Pageable;
    } else if (p) {
        hipPointerAttribute_t a{};
        if (hip_ok("card_pointer", hipPointerGetAttributes(&a, p), HipUse::Pointer)) {
            if (a.type == hipMemoryTypeDevice) {
                e.mem = CopyMem::HipDevice;
            } else if (a.type == hipMemoryTypeHost) {
                e.mem = CopyMem::HipHost;
                e.device = (uintptr_t)a.devicePointer;
            }
        }
    }
    const uintptr_t k = brl::brt::kernel_address(e, bytes);
    if (!k && lost && (e.mem == CopyMem::View || e.mem == CopyMem::HipHost)) *lost = true;
    return (const void*)k;
}

/* Said once: a copy that the copy kernels would have taken went to the runtime instead, because
 * an end of it has no address a kernel may be given. Stream order then rests on the runtime's. */
void note_no_kernel_addr(const char* what, const void* dst, const void* src) {
    static std::atomic<bool> said{false};
    if (!said.exchange(true))
        RAD_INFO("device: %s(%p <- %p): an end of this copy has no address a kernel may be given "
                 "(a registered view HIP gave no device address for, or host memory mapped "
                 "elsewhere for the cards); such copies use the runtime's hipMemcpyAsync", what, dst,
                 src);
}

int n_memcpy_async(void* dst, const void* src, int64_t bytes, RadStream s) {
    if (bytes == 0) return RAD_OK;
    if (!dst || !src || bytes < 0 || !s) {
        device_set_error("rad_memcpy_async(%p <- %p, %lld): null pointer, negative size or null stream",
                         dst, src, (long long)bytes);
        return RAD_E_INVAL;
    }
    if (!vm_backed(dst, bytes, "rad_memcpy_async") || !vm_backed(src, bytes, "rad_memcpy_async"))
        return RAD_E_INVAL;
    hip_tape::before_submit((hipStream_t)s);
    if (bytes <= sdma_min_bytes() && copy_kernels()) {
        /* The kernel's addresses, never a view's host address (kernel_addr); an end the card does
         * not reach (pageable memory) has none, and the copy is the runtime's, as before. */
        bool lost = false;
        const void* kd = kernel_addr(dst, bytes, s, false, &lost);
        const void* ks = kd ? kernel_addr(src, bytes, s, false, &lost) : nullptr;
        if (kd && ks) {
            if (const int rc = brl_hip_copy(const_cast<void*>(kd), ks, (uint64_t)bytes, s); rc < 0)
                return hip_fail(observed("launch_copy", static_cast<hipError_t>(-rc)), "brl_copy (a small copy's kernel)");
            (void)slog::note(s, 'C', nullptr, nullptr, 0, bytes);
            slog::note_copy(dst, bytes, s, 'C');
            return RAD_OK;
        }
        if (lost) note_no_kernel_addr("rad_memcpy_async", dst, src);
    }
    HIP_TRY("copy", hipMemcpyAsync(dst, src, (size_t)bytes, hipMemcpyDefault, (hipStream_t)s));
    (void)slog::note(s, 'C', nullptr, nullptr, 0, bytes);
    slog::note_copy(dst, bytes, s, 'C');
    return RAD_OK;
}

int n_memcpy_2d_async(void* dst, int64_t dpitch, const void* src, int64_t spitch, int64_t width,
                      int64_t height, RadStream s) {
    if (width == 0 || height == 0) return RAD_OK;
    if (!dst || !src || !s || width < 0 || height < 0 || dpitch < width || spitch < width) {
        device_set_error("rad_memcpy_2d_async: null pointer or stream, or a pitch below the width");
        return RAD_E_INVAL;
    }
    int64_t dext, sext;
    if (!brl::brt::pitched_span(dpitch, width, height, dext) ||
        !brl::brt::pitched_span(spitch, width, height, sext)) {
        device_set_error("rad_memcpy_2d_async: rectangle size overflow");
        return RAD_E_INVAL;
    }
    if (!vm_backed(dst, dext, "rad_memcpy_2d_async") ||
        !vm_backed(src, sext, "rad_memcpy_2d_async")) return RAD_E_INVAL;
    hip_tape::before_submit((hipStream_t)s);
    if (dext <= kKernelCopyMax && sext <= kKernelCopyMax &&
        copy_kernels()) {
        bool lost = false;
        const void* kd = kernel_addr(dst, dext, s, false, &lost);
        const void* ks = kd ? kernel_addr(src, sext, s, false, &lost) : nullptr;
        if (kd && ks) {
            if (const int rc = brl_hip_copy2d(const_cast<void*>(kd), (uint64_t)dpitch, ks, (uint64_t)spitch,
                               (uint64_t)width, (uint64_t)height, s); rc < 0)
                return hip_fail(observed("launch_copy_2d", static_cast<hipError_t>(-rc)), "brl_copy2d (a small pitched copy's kernel)");
            (void)slog::note(s, 'C', nullptr, nullptr, 0, width * height);
            slog::note_copy(dst, dext, s, '2');
            return RAD_OK;
        }
        if (lost) note_no_kernel_addr("rad_memcpy_2d_async", dst, src);
    }
    hipError_t e = hipMemcpy2DAsync(dst, (size_t)dpitch, src, (size_t)spitch, (size_t)width,
                                    (size_t)height, hipMemcpyDefault, (hipStream_t)s);
    /* IN ELASTIC MEMORY THE RUNTIME'S PITCHED COPY STOPS AT ONE MAPPING. It checks the rectangle's
     * extent, (height - 1) * pitch + width, against the mapping the address lies in
     * (validateMemoryObject, hip_memory.cpp: validateRegion on the sub-buffer), where the plain
     * copy checks against the whole reservation. So a rectangle longer than a mapping, 2 MiB in a
     * pool and 64 MiB in a paged allocation, is refused with hipErrorInvalidValue, however well it
     * is backed: a KV checkpoint's layer rows (kv.cpp) are one. Such a copy goes row by row
     * through the plain copy, on the same stream and so in the same order; rows that touch are
     * one copy. */
    if (e == hipErrorInvalidValue && (vm_elastic(dst) || vm_elastic(src))) {
        clear_sticky(e);
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            RAD_INFO("device: a pitched copy longer than one mapping of elastic memory goes row by "
                     "row (first: %lld rows of %s, %s apart); the runtime's own stops at a mapping",
                     (long long)height, humanb(width).c_str(),
                     humanb(vm_elastic(dst) ? dpitch : spitch).c_str());
        char* d = static_cast<char*>(dst);
        const char* f = static_cast<const char*>(src);
        e = hipSuccess;
        if (dpitch == width && spitch == width)
            e = hipMemcpyAsync(d, f, (size_t)(width * height), hipMemcpyDefault, (hipStream_t)s);
        else
            for (int64_t r = 0; r < height && e == hipSuccess; ++r)
                e = hipMemcpyAsync(d + r * dpitch, f + r * spitch, (size_t)width, hipMemcpyDefault,
                                   (hipStream_t)s);
    }
    (void)observed("copy_2d", e);
    if (e != hipSuccess) return hip_fail(e, "hipMemcpy2DAsync");
    (void)slog::note(s, 'C', nullptr, nullptr, 0, width * height);
    slog::note_copy(dst, dext, s, '2');
    return RAD_OK;
}

/* THE CONVERTING PITCHED COPY (rad_memcpy_2d_cvt_async; Radiance 2.6.0): f32 to bf16 or f16 and
 * back, `n` elements a row, one kernel on the stream's compute queue (win/device/hip_copy.hip, the
 * AQL backend's kernels through the same core/device/cvt.h, so every element rounds as on Linux and
 * on the host backend). Its caller is the KV checkpoint narrowed by --checkpoint-dtype bf16|f16
 * (core/mem/kv.cpp): narrowed on the way out, widened on the way back. Equal dtypes never reach a
 * backend (the dispatcher hands them to the plain pitched copy).
 *
 * The checks are the AQL backend's (aql.cpp, a_memcpy_2d_cvt_async), which the host backend makes
 * too, so a caller bug fails the same way everywhere: a pair it does not convert is refused
 * (RAD_E_UNSUPPORTED), a base or pitch off its element or a pitch shorter than its row is invalid,
 * and pageable memory is refused (the kernel converts in place, across the link for pinned host
 * memory). A kernel reads and writes through the virtual address, so a rectangle longer than one
 * mapping of elastic memory needs no row-by-row fallback here, unlike the runtime's pitched copy. */
int n_memcpy_2d_cvt_async(void* dst, int64_t dpitch, int dst_dtype, const void* src,
                          int64_t spitch, int src_dtype, int64_t n, int64_t height, RadStream s) {
    if (!s) {
        device_set_error("rad_memcpy_2d_cvt_async: null stream");
        return RAD_E_INVAL;
    }
    if (!rad_cvt::pair_ok(dst_dtype, src_dtype)) {
        device_set_error("rad_memcpy_2d_cvt_async: no conversion from dtype %d to %d (f32 to "
                         "bf16 or f16 and back)", src_dtype, dst_dtype);
        return RAD_E_UNSUPPORTED;
    }
    if (n == 0 || height == 0) return RAD_OK;
    if (n < 0 || n > INT64_MAX / 4) {
        device_set_error("rad_memcpy_2d_cvt_async: invalid row size");
        return RAD_E_INVAL;
    }
    const int64_t dw = rad_dtype_bytes((uint32_t)dst_dtype, n);
    const int64_t sw = rad_dtype_bytes((uint32_t)src_dtype, n);
    const int64_t de = rad_dtype_bytes((uint32_t)dst_dtype, 1);
    const int64_t se = rad_dtype_bytes((uint32_t)src_dtype, 1);
    if (!dst || !src || n < 0 || height < 0 || dpitch < dw || spitch < sw ||
        ((uint64_t)(uintptr_t)dst | (uint64_t)dpitch) % (uint64_t)de ||
        ((uint64_t)(uintptr_t)src | (uint64_t)spitch) % (uint64_t)se) {
        device_set_error("rad_memcpy_2d_cvt_async(%p <- %p): n=%lld h=%lld dpitch=%lld "
                         "spitch=%lld -- each side's base and pitch on its element, and no pitch "
                         "shorter than its row", dst, src, (long long)n, (long long)height,
                         (long long)dpitch, (long long)spitch);
        return RAD_E_INVAL;
    }
    int64_t dext, sext;
    if (!brl::brt::pitched_span(dpitch, dw, height, dext) ||
        !brl::brt::pitched_span(spitch, sw, height, sext)) {
        device_set_error("rad_memcpy_2d_cvt_async: rectangle size overflow");
        return RAD_E_INVAL;
    }
    if (!vm_backed(dst, dext, "rad_memcpy_2d_cvt_async") ||
        !vm_backed(src, sext, "rad_memcpy_2d_cvt_async"))
        return RAD_E_INVAL;
    hip_tape::before_submit((hipStream_t)s);
    /* There is no runtime form of this copy: without an address a kernel may be given (device or
     * pinned host memory as it stands, a view by its device address; kernel_addr), it is refused,
     * never launched on a host address the card did not map. */
    bool lost = false;
    const void* kd = kernel_addr(dst, dext, s, false, &lost);
    const void* ks = kd ? kernel_addr(src, sext, s, false, &lost) : nullptr;
    if (!kd || !ks) {
        if (lost)
            device_set_error("rad_memcpy_2d_cvt_async(%p <- %p): a side has no address a kernel may "
                             "be given (a mapped file or section view HIP gave no device address "
                             "for, or host memory mapped elsewhere for the cards)", dst, src);
        else
            device_set_error("rad_memcpy_2d_cvt_async(%p <- %p): both sides must be memory the card "
                             "reaches (device or pinned host)", dst, src);
        return RAD_E_UNSUPPORTED;
    }
    if (const int rc = brl_hip_cvt2d(const_cast<void*>(kd), (uint64_t)dpitch, dst_dtype, ks, (uint64_t)spitch, src_dtype,
                      (uint64_t)n, (uint64_t)height, s); rc < 0)
        return hip_fail(observed("launch_convert", static_cast<hipError_t>(-rc)), "brl_cvt2d (the converting pitched copy's kernel)");
    (void)slog::note(s, 'C', nullptr, nullptr, 0, sw * height);
    slog::note_copy(dst, dext, s, '2');
    return RAD_OK;
}

/* PAGEABLE MEMORY IS REFUSED, as the AQL backend refuses it (device.h, contract note 1):
 * RAD_MEM_HOST is memory the device has never been shown. Kept identical so a path that works here
 * works on Linux. Checked against the record before HIP is asked, so the refusal does not depend on
 * what this runtime version does with such a pointer. */
int n_memset_async(void* dst, int value, int64_t bytes, RadStream s) {
    if (bytes == 0) return RAD_OK;
    if (!dst || bytes < 0 || !s) {
        device_set_error("rad_memset_async(%p, %lld): null pointer, negative size or null stream",
                         dst, (long long)bytes);
        return RAD_E_INVAL;
    }
    if (rec_kind(dst) == RAD_MEM_HOST) {
        device_set_error("rad_memset_async(%p, %lld): the destination is not device-accessible "
                         "-- RAD_MEM_HOST is pageable and the GPU has never seen it. Use "
                         "RAD_MEM_HOST_PINNED or RAD_MEM_HOST_MAPPED, or memset it on the host.",
                         dst, (long long)bytes);
        return RAD_E_UNSUPPORTED;
    }
    if (!vm_backed(dst, bytes, "rad_memset_async")) return RAD_E_INVAL;
    hip_tape::before_submit((hipStream_t)s);
    HIP_TRY("memset", hipMemsetAsync(dst, value, (size_t)bytes, (hipStream_t)s));
    slog::note_copy(dst, bytes, s, 'M');
    return RAD_OK;
}

/* Whether the host may read `p` in place: this backend's host memory, or memory HIP says is the
 * host's. The ranged copy reads its range list on the host (below), so a list in device memory is
 * refused instead of faulting the process. */
bool host_readable(const void* p) {
    const int k = rec_kind(p);
    if (k == RAD_MEM_HOST_PINNED || k == RAD_MEM_HOST_MAPPED || k == RAD_MEM_HOST) return true;
    if (k == RAD_MEM_DEVICE) return false;
    hipPointerAttribute_t a{};
    if (!hip_ok("host_pointer", hipPointerGetAttributes(&a, p), HipUse::Pointer)) {
        return true;   /* HIP never saw it: ordinary process memory */
    }
    /* Unregistered is ordinary process memory too; only the card's own memory is out of reach. */
    return a.type != hipMemoryTypeDevice && a.type != hipMemoryTypeArray;
}

/* THE RANGED COPY. While the copy engines are on (copy_kernels above), one kernel on the stream's
 * compute queue (win/device/hip_copy.hip), as on Linux (the core's aql_blit.hip, left out of this
 * build with the rest of the AQL backend): the step batch's staging slab is single and stream order
 * must hold for it. The kernel reads the range list when it runs, from the pinned memory beside the
 * source, which the contract allows.
 *
 * Otherwise hipMemcpyAsync calls on the same stream (blit kernels on the compute queue with the
 * copy engines off): the prefix, then each range in list order (adjacent ranges, contiguous at both
 * ends, merged into one call). Same stream, so every piece reads the source as it stands when the
 * stream reaches it, and a range written over the prefix lands after it, as the kernel's contract
 * has it. The list is read here, at the call: it stays unchanged from the call until the stream
 * passes the copy, and its callers write it on the host before the call (sched/batch.cpp,
 * kvstream/stage.cpp). The cost is a runtime call per merged range instead of one dispatch.
 *
 * The checks are the AQL backend's (aql.cpp, a_memcpy_ranges_async), which the host backend makes
 * too, so a caller bug fails the same way everywhere: a prefix not a multiple of 16 or a base off 16
 * bytes is refused, and so is pageable memory. Every range is checked before any copy is issued, so
 * a refused call enqueues nothing. */
int n_memcpy_ranges_async(void* dst, const void* src, int64_t prefix, const RadCopyRange* ranges,
                          int n, RadStream s) {
    if (!s) {
        device_set_error("rad_memcpy_ranges_async: null stream");
        return RAD_E_INVAL;
    }
    if (prefix < 0 || (prefix & 15) || n < 0 || (n > 0 && !ranges)) {
        device_set_error("rad_memcpy_ranges_async: prefix %lld (a multiple of 16), %d ranges",
                         (long long)prefix, n);
        return RAD_E_INVAL;
    }
    if (prefix == 0 && n == 0) return RAD_OK;
    // Validate the list itself before reading it. Resolve the base allocations
    // once, before any offset can turn an overrun into an unrelated address.
    int64_t dleft, sleft, rleft = -1;
    const int dk = rec_kind(dst, &dleft), sk = rec_kind(src, &sleft);
    const int rk = n > 0 ? rec_kind(ranges, &rleft) : -1;
    const bool dvm = dk < 0 && vm_elastic(dst, &dleft);
    const bool svm = sk < 0 && vm_elastic(src, &sleft);
    if (!brl::brt::copy_span(ranges, rleft, 0, (int64_t)n * sizeof(RadCopyRange)) ||
        !brl::brt::copy_span(dst, dleft, 0, prefix) || !brl::brt::copy_span(src, sleft, 0, prefix)) {
        device_set_error("rad_memcpy_ranges_async: prefix or range list exceeds allocation");
        return RAD_E_INVAL;
    }
    if (!dst || !src || dk == RAD_MEM_HOST || sk == RAD_MEM_HOST ||
        (dk < 0 && !dvm && !card_reaches(dst)) ||
        (sk < 0 && !svm && !card_reaches(src)) ||
        (n > 0 && (rk == RAD_MEM_HOST || rk == RAD_MEM_DEVICE ||
                   (rk < 0 && (!host_readable(ranges) || !card_reaches(ranges))))) ||
        (((uintptr_t)dst | (uintptr_t)src) & 15)) {
        device_set_error("rad_memcpy_ranges_async(%p <- %p, ranges %p): every address must be one "
                         "the card reaches, the range list one the host reads too, and both bases "
                         "16-byte aligned", dst, src, (const void*)ranges);
        return RAD_E_UNSUPPORTED;
    }
    for (int i = 0; i < n; ++i) {
        const RadCopyRange& r = ranges[i];
        if (r.src < 0 || r.dst < 0 || r.bytes < 0 || ((r.src | r.dst | r.bytes) & 3) ||
            !brl::brt::copy_span(src, sleft, r.src, r.bytes) ||
            !brl::brt::copy_span(dst, dleft, r.dst, r.bytes)) {
            device_set_error("rad_memcpy_ranges_async: range %d (%lld -> %lld, %lld bytes) must have valid extents and "
                             "three non-negative multiples of four", i, (long long)r.src,
                             (long long)r.dst, (long long)r.bytes);
            return RAD_E_INVAL;
        }
    }
    char* d = static_cast<char*>(dst);
    const char* f = static_cast<const char*>(src);
    /* With the rest of the checks, before anything is issued. */
    if (prefix > 0 && (!vm_backed(d, prefix, "rad_memcpy_ranges_async") ||
                       !vm_backed(f, prefix, "rad_memcpy_ranges_async")))
        return RAD_E_INVAL;
    for (int i = 0; i < n; ++i)
        if (ranges[i].bytes > 0 &&
            (!vm_backed(d + ranges[i].dst, ranges[i].bytes, "rad_memcpy_ranges_async") ||
             !vm_backed(f + ranges[i].src, ranges[i].bytes, "rad_memcpy_ranges_async")))
            return RAD_E_INVAL;
    hipStream_t hs = (hipStream_t)s;
    hip_tape::before_submit(hs);
    /* The kernel's addresses for both bases and for the range list it reads (kernel_addr): every
     * range was checked against its allocation above, so a view's base stands for all of them. */
    const void* kd = nullptr;
    const void* ks = nullptr;
    const void* kr = nullptr;
    bool kernel = copy_kernels();
    if (kernel) {
        kd = kernel_addr(d, 0, s, dvm);
        ks = kd ? kernel_addr(f, 0, s, svm) : nullptr;
        kr = ks && n > 0 ? kernel_addr(ranges, (int64_t)n * (int64_t)sizeof(RadCopyRange), s) : nullptr;
        kernel = kd && ks && (n == 0 || kr);
        /* Every address passed the checks above, so the card reaches each; one of them has no
         * address a kernel may be given, and the list goes to the runtime's copies below. */
        if (!kernel) note_no_kernel_addr("rad_memcpy_ranges_async", dst, src);
    }
    if (kernel) {
        /* The list is walked here by its host address; each launch is handed the card's address
         * of the part it reads. */
        const int rc = brl::brt::ordered_ranges(prefix, ranges, n,
            [&](int64_t part_prefix, const RadCopyRange* part, int count) {
                const RadCopyRange* on_card = count > 0
                    ? reinterpret_cast<const RadCopyRange*>(static_cast<const char*>(kr) +
                          (reinterpret_cast<const char*>(part) - reinterpret_cast<const char*>(ranges)))
                    : nullptr;
                return brl_hip_copy_ranges(const_cast<void*>(kd), ks, (uint64_t)part_prefix, on_card,
                                           count, s);
            });
        if (rc < 0)
            return hip_fail(observed("launch_ranges", static_cast<hipError_t>(-rc)),
                            "brl_copy_ranges (the ranged copy's kernel)");
        if (prefix > 0) slog::note_copy(d, prefix, s, 'G');
        for (int i = 0; i < n; ++i)
            if (ranges[i].bytes > 0) slog::note_copy(d + ranges[i].dst, ranges[i].bytes, s, 'G');
        (void)slog::note(s, 'G', nullptr, nullptr, 0, prefix);
        return RAD_OK;
    }
    if (prefix > 0) HIP_TRY("copy_prefix", hipMemcpyAsync(d, f, (size_t)prefix, hipMemcpyDefault, hs));
    if (prefix > 0) slog::note_copy(d, prefix, s, 'G');
    int64_t cs = 0, cd = 0, cb = 0;   /* the merged range being gathered */
    for (int i = 0; i <= n; ++i) {
        if (i < n) {
            const RadCopyRange& r = ranges[i];
            if (r.bytes == 0) continue;
            if (cb > 0 && cs + cb == r.src && cd + cb == r.dst) {
                cb += r.bytes;
                continue;
            }
        }
        if (cb > 0) HIP_TRY("copy_range", hipMemcpyAsync(d + cd, f + cs, (size_t)cb, hipMemcpyDefault, hs));
        if (cb > 0) slog::note_copy(d + cd, cb, s, 'G');
        if (i < n) {
            cs = ranges[i].src;
            cd = ranges[i].dst;
            cb = ranges[i].bytes;
        }
    }
    (void)slog::note(s, 'G', nullptr, nullptr, 0, prefix);
    return RAD_OK;
}

/* Copy lists segment by segment on the stream: this backend has no DMA queue of its own. The list
 * is read at the call, as the contract says. RAD_COPY_YIELD has nothing to yield to (no link hold
 * here), so it is accepted and has no effect. Checked whole before anything is issued. */
int n_memcpy_list_async(const RadCopySeg* segs, int n, unsigned flags, RadStream s) {
    (void)flags;
    if (!s || n < 0 || (n > 0 && !segs)) {
        char detail[128];
        std::snprintf(detail, sizeof detail,
                      "rad_memcpy_list_async: n=%d null_list=%d null_stream=%d submitted=0",
                      n, !segs, !s);
        brl::brt::CheckpointCopy::capture(detail);
        device_set_error("%s", detail);
        return RAD_E_INVAL;
    }
    int64_t list_bytes = 0;
    for (int i = 0; i < n; ++i)
        if (segs[i].bytes > 0) list_bytes += segs[i].bytes;
    const bool use_blit = list_copy_kernels_on() && list_bytes > 0 && list_bytes <= sdma_min_bytes();
    int64_t total = 0;
    const int status = brl::brt::copy_list(segs, n,
        [checkpoint = brl::brt::CheckpointCopy::active()](const void* p, int64_t bytes) {
            if (checkpoint) {
                int64_t available;
                rec_kind(p, &available);
                if (!brl::brt::copy_span(p, available, 0, bytes)) return false;
            }
            return vm_backed(p, bytes, nullptr);
        },
        [s, use_blit](const RadCopySeg& g) {
            if (use_blit) {
                const void* kd = kernel_addr(g.dst, g.bytes, s, false, nullptr);
                const void* ks = kd ? kernel_addr(g.src, g.bytes, s, false, nullptr) : nullptr;
                if (kd && ks) {
                    const int rc = brl_hip_copy(const_cast<void*>(kd), ks, (uint64_t)g.bytes, s);
                    return observed("copy_segment", rc == 0 ? hipSuccess : static_cast<hipError_t>(-rc),
                                    HipUse::CopySegment);
                }
            }
            return observed("copy_segment", hipMemcpyAsync(g.dst, g.src, (size_t)g.bytes,
                                                           hipMemcpyDefault, (hipStream_t)s), HipUse::CopySegment);
        },
        [](hipError_t rc, int position, int count, int64_t bytes, int submitted) {
            // Preserve HIP_TRY's sticky-error handling before any other HIP call.
            clear_sticky(rc);
            brl::brt::copy_list_error(position, count, bytes, submitted, (int)rc,
                                      hipGetErrorName(rc), hipGetErrorString(rc));
            if (monitor::fatal_hip(static_cast<int>(rc)))
                stall::first_packet_error("copy_segment", static_cast<int>(rc));
            else
                stall::packets::dump("copy_segment");
            return hip_status(rc);
        },
        [s](const RadCopySeg& g) { slog::note_copy(g.dst, g.bytes, s, 'L'); }, total);
    if (status < 0) return status;
    if (total > 0) (void)slog::note(s, 'L', nullptr, nullptr, 0, total);
    return RAD_OK;
}

/* What carries the copy lists, for the start-up report: never a DMA queue of the process's own. */
int n_dma_lane(int device, char* out, int cap) {
    (void)device;
    if (!out || cap <= 0) return RAD_E_INVAL;
    const char* sdma = std::getenv("PAL_DISABLE_SDMA");
    std::snprintf(out, (size_t)cap, "%s",
                  sdma && sdma[0] == '1'
                      ? "none: segment by segment with hipMemcpyAsync, on blit kernels "
                        "(PAL_DISABLE_SDMA=1, rocm-systems#12571)"
                      : "none: segment by segment with hipMemcpyAsync, on the runtime's copy engines");
    return RAD_OK;
}

/* ------------------------------------------------------------------ elastic memory
 *
 * HIP's virtual memory API has every piece of the contract (device.h): reserve address space, back
 * a range, unback it, grant access. It is ON when the card supports it and exactly one device is
 * visible, and OFF where it cannot be trusted: with more than one device visible, hipMemMap commits
 * the whole reservation on this runtime (rocm-systems#13232), which would turn every elastic pool
 * into one sized whole that also claims its address space's worth of memory. Off, the entries
 * answer granularity 0 and pools are sized once (a supported configuration, device.h), and the
 * paging layer maps nothing in chunks. BRILLIANCE_VMM=0 forces it off and =1 forces it on; unset or
 * "auto" follows the device count (see vm_enabled below).
 *
 * What this backend does not have: host-backed mappings and their swap (vmem_commit_host,
 * vmem_swap), so parking keeps no host copies and a parked chunk goes to the disk tier or back to
 * its container; and vmem_commit_units and vmem_trim, which are optional.
 *
 * Each mapping is its own record (start -> handle, bytes), because the contract hands vmem_decommit
 * a run of whole mappings to unmap together (VMem::decommit, paging.cpp's chunks): each is unmapped
 * by its own size and its handle released, so none leaks. A range that does not start on a mapping
 * or does not end on one is refused before anything is unmapped. */
std::mutex                  g_vm_mu;
std::atomic<int>            g_vm_state{-1};    /* -1 unknown, 0 off, 1 on */
std::atomic<int64_t>        g_vm_gran{0};
struct VmRes { void* raw; size_t raw_bytes; int64_t bytes; int device; };
struct VmMap { hipMemGenericAllocationHandle_t h; int64_t bytes; };
std::map<uintptr_t, VmRes>  g_vm_res;          /* by the aligned base handed out */
std::map<uintptr_t, VmMap>  g_vm_maps;         /* by mapping start */
/* The two maps change under g_vm_mu AND g_vm_look_mu; g_vm_look_mu is held only for the insert or
 * erase itself. So a reader holding either sees them whole, and vm_backed, which every copy calls,
 * takes g_vm_look_mu alone and never waits behind an unmap (a device sync, under g_vm_mu). */
std::mutex                  g_vm_look_mu;
std::atomic<int>            g_vm_res_n{0};     /* reservations held; 0: no copy needs the lookup */
/* The ranges a commit is mapping right now, under g_vm_mu (brt/vm_pending.h): a commit leaves
 * g_vm_mu for the runtime's calls, and its claim keeps a second commit off the same pages and a
 * release of its reservation waiting until the mapping is recorded. */
brl::brt::VmPending         g_vm_pending;

/* A COPY INTO AN ELASTIC RANGE THAT IS NOT BACKED IS REFUSED HERE, because the runtime does not
 * refuse it. An address in a reservation with no mapping under it resolves to no memory object, so
 * HIP takes it for pageable host memory and stages the copy on the CPU; the reservation is address
 * space the process has reserved and not committed, and the staging copy faults (0xC0000005 inside
 * amdhip64 on a runtime thread: device_test's host-fill case, 2026-11-16 and 11-17). With several
 * cards visible the runtime commits host memory behind the whole reservation (rocm-systems#13232),
 * and the same copy would land there silently. A copy that starts in a mapping and runs past its
 * end into a hole passes HIP's check too, which looks at the first mapping only.
 *
 * So: a range that starts inside a reservation must be covered by mappings to its end. Checked when
 * the copy is issued, not when the stream runs it: a caller that unbacks the range in between is
 * not caught. The cost is one atomic load in a process with no reservation, otherwise a lock held
 * for two map lookups. */
bool vm_backed(const void* p, int64_t bytes, const char* what) {
    if (!brl::brt::copy_span(p, -1, 0, bytes)) {
        if (what) device_set_error("%s: invalid address extent", what);
        return false;
    }
    if (!bytes || g_vm_res_n.load(std::memory_order_relaxed) == 0) return true;
    const uintptr_t a = (uintptr_t)p, b = a + (uintptr_t)bytes;
    uintptr_t at = a;
    {
        std::lock_guard<std::mutex> lk(g_vm_look_mu);
        auto r = g_vm_res.upper_bound(a);
        if (r == g_vm_res.begin()) return true;
        --r;
        if (a >= r->first + (uintptr_t)r->second.bytes) return true;   /* not elastic memory */
        if (!brl::brt::copy_span(p, r->second.bytes - (int64_t)(a - r->first), 0, bytes)) {
            if (what) device_set_error("%s: copy crosses virtual memory reservation", what);
            return false;
        }
        auto m = g_vm_maps.upper_bound(a);
        if (m != g_vm_maps.begin()) {
            /* From the mapping that starts at or before `a`, while each one continues the run. */
            for (--m; m != g_vm_maps.end() && at < b && m->first <= at; ++m) {
                const uintptr_t end = m->first + (uintptr_t)m->second.bytes;
                if (end <= at) break;
                at = end;
            }
        }
    }
    if (at >= b) return true;
    if (!what) return false;  // copy lists report the failing segment and side themselves
    device_set_error("%s(%p, %s): elastic memory that is not backed at %p (nothing is mapped "
                     "there, or it was parked); the copy is refused", what, p, humanb(bytes).c_str(),
                     (void*)at);
    return false;
}

bool vm_elastic(const void* p, int64_t* available) {
    if (!p || g_vm_res_n.load(std::memory_order_relaxed) == 0) return false;
    const uintptr_t a = (uintptr_t)p;
    std::lock_guard<std::mutex> lk(g_vm_look_mu);
    auto r = g_vm_res.upper_bound(a);
    if (r == g_vm_res.begin()) return false;
    --r;
    const uintptr_t offset = a - r->first;
    if (offset >= (uintptr_t)r->second.bytes) return false;
    if (available) *available = r->second.bytes - (int64_t)offset;
    return true;
}

hipMemAllocationProp vm_prop(int device) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = device;
    return p;
}

bool vm_enabled() {
    const int st = g_vm_state.load();
    if (st >= 0) return st == 1;
    int n = 0, dev = 0, sup = 0;
    /* A failed query is an answer here (no cards, no VMM), so its sticky error is cleared. */
    if (!hip_ok("vm_count", hipGetDeviceCount(&n)) || !hip_ok("vm_get", hipGetDevice(&dev))) return false;
    bool supported = false;
    if (hip_ok("vm_supported", hipDeviceGetAttribute(&sup, hipDeviceAttributeVirtualMemoryManagementSupported, dev),
               HipUse::Optional))
        supported = sup != 0;
    const char* v = std::getenv("BRILLIANCE_VMM");
    const bool forced = v && *v && _stricmp(v, "auto") != 0;
    /* ON with exactly one device visible, OFF with more, unless BRILLIANCE_VMM says otherwise.
     *
     * One device: qualified on driver 32.0.32015.12012 / HIP 7.16 (2026-11-17, device_test on one
     * R9700: every remap and disk-tier parking case, and 1,000 cycles of granules remapped at
     * random). The "wrong bytes from multi-chunk reads" of 2026-11-16 that had it off were refused
     * copies: the commit mapped without granting access, and PAL refuses every copy into such a
     * mapping (n_vmem_commit grants it now). The crash that followed was a copy into an unmapped
     * range, which vm_backed refuses. The build toolchain is now ROCm 10.2.0 (HIP 7.17.26434): one
     * device is NOT yet re-qualified on HIP 7.17; that needs device_test with VMM on one card again.
     *
     * More than one: the first mapping of a reservation commits its whole size as host memory
     * (rocm-systems#13232, open), and a peer access grant crashed in hipMemSetAccess (Brilliance
     * 0.2.2, two cards). Not qualified; BRILLIANCE_VMM=1 turns it on there for that work only. */
    const bool on = supported && (forced ? env_on("BRILLIANCE_VMM", false) : n == 1);
    if (!supported)
        RAD_INFO("device: HIP virtual memory is not supported here; pools are sized whole");
    else if (!on && forced)
        RAD_INFO("device: HIP virtual memory is off (BRILLIANCE_VMM=%s); pools are sized whole", v);
    else if (!on)
        RAD_INFO("device: HIP virtual memory is off with %d devices visible (the first mapping commits "
                 "its whole reservation, rocm-systems#13232); pools are sized whole. It is on with one "
                 "device visible", n);
    else if (n != 1)
        RAD_WARN("device: HIP virtual memory is on (BRILLIANCE_VMM=%s) with %d devices visible, which "
                 "is not qualified: the first mapping commits its whole reservation "
                 "(rocm-systems#13232)", v, n);
    else
        RAD_INFO("device: HIP virtual memory is on (%s)", forced ? "BRILLIANCE_VMM" : "one device visible");
    int expect = -1;
    g_vm_state.compare_exchange_strong(expect, on ? 1 : 0);
    return g_vm_state.load() == 1;
}

int64_t n_vmem_granularity(void) {
    if (!vm_enabled()) return 0;
    if (const int64_t g = g_vm_gran.load(std::memory_order_relaxed)) return g;
    int dev = 0;
    if (!hip_ok("granule_get", hipGetDevice(&dev))) return 0;
    hipMemAllocationProp p = vm_prop(dev);
    size_t g = 0;
    if (!hip_ok("vm_granule", hipMemGetAllocationGranularity(&g, &p, hipMemAllocationGranularityRecommended),
                HipUse::Optional)) {
        /* no granule: pools are sized whole, a supported configuration */
        return 0;
    }
    if (!g) return 0;
    /* Never finer than the pool alignment: the commit is per granule and a pool is gigabytes. */
    const int64_t gr = (int64_t)std::max<size_t>(g, (size_t)RAD_ALIGN_POOL);
    g_vm_gran.store(gr, std::memory_order_relaxed);
    return gr;
}

/* The reservation holding [p, p + bytes), or null. Under g_vm_mu. */
const VmRes* vm_res_of(const void* p, int64_t bytes) {
    const uintptr_t a = (uintptr_t)p;
    auto it = g_vm_res.upper_bound(a);
    if (it == g_vm_res.begin()) return nullptr;
    --it;
    const uintptr_t off = a - it->first;
    return bytes > 0 && off < (uintptr_t)it->second.bytes &&
           (uintptr_t)bytes <= (uintptr_t)it->second.bytes - off ? &it->second : nullptr;
}

/* THE ALIGNMENT IS NOT HIP'S TO KEEP ON WINDOWS: hipMemAddressReserve returns ranges aligned only to
 * its own granule whatever alignment it is asked for (Brilliance 0.2.2's device_test saw a 2 MiB
 * request come back 384 KiB off). So a reservation that comes back misaligned is retaken one
 * alignment larger and the aligned range inside it is handed out; the real one is remembered for
 * the release. */
void* n_vmem_reserve(int64_t bytes, int64_t align) {
    if (bytes <= 0) {
        device_set_error("vmem_reserve(%lld): size must be positive", (long long)bytes);
        return nullptr;
    }
    if (align <= 0) align = n_vmem_granularity();
    if (align <= 0) {
        device_set_error("vmem_reserve: HIP virtual memory is off");
        return nullptr;
    }
    if (bytes > INT64_MAX - align) {
        device_set_error("vmem_reserve: size plus alignment overflows");
        return nullptr;
    }
    int dev = 0;
    if (const auto rc = observed("reserve_get", hipGetDevice(&dev)); rc != hipSuccess) {
        hip_fail(rc, "hipGetDevice before address reservation");
        return nullptr;
    }
    void* p = nullptr;
    hipError_t e = hipMemAddressReserve(&p, (size_t)bytes, (size_t)align, nullptr, 0);
    if (e != hipSuccess) {
        (void)observed("vm_reserve", e);
        hip_fail(e, "hipMemAddressReserve");
        return nullptr;
    }
    void* raw = p;
    size_t raw_bytes = (size_t)bytes;
    if ((uintptr_t)p % (uintptr_t)align != 0) {
        HIP_NOTE("vm_align_free", hipMemAddressFree(p, (size_t)bytes));
        raw_bytes = (size_t)(bytes + align);
        e = hipMemAddressReserve(&raw, raw_bytes, (size_t)align, nullptr, 0);
        if (e != hipSuccess) {
            (void)observed("vm_retry", e);
            hip_fail(e, "hipMemAddressReserve (aligned retry)");
            return nullptr;
        }
        p = (void*)(((uintptr_t)raw + (uintptr_t)align - 1) / (uintptr_t)align * (uintptr_t)align);
    }
    std::lock_guard<std::mutex> lk(g_vm_mu);
    std::lock_guard<std::mutex> look(g_vm_look_mu);
    g_vm_res[(uintptr_t)p] = VmRes{ raw, raw_bytes, bytes, dev };
    g_vm_res_n.store((int)g_vm_res.size(), std::memory_order_relaxed);
    return p;
}

/* Unmaps and releases every mapping in [a, b). Under g_vm_mu. Returns the first failure; a
 * mapping whose unmap failed stays recorded, since it is still backed. */
int vm_unmap_span(uintptr_t a, uintptr_t b) {
    auto it = g_vm_maps.lower_bound(a);
    while (it != g_vm_maps.end() && it->first < b) {
        const hipError_t e = hipMemUnmap((void*)it->first, (size_t)it->second.bytes);
        if (observed("vm_unmap", e) != hipSuccess) return hip_fail(e, "hipMemUnmap");
        const hipError_t r = hipMemRelease(it->second.h);
        if (r != hipSuccess) {
            /* Unmapped already: the memory is gone from the address space either way. */
            (void)observed("vm_release", r);
            clear_sticky(r);
            RAD_WARN("device: hipMemRelease after an unmap at %p: %s", (void*)it->first,
                     hipGetErrorString(r));
        }
        std::lock_guard<std::mutex> look(g_vm_look_mu);
        it = g_vm_maps.erase(it);
    }
    return RAD_OK;
}

void n_vmem_release(void* base, int64_t bytes) {
    if (!base) return;
    std::unique_lock<std::mutex> lk(g_vm_mu);
    auto it = g_vm_res.find((uintptr_t)base);
    if (it != g_vm_res.end() &&
        g_vm_pending.busy((uintptr_t)base, (uintptr_t)base + (uintptr_t)it->second.bytes)) {
        /* A commit into this reservation is inside the runtime (n_vmem_commit). Freeing the address
         * space under its map call would race it, so it finishes first: its mapping is then
         * recorded, and is unmapped below with the rest. The wait gives up g_vm_mu, so the
         * reservation is looked up again. */
        monitor::report("vm_release_waits", RAD_E_DEVICE);
        RAD_WARN("vmem_release(%p, %s): a commit into it is still running; waiting for it", base,
                 humanb(bytes).c_str());
        g_vm_pending.wait_clear(lk, (uintptr_t)base, (uintptr_t)base + (uintptr_t)it->second.bytes);
        it = g_vm_res.find((uintptr_t)base);
    }
    if (it == g_vm_res.end()) {
        monitor::report("vm_unknown", RAD_E_INVAL);
        RAD_WARN("vmem_release(%p): not a reservation of this backend", base);
        return;
    }
    const VmRes r = it->second;
    /* The contract hands over an empty range; one that is not would leak its backing with the
     * address space, so what is still mapped goes first, said once. */
    auto m = g_vm_maps.lower_bound((uintptr_t)base);
    if (m != g_vm_maps.end() && m->first < (uintptr_t)base + (uintptr_t)r.bytes) {
        monitor::report("vm_still_backed", RAD_E_DEVICE);
        RAD_WARN("vmem_release(%p, %s): still backed; unmapped first", base, humanb(bytes).c_str());
        if (vm_unmap_span((uintptr_t)base, (uintptr_t)base + (uintptr_t)r.bytes) < 0) {
            monitor::report("vm_retained", RAD_E_DEVICE);
            RAD_WARN("vmem_release(%p): an unmap failed, so the address space is kept: %s", base,
                     rad_dev_last_error());
            return;
        }
    }
    {
        std::lock_guard<std::mutex> look(g_vm_look_mu);
        g_vm_res.erase(it);
        g_vm_res_n.store((int)g_vm_res.size(), std::memory_order_relaxed);
    }
    HIP_NOTE("vm_address_free", hipMemAddressFree(r.raw, r.raw_bytes));
}

/* Backs [addr, addr + bytes) as ONE mapping of new physical memory on the reservation's card. A
 * commit is an allocation like any other, so it passes the same room check first -- the AQL backend
 * checks before every commit too -- or growing an elastic pool past the WDDM budget would page it,
 * silently, a granule at a time.
 *
 * Returns 1: the contract's "recycled memory that may hold what its last mapping left". Neither HIP
 * nor PAL promises that hipMemCreate's memory reads zero (PAL hands out memory it freed for this
 * process before), so 0 would be a promise this backend cannot keep. 1 costs the caller a clear it
 * would have needed anyway (paging.cpp zeroes such chunks; a pool's contents are written before
 * they are read). */
int n_vmem_commit(void* addr, int64_t bytes) {
    if (!addr || bytes <= 0) return RAD_E_INVAL;
    const uintptr_t a = (uintptr_t)addr;
    int dev = -1;
    {
        std::lock_guard<std::mutex> lk(g_vm_mu);
        if (const VmRes* r = vm_res_of(addr, bytes)) dev = r->device;
        if (dev < 0) {
            device_set_error("vmem_commit(%p, %s): not inside a reservation of this backend", addr,
                             humanb(bytes).c_str());
            return RAD_E_INVAL;
        }
        auto m = g_vm_maps.upper_bound(a + (uintptr_t)bytes - 1);
        if (m != g_vm_maps.begin()) {
            --m;
            if (m->first + (uintptr_t)m->second.bytes > a) {
                device_set_error("vmem_commit(%p, %s): overlaps the mapping at %p", addr,
                                 humanb(bytes).c_str(), (void*)m->first);
                return RAD_E_INVAL;
            }
        }
        /* The runtime's calls below run without g_vm_mu. The claim is what the checks above
         * cannot be once the lock is gone: a second commit over these pages is refused here, and
         * n_vmem_release waits for the claim, so the reservation found above is still there when
         * the mapping is recorded. */
        uintptr_t busy = 0;
        if (!g_vm_pending.claim(a, a + (uintptr_t)bytes, &busy)) {
            device_set_error("vmem_commit(%p, %s): overlaps the commit still running at %p", addr,
                             humanb(bytes).c_str(), (void*)busy);
            return RAD_E_INVAL;
        }
    }
    /* Every way out from here settles the claim; a commit that succeeded records its mapping in
     * the same step, so no moment has the range in neither. */
    struct Claim {
        uintptr_t                       a;
        int64_t                         bytes;
        bool                            mapped = false;
        hipMemGenericAllocationHandle_t h{};
        ~Claim() {
            std::lock_guard<std::mutex> lk(g_vm_mu);
            if (mapped) {
                std::lock_guard<std::mutex> look(g_vm_look_mu);
                g_vm_maps[a] = VmMap{ h, bytes };
            }
            g_vm_pending.settle(a);
        }
    } claim{ a, bytes };
    if (!card_has_room(dev, bytes, "vmem commit")) return RAD_E_NOMEM;
    hipMemAllocationProp p = vm_prop(dev);
    hipMemGenericAllocationHandle_t h{};
    HIP_TRY("vm_create", hipMemCreate(&h, (size_t)bytes, &p, 0));
    const hipError_t e = hipMemMap(addr, (size_t)bytes, 0, h, 0);
    if (e != hipSuccess) {
        (void)observed("vm_map", e);
        HIP_NOTE("vm_map_release", hipMemRelease(h));
        return hip_fail(e, "hipMemMap");
    }
    /* Access with the mapping, as the AQL backend grants it (a_vmem_commit), since callers commit and
     * then copy with no vmem_protect between (device_test's remap case, the paging layer's chunks
     * before its own protect). PAL refuses every copy into a mapping without access, hipErrorUnknown
     * from ihipMemcpy_validate_memory, which is what read as "multi-chunk reads came back wrong":
     * the copies never ran. On PAL access is a flag on each mapping (paldevice.cpp SetAccess), so a
     * chunk's own grant does not meet the adjacent-granule refusal device.h describes. Only the owning
     * card: a peer grant crashed in hipMemSetAccess with two cards (Brilliance 0.2.2). */
    hipMemAccessDesc acc{};
    acc.location.type = hipMemLocationTypeDevice;
    acc.location.id = dev;
    acc.flags = hipMemAccessFlagsProtReadWrite;
    const hipError_t ae = hipMemSetAccess(addr, (size_t)bytes, &acc, 1);
    if (ae != hipSuccess) {
        (void)observed("vm_access", ae);
        HIP_NOTE("vm_undo_unmap", hipMemUnmap(addr, (size_t)bytes));
        HIP_NOTE("vm_undo_release", hipMemRelease(h));
        return hip_fail(ae, "hipMemSetAccess");
    }
    claim.h = h;
    claim.mapped = true;   /* recorded as the claim settles, on return */
    return 1;
}

int n_vmem_decommit(void* addr, int64_t bytes) {
    if (!addr || bytes <= 0) {
        monitor::report("vm_decommit_args", RAD_E_INVAL);
        return RAD_E_INVAL;
    }
    const uintptr_t a = (uintptr_t)addr, b = a + (uintptr_t)bytes;
    std::lock_guard<std::mutex> lk(g_vm_mu);
    /* Exactly a run of whole mappings, or nothing is unmapped. */
    uintptr_t at = a;
    for (auto it = g_vm_maps.find(a); it != g_vm_maps.end() && it->first == at && at < b; ++it)
        at += (uintptr_t)it->second.bytes;
    if (at != b) {
        monitor::report("vm_decommit_range", RAD_E_INVAL);
        device_set_error("vmem_decommit(%p, %s): not a run of whole mappings of this backend "
                         "(they cover %s from its start)", addr, humanb(bytes).c_str(),
                         humanb((int64_t)(at - a)).c_str());
        return RAD_E_INVAL;
    }
    return vm_unmap_span(a, b);
}

int n_vmem_protect(void* addr, int64_t bytes) {
    if (!addr || bytes <= 0) return RAD_E_INVAL;
    int dev = -1;
    {
        std::lock_guard<std::mutex> lk(g_vm_mu);
        if (const VmRes* r = vm_res_of(addr, bytes)) dev = r->device;
    }
    if (dev < 0) {
        device_set_error("vmem_protect(%p, %s): not inside a reservation of this backend", addr,
                         humanb(bytes).c_str());
        return RAD_E_INVAL;
    }
    hipMemAccessDesc d{};
    d.location.type = hipMemLocationTypeDevice;
    d.location.id = dev;
    d.flags = hipMemAccessFlagsProtReadWrite;
    HIP_TRY("vm_protect", hipMemSetAccess(addr, (size_t)bytes, &d, 1));
    return RAD_OK;
}

/* ------------------------------------------------------------------ devices */

int n_count(void) {
    const int n = brt_hip::d_count();
    if (n <= 0) clear_sticky();
    return n;
}

int n_set(int device) {
    const int r = brt_hip::d_set(device);
    if (r < 0) clear_sticky();
    return r;
}

int n_integrated(int device) {
    const int r = brt_hip::d_integrated(device);
    clear_sticky();
    return r;
}

/* hip.cpp's props, then what it reads from Linux files read the Windows way. Its sysfs and
 * /proc/meminfo reads find nothing here and fall back by themselves; what they would have added:
 *
 *  - THE FREE FIGURE, clamped to DXGI's budget room. A process past its budget has no room, not
 *    "an unknown amount": the planner then sizes nothing more onto the card.
 *  - AN INTEGRATED GPU's free figure bounded by the RAM Windows has available, which its
 *    "device memory" is (hip.cpp bounds it by MemAvailable).
 *
 * It also finds the card's adapter, so vram_used can answer from here on (device.h). */
int n_props(int device, RadDeviceProps* out) {
    const int pr = brt_hip::d_props(device, out);
    clear_sticky();
    RAD_TRY(pr);
    int64_t budget = 0, usage = 0;
    if (!out->is_host_backend && dxgi_local(device, &budget, &usage, true) && budget > 0) {
        const int64_t room = budget > usage ? budget - usage : 0;
        if (room < out->vram_free) out->vram_free = room;
    }
    if (out->unified) {
        const int64_t avail = os::mem_info().avail;
        if (avail >= 0 && avail < out->vram_free) out->vram_free = avail;
    } else {
        check_driver(device);
    }
    return RAD_OK;
}

/* Every process's VRAM use on the card (d3dkmt_local_resident), never entering HIP; unsupported
 * until props has found the card's LUID, as the contract allows. */
int n_vram_used(int device, int64_t* out) {
    if (!out || device < 0 || device >= kMaxDev) return RAD_E_INVAL;
    const uint64_t luid = g_luid[device].load(std::memory_order_acquire);
    if (!luid) return RAD_E_UNSUPPORTED;
    const int64_t v = d3dkmt_local_resident(luid);
    if (v < 0) {
        device_set_error("vram_used(%d): the graphics kernel gave no segment statistics", device);
        return RAD_E_UNSUPPORTED;
    }
    *out = v;
    return RAD_OK;
}

/* WHETHER A CARD GRANTS FINE-GRAINED MEMORY, asked once a card. The peer all-reduce keeps the
 * scratch and flags a peer writes in fine-grained memory and reads them with no acquire fence,
 * which is sound there and nowhere else; whether PAL grants it on an R9700 under WDDM is not
 * measured. A card that refuses has no use for peer access. */
bool fine_grained_ok(int device) {
    static std::atomic<int> known[kMaxDev];   /* 0 unasked, 1 granted, -1 refused */
    if (device < 0 || device >= kMaxDev) return false;
    if (const int k = known[device].load()) return k > 0;
    int prev = 0;
    if (!hip_ok("fine_get", hipGetDevice(&prev)) || !hip_ok("fine_set", hipSetDevice(device)))
        return false;   /* unknown is not granted; not latched, the next caller asks again */
    void* p = nullptr;
    const hipError_t e = hipExtMallocWithFlags(&p, 64 << 10, hipDeviceMallocFinegrained);
    (void)observed("fine_probe", e, HipUse::Optional);
    if (e == hipSuccess) HIP_NOTE("fine_free", hipFree(p));
    HIP_NOTE("fine_restore", hipSetDevice(prev), HipUse::Restore);
    clear_sticky(e);
    if (e != hipSuccess)
        RAD_WARN("device: card %d refuses fine-grained memory: %s (%s). Counted as having no peer "
                 "access, so collectives use host memory", device, hipGetErrorString(e),
                 hipGetErrorName(e));
    known[device].store(e == hipSuccess ? 1 : -1);
    return e == hipSuccess;
}

/* PAL'S YES IS NOT THE LAST WORD ON WINDOWS. hipDeviceCanAccessPeer reports what PAL's multi-GPU
 * query says the pair could do; whether hipDeviceEnablePeerAccess then succeeds under WDDM is a
 * separate question (Brilliance 0.2.2 saw PAL say yes and WDDM refuse), and the engine picks peer
 * rows or host-memory rows from this answer alone. So a yes is tried: fine-grained memory on both
 * cards, then an enable, undone at once when this probe made it, because the contract is "asked,
 * not enabled" (device.h) and the library enables the pair for itself. A refusal anywhere is no
 * peer access. This backend claims no direct path it has not seen enabled. */
int n_peer_access(int self, int peer) {
    const int r = brt_hip::d_peer_access(self, peer);
    clear_sticky(hipSuccess, HipUse::Peer);
    if (r != 1 || self == peer) return r;
    if (!fine_grained_ok(self) || !fine_grained_ok(peer)) return 0;
    int prev = 0;
    HIP_TRY("peer_get", hipGetDevice(&prev));
    HIP_TRY("peer_set", hipSetDevice(self));
    const hipError_t e = hipDeviceEnablePeerAccess(peer, 0);
    (void)observed("peer_probe", e, HipUse::Peer);
    if (e == hipSuccess) HIP_NOTE("peer_disable", hipDeviceDisablePeerAccess(peer));
    /* A failed restore leaves this thread on the wrong card; hip.cpp's d_enable_peer says so the
     * same way. */
    HIP_NOTE("peer_restore", hipSetDevice(prev), HipUse::Restore);
    clear_sticky(e);
    if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) {
        RAD_WARN("device: the driver reports card %d can reach card %d's memory, but enabling it "
                 "failed: %s (%s). Counted as no peer access", self, peer, hipGetErrorString(e),
                 hipGetErrorName(e));
        return 0;
    }
    return 1;
}

/* hip.cpp's enable answers RAD_OK on hipErrorPeerAccessAlreadyEnabled and leaves that error behind
 * in the runtime, where the next launch on this thread would read it as its own. */
int n_enable_peer(int self, int peer) {
    const int r = brt_hip::d_enable_peer(self, peer);
    clear_sticky(hipSuccess, HipUse::AlreadyEnabled);
    return r;
}

int n_pci_address(int device, char* out, int cap) {
    const int r = brt_hip::d_pci_address(device, out, cap);
    if (r < 0) clear_sticky();
    return r;
}

int n_runtime_version(char* out, int cap) {
    const int r = brt_hip::d_runtime_version(out, cap);
    if (r < 0) clear_sticky();
    return r;
}

/* An integrated GPU beside discrete cards is named once: HIP shows it to the process unless
 * HIP_VISIBLE_DEVICES hides it, and visible it costs twice even though the engine never runs on it
 * (engine_bringup.cpp skips integrated devices beside discrete ones). Every portable pin is mapped
 * onto it too, which divides the pin limit by one more device, and with it present the elastic
 * memory rule (more than one device) turns VMM off. TheRock#6224: beside a discrete card it can also
 * abort a hipFree. */
void warn_visible_igpu(int n) {
    int igpu = -1, discrete = 0;
    for (int d = 0; d < n; ++d) {
        int v = 0;
        if (!hip_ok("visible_integrated", hipDeviceGetAttribute(&v, hipDeviceAttributeIntegrated, d))) {
            continue;
        }
        if (v) { if (igpu < 0) igpu = d; }
        else ++discrete;
    }
    if (igpu >= 0 && discrete > 0)
        RAD_WARN("device: HIP shows integrated GPU %d beside %d discrete card(s). The engine does "
                 "not run on it, but it divides the pinned-memory limit, turns elastic memory off "
                 "(rocm-systems#13232) and can abort a free (TheRock#6224). Hide it with "
                 "HIP_VISIBLE_DEVICES set to the discrete cards' HIP indices",
                 igpu, discrete);
}

}  /* namespace */

#if defined(BRL_BRT_THREADED) && BRL_BRT_THREADED
void* tower_pin::native_alloc(const DeviceBackend* selected, int64_t bytes,
                              int owner, uint64_t serial) {
    if (!selected || selected->alloc != n_alloc || bytes <= 0 || !serial || owner <= 0 || owner != engine_owner()) {
        monitor::report("tower_backend", RAD_E_STATE);
        return nullptr;
    }
    // Reserve the record before pinning. Reuse the ordinary allocation path,
    // including process and PPC admission, coherence policy and diagnostics.
    auto& st = rec_state();
    std::map<uintptr_t, Rec> pending;
    constexpr int kind = RAD_MEM_HOST_MAPPED;
    pending.emplace(0, Rec{bytes, kind, owner, serial});
    auto node = pending.extract(pending.begin());
    void* p = n_alloc_raw(bytes, kind, false);
    if (!p) return nullptr;
    node.key() = reinterpret_cast<uintptr_t>(p);
    {
        std::scoped_lock lock(st.mu, g_fmap_mu);
        if (g_fmaps.count(node.key()) || !st.recs.insert(std::move(node)).inserted) {
            monitor::report("tower_native_collision", RAD_E_STATE);
            return nullptr; // ambiguous address: retain the charge, never touch a view
        }
    }
    try {
        capture::note_alloc(p);
    } catch (...) {
        monitor::report("tower_capture", RAD_E_NOMEM);
        (void)native_release({p, bytes, kind, owner, serial});
        throw;
    }
    return p;
}

tower_pin::Result tower_pin::native_release(const Ticket& t) {
    auto& st = rec_state();
    {
        std::scoped_lock lock(st.mu, g_fmap_mu);
        const bool view = g_fmaps.count(reinterpret_cast<uintptr_t>(t.base)) != 0;
        if (!take(st.recs, t, engine_owner(), view)) {
            monitor::report("tower_native_record", RAD_E_STATE);
            return Result::Unverified;
        }
    }
    // HIP_NOTE's monitor, sticky-error drain and warning, retaining the
    // actual status. No registry lock crosses capture, HIP or the pin ledger.
    void* p = t.base;
    capture::forget(p);
    const auto status = observed("host_free", hipHostFree(p));
    if (status != hipSuccess) {
        clear_sticky(status);
        RAD_WARN("device: hipHostFree(p): %s", hipGetErrorString(status));
        return Result::Unverified;
    }
    unpin(t.bytes);
    return Result::Released;
}
#endif

/* rad_dev_submit on this backend (device.h): an event recorded on `s` makes HIP submit what it has
 * queued there -- the cheapest call that does (Brilliance 0.2.2's probe: about 15 us, against 28
 * for hipStreamQuery). One event a thread, never waited on, destroyed with its thread. */
int64_t brt_pin_limit() {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    return pin_limit_locked().limit;
}

hb::Snapshot brt_pin_snapshot() {
    std::lock_guard<std::mutex> lock(g_pin_mu);
    return pin_limit_locked().machine;
}

/* pin_snapshot.h: the account as held, in one piece under g_pin_mu. A plain copy: no limit read,
 * no HIP, no log and no other lock taken while it is held, so it adds no lock order of its own.
 * The pin path holds g_pin_mu around HIP, DXGI, the log and the PPC job ledger (pin_reserve,
 * pin_limit_locked), so a caller must hold none of those locks: BRT reads pins with no lock held. */
PinCounters brt_pin_counters() {
    std::lock_guard<std::mutex> lock(g_pin_mu);
    PinCounters c;
    c.active = true;
    c.engine = g_pins.engine;
    c.lib = g_pins.lib;
    c.allowance = g_pins.allowance;
    return c;
}

/* rad_dev_note_launch on this backend (device.h): the launch into its stream's op log, only when
 * BRILLIANCE_SLOG_LAUNCHES is set -- a lock and a few stores per launch, plus the completion mark
 * behind it (slog::mark_mode, BRILLIANCE_SLOG_MARK), for hunting a stall. Off, one test of a
 * static. Always, the stall watch's progress beacon (beacon::on_launch): a thread-local count per
 * op, and a lock and one hipStreamWriteValue64 every BRILLIANCE_STALL_BEACONS-th. */
void brt_note_launch(RadStream s, const char* op, const char* kernel) {
    hip_tape::note_launch(op, kernel);
    static const bool on = env_on("BRILLIANCE_SLOG_LAUNCHES", false);
    if (on) (void)slog::note_launch(s, op, kernel);
    beacon::on_launch((hipStream_t)s);   /* the stall watch's progress beacon, every 64th op */
}

void brt_submit(RadStream s) {
    if (hip_tape::capturing()) return;
    struct Ev {
        hipEvent_t ev = nullptr;
        ~Ev() { if (ev) (void)observed("submit_destroy", hipEventDestroy(ev)); }
    };
    static thread_local Ev e;
    if (!e.ev && !hip_ok("submit_create", hipEventCreateWithFlags(&e.ev, hipEventDisableTiming))) {
        e.ev = nullptr;
        return;
    }
    (void)hip_ok("submit_record", hipEventRecord(e.ev, (hipStream_t)s));
}

// Bind only supported operations. Unavailable AQL features stay null.
bool brt_bind_hip(DeviceBackend& ops) {
    runtime_defaults();
    const int visible = n_count();
    if (visible <= 0) return false;
    ops.name = "brt-hip";

    ops.count = n_count;
    ops.set = n_set;
    ops.props = n_props;
    ops.enable_peer = n_enable_peer;
    ops.alloc = n_alloc;
    ops.free = n_free;
    ops.alloc_host_readonly = n_alloc_host_readonly;
    ops.host_ptr = n_host_ptr;
    ops.device_ptr = n_device_ptr;

    ops.stream_create = n_stream_create;
    ops.stream_destroy = n_stream_destroy;
    ops.stream_sync = n_stream_sync;
    ops.event_create = n_event_create;
    ops.event_destroy = n_event_destroy;
    ops.event_record = n_event_record;
    ops.event_wait = n_event_wait;
    ops.event_query = n_event_query;
    ops.event_sync = n_event_sync;
    ops.event_elapsed_ms = n_event_elapsed_ms;
    ops.host_wrote = n_host_wrote;

    ops.memcpy_async = n_memcpy_async;
    ops.memcpy_2d_async = n_memcpy_2d_async;
    ops.memcpy_2d_cvt_async = n_memcpy_2d_cvt_async;
    ops.memset_async = n_memset_async;
    ops.memcpy_ranges_async = n_memcpy_ranges_async;
    ops.memcpy_list_async = n_memcpy_list_async;
    ops.dma_lane = n_dma_lane;

    ops.vmem_granularity = n_vmem_granularity;
    ops.vmem_reserve = n_vmem_reserve;
    ops.vmem_release = n_vmem_release;
    ops.vmem_commit = n_vmem_commit;
    ops.vmem_decommit = n_vmem_decommit;
    ops.vmem_protect = n_vmem_protect;

    ops.vram_used = n_vram_used;
    ops.integrated = n_integrated;
    ops.peer_access = n_peer_access;
    ops.pci_address = n_pci_address;
    ops.runtime_version = n_runtime_version;

    ops.map_file = n_map_file;   /* a file view registered with HIP, above */
    ops.map_shared = n_map_shared;   /* PP2XTP2 (Brilliance): a named section registered with HIP, above */
    ops.stuck_ms = n_stuck_ms;   /* the stall watch, above: reported, never fatal here */
    ops.coll_fault_poll = n_coll_fault_poll;   /* libr4d's fault records, above */
    ops.coll_counters = n_coll_counters;

    if (env_on("BRILLIANCE_HIP_GRAPH", false)) {
        ops.tape_begin = hip_tape::begin;
        ops.tape_mark = hip_tape::mark;
        ops.tape_pause = hip_tape::pause;
        ops.tape_end = hip_tape::end;
        ops.tape_len = hip_tape::len;
        ops.tape_play = hip_tape::play;
        ops.tape_diff = hip_tape::diff;
        ops.tape_destroy = hip_tape::destroy;
        ops.tape_record = hip_tape::record;
        ops.tape_set_overlap = hip_tape::set_overlap;
        ops.tape_before_launch = hip_tape::before_launch;
        RAD_INFO("device: Windows HIP Graph recorded passes enabled (BRILLIANCE_HIP_GRAPH=1, super=%s)",
                 env_on("BRILLIANCE_HIP_GRAPH_SUPER", true) ? "on" : "off");
    }

    warn_visible_igpu(visible);
    return true;
}

int64_t dev_desktop_room(int device, int64_t capacity) {
    int64_t budget = 0, usage = 0, resident = 0;
    if (capacity <= 0 || device < 0 || device >= kMaxDev ||
        !dxgi_local(device, &budget, &usage, false) || budget <= 0 || usage < 0 ||
        n_vram_used(device, &resident) < 0 || resident < 0) return -1;
    // A competing app can consume dedicated memory before DXGI changes this process's budget.
    return std::max<int64_t>(0, std::min(budget - usage, capacity - resident));
}

/* ------------------------------------------------------------------ the AQL test hooks
 *
 * aql.cpp defines these, and a HIP build's device tests call them (tests/device_test.cpp,
 * tests/host_kargs_main.h); the Windows build leaves aql.cpp out, so they are answered here with
 * what is true of this backend. */

/* No kernel argument rings to place: HIP owns kernel arguments here. Refused, so `--host-kargs`
 * cannot claim to test a placement this backend does not have. */
int aql_force_host_kargs(void) {
    device_set_error("aql_force_host_kargs: the native HIP backend has no kernel argument rings");
    return RAD_E_UNSUPPORTED;
}

namespace aql {
/* No ride tokens on the native HIP backend (rad_ride is unsupported), so none is reusable. */
bool ride_reusable(void*) { return false; }
/* The chained-launch and argument-ring probes (upstream 8f2e511f, 946a6f9e): no chained launches,
 * no prefetch stream and no argument ring here, so refused as aql.cpp's own non-HIP build refuses
 * them. The device tests that call them skip first on any backend but "aql". */
int chain_probe(void*, unsigned*, unsigned*, unsigned, unsigned) { return RAD_E_UNSUPPORTED; }
int chain_marks(void*, unsigned*, unsigned) { return RAD_E_UNSUPPORTED; }
int chain_asks(void*, const void*, void*, uint64_t, unsigned*, unsigned) { return RAD_E_UNSUPPORTED; }
/* Whether a stream's launches chain (upstream 2.5.0): never here. */
int chains(void*) { return 0; }
bool chain_env_off() { return false; }
const char* chain_blocked_why() { return nullptr; }
void stamps_at_exit() {}
/* The command-processor profiler --profile turns on (upstream 2.6.0, Ctx's profiling): it lives in
 * the AQL backend's queues, which the native backend has none of; --profile's own timings still
 * run through the stream events. */
void set_profiling_enabled(bool) {}
bool profiling_enabled() { return false; }
int64_t signals_made() { return 0; }
/* Pinned host NUMA residency (upstream 2.12.0, #1569): sampled with move_pages and set with mbind,
 * neither of which Windows has; reported as aql.cpp's own non-HIP build reports it, no node and no
 * bytes, so the diagnostics print nothing for it. */
void pinned_numa_stats(int* target_node, int* spilled_node, int64_t* total_bytes,
                       int64_t* spilled_bytes, int* mbind_errno) {
    if (target_node) *target_node = -1;
    if (spilled_node) *spilled_node = -1;
    if (total_bytes) *total_bytes = 0;
    if (spilled_bytes) *spilled_bytes = 0;
    if (mbind_errno) *mbind_errno = 0;
}
}  /* namespace aql */

}  /* namespace rad */

namespace brl::brt {
namespace card_stall {
bool arm() {
    auto& st = rad::stall::state();
    auto& sm = rad::streams::state();
    if (st.workers.stopped() || runtime_detail::process_stop_requested()) return false;
    std::scoped_lock lock(st.mu, sm.mu);
    return st.reload_test.arm(sm.next_seq);
}

bool can_start() {
    auto& st = rad::stall::state();
    std::lock_guard<std::mutex> lock(st.mu);
    return st.reload_test.can_start();
}
}  // namespace card_stall

namespace {

/* W3 admission only. No dispatch TLS or ordinal-indexed adapter cache: the
 * current device belongs to this thread and the adapter to this one capture. */
class HipCardProbe final : public NativeCardProbe {
public:
    HipCardProbe(int ordinal, std::string bdf) : NativeCardProbe(ordinal, std::move(bdf)) {}

private:
    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter_;

    int original_ = -1;
    int expected_ = -1;

    static bool checked(hipError_t rc, const char* phase, const char* call, std::string* why,
                        bool restore = false) {
        if (rc == hipSuccess) return true;
        attempt_monitor::report(phase, static_cast<int>(rc), restore);
        rad::clear_sticky(rc);
        if (why) *why = std::string(call) + " failed (HIP " + std::to_string(static_cast<int>(rc)) + ")";
        return false;
    }

    bool count(int* n, std::string* why) override {
        /* This read never selects a backend or enters HIP. Even a HIP build
         * must leave a host-only process alone. */
        if (!rad::device_pin_counters().active) return fail(why, "native HIP backend is not selected");
        return checked(hipGetDeviceCount(n), "probe_count", "hipGetDeviceCount", why);
    }

    bool address(int device, std::string* bdf, std::string* why) override {
        char text[64]{};
        if (!checked(hipDeviceGetPCIBusId(text, static_cast<int>(sizeof text), device),
                     "probe_pci", "hipDeviceGetPCIBusId", why)) return false;
        if (text[sizeof text - 1]) return fail(why, "unterminated HIP PCI address");
        *bdf = text;
        return true;
    }

    bool open_adapter(int device, AdapterIdentity* id, std::string* why) override {
        adapter_.Reset();
        /* d_integrated treats an attribute error as discrete. Require an
         * actual reading before accepting a local-memory budget. */
        if (!checked(hipDeviceGetAttribute(&id->integrated, hipDeviceAttributeIntegrated, device),
                     "probe_integrated", "hipDeviceGetAttribute(Integrated)", why)) return false;
        hipDeviceProp_t p{};
        if (!checked(hipGetDeviceProperties(&p, device), "probe_props", "hipGetDeviceProperties", why)) return false;
        if (id->integrated != 0 || p.integrated != 0) return fail(why, "HIP did not verify a discrete GPU");
        LUID luid{};
        static_assert(sizeof luid == sizeof p.luid);
        std::memcpy(&luid, p.luid, sizeof luid);
        id->hip_luid = rad::luid_bits(luid);
        id->node_mask = p.luidDeviceNodeMask;
        if (!id->hip_luid) return fail(why, "HIP returned an empty LUID");

        Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
        if (FAILED(rad::observed_dxgi(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) || !factory ||
            FAILED(rad::observed_dxgi(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter_)))) || !adapter_)
            return fail(why, "no DXGI adapter for the HIP LUID");
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(rad::observed_dxgi(adapter_->GetDesc1(&desc))))
            return fail(why, "could not identify the DXGI adapter");
        id->adapter_luid = rad::luid_bits(desc.AdapterLuid);
        id->hardware = !(desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE | DXGI_ADAPTER_FLAG_REMOTE));

        /* Verify the adapter independently of HIP's ordinal. A linked adapter
         * would make a node-zero reading ambiguous. Close before any diagnostic
         * allocation, including when either query fails. */
        D3DKMT_OPENADAPTERFROMLUID opened{};
        opened.AdapterLuid = desc.AdapterLuid;
        if (D3DKMTOpenAdapterFromLuid(&opened) != 0) return fail(why, "could not open the Windows adapter");
        D3DKMT_ADAPTERADDRESS pci{~0u, ~0u, ~0u};
        D3DKMT_PHYSICAL_ADAPTER_COUNT physical{};
        D3DKMT_QUERYADAPTERINFO query{};
        query.hAdapter = opened.hAdapter;
        query.Type = KMTQAITYPE_ADAPTERADDRESS;
        query.pPrivateDriverData = &pci;
        query.PrivateDriverDataSize = sizeof pci;
        const bool address_ok = D3DKMTQueryAdapterInfo(&query) == 0;
        query.Type = KMTQAITYPE_PHYSICALADAPTERCOUNT;
        query.pPrivateDriverData = &physical;
        query.PrivateDriverDataSize = sizeof physical;
        const bool count_ok = D3DKMTQueryAdapterInfo(&query) == 0;
        D3DKMT_CLOSEADAPTER close{opened.hAdapter};
        const auto closed = D3DKMTCloseAdapter(&close);
        if (closed != 0) {
            attempt_monitor::report("probe_close", RAD_E_DEVICE);
            return fail(why, "could not close the Windows adapter");
        }
        if (!address_ok || !count_ok) return fail(why, "could not verify the Windows adapter address or node count");
        id->physical_count = physical.Count;
        id->bus = pci.BusNumber;
        id->slot = pci.DeviceNumber;
        id->function = pci.FunctionNumber;
        return true;
    }

    DxgiLocal local_memory() override {
        DXGI_QUERY_VIDEO_MEMORY_INFO mi{};
        if (FAILED(rad::observed_dxgi(adapter_->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mi))))
            return {};
        return {true, mi.Budget, mi.CurrentUsage};
    }

    bool current_device(int* device, std::string* why) override {
        const bool restoring = expected_ >= 0 && expected_ == original_;
        const char* phase = restoring ? "probe_restore_get" : expected_ >= 0 ? "probe_verify" : "probe_get";
        if (!checked(hipGetDevice(device), phase, "hipGetDevice", why, restoring)) return false;
        if (expected_ >= 0 && *device != expected_)
            attempt_monitor::report(phase, RAD_E_DEVICE, restoring);
        if (original_ < 0) original_ = *device;
        expected_ = -1;
        return true;
    }
    bool set_current_device(int device, std::string* why) override {
        const bool restoring = device == original_;
        expected_ = device;
        return checked(hipSetDevice(device), restoring ? "probe_restore_set" : "probe_set",
                       "hipSetDevice", why, restoring);
    }
    HipMemInfo hip_mem_info_current() override {
        size_t available = 0, total = 0;
        if (!checked(hipMemGetInfo(&available, &total), "probe_meminfo", "hipMemGetInfo", nullptr)) return {};
        return {true, available, total};
    }
};

}  // namespace

std::unique_ptr<NativeCardProbe> make_native_card_probe(int ordinal, std::string bdf) {
    return std::make_unique<HipCardProbe>(ordinal, std::move(bdf));
}

namespace card_granule {
namespace {

struct HipGranuleProbe {
    bool ready() const noexcept { return attempt_monitor::installed() && !attempt_monitor::failed(); }
    bool active() const noexcept {
        // Selection is read without entering dispatch. A failed pin lock gives
        // no proof of activation either.
        try { return rad::device_pin_counters().active; }
        catch (...) { return false; }
    }

    detail::Cache cache() const noexcept {
        return {rad::g_vm_state.load(), rad::g_vm_gran.load(std::memory_order_relaxed)};
    }

    detail::Config config() const noexcept {
        // Same override and auto spelling as vm_enabled, including env_on's
        // leading-zero rule. Never initialize or overwrite the backend caches.
        const char* v = std::getenv("BRILLIANCE_VMM");
        if (!v || !*v || _stricmp(v, "auto") == 0) return detail::Config::Auto;
        return rad::env_on("BRILLIANCE_VMM", false) ? detail::Config::On : detail::Config::Off;
    }

    int peek() const noexcept { return hipPeekAtLastError(); }
    int count(int* n) const noexcept { return hipGetDeviceCount(n); }
    int current(int* dev) const noexcept { return hipGetDevice(dev); }
    int address(int dev, char (&pci)[64]) const noexcept {
        return hipDeviceGetPCIBusId(pci, static_cast<int>(sizeof pci), dev);
    }
    int identity(int dev, std::uint64_t* luid) const noexcept {
        hipDeviceProp_t props{};
        const auto rc = hipGetDeviceProperties(&props, dev);
        if (rc != hipSuccess) return rc;
        if (props.integrated || props.luidDeviceNodeMask > 1) return RAD_E_DEVICE;
        static_assert(sizeof props.luid == sizeof *luid);
        std::memcpy(luid, props.luid, sizeof *luid);
        return hipSuccess;
    }
    int support(int dev, int* value) const noexcept {
        return hipDeviceGetAttribute(value, hipDeviceAttributeVirtualMemoryManagementSupported, dev);
    }
    int recommended(int dev, std::size_t* bytes) const noexcept {
        auto prop = rad::vm_prop(dev);
        return hipMemGetAllocationGranularity(bytes, &prop, hipMemAllocationGranularityRecommended);
    }

    void report(const char* phase, int code) const noexcept {
        // Required observation. Fatal HIP delivery never returns to clear_sticky.
        attempt_monitor::report(phase, code);
        if (code > 0) rad::clear_sticky(static_cast<hipError_t>(code));
    }
};

}  // namespace

Reading read_native(Target target) noexcept {
    HipGranuleProbe probe;
    return detail::observe(probe, target);
}

}  // namespace card_granule

}  // namespace brl::brt

#endif /* RAD_HAVE_HIP && _WIN32 */
