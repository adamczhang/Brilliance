#include "host_probe.h"
#include "os.h"
#include "../../core/device/pin_cap.h"

#include <windows.h>
#include <winternl.h>
#include <d3dkmthk.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <chrono>
#include <cstdlib>

#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "gdi32.lib")

namespace rad::hb {

/* The adapter's PCI bus, device and function from the one D3DKMT address query machine_read already made;
 * each is -1 when not read or out of PCI's range. No PCI domain is reported here. */
static void adapter_address(LUID luid, CardInfo& card) {
    D3DKMT_OPENADAPTERFROMLUID o{};
    o.AdapterLuid = luid;
    if (D3DKMTOpenAdapterFromLuid(&o) != 0) return;
    D3DKMT_ADAPTERADDRESS a{};
    D3DKMT_QUERYADAPTERINFO q{};
    q.hAdapter = o.hAdapter;
    q.Type = KMTQAITYPE_ADAPTERADDRESS;
    q.pPrivateDriverData = &a;
    q.PrivateDriverDataSize = sizeof a;
    const bool ok = D3DKMTQueryAdapterInfo(&q) == 0 && a.BusNumber != ~0u;
    D3DKMT_CLOSEADAPTER c{ o.hAdapter };
    (void)D3DKMTCloseAdapter(&c);
    if (!ok) return;
    card.bus = (int)(a.BusNumber & 0xff);
    if (a.DeviceNumber <= 31u) card.pci_slot = (int)a.DeviceNumber;
    if (a.FunctionNumber <= 7u) card.pci_function = (int)a.FunctionNumber;
}

static int64_t unix_ms_now() {
    using namespace std::chrono;
    return (int64_t)duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

bool read_machine(MachineInfo& machine) {
    machine = MachineInfo{};
    machine.read_from_unix_ms = unix_ms_now();
    const os::MemInfo mi = os::mem_info();
    machine.ram_total = mi.total;
    machine.ram_avail = mi.avail;
    IDXGIFactory1* f = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**)&f)) || !f) {
        machine.read_to_unix_ms = unix_ms_now();
        return false;
    }
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* a1 = nullptr;
        if (f->EnumAdapters1(i, &a1) == DXGI_ERROR_NOT_FOUND) break;
        if (!a1) break;
        DXGI_ADAPTER_DESC1 d{};
        if (FAILED(a1->GetDesc1(&d)) || (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) { a1->Release(); continue; }
        CardInfo c;
        char name[256];
        WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, name, sizeof name, nullptr, nullptr);
        c.name = name;
        c.vram = (int64_t)d.DedicatedVideoMemory;
        c.vendor = d.VendorId;
        c.device = d.DeviceId;
        c.luid = (uint64_t)d.AdapterLuid.LowPart | ((uint64_t)(uint32_t)d.AdapterLuid.HighPart << 32);
        /* An integrated GPU carves a little dedicated memory out of RAM (512 MiB on the test machine's). */
        c.integrated = c.vram < (int64_t{2} << 30);
        IDXGIAdapter3* a3 = nullptr;
        if (SUCCEEDED(a1->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&a3)) && a3) {
            DXGI_QUERY_VIDEO_MEMORY_INFO q{};
            if (SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &q)) && q.Budget)
                c.shared = (int64_t)q.Budget;
            /* This process's local budget and usage on the card (DXGI states both per process). */
            DXGI_QUERY_VIDEO_MEMORY_INFO l{};
            if (SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &l))) {
                if (l.Budget) c.local_budget = (int64_t)l.Budget;
                c.local_usage = (int64_t)l.CurrentUsage;
            }
            a3->Release();
        }
        if (c.shared <= 0) {
            c.shared = wddm_shared_budget(mi.total);
            c.shared_from_formula = true;
        }
        adapter_address(d.AdapterLuid, c);
        machine.cards.push_back(c);
        a1->Release();
    }
    f->Release();
    machine.read_to_unix_ms = unix_ms_now();
    return true;
}

Snapshot probe(int visible, int selected, const std::vector<int64_t>& matched_budgets, const char* override_gib) {
    using namespace std::chrono;
    Snapshot snapshot;
    snapshot.taken_ns = duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
    snapshot.visible = visible;
    snapshot.selected = selected;
    const auto memory = os::mem_info();
    snapshot.ram_total = reading(memory.total);
    snapshot.ram_avail = reading(memory.avail);
    snapshot.commit_avail = reading(memory.commit_avail);
    snapshot.process_commit = os::process_commit();
    snapshot.job_object = job_limit_room(os::job_memory_limit());   /* Unknown when unreadable */

    set_pin_inputs(snapshot, matched_budgets, override_gib);
    return snapshot;
}

Snapshot probe(int visible, int selected) {
    using Microsoft::WRL::ComPtr;
    std::vector<int64_t> budgets;
    ComPtr<IDXGIFactory1> factory;
    if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
        for (UINT index = 0;; ++index) {
            ComPtr<IDXGIAdapter1> adapter;
            if (FAILED(factory->EnumAdapters1(index, &adapter))) break;
            DXGI_ADAPTER_DESC1 desc{};
            if (FAILED(adapter->GetDesc1(&desc)) || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) ||
                desc.DedicatedVideoMemory < (uint64_t{2} << 30)) continue;
            ComPtr<IDXGIAdapter3> query;
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (SUCCEEDED(adapter.As(&query)) &&
                SUCCEEDED(query->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info)))
                budgets.push_back(static_cast<int64_t>(info.Budget));
        }
    }
    return probe(visible, selected, budgets, std::getenv("BRILLIANCE_PIN_LIMIT_GIB"));
}

}
