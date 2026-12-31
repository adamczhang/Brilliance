/* Brilliance: the live machine's facts for the startup report and --diagnose, from Windows.
 *
 * core/diag/sysinfo.cpp reads /proc and /sys under a root, which Windows does not have, so with no
 * root (the live machine) a Windows build asks Win32 instead: the processor and its cores from the
 * kernel's processor relationships, memory from GlobalMemoryStatusEx, the release from the
 * registry and RtlGetVersion, the active power plan, and every display-class device from SetupAPI
 * with its PCI address, IDs, service (driver) and PCIe link. What Windows has no counterpart for --
 * transparent huge pages, TTM, cwsr_enable, the kernel command line, io_uring -- stays unknown, as
 * the report already prints a field it could not read. A tree under a root (the tests' fixtures)
 * is still read by the upstream code. */
#include "diagnostics.h"

#include <windows.h>
#include <winternl.h>
#include <setupapi.h>
#include <cfgmgr32.h>
#include <devguid.h>
#include <initguid.h>   /* the property keys below are defined here (selectany), not imported */
#include <devpkey.h>
#include <pciprop.h>
#include <powrprof.h>

#include <bit>
#include <cctype>
#include <cstdio>
#include <cwchar>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#pragma comment(lib, "advapi32.lib")
#pragma comment(lib, "uuid.lib")
#pragma comment(lib, "setupapi.lib")
#pragma comment(lib, "cfgmgr32.lib")
#pragma comment(lib, "powrprof.lib")

/* The kernel's link-speed code (pciprop.h: 1 = 2.5 GT/s ... 5 = 32 GT/s, 6 = 64) as the strings
 * the Linux report prints. */
extern "C" const char* brl_diagnostics_link_speed_v1(uint32_t code) noexcept {
    switch (code) {
    case 1: return "2.5 GT/s PCIe";
    case 2: return "5.0 GT/s PCIe";
    case 3: return "8.0 GT/s PCIe";
    case 4: return "16.0 GT/s PCIe";
    case 5: return "32.0 GT/s PCIe";
    case 6: return "64.0 GT/s PCIe";
    default: return "";
    }
}

extern "C" int brl_diagnostics_pci_id_v1(const char* hardware_id, brl_diagnostics_pci* pci) noexcept {
    if (!pci) return 0;
    *pci = {};
    if (!hardware_id) return 0;
    const std::string_view hw(hardware_id);
    if (!hw.starts_with("PCI\\")) return 0;
    auto read_id = [&](const char* key, char (&out)[7]) {
        const size_t pos = hw.find(key);
        if (pos == hw.npos) return;
        const auto id = hw.substr(pos + 4, 4);
        out[0] = '0';
        out[1] = 'x';
        for (size_t i = 0; i < id.size(); ++i)
            out[i + 2] = (char)std::tolower((unsigned char)id[i]);
    };
    read_id("VEN_", pci->vendor);
    read_id("DEV_", pci->device);
    return 1;
}

namespace {

struct HostFacts {
    std::string cpu_model, kernel, distro, cpu_governor, cpu_driver;
    int32_t cores = -1, threads = -1;
    int64_t page_size = 4096, mem_total = -1, mem_available = -1, swap_total = -1, swap_free = -1;
};

std::string narrow(const wchar_t* w) {
    if (!w || !*w) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string s((size_t)n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    s.pop_back();  // WideCharToMultiByte includes the terminator
    return s;
}

std::string trim(std::string s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    return s.substr(i);
}

std::string reg_string(HKEY root, const wchar_t* key, const wchar_t* value) {
    wchar_t buf[512];
    DWORD bytes = sizeof buf;
    if (RegGetValueW(root, key, value, RRF_RT_REG_SZ, nullptr, buf, &bytes) != ERROR_SUCCESS) return {};
    return narrow(buf);
}

/* Cores and logical processors, over every processor group. */
void read_cpus(HostFacts* h) {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<unsigned char> buf(len);
    if (len && GetLogicalProcessorInformationEx(
                   RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len)) {
        int cores = 0, threads = 0;
        for (DWORD off = 0; off < len;) {
            const auto* p = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(buf.data() + off);
            if (p->Relationship == RelationProcessorCore) {
                ++cores;
                for (WORD g = 0; g < p->Processor.GroupCount; ++g)
                    threads += std::popcount(p->Processor.GroupMask[g].Mask);
            }
            off += p->Size;
        }
        if (cores > 0) h->cores = cores;
        if (threads > 0) h->threads = threads;
    }
    h->cpu_model = trim(reg_string(HKEY_LOCAL_MACHINE,
                                   L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                                   L"ProcessorNameString"));
}

/* The release: "10.0.26300" as the kernel's, "Windows 11 Pro 25H2" as the distribution's. The
 * registry's ProductName still says Windows 10 on Windows 11, whose builds start at 22000. */
void read_release(HostFacts* h) {
    using RtlGetVersionFn = LONG(WINAPI*)(OSVERSIONINFOW*);
    DWORD build = 0;
    if (HMODULE nt = GetModuleHandleW(L"ntdll.dll")) {
        if (auto fn = (RtlGetVersionFn)(void*)GetProcAddress(nt, "RtlGetVersion")) {
            OSVERSIONINFOW v{};
            v.dwOSVersionInfoSize = sizeof v;
            if (fn(&v) == 0) {
                build = v.dwBuildNumber;
                char b[64];
                std::snprintf(b, sizeof b, "%lu.%lu.%lu", v.dwMajorVersion, v.dwMinorVersion,
                              v.dwBuildNumber);
                h->kernel = b;
            }
        }
    }
    const wchar_t* cv = L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion";
    std::string product = reg_string(HKEY_LOCAL_MACHINE, cv, L"ProductName");
    if (build >= 22000 && product.rfind("Windows 10", 0) == 0) product.replace(0, 10, "Windows 11");
    const std::string disp = reg_string(HKEY_LOCAL_MACHINE, cv, L"DisplayVersion");
    h->distro = product + (disp.empty() ? "" : " " + disp);
}

/* Swap, as Windows has it: the page files' size and the part holding pages now
 * (SystemPageFileInformation, the figures Task Manager and pagefile counters show). Commit charge
 * is not swap -- most of it is never written out -- so it is not used here. */
void read_page_files(HostFacts* h) {
    struct PageFileInfo {          /* SYSTEM_PAGEFILE_INFORMATION */
        ULONG          NextEntryOffset;
        ULONG          TotalSize;  /* pages */
        ULONG          TotalInUse; /* pages */
        ULONG          PeakUsage;  /* pages */
        UNICODE_STRING PageFileName;
    };
    using QueryFn = LONG(WINAPI*)(ULONG, PVOID, ULONG, PULONG);
    HMODULE nt = GetModuleHandleW(L"ntdll.dll");
    auto q = nt ? (QueryFn)(void*)GetProcAddress(nt, "NtQuerySystemInformation") : nullptr;
    if (!q) return;
    std::vector<unsigned char> buf(64 * 1024);
    ULONG got = 0;
    if (q(18 /* SystemPageFileInformation */, buf.data(), (ULONG)buf.size(), &got) != 0) return;
    int64_t total = 0, used = 0;
    for (size_t off = 0; got && off + sizeof(PageFileInfo) <= got;) {
        const auto* p = (const PageFileInfo*)(buf.data() + off);
        total += (int64_t)p->TotalSize * h->page_size;
        used += (int64_t)p->TotalInUse * h->page_size;
        if (!p->NextEntryOffset) break;
        off += p->NextEntryOffset;
    }
    h->swap_total = total;
    h->swap_free = total - used;
}

/* The active power plan, where Linux has a cpufreq governor. */
void read_power_plan(HostFacts* h) {
    GUID* scheme = nullptr;
    if (PowerGetActiveScheme(nullptr, &scheme) != ERROR_SUCCESS || !scheme) return;
    std::unique_ptr<void, decltype(&LocalFree)> owner(scheme, LocalFree);
    DWORD bytes = 0;
    if (PowerReadFriendlyName(nullptr, scheme, nullptr, nullptr, nullptr, &bytes) == ERROR_SUCCESS && bytes) {
        std::vector<unsigned char> name(bytes);
        if (PowerReadFriendlyName(nullptr, scheme, nullptr, nullptr, name.data(), &bytes) == ERROR_SUCCESS)
            h->cpu_governor = "power plan " + narrow((const wchar_t*)name.data());
    }
    h->cpu_driver = "Windows";
}

std::string reg_prop(HDEVINFO set, SP_DEVINFO_DATA* d, DWORD prop) {
    wchar_t buf[1024];
    DWORD type = 0;
    if (!SetupDiGetDeviceRegistryPropertyW(set, d, prop, &type, (PBYTE)buf, sizeof buf - sizeof(wchar_t), nullptr))
        return {};
    buf[(sizeof buf / sizeof buf[0]) - 1] = 0;
    return narrow(buf);   /* the first string of a REG_MULTI_SZ */
}

/* A devnode's 32-bit property, 0 when it has none. */
DWORD node_u32(DEVINST n, const DEVPROPKEY& key) {
    DEVPROPTYPE type = 0;
    DWORD v = 0;
    ULONG size = sizeof v;
    if (CM_Get_DevNode_PropertyW(n, &key, &type, (PBYTE)&v, &size, 0) != CR_SUCCESS ||
        type != DEVPROP_TYPE_UINT32)
        return 0;
    return v;
}

/* A devnode's PCI address, "" when it is not a PCI-enumerated device (the root complex is ACPI's,
 * and so are its parents). */
void node_bdf(DEVINST n, char (&b)[32]) {
    wchar_t id[MAX_DEVICE_ID_LEN];
    if (CM_Get_Device_IDW(n, id, MAX_DEVICE_ID_LEN, 0) != CR_SUCCESS || wcsncmp(id, L"PCI\\", 4) != 0)
        return;
    DEVPROPTYPE type = 0;
    DWORD bus = 0, addr = 0;
    ULONG size = sizeof bus;
    if (CM_Get_DevNode_PropertyW(n, &DEVPKEY_Device_BusNumber, &type, (PBYTE)&bus, &size, 0) != CR_SUCCESS)
        return;
    size = sizeof addr;
    if (CM_Get_DevNode_PropertyW(n, &DEVPKEY_Device_Address, &type, (PBYTE)&addr, &size, 0) != CR_SUCCESS)
        return;
    std::snprintf(b, sizeof b, "0000:%02lx:%02lx.%lx", bus, (addr >> 16) & 0xffff, addr & 0xffff);
}

/* The device's PCIe path, root port first and its own link last, as Linux's report lists it:
 * every PCI ancestor (the root port, a slot's bridge, a card's own switch ports). Windows states
 * link speed and width for endpoints only, not for bridges, so the hops above the card are named
 * with their links unknown. That matters on a card like the R9700, which carries a switch on its
 * board: its own link is to that switch (32 GT/s x16), and the slot's link -- the one a riser or
 * an x4 slot narrows -- is the upstream switch port's, which Windows does not report. */
std::vector<brl_diagnostics_hop> link_chain(DEVINST dev) {
    std::vector<brl_diagnostics_hop> chain;
    for (DEVINST n = dev; n;) {
        const DWORD cs = node_u32(n, DEVPKEY_PciDevice_CurrentLinkSpeed);
        const DWORD cw = node_u32(n, DEVPKEY_PciDevice_CurrentLinkWidth);
        brl_diagnostics_hop h{};
        node_bdf(n, h.bdf);
        if (*h.bdf || cs || cw) {
            h.cur_speed = brl_diagnostics_link_speed_v1(cs);
            h.max_speed = brl_diagnostics_link_speed_v1(node_u32(n, DEVPKEY_PciDevice_MaxLinkSpeed));
            h.cur_width = cw ? (int)cw : -1;
            const DWORD mw = node_u32(n, DEVPKEY_PciDevice_MaxLinkWidth);
            h.max_width = mw ? (int)mw : -1;
            chain.insert(chain.begin(), h);
        }
        DEVINST parent = 0;
        if (CM_Get_Parent(&parent, n, 0) != CR_SUCCESS) break;
        n = parent;
    }
    return chain;
}

/* The adapter's memory as its driver states it: HardwareInformation.qwMemorySize in the driver
 * key (a WDDM display driver writes it), -1 when absent. */
int64_t driver_vram(HDEVINFO set, SP_DEVINFO_DATA* d) {
    HKEY k = SetupDiOpenDevRegKey(set, d, DICS_FLAG_GLOBAL, 0, DIREG_DRV, KEY_READ);
    if (k == INVALID_HANDLE_VALUE) return -1;
    unsigned long long v = 0;
    DWORD bytes = sizeof v, type = 0;
    int64_t out = -1;
    if (RegQueryValueExW(k, L"HardwareInformation.qwMemorySize", nullptr, &type, (LPBYTE)&v, &bytes) ==
            ERROR_SUCCESS && (type == REG_QWORD || type == REG_BINARY) && bytes == sizeof v)
        out = (int64_t)v;
    RegCloseKey(k);
    return out;
}

/* Every present display-class device: its PCI address (domain 0; Windows reports bus, device and
 * function), vendor and device IDs, the service bound to it, its PCIe path, the VRAM its driver
 * states and its NUMA node. `integrated` stays false here; the engine fills in the name, rank and
 * device of the cards it uses from the runtime. */
bool read_cards(void* context, brl_diagnostics_card_fn card) {
    HDEVINFO set = SetupDiGetClassDevsW(&GUID_DEVCLASS_DISPLAY, nullptr, nullptr, DIGCF_PRESENT);
    if (set == INVALID_HANDLE_VALUE) return true;
    std::unique_ptr<void, decltype(&SetupDiDestroyDeviceInfoList)> owner(set, SetupDiDestroyDeviceInfoList);
    SP_DEVINFO_DATA d{};
    d.cbSize = sizeof d;
    for (DWORD i = 0; SetupDiEnumDeviceInfo(set, i, &d); ++i) {
        brl_diagnostics_card c{};
        const std::string hw = reg_prop(set, &d, SPDRP_HARDWAREID);
        if (!brl_diagnostics_pci_id_v1(hw.c_str(), &c.pci)) continue;
        DWORD bus = 0, addr = 0, type = 0;
        const bool have_bus = SetupDiGetDeviceRegistryPropertyW(set, &d, SPDRP_BUSNUMBER, &type,
                                                                (PBYTE)&bus, sizeof bus, nullptr);
        const bool have_addr = SetupDiGetDeviceRegistryPropertyW(set, &d, SPDRP_ADDRESS, &type,
                                                                 (PBYTE)&addr, sizeof addr, nullptr);
        char bdf[32]{};
        if (have_bus && have_addr)
            std::snprintf(bdf, sizeof bdf, "0000:%02lx:%02lx.%lx", bus, (addr >> 16) & 0xffff, addr & 0xffff);
        const auto driver = reg_prop(set, &d, SPDRP_SERVICE);
        const auto chain = link_chain(d.DevInst);
        c.bdf = bdf;
        c.driver = driver.c_str();
        c.chain = chain.data();
        c.hops = chain.size();
        c.numa_node = -1;
        c.vram_total = driver_vram(set, &d);
        {
            DEVPROPTYPE type = 0;
            INT32 node = -1;
            if (SetupDiGetDevicePropertyW(set, &d, &DEVPKEY_Device_Numa_Node, &type, (PBYTE)&node,
                                          sizeof node, nullptr, 0) && type == DEVPROP_TYPE_UINT32)
                c.numa_node = (int)node;
        }
        if (!card(context, &c)) return false;
    }
    return true;
}

void read_host(HostFacts& h) {
    SYSTEM_INFO si{};
    GetNativeSystemInfo(&si);
    if (si.dwPageSize) h.page_size = (int64_t)si.dwPageSize;
    read_cpus(&h);
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    if (GlobalMemoryStatusEx(&m)) {
        h.mem_total = (int64_t)m.ullTotalPhys;
        h.mem_available = (int64_t)m.ullAvailPhys;
    }
    read_page_files(&h);
    read_release(&h);
    read_power_plan(&h);
}

}  /* namespace */

extern "C" int brl_diagnostics_collect_v1(void* context, brl_diagnostics_host_fn host,
                                           brl_diagnostics_card_fn card) noexcept {
    if (!host || !card) return 0;
    try {
        HostFacts h;
        read_host(h);
        const brl_diagnostics_host record{
            h.cpu_model.c_str(), h.cores, h.threads, h.page_size, h.mem_total, h.mem_available,
            h.swap_total, h.swap_free, h.kernel.c_str(), h.distro.c_str(),
            h.cpu_governor.c_str(), h.cpu_driver.c_str()
        };
        return host(context, &record) && read_cards(context, card);
    } catch (...) {
        return 0;
    }
}
