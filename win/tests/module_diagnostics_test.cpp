/* Inert fixtures exercise the live inventory decoders without probing this machine. */
#include "../../core/modules/diagnostics.h"

#include <cstdio>
#include <cstring>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    brl_diagnostics_pci pci{};
    CHECK(brl_diagnostics_pci_id_v1("PCI\\VEN_10DE&DEV_2B8a&SUBSYS_00000000", &pci));
    CHECK(!std::strcmp(pci.vendor, "0x10de") && !std::strcmp(pci.device, "0x2b8a"));
    CHECK(brl_diagnostics_pci_id_v1("PCI\\VEN_1002", &pci));
    CHECK(!std::strcmp(pci.vendor, "0x1002") && !*pci.device);
    CHECK(brl_diagnostics_pci_id_v1("PCI\\DEV_7551", &pci));
    CHECK(!*pci.vendor && !std::strcmp(pci.device, "0x7551"));
    CHECK(!brl_diagnostics_pci_id_v1("ROOT\\DISPLAY", &pci));
    CHECK(!*pci.vendor && !*pci.device);
    CHECK(!brl_diagnostics_pci_id_v1(nullptr, &pci));
    CHECK(!brl_diagnostics_pci_id_v1("PCI\\VEN_1002", nullptr));

    const char* speeds[] = {"", "2.5 GT/s PCIe", "5.0 GT/s PCIe", "8.0 GT/s PCIe",
                            "16.0 GT/s PCIe", "32.0 GT/s PCIe", "64.0 GT/s PCIe", ""};
    for (uint32_t code = 0; code < sizeof speeds / sizeof speeds[0]; ++code)
        CHECK(!std::strcmp(brl_diagnostics_link_speed_v1(code), speeds[code]));
    CHECK(!*brl_diagnostics_link_speed_v1(UINT32_MAX));

    // Incomplete callback tables are refused before any Windows calls.
    CHECK(!brl_diagnostics_collect_v1(nullptr, nullptr, nullptr));
    return 0;
}
