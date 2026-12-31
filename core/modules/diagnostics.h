/* Private Windows inventory ABI. Records, strings and arrays are borrowed only for
 * the duration of a callback. Text is NUL-terminated UTF-8. Unknowns are "" or -1. */
#pragma once

#include <stddef.h>
#include <stdint.h>

struct brl_diagnostics_host {
    const char* cpu_model;
    int32_t cores, threads;
    int64_t page_size, mem_total, mem_available, swap_total, swap_free;
    const char* kernel;
    const char* distro;
    const char* cpu_governor;
    const char* cpu_driver;
};

struct brl_diagnostics_pci {
    char vendor[7], device[7];  // "0x" and up to four hex digits
};

struct brl_diagnostics_hop {
    char bdf[32];
    const char* cur_speed;
    const char* max_speed;
    int32_t cur_width, max_width;
};

struct brl_diagnostics_card {
    const char* bdf;
    brl_diagnostics_pci pci;
    const char* driver;
    int64_t vram_total;
    int32_t numa_node;
    const brl_diagnostics_hop* chain;  // root port first
    size_t hops;
};

extern "C" {
typedef int (*brl_diagnostics_host_fn)(void*, const brl_diagnostics_host*) noexcept;
typedef int (*brl_diagnostics_card_fn)(void*, const brl_diagnostics_card*) noexcept;

/* One host, then each present display-class PCI adapter. Callbacks return 1 to
 * continue. A rejected record or internal failure returns 0, discard the snapshot. */
int brl_diagnostics_collect_v1(void* context, brl_diagnostics_host_fn host,
                               brl_diagnostics_card_fn card) noexcept;

/* Pure decoders shared by the live collector and inert fixtures. A non-PCI hardware
 * ID returns 0. The link-speed string is static, empty for unrecognized codes. */
int brl_diagnostics_pci_id_v1(const char* hardware_id, brl_diagnostics_pci* pci) noexcept;
const char* brl_diagnostics_link_speed_v1(uint32_t code) noexcept;
}
