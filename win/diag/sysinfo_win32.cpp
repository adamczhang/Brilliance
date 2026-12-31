/* Copy the Windows inventory into the engine's own report records. The collector
 * knows nothing about runtime devices, ranks, logging or the active backend. */
#include "diag/diag.h"

#include "../../core/modules/diagnostics.h"

#include <algorithm>
#include <utility>

namespace rad::diag {
namespace {

int copy_host(void* context, const brl_diagnostics_host* record) noexcept {
    try {
        HostFacts& h = static_cast<Facts*>(context)->host;
        h.cpu_model = record->cpu_model;
        h.cores = record->cores;
        h.threads = record->threads;
        h.page_size = record->page_size;
        h.mem_total = record->mem_total;
        h.mem_available = record->mem_available;
        h.swap_total = record->swap_total;
        h.swap_free = record->swap_free;
        h.kernel = record->kernel;
        h.distro = record->distro;
        h.cpu_governor = record->cpu_governor;
        h.cpu_driver = record->cpu_driver;
        h.iommu = "unknown";
        h.iommu_why = "not read on Windows";
        return 1;
    } catch (...) {
        return 0;
    }
}

int copy_card(void* context, const brl_diagnostics_card* record) noexcept {
    try {
        CardFacts c;
        c.bdf = record->bdf;
        c.vendor = record->pci.vendor;
        c.pci_device = record->pci.device;
        c.driver = record->driver;
        c.vram_total = record->vram_total;
        c.numa_node = record->numa_node;
        c.chain.reserve(record->hops);
        for (size_t i = 0; i < record->hops; ++i) {
            const auto& h = record->chain[i];
            c.chain.push_back({h.bdf, h.cur_speed, h.max_speed, h.cur_width, h.max_width});
        }
        static_cast<Facts*>(context)->cards.push_back(std::move(c));
        return 1;
    } catch (...) {
        return 0;
    }
}

}  // namespace

void collect_windows(Facts* f) {
    Facts snapshot;
    if (!brl_diagnostics_collect_v1(&snapshot, copy_host, copy_card)) return;
    std::sort(snapshot.cards.begin(), snapshot.cards.end(),
              [](const CardFacts& a, const CardFacts& b) { return a.bdf < b.bdf; });
    *f = std::move(snapshot);
}

}  // namespace rad::diag
