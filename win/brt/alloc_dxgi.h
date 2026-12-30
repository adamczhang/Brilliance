// DXGI measures this process on one adapter. A change can suggest where a
// hipMalloc went, but cannot establish the backing of an individual pointer.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>

namespace brl::brt::alloc_dxgi {

constexpr std::int64_t kMinBytes = 512LL << 20;

struct Usage {
    std::int64_t local = -1;
    std::int64_t non_local = -1;
    bool valid() const noexcept { return local >= 0 && non_local >= 0; }
};

// Return the two increases only when a warning is warranted. Allow a late
// LOCAL update the full window even if NON_LOCAL has already jumped.
template<class Probe>
std::optional<Usage> possible_spill(Probe& probe, std::int64_t bytes, Usage before) {
    if (bytes < kMinBytes || !before.valid()) return std::nullopt;
    using namespace std::chrono_literals;
    const auto deadline = probe.now() + 200ms;
    const auto half = bytes / 2 + bytes % 2;
    Usage previous = before;
    for (;;) {
        const Usage current = probe.read();
        // Missing or decreasing counters can hide other work in this process.
        if (!current.valid() || current.local < previous.local || current.non_local < previous.non_local)
            return std::nullopt;
        const Usage delta{current.local - before.local, current.non_local - before.non_local};
        if (delta.local >= half) return std::nullopt;
        // Allow one allocation unit of rounding (as in card_has_room). A
        // larger combined jump cannot be attributed to this allocation alone.
        if (std::uint64_t(delta.local) + std::uint64_t(delta.non_local) > std::uint64_t(bytes) + (2ULL << 20))
            return std::nullopt;
        const auto now = probe.now();
        if (now >= deadline) {
            if (delta.non_local >= half) return delta;
            return std::nullopt;
        }
        previous = current;
        probe.sleep_until((std::min)(deadline, now + 20ms));
    }
}

}  // namespace brl::brt::alloc_dxgi
