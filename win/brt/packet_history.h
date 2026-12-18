// Rolling Windows process-node counters. A zero delta can be a long kernel.
// The stall watch never consumes this data to decide whether to intervene.
#pragma once
#include <array>
#include <cstdint>

namespace brl::brt {

struct PacketSample {
    int64_t ms = 0;
    std::array<uint32_t, 8> queue{};
    std::array<uint32_t, 4> dma{};
    bool valid = false;
};

struct PacketHistory {
    enum Status { unknown, baseline, reset, measured };
    struct Delta {
        Status status;
        int64_t span_ms = 0;
        uint64_t queue = 0, dma = 0;
    };
    static constexpr unsigned depth = 12;
    std::array<PacketSample, depth> ring{};
    unsigned next = 0, count = 0;
    Status status = unknown;

    const PacketSample& latest() const { return ring[(next + depth - 1) % depth]; }

    void push(const PacketSample& s) {
        if (!s.valid) {
            count = 0;
            status = unknown;
            return;
        }
        if (count) {
            const auto& prev = latest();
            bool backwards = s.ms <= prev.ms;
            for (unsigned i = 0; i < s.queue.size(); ++i) backwards |= s.queue[i] < prev.queue[i];
            for (unsigned i = 0; i < s.dma.size(); ++i) backwards |= s.dma[i] < prev.dma[i];
            status = backwards ? reset : measured;
            if (backwards) count = 0;
        } else status = baseline;
        ring[next] = s;
        next = (next + 1) % depth;
        if (count < depth) ++count;
    }

    Delta delta(bool recent = false) const {
        if (status != measured) return {status};
        const auto& a = ring[(next + depth - (recent ? 2 : count)) % depth];
        const auto& b = latest();
        Delta result{measured, b.ms - a.ms};
        for (unsigned i = 0; i < a.queue.size(); ++i) result.queue += b.queue[i] - a.queue[i];
        for (unsigned i = 0; i < a.dma.size(); ++i) result.dma += b.dma[i] - a.dma[i];
        return result;
    }
};

} // namespace brl::brt
