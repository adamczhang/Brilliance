// Windows steady_clock uses QPC, common to all rank processes on one boot.
// Sample host arrival at the model pass, never add a stream fence or log on
// the issuing path. Keep a separate rolling window for each phase.
#pragma once
#include <array>
#include <cstdint>

namespace brl::brt {

struct RankTiming {
    char run[65]{};
    struct Sample {
        uint64_t serial, ns;
        int step, draft;
        int64_t tokens;
    };
    static constexpr unsigned capacity = 64;
    struct Window {
        std::array<Sample, capacity> samples{};
        uint64_t count = 0;
    };
    Window phases[3];
    uint64_t serial = 0;

    void enter(int phase, int step, int draft, int64_t tokens, uint64_t ns) {
        if (phase < 0 || phase >= 3) return;
        Window& w = phases[phase];
        w.samples[w.count++ % capacity] = {++serial, ns, step, draft, tokens};
    }

    template<class Emit> void report(Emit emit) const {
        constexpr const char* labels[] = {"prefill", "decode", "mixed"};
        for (int i = 0; i < 3; ++i) {
            const Window& w = phases[i];
            for (uint64_t j = w.count > capacity ? w.count - capacity : 0; j < w.count; ++j)
                emit(labels[i], w.samples[j % capacity]);
        }
    }
};

} // namespace brl::brt
