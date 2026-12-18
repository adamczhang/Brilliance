#include "../brt/rank_timing.h"
#include <cstdio>
#include <cstring>

int main() {
    brl::brt::RankTiming timing;
    timing.enter(-1, 999, 0, 0, 0);
    timing.enter(3, 999, 0, 0, 0);
    timing.enter(0, 1, 0, 1024, 123);
    for (int i = 0; i < 100; ++i) timing.enter(1, i + 2, -1, 1, i + 200);
    timing.enter(2, 102, 0, 128, 300);
    unsigned seen = 0;
    bool valid = true;
    timing.report([&](const char* phase, const auto& s) {
        if (seen == 0)
            valid &= !std::strcmp(phase, "prefill") && s.serial == 1 && s.tokens == 1024;
        else if (seen <= 64)
            valid &= !std::strcmp(phase, "decode") && s.step == int(seen + 37) &&
                     s.serial == seen + 37 && s.draft == -1 && s.ns == seen + 235;
        else
            valid &= !std::strcmp(phase, "mixed") && s.serial == 102 && s.ns == 300;
        ++seen;
    });
    if (!valid || seen != 66) {
        std::fprintf(stderr, "rank timing: invalid phase, order or window (%u records)\n", seen);
        return 1;
    }
    return 0;
}
