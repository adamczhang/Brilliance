#include "../libr3d/r3d_qsa_union.h"
#include <algorithm>
#include <cstdio>

int main() {
    // Each row can omit the page or select a prefix of length 1..4.
    // Include empty padding and every possible ordering of mixed prefixes.
    using namespace r3d_qsa_union;
    int combinations = 1;
    for (int r = 0; r < rows; ++r) combinations *= 5;
    for (int pattern = 0; pattern < combinations; ++pattern) {
        uint32_t mask = 0;
        int longest = 0;
        for (int r = 0, p = pattern; r < rows; ++r, p /= 5) {
            longest = std::max(longest, p % 5);
            mask |= page_bits(r, p % 5);
        }
        for (int r = 0, p = pattern; r < rows; ++r, p /= 5) {
            if (int((mask >> (4 * r)) & 15u) != p % 5) {
                std::fprintf(stderr, "wrong score mask for pattern %d row %d\n", pattern, r);
                return 1;
            }
        }
        for (int slot = 0; slot < 4; ++slot) {
            const uint32_t bits = slot < longest ? 0x3f803c00u : 0x7fc07c00u;
            if (guard_v(mask, slot, bits) != (slot < longest ? bits : 0u)) {
                std::fprintf(stderr, "wrong V mask for pattern %d slot %d\n", pattern, slot);
                return 1;
            }
        }
    }
    std::printf("checked %d QSA page masks\n", combinations);
    return 0;
}
