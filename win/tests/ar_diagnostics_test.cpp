#include "../../libr4d/r4d_ar_diagnostics.h"
#include <cstdio>
#include <vector>

using namespace r4d_diag;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed: %s\n", #expr); return 1; } } while (0)

int main() {
    CHECK(reason(false, true, false) == flag_present);
    CHECK(reason(false, false, true) == flag_absent);
    CHECK(reason(true, true, true) == ack_both_present);
    CHECK(reason(true, false, true) == ack_flag_absent);
    CHECK(reason(true, true, false) == ack_value_absent);
    CHECK(reason(true, false, false) == ack_both_absent);
    CHECK(operations(3) == 0 && operations(2) == 7 && operations(4) == 9);
    CHECK(first(2) == 1 && first(4) == 16);
    constexpr unsigned blocks = 512;
    for (unsigned world : {2u, 4u}) {
        const unsigned count = words(world, blocks);
        std::vector<unsigned> data(count + 2, 42);
        unsigned* const start = data.data() + 1;
        clear(start, world, blocks);
        CHECK(data.front() == 42 && data.back() == 42);
        unsigned end = 0;
        for (unsigned op = first(world); op < first(world) + operations(world); ++op) {
            Totals t;
            for (unsigned b = 0; b < blocks; ++b) {
                const unsigned pos = offset(world, blocks, op, b);
                CHECK(pos == end);
                end += fields * 2;
                CHECK(end <= count);
                auto* row = start + pos;
                if (b == 0) row[exchanges * 2] = 1000000 * (world - 1);
                if (b == blocks - 1) {
                    row[flag_absent * 2] = 1;
                    row[ack_both_present * 2] = 4;
                    row[ack_both_absent * 2] = 1;
                }
                t.add(row);
            }
            CHECK(t.flag_wait() == 1 && t.ack_wait() == 5);
            CHECK(t.per_million() == (world == 2 ? 6.0 : 2.0));
        }
        CHECK(end == count);
        start[1] = 1;
        Totals large;
        large.add(start);
        CHECK(large.n[exchanges] == (1ull << 32) + start[0]);
        clear(start, world, blocks);
        Totals empty;
        for (unsigned i = 0; i < count; i += fields * 2) empty.add(start + i);
        CHECK(empty.per_million() == 0 && !empty.n[exchanges] && !empty.flag_wait() && !empty.ack_wait());
    }
    return 0;
}
