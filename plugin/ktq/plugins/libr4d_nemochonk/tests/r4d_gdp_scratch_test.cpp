// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: use `long long` for int64-sized counters).
/* r4d_gdp_scratch_test.cpp: no launch asks for more of the split-V scratch than the op got when it was set up, for 1 to 64 rows, every number of sequences and heads and every setting of the split: so the
 * buffer never has to grow, and a recorded pass replays an address that is still right. By default the cooperative form always fits. */
#include "r4d_gdp_scratch.h"

#include <cstdio>
#include <initializer_list>

int main() {
    long long n = 0, bad = 0;
    for (long long H = 1; H <= 64; ++H) {
        const long long cap = gdp_vs_scratch_floats(H);
        for (long long N = 1; N <= 16; ++N)
            for (long long T = N; T <= 64; ++T)
                for (int asked : { 0, 4, 8 })      /* 0: the default; else RADIANCE_NEMO_GDP_VS */
                    for (bool want : { true, false }) {
                        const int first = asked ? asked : gdp_vs_auto(T, N * H);
                        int vs = first;
                        bool coop = want;
                        gdp_vs_form(T, N, H, cap, &vs, &coop);
                        const long long need = vs == 1 ? 0 : coop ? gdp_vs_coop_total_floats(T * H, N * H) : gdp_vs_plain_floats(T * H);
                        ++n;
                        if (need > cap || (!asked && (vs != first || (vs > 1 && coop != want)))) {
                            if (++bad <= 5) std::fprintf(stderr, "heads %lld, sequences %lld, rows %lld, split %d: needs %lld of %lld floats\n", H, N, T, vs, need, cap);
                        }
                    }
    }
    const long long unknown = gdp_vs_scratch_floats(0);
    for (long long H = 1; H <= kVsMaxHeads4; ++H) { ++n; bad += gdp_vs_coop_total_floats(kVsMaxRows * H, kVsMaxHeads4 / H * H) > unknown; }
    std::printf("%s: %lld cases, %lld wrong; KB an op: 6 heads %lld, 10 heads %lld, 12 heads %lld, 24 heads %lld\n", bad ? "FAIL" : "PASS", n, bad, gdp_vs_scratch_floats(6) / 256,
                gdp_vs_scratch_floats(10) / 256, gdp_vs_scratch_floats(12) / 256, gdp_vs_scratch_floats(24) / 256);
    return bad != 0;
}
