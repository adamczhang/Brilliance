/* ktqi_plan_tab_test.cpp -- ktqi_plan_tab.h (the compile-time lane plans RateFrac reads) against ktqi_plan() (the
 * run-time plan, itself checked against the oracle by ktqi_plan_test.c): every fractional / sub-1 rate (m even 2..126,
 * m % 16 != 0), every lane, both runs, every field the kernels read (woff, shift, off, xr), and zero rows at integer
 * m. The table is a constexpr object here, so this also proves it fits the compiler's constant-evaluation budget.
 * And RateFrac's JOIN (the byte-sum GEMV at KA 1..3, m 18..62): for every lane run 0's words are its first word and one of
 * run 1's two -- de1 - de0 is 0 or 1, and run 0's second word (de0) is run 1's first when they differ, its second when not. */
#include "ktqi_plan.h"
#include "ktqi_plan_tab.h"
#include <stdio.h>

static constexpr ktqi_pt::Tab kTab = ktqi_pt::build();

int main() {
    long bad = 0, n = 0;
    for (int m = 2; m <= 126; m += 2) {
        for (int lane = 0; lane < 32; ++lane) {
            const uint32_t* e = kTab.e[m / 2][lane];
            if (m % 16 == 0) { bad += (e[0] | e[1] | e[2] | e[3]) != 0; continue; }
            KtqiPlan P;
            ktqi_plan(&P, lane, m / 16, ktqi_mask_n(m % 16));
            for (int r = 0; r < 2; ++r) {
                const uint32_t w = e[2 * r], o = e[2 * r + 1];
                bad += (w >> 24) != P.shift[r];
                for (int x = 0; x < 3; ++x) bad += (int)((w >> (8 * x)) & 0xFF) != P.woff[r][x];
                for (int i = 0; i < 4; ++i) {
                    bad += ((o >> (8 * i)) & 0xFF) != P.off[r][i];
                    const uint32_t xr = m < 16 ? (kTab.xr[m / 2][lane][2 * r + (i >> 1)] >> (16 * (i & 1))) & 0xFFFF : 0;
                    bad += xr != P.xr[r][i];
                    ++n;
                }
            }
        }
    }
    long jbad = 0, jn = 0;
    for (int m = 18; m < 64; m += 2) {
        if (m % 16 == 0) continue;
        for (int lane = 0; lane < 32; ++lane, ++jn) {
            const uint32_t* e = kTab.e[m / 2][lane];
            const int de0 = (int)((e[0] >> 16) & 0xFF), de1 = (int)((e[2] >> 16) & 0xFF);
            const int r1w0 = (int)((e[2] >> 8) & 0xFF), r1w1 = de1;   /* run 1's two words (de1 - 1 mod WORDS, de1) */
            jbad += !(de1 == de0 || de1 == de0 + 1);
            jbad += (de1 != de0 ? r1w0 : r1w1) != de0;
        }
    }
    printf("ktqi plan table: %ld lane-positions over 56 rates vs ktqi_plan(), %ld differences; JOIN (KA 1..3): %ld lanes, %ld bad\n"
           "PLAN TAB %s\n", n, bad, jn, jbad, bad || jbad ? "FAIL" : "PASS");
    return bad != 0 || jbad != 0;
}
