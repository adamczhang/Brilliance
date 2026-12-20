// MODIFIED for Brilliance: only HC row caps apply, clamp before narrowing on LLP64.
/* q4g_rows.h -- the row caps of the decode-band rows that a step of several sequences reaches, as build-time
 * ceilings and run-time values. Included by q4g_plugin.cpp (the rows' constraints) and by the kernel units (the
 * dispatch), so both read the same variable the same way. Every value is read once, at load.
 *
 * A step's row count is the sequences in it times (1 + the draft depth): one request at MTP depth 1 is 2 rows, two
 * requests 4, four 8, eight 16. The decode band of every GGUF row here ends at 16 (BAND in q4g_plugin.cpp); past
 * it the prompt kernels (tiled, WMMA) serve, which sum in another order. So 16 is the ceiling for every cap here.
 *
 *   Q4G_HC_MAXM (build)  the most rows the plugin's hc_read / hc_write_read rows are built for (default 8).
 *   Q4G_HC_ROWS (run)    the most rows those rows declare (default 8, the served behaviour; at most Q4G_HC_MAXM).
 *                        Above it Radiance's own hc rows serve, which switch to their tiled forms at 9 rows.
 */
#pragma once
#include <cstdlib>

#ifndef Q4G_HC_MAXM
#define Q4G_HC_MAXM 8
#endif
static_assert(Q4G_HC_MAXM >= 1 && Q4G_HC_MAXM <= 16, "Q4G_HC_MAXM: 1..16, the decode band");

/* An integer variable clamped to [lo, hi], `def` when unset or not a number. */
static inline int q4g_env_rows(const char* name, int def, int lo, int hi) {
    const char* e = std::getenv(name);
    int v = def;
    if (e && *e) {
        char* end = nullptr;
        const long long l = std::strtoll(e, &end, 10);
        if (end && *end == '\0') v = l < lo ? lo : l > hi ? hi : (int)l;
    }
    return v < lo ? lo : v > hi ? hi : v;
}
static inline int q4g_hc_rows_cap() {
    static const int v = q4g_env_rows("Q4G_HC_ROWS", 8 < Q4G_HC_MAXM ? 8 : Q4G_HC_MAXM, 1, Q4G_HC_MAXM);
    return v;
}
