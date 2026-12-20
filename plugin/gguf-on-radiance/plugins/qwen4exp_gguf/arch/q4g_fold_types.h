/* q4g_fold_types.h -- which weight types the q4g_kernels fold switches (B3, B4, B5, B13) may take.
 *
 * A fold moves a layer's GEMM onto the plugin's decode kernel, so it keeps that layer's bits only where the plugin
 * already served the plain GEMM. The six types below are the ones the plugin's decode rows take; Q4G_FOLD_TYPES (a
 * comma list, read at build) narrows them, e.g. Q4G_FOLD_TYPES=q4_K,iq4_xs,iq2_s,iq3_s,q2_0 leaves iq4_nl layers
 * as they are where the stock rows serve iq4_nl's plain decode GEMM. Unset, all six are taken. */
#pragma once

#include <cstdlib>
#include <cstring>

inline bool q4g_fold_type_ok(const char* ty) {
    if (!ty) return false;
    bool known = false;
    static const char* const kTypes[] = { "q4_K", "iq4_xs", "iq2_s", "iq3_s", "q2_0", "iq4_nl" };
    for (const char* t : kTypes)
        if (!std::strcmp(ty, t)) known = true;
    if (!known) return false;
    const char* const list = std::getenv("Q4G_FOLD_TYPES");
    if (!list || !*list) return true;
    const size_t n = std::strlen(ty);
    for (const char* p = list; *p;) {
        const char* e = std::strchr(p, ',');
        const size_t len = e ? (size_t)(e - p) : std::strlen(p);
        if (len == n && !std::strncmp(p, ty, n)) return true;
        if (!e) break;
        p = e + 1;
    }
    return false;
}
