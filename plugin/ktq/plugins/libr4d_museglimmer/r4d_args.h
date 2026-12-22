// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_args.h -- shared parameter, operand, and alignment helpers for libr4d_museglimmer.
 *
 * Pure host-safe helpers over rad_abi.h and rad_plugin.h (no HIP dependency), so host table and
 * shape units compile and test without ROCm.
 */
#ifndef R4D_MUSEGLIMMER_ARGS_H
#define R4D_MUSEGLIMMER_ARGS_H

#include "rad_abi.h"
#include "rad_plugin.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static inline long long r4d_geti_or(const RadArgs* a, const char* k, long long dflt) {
    return rad_args_geti_or(a, k, dflt);
}

static inline const char* r4d_gets(const RadArgs* a, const char* k) {
    return rad_args_gets(a, k);
}

static inline double r4d_getf(const RadArgs* a, const char* k, double dflt) {
    if (!a || !k) return dflt;
    for (int i = 0; i < a->n_p; ++i) {
        if (!a->p[i].key || std::strcmp(a->p[i].key, k) != 0) continue;
        if (a->p[i].kind == RAD_P_F64) return a->p[i].dval;
        if (a->p[i].kind == RAD_P_INT) return (double)a->p[i].ival;
        if (a->p[i].kind == RAD_P_STR && a->p[i].sval && a->p[i].sval[0]) {
            char* end = nullptr;
            const double v = std::strtod(a->p[i].sval, &end);
            return (end && end != a->p[i].sval) ? v : dflt;
        }
        return dflt;
    }
    return dflt;
}

static inline const char* r4d_pgets(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

static inline const RadTensor* r4d_opt(const RadArgs* a, int i) { return rad_arg_in(a, i); }

static inline int r4d_contig(const RadTensor* t) { return rad_tensor_is_contiguous(t); }

static inline long long r4d_numel(const RadTensor* t) {
    if (!t || t->rank == 0) return 0;
    long long n = 1;
    for (uint32_t d = 0; d < t->rank; ++d) {
        if (t->shape[d] <= 0) return 0;
        n *= t->shape[d];
    }
    return n;
}

static inline long long r4d_rows_pitch(const RadTensor* t, long long cols, long long* out_rows) {
    if (!t || cols <= 0) return -1;
    if (t->rank == 1) {
        if (cols != 1 || t->shape[0] < 1 || t->stride[0] < 1) return -1;
        if (out_rows) *out_rows = t->shape[0];
        return t->stride[0];
    }
    if (t->rank == 2) {
        if (t->shape[0] < 1 || t->shape[1] != cols || t->stride[1] != 1 || t->stride[0] < cols)
            return -1;
        if (out_rows) *out_rows = t->shape[0];
        return t->stride[0];
    }
    return -1;
}

static inline int r4d_trace_on(void) {
    static int on = -1;
    if (on < 0) {
        const char* e = std::getenv("RAD_R4D_TRACE");
        on = (e && *e && *e != '0');
    }
    return on;
}

static inline bool r4d_chain_unbounded(void) {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
        return !(e && *e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 ||
                             std::strcmp(e, "false") == 0));
    }();
    return on;
}

static inline int r4d_refused(int code, const char* file, int line) {
    if (r4d_trace_on())
        std::fprintf(stderr, "[r4d_museglimmer] %s:%d refused -> %d\n", file, line, code);
    return code;
}
#define R4D_NO(code) r4d_refused((code), __FILE__, __LINE__)

#endif /* R4D_MUSEGLIMMER_ARGS_H */
