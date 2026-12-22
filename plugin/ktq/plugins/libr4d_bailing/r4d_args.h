// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_args.h -- shared parameter, operand, and alignment helpers for libr4d_bailing.
 *
 * Pure host-safe helpers over rad_abi.h and rad_plugin.h (no HIP dependency), so host table and
 * shape units compile and test without ROCm.
 */
#ifndef R4D_BAILING_ARGS_H
#define R4D_BAILING_ARGS_H

#include "rad_abi.h"
#include "rad_plugin.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

/* Parameter access over RadArgs and RadParam. */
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

/* Optional operand access. */
static inline const RadTensor* r4d_opt(const RadArgs* a, int i) { return rad_arg_in(a, i); }

/* Dense row-major contiguity and element count helpers. */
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

/* [rows..., K] flattened to (M, K). */
static inline int r4d_rows_of(const RadTensor* t, long long* M, long long* K) {
    if (!t || t->rank < 1) return RAD_E_SHAPE;
    *K = t->shape[t->rank - 1];
    *M = 1;
    for (uint32_t i = 0; i + 1 < t->rank; ++i) *M *= t->shape[i];
    return (*M >= 1 && *K >= 1) ? RAD_OK : RAD_E_SHAPE;
}

/* Pointer alignment check for 16-byte vector loads. */
static inline int r4d_aligned(const void* p, unsigned bytes) {
    return p ? (((uintptr_t)p & (uintptr_t)(bytes - 1u)) == 0u) : 1;
}

/* Row pitch for a 1-D or 2-D tensor with logical row width `cols`; returns < 0 on bad stride. */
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

/* Optional refusal trace controlled by RAD_R4D_TRACE. */
static inline int r4d_trace_on(void) {
    static int on = -1;
    if (on < 0) {
        const char* e = std::getenv("RAD_R4D_TRACE");
        on = (e && *e && *e != '0');
    }
    return on;
}

static inline int r4d_refused(int code, const char* file, int line) {
    if (r4d_trace_on()) std::fprintf(stderr, "[r4d_bailing] %s:%d refused -> %d\n", file, line, code);
    return code;
}
#define R4D_NO(code) r4d_refused((code), __FILE__, __LINE__)

#endif /* R4D_BAILING_ARGS_H */
