// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
/* r4d_args.h -- shared parameter, operand, and contiguity helpers for libr4d_hy4flash.
 *
 * Host translation units (r4d_rows.cpp, r4d_shapes.cpp) include this header
 * without ROCm or r4d.h.
 */
#ifndef R4D_ARGS_H
#define R4D_ARGS_H

#include "rad_abi.h"
#include "rad_plugin.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

/* ================================================================== parameter access */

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

/* ================================================================== operand access */

static inline const RadTensor* r4d_opt(const RadArgs* a, int i) { return rad_arg_in(a, i); }

static inline int64_t r4d_addr(const RadTensor* t) { return t ? (int64_t)(uintptr_t)t->data : 0L; }

static inline long long r4d_dim(const RadTensor* t, int i) {
    if (!t || i < 0 || (uint32_t)i >= t->rank) return 0;
    return t->shape[i];
}

static inline long long r4d_numel(const RadTensor* t) { return rad_tensor_numel(t); }

static inline int r4d_contig(const RadTensor* t) { return rad_tensor_is_contiguous(t); }

/* Contiguous in every axis except the leading one; returns stride[0] in elements, or -1. */
static inline long long r4d_row_pitch(const RadTensor* t) {
    if (!t || t->rank == 0) return -1;
    if (t->rank == 1) return 1;
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return -1;
        acc *= t->shape[i];
    }
    return t->stride[0];
}

/* [rows..., n] read as (rows, n): returns pitch in elements, or -1. */
static inline long long r4d_rows_pitch(const RadTensor* t, long long n, long long* rows) {
    if (!t || t->rank < 1 || n <= 0) return -1;
    const long long nel = rad_tensor_numel(t);
    if (nel % n) return -1;
    *rows = nel / n;
    if (t->rank == 1) return n;
    if (t->shape[t->rank - 1] == n) {
        if (t->stride[t->rank - 1] != 1) return -1;
        return t->rank >= 2 ? t->stride[t->rank - 2] : n;
    }
    if (rad_tensor_is_contiguous(t)) return n;
    long long trail = 1;
    for (int i = 1; i < (int)t->rank; ++i) trail *= t->shape[i];
    return trail == n ? r4d_row_pitch(t) : -1;
}

static inline int r4d_aligned(const void* p, unsigned bytes) {
    return p ? (((uintptr_t)p & (uintptr_t)(bytes - 1)) == 0) : 1;
}

/* ================================================================== refusal trace */

static inline int r4d_trace_on(void) {
    static int on = -1;
    if (on < 0) { const char* e = std::getenv("RAD_R4D_TRACE"); on = (e && *e && *e != '0'); }
    return on;
}

static inline int r4d_refused(int code, const char* file, int line) {
    if (r4d_trace_on()) std::fprintf(stderr, "[r4d] %s:%d refused -> %d\n", file, line, code);
    return code;
}
#define R4D_NO(code) r4d_refused((code), __FILE__, __LINE__)

/* ================================================================== constants & tuned configs */

enum {
    R4D_FP8_BLOCK = 128,
};

struct R4dTopkCfg { int rc; int nch; int pt1; };

extern "C" {
void r4d_cfg_topk(const RadArgs*, struct R4dTopkCfg*);
}  /* extern "C" */

static inline bool r4d_i32_ok(long long v) {
    return v >= (long long)INT32_MIN && v <= (long long)INT32_MAX;
}
static inline bool r4d_u32_ok(long long v) {
    return v >= 0 && v <= (long long)UINT32_MAX;
}
static inline bool r4d_mul_ok(long long a, long long b, long long* out) {
    return a >= 0 && b >= 0 && !__builtin_mul_overflow(a, b, out);
}
static inline bool r4d_add_ok(long long a, long long b, long long* out) {
    return a >= 0 && b >= 0 && !__builtin_add_overflow(a, b, out);
}
static inline bool r4d_mul3_ok(long long a, long long b, long long c, long long* out) {
    long long ab = 0;
    return r4d_mul_ok(a, b, &ab) && r4d_mul_ok(ab, c, out);
}

static inline bool r4d_chain_unbounded(void) {
    static const int v = []() {
        const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
        return (e && *e && *e != '0') ? 1 : 0;
    }();
    return v != 0;
}

static inline bool r4d_chain_ok(const RadArgs* a, long long n, long long cap = 64) {
    if (r4d_geti_or(a, "chain", 0) == 0) return false;
    return r4d_chain_unbounded() || n <= cap;
}

#endif  /* R4D_ARGS_H */
