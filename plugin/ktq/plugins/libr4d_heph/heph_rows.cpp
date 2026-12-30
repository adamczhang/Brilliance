// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* heph_rows.cpp -- op schemas, kernel rows, operand shapes, argument checks and Plugin ABI 53 exports of libr4d_heph (upstream ktqi_heph). Host C++, no HIP: heph_dev.h names the launchers. */
#include "heph_dev.h"
#include "r4d_args.h"
#include "rad_abi_layout.h"

#include <climits>
#include <cstring>

#ifndef HEPH_PROBE      /* the schema probe has no kernels, and no dispatch log */
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0, r4d_dispatch_n = 0;
#endif

namespace {

constexpr int kPrefillRows = 1 << 20;      /* rows x K stays below 4 GB: the prefill kernels address a launch's activations in 32 bits */

/* ---- arguments */
const RadTensor* operand(const RadArgs* a, int i) { return i < a->n_t && a->t[i].data ? &a->t[i] : nullptr; }
bool matrix(const RadTensor* t, uint32_t dtype, int64_t rows, int64_t cols, unsigned align) {
    return t && t->dtype == dtype && t->rank == 2 && t->stride[1] == 1 && t->shape[0] >= rows && t->shape[1] >= cols && t->stride[0] >= cols && r4d_aligned(t->data, align) &&
           (size_t)t->stride[0] * (rad_dtype_bits(dtype) / 8) % align == 0;
}
bool vector_i32(const RadTensor* t, int64_t n) { return t && t->dtype == RAD_I32 && t->rank == 1 && t->stride[0] == 1 && t->shape[0] >= n; }
/* [experts, rows, cols]; stride 0 on the first axis: the data is a table of pointers */
int table(const RadTensor* t, uint32_t dtype, int64_t n, int64_t rows, int64_t cols, const void** p, int* step, int* row) {
    const int64_t b = rad_dtype_bits(dtype) / 8;
    if (!t || t->dtype != dtype || t->rank != 3 || t->shape[0] < n || t->shape[1] != rows || t->shape[2] != cols || t->stride[2] != 1 || t->stride[1] < cols || t->stride[1] * b > INT_MAX / 8) return RAD_E_SHAPE;
    if (t->stride[0] && (t->stride[0] < rows * t->stride[1] || t->stride[0] * b > INT_MAX)) return RAD_E_STRIDE;
    *p = t->data; *step = (int)(t->stride[0] * b); *row = (int)(t->stride[1] * b);
    return RAD_OK;
}
/* The exponents of K columns. The core describes a weight to a launch by its DECLARED shape, also where the layout hook stored something else: a piece narrower than its segment (relayout_down) comes as
 * rows of the whole segment's bytes, and what the pointers lead to are rows of heph_exp_bytes(K) bytes without a gap. */
int exps_table(const RadTensor* t, int64_t n, int64_t rows, int64_t K, int64_t seg, const void** p, int* step, int* row) {
    if (!heph_seg_ok(seg)) return RAD_E_INVAL;
    if (!t || t->rank != 3 || t->shape[2] == heph_exp_bytes(K)) return table(t, RAD_U8, n, rows, heph_exp_bytes(K), p, step, row);
    const int64_t src_cols = heph_exp_src_cols_seg(t->shape[2], seg);
    if (src_cols <= 0 || K >= src_cols || (HEPH_SEG % K != 0 && heph_dev_seg(K) == HEPH_SEG)) return RAD_E_SHAPE;
    const int rc = table(t, RAD_U8, n, rows, t->shape[2], p, step, row);
    if (rc == RAD_OK && *step) return RAD_E_STRIDE;      /* stored pieces are found by pointers only */
    *row = (int)(HEPH_SEG % K == 0 ? heph_exp_bytes(K) : heph_dev_exp_bytes(K));
    return rc;
}
int weights(const RadArgs* a, int first, bool up, HephMeta* m) {
    static const char* const kR4[HEPH_TABLES] = { "r4", "r4_1", "r4_2", "r4_3", "r4_4", "r4_5", "r4_6", "r4_7" };
    const int ring = (int)r4d_geti_or(a, "ring", 0);
    const int64_t seg = up ? HEPH_SEG : r4d_geti_or(a, "seg", HEPH_SEG);
    if (!heph_seg_ok(seg)) return RAD_E_INVAL;
    m->rcost = 12;      /* the best split of single launches: up a column of weights costs a row on it, down three */
    for (int t = 0; t < HEPH_TABLES; ++t) {
        const int at = heph_table_at(m->experts, t), n = heph_table_at(m->experts, t + 1) - at, r4 = (int)r4d_geti_or(a, kR4[t], 0);
        m->at[t] = at;
        if (n == 0) continue;      /* fewer experts than tables */
        if (!heph_rate_ok(r4)) return RAD_E_INVAL;
        if (r4 != HEPH_RAW && ring != (up ? HEPH_UP_RING : HEPH_DOWN_RING)) return RAD_E_UNSUPPORTED;
        int wrow = 0, erow = 0;
        int rc = table(operand(a, first + 2 * t), RAD_U32, n, m->N, heph_row_words(m->K, r4), &m->w[t], &m->wstep[t], &wrow);
        if (rc == RAD_OK) rc = exps_table(operand(a, first + 2 * t + 1), n, m->N, m->K, seg, &m->e[t], &m->estep[t], &erow);
        if (rc != RAD_OK) return rc;
        if (m->runs == 0 || m->r4[m->runs - 1] != r4) {
            if (m->runs == HEPH_RUNS) return RAD_E_UNSUPPORTED;
            m->r4[m->runs] = r4; m->lo[m->runs] = at; m->wrow[m->runs] = wrow; m->cost[m->runs] = up ? r4 : 3 * r4;
            ++m->runs;
        }
        if (m->wrow[m->runs - 1] != wrow || (m->erow && m->erow != erow)) return RAD_E_STRIDE;
        m->erow = erow;
        m->lo[m->runs] = at + n;
    }
    for (int b = m->runs + 1; b <= HEPH_RUNS; ++b) m->lo[b] = m->experts;
    return RAD_OK;
}
/* The parameter M is the upper bound of the row band the core chose this kernel for; the step's own rows are what `sorted` holds, top_k a row. */
int geometry(const RadArgs* a, int sorted, HephMeta* m) {
    const int64_t band = r4d_geti_or(a, "M", 0), N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0), ne = r4d_geti_or(a, "n_expert", 0), tk = r4d_geti_or(a, "top_k", 0);
    const RadTensor* so = operand(a, sorted);
    if (!so || so->rank != 1 || tk < 1 || so->shape[0] % tk) return RAD_E_SHAPE;
    const int64_t M = so->shape[0] / tk;
    if (M > band) return RAD_E_SHAPE;
    if (M < 1 || N < 128 || N % 128 || N > 65536 || K < 128 || ne < 1 || ne > 512 || tk > 32 || M > kPrefillRows || M * tk > kPrefillRows) return RAD_E_SHAPE;
    m->M = (int)M; m->N = (int)N; m->K = (int)K; m->experts = (int)ne; m->topk = (int)tk; m->T = (int)(M * tk);
    return RAD_OK;
}

int launch_up(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < HEPH_UP_N) return R4D_NO(RAD_E_INVAL);
    HephMeta m{};
    int rc = geometry(a, HEPH_UP_SORTED, &m);
    if (rc == RAD_OK && !heph_up_k_ok(m.K)) rc = RAD_E_SHAPE;
    if (rc == RAD_OK) rc = weights(a, HEPH_UP_W0, true, &m);
    if (rc != RAD_OK) return R4D_NO(rc);
    const bool decode = m.M <= HEPH_X_ROWS;
    const RadTensor *x = operand(a, HEPH_UP_X), *q8 = operand(a, HEPH_UP_A), *as = operand(a, HEPH_UP_AS), *so = operand(a, HEPH_UP_SORTED), *of = operand(a, HEPH_UP_OFFSET), *q = operand(a, HEPH_UP_Q), *qs = operand(a, HEPH_UP_S);
    if (!vector_i32(so, m.T) || !vector_i32(of, m.experts + 1) || !matrix(q, RAD_F8E4M3, m.T, m.N, 16) || !matrix(qs, RAD_F32, m.T, m.N / 32, 4)) return R4D_NO(RAD_E_SHAPE);
    m.limit = (float)r4d_getf(a, "limit", 0.0);
    if (!(m.limit > 0.0f)) return R4D_NO(RAD_E_INVAL);
    int e = 0;
    m.inv_limit = std::frexp(m.limit, &e) == 0.5f ? 1.0f / m.limit : 0.0f;      /* exact for powers of two only */
    m.round = r4d_geti_or(a, "round", 1) != 0;
    m.yr = q->stride[0]; m.qsr = qs->stride[0];
    if (decode) {
        if (!matrix(x, RAD_BF16, m.M, m.K, 8)) return R4D_NO(RAD_E_SHAPE);
        m.ar = x->stride[0];
        rc = heph_launch_up((const uint16_t*)x->data, (const int32_t*)so->data, (const int32_t*)of->data, (uint8_t*)q->data, (float*)qs->data, m, r4d_geti_or(a, "chain", 0) != 0, s);
    } else {
        if (!matrix(q8, RAD_F8E4M3, m.M, m.K, 16) || !matrix(as, RAD_F32, m.M, m.K / 32, 16)) return R4D_NO(RAD_E_SHAPE);
        m.ar = q8->stride[0]; m.asr = as->stride[0];
        if (m.ar > 8192 || (uint64_t)m.M * (uint64_t)m.ar >= (1ULL << 32)) return R4D_NO(RAD_E_STRIDE);
        rc = heph_launch_prefill(true, (const uint8_t*)q8->data, (const float*)as->data, (const int32_t*)so->data, (const int32_t*)of->data, q->data, (float*)qs->data, m, s);
    }
    return rc == RAD_OK ? rc : R4D_NO(rc);
}
int launch_down(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < HEPH_DN_N) return R4D_NO(RAD_E_INVAL);
    HephMeta m{};
    int rc = geometry(a, HEPH_DN_SORTED, &m);
    if (rc == RAD_OK && !heph_down_k_ok(m.K)) rc = RAD_E_SHAPE;
    if (rc == RAD_OK) rc = weights(a, HEPH_DN_W0, false, &m);
    if (rc != RAD_OK) return R4D_NO(rc);
    const RadTensor *q = operand(a, HEPH_DN_A), *as = operand(a, HEPH_DN_AS), *so = operand(a, HEPH_DN_SORTED), *of = operand(a, HEPH_DN_OFFSET), *y = operand(a, HEPH_DN_Y);
    if (!vector_i32(so, m.T) || !vector_i32(of, m.experts + 1) || !matrix(q, RAD_F8E4M3, m.T, m.K, 16) || !matrix(as, RAD_F32, m.T, m.K / 32, 16) || !matrix(y, RAD_BF16, m.T, m.N, 16)) return R4D_NO(RAD_E_SHAPE);
    m.ar = q->stride[0]; m.asr = as->stride[0]; m.yr = y->stride[0];
    if (m.ar > 8192 || (m.M > HEPH_X_ROWS && (uint64_t)m.T * (uint64_t)m.ar >= (1ULL << 32))) return R4D_NO(RAD_E_STRIDE);
    rc = m.M <= HEPH_X_ROWS ? heph_launch_down((const uint8_t*)q->data, (const float*)as->data, (const int32_t*)so->data, (const int32_t*)of->data, (uint16_t*)y->data, m, r4d_geti_or(a, "chain", 0) != 0, s)
                            : heph_launch_prefill(false, (const uint8_t*)q->data, (const float*)as->data, (const int32_t*)so->data, (const int32_t*)of->data, y->data, nullptr, m, s);
    return rc == RAD_OK ? rc : R4D_NO(rc);
}

/* ---- operand shapes */
RadOpdDesc dense(uint32_t dt, int64_t d0, int64_t d1, int64_t d2 = 0) {
    RadOpdDesc d{};
    d.dtype = dt; d.fill = RAD_FILL_NORMAL; d.idx_const = -1;
    d.shape[d.rank++] = d0; d.shape[d.rank++] = d1;
    if (d2) d.shape[d.rank++] = d2;
    return d;
}
RadOpdDesc index_of(int64_t n, int64_t max) { RadOpdDesc d{}; d.dtype = RAD_I32; d.fill = RAD_FILL_INDEX; d.idx_max = max; d.idx_const = -1; d.shape[d.rank++] = n; return d; }
RadOpdDesc absent() { RadOpdDesc d{}; d.idx_const = -1; d.flags = RAD_OPD_F_ABSENT; return d; }
struct Geo { int64_t M, N, K, ne, T; int r4[HEPH_TABLES]; };
bool geo(const RadParam* p, int n, Geo* g) {
    g->M = rad_param_getdim(p, n, "M", 0); g->N = rad_param_getdim(p, n, "N", 0); g->K = rad_param_getdim(p, n, "K", 0); g->ne = rad_param_getdim(p, n, "n_expert", 0); g->T = g->M * rad_param_getdim(p, n, "top_k", 0);
    static const char* const kR4[HEPH_TABLES] = { "r4", "r4_1", "r4_2", "r4_3", "r4_4", "r4_5", "r4_6", "r4_7" };
    bool ok = g->T > 0 && g->N > 0 && g->N % 32 == 0 && g->K > 0 && g->K % 128 == 0 && g->ne >= HEPH_TABLES;
    for (int t = 0; t < HEPH_TABLES; ++t) { g->r4[t] = (int)rad_param_getdim(p, n, kR4[t], 0); ok = ok && heph_rate_ok(g->r4[t]); }
    return ok;
}
RadOpdDesc weight(const Geo& g, int i) {
    const int64_t n = heph_table_at((int)g.ne, i / 2 + 1) - heph_table_at((int)g.ne, i / 2);
    return i % 2 ? dense(RAD_U8, n, g.N, heph_exp_bytes(g.K)) : dense(RAD_U32, n, g.N, heph_row_words(g.K, g.r4[i / 2]));
}
int shape_up(const RadParam* p, int n, int i, RadOpdDesc* out) {
    Geo g;
    if (!out || !geo(p, n, &g)) return RAD_E_UNSUPPORTED;
    const bool x = g.M <= HEPH_X_ROWS;
    if (i >= HEPH_UP_W0 && i < HEPH_UP_Q) { *out = weight(g, i - HEPH_UP_W0); return RAD_OK; }
    switch (i) {
        case HEPH_UP_X: *out = x ? dense(RAD_BF16, g.M, g.K) : absent(); return RAD_OK;
        case HEPH_UP_A: *out = x ? absent() : dense(RAD_F8E4M3, g.M, g.K); return RAD_OK;
        case HEPH_UP_AS: *out = x ? absent() : dense(RAD_F32, g.M, g.K / 32); return RAD_OK;
        case HEPH_UP_SORTED: *out = index_of(g.T, g.T); return RAD_OK;
        case HEPH_UP_OFFSET: *out = index_of(g.ne + 1, g.T + 1); return RAD_OK;
        case HEPH_UP_Q: *out = dense(RAD_F8E4M3, g.T, g.N); return RAD_OK;
        case HEPH_UP_S: *out = dense(RAD_F32, g.T, g.N / 32); return RAD_OK;
    }
    return RAD_E_SHAPE;
}
int shape_down(const RadParam* p, int n, int i, RadOpdDesc* out) {
    Geo g;
    if (!out || !geo(p, n, &g)) return RAD_E_UNSUPPORTED;
    if (i >= HEPH_DN_W0 && i < HEPH_DN_Y) { *out = weight(g, i - HEPH_DN_W0); return RAD_OK; }
    switch (i) {
        case HEPH_DN_A: *out = dense(RAD_F8E4M3, g.T, g.K); return RAD_OK;
        case HEPH_DN_AS: *out = dense(RAD_F32, g.T, g.K / 32); return RAD_OK;
        case HEPH_DN_SORTED: *out = index_of(g.T, g.T); return RAD_OK;
        case HEPH_DN_OFFSET: *out = index_of(g.ne + 1, g.T + 1); return RAD_OK;
        case HEPH_DN_Y: *out = dense(RAD_BF16, g.T, g.N); return RAD_OK;
    }
    return RAD_E_SHAPE;
}

/* ---- stored weights: as the file has them, but for the exponents of a piece narrower than their segment or straddling 2048-column segments */
bool cut_exps(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel, const RadTensor* planes, int n_planes, int64_t* K, int64_t* col, int64_t* src_cols, int64_t* seg) {
    if (operand < HEPH_DN_W0 || operand >= HEPH_DN_Y || (operand - HEPH_DN_W0) % 2 == 0 || !enc || !sel || !planes || n_planes != 1 || std::strcmp(enc->plane[sel[0]].role, "exps")) return false;
    *K = rad_param_getdim(p, n_p, "K", 0); *col = rad_param_getdim(p, n_p, "col", 0);
    *seg = rad_param_getdim(p, n_p, "seg", HEPH_SEG);   /* source record's segment; default e2s2048 */
    if (*K <= 0 || !heph_down_k_ok(*K) || !heph_seg_ok(*seg) || planes[0].rank != 2 || planes[0].dtype != RAD_U8) return false;
    *src_cols = heph_exp_src_cols_seg(planes[0].shape[1], *seg);
    return *src_cols > *K && (*src_cols % *seg == 0 || heph_exp_bytes_seg(*src_cols, *seg) == planes[0].shape[1]) && (HEPH_SEG % *K == 0 || heph_dev_seg(*K) < HEPH_SEG);
}
int layout_down(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel, const RadTensor* planes, int n_planes, RadLayout* out) {
    int64_t K, col, src_cols, seg;
    if (!cut_exps(p, n_p, operand, enc, sel, planes, n_planes, &K, &col, &src_cols, &seg)) return RAD_E_UNSUPPORTED;      /* as it is */
    if (col < 0 || col % K || col + K > src_cols || !out) return RAD_E_SHAPE;
    const int64_t row_b = HEPH_SEG % K == 0 ? heph_exp_bytes(K) : heph_dev_exp_bytes(K);
    *out = RadLayout{};
    out->tag = HEPH_SEG % K == 0 ? "heph.exps.piece" : "heph.exps.subseg";
    out->dtype = RAD_U8; out->rank = 2; out->align = 256;
    out->shape[0] = planes[0].shape[0]; out->shape[1] = row_b; out->bytes = out->shape[0] * out->shape[1];
    return RAD_OK;
}
int relayout_down(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel, const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes) {
    int64_t K, col, src_cols, seg;
    if (!cut_exps(p, n_p, operand, enc, sel, planes, n_planes, &K, &col, &src_cols, &seg)) return RAD_E_UNSUPPORTED;
    if (col < 0 || col % K || col + K > src_cols) return RAD_E_SHAPE;
    const int64_t row_b = HEPH_SEG % K == 0 ? heph_exp_bytes(K) : heph_dev_exp_bytes(K);
    if (!dst || !planes[0].data || dst_bytes < planes[0].shape[0] * row_b) return RAD_E_INVAL;
    /* Device layout is always e2s2048 (or dev sub-seg); any source seg converts here. */
    const int rc = HEPH_SEG % K == 0
                       ? heph_exps_slice_seg(planes[0].shape[0], src_cols, seg, col, K, (const uint8_t*)planes[0].data, (uint8_t*)dst)
                       : heph_exps_subseg_slice_seg(planes[0].shape[0], src_cols, seg, col, K, (const uint8_t*)planes[0].data, (uint8_t*)dst);
    return rc ? RAD_E_SHAPE : RAD_OK;
}

/* ---- tables */
#define COMMON { "M", RAD_P_INT, RAD_REQUIRED }, { "N", RAD_P_INT, RAD_REQUIRED }, { "K", RAD_P_INT, RAD_REQUIRED }, { "n_expert", RAD_P_INT, RAD_REQUIRED }, { "top_k", RAD_P_INT, RAD_REQUIRED }, \
               { "ring", RAD_P_INT, RAD_REQUIRED }, { "r4", RAD_P_INT, RAD_REQUIRED }, { "r4_1", RAD_P_INT, RAD_REQUIRED }, { "r4_2", RAD_P_INT, RAD_REQUIRED }, { "r4_3", RAD_P_INT, RAD_REQUIRED }, \
               { "r4_4", RAD_P_INT, RAD_REQUIRED }, { "r4_5", RAD_P_INT, RAD_REQUIRED }, { "r4_6", RAD_P_INT, RAD_REQUIRED }, { "r4_7", RAD_P_INT, RAD_REQUIRED }
#define TABLE(t) { "labels" t, RAD_OPD_WTAB, 0 }, { "exps" t, RAD_OPD_WTAB, 0 }
#define WEIGHTS TABLE(""), TABLE(".1"), TABLE(".2"), TABLE(".3"), TABLE(".4"), TABLE(".5"), TABLE(".6"), TABLE(".7")
const RadParamSpec pUp[] = { COMMON, { "limit", RAD_P_F64, RAD_REQUIRED }, { "round", RAD_P_INT, RAD_OPTIONAL } };
const RadParamSpec pDown[] = { COMMON, { "col", RAD_P_INT, RAD_OPTIONAL }, { "seg", RAD_P_INT, RAD_OPTIONAL } };
const RadOperandSpec oUp[] = { { "x", RAD_OPD_IN, 1 }, { "a", RAD_OPD_IN, 1 }, { "a_scale", RAD_OPD_IN, 1 }, { "sorted", RAD_OPD_IN, 0 }, { "offset", RAD_OPD_IN, 0 }, WEIGHTS, { "q", RAD_OPD_OUT, 0 }, { "scale", RAD_OPD_OUT, 0 } };
const RadOperandSpec oDown[] = { { "a", RAD_OPD_IN, 0 }, { "a_scale", RAD_OPD_IN, 0 }, { "sorted", RAD_OPD_IN, 0 }, { "offset", RAD_OPD_IN, 0 }, WEIGHTS, { "y", RAD_OPD_OUT, 0 } };
#define ROW(a) (a), (int)(sizeof(a) / sizeof((a)[0]))
static_assert(sizeof oUp / sizeof *oUp == HEPH_UP_N && sizeof oDown / sizeof *oDown == HEPH_DN_N);
const RadOpSchema kSchemas[] = {
    { HEPH_OP_UP, ROW(pUp), ROW(oUp), "routed expert GEMM on trellis-coded MXFP4 weights (heph record), clamped relu^2 fused, E4M3 out under one scale a 32 columns; a rate a table" },
    { HEPH_OP_DOWN, ROW(pDown), ROW(oDown), "routed expert GEMM on trellis-coded MXFP4 weights (heph record), activations in sorted order, bf16 out; a rate a table" },
};
#define GEO(...) RAD_CGE("M", 1), RAD_CGE("N", 128), RAD_CDIV("N", 128), RAD_CGE("n_expert", HEPH_TABLES), RAD_CLE("n_expert", 512), RAD_CGE("top_k", 1), RAD_CLE("top_k", 32), RAD_CGE("r4", 8), RAD_CLE("r4", 16), __VA_ARGS__
const RadConstraint cUp[] = { GEO(RAD_CIN("K", HEPH_UP_KS)) };
const RadConstraint cDown[] = { GEO(RAD_CIN("K", HEPH_DOWN_K)) };
const RadKernelInfo kKernels[] = {
    { "heph_up_relu2_fp8", HEPH_OP_UP, "moe", "up to 64 rows: weights decoded in registers, chained; above: radiance's staged WMMA GEMM with the decode on the way into LDS, a launch a run of one rate",
      "K 768 or 1536, N % 128 == 0, rings of 4 rows; the rates of HEPH_UP_SETS", "MXFP4 as trellis labels, bf16 (to 64 rows) or E4M3 in, E4M3 out", RAD_DOMAIN_DEVICE, 50, ROW(cUp), nullptr, 0, nullptr, nullptr, nullptr, launch_up, nullptr, nullptr,
      nullptr, shape_up, nullptr, nullptr, 0 },
    { "heph_down", HEPH_OP_DOWN, "moe", "up to 64 rows: weights decoded in registers, chained; above: radiance's staged WMMA GEMM with the decode on the way into LDS, a launch a run of one rate",
      "K 896, 1024, 1792, 2048, 3584, 4096 or 7168, N % 128 == 0, rings of 2 rows; the rates of HEPH_DOWN_SETS", "MXFP4 as trellis labels, E4M3 in, bf16 out", RAD_DOMAIN_DEVICE, 50, ROW(cDown), nullptr, 0, nullptr, nullptr, nullptr, launch_down, nullptr, layout_down,
      relayout_down, shape_down, nullptr, nullptr, 0 },
};
#ifndef HEPH_BUILD_TARGET
#define HEPH_BUILD_TARGET "host"
#endif
const RadPluginInfo kInfo = { RAD_PLUGIN_KERNEL, "libr4d_heph", "0.1.0", "RDNA4 (gfx1201) routed expert GEMMs on trellis-coded MXFP4 weights (record heph.d1)", HEPH_BUILD_TARGET };
}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_open(void) { return RAD_OK; }
extern "C" int rad_kernel_schema_count(void) { return sizeof kSchemas / sizeof *kSchemas; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) { return i < 0 || i >= rad_kernel_schema_count() ? nullptr : &kSchemas[i]; }
extern "C" int rad_kernel_count(void) { return sizeof kKernels / sizeof *kKernels; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) { return i < 0 || i >= rad_kernel_count() ? nullptr : &kKernels[i]; }
extern "C" int rad_kernel_concurrent(int i) { return rad_kernel_at(i) != nullptr; }
extern "C" int rad_kernel_chain(int i) { return rad_kernel_at(i) ? 2 : 0; }
extern "C" int rad_kernel_collective(int) { return 0; }
