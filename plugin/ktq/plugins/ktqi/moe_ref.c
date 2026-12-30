/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Dylan Johnston
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * SPDX-FileCopyrightText: Copyright 2026 Nunze
 * Derived from Dyluhn/radiance-exl3, modified for KTQ. */
/* moe_ref.c -- the host reference of moe_ktq_gate_up / moe_ktq_down over ktqi experts (include/ktqi_moe_abi.h is the
 * contract, step for step). Written to be read: one row at a time, an expert's weight decoded once a launch by the
 * oracle (common/ktqi_decode.h -- the ONE host codebook hook: ktqi_decode_what_rows), f32 sums in ascending index
 * order, a product and a sum two roundings (build with -ffp-contract=off).
 *
 * After radiance-exl3's kernels/ktqref/ref.c (Dylan Johnston, Apache-2.0), with the ktqi record in place of the uK
 * codes plane. The tables are the container's planes: record u32 [N / 16, row words] (16-row groups, tiles in k order),
 * the scale vectors f16 by element count; a table is the engine's pointer table (stride[0] == 0) or the stacked form. */
#include "ktqi_moe.h"
#include "ktqi_ragged_abi.h"
#include "ktqi_decode.h"
#include "ktq_decode.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static float    h2f(uint16_t h) { return rad_f16_to_f32(h); }
static uint16_t f2h(float f)    { return rad_f32_to_f16(f); }
static uint16_t f2bf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

/* xr = f16(had(f16(x * s))) over cols values: the input side of every projection */
static void prologue(const float* x, const uint16_t* s, int64_t cols, float* xr) {
    for (int64_t k = 0; k < cols; ++k) xr[k] = h2f(f2h(x[k] * h2f(s[k])));
    ktq_had128(xr, cols);
    for (int64_t k = 0; k < cols; ++k) xr[k] = h2f(f2h(xr[k]));
}

static void gemv(const float* xr, const float* what, int64_t rows, int64_t cols, float* acc) {
    for (int64_t n = 0; n < rows; ++n) {
        const float* w = what + n * cols;
        float s = 0.0f;
        for (int64_t k = 0; k < cols; ++k) s = s + xr[k] * w[k];
        acc[n] = s;
    }
}

static float silu(float g) { return g * (1.0f / (1.0f + expf(-g))); }
/* Match libref's act_gelu_tanh (PyTorch gelu_tanh, Gemma gelu_pytorch_tanh) in the same operation order. */
static float gelu_tanh(float g) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

/* swiglu_clamped's clip (libref's ref_swiglu_clamped): the gate above only, the up side on both sides. A limit of
 * 0 clips nothing and hands both values back as they came. */
static float clip_gate(float g, float limit) { return limit > 0.0f ? fminf(g, limit) : g; }
static float clip_up(float u, float limit) { return limit > 0.0f ? fminf(fmaxf(u, -limit), limit) : u; }

static const void* entry(const RadTensor* t, int64_t j) {
    if (t->stride[0] == 0) return ((const void* const*)t->data)[j];
    return (const uint8_t*)t->data + j * t->stride[0] * rad_dtype_bits(t->dtype) / 8;
}

/* A table of plane p of an [N, K] weight at rate m / 16: `need` entries, each dense. */
static int check_table(const RadTensor* t, int p, int64_t N, int64_t K, int64_t y_cols, int m, int64_t need) {
    int64_t numel = 1, acc = 1;
    if (t->rank < 2 || t->shape[0] < need) return RAD_E_SHAPE;
    for (uint32_t r = 1; r < t->rank; ++r) numel *= t->shape[r];
    if (p == KTQI_MP_RECORD) {
        if (t->dtype != RAD_U32) return RAD_E_DTYPE;
        if (t->rank != 3 || t->shape[1] != N / 16 || t->shape[2] != ktqi_row_words(K, m)) return RAD_E_SHAPE;
    } else {
        if (t->dtype != RAD_F16) return RAD_E_DTYPE;
        if (numel != (p == KTQI_MP_SVH ? N : p == KTQI_MP_DN_SUH ? y_cols : K)) return RAD_E_SHAPE;
    }
    for (int r = (int)t->rank - 1; r >= 1; --r) {
        if (t->shape[r] != 1 && t->stride[r] != acc) return RAD_E_STRIDE;
        acc *= t->shape[r];
    }
    if (t->stride[0] != 0 && t->stride[0] < numel) return RAD_E_STRIDE;
    for (int64_t j = 0; j < need; ++j)
        if (!entry(t, j) || !rad_ptr_aligned(entry(t, j), p == KTQI_MP_RECORD ? 4 : 2)) return RAD_E_ALIGN;
    return RAD_OK;
}

int ktqi_moe_ref_launch(const RadArgs* a, int op) {
    KtqiMoeGeom g;
    const KtqiMoePos* at = ktqi_moe_positions(op);
    int rc = ktqi_moe_geom_parse(op, a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    if (a->n_t < at->n_opd) return RAD_E_INVAL;
    const RadTensor* x = rad_arg_in(a, at->x);
    const RadTensor* y = rad_arg_in(a, at->y);
    const RadTensor* ts = rad_arg_in(a, at->sorted);
    const RadTensor* to = rad_arg_in(a, at->offset);
    const RadTensor* tab[4][KTQI_MP_N];
    if (!x || !y || !ts || !to) return RAD_E_INVAL;
    const int gate_up = op == KTQI_MOE_GATE_UP || op == KTQI_MOE_GATE_UP4;
    const int is_up = op == KTQI_MOE_UP || op == KTQI_MOE_UP4;
    const int mod4 = op == KTQI_MOE_GATE_UP4 || op == KTQI_MOE_DOWN4 || op == KTQI_MOE_UP4;
    const int tok_in = gate_up || is_up;
    int n_odd = 0, n_want = 0;
    for (int c = 0; c < 4; ++c)
        for (int p = 0; p < KTQI_MP_N; ++p) {
            tab[c][p] = at->plane[c][p] >= 0 ? rad_arg_in(a, at->plane[c][p]) : 0;
            if (at->plane[c][p] < 0 || p == KTQI_MP_DN_SUH) continue;
            if (mod4) {
                if (!tab[c][p]) return RAD_E_INVAL;
            } else {
                if (c == 0 && !tab[c][p]) return RAD_E_INVAL;
                if (c == 1) { ++n_want; n_odd += tab[c][p] != 0; }
            }
        }
    if (!mod4 && n_odd != 0 && n_odd != n_want) return RAD_E_INVAL;   /* the odd tables: all or none */
    const int n_class = mod4 ? 4 : (n_odd ? 2 : 1);
    if (tok_in && g.h_rot)
        for (int c = 0; c < n_class; ++c)
            if (!tab[c][KTQI_MP_DN_SUH]) return RAD_E_INVAL;
    if (tok_in ? x->dtype != RAD_F16 && x->dtype != RAD_BF16 : x->dtype != RAD_F16) return RAD_E_DTYPE;
    if (y->dtype != (tok_in ? (uint32_t)RAD_F16 : (uint32_t)RAD_BF16)) return RAD_E_DTYPE;
    if (ts->dtype != RAD_I32 || to->dtype != RAD_I32) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(ts) || !rad_tensor_is_contiguous(to)) return RAD_E_STRIDE;
    if (x->rank < 2 || y->rank < 2) return RAD_E_SHAPE;
    if (x->stride[x->rank - 1] != 1 || y->stride[y->rank - 1] != 1) return RAD_E_STRIDE;
    const int64_t T = rad_tensor_rows(y), xrows = rad_tensor_rows(x);
    const int64_t xp = rad_tensor_row_pitch(x), yp = rad_tensor_row_pitch(y);
    if (rad_tensor_lastdim(y) != g.y_cols || rad_tensor_lastdim(x) < g.K) return RAD_E_SHAPE;
    if (rad_tensor_numel(ts) < T || rad_tensor_numel(to) < g.n_expert + 1) return RAD_E_SHAPE;
    if (!tok_in && xrows < T) return RAD_E_SHAPE;
    const int32_t* tok = (const int32_t*)ts->data;
    const int32_t* off = (const int32_t*)to->data;
    for (int c = 0; c < n_class; ++c) {
        const int64_t Nc = g.N_q[c], Kc = g.K_q[c], yc = gate_up ? Nc / 2 : Nc;
        for (int p = 0; p < KTQI_MP_N; ++p) {
            if (!tab[c][p] || (p == KTQI_MP_DN_SUH && !g.h_rot)) continue;
            if (ktqi_moe_class_entries(g.n_expert, n_class, c) == 0) continue;   /* a class of no experts: never read */
            rc = check_table(tab[c][p], p, Nc, Kc, yc, g.m, ktqi_moe_class_entries(g.n_expert, n_class, c));
            if (rc != RAD_OK) return rc;
        }
    }
    if (off[0] < 0 || off[g.n_expert] > T) return RAD_E_SHAPE;
    for (int64_t e = 0; e < g.n_expert; ++e)
        if (off[e + 1] < off[e]) return RAD_E_SHAPE;
    if (tok_in)
        for (int64_t i = off[0]; i < off[g.n_expert]; ++i)
            if (tok[i] >= 0 && tok[i] / g.top_k >= xrows) return RAD_E_SHAPE;

    const int64_t N_max = g.N, K_max = g.K, W_max = g.y_cols;
    float* what = (float*)malloc((size_t)N_max * K_max * 4);
    float* xf = (float*)malloc((size_t)K_max * 4);
    float* xr = (float*)malloc((size_t)K_max * 4);
    float* acc = (float*)malloc((size_t)N_max * 4);
    float* hv = (float*)malloc((size_t)W_max * 4);
    if (!what || !xf || !xr || !acc || !hv) { free(what); free(xf); free(xr); free(acc); free(hv); return RAD_E_NOMEM; }
    const size_t ob = 2;   /* f16 h, bf16 y: two bytes either way */
    /* rows no expert in this cohort owns (rows < off[0] belong to earlier cohorts) */
    for (int64_t i = off[0]; i < T; ++i)
        if (i >= off[g.n_expert] || tok[i] < 0) memset((uint16_t*)y->data + i * yp, 0, (size_t)W_max * ob);
    rc = RAD_OK;
    for (int64_t e = 0; e < g.n_expert && rc == RAD_OK; ++e) {
        if (off[e + 1] == off[e]) continue;
        const int c = (int)(e % n_class);
        const int64_t j = e / n_class;
        const int64_t N = g.N_q[c], K = g.K_q[c], W = gate_up ? N / 2 : N;
        KtqiView v;
        memset(&v, 0, sizeof v);
        v.rows = N;
        v.cols = K;
        v.m = g.m;
        v.cb = g.cb;
        v.record = (const uint32_t*)entry(tab[c][KTQI_MP_RECORD], j);
        v.suh = (const uint16_t*)entry(tab[c][KTQI_MP_SUH], j);
        v.svh = (const uint16_t*)entry(tab[c][KTQI_MP_SVH], j);
        const uint16_t* suh1 = gate_up ? (const uint16_t*)entry(tab[c][KTQI_MP_SUH1], j) : 0;
        const uint16_t* dn = tok_in && g.h_rot ? (const uint16_t*)entry(tab[c][KTQI_MP_DN_SUH], j) : 0;
        if (ktqi_decode_what_rows(&v, 0, N, what) != 0) { rc = RAD_E_INVAL; break; }   /* the codebook hook */
        for (int64_t i = off[e]; i < off[e + 1]; ++i) {
            if (tok[i] < 0) continue;   /* zeroed above */
            const uint16_t* xrow = (const uint16_t*)x->data + (tok_in ? tok[i] / g.top_k : i) * xp;
            for (int64_t k = 0; k < K; ++k) xf[k] = x->dtype == RAD_BF16 ? rad_bf16_to_f32(xrow[k]) : h2f(xrow[k]);
            if (gate_up) {
                for (int p = 0; p < 2; ++p) {
                    prologue(xf, p ? suh1 : v.suh, K, xr);
                    gemv(xr, what + (size_t)p * W * K, W, K, acc + p * W);
                    ktq_had128(acc + p * W, W);
                    for (int64_t n = 0; n < W; ++n) acc[p * W + n] = acc[p * W + n] * h2f(v.svh[p * W + n]);
                }
                for (int64_t n = 0; n < W; ++n) {
                    const float gc = clip_gate(acc[n], g.limit), uc = clip_up(acc[W + n], g.limit);
                    hv[n] = h2f(f2h((g.glu ? gelu_tanh(gc) : silu(gc)) * uc));
                }
                uint16_t* out = (uint16_t*)y->data + i * yp;
                if (dn) {
                    float* t2 = acc;   /* acc is free now */
                    prologue(hv, dn, W, t2);
                    for (int64_t n = 0; n < W; ++n) out[n] = f2h(t2[n]);
                } else {
                    for (int64_t n = 0; n < W; ++n) out[n] = f2h(hv[n]);
                }
            } else if (is_up) {
                prologue(xf, v.suh, K, xr);
                gemv(xr, what, N, K, acc);
                ktq_had128(acc, N);
                for (int64_t n = 0; n < W; ++n) {
                    const float v0 = acc[n] * h2f(v.svh[n]);
                    float rv = v0 > 0.0f ? v0 : 0.0f;
                    if (g.limit > 0.0f) {
                        const float tv = g.limit * tanhf(rv / g.limit);
                        rv = rad_bf16_to_f32(f2bf(tv));
                    }
                    hv[n] = h2f(f2h(rv * rv));
                }
                uint16_t* out = (uint16_t*)y->data + i * yp;
                if (dn) {
                    float* t2 = acc;   /* acc is free now */
                    prologue(hv, dn, W, t2);
                    for (int64_t n = 0; n < W; ++n) out[n] = f2h(t2[n]);
                } else {
                    for (int64_t n = 0; n < W; ++n) out[n] = f2h(hv[n]);
                }
            } else {
                if (g.h_rot) memcpy(xr, xf, (size_t)K * 4);
                else prologue(xf, v.suh, K, xr);
                gemv(xr, what, N, K, acc);
                ktq_had128(acc, N);
                uint16_t* out = (uint16_t*)y->data + i * yp;
                for (int64_t n = 0; n < N; ++n) out[n] = f2bf(acc[n] * h2f(v.svh[n]));
            }
        }
    }
    free(what); free(xf); free(xr); free(acc); free(hv);
    return rc;
}

int ktqi_moe_ref_gate_up(const RadArgs* a, RadStream s) { (void)s; return ktqi_moe_ref_launch(a, KTQI_MOE_GATE_UP); }
int ktqi_moe_ref_down(const RadArgs* a, RadStream s) { (void)s; return ktqi_moe_ref_launch(a, KTQI_MOE_DOWN); }
int ktqi_moe_ref_up(const RadArgs* a, RadStream s) { (void)s; return ktqi_moe_ref_launch(a, KTQI_MOE_UP); }
int ktqi_moe_ref_gate_up4(const RadArgs* a, RadStream s) { (void)s; return ktqi_moe_ref_launch(a, KTQI_MOE_GATE_UP4); }
int ktqi_moe_ref_down4(const RadArgs* a, RadStream s) { (void)s; return ktqi_moe_ref_launch(a, KTQI_MOE_DOWN4); }
int ktqi_moe_ref_up4(const RadArgs* a, RadStream s) { (void)s; return ktqi_moe_ref_launch(a, KTQI_MOE_UP4); }

static void rk_tiles_to_rows(const uint32_t* tiles, int64_t rows, int64_t cols, int m, uint32_t* out) {
    const int64_t nt = rows / 16, kt = cols / 16, tw = m / 2;
    for (int64_t t = 0; t < nt; ++t)
        for (int64_t k = 0; k < kt; ++k)
            memcpy(out + (t * kt + k) * tw, tiles + (k * nt + t) * tw, (size_t)tw * 4);
}

static int check_rk_blob_host(const RadTensor* t, int is_up, int64_t fixed_dim, int expect_m, int expect_cb,
                              int64_t need_exp, const uint8_t** base_out) {
    if (!t || !t->data) return RAD_E_INVAL;
    if (t->dtype != RAD_U32 && t->dtype != RAD_U8) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(t)) return RAD_E_STRIDE;
    if (!rad_ptr_aligned(t->data, KTQI_RK_ALIGN)) return RAD_E_ALIGN;
    const int64_t eb = (t->dtype == RAD_U32) ? 4 : 1;
    const int64_t nbytes = rad_tensor_numel(t) * eb;
    if (nbytes < (int64_t)sizeof(KtqiRkHeader)) return RAD_E_SHAPE;
    const uint8_t* base = (const uint8_t*)t->data;
    const KtqiRkHeader* h = (const KtqiRkHeader*)base;
    if (h->magic != KTQI_RK_MAGIC || h->version != KTQI_RK_VERSION) return RAD_E_DTYPE;
    if ((int)h->is_up != is_up) return RAD_E_SHAPE;
    if ((int64_t)h->fixed_dim != fixed_dim) return RAD_E_SHAPE;
    if (expect_m > 0 && (int)h->m != expect_m) return RAD_E_DTYPE;
    if (expect_cb >= 0 && (int)h->cb != expect_cb) return RAD_E_DTYPE;
    if ((int64_t)h->n_exp < need_exp) return RAD_E_SHAPE;
    if (h->total_bytes > (uint64_t)nbytes) return RAD_E_SHAPE;
    if (h->meta_off + (uint64_t)h->n_exp * sizeof(KtqiRkExp) > (uint64_t)nbytes) return RAD_E_SHAPE;
    *base_out = base;
    return RAD_OK;
}

static int ktqi_moe_ref_rk_launch(const RadArgs* a, int op) {
    KtqiMoeGeom g;
    const KtqiMoePos* at = ktqi_moe_positions(op);
    int rc = ktqi_moe_geom_parse(op, a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    if (a->n_t < at->n_opd) return RAD_E_INVAL;
    const int is_up = (op == KTQI_MOE_UP_RK);
    const int is_dn = (op == KTQI_MOE_DN_RK);
    const RadTensor* x = rad_arg_in(a, at->x);
    const RadTensor* y = rad_arg_in(a, at->y);
    const RadTensor* ts = rad_arg_in(a, at->sorted);
    const RadTensor* to = rad_arg_in(a, at->offset);
    if (!x || !y || !ts || !to) return RAD_E_INVAL;
    if (is_up ? (x->dtype != RAD_F16 && x->dtype != RAD_BF16) : (x->dtype != RAD_F16)) return RAD_E_DTYPE;
    if (y->dtype != (is_up ? (uint32_t)RAD_F16 : (uint32_t)RAD_BF16)) return RAD_E_DTYPE;
    if (ts->dtype != RAD_I32 || to->dtype != RAD_I32) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(ts) || !rad_tensor_is_contiguous(to)) return RAD_E_STRIDE;
    if (x->rank < 2 || y->rank < 2) return RAD_E_SHAPE;
    if (x->stride[x->rank - 1] != 1 || y->stride[y->rank - 1] != 1) return RAD_E_STRIDE;
    const int64_t T = rad_tensor_rows(y), xrows = rad_tensor_rows(x);
    const int64_t xp = rad_tensor_row_pitch(x), yp = rad_tensor_row_pitch(y);
    if (is_up ? (rad_tensor_lastdim(y) < g.y_cols) : (rad_tensor_lastdim(y) != g.y_cols)) return RAD_E_SHAPE;
    if (rad_tensor_lastdim(x) < g.K) return RAD_E_SHAPE;
    if (rad_tensor_numel(ts) < T || rad_tensor_numel(to) < g.n_expert + 1) return RAD_E_SHAPE;
    if (is_dn && xrows < T) return RAD_E_SHAPE;

    const int64_t fixed_dim = is_up ? g.K : g.N;
    const int64_t max_W = is_up ? g.N : g.K;
    const uint8_t* up_b[8] = { 0 };
    const uint8_t* dn_b[8] = { 0 };
    for (int ci = 0; ci < g.n_chunks; ++ci) {
        const int64_t e0 = (int64_t)ci * g.chunk_exp;
        const int64_t ne_c = (g.n_expert - e0 < g.chunk_exp) ? (g.n_expert - e0) : g.chunk_exp;
        if (is_up) {
            rc = check_rk_blob_host(rad_arg_in(a, KTQI_UPRK_UP(ci)), 1, fixed_dim, g.m, g.cb, ne_c, &up_b[ci]);
            if (rc != RAD_OK) return rc;
            if (g.h_rot) {
                rc = check_rk_blob_host(rad_arg_in(a, KTQI_UPRK_DN(ci)), 0, fixed_dim, 0, -1, ne_c, &dn_b[ci]);
                if (rc != RAD_OK) return rc;
            }
        } else {
            rc = check_rk_blob_host(rad_arg_in(a, KTQI_DNRK_DN0 + ci), 0, fixed_dim, g.m, g.cb, ne_c, &dn_b[ci]);
            if (rc != RAD_OK) return rc;
        }
    }

    const int32_t* tok = (const int32_t*)ts->data;
    const int32_t* off = (const int32_t*)to->data;
    if (off[0] < 0 || off[g.n_expert] > T) return RAD_E_SHAPE;
    for (int64_t e = 0; e < g.n_expert; ++e)
        if (off[e + 1] < off[e]) return RAD_E_SHAPE;
    if (is_up)
        for (int64_t i = off[0]; i < off[g.n_expert]; ++i)
            if (tok[i] >= 0 && tok[i] / g.top_k >= xrows) return RAD_E_SHAPE;

    const int64_t N_max = g.N, K_max = g.K, W_max = g.y_cols;
    float* what = (float*)malloc((size_t)N_max * (size_t)K_max * 4);
    uint32_t* rec_row = (uint32_t*)malloc((size_t)ktqi_rk_rec_bytes(max_W, fixed_dim, g.m));
    float* xf = (float*)malloc((size_t)K_max * 4);
    float* xr = (float*)malloc((size_t)K_max * 4);
    float* acc = (float*)malloc((size_t)N_max * 4);
    float* hv = (float*)malloc((size_t)W_max * 4);
    if (!what || !rec_row || !xf || !xr || !acc || !hv) {
        free(what); free(rec_row); free(xf); free(xr); free(acc); free(hv);
        return RAD_E_NOMEM;
    }
    for (int64_t i = off[0]; i < T; ++i)
        if (i >= off[g.n_expert] || tok[i] < 0) memset((uint16_t*)y->data + i * yp, 0, (size_t)W_max * 2);

    rc = RAD_OK;
    for (int64_t e = 0; e < g.n_expert && rc == RAD_OK; ++e) {
        if (off[e + 1] == off[e]) continue;
        const int ci = (int)(e / g.chunk_exp);
        const int el = (int)(e - (int64_t)ci * g.chunk_exp);
        const uint8_t* base = is_up ? up_b[ci] : dn_b[ci];
        const KtqiRkHeader* hdr = (const KtqiRkHeader*)base;
        const KtqiRkExp* ex = (const KtqiRkExp*)(base + hdr->meta_off) + el;
        const int64_t W_e = (int64_t)ex->W;
        if (W_e < 128 || W_e > max_W || (W_e % 128) != 0) { rc = RAD_E_SHAPE; break; }
        const int64_t N = is_up ? W_e : fixed_dim;
        const int64_t K = is_up ? fixed_dim : W_e;
        const uint32_t* rec_k = (const uint32_t*)(base + hdr->rec_off + ex->rec_byte_off);
        rk_tiles_to_rows(rec_k, N, K, g.m, rec_row);

        KtqiView v;
        memset(&v, 0, sizeof v);
        v.rows = N;
        v.cols = K;
        v.m = g.m;
        v.cb = g.cb;
        v.record = rec_row;
        if (is_up) {
            v.suh = (const uint16_t*)(base + hdr->suh_off + (uint64_t)el * (uint64_t)fixed_dim * 2u);
            v.svh = (const uint16_t*)(base + hdr->svh_off + (uint64_t)ex->w_elem_off * 2u);
        } else {
            v.suh = (const uint16_t*)(base + hdr->suh_off + (uint64_t)ex->w_elem_off * 2u);
            v.svh = (const uint16_t*)(base + hdr->svh_off + (uint64_t)el * (uint64_t)fixed_dim * 2u);
        }
        const uint16_t* dn = NULL;
        if (is_up && g.h_rot) {
            const KtqiRkHeader* dhdr = (const KtqiRkHeader*)dn_b[ci];
            const KtqiRkExp* dex = (const KtqiRkExp*)(dn_b[ci] + dhdr->meta_off) + el;
            if ((int64_t)dex->W != W_e) { rc = RAD_E_SHAPE; break; }
            dn = (const uint16_t*)(dn_b[ci] + dhdr->suh_off + (uint64_t)dex->w_elem_off * 2u);
        }
        if (ktqi_decode_what_rows(&v, 0, N, what) != 0) { rc = RAD_E_INVAL; break; }

        for (int64_t i = off[e]; i < off[e + 1]; ++i) {
            if (tok[i] < 0) continue;
            const uint16_t* xrow = (const uint16_t*)x->data + (is_up ? tok[i] / g.top_k : i) * xp;
            for (int64_t k = 0; k < K; ++k) xf[k] = x->dtype == RAD_BF16 ? rad_bf16_to_f32(xrow[k]) : h2f(xrow[k]);
            if (is_up) {
                prologue(xf, v.suh, K, xr);
                gemv(xr, what, N, K, acc);
                ktq_had128(acc, N);
                for (int64_t n = 0; n < N; ++n) {
                    const float v0 = acc[n] * h2f(v.svh[n]);
                    float rv = v0 > 0.0f ? v0 : 0.0f;
                    if (g.limit > 0.0f) {
                        const float tv = g.limit * tanhf(rv / g.limit);
                        rv = rad_bf16_to_f32(f2bf(tv));
                    }
                    hv[n] = h2f(f2h(rv * rv));
                }
                uint16_t* out = (uint16_t*)y->data + i * yp;
                if (dn) {
                    float* t2 = acc;
                    prologue(hv, dn, N, t2);
                    for (int64_t n = 0; n < N; ++n) out[n] = f2h(t2[n]);
                } else {
                    for (int64_t n = 0; n < N; ++n) out[n] = f2h(hv[n]);
                }
                if (N < W_max) memset(out + N, 0, (size_t)(W_max - N) * 2);
            } else {
                if (g.h_rot) memcpy(xr, xf, (size_t)K * 4);
                else prologue(xf, v.suh, K, xr);
                gemv(xr, what, N, K, acc);
                ktq_had128(acc, N);
                uint16_t* out = (uint16_t*)y->data + i * yp;
                for (int64_t n = 0; n < N; ++n) out[n] = f2bf(acc[n] * h2f(v.svh[n]));
            }
        }
    }
    free(what); free(rec_row); free(xf); free(xr); free(acc); free(hv);
    return rc;
}

int ktqi_moe_ref_up_rk(const RadArgs* a, RadStream s) { (void)s; return ktqi_moe_ref_rk_launch(a, KTQI_MOE_UP_RK); }
int ktqi_moe_ref_dn_rk(const RadArgs* a, RadStream s) { (void)s; return ktqi_moe_ref_rk_launch(a, KTQI_MOE_DN_RK); }

/* Finalize per-token routed accumulation with optional shared expert and HyperConn write,
 * matching ktqi_moe_acc_finalize_row (ktqi_moe.hip.h) rounding step for step. */
static void moe_ref_finalize_gather(int64_t M, int64_t N, int hc, int sig,
                                    const float* acc_tok, const RadTensor* sh,
                                    const RadTensor* sg, const RadTensor* inj,
                                    const RadTensor* y, const RadTensor* hc_h) {
    const int64_t shp = sh ? rad_tensor_row_pitch(sh) : 0;
    const int64_t sgp = sg ? (sg->rank >= 2 ? rad_tensor_row_pitch(sg) : 1) : 0;
    const int64_t injp = inj ? rad_tensor_row_pitch(inj) : 0;
    const int64_t yp = y ? rad_tensor_row_pitch(y) : 0;
    const int64_t hcp = hc_h ? rad_tensor_row_pitch(hc_h) : 0;
    const uint16_t* sh_p = sh ? (const uint16_t*)sh->data : NULL;
    const uint16_t* sg_p = sg ? (const uint16_t*)sg->data : NULL;
    const uint16_t* inj_p = inj ? (const uint16_t*)inj->data : NULL;
    uint16_t* y_p = y ? (uint16_t*)y->data : NULL;
    uint16_t* hc_p = hc_h ? (uint16_t*)hc_h->data : NULL;

    for (int64_t tok = 0; tok < M; ++tok) {
        float gate = 0.0f;
        if (sh_p) {
            if (sg_p) {
                const float g0 = rad_bf16_to_f32(sg_p[tok * sgp]);
                gate = sig ? (1.0f / (1.0f + expf(-g0))) : g0;
            } else {
                gate = 1.0f;
            }
        }
        for (int64_t col = 0; col < N; ++col) {
            const uint16_t g_bf = f2bf(acc_tok[tok * N + col]);
            uint16_t yb = g_bf;
            if (sh_p) {
                const uint16_t p_bf = f2bf(rad_bf16_to_f32(sh_p[tok * shp + col]) * gate);
                yb = f2bf(rad_bf16_to_f32(p_bf) + rad_bf16_to_f32(g_bf));
            }
            if (y_p) y_p[tok * yp + col] = yb;
            if (hc > 0 && inj_p && hc_p) {
                const float yf = rad_bf16_to_f32(yb);
                for (int s = 0; s < hc; ++s) {
                    const float pi = rad_bf16_to_f32(inj_p[tok * injp + s]);
                    const size_t idx = (size_t)(tok * hcp + (int64_t)s * N + col);
                    hc_p[idx] = f2bf(rad_bf16_to_f32(hc_p[idx]) + pi * yf);
                }
            }
        }
    }
}

static int check_gather_opt_tensors(const RadTensor* ew, const RadTensor* sh, const RadTensor* sg,
                                    const RadTensor* inj, const RadTensor* y, const RadTensor* hc_h,
                                    int64_t M, int64_t N, int64_t top_k, int hc) {
    if (!ew) return RAD_E_INVAL;
    if (ew->dtype != RAD_F32 && ew->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (ew->rank < 2 || ew->stride[ew->rank - 1] != 1) return RAD_E_STRIDE;
    if (rad_tensor_rows(ew) < M || rad_tensor_lastdim(ew) < top_k) return RAD_E_SHAPE;
    if (y) {
        if (y->dtype != RAD_BF16) return RAD_E_DTYPE;
        if (y->rank < 2 || y->stride[y->rank - 1] != 1) return RAD_E_STRIDE;
        if (rad_tensor_rows(y) < M || rad_tensor_lastdim(y) != N) return RAD_E_SHAPE;
    }
    if (sh) {
        if (sh->dtype != RAD_BF16) return RAD_E_DTYPE;
        if (sh->rank < 2 || sh->stride[sh->rank - 1] != 1) return RAD_E_STRIDE;
        if (rad_tensor_rows(sh) < M || rad_tensor_lastdim(sh) != N) return RAD_E_SHAPE;
    }
    if (sg) {
        if (sg->dtype != RAD_BF16) return RAD_E_DTYPE;
        if (sg->rank < 1 || sg->stride[sg->rank - 1] != 1) return RAD_E_STRIDE;
        const int64_t sg_rows = sg->rank >= 2 ? rad_tensor_rows(sg) : sg->shape[0];
        if (sg_rows < M) return RAD_E_SHAPE;
    }
    if (hc > 0) {
        if (!inj || !hc_h) return RAD_E_INVAL;
        if (inj->dtype != RAD_BF16 || hc_h->dtype != RAD_BF16) return RAD_E_DTYPE;
        if (inj->rank < 2 || inj->stride[inj->rank - 1] != 1 ||
            hc_h->rank < 2 || hc_h->stride[hc_h->rank - 1] != 1)
            return RAD_E_STRIDE;
        if (rad_tensor_rows(inj) < M || rad_tensor_lastdim(inj) < hc ||
            rad_tensor_rows(hc_h) < M || rad_tensor_lastdim(hc_h) != (int64_t)hc * N)
            return RAD_E_SHAPE;
    }
    return RAD_OK;
}

int ktqi_moe_ref_dng(const RadArgs* a, RadStream s) {
    (void)s;
    KtqiMoeGeom g;
    const KtqiMoePos* at = ktqi_moe_positions(KTQI_MOE_DOWN_GATHER);
    int rc = ktqi_moe_geom_parse(KTQI_MOE_DOWN_GATHER, a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    const int64_t hc64 = rad_param_geti(a->p, a->n_p, "hc", 0);
    if (hc64 < 0 || hc64 > 8) return RAD_E_INVAL;
    const int hc = (int)hc64;
    const char* act_s = rad_param_gets(a->p, a->n_p, "act", "none");
    int sig = 0;
    if (strcmp(act_s, "sigmoid") == 0) sig = 1;
    else if (strcmp(act_s, "none") != 0) return RAD_E_DTYPE;

    if (a->n_t < KTQI_DNG_EW + 1) return RAD_E_INVAL;
    const RadTensor* x   = rad_arg_in(a, KTQI_DNG_H);
    const RadTensor* ts  = rad_arg_in(a, KTQI_DNG_SORTED);
    const RadTensor* to  = rad_arg_in(a, KTQI_DNG_OFFSET);
    const RadTensor* ew  = rad_arg_in(a, KTQI_DNG_EW);
    const RadTensor* y   = a->n_t > KTQI_DNG_Y ? rad_arg_in(a, KTQI_DNG_Y) : NULL;
    const RadTensor* sh  = a->n_t > KTQI_DNG_SH ? rad_arg_in(a, KTQI_DNG_SH) : NULL;
    const RadTensor* sg  = a->n_t > KTQI_DNG_SG ? rad_arg_in(a, KTQI_DNG_SG) : NULL;
    const RadTensor* inj = a->n_t > KTQI_DNG_INJ ? rad_arg_in(a, KTQI_DNG_INJ) : NULL;
    const RadTensor* hch = a->n_t > KTQI_DNG_HC_H ? rad_arg_in(a, KTQI_DNG_HC_H) : NULL;
    if (!x || !ts || !to || !ew) return RAD_E_INVAL;
    if (!y && !(hc > 0 && inj && hch)) return RAD_E_INVAL;
    if ((sh != NULL) != (sg != NULL)) return RAD_E_INVAL;
    if (hc == 0 && (inj || hch)) return RAD_E_INVAL;

    const RadTensor* tab[2][KTQI_MP_N];
    int n_odd = 0, n_want = 0;
    for (int c = 0; c < 2; ++c) {
        for (int p = 0; p < KTQI_MP_N; ++p) {
            tab[c][p] = (at->plane[c][p] >= 0 && at->plane[c][p] < a->n_t)
                            ? rad_arg_in(a, at->plane[c][p])
                            : NULL;
            if (at->plane[c][p] < 0 || p == KTQI_MP_DN_SUH) continue;
            if (c == 0 && !tab[c][p]) return RAD_E_INVAL;
            if (c == 1) { ++n_want; n_odd += tab[c][p] != NULL; }
        }
    }
    if (n_odd != 0 && n_odd != n_want) return RAD_E_INVAL;
    const int n_class = n_odd ? 2 : 1;

    if (x->dtype != RAD_F16 || ts->dtype != RAD_I32 || to->dtype != RAD_I32) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(ts) || !rad_tensor_is_contiguous(to)) return RAD_E_STRIDE;
    if (x->rank < 2 || x->stride[x->rank - 1] != 1) return RAD_E_STRIDE;
    const int64_t M = rad_tensor_rows(ew);
    const int64_t T = M * g.top_k;
    const int64_t xrows = rad_tensor_rows(x);
    const int64_t xp = rad_tensor_row_pitch(x);
    const int64_t ewp = rad_tensor_row_pitch(ew);
    if (M < 1 || T < 1 || xrows < T || rad_tensor_lastdim(x) < g.K) return RAD_E_SHAPE;
    if (rad_tensor_numel(ts) < T || rad_tensor_numel(to) < g.n_expert + 1) return RAD_E_SHAPE;
    rc = check_gather_opt_tensors(ew, sh, sg, inj, y, hch, M, g.y_cols, g.top_k, hc);
    if (rc != RAD_OK) return rc;

    for (int c = 0; c < n_class; ++c) {
        const int64_t Nc = g.N_q[c], Kc = g.K_q[c];
        const int64_t need = ktqi_moe_class_entries(g.n_expert, n_class, c);
        for (int p = 0; p < KTQI_MP_N; ++p) {
            if (!tab[c][p] || p == KTQI_MP_DN_SUH || need == 0) continue;
            rc = check_table(tab[c][p], p, Nc, Kc, Nc, g.m, need);
            if (rc != RAD_OK) return rc;
        }
    }

    const int32_t* tok = (const int32_t*)ts->data;
    const int32_t* off = (const int32_t*)to->data;
    if (off[0] < 0 || off[g.n_expert] > T) return RAD_E_SHAPE;
    for (int64_t e = 0; e < g.n_expert; ++e)
        if (off[e + 1] < off[e]) return RAD_E_SHAPE;

    float* what = (float*)malloc((size_t)g.N * (size_t)g.K * 4);
    float* xf = (float*)malloc((size_t)g.K * 4);
    float* xr = (float*)malloc((size_t)g.K * 4);
    float* acc = (float*)malloc((size_t)g.N * 4);
    float* acc_tok = (float*)calloc((size_t)(M * g.y_cols), 4);
    if (!what || !xf || !xr || !acc || !acc_tok) {
        free(what); free(xf); free(xr); free(acc); free(acc_tok);
        return RAD_E_NOMEM;
    }

    rc = RAD_OK;
    for (int64_t e = 0; e < g.n_expert && rc == RAD_OK; ++e) {
        if (off[e + 1] == off[e]) continue;
        const int c = (int)(e % n_class);
        const int64_t j = e / n_class;
        const int64_t N = g.N_q[c], K = g.K_q[c];
        KtqiView v;
        memset(&v, 0, sizeof v);
        v.rows = N; v.cols = K; v.m = g.m; v.cb = g.cb;
        v.record = (const uint32_t*)entry(tab[c][KTQI_MP_RECORD], j);
        v.suh = (const uint16_t*)entry(tab[c][KTQI_MP_SUH], j);
        v.svh = (const uint16_t*)entry(tab[c][KTQI_MP_SVH], j);
        if (ktqi_decode_what_rows(&v, 0, N, what) != 0) { rc = RAD_E_INVAL; break; }
        for (int64_t i = off[e]; i < off[e + 1]; ++i) {
            if (tok[i] < 0) continue;
            const int64_t t_idx = tok[i] / g.top_k;
            const int64_t k_idx = tok[i] - t_idx * g.top_k;
            if (t_idx < 0 || t_idx >= M) { rc = RAD_E_SHAPE; break; }
            const float ew_v = ew->dtype == RAD_F32
                ? ((const float*)ew->data)[t_idx * ewp + k_idx]
                : rad_bf16_to_f32(((const uint16_t*)ew->data)[t_idx * ewp + k_idx]);
            const uint16_t* xrow = (const uint16_t*)x->data + i * xp;
            for (int64_t k = 0; k < K; ++k) xf[k] = h2f(xrow[k]);
            if (g.h_rot) memcpy(xr, xf, (size_t)K * 4);
            else prologue(xf, v.suh, K, xr);
            gemv(xr, what, N, K, acc);
            ktq_had128(acc, N);
            for (int64_t n = 0; n < N; ++n)
                acc_tok[t_idx * g.y_cols + n] += ew_v * (acc[n] * h2f(v.svh[n]));
        }
    }
    if (rc == RAD_OK) moe_ref_finalize_gather(M, g.y_cols, hc, sig, acc_tok, sh, sg, inj, y, hch);
    free(what); free(xf); free(xr); free(acc); free(acc_tok);
    return rc;
}

static int dnrkg_geom_parse_ref(const RadParam* p, int n_p, KtqiMoeGeom* g) {
    static const char* const req[] = { "n_expert", "chunk_exp", "top_k", "K", "N", "m", "h_rot", "M" };
    memset(g, 0, sizeof *g);
    for (int i = 0; i < (int)(sizeof req / sizeof req[0]); ++i)
        if (!rad_param_find(p, n_p, req[i])) return RAD_E_SCHEMA;
    g->op = KTQI_MOE_DN_RKG;
    const RadParam* pcb = rad_param_find(p, n_p, "codebook");
    if (pcb && (pcb->kind != RAD_P_STR || !pcb->sval || strcmp(pcb->sval, "mad") != 0))
        return RAD_E_DTYPE;
    const int64_t mv = rad_param_geti(p, n_p, "m", 0);
    if (mv < 2 || mv > 128 || (mv % 2) != 0) return RAD_E_DTYPE;
    g->m = (int)mv;
    g->cb = KTQI_CB_MAD;
    g->h_rot = (int)rad_param_geti(p, n_p, "h_rot", -1);
    if (g->h_rot != 0 && g->h_rot != 1) return RAD_E_INVAL;
    g->hc = (int)rad_param_geti(p, n_p, "hc_n", 0);
    if (g->hc < 0 || g->hc > 8) return RAD_E_INVAL;
    g->sig = (int)rad_param_geti(p, n_p, "gated", 0);
    if (g->sig != 0 && g->sig != 1) return RAD_E_INVAL;
    g->n_expert = rad_param_geti(p, n_p, "n_expert", 0);
    g->top_k = rad_param_geti(p, n_p, "top_k", 0);
    g->chunk_exp = rad_param_geti(p, n_p, "chunk_exp", 0);
    g->N = rad_param_geti(p, n_p, "N", 0);
    g->K = rad_param_geti(p, n_p, "K", 0);
    g->y_cols = g->N;
    if (g->K < 128 || g->K % 128 || g->N < 128 || g->N % 128) return RAD_E_SHAPE;
    if (g->chunk_exp < 1 || g->n_expert < 1 || g->top_k < 1) return RAD_E_SHAPE;
    const int64_t nc_min = (g->n_expert + g->chunk_exp - 1) / g->chunk_exp;
    const int64_t nc = rad_param_find(p, n_p, "n_chunks")
        ? rad_param_geti(p, n_p, "n_chunks", 0)
        : nc_min;
    if (nc < nc_min || nc < 1 || nc > 8) return RAD_E_SHAPE;
    g->n_chunks = (int)nc;
    g->n_class = -2;
    g->var_width = 1;
    for (int c = 0; c < 4; ++c) { g->N_q[c] = g->N; g->K_q[c] = g->K; }
    if (g->N > 0x7FFFFFFF || g->K > 0x7FFFFFFF || g->n_expert > 0x7FFFFFFF ||
        g->top_k > 0x7FFFFFFF || g->y_cols > 0x7FFFFFFF)
        return RAD_E_SHAPE;
    g->M = rad_param_getdim(p, n_p, "M", 0);
    if (g->M < 1) return RAD_E_SHAPE;
    return RAD_OK;
}

int ktqi_moe_ref_dnrkg(const RadArgs* a, RadStream s) {
    (void)s;
    KtqiMoeGeom g;
    int rc = dnrkg_geom_parse_ref(a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    if (a->n_t < KTQI_DNRKG_DN0 + 1) return RAD_E_INVAL;
    const RadTensor* x   = rad_arg_in(a, KTQI_DNRKG_X);
    const RadTensor* ts  = rad_arg_in(a, KTQI_DNRKG_SORTED);
    const RadTensor* to  = rad_arg_in(a, KTQI_DNRKG_OFF);
    const RadTensor* ew  = rad_arg_in(a, KTQI_DNRKG_EW);
    const RadTensor* sh  = a->n_t > KTQI_DNRKG_SOUT   ? rad_arg_in(a, KTQI_DNRKG_SOUT)   : NULL;
    const RadTensor* sg  = a->n_t > KTQI_DNRKG_SGATE  ? rad_arg_in(a, KTQI_DNRKG_SGATE)  : NULL;
    const RadTensor* inj = a->n_t > KTQI_DNRKG_HC_INJ ? rad_arg_in(a, KTQI_DNRKG_HC_INJ) : NULL;
    const RadTensor* y   = a->n_t > KTQI_DNRKG_Y      ? rad_arg_in(a, KTQI_DNRKG_Y)      : NULL;
    const RadTensor* hch = a->n_t > KTQI_DNRKG_HC_H   ? rad_arg_in(a, KTQI_DNRKG_HC_H)   : NULL;
    if (!x || !ts || !to || !ew) return RAD_E_INVAL;
    if (!y && !(g.hc > 0 && inj && hch)) return RAD_E_INVAL;
    if (!sh && sg) return RAD_E_INVAL;
    if (sh && !sg && g.sig) return RAD_E_INVAL;
    if (g.hc == 0 && (inj || hch)) return RAD_E_INVAL;

    if (x->dtype != RAD_F16 || ts->dtype != RAD_I32 || to->dtype != RAD_I32) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(ts) || !rad_tensor_is_contiguous(to)) return RAD_E_STRIDE;
    if (x->rank < 2 || x->stride[x->rank - 1] != 1) return RAD_E_STRIDE;
    const int64_t M = rad_tensor_rows(ew);
    const int64_t T = M * g.top_k;
    const int64_t xrows = rad_tensor_rows(x);
    const int64_t xp = rad_tensor_row_pitch(x);
    const int64_t ewp = rad_tensor_row_pitch(ew);
    if (M < 1 || T < 1 || xrows < T || rad_tensor_lastdim(x) < g.K) return RAD_E_SHAPE;
    if (rad_tensor_numel(ts) < T || rad_tensor_numel(to) < g.n_expert + 1) return RAD_E_SHAPE;
    rc = check_gather_opt_tensors(ew, sh, sg, inj, y, hch, M, g.y_cols, g.top_k, g.hc);
    if (rc != RAD_OK) return rc;

    const uint8_t* dn_b[8] = { 0 };
    int chunk_cb = -1;
    for (int ci = 0; ci < g.n_chunks; ++ci) {
        if (KTQI_DNRKG_DN0 + ci >= a->n_t) return RAD_E_INVAL;
        const int64_t e0 = (int64_t)ci * g.chunk_exp;
        const int64_t ne_c = (g.n_expert - e0 < g.chunk_exp) ? (g.n_expert - e0) : g.chunk_exp;
        rc = check_rk_blob_host(rad_arg_in(a, KTQI_DNRKG_DN0 + ci), 0, g.N, g.m, chunk_cb, ne_c, &dn_b[ci]);
        if (rc != RAD_OK) return rc;
        if (ci == 0) {
            chunk_cb = (int)((const KtqiRkHeader*)dn_b[0])->cb;
            if (chunk_cb != KTQI_CB_MAD && chunk_cb != KTQI_CB_CUB) return RAD_E_DTYPE;
        }
    }

    const int32_t* tok = (const int32_t*)ts->data;
    const int32_t* off = (const int32_t*)to->data;
    if (off[0] < 0 || off[g.n_expert] > T) return RAD_E_SHAPE;
    for (int64_t e = 0; e < g.n_expert; ++e)
        if (off[e + 1] < off[e]) return RAD_E_SHAPE;

    float* what = (float*)malloc((size_t)g.N * (size_t)g.K * 4);
    uint32_t* rec_row = (uint32_t*)malloc((size_t)ktqi_rk_rec_bytes(g.K, g.N, g.m));
    float* xf = (float*)malloc((size_t)g.K * 4);
    float* xr = (float*)malloc((size_t)g.K * 4);
    float* acc = (float*)malloc((size_t)g.N * 4);
    float* acc_tok = (float*)calloc((size_t)(M * g.y_cols), 4);
    if (!what || !rec_row || !xf || !xr || !acc || !acc_tok) {
        free(what); free(rec_row); free(xf); free(xr); free(acc); free(acc_tok);
        return RAD_E_NOMEM;
    }

    rc = RAD_OK;
    for (int64_t e = 0; e < g.n_expert && rc == RAD_OK; ++e) {
        if (off[e + 1] == off[e]) continue;
        const int ci = (int)(e / g.chunk_exp);
        const int el = (int)(e - (int64_t)ci * g.chunk_exp);
        const uint8_t* base = dn_b[ci];
        const KtqiRkHeader* hdr = (const KtqiRkHeader*)base;
        const KtqiRkExp* ex = (const KtqiRkExp*)(base + hdr->meta_off) + el;
        const int64_t W_e = (int64_t)ex->W;
        if (W_e < 128 || W_e > g.K || (W_e % 128) != 0) { rc = RAD_E_SHAPE; break; }
        const int64_t N = g.N, K = W_e;
        const uint32_t* rec_k = (const uint32_t*)(base + hdr->rec_off + ex->rec_byte_off);
        rk_tiles_to_rows(rec_k, N, K, g.m, rec_row);

        KtqiView v;
        memset(&v, 0, sizeof v);
        v.rows = N; v.cols = K; v.m = g.m; v.cb = chunk_cb;
        v.record = rec_row;
        v.suh = (const uint16_t*)(base + hdr->suh_off + (uint64_t)ex->w_elem_off * 2u);
        v.svh = (const uint16_t*)(base + hdr->svh_off + (uint64_t)el * (uint64_t)N * 2u);
        if (ktqi_decode_what_rows(&v, 0, N, what) != 0) { rc = RAD_E_INVAL; break; }

        for (int64_t i = off[e]; i < off[e + 1]; ++i) {
            if (tok[i] < 0) continue;
            const int64_t t_idx = tok[i] / g.top_k;
            const int64_t k_idx = tok[i] - t_idx * g.top_k;
            if (t_idx < 0 || t_idx >= M) { rc = RAD_E_SHAPE; break; }
            const float ew_v = ew->dtype == RAD_F32
                ? ((const float*)ew->data)[t_idx * ewp + k_idx]
                : rad_bf16_to_f32(((const uint16_t*)ew->data)[t_idx * ewp + k_idx]);
            const uint16_t* xrow = (const uint16_t*)x->data + i * xp;
            for (int64_t k = 0; k < K; ++k) xf[k] = h2f(xrow[k]);
            if (g.h_rot) memcpy(xr, xf, (size_t)K * 4);
            else prologue(xf, v.suh, K, xr);
            gemv(xr, what, N, K, acc);
            ktq_had128(acc, N);
            for (int64_t n = 0; n < N; ++n)
                acc_tok[t_idx * g.y_cols + n] += ew_v * (acc[n] * h2f(v.svh[n]));
        }
    }
    if (rc == RAD_OK) moe_ref_finalize_gather(M, g.y_cols, g.hc, g.sig, acc_tok, sh, sg, inj, y, hch);
    free(what); free(rec_row); free(xf); free(xr); free(acc); free(acc_tok);
    return rc;
}
