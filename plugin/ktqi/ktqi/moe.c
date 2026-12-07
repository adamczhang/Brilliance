/* moe.c -- the host side of ktqi's routed-expert rows (moe_ktq_gate_up / moe_ktq_down, include/ktqi_moe_abi.h): the
 * operand checks, the argument block, the scratch (the unit table, then the rotated rows) and the tables' layout hooks.
 *
 * After radiance-exl3's kernels/exl3r4d/launch.c + layout.c (Dylan Johnston, Apache-2.0; its two-dispatch path: a prep
 * kernel and the GEMM, no counters), on ktqi's record.
 *
 * THE STORED TABLES. An expert's planes are stored exactly as ktqi_dense stores a trunk weight's (nt.c): the record's
 * tiles k-major (dtype KTQI_DT_TILES, tag "ktqi.tiles.kmajor"), the scale vectors copied 256-B aligned. A table is the
 * engine's pointer table (stride[0] == 0: one device pointer an expert) or the stacked form a tool passes.
 *
 * THE SCRATCH: [the unit table, ktqi_moe_unit_bytes][the rotated rows f16 [T][2 K] (gate_up) or [T][K] (down, h_rot 0)].
 * Sized at the declared M (T = M top_k rows); a launch's T is its output's rows. */
#include "ktqi_moe.h"
#include "ktqi_moe_dev.h"
#include "rad_types.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* KTQI_MOE_MODE=auto|f16|dot|i8 (default: auto; legacy EXL3I_MOE_MODE fallback until r0.9.0, issue #71). */
static int moe_mode(void) {
    const char* s = getenv("KTQI_MOE_MODE");
    if (!s || !*s) s = getenv("EXL3I_MOE_MODE");
    if (!s || !*s || !strcmp(s, "auto")) return KTQI_MOE_MODE_AUTO;
    if (!strcmp(s, "f16")) return KTQI_MOE_MODE_F16;
    if (!strcmp(s, "dot")) return KTQI_MOE_MODE_DOT;
    if (!strcmp(s, "i8")) return KTQI_MOE_MODE_I8;
    {
        static int warned = 0;
        if (__atomic_exchange_n(&warned, 1, __ATOMIC_RELAXED) == 0)
            fprintf(stderr, "ktqi: unknown KTQI_MOE_MODE='%s', falling back to auto\n", s);
    }
    return KTQI_MOE_MODE_AUTO;
}

/* KTQI_MOE_I8_WIDE=0 (tests, benches): the int8 prefill form keeps ktqi_moe_rw_for's tiles a unit (default: ktqi_moe_rw_i8's) */
static int moe_i8_wide(void) {
    const char* s = getenv("KTQI_MOE_I8_WIDE");
    return !(s && s[0] == '0' && !s[1]);
}

/* KTQI_MOE_H_A8=1 (opt-in, default 0): fuse a8g128 activation quantization into gate_up/up's
 * h_rot=1 epilogue when running KTQI_MOE_MODE_I8 so down reads (aq, sa) directly from h and skips
 * moe_prep. Default stays 0 to preserve ktqi_moe_abi.h v6's fp16 h contract for existing callers. */
static int moe_h_a8(void) {
    const char* s = getenv("KTQI_MOE_H_A8");
    return s && s[0] == '1' && !s[1];
}

/* Select the KTQI_MOE_MODE_AUTO backend from (W_moe, T, n_expert, m), independent of rw.
 * Low per-expert row density (T <= KTQI_MOE_DOT_ROWS * n_expert) uses AUTO (sudot4 dot_run for
 * nrows <= 2 plus i8 WMMA for longer runs in one decode launch) regardless of W_moe. Above that
 * density, allow I8 at T >= 128 (W_moe < 1024) or T >= 512 (W_moe >= 1024) for both integer and
 * fractional rates. Keeping the choice independent of m ensures gate_up/up and down pick the same
 * mode on mixed-rate layers. */
static int moe_auto_pick(int64_t W_moe, int64_t T, int64_t n_expert, int m) {
    (void)m;
    if (T <= (int64_t)KTQI_MOE_DOT_ROWS * n_expert) return KTQI_MOE_MODE_AUTO;
    if (W_moe >= 1024) return T < 512 ? KTQI_MOE_MODE_F16 : KTQI_MOE_MODE_I8;
    return T < 128 ? KTQI_MOE_MODE_F16 : KTQI_MOE_MODE_I8;
}

/* Decode K-split slice count (1, 2, or 4) for gate_up/up dot_run when grid.x * max_units < 64.
 * Requires >= 2 128-K blocks per slice and bounds total split workgroups to KTQI_MOE_KS_MAX_WGS.
 * Optional KTQI_MOE_KSN=0|1|2|4 overrides the heuristic for benchmarking. */
static int moe_ks_slices(int64_t ncb, int64_t max_units, int64_t K) {
    const int64_t nkb = K / 128;
    const int64_t base_wgs = ncb * max_units;
    if (base_wgs <= 0 || base_wgs > KTQI_MOE_KS_MAX_WGS || nkb < 4) return 1;
    const char* s = getenv("KTQI_MOE_KSN");
    if (s && *s) {
        const int v = atoi(s);
        if (v <= 1) return 1;
        if ((v == 2 || v == 4) && nkb >= 2 * v && base_wgs * v <= KTQI_MOE_KS_MAX_WGS) return v;
        return 1;
    }
    if (base_wgs >= KTQI_MOE_KS_MAX_WGS) return 1;
    if (base_wgs <= 16 && nkb >= 8) return 4;
    if (base_wgs <= 32) return 2;
    return 1;
}

/* KTQI_MOE_FORM=decode|prefill (tests, benches; legacy EXL3I_MOE_FORM fallback until r0.9.0, issue #71). */
static int form_rw(int64_t T, int64_t top_k, int64_t n_expert, int gate_up) {
    const char* f = getenv("KTQI_MOE_FORM");
    if (!f || !*f) f = getenv("EXL3I_MOE_FORM");
    if (f && !strcmp(f, "decode")) return 16;
    if (f && !strcmp(f, "prefill")) return 16 * (gate_up ? KTQI_MOE_GU_MT : KTQI_MOE_MT);
    return ktqi_moe_rw_for_exp(T, top_k, n_expert, gate_up);
}
#ifdef KTQI_NO_LIBR4D
int ktqi_moe_form_rw_for_test(int64_t T, int64_t top_k, int gate_up) {
    return form_rw(T, top_k, 0, gate_up);
}
int ktqi_moe_form_rw_exp_for_test(int64_t T, int64_t top_k, int64_t n_expert, int gate_up) {
    return form_rw(T, top_k, n_expert, gate_up);
}
int ktqi_moe_auto_pick_for_test(int64_t W_moe, int64_t T, int64_t n_expert, int m) {
    return moe_auto_pick(W_moe, T, n_expert, m);
}
int ktqi_moe_ks_slices_for_test(int64_t ncb, int64_t max_units, int64_t K) {
    return moe_ks_slices(ncb, max_units, K);
}
#endif

static int64_t ks_scratch_bytes(const KtqiMoeGeom* g, int mode) {
    if (g->op == KTQI_MOE_DOWN || g->K < 512) return 0;
    if (mode != KTQI_MOE_MODE_AUTO && mode != KTQI_MOE_MODE_DOT) return 0;
    const int64_t mats = g->op == KTQI_MOE_GATE_UP ? 2 : 1;
    return KTQI_MOE_KS_PART_BYTES(mats, KTQI_MOE_KS_MAX_WGS);
}

static int64_t region_bytes(const KtqiMoeGeom* g, int64_t T, int mode) {
    const int64_t mats = g->op == KTQI_MOE_GATE_UP ? 2 : 1;
    if (mode == KTQI_MOE_MODE_AUTO || mode == KTQI_MOE_MODE_DOT)
        return (T * mats * KTQI_MAD_ROW_BYTES(g->K) + 255) / 256 * 256;
    if (mode == KTQI_MOE_MODE_I8)
        return (T * mats * KTQI_A8_ROW_BYTES(g->K) + 255) / 256 * 256;
    if (mode == KTQI_MOE_MODE_F16 && g->op == KTQI_MOE_DOWN && g->h_rot) return 0;
    return (T * mats * g->K * 2 + 255) / 256 * 256;
}
static int64_t scratch_bytes(const KtqiMoeGeom* g, int64_t T) {
    /* either form's unit table (the form is the launch's: its T) */
    const int pre_mt = g->op == KTQI_MOE_GATE_UP ? KTQI_MOE_GU_MT : KTQI_MOE_MT;
    const int64_t u16 = ktqi_moe_unit_bytes(T, g->n_expert, 16);
    const int64_t upre = ktqi_moe_unit_bytes(T, g->n_expert, 16 * pre_mt);
    const int mode = moe_mode();
    return (u16 > upre ? u16 : upre) + region_bytes(g, T, mode) + ks_scratch_bytes(g, mode);
}
static int64_t op_scratch(const RadArgs* a, int op) {
    KtqiMoeGeom g;
    if (ktqi_moe_geom_parse(op, a->p, a->n_p, &g) != RAD_OK) return -1;
    return scratch_bytes(&g, g.M * g.top_k);
}
int64_t ktqi_moe_gu_scratch(const RadArgs* a) { return op_scratch(a, KTQI_MOE_GATE_UP); }
int64_t ktqi_moe_dn_scratch(const RadArgs* a) { return op_scratch(a, KTQI_MOE_DOWN); }
int64_t ktqi_moe_up_scratch(const RadArgs* a) { return op_scratch(a, KTQI_MOE_UP); }

/* One table: `need` entries of plane p of an [N, K] weight as the layout hooks store it. *s0: 0 for the pointer table,
 * else the stacked form's bytes an entry. */
static int table(const RadTensor* t, int p, int64_t N, int64_t K, int64_t y_cols, int m, int64_t need, int64_t* s0) {
    int64_t numel = 1;
    const int rec = p == KTQI_MP_RECORD;
    if (t->rank < 2 || t->shape[0] < need) return RAD_E_SHAPE;
    for (uint32_t r = 1; r < t->rank; ++r) numel *= t->shape[r];
    if (rec) {
        if (t->dtype != KTQI_DT_TILES) return RAD_E_DTYPE;   /* natural rows only: an expert has no R16 order */
        if (t->rank != 3 || t->shape[1] != N / 16 || t->shape[2] != ktqi_row_words(K, m)) return RAD_E_SHAPE;
    } else {
        if (t->dtype != RAD_F16) return RAD_E_DTYPE;
        if (numel != (p == KTQI_MP_SVH ? N : p == KTQI_MP_DN_SUH ? y_cols : K)) return RAD_E_SHAPE;
    }
    if (t->stride[0] != 0 && t->stride[0] < numel) return RAD_E_STRIDE;
    *s0 = t->stride[0] * (rec ? 4 : 2);
    const size_t align = rec ? 4 : (p == KTQI_MP_SVH ? 16 : 8);
    if (t->stride[0] != 0) {   /* the stacked form's entries: the alignment the kernels read at */
        if (!rad_ptr_aligned(t->data, align) || *s0 % (int64_t)align) return RAD_E_ALIGN;
    } else if (!rad_ptr_aligned(t->data, 8)) {   /* pointer array (const void* const*): 8-byte aligned */
        return RAD_E_ALIGN;
    }
    return RAD_OK;
}

static int fill(const RadArgs* a, int op, KtqiMoe* q) {
    KtqiMoeGeom g;
    const KtqiMoePos* at = ktqi_moe_positions(op);
    int rc = ktqi_moe_geom_parse(op, a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    if (a->n_t < at->n_opd) return RAD_E_INVAL;
    const int gate_up = op == KTQI_MOE_GATE_UP;
    const int is_up = op == KTQI_MOE_UP;
    const int tok_in = gate_up || is_up;
    const RadTensor* x = rad_arg_in(a, at->x);
    const RadTensor* y = rad_arg_in(a, at->y);
    const RadTensor* ts = rad_arg_in(a, at->sorted);
    const RadTensor* to = rad_arg_in(a, at->offset);
    const RadTensor* tab[2][KTQI_MP_N];
    if (!x || !y || !ts || !to) return RAD_E_INVAL;
    int n_odd = 0, n_want = 0;
    for (int c = 0; c < 2; ++c)
        for (int p = 0; p < KTQI_MP_N; ++p) {
            tab[c][p] = at->plane[c][p] >= 0 ? rad_arg_in(a, at->plane[c][p]) : 0;
            if (at->plane[c][p] < 0 || p == KTQI_MP_DN_SUH) continue;
            if (c == 0 && !tab[c][p]) return RAD_E_INVAL;
            if (c == 1) { ++n_want; n_odd += tab[c][p] != 0; }
        }
    if (n_odd != 0 && n_odd != n_want) return RAD_E_INVAL;
    const int n_class = n_odd ? 2 : 1;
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
    if (T < 1 || xrows < 1 || T > 0x7FFFFFFF / 2 || xrows > 0x7FFFFFFF) return RAD_E_SHAPE;
    if (rad_tensor_lastdim(y) != g.y_cols || rad_tensor_lastdim(x) < g.K) return RAD_E_SHAPE;
    if (rad_tensor_numel(ts) < T || rad_tensor_numel(to) < g.n_expert + 1) return RAD_E_SHAPE;
    if (!tok_in && xrows < T) return RAD_E_SHAPE;
    if (!rad_ptr_aligned(x->data, 8) || (xp * 2) % 8) return RAD_E_ALIGN;
    if (!rad_ptr_aligned(y->data, 16) || (yp * 2) % 16) return RAD_E_ALIGN;
    if (!rad_ptr_aligned(ts->data, 4) || !rad_ptr_aligned(to->data, 4)) return RAD_E_ALIGN;

    memset(q, 0, sizeof *q);
    Ktqr4dGemm* d = &q->q.g;
    for (int c = 0; c < 2; ++c) {
        const int cs = c < n_class ? c : 0;
        Ktqr4dCls* k = &d->cls[c];
        const int64_t need = ktqi_moe_class_entries(g.n_expert, n_class, cs);
        const void** ptr[KTQI_MP_N] = { &k->codes, &k->suh, &k->suh1, &k->svh, &k->dn_suh };
        int64_t* s0[KTQI_MP_N] = { &k->codes_s0, &k->suh_s0, &k->suh1_s0, &k->svh_s0, &k->dn_suh_s0 };
        for (int p = 0; p < KTQI_MP_N; ++p) {
            const RadTensor* t = tab[cs][p];
            if (!t || (p == KTQI_MP_DN_SUH && !g.h_rot) || need == 0) continue;   /* a class of no experts: never read */
            rc = table(t, p, g.N, g.K, g.y_cols, g.m, need, s0[p]);
            if (rc != RAD_OK) return rc;
            *ptr[p] = t->data;
        }
        k->rows = (int32_t)g.N;
        k->cols = (int32_t)g.K;
    }
    const int raw_mode = moe_mode();
    const int64_t W_moe = gate_up ? g.N / 2 : (is_up ? g.N : g.K);
    const int mode = raw_mode == KTQI_MOE_MODE_AUTO ? moe_auto_pick(W_moe, T, g.n_expert, g.m) : raw_mode;
    const int can_dot = mode == KTQI_MOE_MODE_AUTO || mode == KTQI_MOE_MODE_DOT;
    const int64_t mats = gate_up ? 2 : 1;
    int rw = form_rw(T, g.top_k, g.n_expert, gate_up);
    /* the int8 tile alone: its own tiles a unit, once the pass routes ktqi_moe_rw_for's rows to an expert on average
     * (KTQI_MOE_I8_WIDE=0, tests and benches: ktqi_moe_rw_for's tiles; the same bits) */
    if (rw != 16 && mode == KTQI_MOE_MODE_I8 && T >= (int64_t)rw * g.n_expert && moe_i8_wide())
        rw = ktqi_moe_rw_i8(gate_up);
    const int64_t max_u = ktqi_moe_max_units(T, g.n_expert, rw);
    const int ksn = (tok_in && rw == 16 && can_dot) ? moe_ks_slices(g.y_cols / 128, max_u, g.K) : 1;
    const int64_t part_b = ksn > 1 ? KTQI_MOE_KS_PART_BYTES(mats, (g.y_cols / 128) * max_u * ksn) : 0;
    const int h_a8 = moe_h_a8() && g.h_rot && mode == KTQI_MOE_MODE_I8;
    const int down_h_a8 = h_a8 && op == KTQI_MOE_DOWN;
    const int64_t ub = ktqi_moe_unit_bytes(T, g.n_expert, rw);
    const int64_t reg_b = down_h_a8 ? 0 : region_bytes(&g, T, mode);
    const int64_t need = ub + reg_b + part_b;
    if (!a->scratch || a->scratch_bytes < need) return RAD_E_SCRATCH;
    if (!rad_ptr_aligned(a->scratch, 256)) return RAD_E_ALIGN;
    q->units = (int32_t*)a->scratch;
    q->gate_up = gate_up;
    q->up = is_up;
    q->rw = rw;
    q->max_units = (int32_t)max_u;
    q->rot = !(op == KTQI_MOE_DOWN && g.h_rot);
    q->inv_k = g.top_k > 1 ? (uint32_t)(((1ull << 32) / (uint32_t)g.top_k) + 1u) : 0u;
    q->moe_mode = mode;
    q->h_a8 = down_h_a8;
    d->x = x->data;
    d->y = y->data;
    d->sorted = (const int32_t*)ts->data;
    d->off = (const int32_t*)to->data;
    d->x_pitch = xp;
    d->y_pitch = yp;
    if (down_h_a8) {
        if (!rad_ptr_aligned(x->data, 16) || (xp * 2) % 16) return RAD_E_ALIGN;
        const int64_t xrs = xp * 2;
        if (xrs <= 0 || xrs > 0xFFFFFFFFLL) return RAD_E_UNSUPPORTED;
        q->xr_stride = (uint32_t)xrs;
        d->xr = (void*)x->data;
        d->xr_pitch = xp;
    } else if (can_dot || mode == KTQI_MOE_MODE_I8) {
        const int64_t xrs = mats * (can_dot ? KTQI_MAD_ROW_BYTES(g.K) : KTQI_A8_ROW_BYTES(g.K));
        if (xrs <= 0 || xrs > 0xFFFFFFFFLL) return RAD_E_UNSUPPORTED;
        q->xr_stride = (uint32_t)xrs;
        d->xr = (char*)a->scratch + ub;
        d->xr_pitch = xrs / 2;
        if (T * xrs >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;   /* buffer_rsrc num_records is 0x7fffffff */
        if (mode == KTQI_MOE_MODE_DOT && !q->rot &&
            (int64_t)T * xp * 2 + 4 * g.K >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;
    } else if (q->rot) {
        const int64_t xrs = mats * g.K * 2;
        if (xrs > 0xFFFFFFFFLL) return RAD_E_UNSUPPORTED;
        q->xr_stride = (uint32_t)xrs;
        d->xr = (char*)a->scratch + ub;
        d->xr_pitch = mats * g.K;
        if ((int64_t)T * d->xr_pitch * 2 + 4 * g.K >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;   /* ars num_records is 0x7fffffff */
    } else {   /* f16: down reads gate_up's rotated h in place */
        const int64_t xrs = xp * 2;
        q->xr_stride = xrs <= 0xFFFFFFFFLL ? (uint32_t)xrs : 0u;
        d->xr = x->data;
        d->xr_pitch = xp;
        if ((int64_t)T * d->xr_pitch * 2 + 4 * g.K >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;   /* ars num_records is 0x7fffffff */
    }
    d->T = (int32_t)T;
    d->n_tok = (int32_t)xrows;
    d->n_expert = (int32_t)g.n_expert;
    d->top_k = (int32_t)g.top_k;
    d->n_class = n_class;
    d->y_cols = (int32_t)g.y_cols;
    d->x_bf16 = x->dtype == RAD_BF16;
    d->y_dt = 0;   /* down: bf16 (gate_up's / up's epilogue writes f16 h whatever this says) */
    d->sk = 1;
    d->chunk = 16;
    d->nslot = q->max_units;
    d->h_rot = tok_in ? (h_a8 ? 2 : g.h_rot) : 0;   /* the epilogue's flag is gate_up's / up's; down's is `rot` */
    d->limit = gate_up ? g.limit : 0.0f;   /* 0: the epilogue clips nothing */
    d->glu = gate_up ? g.glu : 0;
    q->q.m = g.m;
    q->q.cb = g.cb;
    q->q.ksn = ksn;
    q->q.part = ksn > 1 ? (float*)((char*)a->scratch + ub + reg_b) : 0;
    q->chain = rad_param_geti(a->p, a->n_p, "chain", 0) != 0;
    return RAD_OK;
}

static int op_launch(const RadArgs* a, RadStream s, int op) {
    KtqiMoe q;
    const int rc = fill(a, op, &q);
    if (rc != RAD_OK) return rc;
    if (q.q.cb == KTQI_CB_MAD) return ktqi_launch_moe_mad(&q, s);
    return RAD_E_UNSUPPORTED;   /* a new codebook: its translation unit's launch here (README "The codebook hook") */
}
int ktqi_moe_gu_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, KTQI_MOE_GATE_UP); }
int ktqi_moe_dn_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, KTQI_MOE_DOWN); }
int ktqi_moe_up_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, KTQI_MOE_UP); }

/* ------------------------------------------------------------------ the layout hooks (one table entry = one plane of
 * one expert's ktqi encoding) */

static int check(int op, int operand, const RadParam* p, int n_p, const RadEncoding* enc, const int* sel,
                 const RadTensor* planes, int n_planes, int* plane, int64_t* rows, int64_t* cols, int* m) {
    KtqiMoeGeom g;
    int em, ecb, stacked, o16;
    int64_t er, ec;
    const int pl = ktqi_moe_plane_of(op, operand, 0);
    if (pl < 0) return RAD_E_UNSUPPORTED;
    if (ktqi_moe_geom_parse(op, p, n_p, &g) != RAD_OK) return RAD_E_SHAPE;
    if (ktqi_encoding_read_r16(enc, &em, &ecb, &stacked, &er, &ec, &o16) != RAD_OK) return RAD_E_DTYPE;
    if (o16 || ecb != g.cb) return RAD_E_DTYPE;
    if (n_planes != 1 || !sel || !planes || sel[0] < 0 || sel[0] >= (int)enc->n_planes) return RAD_E_SHAPE;
    if (strcmp(enc->plane[sel[0]].role, ktqi_moe_role(pl)) != 0) return RAD_E_SHAPE;
    if (planes[0].rank != 2) return RAD_E_SHAPE;
    if (pl == KTQI_MP_DN_SUH) {   /* down's suh: a plane of the DOWN weight [hidden, y_cols]; its rate is down's own */
        if (g.y_cols > ec || ec % 128 != 0 || planes[0].dtype != RAD_F16 ||
            planes[0].shape[0] * planes[0].shape[1] != g.y_cols)
            return RAD_E_SHAPE;
    } else {
        if (em != g.m) return RAD_E_DTYPE;
        if (g.N > er || g.K > ec || er % 128 != 0 || ec % 128 != 0 || stacked != (op == KTQI_MOE_GATE_UP))
            return RAD_E_SHAPE;
        if (pl == KTQI_MP_RECORD) {
            if (planes[0].dtype != RAD_U32) return RAD_E_DTYPE;
            if (planes[0].shape[0] != g.N / 16 || planes[0].shape[1] != ktqi_row_words(g.K, em)) return RAD_E_SHAPE;
        } else {
            if (planes[0].dtype != RAD_F16) return RAD_E_DTYPE;
            if (planes[0].shape[0] * planes[0].shape[1] != (pl == KTQI_MP_SVH ? g.N : g.K)) return RAD_E_SHAPE;
        }
    }
    *plane = pl;
    *rows = g.N;
    *cols = g.K;
    *m = em;
    return RAD_OK;
}

static int64_t record_bytes(int64_t rows, int64_t cols, int m) { return rows / 16 * ktqi_row_words(cols, m) * 4; }

static int op_layout(int op, const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                     const RadTensor* planes, int n_planes, RadLayout* out) {
    int64_t rows, cols;
    int m, pl;
    const int rc = check(op, operand, p, n_p, enc, sel, planes, n_planes, &pl, &rows, &cols, &m);
    if (rc != RAD_OK) return rc;
    if (!out) return RAD_E_INVAL;
    memset(out, 0, sizeof *out);
    out->rank = 2;
    out->shape[0] = planes[0].shape[0];
    out->shape[1] = planes[0].shape[1];
    out->align = 256;
    if (pl != KTQI_MP_RECORD) {
        out->tag = "ktqi.f16.vec";
        out->dtype = RAD_F16;
        out->bytes = planes[0].shape[0] * planes[0].shape[1] * 2;
        return RAD_OK;
    }
    out->tag = "ktqi.tiles.kmajor";
    out->dtype = KTQI_DT_TILES;
    out->bytes = record_bytes(rows, cols, m);
    return RAD_OK;
}

static int op_relayout(int op, const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                       const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes) {
    int64_t rows, cols;
    int m, pl;
    const int rc = check(op, operand, p, n_p, enc, sel, planes, n_planes, &pl, &rows, &cols, &m);
    if (rc != RAD_OK) return rc;
    if (pl != KTQI_MP_RECORD) {
        const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
        if (!dst || !planes[0].data || dst_bytes < b) return RAD_E_INVAL;
        memcpy(dst, planes[0].data, (size_t)b);
        return RAD_OK;
    }
    if (!dst || !planes[0].data || dst_bytes < record_bytes(rows, cols, m)) return RAD_E_INVAL;
    ktqi_rows_to_tiles((const uint32_t*)planes[0].data, rows, cols, m, (uint32_t*)dst);
    return RAD_OK;
}

static int op_unrelayout(int op, const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                         const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes) {
    int64_t rows, cols;
    int m, pl;
    const int rc = check(op, operand, p, n_p, enc, sel, planes, n_planes, &pl, &rows, &cols, &m);
    if (rc != RAD_OK) return rc;
    if (pl != KTQI_MP_RECORD) {
        const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
        if (!src || !planes[0].data || src_bytes < b) return RAD_E_INVAL;
        memcpy(planes[0].data, src, (size_t)b);
        return RAD_OK;
    }
    if (!src || !planes[0].data || src_bytes < record_bytes(rows, cols, m)) return RAD_E_INVAL;
    ktqi_tiles_to_rows((const uint32_t*)src, rows, cols, m, (uint32_t*)planes[0].data);
    return RAD_OK;
}

#define KTQI_MOE_HOOKS(tag, OP)                                                                                        \
    int ktqi_moe_##tag##_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,       \
                                 const RadTensor* planes, int n_planes, RadLayout* out) {                              \
        return op_layout(OP, p, n_p, operand, enc, sel, planes, n_planes, out);                                        \
    }                                                                                                                   \
    int ktqi_moe_##tag##_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,     \
                                   const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes) {              \
        return op_relayout(OP, p, n_p, operand, enc, sel, planes, n_planes, dst, dst_bytes);                           \
    }                                                                                                                   \
    int ktqi_moe_##tag##_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,   \
                                     const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes) {      \
        return op_unrelayout(OP, p, n_p, operand, enc, sel, src, src_bytes, planes, n_planes);                         \
    }
KTQI_MOE_HOOKS(gu, KTQI_MOE_GATE_UP)
KTQI_MOE_HOOKS(dn, KTQI_MOE_DOWN)
KTQI_MOE_HOOKS(up, KTQI_MOE_UP)
#undef KTQI_MOE_HOOKS

/* ------------------------------------------------------------------ the shape hook: the operands as a tool
 * synthesises them (tables STACKED, in the container's form; both classes present) */
static void desc(RadOpdDesc* d, uint32_t dt, uint32_t rank, const int64_t* shape, uint32_t fill) {
    memset(d, 0, sizeof *d);
    d->dtype = dt;
    d->rank = rank;
    for (uint32_t r = 0; r < rank; ++r) d->shape[r] = shape[r];
    d->fill = fill;
    d->idx_const = -1;
}
static int op_shape(int op, const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    KtqiMoeGeom g;
    const KtqiMoePos* at = ktqi_moe_positions(op);
    if (ktqi_moe_geom_parse(op, p, n_p, &g) != RAD_OK) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand >= at->n_opd || !out) return RAD_E_SHAPE;
    const int64_t T = g.M * g.top_k;
    const int tok_in = op == KTQI_MOE_GATE_UP || op == KTQI_MOE_UP;
    int cls = 0;
    const int pl = ktqi_moe_plane_of(op, operand, &cls);
    if (operand == at->x) {
        desc(out, RAD_F16, 2, (int64_t[]){ tok_in ? g.M : T, g.K }, RAD_FILL_NORMAL);
    } else if (operand == at->y) {
        desc(out, tok_in ? RAD_F16 : RAD_BF16, 2, (int64_t[]){ T, g.y_cols }, RAD_FILL_NORMAL);
    } else if (operand == at->sorted) {
        desc(out, RAD_I32, 1, (int64_t[]){ T }, RAD_FILL_INDEX);
        out->idx_max = T;
    } else if (operand == at->offset) {
        desc(out, RAD_I32, 1, (int64_t[]){ g.n_expert + 1 }, RAD_FILL_INDEX);
        out->idx_max = T + 1;
    } else if (pl >= 0) {
        const int64_t ent = ktqi_moe_class_entries(g.n_expert, 2, cls);
        if (pl == KTQI_MP_RECORD) {
            desc(out, RAD_U32, 3, (int64_t[]){ ent, g.N / 16, ktqi_row_words(g.K, g.m) }, RAD_FILL_INDEX);
            out->idx_max = (int64_t)1 << 32;
        } else {
            desc(out, RAD_F16, 2,
                 (int64_t[]){ ent, pl == KTQI_MP_SVH ? g.N : pl == KTQI_MP_DN_SUH ? g.y_cols : g.K }, RAD_FILL_NORMAL);
            if (pl == KTQI_MP_DN_SUH && !g.h_rot) out->flags = RAD_OPD_F_ABSENT;
        }
    } else {
        return RAD_E_SHAPE;
    }
    return RAD_OK;
}
int ktqi_moe_gu_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return op_shape(KTQI_MOE_GATE_UP, p, n_p, operand, out);
}
int ktqi_moe_dn_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return op_shape(KTQI_MOE_DOWN, p, n_p, operand, out);
}
int ktqi_moe_up_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return op_shape(KTQI_MOE_UP, p, n_p, operand, out);
}
