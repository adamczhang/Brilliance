/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Dylan Johnston
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * SPDX-FileCopyrightText: Copyright 2026 rkcth
 * SPDX-FileCopyrightText: Copyright 2026 Nunze
 * Derived from Dyluhn/radiance-exl3, modified for KTQ. */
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
#include "ktqi_ragged_abi.h"
#include "rad_types.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int mode;
    int form;     /* 0 = auto, 1 = decode, 2 = prefill */
    int i8_wide;
    int bm128_mult; /* default 64 when i8_wide != 0; KTQI_MOE_BM128_MULT=0 disables */
    int up_rw;      /* 0 = auto (96 for E>=256 and T/E in [65,105], else 64), or explicit 64|96|128 */
    int h_a8;     /* 1 = fuse compact a8g128 into I8 prefill h_rot=1 epilogue (default 1; 0 disables) */
    int shared_suh; /* 1 = auto-detect layer-shared suh fast path (default 1; KTQI_MOE_SHARED_SUH=0 disables) */
    int ksn_set;
    int ksn_val;
    int one_row_dot2; /* Brilliance: BRILLIANCE_KTQI_FAST_ONE_ROW (default 0) */
} KtqiMoeEnv;

static KtqiMoeEnv g_moe_env;
static int g_moe_env_ready = 0;

static void moe_env_load_now(KtqiMoeEnv* out) {
    /* KTQI_MOE_MODE=auto|f16|dot|i8 (default: auto; legacy EXL3I_MOE_MODE fallback until r0.9.0, issue #71). */
    const char* s = getenv("KTQI_MOE_MODE");
    if (!s || !*s) s = getenv("EXL3I_MOE_MODE");
    if (!s || !*s || !strcmp(s, "auto")) out->mode = KTQI_MOE_MODE_AUTO;
    else if (!strcmp(s, "f16")) out->mode = KTQI_MOE_MODE_F16;
    else if (!strcmp(s, "dot")) out->mode = KTQI_MOE_MODE_DOT;
    else if (!strcmp(s, "i8")) out->mode = KTQI_MOE_MODE_I8;
    else {
        static int warned = 0;
        if (__atomic_exchange_n(&warned, 1, __ATOMIC_RELAXED) == 0)
            fprintf(stderr, "ktqi: unknown KTQI_MOE_MODE='%s', falling back to auto\n", s);
        out->mode = KTQI_MOE_MODE_AUTO;
    }

    /* KTQI_MOE_FORM=decode|prefill (tests, benches; legacy EXL3I_MOE_FORM fallback until r0.9.0, issue #71). */
    const char* f = getenv("KTQI_MOE_FORM");
    if (!f || !*f) f = getenv("EXL3I_MOE_FORM");
    if (f && !strcmp(f, "decode")) out->form = 1;
    else if (f && !strcmp(f, "prefill")) out->form = 2;
    else out->form = 0;

    /* KTQI_MOE_I8_WIDE=0 (tests, benches): keep ktqi_moe_rw_for_exp's tiles a unit (default: ktqi_moe_rw_i8's). */
    const char* w = getenv("KTQI_MOE_I8_WIDE");
    out->i8_wide = !(w && w[0] == '0' && !w[1]);

    /* KTQI_MOE_BM128_MULT=N (default 64 when i8_wide is enabled; 0 disables): use rw=128 (NPW=1, MT=8) I8 prefill
     * tiles for down and down_gather when K >= 768 and T >= N * n_expert. */
    const char* bm = getenv("KTQI_MOE_BM128_MULT");
    if (bm && *bm) {
        const int v = atoi(bm);
        out->bm128_mult = (v > 0 && v <= 1024) ? v : 0;
    } else {
        out->bm128_mult = out->i8_wide ? KTQI_MOE_BM128_MULT_DEFAULT : 0;
    }

    /* KTQI_MOE_UP_RW=64|96|128: override prefill rows/unit for moe_ktq_up / moe_ktq_up_ragged I8 wide mode
     * (unset/0 auto-selects 96 for E >= 256 with T/E in [65, 105], else 64). */
    const char* ur = getenv("KTQI_MOE_UP_RW");
    if (ur && *ur) {
        const int v = atoi(ur);
        out->up_rw = (v == 64 || v == 96 || v == 128) ? v : 0;
    } else {
        out->up_rw = 0;
    }

    /* KTQI_MOE_H_A8=0|1 (default 1): fuse compact a8g128 quantization (h_rot=3) into gate_up/up/up_ragged
     * h_rot=1 epilogue on I8 prefill so down/down_gather/down_ragged/down_ragged_gather reads (aq, sa)
     * directly from h and skips moe_prep. Decode stays on f16 h. Set KTQI_MOE_H_A8=0 (or YAML moe-h-a8: off)
     * to force f16 h across prefill. */
    const char* ha = getenv("KTQI_MOE_H_A8");
    out->h_a8 = !(ha && ha[0] == '0' && !ha[1]);

    /* KTQI_MOE_SHARED_SUH=0|1 (default 1): auto-detect layer-shared suh == suh1 across routed experts on
     * I8 prefill so X is rotated/quantized once per token and gate_up runs double-buffered in LDS. */
    const char* ss = getenv("KTQI_MOE_SHARED_SUH");
    out->shared_suh = !(ss && ss[0] == '0' && !ss[1]);

    /* KTQI_MOE_KSN=0|1|2|4|8: optional decode K-split slice override for benchmarking. */
    const char* ks = getenv("KTQI_MOE_KSN");
    if (ks && *ks) {
        out->ksn_set = 1;
        out->ksn_val = atoi(ks);
    } else {
        out->ksn_set = 0;
        out->ksn_val = 0;
    }

    /* Brilliance: BRILLIANCE_KTQI_FAST_ONE_ROW=0|1 (default 0). The f16 decode form of down sums every unit with the f16
     * WMMA, as r0.7.4 did, so a row's bits do not depend on the other rows of its pass. 1 takes upstream's r0.7.5 sum
     * (v_dot2_f32_f16) for a unit of one row: other last bits, so greedy text can change with drafting or batching.
     * The BRILLIANCE_ name is what serve.ps1 -Env and a profile's brilliance-env line accept. */
    out->one_row_dot2 = 0;
    const char* fr = getenv("BRILLIANCE_KTQI_FAST_ONE_ROW");
    if (fr && *fr) {
        if (!strcmp(fr, "1") || !strcmp(fr, "on")) out->one_row_dot2 = 1;
        else if (strcmp(fr, "0") != 0 && strcmp(fr, "off") != 0) {
            static int warned_fr = 0;
            if (__atomic_exchange_n(&warned_fr, 1, __ATOMIC_RELAXED) == 0)
                fprintf(stderr, "ktqi: BRILLIANCE_KTQI_FAST_ONE_ROW='%s' is not 1/on or 0/off; it stays off\n", fr);
        }
    }
}

void ktqi_moe_env_init(void) {
    if (__atomic_load_n(&g_moe_env_ready, __ATOMIC_ACQUIRE) != 0) return;
    KtqiMoeEnv tmp;
    moe_env_load_now(&tmp);
    g_moe_env = tmp;
    __atomic_store_n(&g_moe_env_ready, 1, __ATOMIC_RELEASE);
}

void ktqi_moe_env_reload(void) {
    KtqiMoeEnv tmp;
    moe_env_load_now(&tmp);
    g_moe_env = tmp;
    /* Invalidate device-side SSUH probe cache (bumps host-mapped coherent gen without touching kernargs). */
    ktqi_moe_ssuh_freed(NULL, 0);
    __atomic_store_n(&g_moe_env_ready, 1, __ATOMIC_RELEASE);
}

static const KtqiMoeEnv* moe_env(void) {
    if (__atomic_load_n(&g_moe_env_ready, __ATOMIC_ACQUIRE) == 0) ktqi_moe_env_init();
    return &g_moe_env;
}

/* Brilliance: a launch of down's f16 decode form takes the one-row setting; the first one says which sum it runs. */
static int moe_one_row_dot2(int is_dn, int mode, int rw, int64_t K, int64_t N, int64_t n_expert, int64_t T) {
    if (!is_dn || mode != KTQI_MOE_MODE_F16 || rw != 16) return 0;
    const int fast = moe_env()->one_row_dot2;
    static int said[2];
    if (__atomic_exchange_n(&said[fast], 1, __ATOMIC_RELAXED) == 0)
        fprintf(stderr, "ktqi: down f16 decode: one-row sum %s (BRILLIANCE_KTQI_FAST_ONE_ROW=%d); first launch K %lld, "
                "N %lld, %lld experts, %lld rows\n", fast ? "dot2" : "wmma", fast, (long long)K, (long long)N,
                (long long)n_expert, (long long)T);
    return fast;
}

typedef struct {
    int mode_set;     /* 1 if option.moe-mode != "auto" */
    int mode;
    int h_a8_set;     /* 1 if option.moe-h-a8 != "auto" */
    int h_a8;
    int shared_suh_set; /* 1 if option.moe-shared-suh != "auto" */
    int shared_suh;
    int i8_wide_set;  /* 1 if option.moe-i8-wide-mult was delivered */
    int i8_wide_mult; /* default 16; 0 disables wide i8 tiles */
    int bm128_mult;   /* from KTQI_MOE_BM128_MULT (default 64 when i8_wide; 0 disables) */
    int up_rw;        /* from KTQI_MOE_UP_RW (0 = auto, or explicit 64|96|128) */
    int ksn_set;      /* 1 if option.moe-ksn != "auto" */
    int ksn_val;
    int world_size;   /* rank group size from ktqi_moe_init (0/1 = single rank) */
} KtqiMoeInst;

int ktqi_moe_init(const RadParam* p, int n_p, int rank, int world_size, void** out) {
    (void)rank;
    if (!out) return RAD_E_INVAL;
    KtqiMoeInst* inst = (KtqiMoeInst*)calloc(1, sizeof *inst);
    if (!inst) return RAD_E_NOMEM;
    inst->i8_wide_mult = 16;
    inst->world_size = world_size > 1 ? world_size : 1;
    const char* opt_mode = rad_param_gets(p, n_p, RAD_OPTION_PARAM_PREFIX "moe-mode", "auto");
    if (opt_mode && strcmp(opt_mode, "auto") != 0) {
        if (!strcmp(opt_mode, "f16"))      { inst->mode_set = 1; inst->mode = KTQI_MOE_MODE_F16; }
        else if (!strcmp(opt_mode, "dot")) { inst->mode_set = 1; inst->mode = KTQI_MOE_MODE_DOT; }
        else if (!strcmp(opt_mode, "i8"))  { inst->mode_set = 1; inst->mode = KTQI_MOE_MODE_I8; }
        else { free(inst); return RAD_E_INVAL; }
    }
    const char* opt_ha = rad_param_gets(p, n_p, RAD_OPTION_PARAM_PREFIX "moe-h-a8", "auto");
    if (opt_ha && strcmp(opt_ha, "auto") != 0) {
        if (!strcmp(opt_ha, "on"))       { inst->h_a8_set = 1; inst->h_a8 = 1; }
        else if (!strcmp(opt_ha, "off")) { inst->h_a8_set = 1; inst->h_a8 = 0; }
        else { free(inst); return RAD_E_INVAL; }
    }
    const char* opt_ss = rad_param_gets(p, n_p, RAD_OPTION_PARAM_PREFIX "moe-shared-suh", "auto");
    if (opt_ss && strcmp(opt_ss, "auto") != 0) {
        if (!strcmp(opt_ss, "on"))       { inst->shared_suh_set = 1; inst->shared_suh = 1; }
        else if (!strcmp(opt_ss, "off")) { inst->shared_suh_set = 1; inst->shared_suh = 0; }
        else { free(inst); return RAD_E_INVAL; }
    }
    if (rad_param_find(p, n_p, RAD_OPTION_PARAM_PREFIX "moe-i8-wide-mult")) {
        const int64_t mult = rad_param_geti(p, n_p, RAD_OPTION_PARAM_PREFIX "moe-i8-wide-mult", 16);
        if (mult < 0 || mult > 1024) { free(inst); return RAD_E_INVAL; }
        inst->i8_wide_set = 1;
        inst->i8_wide_mult = (int)mult;
    }
    const char* opt_ksn = rad_param_gets(p, n_p, RAD_OPTION_PARAM_PREFIX "moe-ksn", "auto");
    if (opt_ksn && strcmp(opt_ksn, "auto") != 0) {
        const int v = atoi(opt_ksn);
        if (v != 1 && v != 2 && v != 4 && v != 8) { free(inst); return RAD_E_INVAL; }
        inst->ksn_set = 1;
        inst->ksn_val = v;
    }
    *out = inst;
    return RAD_OK;
}

void ktqi_moe_fini(void* inst) { free(inst); }

static void moe_resolve_opts(const RadArgs* a, KtqiMoeInst* out) {
    const KtqiMoeEnv* env = moe_env();
    memset(out, 0, sizeof *out);
    out->mode = env->mode;
    out->h_a8 = env->h_a8;
    out->shared_suh = env->shared_suh;
    out->i8_wide_mult = env->i8_wide ? 16 : 0;
    out->bm128_mult = env->bm128_mult;
    out->up_rw = env->up_rw;
    out->ksn_set = env->ksn_set;
    out->ksn_val = env->ksn_val;
    const KtqiMoeInst* inst = a ? (const KtqiMoeInst*)a->instance : NULL;
    if (!inst) return;
    if (inst->mode_set) out->mode = inst->mode;
    if (inst->h_a8_set) out->h_a8 = inst->h_a8;
    if (inst->shared_suh_set) out->shared_suh = inst->shared_suh;
    if (inst->i8_wide_set) out->i8_wide_mult = inst->i8_wide_mult;
    if (inst->ksn_set) {
        out->ksn_set = 1;
        out->ksn_val = inst->ksn_val;
    }
    out->world_size = inst->world_size;
}

/* Select the KTQI_MOE_MODE_AUTO backend from (W_moe, hidden, T, n_expert, is_prefill), independent of gate_up and m.
 * Narrow experts with large hidden (W_moe <= 512 && hidden >= 2560, e.g. Ling / DeepSeek-V4.1): use F16 WMMA below
 * T = 96 and switch to I8 from T >= 96 (-17%..-21% on Ling M=16..64 and -368 MiB/card arena scratch).
 * Smaller hidden (hidden < 2560, e.g. Qwen4 / Hy4) and wider experts (W_moe > 512): on the decode form (!is_prefill)
 * at low per-expert density (T <= KTQI_MOE_DOT_ROWS * n_expert), use F16 WMMA for W_moe <= 512 (keeps down h_rot=1
 * zero-prep fast) and AUTO/dot_run for W_moe > 512; on the prefill form (is_prefill != 0) or above that density, allow
 * I8 at T >= 128 (W_moe < 1024) or T >= 512 (W_moe >= 1024). */
static int moe_auto_pick(int64_t W_moe, int64_t hidden, int64_t T, int64_t n_expert, int is_prefill) {
    if (W_moe <= 512 && hidden >= 2560)
        return T >= 96 ? KTQI_MOE_MODE_I8 : KTQI_MOE_MODE_F16;
    if (!is_prefill && T <= (int64_t)KTQI_MOE_DOT_ROWS * n_expert)
        return W_moe <= 512 ? KTQI_MOE_MODE_F16 : KTQI_MOE_MODE_AUTO;
    if (W_moe >= 1024) return T < 512 ? KTQI_MOE_MODE_F16 : KTQI_MOE_MODE_I8;
    return T < 128 ? KTQI_MOE_MODE_F16 : KTQI_MOE_MODE_I8;
}

/* Codebook cub: keep decode (!is_prefill) on 100% lossless FP16 WMMA and route prefill
 * through 1-pass fixed-grid INT8 WMMA (KTQI_CUB_A8_WS) once density crosses the I8 threshold. */
static int moe_cub_auto_pick(int64_t W_moe, int64_t hidden, int64_t T, int64_t n_expert, int is_prefill) {
    if (!is_prefill) return KTQI_MOE_MODE_F16;
    return moe_auto_pick(W_moe, hidden, T, n_expert, 1);
}

/* Decode K-split slice count (1, 2, 4, or 8) for gate_up/up and narrow-N/EP down moe_pass/dot_run.
 * Caps total launched workgroups by the single-wave residency ceiling (256 WGs for MATS=2 gate_up
 * at 16 KiB LDS and 8 waves/WG = 2048 waves; 512 WGs for MATS=1 up/down at 8 KiB LDS and 4 waves/WG = 2048 waves).
 * Enables ksn = 4 (base_wgs <= 32) and ksn = 2 (base_wgs <= 96) for nkb >= 16 (Qwen 4 K = 2048),
 * plus ksn = 2 for MATS=1 up / narrow-N down (base_wgs <= 96, nkb >= 12) and sparse EP down (n_expert <= 128, nkb >= 6). */
static int moe_ks_slices_opt(int64_t ncb, int64_t max_units, int64_t K, int mats, int ksn_set, int ksn_val,
                             int is_dn_narrow, int is_dn_ep, int ep_world) {
    const int64_t nkb = K / 128;
    const int64_t eff_units = (is_dn_ep && ep_world > 1) ? ((max_units + ep_world - 1) / ep_world) : max_units;
    const int64_t base_wgs = ncb * eff_units;
    const int64_t full_wgs = ncb * max_units;
    const int64_t max_wgs = mats == 2 ? KTQI_MOE_KS_MAX_WGS_GU : KTQI_MOE_KS_MAX_WGS;
    const int64_t part_cap = is_dn_ep ? KTQI_MOE_KS_MAX_WGS_EP : max_wgs;
    if (base_wgs <= 0 || base_wgs >= max_wgs || nkb < 4) return 1;
    if (ksn_set) {
        const int v = ksn_val;
        if (v <= 1) return 1;
        if ((v == 2 || v == 4 || v == 8) && nkb >= 2 * v && base_wgs * v <= max_wgs && full_wgs * v <= part_cap)
            return v;
        return 1;
    }
    if (is_dn_ep && !is_dn_narrow) {
        return (nkb >= 6 && base_wgs <= 176 && base_wgs * 2 <= max_wgs && full_wgs * 2 <= part_cap) ? 2 : 1;
    }
    if (nkb >= 20) {
        if (base_wgs * 8 <= max_wgs && base_wgs <= 48 && full_wgs * 8 <= part_cap) return 8;
        if (base_wgs * 4 <= max_wgs && base_wgs <= 96 && full_wgs * 4 <= part_cap) return 4;
        if (base_wgs * 2 <= max_wgs && base_wgs <= (is_dn_narrow ? 256 : 128) && full_wgs * 2 <= part_cap) return 2;
        return 1;
    }
    if (nkb >= 16) {
        if (base_wgs <= 32 && base_wgs * 4 <= max_wgs && full_wgs * 4 <= part_cap) return 4;
        if (base_wgs <= 96 && base_wgs * 2 <= max_wgs && full_wgs * 2 <= part_cap) return 2;
        return 1;
    }
    if (base_wgs <= 16 && nkb >= 8 && base_wgs * 4 <= max_wgs && full_wgs * 4 <= part_cap) return 4;
    if (base_wgs <= 32 && base_wgs * 2 <= max_wgs && full_wgs * 2 <= part_cap) return 2;
    if ((is_dn_narrow || mats == 1) && base_wgs <= 96 && nkb >= 12 && base_wgs * 2 <= max_wgs &&
        full_wgs * 2 <= part_cap)
        return 2;
    return 1;
}

static int form_rw(int64_t T, int64_t top_k, int64_t n_expert, int gate_up) {
    const int f = moe_env()->form;
    if (f == 1) return 16;
    if (f == 2) return 16 * (gate_up ? KTQI_MOE_GU_MT : KTQI_MOE_MT);
    return ktqi_moe_rw_for_exp(T, top_k, n_expert, gate_up);
}
#ifdef KTQI_NO_LIBR4D
int ktqi_moe_form_rw_for_test(int64_t T, int64_t top_k, int gate_up) {
    return form_rw(T, top_k, 0, gate_up);
}
int ktqi_moe_form_rw_exp_for_test(int64_t T, int64_t top_k, int64_t n_expert, int gate_up) {
    return form_rw(T, top_k, n_expert, gate_up);
}
int ktqi_moe_auto_pick_for_test(int64_t W_moe, int64_t T, int64_t n_expert) {
    return moe_auto_pick(W_moe, 2048, T, n_expert, 0);
}
int ktqi_moe_auto_pick_form_for_test(int64_t W_moe, int64_t T, int64_t n_expert, int is_prefill) {
    return moe_auto_pick(W_moe, 2048, T, n_expert, is_prefill);
}
int ktqi_moe_auto_pick_hidden_for_test(int64_t W_moe, int64_t hidden, int64_t T, int64_t n_expert, int is_prefill) {
    return moe_auto_pick(W_moe, hidden, T, n_expert, is_prefill);
}
int ktqi_moe_ks_slices_for_test(int64_t ncb, int64_t max_units, int64_t K) {
    const KtqiMoeEnv* env = moe_env();
    return moe_ks_slices_opt(ncb, max_units, K, 2, env->ksn_set, env->ksn_val, 0, 0, 1);
}
int ktqi_moe_ks_slices_dn_for_test(int64_t ncb, int64_t max_units, int64_t K) {
    const KtqiMoeEnv* env = moe_env();
    return moe_ks_slices_opt(ncb, max_units, K, 1, env->ksn_set, env->ksn_val, 1, 0, 1);
}
int ktqi_moe_ks_slices_dn_ep_for_test(int64_t ncb, int64_t max_units, int64_t K) {
    const KtqiMoeEnv* env = moe_env();
    return moe_ks_slices_opt(ncb, max_units, K, 1, env->ksn_set, env->ksn_val, 0, 1, 1);
}
int ktqi_moe_ks_slices_dn_ep_world_for_test(int64_t ncb, int64_t max_units, int64_t K, int is_dn_narrow, int ep_world) {
    const KtqiMoeEnv* env = moe_env();
    return moe_ks_slices_opt(ncb, max_units, K, 1, env->ksn_set, env->ksn_val, is_dn_narrow, 1, ep_world);
}
#endif

static void moe_dn_ks_flags(const KtqiMoeGeom* g, int is_dn, int64_t M_est, int check_m,
                            int* dn_narrow, int* dn_ep) {
    *dn_narrow = is_dn && g->y_cols <= 1536 && g->K >= 1024;
    *dn_ep = is_dn && g->n_expert <= 128 && g->K >= 768 &&
             (!check_m || M_est <= 8 || g->n_expert <= 32);
}

static int64_t ks_scratch_bytes(const KtqiMoeGeom* g, int mode, int ksn_set) {
    if (g->op == KTQI_MOE_DN_RKG) return 0;
    const int is_dn = g->op == KTQI_MOE_DOWN || g->op == KTQI_MOE_DOWN4 || g->op == KTQI_MOE_DN_RK;
    const int is_gu = g->op == KTQI_MOE_GATE_UP || g->op == KTQI_MOE_GATE_UP4;
    const int is_up = g->op == KTQI_MOE_UP || g->op == KTQI_MOE_UP4 || g->op == KTQI_MOE_UP_RK;
    int dn_narrow = 0, dn_ep = 0;
    moe_dn_ks_flags(g, is_dn, 0, 0, &dn_narrow, &dn_ep);
    const int dn_ks = dn_narrow || dn_ep;
    if ((is_dn && !dn_ks) || g->K < 512) return 0;
    const int64_t mats = is_gu ? 2 : 1;
    const int64_t max_wgs = is_gu ? KTQI_MOE_KS_MAX_WGS_GU : (dn_ep ? KTQI_MOE_KS_MAX_WGS_EP : KTQI_MOE_KS_MAX_WGS);
    if (g->cb == KTQI_CB_CUB) {
        if (mode == KTQI_MOE_MODE_AUTO || mode == KTQI_MOE_MODE_F16)
            return KTQI_MOE_F16_KS_PART_BYTES(mats, max_wgs);
        return 0;
    }
    const int64_t W_moe = is_gu ? g->N / 2 : (is_up ? g->N : g->K);
    const int auto_f16_ok = (W_moe <= 512) || (W_moe >= 1024 ? (2 * g->n_expert < 512)
                                                             : (2 * g->n_expert < 128));
    if ((mode == KTQI_MOE_MODE_AUTO && (ksn_set || (auto_f16_ok && (W_moe <= 512 || dn_ks)))) ||
        (mode == KTQI_MOE_MODE_F16 && (ksn_set || dn_ks)))
        return KTQI_MOE_F16_KS_PART_BYTES(mats, max_wgs);
    if (mode == KTQI_MOE_MODE_AUTO || mode == KTQI_MOE_MODE_DOT)
        return KTQI_MOE_KS_PART_BYTES(mats, max_wgs);
    return 0;
}

static int64_t down_decode_max_T(const KtqiMoeGeom* g, int64_t T);

static int64_t region_bytes(const KtqiMoeGeom* g, int64_t T, int mode) {
    const int is_gu = g->op == KTQI_MOE_GATE_UP || g->op == KTQI_MOE_GATE_UP4;
    const int is_up = g->op == KTQI_MOE_UP || g->op == KTQI_MOE_UP4 || g->op == KTQI_MOE_UP_RK;
    const int is_dn = g->op == KTQI_MOE_DOWN || g->op == KTQI_MOE_DOWN4 ||
                      g->op == KTQI_MOE_DOWN_GATHER || g->op == KTQI_MOE_DN_RK ||
                      g->op == KTQI_MOE_DN_RKG;
    const int64_t mats = is_gu ? 2 : 1;
    const int64_t W_moe = is_gu ? g->N / 2 : (is_up ? g->N : g->K);
    const int64_t hidden = is_dn ? g->N : g->K;
    if (g->cb == KTQI_CB_CUB && mode == KTQI_MOE_MODE_AUTO) {
        const int64_t t_dec = down_decode_max_T(g, T);
        const int64_t f16_cap = (W_moe <= 512 && hidden >= 2560) ? 95 : (W_moe >= 1024 ? 511 : 127);
        const int64_t cap = t_dec > f16_cap ? t_dec : f16_cap;
        const int64_t tf = T < cap ? T : cap;
        const int64_t b_f16 = (is_dn && g->h_rot) ? 0 : tf * mats * g->K * 2;
        const int64_t b_i8 = T * mats * KTQI_A8_ROW_BYTES(g->K);
        const int64_t b = b_f16 > b_i8 ? b_f16 : b_i8;
        return (b + 255) / 256 * 256;
    }
    if (mode == KTQI_MOE_MODE_AUTO && W_moe <= 512) {
        const int64_t t_dot = (int64_t)KTQI_MOE_DOT_ROWS * g->n_expert;
        const int64_t T_f16 = hidden >= 2560 ? 95 : (t_dot > 127 ? t_dot : 127);
        const int64_t t_eff = T < T_f16 ? T : T_f16;
        const int64_t f16_b = (is_dn && g->h_rot) ? 0 : ((t_eff * mats * g->K * 2 + 255) / 256 * 256);
        const int64_t i8_b = (T * mats * KTQI_A8_ROW_BYTES(g->K) + 255) / 256 * 256;
        return f16_b > i8_b ? f16_b : i8_b;
    }
    if (mode == KTQI_MOE_MODE_DOT)
        return (T * mats * KTQI_MAD_ROW_BYTES(g->K) + 255) / 256 * 256;
    if (mode == KTQI_MOE_MODE_AUTO) {
        /* AUTO only uses dot_run when T <= KTQI_MOE_DOT_ROWS * n_expert and f16 when T < f16_cap; larger
         * passes always resolve to I8 (KTQI_A8_ROW_BYTES), avoiding a 4x dot_run over-reservation at high M. */
        const int64_t t_dot = (int64_t)KTQI_MOE_DOT_ROWS * g->n_expert;
        const int64_t td = T < t_dot ? T : t_dot;
        const int64_t f16_cap = W_moe >= 1024 ? 512 : 128;
        const int64_t tf = T < f16_cap ? T : f16_cap;
        const int64_t b_dot = td * mats * KTQI_MAD_ROW_BYTES(g->K);
        const int64_t b_f16 = (is_dn && g->h_rot) ? 0 : tf * mats * g->K * 2;
        const int64_t b_i8 = T * mats * KTQI_A8_ROW_BYTES(g->K);
        int64_t b = b_i8 > b_dot ? b_i8 : b_dot;
        if (b_f16 > b) b = b_f16;
        return (b + 255) / 256 * 256;
    }
    if (mode == KTQI_MOE_MODE_I8)
        return (T * mats * KTQI_A8_ROW_BYTES(g->K) + 255) / 256 * 256;
    if (mode == KTQI_MOE_MODE_F16 && is_dn && g->h_rot) return 0;
    return (T * mats * g->K * 2 + 255) / 256 * 256;
}
/* Upper bound on T where moe_auto_pick(W_moe=K, hidden=y_cols, T, n_expert, is_prefill) can return F16
 * (leaving down_h_a8 == 0 when AUTO + h_rot + h_a8). Returns 0 when AUTO/I8 is guaranteed for every T. */
static int64_t down_auto_f16_max_T(const KtqiMoeGeom* g) {
    if (g->K <= 512 && g->y_cols >= 2560) return 95;
    if (g->K >= 1024) {
        /* When form != prefill, n_expert >= 256, and top_k >= 2, every T <= 511 stays on rw=16
         * (rows <= 256 and T <= 2 * n_expert), so moe_auto_pick returns AUTO, never F16. */
        if (moe_env()->form != 2 && g->n_expert >= 256 && g->top_k >= 2 &&
            (511 + g->top_k - 1) / g->top_k <= 256)
            return 0;
        return 511;
    }
    return 127;
}
/* Largest T' <= T that still runs the decode form (rw == 16, !is_prefill) under form_rw().
 * Returns 0 when KTQI_MOE_FORM=prefill forces prefill for all T. */
static int64_t down_decode_max_T(const KtqiMoeGeom* g, int64_t T) {
    const int f = moe_env()->form;
    if (f == 1) return T;
    if (f == 2) return 0;
    const int64_t dec_tok = g->n_expert >= KTQI_MOE_SPARSE_EXPERTS
        ? KTQI_MOE_DEC_TOK_SPARSE : KTQI_MOE_DEC_TOK;
    int64_t cap = dec_tok * g->top_k;
    if (g->n_expert >= KTQI_MOE_SPARSE_EXPERTS) {
        const int64_t dens_cap = 2 * g->n_expert;
        const int64_t rows_cap = 256 * g->top_k;
        const int64_t dcap = dens_cap < rows_cap ? dens_cap : rows_cap;
        if (dcap > cap) cap = dcap;
    }
    return T < cap ? T : cap;
}
static int64_t scratch_bytes(const KtqiMoeGeom* g, int64_t T, const KtqiMoeInst* opt) {
    /* either form's unit table (the form is the launch's: its T) */
    const int is_gu = g->op == KTQI_MOE_GATE_UP || g->op == KTQI_MOE_GATE_UP4;
    const int is_dn = g->op == KTQI_MOE_DOWN || g->op == KTQI_MOE_DOWN4 || g->op == KTQI_MOE_DN_RK;
    const int pre_mt = is_gu ? KTQI_MOE_GU_MT : KTQI_MOE_MT;
    const int64_t u16 = g->op == KTQI_MOE_UP_RK
        ? ktqi_moe_rk_unit_bytes(T, g->n_expert, 16, g->y_cols / 128)
        : ktqi_moe_unit_bytes(T, g->n_expert, 16);
    const int64_t upre = g->op == KTQI_MOE_UP_RK
        ? ktqi_moe_rk_unit_bytes(T, g->n_expert, 16 * pre_mt, g->y_cols / 128)
        : ktqi_moe_unit_bytes(T, g->n_expert, 16 * pre_mt);
    if (g->op == KTQI_MOE_DOWN_GATHER || g->op == KTQI_MOE_DN_RKG) {
        if (g->cb == KTQI_CB_CUB && opt->mode == KTQI_MOE_MODE_F16) {
            const int64_t reg_b = region_bytes(g, T, KTQI_MOE_MODE_F16);
            return (u16 > upre ? u16 : upre) + reg_b + ktqi_moe_acc_bytes(g->M, g->y_cols) + ktqi_moe_ovf_bytes();
        }
        int64_t reg_b = region_bytes(g, T, g->cb == KTQI_CB_CUB ? opt->mode : KTQI_MOE_MODE_I8);
        if (g->h_rot && opt->h_a8) {
            const int64_t t_dec = down_decode_max_T(g, T);
            if (opt->mode == KTQI_MOE_MODE_I8) {
                reg_b = t_dec == 0 ? 0 : region_bytes(g, t_dec, KTQI_MOE_MODE_I8);
            } else if (opt->mode == KTQI_MOE_MODE_AUTO) {
                const int64_t f16_cap = down_auto_f16_max_T(g);
                const int64_t t_f16 = T < f16_cap ? T : f16_cap;
                const int64_t cap = t_dec > t_f16 ? t_dec : t_f16;
                reg_b = cap == 0 ? 0 : region_bytes(g, cap, KTQI_MOE_MODE_I8);
            }
        }
        return (u16 > upre ? u16 : upre) + reg_b + ktqi_moe_acc_bytes(g->M, g->y_cols) + ktqi_moe_ovf_bytes();
    }
    int64_t reg_b = region_bytes(g, T, opt->mode);
    if (is_dn && g->h_rot && opt->h_a8 &&
        (opt->mode == KTQI_MOE_MODE_AUTO || opt->mode == KTQI_MOE_MODE_I8)) {
        /* h_a8 applies to I8 prefill only; reserve prep scratch for decode rows (!is_prefill). */
        const int64_t t_dec = down_decode_max_T(g, T);
        reg_b = t_dec == 0 ? 0 : region_bytes(g, t_dec, opt->mode);
    }
    return (u16 > upre ? u16 : upre) + reg_b + ks_scratch_bytes(g, opt->mode, opt->ksn_set);
}
static int dnrkg_geom_parse(const RadParam* p, int n_p, KtqiMoeGeom* g) {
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
static int64_t op_scratch(const RadArgs* a, int op) {
    KtqiMoeGeom g;
    const int rc = op == KTQI_MOE_DN_RKG
        ? dnrkg_geom_parse(a->p, a->n_p, &g)
        : ktqi_moe_geom_parse(op, a->p, a->n_p, &g);
    if (rc != RAD_OK) return -1;
    KtqiMoeInst opt;
    moe_resolve_opts(a, &opt);
    return scratch_bytes(&g, g.M * g.top_k, &opt);
}
int64_t ktqi_moe_gu_scratch(const RadArgs* a) { return op_scratch(a, KTQI_MOE_GATE_UP); }
int64_t ktqi_moe_dn_scratch(const RadArgs* a) { return op_scratch(a, KTQI_MOE_DOWN); }
int64_t ktqi_moe_up_scratch(const RadArgs* a) { return op_scratch(a, KTQI_MOE_UP); }
int64_t ktqi_moe_gu4_scratch(const RadArgs* a) { return op_scratch(a, KTQI_MOE_GATE_UP4); }
int64_t ktqi_moe_dn4_scratch(const RadArgs* a) { return op_scratch(a, KTQI_MOE_DOWN4); }
int64_t ktqi_moe_up4_scratch(const RadArgs* a) { return op_scratch(a, KTQI_MOE_UP4); }
int64_t ktqi_moe_dng_scratch(const RadArgs* a) { return op_scratch(a, KTQI_MOE_DOWN_GATHER); }
int64_t ktqi_moe_uprk_scratch(const RadArgs* a) { return op_scratch(a, KTQI_MOE_UP_RK); }
int64_t ktqi_moe_dnrk_scratch(const RadArgs* a) { return op_scratch(a, KTQI_MOE_DN_RK); }
int64_t ktqi_moe_dnrkg_scratch(const RadArgs* a) { return op_scratch(a, KTQI_MOE_DN_RKG); }

/* One table: `need` entries of plane p of an [N, K] weight as the layout hooks store it. *s0: 0 for the pointer table,
 * else the stacked form's bytes an entry. */
static int table(const RadTensor* t, int p, int64_t N, int64_t K, int64_t y_cols, int m, int64_t need, uint32_t* s0) {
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
    const int64_t sb = t->stride[0] * (rec ? 4 : 2);
    if (sb < 0 || sb > 0xFFFFFFFFLL) return RAD_E_UNSUPPORTED;
    *s0 = (uint32_t)sb;
    const size_t align = rec ? 4 : (p == KTQI_MP_SVH ? 16 : 8);
    if (t->stride[0] != 0) {   /* the stacked form's entries: the alignment the kernels read at */
        if (!rad_ptr_aligned(t->data, align) || sb % (int64_t)align) return RAD_E_ALIGN;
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
    const int gate_up = op == KTQI_MOE_GATE_UP || op == KTQI_MOE_GATE_UP4;
    const int is_up = op == KTQI_MOE_UP || op == KTQI_MOE_UP4;
    const int is_dn = op == KTQI_MOE_DOWN || op == KTQI_MOE_DOWN4;
    const int mod4 = op == KTQI_MOE_GATE_UP4 || op == KTQI_MOE_DOWN4 || op == KTQI_MOE_UP4;
    const int tok_in = gate_up || is_up;
    const RadTensor* x = rad_arg_in(a, at->x);
    const RadTensor* y = rad_arg_in(a, at->y);
    const RadTensor* ts = rad_arg_in(a, at->sorted);
    const RadTensor* to = rad_arg_in(a, at->offset);
    const RadTensor* tab[4][KTQI_MP_N];
    if (!x || !y || !ts || !to) return RAD_E_INVAL;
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
    if (!mod4 && n_odd != 0 && n_odd != n_want) return RAD_E_INVAL;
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
    if (T < 1 || xrows < 1 || T > 0x7FFFFFFF / 2 || xrows > 0x7FFFFFFF) return RAD_E_SHAPE;
    if (rad_tensor_lastdim(y) != g.y_cols || rad_tensor_lastdim(x) < g.K) return RAD_E_SHAPE;
    if (rad_tensor_numel(ts) < T || rad_tensor_numel(to) < g.n_expert + 1) return RAD_E_SHAPE;
    if (!tok_in && xrows < T) return RAD_E_SHAPE;
    if (!rad_ptr_aligned(x->data, 8) || (xp * 2) % 8) return RAD_E_ALIGN;
    if (!rad_ptr_aligned(y->data, 16) || (yp * 2) % 16) return RAD_E_ALIGN;
    if (!rad_ptr_aligned(ts->data, 4) || !rad_ptr_aligned(to->data, 4)) return RAD_E_ALIGN;

    memset(q, 0, sizeof *q);
    Ktqr4dGemm* d = &q->q.g;
    for (int c = 0; c < 4; ++c) {
        const int cs = c < n_class ? c : 0;
        Ktqr4dCls* k = &d->cls[c];
        const int64_t Nc = g.N_q[cs], Kc = g.K_q[cs], yc = gate_up ? Nc / 2 : Nc;
        const int64_t need = ktqi_moe_class_entries(g.n_expert, n_class, cs);
        const void** ptr[KTQI_MP_N] = { &k->codes, &k->suh, &k->suh1, &k->svh, &k->dn_suh };
        uint32_t* s0[KTQI_MP_N] = { &k->codes_s0, &k->suh_s0, &k->suh1_s0, &k->svh_s0, &k->dn_suh_s0 };
        for (int p = 0; p < KTQI_MP_N; ++p) {
            const RadTensor* t = tab[cs][p];
            if (!t || (p == KTQI_MP_DN_SUH && !g.h_rot) || need == 0) continue;   /* a class of no experts: never read */
            rc = table(t, p, Nc, Kc, yc, g.m, need, s0[p]);
            if (rc != RAD_OK) return rc;
            *ptr[p] = t->data;
        }
        k->rows = (int32_t)Nc;
        k->cols = (int32_t)Kc;
    }
    KtqiMoeInst opt;
    moe_resolve_opts(a, &opt);
    const int raw_mode = opt.mode;
    if (g.cb == KTQI_CB_CUB && raw_mode == KTQI_MOE_MODE_DOT)
        return RAD_E_UNSUPPORTED;
    const int64_t W_moe = gate_up ? g.N / 2 : (is_up ? g.N : g.K);
    const int64_t hidden = is_dn ? g.N : g.K;
    int rw = form_rw(T, g.top_k, g.n_expert, gate_up);
    const int is_prefill = rw != 16;
    const int prod_mode = raw_mode == KTQI_MOE_MODE_AUTO
                        ? (g.cb == KTQI_CB_CUB
                               ? moe_cub_auto_pick(W_moe, hidden, T, g.n_expert, is_prefill)
                               : moe_auto_pick(W_moe, hidden, T, g.n_expert, is_prefill))
                        : raw_mode;
    int mode = prod_mode;
    /* Decode down with pre-rotated F16 h (h_rot=1) on high-expert sparse MoE (E >= 256):
     * F16 WMMA skips prep and reads h in place, beating AUTO/dot_run by 8-25% for W_moe <= 4096
     * (Flash-422B TP4 W=1792 / TP8 W=896, Nano-95B TP1 W=4096 / TP2 W=2048 / TP4 W=1024, T<=80).
     * h_a8 is decoupled to I8 prefill only, so KTQI_MOE_H_A8=1 never blocks this decode win. */
    if (raw_mode == KTQI_MOE_MODE_AUTO && mode == KTQI_MOE_MODE_AUTO &&
        is_dn && g.h_rot && !is_prefill && g.n_expert >= 256) {
        const int64_t f16_dn_max_T = W_moe <= 4096 ? 80 : 0;
        if (T <= f16_dn_max_T) mode = KTQI_MOE_MODE_F16;
    }
    /* The Radiance Builder sizes scratch before init() delivers plugin-options. If YAML overrode moe-mode to
     * DOT or F16 on an arena sized for AUTO I8 prefill, fall back to I8 when the arena cannot fit DOT/F16. */
    if (a->instance && ((const KtqiMoeInst*)a->instance)->mode_set &&
        (mode == KTQI_MOE_MODE_DOT || mode == KTQI_MOE_MODE_F16) && a->scratch) {
        const int64_t ub_try = ktqi_moe_unit_bytes(T, g.n_expert, rw);
        const int64_t reg_try = region_bytes(&g, T, mode);
        const int64_t i8_reg = region_bytes(&g, T, KTQI_MOE_MODE_I8);
        if (a->scratch_bytes < ub_try + reg_try && a->scratch_bytes >= ub_try + i8_reg)
            mode = KTQI_MOE_MODE_I8;
    }
    const int can_dot = mode == KTQI_MOE_MODE_AUTO || mode == KTQI_MOE_MODE_DOT;
    const int64_t mats = gate_up ? 2 : 1;
    /* the int8 tile alone: wide rw=64 tiles when T >= moe-i8-wide-mult * n_expert (default 16;
     * 0 or KTQI_MOE_I8_WIDE=0 disables). For down (MATS=1, !up), switch to BM=128 (rw=128, NPW=1, MT=8)
     * when min_cols >= 768, T >= bm128_mult * n_expert (default 64; KTQI_MOE_BM128_MULT=0 disables),
     * and unchained. For up (MATS=1, RELU2), auto-select rw=96 (CBG=2 NPW=2 MT=6 when ncb is even, else
     * NPW=1 MT=6) when E >= 256 and T/E is in [65, 105]; explicit KTQI_MOE_UP_RW=64|96|128 overrides. */
    const int chain = rad_param_geti(a->p, a->n_p, "chain", 0) != 0;
    const int64_t M_est = (T + g.top_k - 1) / g.top_k;
    if (is_prefill && mode == KTQI_MOE_MODE_I8 && opt.i8_wide_mult > 0 &&
        T >= (int64_t)opt.i8_wide_mult * g.n_expert) {
        rw = ktqi_moe_rw_i8(gate_up);
        int64_t min_cols = g.K;
        for (int c = 0; c < n_class; ++c)
            if (g.K_q[c] < min_cols) min_cols = g.K_q[c];
        const int allow_wide_rw = !(chain && M_est <= KTQI_MOE_CHAIN_MAX_M);
        if (!gate_up && !is_up && min_cols >= 768 && opt.bm128_mult > 0 && g.n_expert > 0 &&
            T >= (int64_t)opt.bm128_mult * g.n_expert && allow_wide_rw) {
            rw = ktqi_moe_rw_i8_bm128();
        } else if (is_up && allow_wide_rw) {
            if (opt.up_rw == 96) rw = ktqi_moe_rw_i8_up_mt6();
            else if (opt.up_rw == 128) rw = ktqi_moe_rw_i8_bm128();
            else if (opt.up_rw == 0 && g.n_expert >= 256 &&
                     T >= 65 * g.n_expert && T <= 105 * g.n_expert)
                rw = ktqi_moe_rw_i8_up_mt6();
        }
    }
    const int64_t max_u = ktqi_moe_max_units(T, g.n_expert, rw);
    int dn_narrow = 0, dn_ep = 0;
    moe_dn_ks_flags(&g, is_dn, M_est, 1, &dn_narrow, &dn_ep);
    const int allow_dn_ks = dn_narrow || dn_ep;
    /* In explicit F16 mode, keep unsplit unless ksn is overridden so decode==prefill stays bit-exact. */
    const int allow_f16_ks = (mode == KTQI_MOE_MODE_F16) &&
        ((raw_mode == KTQI_MOE_MODE_AUTO && (W_moe <= 512 || allow_dn_ks || g.cb == KTQI_CB_CUB)) || opt.ksn_set);
    const int ep_world = a->world_size > 1 ? a->world_size : (opt.world_size > 1 ? opt.world_size : 1);
    int ksn = ((tok_in || allow_dn_ks) && rw == 16 && (can_dot || allow_f16_ks))
                  ? moe_ks_slices_opt(g.y_cols / 128, max_u, g.K, (int)mats, opt.ksn_set, opt.ksn_val,
                                      dn_narrow, dn_ep, ep_world)
                  : 1;
    /* Decouple compact a8g128 h buffer to I8 prefill only so decode stays on F16 h across both
     * producer (gate_up/up) and consumer (down/down_gather) at every T. Require prod_mode == I8
     * so producer and consumer never disagree if an explicit DOT/F16 override clamps to I8. */
    const int h_a8 = opt.h_a8 && g.h_rot && is_prefill && prod_mode == KTQI_MOE_MODE_I8 && mode == KTQI_MOE_MODE_I8;
    const int down_h_a8 = h_a8 && is_dn;
    const int64_t ub = ktqi_moe_unit_bytes(T, g.n_expert, rw);
    const int64_t reg_b = down_h_a8 ? 0 : region_bytes(&g, T, mode);
    int64_t part_b = ksn > 1
        ? (mode == KTQI_MOE_MODE_F16 ? KTQI_MOE_F16_KS_PART_BYTES(mats, (g.y_cols / 128) * max_u * ksn)
                                     : KTQI_MOE_KS_PART_BYTES(mats, (g.y_cols / 128) * max_u * ksn))
        : 0;
    while (ksn > 1 && a->scratch && a->scratch_bytes < ub + reg_b + part_b) {
        ksn /= 2;
        part_b = ksn > 1
            ? (mode == KTQI_MOE_MODE_F16 ? KTQI_MOE_F16_KS_PART_BYTES(mats, (g.y_cols / 128) * max_u * ksn)
                                         : KTQI_MOE_KS_PART_BYTES(mats, (g.y_cols / 128) * max_u * ksn))
            : 0;
    }
    const int64_t need = ub + reg_b + part_b;
    if (!a->scratch || a->scratch_bytes < need) return RAD_E_SCRATCH;
    if (!rad_ptr_aligned(a->scratch, 256)) return RAD_E_ALIGN;
    q->units = (int32_t*)a->scratch;
    q->gate_up = gate_up;
    q->up = is_up;
    q->rw = rw;
    q->max_units = (int32_t)max_u;
    q->rot = !(is_dn && g.h_rot);
    q->inv_k = g.top_k > 1 ? (uint32_t)(((1ull << 32) + (uint32_t)g.top_k - 1u) / (uint32_t)g.top_k) : 0u;
    q->moe_mode = mode;
    q->h_a8 = down_h_a8;
    /* Keep SSUH generation in coherent device-readable memory (not kernarg ew_pitch byte 504)
     * so graph-captured prefill passes (e.g. M=4096) never mutate kernargs across rad_plugin_freed(). */
    q->ew_f32 = (tok_in && opt.shared_suh && mode == KTQI_MOE_MODE_I8 && rw != 16 &&
                 M_est > KTQI_MOE_CHAIN_MAX_M &&
                 (int64_t)xrows * KTQI_A8_ROW_BYTES(g.K) <= reg_b)
                    ? 1
                    : 0;
    q->ew_pitch = 0;
    q->ew = NULL;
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
        if (T * xrs >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;   /* buffer_rsrc num_records is 0x7fffffff */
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
    /* h_rot == 3 skips MAD byte-sum biases in epilogue_block when down runs pure I8 prefill. */
    d->h_rot = tok_in ? (h_a8 ? 3 : g.h_rot) : 0;
    d->limit = (gate_up || is_up) ? g.limit : 0.0f;   /* 0: the epilogue clips nothing */
    d->glu = gate_up ? g.glu : 0;
    q->q.m = g.m;
    q->q.cb = g.cb;
    q->q.ksn = ksn;
    q->q.part = ksn > 1 ? (float*)((char*)a->scratch + ub + reg_b) : 0;
    q->chain = chain;
    q->one_row_dot2 = moe_one_row_dot2(is_dn, mode, rw, g.K, g.N, g.n_expert, T);
    return RAD_OK;
}

static int fill_dng(const RadArgs* a, KtqiMoe* q, KtqiMoeFinalize* fin) {
    KtqiMoeGeom g;
    const KtqiMoePos* at = ktqi_moe_positions(KTQI_MOE_DOWN_GATHER);
    int rc = ktqi_moe_geom_parse(KTQI_MOE_DOWN_GATHER, a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    if (a->n_t < KTQI_DNG_EW + 1) return RAD_E_INVAL;
    const RadTensor* x   = rad_arg_in(a, KTQI_DNG_H);
    const RadTensor* ts  = rad_arg_in(a, KTQI_DNG_SORTED);
    const RadTensor* to  = rad_arg_in(a, KTQI_DNG_OFFSET);
    const RadTensor* ew  = rad_arg_in(a, KTQI_DNG_EW);
    const RadTensor* y   = a->n_t > KTQI_DNG_Y ? rad_arg_in(a, KTQI_DNG_Y) : 0;
    const RadTensor* sh  = a->n_t > KTQI_DNG_SH ? rad_arg_in(a, KTQI_DNG_SH) : 0;
    const RadTensor* sg  = a->n_t > KTQI_DNG_SG ? rad_arg_in(a, KTQI_DNG_SG) : 0;
    const RadTensor* inj = a->n_t > KTQI_DNG_INJ ? rad_arg_in(a, KTQI_DNG_INJ) : 0;
    const RadTensor* hch = a->n_t > KTQI_DNG_HC_H ? rad_arg_in(a, KTQI_DNG_HC_H) : 0;
    if (!x || !ts || !to || !ew) return RAD_E_INVAL;
    if (!y && !(g.hc > 0 && inj && hch)) return RAD_E_INVAL;
    if ((sh != 0) != (sg != 0)) return RAD_E_INVAL;
    if (g.hc > 0 && (!inj || !hch)) return RAD_E_INVAL;
    if (g.hc == 0 && (inj || hch)) return RAD_E_INVAL;

    const RadTensor* tab[2][KTQI_MP_N];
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

    if (x->dtype != RAD_F16 || ts->dtype != RAD_I32 || to->dtype != RAD_I32) return RAD_E_DTYPE;
    if (ew->dtype != RAD_F32 && ew->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (y && y->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (sh && (sh->dtype != RAD_BF16 || sg->dtype != RAD_BF16)) return RAD_E_DTYPE;
    if (inj && (inj->dtype != RAD_BF16 || hch->dtype != RAD_BF16)) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(ts) || !rad_tensor_is_contiguous(to)) return RAD_E_STRIDE;
    if (x->rank < 2 || ew->rank < 2 || x->stride[x->rank - 1] != 1 || ew->stride[ew->rank - 1] != 1) return RAD_E_STRIDE;

    const int64_t M = rad_tensor_rows(ew);
    const int64_t T = M * g.top_k;
    const int64_t xrows = rad_tensor_rows(x);
    const int64_t xp = rad_tensor_row_pitch(x);
    const int64_t ewp = rad_tensor_row_pitch(ew);
    if (M < 1 || M > 0x7FFFFFFF || T < 1 || T > 0x7FFFFFFF / 2 || xrows < T || ewp > 0x7FFFFFFF) return RAD_E_SHAPE;
    if (rad_tensor_lastdim(x) < g.K || rad_tensor_lastdim(ew) < g.top_k) return RAD_E_SHAPE;
    if (rad_tensor_numel(ts) < T || rad_tensor_numel(to) < g.n_expert + 1) return RAD_E_SHAPE;
    if (!rad_ptr_aligned(x->data, 8) || (xp * 2) % 8 || !rad_ptr_aligned(ts->data, 4) || !rad_ptr_aligned(to->data, 4))
        return RAD_E_ALIGN;

    int64_t yp = 0, shp = 0, sgp = 0, injp = 0, hcp = 0;
    if (y) {
        if (y->rank < 2 || y->stride[y->rank - 1] != 1) return RAD_E_STRIDE;
        if (rad_tensor_rows(y) < M || rad_tensor_lastdim(y) != g.y_cols) return RAD_E_SHAPE;
        yp = rad_tensor_row_pitch(y);
        if (!rad_ptr_aligned(y->data, 16) || (yp * 2) % 16) return RAD_E_ALIGN;
    }
    if (sh) {
        if (sh->rank < 2 || sh->stride[sh->rank - 1] != 1 || sg->rank < 1 || sg->stride[sg->rank - 1] != 1)
            return RAD_E_STRIDE;
        const int64_t sg_rows = sg->rank >= 2 ? rad_tensor_rows(sg) : sg->shape[0];
        if (rad_tensor_rows(sh) < M || rad_tensor_lastdim(sh) != g.y_cols || sg_rows < M) return RAD_E_SHAPE;
        shp = rad_tensor_row_pitch(sh);
        sgp = sg->rank >= 2 ? rad_tensor_row_pitch(sg) : 1;
        if (!rad_ptr_aligned(sh->data, 16) || (shp * 2) % 16) return RAD_E_ALIGN;
    }
    if (inj) {
        if (inj->rank < 2 || inj->stride[inj->rank - 1] != 1 || hch->rank < 2 || hch->stride[hch->rank - 1] != 1)
            return RAD_E_STRIDE;
        if (rad_tensor_rows(inj) < M || rad_tensor_lastdim(inj) < g.hc ||
            rad_tensor_rows(hch) < M || rad_tensor_lastdim(hch) != (int64_t)g.hc * g.y_cols)
            return RAD_E_SHAPE;
        injp = rad_tensor_row_pitch(inj);
        hcp = rad_tensor_row_pitch(hch);
        if (!rad_ptr_aligned(hch->data, 16) || (hcp * 2) % 16) return RAD_E_ALIGN;
    }

    memset(q, 0, sizeof *q);
    memset(fin, 0, sizeof *fin);
    Ktqr4dGemm* d = &q->q.g;
    for (int c = 0; c < 4; ++c) {
        const int cs = c < n_class ? c : 0;
        Ktqr4dCls* k = &d->cls[c];
        const int64_t need = ktqi_moe_class_entries(g.n_expert, n_class, cs);
        const void** ptr[KTQI_MP_N] = { &k->codes, &k->suh, &k->suh1, &k->svh, &k->dn_suh };
        uint32_t* s0[KTQI_MP_N] = { &k->codes_s0, &k->suh_s0, &k->suh1_s0, &k->svh_s0, &k->dn_suh_s0 };
        for (int p = 0; p < KTQI_MP_N; ++p) {
            const RadTensor* t = tab[cs][p];
            if (!t || p == KTQI_MP_DN_SUH || need == 0) continue;
            rc = table(t, p, g.N, g.K, g.y_cols, g.m, need, s0[p]);
            if (rc != RAD_OK) return rc;
            *ptr[p] = t->data;
        }
        k->rows = (int32_t)g.N;
        k->cols = (int32_t)g.K;
    }

    KtqiMoeInst opt;
    moe_resolve_opts(a, &opt);
    const int is_cub = g.cb == KTQI_CB_CUB;
    if (is_cub && opt.mode == KTQI_MOE_MODE_DOT)
        return RAD_E_UNSUPPORTED;
    int rw = form_rw(T, g.top_k, g.n_expert, 0);
    const int is_prefill = rw != 16;
    const int raw_mode = opt.mode;
    const int dng_mode = is_cub
                       ? ((raw_mode == KTQI_MOE_MODE_I8 || (raw_mode == KTQI_MOE_MODE_AUTO && is_prefill))
                              ? KTQI_MOE_MODE_I8
                              : KTQI_MOE_MODE_F16)
                       : KTQI_MOE_MODE_I8;
    if (dng_mode == KTQI_MOE_MODE_I8 && is_prefill && opt.i8_wide_mult > 0 && T >= (int64_t)opt.i8_wide_mult * g.n_expert) {
        rw = ktqi_moe_rw_i8(0);
        if (g.K >= 768 && opt.bm128_mult > 0 && g.n_expert > 0 &&
            T >= (int64_t)opt.bm128_mult * g.n_expert)
            rw = ktqi_moe_rw_i8_bm128();
    }
    const int64_t max_u = ktqi_moe_max_units(T, g.n_expert, rw);
    /* Match fill()'s producer mode resolution: gate_up / up only wrote compact a8g128 into h
     * during I8 prefill (never on decode, F16, or DOT). */
    const int prod_mode = raw_mode == KTQI_MOE_MODE_AUTO
                        ? (is_cub ? moe_cub_auto_pick(g.K, g.y_cols, T, g.n_expert, is_prefill)
                                  : moe_auto_pick(g.K, g.y_cols, T, g.n_expert, is_prefill))
                        : raw_mode;
    const int down_h_a8 = opt.h_a8 && g.h_rot && is_prefill && prod_mode == KTQI_MOE_MODE_I8 && dng_mode == KTQI_MOE_MODE_I8;
    const int64_t ub = ktqi_moe_unit_bytes(T, g.n_expert, rw);
    const int64_t reg_b = down_h_a8 ? 0 : region_bytes(&g, T, dng_mode);
    const int64_t acc_b = ktqi_moe_acc_bytes(M, g.y_cols);
    const int64_t ovf_b = ktqi_moe_ovf_bytes();
    const int64_t need = ub + reg_b + acc_b + ovf_b;
    if (!a->scratch || a->scratch_bytes < need) return RAD_E_SCRATCH;
    if (!rad_ptr_aligned(a->scratch, 256)) return RAD_E_ALIGN;

    int32_t* const acc_i32 = (int32_t*)((char*)a->scratch + ub + reg_b);
    void* const ovf = (void*)((char*)a->scratch + ub + reg_b + acc_b);

    q->units = (int32_t*)a->scratch;
    q->gate_up = 0;
    q->up = 0;
    q->rw = rw;
    q->max_units = (int32_t)max_u;
    q->rot = !g.h_rot;
    q->inv_k = g.top_k > 1 ? (uint32_t)(((1ull << 32) + (uint32_t)g.top_k - 1u) / (uint32_t)g.top_k) : 0u;
    q->moe_mode = dng_mode;
    q->h_a8 = down_h_a8;

    d->x = x->data;
    d->y = y ? y->data : (void*)acc_i32;
    d->sorted = (const int32_t*)ts->data;
    d->off = (const int32_t*)to->data;
    d->x_pitch = xp;
    d->y_pitch = y ? yp : g.y_cols;
    if (dng_mode == KTQI_MOE_MODE_F16) {
        if (q->rot) {
            const int64_t xrs = g.K * 2;
            if (xrs > 0xFFFFFFFFLL) return RAD_E_UNSUPPORTED;
            q->xr_stride = (uint32_t)xrs;
            d->xr = (char*)a->scratch + ub;
            d->xr_pitch = g.K;
            if ((int64_t)T * d->xr_pitch * 2 + 4 * g.K >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;
        } else {
            const int64_t xrs = xp * 2;
            q->xr_stride = xrs <= 0xFFFFFFFFLL ? (uint32_t)xrs : 0u;
            d->xr = (void*)x->data;
            d->xr_pitch = xp;
            if ((int64_t)T * d->xr_pitch * 2 + 4 * g.K >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;
        }
    } else if (down_h_a8) {
        if (!rad_ptr_aligned(x->data, 16) || (xp * 2) % 16) return RAD_E_ALIGN;
        const int64_t xrs = xp * 2;
        if (xrs <= 0 || xrs > 0xFFFFFFFFLL) return RAD_E_UNSUPPORTED;
        if (T * xrs >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;   /* buffer_rsrc num_records is 0x7fffffff */
        q->xr_stride = (uint32_t)xrs;
        d->xr = (void*)x->data;
        d->xr_pitch = xp;
    } else {
        const int64_t xrs = KTQI_A8_ROW_BYTES(g.K);
        q->xr_stride = (uint32_t)xrs;
        d->xr = (char*)a->scratch + ub;
        d->xr_pitch = xrs / 2;
        if (T * xrs >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;
    }
    d->T = (int32_t)T;
    d->n_tok = (int32_t)xrows;
    d->n_expert = (int32_t)g.n_expert;
    d->top_k = (int32_t)g.top_k;
    d->n_class = n_class;
    d->y_cols = (int32_t)g.y_cols;
    d->x_bf16 = 0;
    d->y_dt = 0;
    d->sk = 1;
    d->chunk = 16;
    d->nslot = q->max_units;
    d->h_rot = 0;
    d->limit = 0.0f;
    d->glu = 0;
    q->q.m = g.m;
    q->q.cb = g.cb;
    q->q.ksn = 1;
    q->q.kctr = (unsigned*)acc_i32;
    q->q.part = (float*)ovf;
    q->acc_gather = 1;
    q->ew_f32 = ew->dtype == RAD_F32 ? 1 : 0;
    q->ew = ew->data;
    q->ew_pitch = (int32_t)ewp;
    q->M_tok = (int32_t)M;
    q->chain = 0;

    fin->acc_i32 = acc_i32;
    fin->ovf = ovf;
    fin->sh = sh ? (const uint16_t*)sh->data : 0;
    fin->sg = sg ? (const uint16_t*)sg->data : 0;
    fin->y = y ? (uint16_t*)y->data : 0;
    fin->inj = inj ? (const uint16_t*)inj->data : 0;
    fin->hc_h = hch ? (uint16_t*)hch->data : 0;
    fin->sh_pitch = shp;
    fin->sg_pitch = sgp;
    fin->y_pitch = yp;
    fin->inj_pitch = injp;
    fin->hc_pitch = hcp;
    fin->M = (int32_t)M;
    fin->N = (int32_t)g.y_cols;
    fin->hc = g.hc;
    fin->sig = g.sig;
    return RAD_OK;
}

static int check_rk_blob_dev(const RadTensor* t, int expect_m) {
    if (!t || !t->data) return RAD_E_INVAL;
    if (t->dtype != RAD_U32 && t->dtype != RAD_U8) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(t)) return RAD_E_STRIDE;
    if (!rad_ptr_aligned(t->data, KTQI_RK_ALIGN)) return RAD_E_ALIGN;
    const int64_t eb = (t->dtype == RAD_U32) ? 4 : 1;
    if (rad_tensor_numel(t) * eb < (int64_t)sizeof(KtqiRkHeader)) return RAD_E_SHAPE;
    if (t->rank == 3) {
        if (expect_m > 0) {
            if (t->shape[0] != expect_m) return RAD_E_DTYPE;
        } else {
            if (t->shape[0] < 2 || t->shape[0] > 128 || (t->shape[0] % 2) != 0) return RAD_E_DTYPE;
        }
    }
    return RAD_OK;
}

static int fill_rk(const RadArgs* a, int op, KtqiMoe* q) {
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
    if (T < 1 || xrows < 1 || T > 0x7FFFFFFF / 2 || xrows > 0x7FFFFFFF) return RAD_E_SHAPE;
    if (is_up ? (rad_tensor_lastdim(y) < g.y_cols) : (rad_tensor_lastdim(y) != g.y_cols)) return RAD_E_SHAPE;
    if (rad_tensor_lastdim(x) < g.K) return RAD_E_SHAPE;
    if (rad_tensor_numel(ts) < T || rad_tensor_numel(to) < g.n_expert + 1) return RAD_E_SHAPE;
    if (is_dn && xrows < T) return RAD_E_SHAPE;
    if (!rad_ptr_aligned(x->data, 8) || (xp * 2) % 8) return RAD_E_ALIGN;
    if (!rad_ptr_aligned(y->data, 16) || (yp * 2) % 16) return RAD_E_ALIGN;
    if (!rad_ptr_aligned(ts->data, 4) || !rad_ptr_aligned(to->data, 4)) return RAD_E_ALIGN;

    const void* up_ptrs[8] = { 0 };
    const void* dn_ptrs[8] = { 0 };
    for (int ci = 0; ci < g.n_chunks; ++ci) {
        if (is_up) {
            const RadTensor* tu = rad_arg_in(a, KTQI_UPRK_UP(ci));
            rc = check_rk_blob_dev(tu, g.m);
            if (rc != RAD_OK) return rc;
            up_ptrs[ci] = tu->data;
            if (g.h_rot) {
                const RadTensor* td = rad_arg_in(a, KTQI_UPRK_DN(ci));
                rc = check_rk_blob_dev(td, 0);
                if (rc != RAD_OK) return rc;
                dn_ptrs[ci] = td->data;
            }
        } else {
            const RadTensor* td = rad_arg_in(a, KTQI_DNRK_DN0 + ci);
            rc = check_rk_blob_dev(td, g.m);
            if (rc != RAD_OK) return rc;
            dn_ptrs[ci] = td->data;
        }
    }

    memset(q, 0, sizeof *q);
    Ktqr4dGemm* d = &q->q.g;
    for (int ci = 0; ci < 8; ++ci) {
        d->rk.up_blob[ci] = up_ptrs[ci];
        d->rk.dn_blob[ci] = dn_ptrs[ci];
    }
    d->rk.n_chunks  = g.n_chunks;
    d->rk.chunk_exp = (int32_t)g.chunk_exp;
    d->rk.fixed_dim = (int32_t)(is_up ? g.K : g.N);
    d->rk.max_W     = (int32_t)(is_up ? g.N : g.K);
    d->rk.is_up_rk  = is_up ? 1 : 0;
    d->rk.cb_step   = 0;

    KtqiMoeInst opt;
    moe_resolve_opts(a, &opt);
    const int raw_mode = opt.mode;
    if (g.cb == KTQI_CB_CUB && raw_mode == KTQI_MOE_MODE_DOT)
        return RAD_E_UNSUPPORTED;
    const int64_t W_moe = is_up ? g.N : g.K;
    const int64_t hidden = is_dn ? g.N : g.K;
    int rw = form_rw(T, g.top_k, g.n_expert, 0);
    const int is_prefill = rw != 16;
    const int prod_mode = raw_mode == KTQI_MOE_MODE_AUTO
                        ? (g.cb == KTQI_CB_CUB
                               ? moe_cub_auto_pick(W_moe, hidden, T, g.n_expert, is_prefill)
                               : moe_auto_pick(W_moe, hidden, T, g.n_expert, is_prefill))
                        : raw_mode;
    int mode = prod_mode;
    /* Decode down_ragged with pre-rotated h (h_rot=1): zero-prep F16 WMMA reads b_xih in place
     * without a prep launch or scratch write for T <= 80 (covers M=1..8, spec=4 M=5/T=50). */
    if (raw_mode == KTQI_MOE_MODE_AUTO && is_dn && g.h_rot && !is_prefill && T <= 80) {
        mode = KTQI_MOE_MODE_F16;
    }
    if (a->instance && ((const KtqiMoeInst*)a->instance)->mode_set &&
        (mode == KTQI_MOE_MODE_DOT || mode == KTQI_MOE_MODE_F16) && a->scratch) {
        const int64_t ub_try = is_up
            ? ktqi_moe_rk_unit_bytes(T, g.n_expert, rw, g.y_cols / 128)
            : ktqi_moe_unit_bytes(T, g.n_expert, rw);
        const int64_t reg_try = region_bytes(&g, T, mode);
        const int64_t i8_reg = region_bytes(&g, T, KTQI_MOE_MODE_I8);
        if (a->scratch_bytes < ub_try + reg_try && a->scratch_bytes >= ub_try + i8_reg)
            mode = KTQI_MOE_MODE_I8;
    }
    const int can_dot = mode == KTQI_MOE_MODE_AUTO || mode == KTQI_MOE_MODE_DOT;
    const int chain = rad_param_geti(a->p, a->n_p, "chain", 0) != 0;
    const int64_t M_est = (T + g.top_k - 1) / g.top_k;
    const int allow_wide_rw = !(chain && M_est <= KTQI_CHAIN_MAX_M);
    if (is_prefill && mode == KTQI_MOE_MODE_I8 && opt.i8_wide_mult > 0 &&
        T >= (int64_t)opt.i8_wide_mult * g.n_expert) {
        rw = ktqi_moe_rw_i8(0);
        if (is_dn && g.K >= 768 && opt.bm128_mult > 0 && g.n_expert > 0 &&
            T >= (int64_t)opt.bm128_mult * g.n_expert && allow_wide_rw) {
            rw = ktqi_moe_rw_i8_bm128();
        } else if (is_up && allow_wide_rw) {
            if (opt.up_rw == 96) rw = ktqi_moe_rw_i8_up_mt6();
            else if (opt.up_rw == 128) rw = ktqi_moe_rw_i8_bm128();
            else if (opt.up_rw == 0 && g.n_expert >= 256 &&
                     T >= 65 * g.n_expert && T <= 105 * g.n_expert)
                rw = ktqi_moe_rw_i8_up_mt6();
        }
    }
    const int64_t max_u = ktqi_moe_max_units(T, g.n_expert, rw);
    int dn_narrow = 0, dn_ep = 0;
    moe_dn_ks_flags(&g, is_dn, M_est, 1, &dn_narrow, &dn_ep);
    const int allow_dn_ks = dn_narrow || dn_ep;
    const int allow_f16_ks = (mode == KTQI_MOE_MODE_F16) &&
        ((raw_mode == KTQI_MOE_MODE_AUTO && (W_moe <= 512 || allow_dn_ks || g.cb == KTQI_CB_CUB)) || opt.ksn_set);
    const int ep_world = a->world_size > 1 ? a->world_size : (opt.world_size > 1 ? opt.world_size : 1);
    int ksn = ((is_up || allow_dn_ks) && rw == 16 && (can_dot || allow_f16_ks))
                  ? moe_ks_slices_opt(g.y_cols / 128, max_u, g.K, 1, opt.ksn_set, opt.ksn_val,
                                      dn_narrow, dn_ep, ep_world)
                  : 1;
    /* Cap automatic ragged down K-split to ksn <= 2 so pruned experts (W_e < max_W) do not over-split. */
    if (is_dn && !opt.ksn_set && ksn > 2) ksn = 2;
    const int h_a8 = opt.h_a8 && g.h_rot && is_prefill && prod_mode == KTQI_MOE_MODE_I8 && mode == KTQI_MOE_MODE_I8;
    const int down_h_a8 = h_a8 && is_dn;
    const int64_t ub = is_up
        ? ktqi_moe_rk_unit_bytes(T, g.n_expert, rw, g.y_cols / 128)
        : ktqi_moe_unit_bytes(T, g.n_expert, rw);
    const int64_t reg_b = down_h_a8 ? 0 : region_bytes(&g, T, mode);
    int64_t part_b = ksn > 1
        ? (mode == KTQI_MOE_MODE_F16 ? KTQI_MOE_F16_KS_PART_BYTES(1, (g.y_cols / 128) * max_u * ksn)
                                     : KTQI_MOE_KS_PART_BYTES(1, (g.y_cols / 128) * max_u * ksn))
        : 0;
    while (ksn > 1 && a->scratch && a->scratch_bytes < ub + reg_b + part_b) {
        ksn /= 2;
        part_b = ksn > 1
            ? (mode == KTQI_MOE_MODE_F16 ? KTQI_MOE_F16_KS_PART_BYTES(1, (g.y_cols / 128) * max_u * ksn)
                                         : KTQI_MOE_KS_PART_BYTES(1, (g.y_cols / 128) * max_u * ksn))
            : 0;
    }
    const int64_t need = ub + reg_b + part_b;
    if (!a->scratch || a->scratch_bytes < need) return RAD_E_SCRATCH;
    if (!rad_ptr_aligned(a->scratch, 256)) return RAD_E_ALIGN;

    q->units = (int32_t*)a->scratch;
    q->gate_up = 0;
    q->up = is_up ? 1 : 0;
    q->rw = rw;
    q->max_units = (int32_t)max_u;
    q->rot = !(is_dn && g.h_rot);
    q->inv_k = g.top_k > 1 ? (uint32_t)(((1ull << 32) + (uint32_t)g.top_k - 1u) / (uint32_t)g.top_k) : 0u;
    q->moe_mode = mode;
    q->h_a8 = down_h_a8;
    /* Keep SSUH generation in coherent device-readable memory (not kernarg ew_pitch byte 504)
     * so graph-captured prefill passes (e.g. M=4096) never mutate kernargs across rad_plugin_freed(). */
    q->ew_f32 = (is_up && opt.shared_suh && mode == KTQI_MOE_MODE_I8 && rw != 16 &&
                 M_est > KTQI_MOE_CHAIN_MAX_M &&
                 (int64_t)xrows * KTQI_A8_ROW_BYTES(g.K) <= reg_b)
                    ? 1
                    : 0;
    q->ew_pitch = 0;
    q->ew = NULL;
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
        if (T * xrs >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;
        q->xr_stride = (uint32_t)xrs;
        d->xr = (void*)x->data;
        d->xr_pitch = xp;
    } else if (can_dot || mode == KTQI_MOE_MODE_I8) {
        const int64_t xrs = can_dot ? KTQI_MAD_ROW_BYTES(g.K) : KTQI_A8_ROW_BYTES(g.K);
        if (xrs <= 0 || xrs > 0xFFFFFFFFLL) return RAD_E_UNSUPPORTED;
        q->xr_stride = (uint32_t)xrs;
        d->xr = (char*)a->scratch + ub;
        d->xr_pitch = xrs / 2;
        if (T * xrs >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;
        if (mode == KTQI_MOE_MODE_DOT && !q->rot &&
            (int64_t)T * xp * 2 + 4 * g.K >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;
    } else if (q->rot) {
        const int64_t xrs = g.K * 2;
        if (xrs > 0xFFFFFFFFLL) return RAD_E_UNSUPPORTED;
        q->xr_stride = (uint32_t)xrs;
        d->xr = (char*)a->scratch + ub;
        d->xr_pitch = g.K;
        if ((int64_t)T * d->xr_pitch * 2 + 4 * g.K >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;
    } else {
        const int64_t xrs = xp * 2;
        q->xr_stride = xrs <= 0xFFFFFFFFLL ? (uint32_t)xrs : 0u;
        d->xr = x->data;
        d->xr_pitch = xp;
        if ((int64_t)T * d->xr_pitch * 2 + 4 * g.K >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;
    }
    d->T = (int32_t)T;
    d->n_tok = (int32_t)xrows;
    d->n_expert = (int32_t)g.n_expert;
    d->top_k = (int32_t)g.top_k;
    d->n_class = g.n_class;
    d->y_cols = (int32_t)g.y_cols;
    d->x_bf16 = x->dtype == RAD_BF16;
    d->y_dt = 0;
    d->sk = 1;
    d->chunk = 16;
    d->nslot = q->max_units;
    d->h_rot = is_up ? (h_a8 ? 3 : g.h_rot) : 0;
    d->limit = is_up ? g.limit : 0.0f;
    d->glu = 0;
    q->q.m = g.m;
    q->q.cb = g.cb;
    q->q.ksn = ksn;
    q->q.part = ksn > 1 ? (float*)((char*)a->scratch + ub + reg_b) : 0;
    q->chain = chain;
    q->one_row_dot2 = moe_one_row_dot2(is_dn, mode, rw, g.K, g.N, g.n_expert, T);
    return RAD_OK;
}

static int fill_dnrkg(const RadArgs* a, KtqiMoe* q, KtqiMoeFinalize* fin) {
    KtqiMoeGeom g;
    int rc = dnrkg_geom_parse(a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    if (a->n_t < KTQI_DNRKG_DN0 + 1) return RAD_E_INVAL;
    const RadTensor* x   = rad_arg_in(a, KTQI_DNRKG_X);
    const RadTensor* ts  = rad_arg_in(a, KTQI_DNRKG_SORTED);
    const RadTensor* to  = rad_arg_in(a, KTQI_DNRKG_OFF);
    const RadTensor* ew  = rad_arg_in(a, KTQI_DNRKG_EW);
    const RadTensor* sh  = a->n_t > KTQI_DNRKG_SOUT   ? rad_arg_in(a, KTQI_DNRKG_SOUT)   : 0;
    const RadTensor* sg  = a->n_t > KTQI_DNRKG_SGATE  ? rad_arg_in(a, KTQI_DNRKG_SGATE)  : 0;
    const RadTensor* inj = a->n_t > KTQI_DNRKG_HC_INJ ? rad_arg_in(a, KTQI_DNRKG_HC_INJ) : 0;
    const RadTensor* y   = a->n_t > KTQI_DNRKG_Y      ? rad_arg_in(a, KTQI_DNRKG_Y)      : 0;
    const RadTensor* hch = a->n_t > KTQI_DNRKG_HC_H   ? rad_arg_in(a, KTQI_DNRKG_HC_H)   : 0;
    if (!x || !ts || !to || !ew) return RAD_E_INVAL;
    if (!y && !(g.hc > 0 && inj && hch)) return RAD_E_INVAL;
    if (!sh && sg) return RAD_E_INVAL;
    if (sh && !sg && g.sig) return RAD_E_INVAL;
    if (g.hc > 0 && (!inj || !hch)) return RAD_E_INVAL;
    if (g.hc == 0 && (inj || hch)) return RAD_E_INVAL;

    if (x->dtype != RAD_F16 || ts->dtype != RAD_I32 || to->dtype != RAD_I32) return RAD_E_DTYPE;
    if (ew->dtype != RAD_F32 && ew->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (y && y->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (sh && sh->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (sg && sg->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (inj && (inj->dtype != RAD_BF16 || hch->dtype != RAD_BF16)) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(ts) || !rad_tensor_is_contiguous(to)) return RAD_E_STRIDE;
    if (x->rank < 2 || ew->rank < 2 || x->stride[x->rank - 1] != 1 || ew->stride[ew->rank - 1] != 1)
        return RAD_E_STRIDE;

    const int64_t M = rad_tensor_rows(ew);
    const int64_t T = M * g.top_k;
    const int64_t xrows = rad_tensor_rows(x);
    const int64_t xp = rad_tensor_row_pitch(x);
    const int64_t ewp = rad_tensor_row_pitch(ew);
    if (M < 1 || M > 0x7FFFFFFF || T < 1 || T > 0x7FFFFFFF / 2 || xrows < T || ewp > 0x7FFFFFFF)
        return RAD_E_SHAPE;
    if (rad_tensor_lastdim(x) < g.K || rad_tensor_lastdim(ew) < g.top_k) return RAD_E_SHAPE;
    if (rad_tensor_numel(ts) < T || rad_tensor_numel(to) < g.n_expert + 1) return RAD_E_SHAPE;
    if (!rad_ptr_aligned(x->data, 8) || (xp * 2) % 8 || !rad_ptr_aligned(ts->data, 4) ||
        !rad_ptr_aligned(to->data, 4))
        return RAD_E_ALIGN;

    int64_t yp = 0, shp = 0, sgp = 0, injp = 0, hcp = 0;
    if (y) {
        if (y->rank < 2 || y->stride[y->rank - 1] != 1) return RAD_E_STRIDE;
        if (rad_tensor_rows(y) < M || rad_tensor_lastdim(y) != g.y_cols) return RAD_E_SHAPE;
        yp = rad_tensor_row_pitch(y);
        if (!rad_ptr_aligned(y->data, 16) || (yp * 2) % 16) return RAD_E_ALIGN;
    }
    if (sh) {
        if (sh->rank < 2 || sh->stride[sh->rank - 1] != 1) return RAD_E_STRIDE;
        if (rad_tensor_rows(sh) < M || rad_tensor_lastdim(sh) != g.y_cols) return RAD_E_SHAPE;
        shp = rad_tensor_row_pitch(sh);
        if (!rad_ptr_aligned(sh->data, 16) || (shp * 2) % 16) return RAD_E_ALIGN;
    }
    if (sg) {
        if (sg->rank < 1 || sg->stride[sg->rank - 1] != 1) return RAD_E_STRIDE;
        const int64_t sg_rows = sg->rank >= 2 ? rad_tensor_rows(sg) : sg->shape[0];
        if (sg_rows < M) return RAD_E_SHAPE;
        sgp = sg->rank >= 2 ? rad_tensor_row_pitch(sg) : 1;
    }
    if (inj) {
        if (inj->rank < 2 || inj->stride[inj->rank - 1] != 1 || hch->rank < 2 || hch->stride[hch->rank - 1] != 1)
            return RAD_E_STRIDE;
        if (rad_tensor_rows(inj) < M || rad_tensor_lastdim(inj) < g.hc ||
            rad_tensor_rows(hch) < M || rad_tensor_lastdim(hch) != (int64_t)g.hc * g.y_cols)
            return RAD_E_SHAPE;
        injp = rad_tensor_row_pitch(inj);
        hcp = rad_tensor_row_pitch(hch);
        if (!rad_ptr_aligned(hch->data, 16) || (hcp * 2) % 16) return RAD_E_ALIGN;
    }

    const void* dn_ptrs[8] = { 0 };
    for (int ci = 0; ci < g.n_chunks; ++ci) {
        if (KTQI_DNRKG_DN0 + ci >= a->n_t) return RAD_E_INVAL;
        const RadTensor* td = rad_arg_in(a, KTQI_DNRKG_DN0 + ci);
        rc = check_rk_blob_dev(td, g.m);
        if (rc != RAD_OK) return rc;
        dn_ptrs[ci] = td->data;
    }

    memset(q, 0, sizeof *q);
    memset(fin, 0, sizeof *fin);
    Ktqr4dGemm* d = &q->q.g;
    for (int ci = 0; ci < 8; ++ci) {
        d->rk.up_blob[ci] = 0;
        d->rk.dn_blob[ci] = dn_ptrs[ci];
    }
    d->rk.n_chunks  = g.n_chunks;
    d->rk.chunk_exp = (int32_t)g.chunk_exp;
    d->rk.fixed_dim = (int32_t)g.N;
    d->rk.max_W     = (int32_t)g.K;
    d->rk.is_up_rk  = 0;
    d->rk.cb_step   = 0;

    KtqiMoeInst opt;
    moe_resolve_opts(a, &opt);
    int rw = form_rw(T, g.top_k, g.n_expert, 0);
    const int is_prefill = rw != 16;
    if (is_prefill && opt.i8_wide_mult > 0 && T >= (int64_t)opt.i8_wide_mult * g.n_expert) {
        rw = ktqi_moe_rw_i8(0);
        if (g.K >= 768 && opt.bm128_mult > 0 && g.n_expert > 0 &&
            T >= (int64_t)opt.bm128_mult * g.n_expert)
            rw = ktqi_moe_rw_i8_bm128();
    }
    const int64_t max_u = ktqi_moe_max_units(T, g.n_expert, rw);
    /* Match fill_rk()'s producer mode resolution: up_ragged writes compact a8g128 into b_xih
     * during I8 prefill (never on decode, F16, or DOT). */
    const int raw_mode = opt.mode;
    const int prod_mode = raw_mode == KTQI_MOE_MODE_AUTO
        ? moe_auto_pick(g.K, g.y_cols, T, g.n_expert, is_prefill)
        : raw_mode;
    const int down_h_a8 = opt.h_a8 && g.h_rot && is_prefill && prod_mode == KTQI_MOE_MODE_I8;
    const int64_t ub = ktqi_moe_unit_bytes(T, g.n_expert, rw);
    const int64_t reg_b = down_h_a8 ? 0 : region_bytes(&g, T, KTQI_MOE_MODE_I8);
    const int64_t acc_b = ktqi_moe_acc_bytes(M, g.y_cols);
    const int64_t ovf_b = ktqi_moe_ovf_bytes();
    const int64_t need = ub + reg_b + acc_b + ovf_b;
    if (!a->scratch || a->scratch_bytes < need) return RAD_E_SCRATCH;
    if (!rad_ptr_aligned(a->scratch, 256)) return RAD_E_ALIGN;

    int32_t* const acc_i32 = (int32_t*)((char*)a->scratch + ub + reg_b);
    void* const ovf = (void*)((char*)a->scratch + ub + reg_b + acc_b);

    q->units = (int32_t*)a->scratch;
    q->gate_up = 0;
    q->up = 0;
    q->rw = rw;
    q->max_units = (int32_t)max_u;
    q->rot = !g.h_rot;
    q->inv_k = g.top_k > 1 ? (uint32_t)(((1ull << 32) + (uint32_t)g.top_k - 1u) / (uint32_t)g.top_k) : 0u;
    q->moe_mode = KTQI_MOE_MODE_I8;
    q->h_a8 = down_h_a8;

    d->x = x->data;
    d->y = y ? y->data : (void*)acc_i32;
    d->sorted = (const int32_t*)ts->data;
    d->off = (const int32_t*)to->data;
    d->x_pitch = xp;
    d->y_pitch = y ? yp : g.y_cols;
    if (down_h_a8) {
        if (!rad_ptr_aligned(x->data, 16) || (xp * 2) % 16) return RAD_E_ALIGN;
        const int64_t xrs = xp * 2;
        if (xrs <= 0 || xrs > 0xFFFFFFFFLL || T * xrs >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;
        q->xr_stride = (uint32_t)xrs;
        d->xr = (void*)x->data;
        d->xr_pitch = xp;
    } else {
        const int64_t xrs = KTQI_A8_ROW_BYTES(g.K);
        if (xrs <= 0 || xrs > 0xFFFFFFFFLL || T * xrs >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;
        q->xr_stride = (uint32_t)xrs;
        d->xr = (char*)a->scratch + ub;
        d->xr_pitch = xrs / 2;
    }
    d->T = (int32_t)T;
    d->n_tok = (int32_t)xrows;
    d->n_expert = (int32_t)g.n_expert;
    d->top_k = (int32_t)g.top_k;
    d->n_class = -2;
    d->y_cols = (int32_t)g.y_cols;
    d->x_bf16 = 0;
    d->y_dt = 0;
    d->sk = 1;
    d->chunk = 16;
    d->nslot = q->max_units;
    d->h_rot = 0;
    d->limit = 0.0f;
    d->glu = 0;
    q->q.m = g.m;
    q->q.cb = g.cb;
    q->q.ksn = 1;
    q->q.kctr = (unsigned*)acc_i32;
    q->q.part = (float*)ovf;
    q->acc_gather = 1;
    q->ew_f32 = ew->dtype == RAD_F32 ? 1 : 0;
    q->ew = ew->data;
    q->ew_pitch = (int32_t)ewp;
    q->M_tok = (int32_t)M;
    q->chain = 0;

    fin->acc_i32 = acc_i32;
    fin->ovf = ovf;
    fin->sh = sh ? (const uint16_t*)sh->data : 0;
    fin->sg = sg ? (const uint16_t*)sg->data : 0;
    fin->y = y ? (uint16_t*)y->data : 0;
    fin->inj = inj ? (const uint16_t*)inj->data : 0;
    fin->hc_h = hch ? (uint16_t*)hch->data : 0;
    fin->sh_pitch = shp;
    fin->sg_pitch = sgp;
    fin->y_pitch = yp;
    fin->inj_pitch = injp;
    fin->hc_pitch = hcp;
    fin->M = (int32_t)M;
    fin->N = (int32_t)g.y_cols;
    fin->hc = g.hc;
    fin->sig = g.sig;
    return RAD_OK;
}

static int op_launch(const RadArgs* a, RadStream s, int op) {
    KtqiMoe q;
    const int rc = (op == KTQI_MOE_UP_RK || op == KTQI_MOE_DN_RK) ? fill_rk(a, op, &q) : fill(a, op, &q);
    if (rc != RAD_OK) return rc;
    if (q.q.cb == KTQI_CB_MAD) return ktqi_launch_moe_mad(&q, s);
    if (q.q.cb == KTQI_CB_CUB) return ktqi_launch_moe_cub(&q, s);
    return RAD_E_UNSUPPORTED;
}
int ktqi_moe_gu_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, KTQI_MOE_GATE_UP); }
int ktqi_moe_dn_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, KTQI_MOE_DOWN); }
int ktqi_moe_up_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, KTQI_MOE_UP); }
int ktqi_moe_gu4_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, KTQI_MOE_GATE_UP4); }
int ktqi_moe_dn4_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, KTQI_MOE_DOWN4); }
int ktqi_moe_up4_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, KTQI_MOE_UP4); }
int ktqi_moe_uprk_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, KTQI_MOE_UP_RK); }
int ktqi_moe_dnrk_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, KTQI_MOE_DN_RK); }
int ktqi_moe_dng_launch(const RadArgs* a, RadStream s) {
    KtqiMoe q;
    KtqiMoeFinalize fin;
    const int rc = fill_dng(a, &q, &fin);
    if (rc != RAD_OK) return rc;
    int lrc = RAD_E_UNSUPPORTED;
    if (q.q.cb == KTQI_CB_MAD) lrc = ktqi_launch_moe_mad(&q, s);
    else if (q.q.cb == KTQI_CB_CUB) lrc = ktqi_launch_moe_cub(&q, s);
    if (lrc != RAD_OK) return lrc;
    return ktqi_launch_moe_finalize(&fin, s);
}
int ktqi_moe_dnrkg_launch(const RadArgs* a, RadStream s) {
    KtqiMoe q;
    KtqiMoeFinalize fin;
    const int rc = fill_dnrkg(a, &q, &fin);
    if (rc != RAD_OK) return rc;
    int lrc = RAD_E_UNSUPPORTED;
    if (q.q.cb == KTQI_CB_MAD) lrc = ktqi_launch_moe_mad(&q, s);
    else if (q.q.cb == KTQI_CB_CUB) lrc = ktqi_launch_moe_cub(&q, s);
    if (lrc != RAD_OK) return lrc;
    return ktqi_launch_moe_finalize(&fin, s);
}

/* ------------------------------------------------------------------ the layout hooks (one table entry = one plane of
 * one expert's ktqi encoding) */

static int check(int op, int operand, const RadParam* p, int n_p, const RadEncoding* enc, const int* sel,
                 const RadTensor* planes, int n_planes, int* plane, int64_t* rows, int64_t* cols, int* m) {
    KtqiMoeGeom g;
    int em, ecb, stacked, o16;
    int64_t er, ec;
    int cls = 0;
    const int pl = ktqi_moe_plane_of(op, operand, &cls);
    if (pl < 0) return RAD_E_UNSUPPORTED;
    if (ktqi_moe_geom_parse(op, p, n_p, &g) != RAD_OK) return RAD_E_SHAPE;
    if (ktqi_encoding_read_r16(enc, &em, &ecb, &stacked, &er, &ec, &o16) != RAD_OK) return RAD_E_DTYPE;
    if (o16) return RAD_E_DTYPE;
    if (n_planes != 1 || !sel || !planes || sel[0] < 0 || sel[0] >= (int)enc->n_planes) return RAD_E_SHAPE;
    if (strcmp(enc->plane[sel[0]].role, ktqi_moe_role(pl)) != 0) return RAD_E_SHAPE;
    if (planes[0].rank != 2) return RAD_E_SHAPE;
    const int gate_up = op == KTQI_MOE_GATE_UP || op == KTQI_MOE_GATE_UP4;
    const int64_t Nc = g.N_q[cls], Kc = g.K_q[cls], yc = gate_up ? Nc / 2 : Nc;
    if (pl == KTQI_MP_DN_SUH) {   /* down's suh: a plane of the DOWN weight [hidden, yc]; its rate and codebook are down's own */
        if (yc > ec || ec % 128 != 0 || planes[0].dtype != RAD_F16 ||
            planes[0].shape[0] * planes[0].shape[1] != yc)
            return RAD_E_SHAPE;
    } else {
        if (em != g.m || ecb != g.cb) return RAD_E_DTYPE;
        if (Nc > er || Kc > ec || er % 128 != 0 || ec % 128 != 0 || stacked != gate_up)
            return RAD_E_SHAPE;
        if (pl == KTQI_MP_RECORD) {
            if (planes[0].dtype != RAD_U32) return RAD_E_DTYPE;
            if (planes[0].shape[0] != Nc / 16 || planes[0].shape[1] != ktqi_row_words(Kc, em)) return RAD_E_SHAPE;
        } else {
            if (planes[0].dtype != RAD_F16) return RAD_E_DTYPE;
            if (planes[0].shape[0] * planes[0].shape[1] != (pl == KTQI_MP_SVH ? Nc : Kc)) return RAD_E_SHAPE;
        }
    }
    *plane = pl;
    *rows = Nc;
    *cols = Kc;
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
KTQI_MOE_HOOKS(gu4, KTQI_MOE_GATE_UP4)
KTQI_MOE_HOOKS(dn4, KTQI_MOE_DOWN4)
KTQI_MOE_HOOKS(up4, KTQI_MOE_UP4)
KTQI_MOE_HOOKS(dng, KTQI_MOE_DOWN_GATHER)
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
    const int gate_up = op == KTQI_MOE_GATE_UP || op == KTQI_MOE_GATE_UP4;
    const int tok_in = gate_up || op == KTQI_MOE_UP || op == KTQI_MOE_UP4 || op == KTQI_MOE_UP_RK;
    const int is_rk = op == KTQI_MOE_UP_RK || op == KTQI_MOE_DN_RK;
    int cls = 0;
    const int pl = ktqi_moe_plane_of(op, operand, &cls);
    if (operand == at->x) {
        desc(out, RAD_F16, 2, (int64_t[]){ tok_in ? g.M : T, g.K }, RAD_FILL_NORMAL);
    } else if (operand == at->y) {
        desc(out, tok_in ? RAD_F16 : RAD_BF16, 2, (int64_t[]){ op == KTQI_MOE_DOWN_GATHER ? g.M : T, g.y_cols }, RAD_FILL_NORMAL);
    } else if (operand == at->sorted) {
        desc(out, RAD_I32, 1, (int64_t[]){ T }, RAD_FILL_INDEX);
        out->idx_max = T;
    } else if (operand == at->offset) {
        desc(out, RAD_I32, 1, (int64_t[]){ g.n_expert + 1 }, RAD_FILL_INDEX);
        out->idx_max = T + 1;
    } else if (is_rk) {
        const int is_up = (op == KTQI_MOE_UP_RK);
        const int64_t max_W = is_up ? g.N : g.K;
        const int64_t fixed_dim = is_up ? g.K : g.N;
        const int64_t w_blks = max_W / 128;
        int ci = -1, is_dn_opd = 0;
        if (is_up) {
            if (operand >= KTQI_UPRK_UP0 && operand <= KTQI_UPRK_DN7) {
                ci = (operand - KTQI_UPRK_UP0) / 2;
                is_dn_opd = (operand - KTQI_UPRK_UP0) & 1;
            }
        } else {
            if (operand >= KTQI_DNRK_DN0 && operand <= KTQI_DNRK_DN7) { ci = operand - KTQI_DNRK_DN0; is_dn_opd = 1; }
        }
        if (ci < 0 || ci >= 8) return RAD_E_SHAPE;
        const int64_t e0 = (int64_t)ci * g.chunk_exp;
        const int64_t ne_c = (ci < g.n_chunks) ? ((g.n_expert - e0 < g.chunk_exp) ? (g.n_expert - e0) : g.chunk_exp) : g.chunk_exp;
        const uint64_t raw_b = ktqi_rk_align_up((uint64_t)sizeof(KtqiRkHeader) + (uint64_t)ne_c * sizeof(KtqiRkExp), KTQI_RK_ALIGN) +
                               ktqi_rk_align_up((uint64_t)(is_dn_opd ? ne_c * max_W : ne_c * fixed_dim) * 2u, KTQI_RK_ALIGN) +
                               ktqi_rk_align_up((uint64_t)(is_dn_opd ? ne_c * fixed_dim : ne_c * max_W) * 2u, KTQI_RK_ALIGN) +
                               (uint64_t)ne_c * ktqi_rk_align_up(ktqi_rk_rec_bytes(max_W, fixed_dim, g.m), KTQI_RK_ALIGN);
        int64_t slice = 0;
        /* RAD_U32 elements (4 bytes each): pass m * 4 so slice is exact U32 word extent. */
        (void)ktqi_rk_padded_bytes(raw_b, g.m * 4, (int)max_W, &slice);
        desc(out, RAD_U32, 3, (int64_t[]){ g.m, w_blks, slice }, RAD_FILL_INDEX);
        out->idx_max = 256;
        if (ci >= g.n_chunks || (is_up && is_dn_opd && !g.h_rot)) out->flags = RAD_OPD_F_ABSENT;
    } else if (op == KTQI_MOE_DOWN_GATHER && operand == KTQI_DNG_EW) {
        desc(out, RAD_F32, 2, (int64_t[]){ g.M, g.top_k }, RAD_FILL_NORMAL);
    } else if (op == KTQI_MOE_DOWN_GATHER && operand == KTQI_DNG_SH) {
        desc(out, RAD_BF16, 2, (int64_t[]){ g.M, g.y_cols }, RAD_FILL_NORMAL);
        out->flags = RAD_OPD_F_ABSENT;
    } else if (op == KTQI_MOE_DOWN_GATHER && operand == KTQI_DNG_SG) {
        desc(out, RAD_BF16, 2, (int64_t[]){ g.M, 1 }, RAD_FILL_NORMAL);
        out->flags = RAD_OPD_F_ABSENT;
    } else if (op == KTQI_MOE_DOWN_GATHER && operand == KTQI_DNG_INJ) {
        desc(out, RAD_BF16, 2, (int64_t[]){ g.M, g.hc > 0 ? g.hc : 1 }, RAD_FILL_NORMAL);
        if (g.hc <= 0) out->flags = RAD_OPD_F_ABSENT;
    } else if (op == KTQI_MOE_DOWN_GATHER && operand == KTQI_DNG_HC_H) {
        desc(out, RAD_BF16, 2, (int64_t[]){ g.M, (g.hc > 0 ? g.hc : 1) * g.y_cols }, RAD_FILL_NORMAL);
        if (g.hc <= 0) out->flags = RAD_OPD_F_ABSENT;
    } else if (pl >= 0) {
        const int64_t ent = ktqi_moe_class_entries(g.n_expert, g.n_class, cls);
        const int64_t Nc = g.N_q[cls], Kc = g.K_q[cls], yc = gate_up ? Nc / 2 : Nc;
        if (pl == KTQI_MP_RECORD) {
            desc(out, RAD_U32, 3, (int64_t[]){ ent, Nc / 16, ktqi_row_words(Kc, g.m) }, RAD_FILL_INDEX);
            out->idx_max = (int64_t)1 << 32;
        } else {
            desc(out, RAD_F16, 2,
                 (int64_t[]){ ent, pl == KTQI_MP_SVH ? Nc : pl == KTQI_MP_DN_SUH ? yc : Kc }, RAD_FILL_NORMAL);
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
int ktqi_moe_gu4_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return op_shape(KTQI_MOE_GATE_UP4, p, n_p, operand, out);
}
int ktqi_moe_dn4_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return op_shape(KTQI_MOE_DOWN4, p, n_p, operand, out);
}
int ktqi_moe_up4_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return op_shape(KTQI_MOE_UP4, p, n_p, operand, out);
}
int ktqi_moe_dng_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return op_shape(KTQI_MOE_DOWN_GATHER, p, n_p, operand, out);
}
int ktqi_moe_uprk_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return op_shape(KTQI_MOE_UP_RK, p, n_p, operand, out);
}
int ktqi_moe_dnrk_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return op_shape(KTQI_MOE_DN_RK, p, n_p, operand, out);
}
int ktqi_moe_dnrkg_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    KtqiMoeGeom g;
    if (dnrkg_geom_parse(p, n_p, &g) != RAD_OK) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand >= KTQI_DNRKG_N_OPD || !out) return RAD_E_SHAPE;
    const int64_t T = g.M * g.top_k;
    if (operand == KTQI_DNRKG_X) {
        desc(out, RAD_F16, 2, (int64_t[]){ T, g.K }, RAD_FILL_NORMAL);
    } else if (operand == KTQI_DNRKG_SORTED) {
        desc(out, RAD_I32, 1, (int64_t[]){ T }, RAD_FILL_INDEX);
        out->idx_max = T;
    } else if (operand == KTQI_DNRKG_OFF) {
        desc(out, RAD_I32, 1, (int64_t[]){ g.n_expert + 1 }, RAD_FILL_INDEX);
        out->idx_max = T + 1;
    } else if (operand == KTQI_DNRKG_EW) {
        desc(out, RAD_F32, 2, (int64_t[]){ g.M, g.top_k }, RAD_FILL_NORMAL);
    } else if (operand >= KTQI_DNRKG_DN0 && operand <= KTQI_DNRKG_DN7) {
        const int ci = operand - KTQI_DNRKG_DN0;
        const int64_t max_W = g.K, fixed_dim = g.N, w_blks = max_W / 128;
        const int64_t e0 = (int64_t)ci * g.chunk_exp;
        const int64_t ne_c = (ci < g.n_chunks && e0 < g.n_expert)
            ? ((g.n_expert - e0 < g.chunk_exp) ? (g.n_expert - e0) : g.chunk_exp)
            : g.chunk_exp;
        const uint64_t raw_b = ktqi_rk_align_up((uint64_t)sizeof(KtqiRkHeader) + (uint64_t)ne_c * sizeof(KtqiRkExp), KTQI_RK_ALIGN) +
                               ktqi_rk_align_up((uint64_t)(ne_c * max_W) * 2u, KTQI_RK_ALIGN) +
                               ktqi_rk_align_up((uint64_t)(ne_c * fixed_dim) * 2u, KTQI_RK_ALIGN) +
                               (uint64_t)ne_c * ktqi_rk_align_up(ktqi_rk_rec_bytes(fixed_dim, max_W, g.m), KTQI_RK_ALIGN);
        int64_t slice = 0;
        (void)ktqi_rk_padded_bytes(raw_b, g.m * 4, (int)max_W, &slice);
        desc(out, RAD_U32, 3, (int64_t[]){ g.m, w_blks, slice }, RAD_FILL_INDEX);
        out->idx_max = 256;
        if (ci >= g.n_chunks) out->flags = RAD_OPD_F_ABSENT;
    } else if (operand == KTQI_DNRKG_SOUT) {
        desc(out, RAD_BF16, 2, (int64_t[]){ g.M, g.y_cols }, RAD_FILL_NORMAL);
        out->flags = RAD_OPD_F_ABSENT;
    } else if (operand == KTQI_DNRKG_SGATE) {
        desc(out, RAD_BF16, 2, (int64_t[]){ g.M, 1 }, RAD_FILL_NORMAL);
        out->flags = RAD_OPD_F_ABSENT;
    } else if (operand == KTQI_DNRKG_HC_INJ) {
        desc(out, RAD_BF16, 2, (int64_t[]){ g.M, g.hc > 0 ? g.hc : 1 }, RAD_FILL_NORMAL);
        if (g.hc <= 0) out->flags = RAD_OPD_F_ABSENT;
    } else if (operand == KTQI_DNRKG_Y) {
        desc(out, RAD_BF16, 2, (int64_t[]){ g.M, g.y_cols }, RAD_FILL_NORMAL);
    } else if (operand == KTQI_DNRKG_HC_H) {
        desc(out, RAD_BF16, 2, (int64_t[]){ g.M, (g.hc > 0 ? g.hc : 1) * g.y_cols }, RAD_FILL_NORMAL);
        if (g.hc <= 0) out->flags = RAD_OPD_F_ABSENT;
    } else {
        return RAD_E_SHAPE;
    }
    return RAD_OK;
}
