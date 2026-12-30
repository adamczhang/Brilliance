/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * SPDX-FileCopyrightText: Copyright 2026 Nunze
 * Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ. */
/* ktqr4d_dev.h -- what the C host side (nt.c) hands the device side (ktqi_nt.hip.h): one plain
 * struct of kernel arguments and the extern "C" entry that launches it. No radiance types cross
 * this line except RadStream (an opaque pointer), so the .hip file needs nothing of rad_plugin.h.
 *
 * The struct is the kernel's argument block, passed by value: it has to stay under the engine's
 * 768-byte kernel-argument limit (radiance:docs/PLUGIN.md sec. 5). Today it is about 240 bytes. */
#ifndef KTQR4D_DEV_H
#define KTQR4D_DEV_H

#include <stddef.h>
#include <stdint.h>

/* T2 (the two-pass prefill form, ktqi_nt.hip.h): the dense op takes it from KTQR4D_T2_MIN rows when its scratch holds
 * the decoded weight chunk past the GSCR region (nt.c sizes it, overridable via KTQI_T2_CHUNK_MB in [16, 192] MiB;
 * the chunk pointer travels in the argument block's `raw`, which the dense op does not otherwise use). */
#ifndef KTQR4D_T2_MIN
#define KTQR4D_T2_MIN 512
#endif
#define KTQR4D_T2_CHUNK_BYTES (192LL << 20)

#ifdef __cplusplus
extern "C" {
#endif

/* One parity class of experts: the four plane tables (suh1 only for gate_up) and the class's
 * weight geometry. A table is the engine's pointer array when its *_s0 is 0, else a stacked base
 * with *_s0 bytes an entry (the form a tool holding plain buffers passes). */
typedef struct Ktqr4dCls {
    const void* codes;      /* the stored trellis record (nt.c / moe.c), one entry an expert */
    const void* suh;        /* f16 [cols] */
    const void* suh1;       /* f16 [cols], gate_up only (the up half's input scales) */
    const void* svh;        /* f16 [rows] */
    const void* dn_suh;     /* f16 [rows / 2], gate_up with h_rot only: DOWN's suh of the same experts (v3 EPI 1) */
    uint32_t    codes_s0, suh_s0, suh1_s0, svh_s0, dn_suh_s0;
    int32_t     rows, cols; /* this class's [N, K]; gate_up rows = 2 * width (gate then up) */
} Ktqr4dCls;

/* Dense GEMM header (1 class record, cls[0] only): keeps KtqiGemm well under the 768 B AQL kernarg cap. */
typedef struct Ktqr4dDenseGemm {
    Ktqr4dCls     cls[1];
#include "ktqr4d_gemm_fields.h"
} Ktqr4dDenseGemm;

/* Ragged-KTQ-v1 chunk table (up to 8 disjoint expert chunks, ktqi_ragged_abi.h).
 * Shares offset 0 of Ktqr4dGemm with cls[4] (152 B <= 288 B) so sizeof(KtqiMoe) is unchanged. */
typedef struct Ktqr4dRk {
    const void* up_blob[8]; /* up chunk blobs (when n_class == -1) */
    const void* dn_blob[8]; /* down chunk blobs (dn_suh for up_ragged, weights for down_ragged) */
    int32_t     n_chunks;   /* 1..8 */
    int32_t     chunk_exp;  /* experts per chunk (e.g. 64) */
    int32_t     fixed_dim;  /* hidden / latent width (e.g. 1536) */
    int32_t     max_W;      /* max W_e across local chunks */
    int32_t     is_up_rk;   /* 1 = up_ragged, 0 = down_ragged */
    int32_t     cb_step;    /* 0 = 2D (cb, unit) grid; 1 or 2 = 1D compact tile worklist step */
} Ktqr4dRk;

/* Routed MoE header (up to 4 classes for _mod4 ETP, or ragged chunk table when n_class < 0). */
typedef struct Ktqr4dGemm {
    union {
        Ktqr4dCls cls[4];
        Ktqr4dRk  rk;
    };
#include "ktqr4d_gemm_fields.h"
} Ktqr4dGemm;

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* KTQR4D_DEV_H */
