// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_flash_nrank_decl.h: Declarations for NemoChonk-Flash-422B N-rank (TP4/TP8) collectives,
 * WHT6 prefill collectives, and local n=5632 sequential MTP join kernels.
 *
 * Include this header from r4d_plugin.h / r4d_rows.cpp / r4d_shapes.cpp during integration.
 */
#ifndef R4D_FLASH_NRANK_DECL_H
#define R4D_FLASH_NRANK_DECL_H

#include "r4d_args.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Shared NemoArNrankInst accessor for TP4/TP8 WHT6 prefill wide-residual collectives. */
struct NemoArNrankWht6Handles {
    const void*   peer_tab;       /* device pointer to NemoArNrankPeerTab */
    void*         my_scratch;     /* [2][world][slot_bytes] */
    void*         loc_pack;       /* [2][wht6_loc_slot_bytes] VRAM mirror for local rank shard */
    unsigned int* my_flags;       /* [max_blocks * world] + wake words */
    unsigned int* seq_ctrs;       /* [2 * max_blocks + 32] */
    int           rank;
    int           world;          /* 4 or 8 */
    int64_t          max_numel;
    int64_t          slot_bytes;     /* per-rank per-ping-pong-slot bytes (<= 10 MiB default cap) */
    int64_t          loc_slot_bytes; /* per-ping-pong-slot bytes for loc_pack */
    int           max_blocks;     /* 64 (or R4D_AR_MAX_BLOCKS clamp) */
    int           host;           /* 1 = host-pinned coherent mailbox, 0 = fine-grained P2P */
};

/* ------------------------------------------------------------------ N-rank instance lifecycle
 * Init params:
 *   world_size (required, 4 or 8)
 *   M          (required, >= 1)
 *   n          (optional, e.g. 5632; 0 when using local_q only)
 *   n_lat      (optional, e.g. 1536; added to n for packed AR sizing)
 *   local_q    (optional, e.g. 2048 TP4 / 1024 TP8 when n == 0)
 *   tp_group   (optional, default 0)
 *   p2p        (optional, default 1; 0 selects host-pinned coherent mailbox)
 */
int  r4d_rad_nemo_ar_nrank_init(const RadParam* p, int n_p, int rank, int world_size,
                                void** out_inst);
int  r4d_rad_nemo_ar_nrank_host_init(const RadParam* p, int n_p, int rank, int world_size,
                                     void** out_inst);
void r4d_rad_nemo_ar_nrank_fini(void* inst);
int  r4d_nemo_ar_nrank_wht6_access(void* inst, struct NemoArNrankWht6Handles* out);

/* ------------------------------------------------------------------ N-rank decode/verify ARs
 * All kernels below support world_size in {4, 8}, P2P + host-twin, and r4dchain (chain=0/1).
 *
 * 1. r4d_rad_nemo_ar_nrank_wres_write (RadOp: "ar_wres_write", n=5632, streams 1..8)
 *    Params: world_size(4|8), M(1..128), n(5632 or multiple of 8), streams(1..8),
 *            max_forget(f64), dtype("bf16")
 *    Operands: 0:u(IN,BF16[M,n]), 1:u2(IN,opt,BF16[M,n], added locally before AR),
 *              2:wl(W,F32|BF16[ns]), 3:rl(W,F32|BF16[ns]), 4:s(INOUT,BF16[M,ns*n])
 */
int r4d_rad_nemo_ar_nrank_wres_write(const RadArgs* a, RadStream s);

/* 2. r4d_rad_nemo_ar_nrank_wres_write_read_i8g
 *    (RadOp: "ar_wres_write_read_norm_had_quant_i8g", n=5632, streams 1..8, group 128|256)
 *    Params: world_size(4|8), M(1..64), n(5632), streams(1..8), group(128|256),
 *            max_forget(f64), eps(f64), dtype("bf16"), reduce_u2(opt int 0|1)
 *    Operands: 0:u, 1:u2(opt), 2:wl, 3:rl, 4:s(INOUT), 5:r1(W), 6:w1(W,F32[n]),
 *              7:q8_1(OUT,I8[M,n]), 8:s8_1(OUT,F32[M,n/g]), 9:x_1(OUT,opt,BF16[M,n])
 */
int r4d_rad_nemo_ar_nrank_wres_write_read_i8g(const RadArgs* a, RadStream s);

/* 3. r4d_rad_nemo_ar_nrank_wres_write_read2_i8g
 *    (RadOp: "ar_wres_write_read2_norm_had_quant_i8g", n=5632, streams 1..8, group 128|256)
 *    Params: same as write_read_i8g
 *    Operands: 0:u, 1:u2(opt), 2:wl, 3:rl, 4:s(INOUT), 5:r1(W), 6:w1(W), 7:r2(W), 8:w2(W),
 *              9:q8_1, 10:s8_1, 11:x_1(opt), 12:q8_2, 13:s8_2, 14:x_2(opt)
 */
int r4d_rad_nemo_ar_nrank_wres_write_read2_i8g(const RadArgs* a, RadStream s);

/* 4. r4d_rad_nemo_ar_nrank_wres_write_readout_rmsnorm
 *    (RadOp: "ar_wres_write_readout_rmsnorm", n=5632, streams 1..8)
 *    Params: world_size(4|8), M(1..64), n(5632), streams(1..8),
 *            max_forget(f64), eps(f64), dtype("bf16"), reduce_u2(opt int 0|1)
 *    Operands: 0:u, 1:u2(opt), 2:wl, 3:rl, 4:s(INOUT), 5:r_out(W), 6:w_out(W,F32[n]),
 *              7:y(OUT,BF16[M,n])
 */
int r4d_rad_nemo_ar_nrank_wres_write_readout_rmsnorm(const RadArgs* a, RadStream s);

/* 5. r4d_rad_nemo_ar_nrank_moe_gather_rmsnorm_had_quant_i8g
 *    (RadOp: "ar_moe_gather_rmsnorm_had_quant_i8g", n=1536, top_k 1..32, group 128|256)
 *    Params: world_size(4|8), M(1..64), n(1536), top_k(1..32), group(128|256),
 *            eps(f64), dtype("bf16")
 *    Operands: 0:edn(IN,BF16[M*top_k,n]), 1:ew(IN,F32[M,top_k]), 2:sorted(IN,I32[M*top_k]),
 *              3:gain(W,F32[n]), 4:q8(OUT,I8[M,n]), 5:s8(OUT,F32[M,n/g]),
 *              6:x(OUT,opt,BF16[M,n])
 */
int r4d_rad_nemo_ar_nrank_moe_gather_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s);

/* 6. r4d_rad_nemo_ar_nrank_wres_write_read_moe_gather_i8g
 *    (RadOp: "ar_wres_write_read_moe_gather_norm_had_quant_i8g", n=5632, n_lat=1536)
 *    Params: world_size(4|8), M(1..64), n(5632), n_lat(1536), top_k(1..32), streams(1..8),
 *            group(128|256), lat_group(128|256), max_forget(f64), eps(f64), lat_eps(f64),
 *            dtype("bf16")
 *    Operands: 0:u, 1:wl, 2:rl, 3:s(INOUT), 4:r1, 5:w1, 6:q8_1, 7:s8_1, 8:x_1(opt),
 *              9:edn, 10:ew, 11:sorted, 12:w_lnorm, 13:ln_q8, 14:ln_s8
 */
int r4d_rad_nemo_ar_nrank_wres_write_read_moe_gather_i8g(const RadArgs* a, RadStream s);

/* 7. r4d_rad_nemo_sdsa_tp_q_exchange
 *    (RadOp: "sdsa_tp_q_exchange", world_size 4|8, matches sdsa_tp2_q_exchange contract)
 *    Params: world_size(4|8), M(>=2), local_q(>=256, %256==0; 2048 TP4 / 1024 TP8),
 *            dtype("bf16")
 *    Operands: 0:q_in(IN,BF16[M,local_q]), 1:q_sh(OUT,BF16[ceil(M/W),W*local_q])
 */
int r4d_rad_nemo_sdsa_tp_q_exchange(const RadArgs* a, RadStream s);

/* 8. r4d_rad_nemo_sdsa_tp_o_exchange_i8g
 *    (RadOp: "sdsa_tp_o_exchange_i8g", world_size 4|8, matches sdsa_tp2_o_exchange_i8g contract)
 *    Params: world_size(4|8), M(>=2), local_q(>=256, %256==0), group(128|256)
 *    Operands: 0:o_sh_q8(IN,I8[ceil(M/W),W*local_q]), 1:o_sh_s8(IN,F32[ceil(M/W),W*ng]),
 *              2:attn_q8(OUT,I8[M,local_q]), 3:attn_s8(OUT,F32[M,ng])
 *    Requires ng = local_q / group divisible by 4 (satisfied for local_q 2048/1024, g 128/256).
 */
int r4d_rad_nemo_sdsa_tp_o_exchange_i8g(const RadArgs* a, RadStream s);

/* 9. r4d_rad_nemo_mtp_ar_nrank_enorm_hnorm_had_quant_i8g
 *    (RadOp: "mtp_ar_enorm_hnorm_had_quant_i8g", world_size 4|8, n=5632, group 128|256)
 *    Params: world_size(4|8), M(1..64), n(5632), group(128|256), eps(f64), dtype("bf16"),
 *            shard_rank(opt int -1..world-1, default -1)
 *    Operands: 0:emb, 1:hid, 2:en(W,F32[n]), 3:hn(W,F32[n]), 4:q8(OUT,I8[M,2*n]),
 *              5:s8(OUT,F32[M,(2*n)/g])
 */
int r4d_rad_nemo_mtp_ar_nrank_enorm_hnorm_had_quant_i8g(const RadArgs* a, RadStream s);

/* 10. r4d_rad_nemo_mtp_ar_nrank_join_norm_had_quant_i8g
 *     (RadOp: "mtp_ar_join_norm_had_quant_i8g", sequential MTP shortcut_moe=0, n in {3072, 5632})
 *     Params: world_size(4|8), M(1..64), n(3072|5632), group(128|256), eps(f64), dtype("bf16")
 *     Operands: 0:x0(IN,BF16[M_src,n]), 1:br(IN,BF16[M_src,n]), 2:ids(IN,opt,I32[M]),
 *               3:fn(W,F32[n]), 4:r1(OUT,BF16[M,n]), 5:fq8(OUT,I8[M,n]),
 *               6:fs8(OUT,F32[M,n/g]), 7:fx(OUT,opt,BF16[M,n])
 */
int r4d_rad_nemo_mtp_ar_nrank_join_norm_had_quant_i8g(const RadArgs* a, RadStream s);

/* 10b. r4d_rad_nemo_mtp_ar_nrank_join_dual_norm_had_quant_i8g
 *      (RadOp: "mtp_ar_join_dual_norm_had_quant_i8g", shortcut MTP shortcut_moe=1, n in {3072, 5632})
 *      Params: world_size(4|8), M(1..64), n(3072|5632), group(128|256), eps(f64), dtype("bf16")
 *      Operands: 0:x0, 1:br, 2:ids(opt), 3:fn(W), 4:sn(W), 5:r1, 6:fq8, 7:fs8, 8:fx(opt),
 *                9:rq8, 10:rs8, 11:rx(opt)
 */
int r4d_rad_nemo_mtp_ar_nrank_join_dual_norm_had_quant_i8g(const RadArgs* a, RadStream s);

/* 11. r4d_rad_nemo_mtp_ar_nrank_add2_rmsnorm_quant_i8
 *     (RadOp: "mtp_ar_add2_rmsnorm_quant_i8", world_size 4|8, n=5632, group=128)
 *     Params: world_size(4|8), M(1..64), n(5632), group(128), eps(f64), dtype("bf16"),
 *             reduce_u2(opt int 0|1)
 *     Operands: 0:sout, 1:rout, 2:r1, 3:norm(W,F32[n]), 4:hid(OUT,BF16[M,n]),
 *               5:dq(OUT,I8[M,n]), 6:ds(OUT,F32[M,1]), 7:dsum(OUT,opt,F32[n/128,spad])
 */
int r4d_rad_nemo_mtp_ar_nrank_add2_rmsnorm_quant_i8(const RadArgs* a, RadStream s);

/* ------------------------------------------------------------------ N-rank WHT6 prefill ARs
 * Row-partitioned 2-shot WHT64 6-bit wire-compressed collectives (M >= 1, typ. M >= 65, n=5632).
 * Unchained (chain=0); streams S non-temporally when M * streams * n * 2 >= 24 MiB (M >= 745).
 * Automatically chunks M across slot_bytes so peak VRAM stays bounded even on TP8 M=4096+.
 *
 * 12. r4d_rad_nemo_ar_nrank_wres_write_read_wht6_i8g
 *     (RadOp: "ar_wres_write_read_wht6_had_quant_i8g", world_size 4|8, n=5632, group 128|256)
 *     Params & operands: identical to ar_wres_write_read_norm_had_quant_i8g
 *
 * 13. r4d_rad_nemo_ar_nrank_wres_write_read2_wht6_i8g
 *     (RadOp: "ar_wres_write_read2_wht6_had_quant_i8g", world_size 4|8, n=5632, group 128|256)
 *     Params & operands: identical to ar_wres_write_read2_norm_had_quant_i8g
 *
 * 14. r4d_rad_nemo_ar_nrank_wres_write_readout_wht6_rmsnorm
 *     (RadOp: "ar_wres_write_readout_wht6_rmsnorm", world_size 4|8, n=5632)
 *     Params & operands: identical to ar_wres_write_readout_rmsnorm
 */
int r4d_rad_nemo_ar_nrank_wres_write_read_wht6_i8g(const RadArgs* a, RadStream s);
int r4d_rad_nemo_ar_nrank_wres_write_read2_wht6_i8g(const RadArgs* a, RadStream s);
int r4d_rad_nemo_ar_nrank_wres_write_readout_wht6_rmsnorm(const RadArgs* a, RadStream s);

/* ------------------------------------------------------------------ Local sequential MTP join
 * 15. r4d_rad_nemo_mtp_join_norm_had_quant_i8g
 *     (RadOp: "mtp_join_norm_had_quant_i8g", n in {3072, 5632}, group in {128, 256}, r4dchain)
 *     Params: M(1..65535), n(3072|5632), group(128|256), eps(f64), dtype("bf16")
 *     Operands: 0:x0(IN,BF16[M_src,n]), 1:br(IN,BF16[M_src,n]), 2:ids(IN,opt,I32[M]),
 *               3:fn(W,F32[n]), 4:r1(OUT,BF16[M,n]), 5:fq8(OUT,I8[M,n]),
 *               6:fs8(OUT,F32[M,n/g]), 7:fx(OUT,opt,BF16[M,n])
 */
int r4d_rad_nemo_mtp_join_norm_had_quant_i8g(const RadArgs* a, RadStream s);

#ifdef __cplusplus
}
#endif

#endif /* R4D_FLASH_NRANK_DECL_H */
