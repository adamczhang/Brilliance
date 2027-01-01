#pragma once
// SoloKV (DELOS) Qwen4-35B-A3B plugin ops: encode, dense/paged decode attention, paged write.
// All four official tiers (bf16 / fp8 / int4 / extreme) are served by the same ops; the tier's
// geometry (r_dim, d_abs) comes from the operand shapes and its slot quantisation (bf16, fp8_e4m3,
// int4_g64) from the `q_rope`/`q_abs` op parameters, exactly the official SoloKVCodec modes.
#include "rad_abi.h"
#include "rad_plugin.h"

struct SolokvEncodeCall {
    const uint16_t* k;        // [M, G*HD] BF16 unrotated K (rope | nope)
    const uint16_t* v;        // [M, G*HD] BF16 V
    const uint16_t* ek_rope;  // [r_dim, G*DR] BF16
    const uint16_t* ek_nope;  // [d_abs, G*DN] BF16
    const uint16_t* ev;       // [d_abs, G*HD] BF16
    float* stage_r;           // [M, r_dim] F32 inout (accumulated across all full layers)
    float* stage_a;           // [M, d_abs] F32 inout
    int64_t M, r_dim, d_abs;
    int reset;
};
int solokvk_encode_args(const RadArgs* a, SolokvEncodeCall* out);

// q, k and v are the arch's own attention buffers: one row [M, H*HD] / [M, G*HD], each head
// laid out as its rotated first DR dims followed by the DN non-rotated dims.
struct SolokvAttnCall {
    const uint16_t* q;         // [M, H*HD] BF16 (row stride q_ld)
    const uint16_t* k;         // [M, G*HD] BF16 (only the first DR of each head is read; row stride k_ld)
    const uint16_t* v;         // [M, G*HD] BF16 (row stride v_ld)
    const uint16_t* cache;     // [T, W] BF16 (row = C_rope | C_abs), BF16 tier's dense test cache
    const uint16_t* d_k_rope;  // [G*DR, r_dim] BF16
    const uint16_t* d_k_nope;  // [G*DN, d_abs] BF16
    const uint16_t* d_v;       // [G*HD, d_abs] BF16
    const float* far;          // [G] raw far_k_log_scale
    uint16_t* out;             // [M, H*HD] BF16
    int64_t M, T, q_ld, k_ld, v_ld;
    float scale;
};
int solokvk_attn_args(const RadArgs* a, SolokvAttnCall* out);

struct SolokvWriteCall {
    const float* stage_r;      // [M, r_dim] F32
    const float* stage_a;      // [M, d_abs] F32
    uint16_t* cache;           // [Tmax, W] BF16 inout (dense BF16 test path)
    int64_t M, row0, r_dim, d_abs;
};
int solokvk_write_args(const RadArgs* a, SolokvWriteCall* out);

/* Paged writer / packer: stage (F32 run-time accumulators, quantised only here) -> the tier's
 * aligned uint8 slot row, per the official SoloKVPagedLayout. */
struct SolokvWritePagedCall {
    const float* stage_r;      // [M, r_dim] F32
    const float* stage_a;      // [M, d_abs] F32
    uint8_t* kv;               // [blocks, 1, block_size, row_bytes] uint8 KV group operand
    const int32_t* slot;       // [M] I32 slot mapping; negative skips the row
    int64_t M, kv_blocks, block_size, kv_block_stride, kv_row_stride;
    int64_t r_dim, d_abs;
    int q_rope, q_abs;
    int off_cr, off_ca, off_crs, off_cas, row_bytes;
};
int solokvk_write_paged_args(const RadArgs* a, SolokvWritePagedCall* out);

/* Paged decode attention over the quantised shared slot. Template dispatch in the launcher uses
 * (r_dim, d_abs, q_rope, q_abs); the scratch layout is qfull [M,16,r_dim+d_abs] f32 followed by
 * the split partials [M,16,splits,d_abs+2] f32. */
struct SolokvAttnPagedCall {
    const uint16_t* q;          // [M, H*HD] BF16 (row stride q_ld)
    const uint16_t* k;          // [M, G*HD] BF16 (first DR per head read; row stride k_ld)
    const uint16_t* v;          // [M, G*HD] BF16 (row stride v_ld)
    const uint8_t* kv;          // [blocks, 1, block_size, row_bytes] uint8 (KV group operand)
    const int32_t* block_table; // [M, max_blocks]
    const int32_t* seqused;     // [M]
    const uint16_t* d_k_rope;   // [G*DR, r_dim]
    const uint16_t* d_k_nope;   // [G*DN, d_abs]
    const uint16_t* d_v;        // [G*HD, d_abs]
    const float* far;           // [G]
    uint16_t* out;              // [M, H*HD]
    const int32_t* sel;         // [M, sel_pitch] or null: QSA selection as logical pages
    const int32_t* nsel;        // [M] or null: valid entries of each selection row
    int64_t sel_pitch;
    int64_t M, kv_blocks, max_blocks, block_size, kv_block_stride, kv_row_stride;
    int64_t q_ld, k_ld, v_ld;
    int     past;
    int64_t max_ctx, max_seqs;
    void*   scratch;
    int64_t scratch_bytes;
    int     splits;
    float scale;
    float theta, rope_scale;
    int64_t r_dim, d_abs;
    int     q_rope, q_abs;
};
int solokvk_attn_paged_args(const RadArgs* a, SolokvAttnPagedCall* out);

/* Byte length of one tier slot row for (r_dim, d_abs, q_rope, q_abs) -- the official
 * SoloKVPagedLayout (16-byte aligned slices, scales after the data). */
static inline int solokvk_row_bytes(int64_t r_dim, int64_t d_abs, int q_rope, int q_abs) {
    auto align16 = [](int64_t v) { return (v + 15) & ~int64_t(15); };
    const int64_t cr = q_rope == 0 ? r_dim * 2 : (q_rope == 1 ? r_dim : r_dim / 2);
    const int64_t ca = q_abs == 0 ? d_abs * 2 : (q_abs == 1 ? d_abs : d_abs / 2);
    const int64_t crs = q_rope == 0 ? 0 : (q_rope == 1 ? 2 : (r_dim / 64) * 2);
    const int64_t cas = q_abs == 0 ? 0 : (q_abs == 1 ? 2 : (d_abs / 64) * 2);
    const int64_t off_ca = align16(cr);
    const int64_t off_crs = align16(off_ca + ca);
    const int64_t off_cas = align16(off_crs + crs);
    return align16(off_cas + cas);
}

static inline int solokvk_paged_splits(int64_t max_ctx, int64_t max_seqs) {
    const int64_t H = 16;
    if (max_seqs < 1) max_seqs = 1;
    if (max_ctx < 1) max_ctx = 1;
    int64_t s = 256 / (H * max_seqs);      /* target ~256 workgroups */
    const int64_t cap = max_ctx / 256;     /* at least ~256 tokens a split */
    if (s > cap) s = cap;
    if (s > 64) s = 64;
    if (s < 1) s = 1;
    return (int)s;
}
static inline int64_t solokvk_paged_scratch_bytes(int64_t rows, int splits, int64_t d_abs,
                                                  int64_t d_slot) {
    return rows * 16 * d_slot * 4 + rows * 16 * (int64_t)splits * (d_abs + 2) * 4 + 64;
}
int64_t solokvk_attn_paged_scratch(const RadArgs* a);

/* Multi-row (verify / MTP, and small-chunk mixed steps) SoloKV attention: the shared slot
 * supplies the past tokens through the same absorbed scores and split-KV partials, and the
 * current step's own layer K/V rows (q rows == token rows) supply the query-block part with a
 * causal or tree mask. This is the decode kernel generalised by the official engine's dual path:
 * past = seqused[seq] - q_len(seq) shared rows + the fresh rows of this step. */
struct SolokvAttnMultiCall {
    const uint16_t* q;          // [M, H*HD] BF16 (row stride q_ld)
    const uint16_t* k;          // [M, G*HD] BF16 post-rope self K rows (row stride k_ld)
    const uint16_t* v;          // [M, G*HD] BF16 self V rows (row stride v_ld)
    const uint8_t* kv;          // [blocks, 1, block_size, row_bytes] uint8 (KV group operand)
    const int32_t* block_table; // [n_seq, max_blocks]
    const int32_t* seqused;     // [n_seq]
    const int32_t* cu_seqlens;  // [n_seq+1] or null (uniform q_len)
    const int32_t* spec_parent; // [M] or null (causal): -2 causal, else parent's local row, -1 first
    const uint16_t* d_k_rope;   // [G*DR, r_dim]
    const uint16_t* d_k_nope;   // [G*DN, d_abs]
    const uint16_t* d_v;        // [G*HD, d_abs]
    const float* far;           // [G]
    uint16_t* out;              // [M, H*HD]
    const int32_t* sel;         // [M, sel_pitch] or null: QSA selection as logical pages
    const int32_t* nsel;        // [M] or null: valid entries of each selection row
    int64_t sel_pitch;
    int64_t M, n_seq, max_blocks, block_size, kv_blocks, kv_block_stride, kv_row_stride;
    int64_t q_ld, k_ld, v_ld;
    int64_t uniform_qlen;       // M / n_seq, used only when cu_seqlens is null
    int64_t max_rows, max_ctx;
    int64_t qfull_rows, split_cap;   /* small-M band: global absorbed-query plane + split cap */
    int     cbar_mode;               /* 1: past partials stay in C_abs space, merge projects */
    void* scratch;
    int64_t scratch_bytes;
    int splits;
    float scale;
    float theta, rope_scale;         /* history-position RoPE for reconstructed/absorbed K (theta<=0: off) */
    int64_t r_dim, d_abs;
    int q_rope, q_abs;
};
int solokvk_attn_multi_args(const RadArgs* a, SolokvAttnMultiCall* out);
int64_t solokvk_attn_multi_scratch(const RadArgs* a);
/* Widest rows-per-sequence the multi-row kernel's combine supports (shared weight plane). */
constexpr int64_t SOLOKV_MULTI_QMAX = 2048;

/* QSA selection translation for SoloKV: the selection is a list of the attention group's
 * (kv_attn) physical pages in logical block order; the shared slot's block table maps logical
 * block -> its own page. This op rewrites each row into logical block ids (the attention
 * kernels then index the shared slot's table and know which page rows are shared past rows).
 * It never assumes the two groups' physical ids agree: a hash of the selected pages is matched
 * against the attention group's block table, in parallel over the table. */
struct SolokvSelMapCall {
    const int32_t* sel;         // [M, sel_pitch] physical pages of the attention group
    const int32_t* nsel;        // [M]
    const int32_t* block_table; // [n_seq, max_blocks] the attention group's table
    const int32_t* seqused;     // [n_seq] the shared group's used tokens (scan bound)
    const int32_t* cu_seqlens;  // [n_seq+1] or null (uniform q_len = M/n_seq)
    int32_t* out;               // [M, sel_pitch] logical block ids (-1: unmatched)
    int64_t M, n_seq, max_blocks, sel_pitch;
    int64_t uniform_qlen, block_size;
};
int solokvk_sel_map_args(const RadArgs* a, SolokvSelMapCall* out);

/* Debug readback: copy positions [0, M) of sequence 0's shared slot rows into out [M, row_bytes]
 * (for comparing the slot content across steps with RADIANCE_DUMP_BUF). */
struct SolokvDbgCall {
    const uint8_t* kv;
    const int32_t* block_table;
    const int32_t* slots;       /* by_slot: flat slot index per row */
    uint8_t* out;
    int64_t M, kv_blocks, max_blocks, block_size, kv_block_stride, kv_row_stride, row_bytes;
    int by_slot;
};
int solokvk_dbg_args(const RadArgs* a, SolokvDbgCall* out);

/* Fill an I32 [rows, cols] plane with the column index (the identity block table used as the QSA
 * selection's page source, so the selection comes out as logical block ids). */
struct SolokvIotaCall {
    int32_t* out;
    int64_t rows, cols, stride;
};
int solokvk_iota_args(const RadArgs* a, SolokvIotaCall* out);
#ifdef SOLOKVK_WITH_DEVICE
extern "C" int solokvk_dev_encode(const RadArgs* a, RadStream stream);
extern "C" int solokvk_dev_attn(const RadArgs* a, RadStream stream);
extern "C" int solokvk_dev_write(const RadArgs* a, RadStream stream);
extern "C" int solokvk_dev_attn_paged(const RadArgs* a, RadStream stream);
extern "C" int solokvk_dev_write_paged(const RadArgs* a, RadStream stream);
extern "C" int solokvk_dev_attn_multi(const RadArgs* a, RadStream stream);
extern "C" int solokvk_dev_attn_prefill(const RadArgs* a, RadStream stream);

/* Tensor-core small-M absorbed band (decode/MTP): same qfull plane and [M,H,splits,DA+2] cbar
 * partial layout as split_multi_kernel's CBAR mode / solokv_attn_paged's split_kernel; paged=1
 * selects the standalone paged-decode T/selection semantics. Gated by
 * RADIANCE_SOLOKV_WMMA_DECODE=1 in the launchers. */
struct SolokvWmmaCbarCall {
    const float* qfull;
    const uint16_t* q;
    const uint16_t* d_k_rope;
    const float* far;
    const uint8_t* kv;
    const int32_t* bt;
    const int32_t* seqused;
    const int32_t* cu;
    float* part;
    int64_t max_blocks, block_size, kv_blocks, kv_block_stride, kv_row_stride;
    int splits, n_seq, uqlen, past, paged;
    const int32_t* sel;
    const int32_t* nsel;
    int64_t sel_pitch;
    int64_t r_dim, d_abs;
    int q_rope, q_abs;
    int M;
    int64_t q_ld;
    float scale, theta, rope_scale;
};
int solokvk_wmma_cbar_launch(const SolokvWmmaCbarCall* c, void* stream);

/* WMMA q_eff generator: q (bf16) times the folded d_k_rope / d_k_nope matrices, output in the
 * same f32 [M,16,r_dim+d_abs] layout as qfull_multi_kernel / qfull_kernel. */
struct SolokvQfullWmmaCall {
    const uint16_t* q;
    const uint16_t* d_k_rope;
    const uint16_t* d_k_nope;
    const float* far;
    float* qfull;
    int64_t q_ld;
    float scale;
    int M;
    int64_t r_dim, d_abs;
};
int solokvk_qfull_wmma_launch(const SolokvQfullWmmaCall* c, void* stream);
extern "C" int solokvk_dev_sel_map(const RadArgs* a, RadStream stream);
extern "C" int solokvk_dev_dbg_rows(const RadArgs* a, RadStream stream);
extern "C" int solokvk_dev_iota(const RadArgs* a, RadStream stream);
#endif
