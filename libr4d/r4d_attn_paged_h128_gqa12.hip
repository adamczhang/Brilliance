// R4D attention at twelve queries per KV head, head_dim 128 (Brilliance): Mistral Medium 3.5 (96 query
// heads over 8 KV heads; 24 over 2 at four ranks, 48 over 4 at two, 96 over 8 at one -- twelve
// everywhere). Geometry only; r4d_attn_paged_gqa8.hip is the body, as for the head_dim-256 gqa-12 unit
// (r4d_attn_paged_h256_gqa12.hip, Qwen3.8-Flash-Next's QSA layers). The ratio changes two bounds, both
// stated in the row table:
//
//   decode verify width   64 / gqa = 5 query positions (60 of the 64 rows). A wider speculative verify
//                         takes the prefill kernel.
//   prefill block width   384 / gqa = 32 query positions (24 warps, ROWS = 384, a multiple of 12).
//
// KV page of 16 tokens, as every other head_dim-128 unit. No head_dim 256 leg (the 256 unit has its
// own 4-token page), so no symbol is shared with it.
#define R4D_ATTN_GQA  12
#define R4D_ATTN_H128 1
#define R4D_ATTN_H256 0

#include "r4d_attn_paged_gqa8.hip"
