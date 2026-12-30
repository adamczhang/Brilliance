/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Dyluhn */
/* embed_eblock.h -- `embed_lookup_eblock`, host gather from a lossless block-packed BF16 table
 * (scheme "ktq_eblock", ktq_eblock.h).
 *
 * The table is read where the container's mapping has it, so no VRAM and no second copy. Every block
 * a row comes from is checked before it is decoded, and a mismatch fails the step (RAD_E_FORMAT).
 *
 * The engine's --ngram-placement moves only the tables of its own two gathers, and leaves a table
 * read by any other op in the mapping. The two placements are therefore this op's own:
 *   disk (default)  before a call decodes, the pages of its blocks, each once, are asked for together
 *                   (madvise WILLNEED from several threads), so its page faults wait on reads already
 *                   in flight; `ahead` ids are asked for on a helper thread. The page cache keeps
 *                   what memory allows, and drops it when something else needs the room.
 *   ram             the first call starts a helper thread that reads the table and locks it in
 *                   memory; calls work as above until it is done. Set by the plugin option
 *                   `engram-placement: ram`, or RADIANCE_KTQ_EBLOCK_PLACEMENT=ram. */
#ifndef KTQI_EMBED_EBLOCK_H
#define KTQI_EMBED_EBLOCK_H

#include "rad_abi.h"
#include "rad_encoding.h"

#ifdef __cplusplus
extern "C" {
#endif

#define EMBED_EBLOCK_OP    "embed_lookup_eblock"
#define EMBED_EBLOCK_N_OPD 6

enum {
    EMBED_EBLOCK_TOKENS = 0,
    EMBED_EBLOCK_CODES  = 1,
    EMBED_EBLOCK_HEADER = 2,
    EMBED_EBLOCK_EXC    = 3,
    EMBED_EBLOCK_X      = 4,
    EMBED_EBLOCK_AHEAD  = 5, /* optional: ids a later call will gather; no output depends on them */
};

const RadOpSchema* embed_eblock_schema(void);
int embed_eblock_init(const RadParam* p, int n_p, int rank, int world_size, void** out);
void embed_eblock_fini(void* inst);
int embed_eblock_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int embed_eblock_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                        const int* sel, const RadTensor* planes, int n_planes, RadLayout* out);
int embed_eblock_host_launch(const RadArgs* a, RadStream s);
int embed_eblock_device_launch(const RadArgs* a, RadStream s);
void embed_eblock_freed(const void* base, int64_t bytes);

typedef struct EmbedEblockCall {
    const void*    tokens;
    const uint8_t* codes;
    const uint8_t* exc;
    void*          x;
    int64_t        M;
    int64_t        n_embd;
    int64_t        n_vocab;
    int64_t        vocab_off;
    int64_t        x_pitch;
    int64_t        row_bytes;
    int64_t        n_full;
    int64_t        exc_count;
    uint32_t       tok_i64;
    uint32_t       x_f32;
    uint32_t       last_rows;
    uint8_t        tab[12];
} EmbedEblockCall;

#ifdef __cplusplus
}
#endif

#endif /* KTQI_EMBED_EBLOCK_H */
