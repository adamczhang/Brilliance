// Muse QAD256 vocabulary weights. Each rank packs only its own rows, without
// rounding either FP16 plane or changing the order of the U4 nibbles.
#pragma once

#include "rad_abi.h"

namespace r4d_muse_qad {
constexpr int cols = 6656;
constexpr int max_rows = 202048;
constexpr int group = 256;
constexpr int code_bytes = cols / 2;
constexpr int scale_bytes = 2 * (cols / group);
constexpr int row_bytes = code_bytes + 2 * scale_bytes;
static_assert(cols % group == 0 && row_bytes == 3432, "Muse QAD256 row size");
}  // namespace r4d_muse_qad

extern "C" {
int r4d_rad_muse_qad_embed(const RadArgs*, RadStream);
int r4d_rad_muse_qad_logits(const RadArgs*, RadStream);

int r4d_rad_layout_muse_qad(const RadParam*, int, int, const RadEncoding*, const int*,
                            const RadTensor*, int, RadLayout*);
int r4d_rad_relayout_muse_qad(const RadParam*, int, int, const RadEncoding*, const int*,
                              const RadTensor*, int, void*, int64_t);
int r4d_rad_unrelayout_muse_qad(const RadParam*, int, int, const RadEncoding*, const int*,
                                const void*, int64_t, const RadTensor*, int);
}
