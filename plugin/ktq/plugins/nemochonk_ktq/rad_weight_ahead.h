// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* rad_weight_ahead.h: the next GEMM's weights read into the cache beside a decode step's all-reduce.
 *
 * An all-reduce of a few rows waits for the link and leaves the memory idle; the GEMM behind it
 * then waits for its weights. So the first 8 MB of them are read beside the collective. On two
 * R9700 more than 8 MB, or more places, was slower again. Off with --weight-prefetch off. */
#ifndef RAD_NEMOCHONK_WEIGHT_AHEAD_H
#define RAD_NEMOCHONK_WEIGHT_AHEAD_H

#include <arch/rad_arch.h>
#include <arch/rad_linear.h>

#include <algorithm>
#include <cstdint>

namespace rad {
namespace arch {

struct WeightAhead {
    static constexpr int64_t kBytes = 8LL << 20;
    static constexpr int64_t kRows  = 32;    /* a step of more rows is bound by its GEMMs */

    rad_op     op = 0;
    rad_weight w  = 0;

    void declare(RadBuilder* b, const Geom& g, rad_weight weight, uint32_t dtype, int64_t numel,
                 bool off) {
        op = 0;
        w  = weight;
        if (off || g.world <= 1 || !w || !dtype || numel <= 0) return;
        op = decl_prefetch(b, w, std::min<int64_t>(rad_dtype_bytes(dtype, numel), kBytes));
    }
    /* A KTQ matrix (cub, mad) has no w_dtype and is left alone: measured on 8-bit trunks only. */
    void declare(RadBuilder* b, const Geom& g, const LinearQ& lin, bool off) {
        declare(b, g, lin.w, lin.w_dtype, lin.N * lin.K, off);
    }
    /* Issued next to a collective of T rows. */
    void step(RadCtx* c, int64_t T) const {
        const RadBatch* batch = op ? rad_batch(c) : nullptr;
        /* prefetch_beside's last argument is only its own height limit (16 rows). */
        if (batch && batch->phase == RAD_PHASE_DECODE && T <= kRows) prefetch_beside(c, op, w, 1);
    }
};

}  // namespace arch
}  // namespace rad

#endif  // RAD_NEMOCHONK_WEIGHT_AHEAD_H
