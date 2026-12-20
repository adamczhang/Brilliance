// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_draft_ids_remap.hip -- Chained 1-wave remap of local MTP shortlist indices [M, R]
 * through a per-rank token-ID table `ids[N_short]` -> global vocabulary IDs (and optional
 * `pairs[M, R, 2]` update for all_gather when rerank is disabled).
 *
 * Allows stock DraftHeadQ2 + row_topk + stock logit_rerank_i8 to operate over a frequency-ranked
 * shortlist baked directly into the .rad container (`mtp.draft_vocab.ids`), cutting MTP draft
 * head HBM traffic by 3x-5x with zero extra collectives.
 */

#include <hip/hip_runtime.h>
#include <cstdint>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

template <class CH>
__global__ __launch_bounds__(32)
void draft_ids_remap_kernel(
    const int32_t* __restrict__ table,
    int32_t*       __restrict__ idx,
    const float*   __restrict__ val,
    float*         __restrict__ pairs,
    int M, int R, int n_table)
{
    if constexpr (CH::on) r4d_chain_wait();

    const int m = (int)blockIdx.x;
    const int r = (int)threadIdx.x;
    if (m < M && r < R) {
        const int pos = m * R + r;
        const int loc = idx[pos];
        const int gid = (loc >= 0 && loc < n_table) ? table[loc] : loc;
        idx[pos] = gid;
        if (pairs && val) {
            pairs[2 * pos + 0] = val[pos];
            pairs[2 * pos + 1] = __int_as_float(gid);
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace */

extern "C" int r4d_rad_nemo_draft_ids_remap(const RadArgs* a, RadStream s) {
    const RadTensor* ttab = r4d_opt(a, 0);
    const RadTensor* tidx = r4d_opt(a, 1);
    const RadTensor* tval = r4d_opt(a, 2);
    const RadTensor* tpar = r4d_opt(a, 3);
    if (!ttab || !tidx || !ttab->data || !tidx->data) return R4D_NO(RAD_E_INVAL);
    if (ttab->dtype != RAD_I32 || tidx->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
    const float* val_p = (tval && tval->data) ? (const float*)tval->data : nullptr;
    float* par_p       = (tpar && tpar->data) ? (float*)tpar->data : nullptr;
    if ((val_p && tval->dtype != RAD_F32) || (par_p && tpar->dtype != RAD_F32))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t = (tidx->rank >= 1) ? (int64_t)tidx->shape[0] : 1;
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t R   = (int64_t)r4d_geti_or(a, "R", (tidx->rank >= 2) ? (int64_t)tidx->shape[1] : 8);
    const int64_t nt  = (int64_t)r4d_geti_or(a, "N", r4d_numel(ttab));
    if (M < 1 || R < 1 || R > 32 || nt < 1) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(ttab) < nt || r4d_numel(tidx) < M * R) return R4D_NO(RAD_E_SHAPE);
    if (val_p && r4d_numel(tval) < M * R) return R4D_NO(RAD_E_SHAPE);
    if (par_p && r4d_numel(tpar) < M * R * 2) return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;
    if (ch)
        return R4D_EMIT(st, (draft_ids_remap_kernel<r4dchain>), dim3((uint32_t)M), dim3(32), 0,
                        (const int32_t*)ttab->data, (int32_t*)tidx->data, val_p, par_p,
                        (int)M, (int)R, (int)nt);
    return R4D_EMIT(st, (draft_ids_remap_kernel<R4dUnchained>), dim3((uint32_t)M), dim3(32), 0,
                    (const int32_t*)ttab->data, (int32_t*)tidx->data, val_p, par_p,
                    (int)M, (int)R, (int)nt);
}
