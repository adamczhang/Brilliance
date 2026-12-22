// MODIFIED for Brilliance: include the initializer-list dependency explicitly.
/* Operand descriptions for rad-kbench's drawn cases: each weight in its float logical form, as
 * libref's. Shared by the device rows and the reference rows. */
#pragma once
#include "rad_abi.h"
#include "rad_plugin.h"

#include <cstring>
#include <initializer_list>

namespace q4g {

inline int64_t pint(const RadParam* p, int n, const char* k) {
    const RadParam* q = rad_param_find(p, n, k);
    if (!q) return 0;
    if (q->kind == RAD_P_RANGE) return (int64_t)q->ihi;
    return q->kind == RAD_P_INT ? (int64_t)q->ival : 0;
}
inline const char* pstr(const RadParam* p, int n, const char* k) {
    const RadParam* q = rad_param_find(p, n, k);
    return q && q->kind == RAD_P_STR ? q->sval : nullptr;
}
inline int64_t block_of(const char* t) {
    if (!t) return 0;
    if (!std::strcmp(t, "q2_0")) return 64;
    for (const char* s : { "q4_K", "iq4_xs", "iq2_s", "iq3_s", "iq2_xs", "iq1_m", "q3_K" })
        if (!std::strcmp(t, s)) return 256;
    if (!std::strcmp(t, "q4_0") || !std::strcmp(t, "q5_0")) return 32;
    return 0;
}
inline RadOpdDesc opd(uint32_t dt, int64_t a, int64_t b = 0, int64_t c = 0) {
    RadOpdDesc d{};
    d.dtype = dt;
    d.fill = RAD_FILL_NORMAL;
    d.idx_const = -1;
    for (int64_t e : { a, b, c }) {
        if (e == 0) break;
        d.shape[d.rank++] = e;
    }
    return d;
}
inline RadOpdDesc idx(int64_t n, int64_t max, uint32_t flags = 0) {
    RadOpdDesc d = opd((uint32_t)RAD_I32, n);
    d.fill = RAD_FILL_INDEX;
    d.idx_max = max;
    d.flags = flags;
    return d;
}
template <int N>
inline int pick(RadOpdDesc* out, int operand, const RadOpdDesc (&l)[N]) {
    if (operand < 0 || operand >= N) return RAD_E_INVAL;
    *out = l[operand];
    return RAD_OK;
}

inline int shape_gemm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t blk = block_of(pstr(p, n_p, "type"));
    const int64_t M = pint(p, n_p, "M"), N = pint(p, n_p, "N"), K = pint(p, n_p, "K");
    if (blk <= 0 || M <= 0 || N <= 0 || K <= 0 || K % blk) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd(RAD_BF16, M, K), opd(RAD_F32, N, K), opd(RAD_BF16, M, N) };
    return pick(out, operand, l);
}
inline int shape_moe(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t blk = block_of(pstr(p, n_p, "type"));
    const int64_t M = pint(p, n_p, "M"), N = pint(p, n_p, "N"), K = pint(p, n_p, "K");
    const int64_t ne = pint(p, n_p, "n_expert"), k = pint(p, n_p, "top_k");
    if (blk <= 0 || M <= 0 || N <= 0 || K <= 0 || K % blk || ne <= 0 || k <= 0)
        return RAD_E_UNSUPPORTED;
    const char* ord = pstr(p, n_p, "a_order");
    const int64_t AR = (ord && !std::strcmp(ord, "sorted")) ? M * k : M;
    const RadOpdDesc l[] = {
        opd(RAD_BF16, AR, K), opd(RAD_F32, ne, N, K),
        idx(M * k, M * k, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
        idx(ne + 1, M * k + 1, (uint32_t)RAD_OPD_F_IDX_PREFIX), opd(RAD_BF16, M * k, N),
    };
    return pick(out, operand, l);
}
inline int shape_embed(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t blk = block_of(pstr(p, n_p, "type"));
    const int64_t M = pint(p, n_p, "M"), E = pint(p, n_p, "n_embd"), V = pint(p, n_p, "n_vocab");
    const int64_t vo = pint(p, n_p, "vocab_offset");
    if (blk <= 0 || M <= 0 || E <= 0 || V <= 0 || vo < 0 || E % blk) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { idx(M, vo + V), opd(RAD_F32, V, E), opd(RAD_BF16, M, E) };
    return pick(out, operand, l);
}
/* The folded ops' types: block_of's and iq4_nl. */
inline int64_t fold_block_of(const char* t) {
    if (t && !std::strcmp(t, "iq4_nl")) return 32;
    return block_of(t);
}
inline int shape_gemm_regroup(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t blk = fold_block_of(pstr(p, n_p, "type"));
    const int64_t M = pint(p, n_p, "M"), N = pint(p, n_p, "N"), K = pint(p, n_p, "K");
    const int64_t hv = pint(p, n_p, "head_v"), nh = pint(p, n_p, "n_head_v"), ng = pint(p, n_p, "n_group");
    if (blk <= 0 || M <= 0 || N <= 0 || K <= 0 || K % blk || hv <= 0 || nh <= 0 || ng <= 0 || nh % ng ||
        hv * nh != K)
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd(RAD_BF16, M, K), opd(RAD_F32, N, K), opd(RAD_BF16, M, N) };
    return pick(out, operand, l);
}
inline int shape_gemm_act(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t blk = fold_block_of(pstr(p, n_p, "type"));
    const int64_t M = pint(p, n_p, "M"), N = pint(p, n_p, "N"), K = pint(p, n_p, "K");
    if (blk <= 0 || M <= 0 || N <= 0 || K <= 0 || K % blk) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd(RAD_BF16, M, K), opd(RAD_F32, N, K), opd(RAD_BF16, M, K), opd(RAD_BF16, M, N) };
    return pick(out, operand, l);
}
inline int shape_gemm_pair(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t blk = fold_block_of(pstr(p, n_p, "type"));
    const int64_t M = pint(p, n_p, "M"), N = pint(p, n_p, "N"), K = pint(p, n_p, "K");
    if (blk <= 0 || M <= 0 || N <= 0 || K <= 0 || K % blk) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd(RAD_BF16, M, K), opd(RAD_F32, N, K), opd(RAD_F32, N, K), opd(RAD_BF16, M, N),
                             opd(RAD_BF16, M, N) };
    return pick(out, operand, l);
}
inline int shape_moe_silu(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t blk = fold_block_of(pstr(p, n_p, "type"));
    const int64_t M = pint(p, n_p, "M"), N = pint(p, n_p, "N"), K = pint(p, n_p, "K");
    const int64_t ne = pint(p, n_p, "n_expert"), k = pint(p, n_p, "top_k");
    if (blk <= 0 || M <= 0 || N <= 0 || K <= 0 || K % blk || ne <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(RAD_BF16, M * k, 2 * K), opd(RAD_F32, ne, N, K),
        idx(M * k, M * k, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
        idx(ne + 1, M * k + 1, (uint32_t)RAD_OPD_F_IDX_PREFIX), opd(RAD_BF16, M * k, N),
    };
    return pick(out, operand, l);
}
inline int shape_regroup(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pint(p, n_p, "M"), K = pint(p, n_p, "head_v") * pint(p, n_p, "n_head_v");
    if (M <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd(RAD_BF16, M, K), opd(RAD_BF16, M, K) };
    return pick(out, operand, l);
}
inline int shape_logits(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t blk = block_of(pstr(p, n_p, "type"));
    const int64_t M = pint(p, n_p, "M"), V = pint(p, n_p, "n_vocab"), E = pint(p, n_p, "n_embd");
    if (blk <= 0 || M <= 0 || V <= 0 || E <= 0 || E % blk) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd(RAD_BF16, M, E), opd(RAD_F32, V, E), opd(RAD_F32, M, V) };
    return pick(out, operand, l);
}
/* logit_rerank over GGUF blocks: x, the head (its float form), idx_in (ids drawn under
 * vocab_off + n_vocab), idx, val, pairs. */
inline int shape_rerank(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const char* t = pstr(p, n_p, "type");
    const int64_t blk = !t ? 0 : !std::strcmp(t, "q6_K") || !std::strcmp(t, "q5_K") || !std::strcmp(t, "iq4_xs") ? 256
                      : !std::strcmp(t, "q8_0") ? 32 : 0;
    const int64_t M = pint(p, n_p, "M"), R = pint(p, n_p, "R"), V = pint(p, n_p, "n_vocab");
    const int64_t E = pint(p, n_p, "n_embd"), vo = pint(p, n_p, "vocab_off");
    if (blk <= 0 || M <= 0 || R <= 0 || V <= 0 || E <= 0 || vo < 0 || E % blk) return RAD_E_UNSUPPORTED;
    RadOpdDesc in = opd(RAD_I32, M, R);
    in.fill = RAD_FILL_INDEX;
    in.idx_max = vo + V;
    const RadOpdDesc l[] = { opd(RAD_BF16, M, E), opd(RAD_F32, V, E), in, opd(RAD_I32, M, R),
                             opd(RAD_F32, M, R), opd(RAD_F32, M, R, 2) };
    return pick(out, operand, l);
}

}  // namespace q4g
