// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Pearcenator and the RadianceTP4-Lab contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash, StillDeadcode/radiance (v2.13.0),
// and Pearcenator/RadianceTP4-Lab, modified for KTQ.
/* r4d_shapes.cpp -- operand shape and content descriptions for libr4d_hy4flash ops.
 *
 * Pure host C++ (no r4d.h, no HIP), matching r4d_rows.cpp so host tests compile without ROCm.
 */

#include "r4d_plugin.h"
#include "r4d_row_i8_geom.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace {

RadOpdDesc opd(uint32_t dt, int64_t d0, int64_t d1 = 0, int64_t d2 = 0, int64_t d3 = 0) {
    RadOpdDesc d{};
    d.dtype     = dt;
    d.fill      = RAD_FILL_NORMAL;
    d.idx_const = -1;
    const int64_t e[4] = { d0, d1, d2, d3 };
    for (int i = 0; i < 4 && e[i] != 0; ++i) d.shape[d.rank++] = e[i];
    return d;
}

RadOpdDesc opd_idx(int64_t d0, int64_t d1, int64_t idx_max, int64_t konst = -1,
                   uint32_t flags = 0) {
    RadOpdDesc d = opd((uint32_t)RAD_I32, d0, d1);
    d.fill      = RAD_FILL_INDEX;
    d.idx_max   = idx_max;
    d.idx_const = konst;
    d.flags     = flags;
    return d;
}

RadOpdDesc opd_none() {
    RadOpdDesc d{};
    d.idx_const = -1;
    d.flags     = RAD_OPD_F_ABSENT;
    return d;
}

int pick(RadOpdDesc* out, int operand, const RadOpdDesc* list, int n) {
    if (!out || !list || n <= 0) return RAD_E_INVAL;
    for (int i = 0; i < n; ++i) {
        if (list[i].flags & RAD_OPD_F_ABSENT) continue;
        if (list[i].rank == 0 || list[i].rank > RAD_MAX_RANK) return RAD_E_UNSUPPORTED;
        for (uint32_t d = 0; d < list[i].rank; ++d)
            if (list[i].shape[d] <= 0) return RAD_E_UNSUPPORTED;
    }
    if (operand < 0 || operand >= n) return RAD_E_SHAPE;
    *out = list[operand];
    return RAD_OK;
}

#define R4D_PICK(list) return pick(out, operand, (list), (int)(sizeof(list) / sizeof((list)[0])))

int64_t pi(const RadParam* p, int n_p, const char* k, int64_t dflt = 0) {
    return (int64_t)rad_param_getdim(p, n_p, k, (long long)dflt);
}

uint32_t dt_act(const RadParam* p, int n_p, const char* key) {
    const uint32_t dt = rad_dtype_parse(r4d_pgets(p, n_p, key));
    return dt == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : dt;
}

}  /* namespace */

extern "C" int r4d_shape_rmsnorm_ihc_junction(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc"),
                  rows = pi(p, n_p, "rows"), tail = pi(p, n_p, "tail", 1);
    if (hc < 1 || (tail && rows != hc && rows != 2 * hc)) return RAD_E_UNSUPPORTED;
    const bool post = rows == 2 * hc;
    const bool codes = pi(p, n_p, "group", 0) == R4D_FP8_BLOCK;
    const uint32_t D = dt_act(p, n_p, "dtype"), F = (uint32_t)RAD_F32;
    const RadOpdDesc l[] = {
        opd(D, M, n),
        opd(D, M, n),
        opd(F, n),
        opd(F, M, hc),
        opd(D, M, hc * n),
        tail ? opd(F, rows, hc * n) : opd_none(),
        tail ? opd(F, post ? 2 : 1) : opd_none(),
        tail ? opd(F, rows) : opd_none(),
        tail ? opd(F, n) : opd_none(),
        tail ? opd(D, M, n) : opd_none(),
        opd(D, M, n),
        tail ? opd(D, M, n) : opd_none(),
        tail && codes ? opd((uint32_t)RAD_I8, M, n) : opd_none(),
        tail && codes ? opd((uint32_t)RAD_F32, M, n / R4D_FP8_BLOCK) : opd_none(),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_dsa_query_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_I8, M, n),
        opd((uint32_t)RAD_F32, M, 1),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_dsa_score(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), H = pi(p, n_p, "heads");
    const int64_t B = pi(p, n_p, "blocks"), S = pi(p, n_p, "seqs"), pages = S * B;
    const char* dts = r4d_pgets(p, n_p, "dtype");
    const uint32_t qk = dts && !std::strcmp(dts, "int8") ? (uint32_t)RAD_I8 : (uint32_t)RAD_F8E4M3;
    const RadOpdDesc l[] = {
        opd(qk, M, H, n),
        opd((uint32_t)RAD_F32, M, H),
        opd((uint32_t)RAD_F32, M, H),
        opd(qk, pages, n),
        opd((uint32_t)RAD_F32, pages),
        opd_idx(S, B, pages),
        opd_idx(S + 1, 0, M, -1, RAD_OPD_F_IDX_CU),
        opd_idx(S, 0, 0, B),
        opd((uint32_t)RAD_F32, M, B),
        opd_none(),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_kv_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = pi(p, n_p, "M");
    const int64_t hd  = pi(p, n_p, "head_dim");
    const int64_t kvh = pi(p, n_p, "n_head_kv");
    const int64_t bs  = pi(p, n_p, "block_size");
    const int64_t R   = pi(p, n_p, "rope_dim");
    const uint32_t KV = dt_act(p, n_p, "kv_dtype");
    if (M <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    int64_t rowe = 2 * hd;
    if (KV == (uint32_t)RAD_I8) {
        rowe = r4d_row_i8::row_elems(hd, R);
        if (rowe <= 0) return RAD_E_UNSUPPORTED;
    }
    const int64_t nb = (M + bs - 1) / bs + 2;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, kvh, hd),
        opd((uint32_t)RAD_BF16, M, kvh, hd),
        opd_idx(M, 0, nb * bs, -1, RAD_OPD_F_IDX_UNIQUE),
        opd(KV, nb, kvh, bs, rowe),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_kv_store_streamed(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M   = pi(p, n_p, "M");
    const int64_t hd  = pi(p, n_p, "head_dim");
    const int64_t kvh = pi(p, n_p, "n_head_kv");
    const int64_t bs  = pi(p, n_p, "block_size");
    const int64_t R   = pi(p, n_p, "rope_dim");
    const uint32_t KV = dt_act(p, n_p, "kv_dtype");
    if (M <= 0 || hd <= 0 || kvh <= 0 || bs <= 0 || M > bs) return RAD_E_UNSUPPORTED;
    if (KV != (uint32_t)RAD_F8E4M3 && KV != (uint32_t)RAD_BF16 && KV != (uint32_t)RAD_I8)
        return RAD_E_UNSUPPORTED;
    int64_t rowe = 2 * hd;
    if (KV == (uint32_t)RAD_I8) {
        rowe = r4d_row_i8::row_elems(hd, R);
        if (rowe <= 0) return RAD_E_UNSUPPORTED;
    }
    const int64_t row = kvh * bs * rowe * (KV == (uint32_t)RAD_BF16 ? 2 : 1);
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, kvh, hd),
        opd((uint32_t)RAD_BF16, M, kvh, hd),
        opd_idx(M, 0, bs, -1, RAD_OPD_F_IDX_UNIQUE),
        opd(KV, 1, kvh, bs, rowe),
        opd_idx(1, 0, 1, 0),
        opd((uint32_t)RAD_U8, 1, row),
        opd_idx(1, 0, 1, 0),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_mla_row_norm_rope_store(const RadParam* p, int n_p, int operand,
                                                 RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t L  = pi(p, n_p, "latent");
    const int64_t R  = pi(p, n_p, "rope_dim");
    const int64_t bs = pi(p, n_p, "block_size");
    const char* mode = r4d_pgets(p, n_p, "mode");
    const char* sec  = r4d_pgets(p, n_p, "sections");
    if (M <= 0 || M > 65535 || L < 8 || R < 2 || (R & 1) || ((L + R) & 1) || bs <= 0 ||
        !mode || (std::strcmp(mode, "gptj") && std::strcmp(mode, "imrope_gptj")))
        return RAD_E_UNSUPPORTED;
    int n_sec = 0;
    for (const char* q = sec; q && *q;) {
        char* e = nullptr;
        const long long v = std::strtoll(q, &e, 10);
        if (e == q || v <= 0 || ++n_sec > 3) return RAD_E_UNSUPPORTED;
        q = e;
    }
    const bool multi = !std::strcmp(mode, "imrope_gptj");
    if (multi && n_sec != 3) return RAD_E_UNSUPPORTED;
    const uint32_t KV = dt_act(p, n_p, "kv_dtype");
    if (KV != (uint32_t)RAD_BF16 && KV != (uint32_t)RAD_I8) return RAD_E_UNSUPPORTED;
    int64_t kvrow = L + R;
    if (KV == (uint32_t)RAD_I8) {
        if (L % r4d_row_i8::kBlock) return RAD_E_UNSUPPORTED;
        kvrow = r4d_row_i8::row_bytes(L, R);
    }
    const int64_t nb = (M + bs - 1) / bs + 2;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, L + R),
        opd((uint32_t)RAD_F32, L),
        multi ? opd_idx(3, M, M) : opd_idx(M, 0, M),
        opd_idx(M, 0, nb * bs, -1, RAD_OPD_F_IDX_UNIQUE),
        opd(KV, nb, 1, bs, kvrow),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_moe_gather_inv_i8g(const RadParam* p, int n_p, int operand,
                                            RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const int64_t k = pi(p, n_p, "top_k"), g = pi(p, n_p, "group");
    if (M <= 0 || n <= 0 || k <= 0 || g <= 0 || n % g != 0) return RAD_E_UNSUPPORTED;
    if (n % 256 != 0 || k != 16 || (g != 128 && g != 256)) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M * k, n),
        opd(D, M, k),
        opd_idx(M * k, 0, M * k, -1, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
        opd((uint32_t)RAD_I8, M, n),
        opd((uint32_t)RAD_F32, M, n / g),
        opd(D, M, n),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_row_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t N = pi(p, n_p, "N");
    const int64_t R = pi(p, n_p, "R");
    const uint32_t D = dt_act(p, n_p, "dtype");
    if (R > 32) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(D, M, N),
        opd((uint32_t)RAD_I32, M, R),
        opd((uint32_t)RAD_F32, M, R),
        opd((uint32_t)RAD_F32, M, R, 2),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_quant_act_fp8_grp(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const int64_t g = pi(p, n_p, "group", 0);
    const uint32_t D = dt_act(p, n_p, "dtype");
    if (g <= 0 || g >= R4D_FP8_BLOCK) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(D, M, n),
        opd((uint32_t)RAD_F8E4M3, M, n),
        opd((uint32_t)RAD_F32, M, (n + g - 1) / g),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_dequant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const int64_t g = pi(p, n_p, "group", 0);
    const uint32_t D = dt_act(p, n_p, "dtype");
    if (g <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F8E4M3, M, n),
        opd((uint32_t)RAD_F32, M, (n + g - 1) / g),
        opd(D, M, n),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_qsa_select(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t nb = pi(p, n_p, "blocks");
    const int64_t k  = pi(p, n_p, "topk");
    if (nb <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    const int64_t r = pi(p, n_p, "ratio", 4);
    const int64_t s = pi(p, n_p, "seqs", 1);
    if (s <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M, nb),
        opd_idx(s, nb, nb),
        opd_idx(s, 1, nb + 1),
        opd_idx(M, 1, nb * r),
        opd_idx(s + 1, 1, M + 1, -1, RAD_OPD_F_IDX_CU),
        opd((uint32_t)RAD_I32, M, k + 1),
        opd((uint32_t)RAD_I32, M),
        opd((uint32_t)RAD_I32, M),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_mla_attn_paged_sink(const RadParam* p, int n_p, int operand,
                                             RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), L = pi(p, n_p, "latent_dim"),
                  R = pi(p, n_p, "rope_dim"), bs = pi(p, n_p, "block_size");
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t KV = dt_act(p, n_p, "kv_dtype");
    int64_t kvrow = L + R;
    if (KV == (uint32_t)RAD_I8) {
        kvrow = r4d_row_i8::row_elems((L + R) / 2, R);
        if (kvrow <= 0) return RAD_E_UNSUPPORTED;
    }
    int64_t ctx = pi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t blocks = (ctx + bs - 1) / bs;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, M, h, L),
        opd((uint32_t)RAD_BF16, M, h, R),
        opd(KV, blocks, 1, bs, kvrow),
        opd_idx(1, blocks, blocks),
        opd_idx(1, 0, 0, ctx),
        opd_idx(2, 0, M + 1, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd((uint32_t)RAD_F32, h),
        opd((uint32_t)RAD_BF16, M, h, L),
        opd_none(),
    };
    R4D_PICK(list);
}

extern "C" int r4d_shape_mla_attn_sel_sink(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), L = pi(p, n_p, "latent_dim"),
                  R = pi(p, n_p, "rope_dim"), B = pi(p, n_p, "blocks"),
                  bs = pi(p, n_p, "block_size");
    long long bm = 0, bbs = 0;
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || B <= 0 || bs <= 0 ||
        !r4d_mul_ok(B, M, &bm) || !r4d_mul_ok(B, bs, &bbs))
        return RAD_E_UNSUPPORTED;
    const int64_t pages = std::max<int64_t>(2, bm);
    const uint32_t KV = dt_act(p, n_p, "kv_dtype");
    int64_t kvrow = L + R;
    if (KV == (uint32_t)RAD_I8) {
        kvrow = r4d_row_i8::row_elems((L + R) / 2, R);
        if (kvrow <= 0) return RAD_E_UNSUPPORTED;
    }
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, M, h, L),
        opd((uint32_t)RAD_BF16, M, h, R),
        opd(KV, pages, 1, bs, kvrow),
        opd_idx(M, B, pages),
        opd_idx(M, 0, 0, bbs),
        opd((uint32_t)RAD_F32, h),
        opd((uint32_t)RAD_BF16, M, h, L),
        opd_none(),
    };
    R4D_PICK(list);
}

extern "C" int r4d_shape_mla_project_kv(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), kd = pi(p, n_p, "k_dim"),
                  vd = pi(p, n_p, "v_dim"), l = pi(p, n_p, "latent_dim");
    const char* mode = rad_param_gets(p, n_p, "mode", "");
    const bool absorb = !std::strcmp(mode, "absorb");
    if (!absorb && std::strcmp(mode, "expand")) return RAD_E_UNSUPPORTED;
    long long kdv = 0, hkdv = 0;
    if (!r4d_add_ok(kd, vd, &kdv) || !r4d_mul_ok(h, kdv, &hkdv)) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc d[] = {
        opd(D, M, h, absorb ? kd : l),
        opd(D, hkdv, l),
        opd(D, M, h, absorb ? l : vd),
    };
    R4D_PICK(d);
}

extern "C" int r4d_shape_mla_expand_gate(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), kd = pi(p, n_p, "k_dim"),
                  vd = pi(p, n_p, "v_dim"), l = pi(p, n_p, "latent_dim");
    long long kdv = 0, hkdv = 0, hvd = 0;
    if (!r4d_add_ok(kd, vd, &kdv) || !r4d_mul_ok(h, kdv, &hkdv) || !r4d_mul_ok(h, vd, &hvd))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc d[] = {
        opd(D, M, h, l),
        opd(D, hkdv, l),
        opd(D, M, hvd),
        opd(D, M, h, vd),
    };
    R4D_PICK(d);
}

extern "C" int r4d_shape_mla_expand_gate_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                       RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), kd = pi(p, n_p, "k_dim"),
                  vd = pi(p, n_p, "v_dim"), l = pi(p, n_p, "latent_dim"),
                  g = pi(p, n_p, "group", R4D_FP8_BLOCK);
    const uint32_t D = dt_act(p, n_p, "dtype");
    long long kdv = 0, hkdv = 0, hvd = 0;
    if (g != R4D_FP8_BLOCK || !r4d_add_ok(kd, vd, &kdv) || !r4d_mul_ok(h, kdv, &hkdv) ||
        !r4d_mul_ok(h, vd, &hvd) || (hvd % g))
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc d[] = {
        opd(D, M, h, l),
        opd(D, hkdv, l),
        opd(D, M, hvd),
        opd((uint32_t)RAD_I8, M, hvd),
        opd((uint32_t)RAD_F32, M, hvd / g),
        opd(D, M, hvd),
    };
    R4D_PICK(d);
}

extern "C" int r4d_shape_dfly_sel(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), blocks = pi(p, n_p, "blocks"), bin = pi(p, n_p, "blocks_in"),
                  ratio = pi(p, n_p, "ratio");
    long long r2 = 0, sb = 0;
    if (M <= 0 || blocks <= 0 || bin <= 0 || ratio <= 0 || blocks < bin + 2 ||
        !r4d_mul_ok(2LL, ratio, &r2))
        return RAD_E_UNSUPPORTED;
    const int64_t S = std::max<int64_t>(1, std::min<int64_t>(pi(p, n_p, "seqs", 1), M));
    if (!r4d_mul_ok(S, blocks, &sb)) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd_idx(M, bin, sb),
        opd_idx(M, 0, bin + 1),
        opd_idx(S, 0, M),
        opd_idx(S, blocks, sb),
        opd_idx(M, 0, r2),
        opd_idx(S + 1, 0, 0, -1, RAD_OPD_F_IDX_CU),
        opd((uint32_t)RAD_I32, M, blocks),
        opd((uint32_t)RAD_I32, M),
        opd((uint32_t)RAD_I32, M),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_q_split_rope(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), H = pi(p, n_p, "n_head"), N = pi(p, n_p, "nope_dim"),
                  RO = pi(p, n_p, "rotary_dim");
    const char* mode = r4d_pgets(p, n_p, "mode");
    const char* sec = r4d_pgets(p, n_p, "sections");
    if (M <= 0 || H < 1 || N < 1 || RO < 2 || (RO & 1) || !mode ||
        (std::strcmp(mode, "gptj") && std::strcmp(mode, "imrope_gptj")))
        return RAD_E_UNSUPPORTED;
    int n_sec = 0;
    for (const char* q = sec; q && *q;) {
        char* e = nullptr;
        const long long v = std::strtoll(q, &e, 10);
        if (e == q || v <= 0 || ++n_sec > 3) return RAD_E_UNSUPPORTED;
        q = e;
    }
    if (!std::strcmp(mode, "imrope_gptj") && n_sec != 3) return RAD_E_UNSUPPORTED;
    long long wq = 0, wn = 0, wr = 0;
    if (!r4d_mul_ok(H, N + RO, &wq) || !r4d_mul_ok(H, N, &wn) || !r4d_mul_ok(H, RO, &wr))
        return RAD_E_UNSUPPORTED;
    const bool multi = !std::strcmp(mode, "imrope_gptj");
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, wq),
        multi ? opd_idx(3, M, M) : opd_idx(M, 0, M),
        opd((uint32_t)RAD_BF16, M, wn),
        opd((uint32_t)RAD_BF16, M, wr),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_silu_mul_split(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, n),
        opd(D, M, n),
        opd(D, M, n),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_logits_gemm_k128_scale_add_topk(const RadParam* p, int n_p, int operand,
                                                         RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t V = pi(p, n_p, "n_vocab");
    const int64_t K = pi(p, n_p, "n_embd");
    const int64_t R = pi(p, n_p, "R");
    if (M <= 0 || V <= 0 || K != 128 || R < 1 || R > 8) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    if (D != (uint32_t)RAD_BF16) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(D, M, K),
        opd(D, V, K),
        opd((uint32_t)RAD_F32, 1),
        opd((uint32_t)RAD_F32, M, V),
        opd((uint32_t)RAD_I32, M, R),
        opd((uint32_t)RAD_F32, M, R),
        opd((uint32_t)RAD_F32, M, R, 2),
    };
    R4D_PICK(l);
}
