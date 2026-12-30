// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
/* hyv4flash_dfly.h -- DFly2 / DFly2.1, Hy4-flash and Hy4.1-flash block drafter.
 *
 * A block drafter with no cache of its own (RAD_DRAFT_BLOCK).
 * - DFly2 (Hy4-flash): block = depth + 1, slot_offset = 1 (anchor row 0 predicts nothing;
 *   hidden_correction refines z[k+1] before lm_head).
 * - DFly2.1 (Hy4.1-flash): sample_from_anchor = true -> block = depth, slot_offset = 0 (anchor
 *   row 0 predicts proposal 0); mtp_fusion = "fuse012" adds gate1 * fused and gate2 * fused to
 *   block slots 1 and 2; logit_correction runs lm_head once over all rounds and adds a low-rank
 *   slot-scaled delta out_proj(slot_scale[k] * down(silu(gate(c)) * up(c))) to each round's
 *   bf16 logits.
 * Behind every trunk step the core runs a context pass, which issues nothing
 * here, and a query pass of `block` rows a drafting sequence at positions a .. a+block-1 past its
 * committed end a, tokens [bonus, mask, ..]:
 *
 *   x[j]  = embed(tok[j]);  fused = eh_proj([enorm(x[0]) | hnorm(t)])           t = final_hidden at
 *   x[0] += gate * fused;   (fuse012: x[1] += gate1 * fused; x[2] += gate2 * fused) the anchor row
 *   draft layer i: the sparse layers' gated MLA with the draft's weights over the latent cache of
 *     trunk layer Lkv[i] (its block rows stored there first, past the committed end), keys = the
 *     selection trunk layer Lidx[i] made at the anchor row plus the block's own rows (dfly_sel,
 *     mla_attn_sel_sink); a dense SwiGLU MLP; pre-norm residual (norm eps = dfly_rms_norm_eps)
 *   z     = final_norm(x)
 *   DFly2 chain k = 0..depth-1:  zc = z[k+1] + down(silu(gate(c)) * up(c)), c = [hnorm(z[k+1]) |
 *     enorm(embed(prev))]; proposal k = argmax(lm_head(zc))
 *   DFly2.1 chain: base = bf16(lm_head(z[0..depth-1])) once; for k = 0..depth-1:
 *     low = slot_scale[k] * down(silu(gate(c)) * up(c)), c = [hnorm(z[k]) | enorm(embed(prev))];
 *     proposal k = argmax(base[k] + out_proj(low))
 *
 * Under load the core may stage the short block instead (D-06: kShortBlock = 4 rows, so 3
 * proposals for DFly2 and 4 proposals for DFly2.1; --draft-short-from). The draft is causal, so
 * that pass is the full pass's first rows.
 *
 * What the trunk step leaves for it (only while the drafter is served): final_hidden (PERSIST,
 * every possible anchor row), and for each distinct Lidx a snapshot of the indexer's selection by trunk row
 * (`dfly.sel_snap.<l>`, `dfly.nsel_snap.<l>`, nsel 0 for a row that attended densely), taken right
 * after qsa_select and before a streamed group's kv_resolve rewrites it into ring slots.
 *
 * Rollback: the query pass writes latent rows a..a+depth of layers Lkv only,
 * every one before any row reads it, and nothing else of the trunk's state (no indexer key, tail,
 * Engram history); the next trunk step rewrites whatever positions it carries before reading them.
 *
 * Tensor parallelism: as the trunk's sparse layers, whole heads a rank
 * (q_b, kv_b, the gate and the sinks by rows, the output projection by columns) and the MLP's width
 * evenly (gate_up's rows of each half, down's columns), each followed by an exact all_reduce before
 * the norm or residual that reads it; q_a, kv_a, the norms, fusion, correction, the embedding and
 * dfly_sel replicated, as is the latent cache (every rank stores the same rows). The chain's logits
 * are the trunk head's vocabulary shard: row_topk (global ids, the pair plane), all_gather,
 * row_topk_merge, so every rank proposes the same tokens (ties to the lower id in both stages).
 *
 * Served: 1, 2 or 4 ranks, draft linears bf16 or quantised as the trunk's Lin reads them (int8,
 * IQ8R, rotated forms, sliced at TP like the bf16 ones; kv_b and the embedding stay bf16),
 * depth 1..5, greedy
 * proposals (exact at every temperature under the engine's verify; probabilistic draft
 * sampling is not modelled) or, under --draft-coupling on, coupled ones: each chain step
 * samples x_k ~ Q_k = softmax of its merged top-8 logits with mtp_couple_propose (round k + 1) and
 * stores Q_k in `mtp_couple_state`, which the coupled / traversal verify and the adaptive prefix
 * read (a greedy request keeps the argmax); no local window (dfly_context_local_window > 0 is
 * refused), the confidence head declared and not read. Anything else declares the manifest only,
 * says why, and leaves speculation to prompt lookup. RADIANCE_HY4_DFLY=0 does the same on purpose
 * (prompt lookup alone, as --spec-ngram needs); RADIANCE_HY4_DFLY_SABOTAGE=1 (tests only) replaces
 * every proposal by the mask id, so that nearly every draft is rejected. */
#ifndef HYV4FLASH_DFLY_H
#define HYV4FLASH_DFLY_H

#include "hyv4flash_indexer.h"
#include "rad_spechub.h"

#include <algorithm>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace hyv4flash {

/* Read a dfly_* metadata key from top level first, falling back to text_config.<key>. */
inline const char* dfly_raw(const RadModelMeta* m, const char* key) {
    if (!m || !key) return nullptr;
    if (const char* v = rad_meta_gets(m, key, nullptr)) return v;
    char k[192];
    std::snprintf(k, sizeof k, "text_config.%s", key);
    return rad_meta_gets(m, k, nullptr);
}
inline bool dfly_has(const RadModelMeta* m, const char* key) {
    const char* v = dfly_raw(m, key);
    return v && *v && std::strcmp(v, "null") != 0 && std::strcmp(v, "None") != 0;
}
inline const char* dfly_gets(const RadModelMeta* m, const char* key, const char* dflt) {
    const char* v = dfly_raw(m, key);
    return (v && *v && std::strcmp(v, "null") != 0 && std::strcmp(v, "None") != 0) ? v : dflt;
}
inline int64_t dfly_geti(const RadModelMeta* m, const char* key, int64_t dflt) {
    const char* v = dfly_raw(m, key);
    if (!v || !*v || !std::strcmp(v, "null") || !std::strcmp(v, "None")) return dflt;
    char* e = nullptr;
    const long long r = std::strtoll(v, &e, 10);
    return (e != v && *e == 0) ? (int64_t)r : dflt;
}
inline double dfly_getf(const RadModelMeta* m, const char* key, double dflt) {
    const char* v = dfly_raw(m, key);
    if (!v || !*v || !std::strcmp(v, "null") || !std::strcmp(v, "None")) return dflt;
    char* e = nullptr;
    const double r = std::strtod(v, &e);
    return (e != v && *e == 0) ? r : dflt;
}
/* Tri-state boolean: -1 absent/null, 0 false, 1 true, -2 malformed. */
inline int dfly_getb3(const RadModelMeta* m, const char* key) {
    const char* v = dfly_raw(m, key);
    if (!v || !*v || !std::strcmp(v, "null") || !std::strcmp(v, "None")) return -1;
    if (!std::strcmp(v, "1") || !std::strcmp(v, "true") || !std::strcmp(v, "True")) return 1;
    if (!std::strcmp(v, "0") || !std::strcmp(v, "false") || !std::strcmp(v, "False")) return 0;
    return -2;
}

/* Maximum / default speculative depth for a container's DFly config.
 * Legacy DFly2 (no dfly_block_size / dfly_logit_correction_num_slots): 5.
 * Hy4.1-flash DFly2.1 (dfly_block_size=8, sample_from_anchor=true, lc_num_slots=7): 7. */
inline int64_t dfly_max_depth(const RadModelMeta* m) {
    if (dfly_geti(m, "dfly_num_hidden_layers", 0) <= 0) return 0;
    constexpr int64_t kMaxDflyDepth = 16;
    const bool sample_anchor = dfly_getb3(m, "dfly_sample_from_anchor") == 1;
    const bool has_blk = dfly_has(m, "dfly_block_size");
    const int64_t blk_sz = has_blk ? dfly_geti(m, "dfly_block_size", 0) : 0;
    const bool enable_lc = dfly_getb3(m, "dfly_enable_logit_correction") == 1;
    const bool has_slots = enable_lc && dfly_has(m, "dfly_logit_correction_num_slots");
    const int64_t lc_slots = has_slots ? dfly_geti(m, "dfly_logit_correction_num_slots", 0) : 0;
    int64_t cap = 0;
    if (has_blk) cap = sample_anchor ? blk_sz : (blk_sz - 1);
    else if (has_slots) cap = lc_slots;
    else cap = 5;
    if (has_slots && lc_slots > 0 && cap > lc_slots) cap = lc_slots;
    if (cap > kMaxDflyDepth) cap = kMaxDflyDepth;
    return cap < 0 ? 0 : cap;
}

struct Dfly {
    /* ---------------------------------------------------------------- configuration */
    int64_t layers = 0, depth = 0, max_depth = 5, block = 0, ff = 0, ff_cfg = 0;
    int64_t window = 0, topk = 0, slot_offset = 1;
    double dfly_eps = 1e-6;
    bool sample_from_anchor = false;
    bool fuse012 = false;
    bool enable_hc = true;
    int64_t hc_ff = 0;
    bool enable_lc = false;
    int64_t lc_rank = 128, lc_ff = 0, lc_slots = 0;
    int conf_cfg = -1;
    int attn_post_cfg = -1;
    bool conf_with_lc = false;
    bool conf_with_lc_set = false;
    /* D-06: the short block the core stages under load (rad_drafter_short_block, --draft-short-from):
     * kShortBlock rows, declared when the drafter's own block is longer (depth 4..5 for DFly2,
     * depth 5..7 for DFly2.1). The draft is causal (dfly_sel gives a row the keys up to its own
     * position), so the short pass is the full pass's first rows; 0 when there is none. */
    static constexpr int64_t kShortBlock = 4;
    int64_t block_lo = 0, lo_rounds = 0;
    int32_t mask = -1;
    std::vector<int> kv, idx;       /* per draft layer: Lkv[i], Lidx[i] */
    std::vector<int> idx_set;       /* the distinct Lidx */
    std::vector<int> post;          /* per draft layer: post_proj_norm present */
    bool own_embed = false;         /* model.dfly_layers.embed_tokens.weight */
    bool want = false;              /* the drafter's weights are declared (manifest) */
    bool served = false;            /* ... and its passes are built */
    bool sabotage = false;
    const char* variant_name() const { return enable_lc ? "DFly2.1" : "DFly2"; }
    /* RADIANCE_HY4_DFLY_QTEMP: the proposal law's temperature, Q = softmax(top-8 / q_temp). 1 (the
     * default) is the shortlist's own law. Exact for any value: the verify couples against the Q the
     * state plane records; only the acceptance moves. */
    double q_temp = 1.0;
    /* --draft-coupling on: each chain step samples its proposal from the
     * law of its top-8 shortlist (mtp_couple_propose, round k + 1) and stores that law for the
     * coupled verify. */
    bool coupled = false;
    /* RADIANCE_HY4_DFLY_TEST_BREAK (tests only): `store_late` stores the
     * draft rows after the attention, `nsel_keep` leaves the selection snapshot uncleared on a
     * step that does not select. Each must be caught by the parity check; neither changes text.
     * `chain_rows` (D-02) makes every chain round read round 0's rows of the hoisted gather and
     * norm, which changes the proposals from the second on; the arch test's replay catches it. */
    bool break_store_late = false, break_nsel_keep = false, break_chain_rows = false;
    std::string why;                /* why a declared drafter is not served */
    std::string why_buf;            /* storage for a reason built from an encoding (the manifest) */
    std::vector<std::function<int()>> defer;   /* quantised linears' manifest entries, kept until served is known */
    int n_quant = 0;                /* linears stored quantised (read by Lin) */
    /* Declines the drafter (the first reason stands). After configure, from the manifest. */
    void refuse(const char* r) {
        if (why.empty()) why = r;
        served = false;
    }
    std::map<std::string, rad_weight> w;   /* the manifest's single-plane handles, by name */

    /* Reads the drafter's config (top level) and decides whether to serve.
     * Never fails: a drafter that cannot be served is declared as the manifest and says why. */
    void configure(RadBuilder* b, const RadModelMeta* m, const Shape& s, const RadBuildCtx* ctx) {
        layers = s.dfly_layers;
        want = layers > 0 && rad_ctx_draft_head(ctx) != 0;
        served = false;
        block_lo = 0;
        lo_rounds = 0;
        fuse012 = false;
        enable_hc = true;
        enable_lc = false;
        sample_from_anchor = false;
        conf_with_lc = false;
        conf_with_lc_set = false;
        conf_cfg = -1;
        attn_post_cfg = -1;
        slot_offset = 1;
        ff_cfg = 0;
        hc_ff = s.n_embd;
        lc_ff = 0;
        lc_rank = 0;
        lc_slots = 0;
        max_depth = 5;
        dfly_eps = s.eps;
        if (!want) return;

        char buf[256];
        why.clear();
        auto no = [&](const char* fmt, auto... a) {
            if (!why.empty()) return;
            /* A message with no arguments is taken as written: giving it to std::snprintf would
             * read any % in it as a conversion with nothing behind it. */
            if constexpr (sizeof...(a) == 0) {
                why = fmt;
            } else {
                std::snprintf(buf, sizeof buf, fmt, a...);
                why = buf;
            }
        };

        const char* mlp_t = dfly_gets(m, "dfly_mlp_type", "dense");
        if (std::strcmp(mlp_t, "dense") != 0)
            no("dfly_mlp_type '%s' is not built (dense only)", mlp_t);
        const int ihc_b = dfly_getb3(m, "dfly_enable_ihc");
        if (ihc_b == -2 || ihc_b == 1)
            no("dfly_enable_ihc is not built");
        const int causal_b = dfly_getb3(m, "dfly_attn_causal");
        if (causal_b == -2 || causal_b == 0)
            no("dfly_attn_causal=false is not built");
        const int own_head_b = dfly_getb3(m, "dfly_has_own_lm_head");
        if (own_head_b == -2 || own_head_b == 1)
            no("dfly_has_own_lm_head is not built");
        attn_post_cfg = dfly_getb3(m, "dfly_attn_post_proj_norm");
        if (attn_post_cfg == -2)
            no("dfly_attn_post_proj_norm must be boolean");
        const int use_f012_b = dfly_getb3(m, "dfly_use_mtp_fuse012");
        if (use_f012_b == -2)
            no("dfly_use_mtp_fuse012 must be boolean");
        const char* mf = dfly_gets(m, "dfly_mtp_fusion", use_f012_b == 1 ? "fuse012" : "slot0");
        if (std::strcmp(mf, "slot0") == 0) {
            fuse012 = false;
        } else if (std::strcmp(mf, "fuse012") == 0) {
            fuse012 = true;
        } else {
            no("dfly_mtp_fusion '%s' is not built (slot0 or fuse012)", mf);
        }

        const int lc_b = dfly_getb3(m, "dfly_enable_logit_correction");
        if (lc_b == -2) no("dfly_enable_logit_correction must be boolean");
        const int hc_b = dfly_getb3(m, "dfly_enable_hidden_correction");
        if (hc_b == -2) no("dfly_enable_hidden_correction must be boolean");
        enable_lc = (lc_b == 1);
        enable_hc = (hc_b == -1) ? !enable_lc : (hc_b == 1);
        if (enable_hc && enable_lc)
            no("dfly_enable_hidden_correction and dfly_enable_logit_correction together are not built");

        const int sfa_b = dfly_getb3(m, "dfly_sample_from_anchor");
        if (sfa_b == -2) no("dfly_sample_from_anchor must be boolean");
        sample_from_anchor = (sfa_b == 1);
        slot_offset = sample_from_anchor ? 0 : 1;

        conf_cfg = dfly_getb3(m, "dfly_enable_confidence_head");
        if (conf_cfg == -2) no("dfly_enable_confidence_head must be boolean");
        const int cwl_b = dfly_getb3(m, "dfly_confidence_head_with_lc");
        if (cwl_b == -2) no("dfly_confidence_head_with_lc must be boolean");
        conf_with_lc_set = (cwl_b != -1);
        conf_with_lc = (cwl_b == 1);
        if (conf_with_lc && !enable_lc)
            no("dfly_confidence_head_with_lc=true requires dfly_enable_logit_correction=true");

        if (dfly_has(m, "dfly_intermediate_size")) {
            ff_cfg = dfly_geti(m, "dfly_intermediate_size", -1);
            if (ff_cfg <= 0) no("dfly_intermediate_size must be positive");
        }
        if (dfly_has(m, "dfly_rms_norm_eps")) {
            dfly_eps = dfly_getf(m, "dfly_rms_norm_eps", -1.0);
            if (!(dfly_eps > 0.0)) no("dfly_rms_norm_eps must be positive");
        }
        if (enable_hc) {
            hc_ff = dfly_has(m, "dfly_hidden_correction_intermediate_size")
                ? dfly_geti(m, "dfly_hidden_correction_intermediate_size", -1)
                : s.n_embd;
            if (hc_ff <= 0) no("dfly_hidden_correction_intermediate_size must be positive");
        }
        if (enable_lc) {
            lc_rank = dfly_geti(m, "dfly_logit_correction_rank", 0);
            lc_ff = dfly_has(m, "dfly_logit_correction_intermediate_size")
                ? dfly_geti(m, "dfly_logit_correction_intermediate_size", -1)
                : s.n_embd;
            if (dfly_has(m, "dfly_logit_correction_num_slots")) {
                lc_slots = dfly_geti(m, "dfly_logit_correction_num_slots", -1);
                if (lc_slots < 0) no("dfly_logit_correction_num_slots must be non-negative");
            }
            if (lc_rank <= 0) no("dfly_logit_correction_rank %lld must be positive", (long long)lc_rank);
            if (lc_ff <= 0) no("dfly_logit_correction_intermediate_size must be positive");
        }

        depth = ctx->max_spec;
        if (dfly_has(m, "dfly_block_size")) {
            const int64_t cfg_blk = dfly_geti(m, "dfly_block_size", -1);
            if (sample_from_anchor && (cfg_blk < 1 || cfg_blk > 16))
                no("dfly_block_size %lld with dfly_sample_from_anchor=true must be in [1, 16]",
                   (long long)cfg_blk);
            else if (!sample_from_anchor && (cfg_blk < 2 || cfg_blk > 17))
                no("dfly_block_size %lld must be in [2, 17]", (long long)cfg_blk);
        }
        max_depth = dfly_max_depth(m);
        /* ADV_BLOCK requires block >= 2; causal draft attention keeps row 0 independent of row 1
         * when depth == 1 with sample_from_anchor=true. */
        block = sample_from_anchor ? std::max<int64_t>(depth, 2) : (depth + 1);
        block_lo = block > kShortBlock ? kShortBlock : 0;
        lo_rounds = block_lo > 0 ? (depth - (block - block_lo)) : 0;
        mask = (int32_t)dfly_geti(m, "dfly_mask_token_id", -1);
        window = dfly_geti(m, "dfly_context_local_window", 0);
        topk = dfly_geti(m, "dfly_target_index_topk", -1);
        auto ids = [&](const char* key, std::vector<int>& out) {
            out.clear();
            for_each_token(dfly_gets(m, key, ""), [&](const char* t, size_t) {
                char* e = nullptr;
                const long v = std::strtol(t, &e, 10);
                if (e == t) return false;
                out.push_back((int)v);
                return true;
            });
            if (out.size() == 1 && layers > 1) out.assign((size_t)layers, out[0]);
        };
        ids("dfly_target_kv_layers", kv);
        ids("dfly_target_index_layer", idx);
        const char* e = std::getenv("RADIANCE_HY4_DFLY");
#ifdef KTQ_TEST_HOOKS
        const char* sb = std::getenv("RADIANCE_HY4_DFLY_SABOTAGE");
        sabotage = sb && *sb && std::strcmp(sb, "0") != 0;
        const char* br = std::getenv("RADIANCE_HY4_DFLY_TEST_BREAK");
        break_store_late = br && std::strstr(br, "store_late");
        break_nsel_keep = br && std::strstr(br, "nsel_keep");
        break_chain_rows = br && std::strstr(br, "chain_rows");
#else
        sabotage = false;
        break_store_late = false;
        break_nsel_keep = false;
        break_chain_rows = false;
#endif
        if (const char* qt = std::getenv("RADIANCE_HY4_DFLY_QTEMP"); qt && *qt) {
            char* end = nullptr;
            const double v = std::strtod(qt, &end);
            if (end != qt && *end == 0 && v >= 0.05 && v <= 20.0) q_temp = v;
            else no("RADIANCE_HY4_DFLY_QTEMP='%s' is no number in [0.05, 20]", qt);
        }
        if (e && !std::strcmp(e, "0")) no("RADIANCE_HY4_DFLY=0");
        coupled = ctx->draft_coupling != 0;
        if (coupled && b && !rad_op_declared(b, "mtp_couple_propose"))
            no("--draft-coupling on: no loaded kernel library serves mtp_couple_propose (the "
               "spechub kernels)");
        if (coupled && depth > RAD_MTP_COUPLE_MAX_ROUNDS)
            no("--draft-coupling on with --num-speculative-tokens %d exceeds "
               "RAD_MTP_COUPLE_MAX_ROUNDS (%d)", (int)depth, RAD_MTP_COUPLE_MAX_ROUNDS);
        if (b && !rad_op_declared(b, "dfly_sel"))
            no("no loaded kernel library serves dfly_sel (libref, libavx and libr4d do)");
        if (depth < 1 || max_depth < 1 || depth > max_depth)
            no("--num-speculative-tokens %d: %s was trained at %d proposals and serves 1 to %d",
               (int)depth, variant_name(), (int)max_depth, (int)max_depth);
        /* The draft's heads are the sparse layers' (split_ranks splits those too); its MLP width
         * is the checkpoint's and is checked in the manifest (hyv4flash.cpp drafter()). */
        if (s.world > 1 && s.sparse.heads % s.world)
            no("the draft's %lld attention heads do not split evenly over %d ranks",
               (long long)s.sparse.heads, s.world);
        /* The correction's gate and up hold this rank's rows and its down this rank's columns, so
         * the chain's width splits over the same ranks. */
        if (enable_hc && s.world > 1 && hc_ff % s.world)
            no("the draft's %lld-wide hidden correction does not split evenly over %d ranks",
               (long long)hc_ff, s.world);
        if (enable_lc && s.world > 1 && lc_ff % s.world)
            no("the draft's %lld-wide logit correction does not split evenly over %d ranks",
               (long long)lc_ff, s.world);
        if (enable_lc && s.world > 1 && lc_rank > 0 && lc_rank % 8)
            no("dfly_logit_correction_rank %lld must be a multiple of 8 for tensor-parallel bf16 "
               "all_reduce", (long long)lc_rank);
        if (enable_lc && s.world > 1 && s.n_vocab % s.world)
            no("vocab_size %lld does not split evenly over %d ranks for logit correction out_proj",
               (long long)s.n_vocab, s.world);
        if (enable_lc && lc_slots > 0 && lc_slots < depth)
            no("dfly_logit_correction_num_slots %lld is smaller than draft depth %lld",
               (long long)lc_slots, (long long)depth);
        if (s.world > 1 && b && (!rad_op_declared(b, "all_gather") ||
                                 !rad_op_declared(b, "row_topk_merge")))
            no("tensor parallelism (%d ranks) needs all_gather and row_topk_merge for the draft "
               "head's vocabulary shards", s.world);
        if (mask < 0 || mask >= s.n_vocab)
            no("dfly_mask_token_id %d is outside the vocabulary (%lld)", (int)mask,
               (long long)s.n_vocab);
        if (window != 0)
            no("dfly_context_local_window %lld: a local window over the history is not built",
               (long long)window);
        if ((int64_t)kv.size() != layers || (int64_t)idx.size() != layers)
            no("dfly_target_kv_layers / dfly_target_index_layer name %zu / %zu layers for %lld "
               "draft layers", kv.size(), idx.size(), (long long)layers);
        for (size_t i = 0; i < kv.size() && i < idx.size(); ++i)
            for (int l : { kv[i], idx[i] })
                if (l < 1 || l >= s.n_layer || s.is_sliding[(size_t)l])
                    no("dfly target layer %d is not a sparse layer above 0", l);
        for (size_t i = 0; i < kv.size(); ++i)
            for (size_t j = 0; j < i; ++j)
                if (kv[i] == kv[j]) no("dfly_target_kv_layers names layer %d twice", kv[i]);
        if (topk != s.ix_group_topk * s.ix_pool)
            no("dfly_target_index_topk %lld is not group_topk * ratio (%lld)", (long long)topk,
               (long long)(s.ix_group_topk * s.ix_pool));
        idx_set.clear();
        for (int l : idx)
            if (std::find(idx_set.begin(), idx_set.end(), l) == idx_set.end()) idx_set.push_back(l);
        served = why.empty();
    }
    bool snaps(int l) const {
        return served && std::find(idx_set.begin(), idx_set.end(), l) != idx_set.end();
    }

    /* ---------------------------------------------------------------- the trunk's snapshots */
    /* P-09: the snapshot layers' selections live in two layer-major planes, so a single-span
     * step of a group that does not stream lets `qsa_select` write its layer's window directly
     * (no post-copy), and a non-selecting step clears every layer's counts with one fill.
     * Layer li's window starts at row `Snap::base` and is `g.max_tok` rows tall. */
    struct Snap {
        int layer = -1;
        int li = 0;             /* the plane's layer slot (declare order) */
        int64_t base = 0;       /* the plane row this layer's window starts at */
        int64_t width = 0;
    };
    std::vector<Snap> snap;
    rad_buf snap_sel = 0, snap_nsel = 0;      /* [L*T, G] i32 + [L*T] i32, PERSIST */
    rad_buf snap_ids = 0;                     /* taps only, the selection as group ids */
    rad_op op_sel = 0, op_nsel = 0, op_zero = 0, op_ids = 0;   /* shared by the layers */
    int64_t snap_t = 0;                       /* the plane's rows a layer (g.max_tok) */
    const Snap* snap_of(int l) const {
        for (const Snap& sn : snap)
            if (sn.layer == l) return &sn;
        return nullptr;
    }
    /* P-09: the window a snapshot layer's `qsa_select` writes when the step is single-span and
     * the group does not stream (the caller holds both step facts). */
    SelOut snap_out(int l) const {
        const Snap* sn = snap_of(l);
        return SelOut{ snap_sel, snap_nsel, sn->base };
    }
    /* Declared right after layer l's indexer (its `qsa_select` may write the plane's window). */
    int declare_snap(RadBuilder* b, Names& nm, const Shape& s, const Geom& g, int l,
                     const IndexWire& iw) {
        if (!snaps(l)) return RAD_OK;
        const int64_t T = g.max_tok, G = s.ix_group_topk;
        if (snap.empty()) {
            snap_t = T;
            const int64_t L = (int64_t)idx_set.size(), P = L * T;
            snap_sel = decl_b(b, nm.f("dfly.sel_snap"), RAD_I32, { P, G }, RAD_BUF_PERSIST);
            snap_nsel = decl_b(b, nm.f("dfly.nsel_snap"), RAD_I32, { P }, RAD_BUF_PERSIST);
            if (!snap_sel || !snap_nsel) return RAD_E_INVAL;
            op_sel = decl_copy(b, T, G, RAD_I32, iw.sel, snap_sel);
            op_nsel = decl_copy(b, T, 1, RAD_I32, iw.nsel, snap_nsel);
            op_zero = mk(b, "fill", { RAD_RANGE("M", 1, P), RAD_INT("n", 1), RAD_STR("dtype", "i32") },
                         {}, {}, { snap_nsel });
            HY4_NEED(op_sel && op_nsel, "cast (i32)");
            HY4_NEED(op_zero, "fill (i32)");
            if (taps_on() && iw.sel_ids) {
                snap_ids = decl_b(b, nm.f("dfly.sel_snap_ids"), RAD_I32, { P, G }, RAD_BUF_PERSIST);
                if (!snap_ids) return RAD_E_INVAL;
                op_ids = decl_copy(b, T, G, RAD_I32, iw.sel_ids, snap_ids);
                HY4_NEED(op_ids, "cast (i32)");
            }
        }
        Snap sn;
        sn.layer = l;
        sn.li = (int)snap.size();
        sn.base = sn.li * T;
        sn.width = G;
        snap.push_back(sn);
        return RAD_OK;
    }
    /* Issued after layer l's Indexer::step, before its attention (whose kv_resolve may rewrite
     * `ix.selected` in place). `direct`: the step's `qsa_select` wrote the plane's window
     * itself, so a selecting layer copies only the tap's group ids (P-09). */
    void snap_step(RadCtx* c, int l, const IndexWire& iw, bool select, QueryRows rows,
                   bool direct) const {
        const Snap* sn = snap_of(l);
        if (!sn || !rows.n) return;
        if (select) {
            if (direct && !op_ids) return;
            rows.spans([&](int64_t orig, int64_t compact, int64_t n) {
                if (!direct) {
                    RAD_ISSUE_N(c, op_sel, n, brow_slice(iw.sel, compact, n, sn->width),
                                brow_slice(snap_sel, sn->base + orig, n, sn->width));
                    RAD_ISSUE_N(c, op_nsel, n, brow_slice(iw.nsel, compact, n, 1),
                                brow_slice(snap_nsel, sn->base + orig, n, 1));
                }
                /* the tap's group ids (`op_tap_select`) always land on the wire */
                if (op_ids)
                    RAD_ISSUE_N(c, op_ids, n, brow_slice(iw.sel_ids, compact, n, sn->width),
                                brow_slice(snap_ids, sn->base + orig, n, sn->width));
            });
        } else if (!break_nsel_keep && sn == &snap.front()) {
            /* One fill clears every layer's counts (P-09). The rows outside this step's spans
             * ride along: a row the step did not query cannot be an anchor of the draft pass
             * that follows it, so no reader sees a difference from the per-span clear. */
            RAD_ISSUE_N(c, op_zero, (int64_t)snap.size() * snap_t,
                        brows(snap_nsel, (int64_t)snap.size() * snap_t));
        }
    }

    /* ---------------------------------------------------------------- the query pass */
    /* A linear of the draft: a bf16 weight is one `gemm_nt` over the manifest's handle (as ever);
     * a quantised one (IQ8R, int8, the rotated forms the trunk's `Lin` reads, hyv4flash_common.h)
     * is a Lin that quantises its own input into the rank's code pair and runs the int8 GEMM. The
     * encoding is the container's, nothing here chooses it. */
    struct Proj {
        Lin lin{};
        bool q = false;
        rad_op op = 0;
        rad_weight w = 0;
        /* A private code pair (the chain's: its ops are issued once a step, so the planner, which
         * places a buffer by where its ops are declared, must not share the trunk's pair with
         * whatever is declared after them); empty = the rank's shared pair. */
        rad_buf q8 = 0, s8 = 0;
        int64_t g8 = 0;
        bool ok() const { return q ? (lin.is_ktq() ? lin.op_ktq != 0 : lin.op != 0) : op != 0; }
    };
    struct Layer {
        int kvl = 0, ixl = 0;
        bool post = true;
        rad_weight attn_norm = 0, ffn_norm = 0, q_a = 0, qa_norm = 0, q_b = 0, kv_a = 0,
                   kv_norm = 0, kv_b = 0, gate = 0, out = 0, post_norm = 0, sinks = 0, gu = 0,
                   down = 0;
        rad_buf tab = 0, len = 0, cnt = 0;
        rad_buf q_b_out = 0;
        Proj p_qa, p_qb, p_kva, p_gate, p_out, p_gu, p_down;
        rad::ktq::KtqAq aq_in{}, aq_qb{}, aq_out{}, aq_gu{}, aq_down{};
        rad::ktq::KtqNtPrep prep_in{}, prep_qb{}, prep_out{}, prep_gu{};
        rad_op op_tab = 0, op_attn_norm = 0, op_qa_norm = 0, op_qn = 0,
               op_qr = 0, op_q_rope = 0, op_qsplit = 0, op_kv_norm = 0, op_k_rope = 0,
               op_store = 0, op_store_stream = 0, op_resolve = 0, op_absorb = 0, op_attn = 0,
               op_expand = 0, op_expand_gate = 0, op_gmul = 0, op_post = 0, op_add1 = 0,
               op_ffn_norm = 0, op_silu = 0, op_add2 = 0;
        /* D-01: the trunk's fused producers, each byte-identical to the chain of separate
         * launches it replaces (radiance:docs/OPS.md), hence 0 where the pair is kept: the norm that
         * writes its readers' codes (rmsnorm_had_quant_i8g), the expansion with the gate and the
         * o_proj quantiser (mla_expand_gate_had_quant_i8g), the MLP's activation with the down
         * quantiser (gated_had_quant_i8g), the cache row's norm, key rotary and store
         * (mla_row_norm_rope_store), and the residual add with the norm after it (add_rmsnorm). */
        rad_op op_attn_norm_q = 0, op_qa_norm_q = 0, op_ffn_norm_q = 0, op_row_q = 0,
               op_expand_q = 0, op_gated = 0, op_final_add = 0;
        rad_op op_ar_ffn_norm_q = 0, op_ar_next_norm_q = 0, op_gu_gated = 0;
        int64_t gu_gated_rows = 0;
        bool ra = false;   /* whether q_a writes `qa_raw` (the fused q residual norm reads it) */
        rad_op op_tap_tab = 0;
        Tap t_in{}, t_qres{}, t_row{}, t_gate{}, t_oproj{}, t_out{}, t_mid{}, t_ffn_in{}, t_mlp{},
            t_resid{}, t_len{};
        rad_buf tap_tab = 0;
    };
    struct Step {
        rad_buf rowk = 0;   /* the chain's one row-index plane (Dfly::rowk); round k fills rows k */
        rad_weight c_slot_scale_k = 0;   /* DFly2.1: 1-element alias of dfly.correct_slot_scale[k] */
        rad_op op_rowk = 0, op_pe = 0, op_en = 0,
               op_silu = 0, op_silu_split = 0, op_add = 0, op_slot_scale = 0, op_lc_add = 0,
               op_lc_fused = 0, op_head = 0, op_head_slice = 0, op_lcast = 0, op_topk = 0,
               op_ctopk = 0, op_tok = 0, op_prev = 0, op_gcp = 0, op_ucp = 0;
        rad_op op_rowk_lo = 0;   /* rowk at the short block's stride (rounds < lo_rounds) */
        /* --draft-coupling: the sampled proposal (and, sabotaged, the shortlist's ids replaced
         * first) */
        rad_op op_couple = 0, op_csab = 0;
        rad_op op_rerank = 0;   /* ktqi_rerank over trunk ktqi output.weight */
        rad_weight rr_w[3] = {};
        rad_op op_gather = 0, op_merge = 0;   /* TP: the vocabulary shards' merge; 0 at one rank */
        Tap t_corr{}, t_logits{}, t_idx{}, t_val{};
    };
    Shape s{};
    Geom g{};
    Codes df_codes{};
    rad::ktq::KtqAqBuf aq_chain_buf{}, aq_cd_buf{};
    rad::ktq::KtqNtPrepBuf prep_chain_buf{};
    rad::ktq::KtqAq aq_fuse{}, aq_chain{}, aq_cd{};
    rad::ktq::KtqNtPrep prep_chain{};
    rad::ktq::KtqDenseWeight ktq_head{};
    int64_t head_rows = 0, head_col_off = 0;
    bool head_use_pad = false, head_use_span = false;
    int64_t Md = 0, M_chain = 0, W = 0, R = 8, E = 0, Cw = 0, H = 0, L = 0, RO = 0, N = 0, VD = 0, Q = 0, F = 0;
    rad_kvgroup kvg = 0;
    rad_weight token = 0, head = 0, fusion = 0, f_enorm = 0, f_hnorm = 0, f_gate = 0,
               f_gate1 = 0, f_gate2 = 0, c_hnorm = 0, c_enorm = 0, c_gate = 0, c_up = 0,
               c_down = 0, lc_out = 0, lc_slot_scale = 0, out_norm = 0;
    rad_buf final_hidden = 0;
    rad_buf x = 0, xn = 0, y = 0, ffgu = 0, ffo = 0, qa = 0, q = 0, q_flat = 0, q_nope = 0,
            q_rope = 0, row = 0, q_lat = 0, lat = 0, ao = 0, gt = 0, ag = 0, o = 0, z = 0;
    rad_buf qa_raw = 0;   /* D-01: q_a's output, which a fused q residual norm reads */
    rad_buf row0 = 0, row1 = 0, row2 = 0, ea = 0, eb = 0, th = 0, cat = 0, fu = 0, fu_g = 0;
    rad_buf rowk = 0;   /* [M_chain] k-major: every round's rows of z, for the one gather */
    rad_buf zk = 0, pe = 0, ccat = 0, cg = 0, cup = 0, cgu = 0, cff = 0, cd = 0, zc = 0,
            lc_low = 0, lc_delta = 0, logits = 0, head_pad = 0, lbf = 0,
            cidx = 0, cval = 0, prev = 0, tokens = 0;
    rad_buf pairs = 0, gath = 0;   /* TP: this rank's top-R as (id, value) pairs, every rank's */
    /* --draft-coupling: the planes the engine binds by name (one draw a drafting row, one state a
     * (chain step, row)) */
    rad_buf couple_draws = 0, couple_state = 0;
    rad_op op_ar_o = 0, op_ar_y = 0, op_ar_c = 0;   /* TP: the layers' two reductions and the chain's; 0 at one rank */
    rad_buf ident = 0;   /* taps: [max_seqs, P] the identity table */
    int64_t ident_w = 0;
    struct ChainCodes { int64_t k = 0, g8 = 0; rad_buf q8 = 0, s8 = 0; };
    std::vector<ChainCodes> chain_codes;
    Proj p_fuse, c_g, c_u, c_d, c_out;   /* fusion and correction linears */
    rad_op op_rowk_1 = 0, op_zk = 0, op_hn = 0, op_head_all = 0, op_head_slice = 0;   /* hoisted chain ops */
    rad_op op_embed = 0, op_row0 = 0, op_row1 = 0, op_row2 = 0, op_ea = 0, op_ea1 = 0, op_ea2 = 0,
           op_th = 0, op_fen = 0, op_fhn = 0, op_fgate = 0, op_fgate1 = 0, op_fgate2 = 0,
           op_fadd = 0, op_fadd1 = 0, op_fadd2 = 0, op_scatter = 0, op_scatter1 = 0,
           op_scatter2 = 0, op_final = 0, op_sabotage = 0;
    rad_op op_final_add = 0;   /* D-01: the last add with the final norm in one launch */
    rad_op op_row0_lo = 0, op_row1_lo = 0, op_row2_lo = 0;   /* fusion rows at short-block stride */
    rad_op op_ident = 0;
    std::vector<Layer> lay;
    std::vector<Step> steps;
    Tap t_embed{}, t_fused{}, t_final{}, t_tokens{}, t_slot{}, t_pos{}, t_anchor{};

    /* An i32 copy from an operand the core hands the pass (no buffer to read). */
    static rad_op raw_copy(RadBuilder* b, int64_t rows, rad_buf out) {
        return mk(b, "cast",
                  { RAD_RANGE("M", 1, rows), RAD_INT("n", 1), RAD_STR("from", "i32"),
                    RAD_STR("to", "i32") },
                  {}, {}, { out });
    }
    /* A weight stored as several planes (codes and a scale, ...): a quantised one. */
    static bool quantised(RadBuilder* b, const char* name) {
        RadEncoding e{};
        return b && weight_enc(b, name, &e) && e.n_planes > 1;
    }
    /* The encodings a draft linear is read in: the trunk's (Lin), including ktqi (cub / mad). */
    static bool lin_reads(const RadEncoding& e) {
        return linear_is_w8(e) || (linear_is_w8h(e) && linear_w8h_form(e) == W8hForm::I8) ||
               linear_is_wnh(e) || ktqi_encoding_is(&e);
    }
    rad_weight wt(const char* name) const {
        auto it = w.find(name);
        return it == w.end() ? 0 : it->second;
    }

    /* After the manifest (hyv4flash.cpp drafter(), which recorded the handles in `w`). Checks
     * every handle first and declares nothing when one is missing (a quantised linear), so a
     * declined drafter leaves no op behind. */
    int declare(RadBuilder* b, Names& nm, const Shape& shape, const Geom& geom, rad_weight tok_w,
                rad_weight head_w, rad_buf fh, rad_kvgroup sparse_group, const IndexWire& iw,
                const rad::ktq::KtqDenseWeight* head_ktq = nullptr) {
        if (!served) return RAD_OK;
        s = shape;
        g = geom;
        E = s.n_embd;
        Cw = (enable_lc ? lc_ff : hc_ff) / s.world;
        const AttnGeom& a = s.sparse_r;   /* this rank's heads */
        H = a.heads;
        F = ff / s.world;                 /* this rank's MLP width (drafter() checked it divides) */
        L = s.kv_lora;
        RO = a.qk_rope;
        N = a.qk_nope;
        VD = a.v;
        Q = a.qk();
        kvg = sparse_group;
        final_hidden = fh;
        head = head_w;
        ktq_head = (head_ktq && head_ktq->is_ktqi) ? *head_ktq : rad::ktq::KtqDenseWeight{};
        W = s.ix_group_topk + std::max<int64_t>(2, (block + s.ix_pool - 1) / s.ix_pool);
        const int64_t S = g.max_seqs;
        Md = std::min<int64_t>(g.max_tok, S * block);
        M_chain = enable_lc ? std::max<int64_t>(S, std::min<int64_t>(Md, depth * S))
                            : (depth * S);
        if (!head && !ktq_head.is_ktqi && why.empty())
            why = "the trunk lm_head has no draft-readable handle";
        /* Padded or replicated ktqi output.weight is served cleanly via proj_span or head_pad slice. */
        head_rows = ktq_head.is_ktqi ? (ktq_head.rows > 0 ? ktq_head.rows : g.n_vocab) : g.n_vocab;
        head_col_off = !ktq_head.is_ktqi ? 0
                     : ktq_head.replicated ? g.vocab_off
                     : (ktq_head.span_lo > 0 ? (g.vocab_off - ktq_head.span_lo) : 0);
        const int64_t head_max_rows = enable_lc ? M_chain : S;
        head_use_span = ktq_head.is_ktqi && ktq_head.replicated && ktq_head.r16 && s.world > 1 &&
                        head_rows >= g.n_vocab_all && (g.vocab_off % 128) == 0 &&
                        (g.n_vocab % 128) == 0 && std::strcmp(ktq_head.act, "f16") == 0 &&
                        head_max_rows <= KTQI_SPAN_MAX_ROWS &&
                        rad_op_declared(b, KTQI_OP_NT);
        head_use_pad = ktq_head.is_ktqi && !head_use_span &&
                       (head_rows != g.n_vocab || head_col_off != 0);
        /* The handles, all or nothing. */
        /* A linear stored quantised has no manifest handle: its Lin declares it (proj_declare);
         * drafter() already declined the encodings none can read. */
        auto need_full = [&](const char* full, rad_weight& h, bool linear = false) {
            h = wt(full);
            if (!h && !(linear && quantised(b, full)) && why.empty())
                why = std::string("'") + full + "' is stored " + (linear ? "in a form no draft "
                      "linear reads" : "quantised, and only a draft linear may be") +
                      " (bf16 or f32 here)";
        };
        auto need = [&](const char* name, rad_weight& h, bool linear = false) {
            need_full(nm.f("%s", name), h, linear);
        };
        token = tok_w;
        if (own_embed) need("dfly.token_embd.weight", token);
        need("dfly.fusion.weight", fusion, true);
        need("dfly.fusion_embed_norm.weight", f_enorm);
        need("dfly.fusion_hidden_norm.weight", f_hnorm);
        need("dfly.fusion_gate", f_gate);
        if (fuse012) {
            need("dfly.fusion_gate1", f_gate1);
            need("dfly.fusion_gate2", f_gate2);
        }
        if (enable_hc || enable_lc) {
            need("dfly.correct_hidden_norm.weight", c_hnorm);
            need("dfly.correct_embed_norm.weight", c_enorm);
            need("dfly.correct_gate.weight", c_gate, true);
            need("dfly.correct_up.weight", c_up, true);
            need("dfly.correct_down.weight", c_down, true);
        }
        if (enable_lc) {
            need("dfly.correct_out.weight", lc_out, true);
            if (lc_slots > 0) need("dfly.correct_slot_scale", lc_slot_scale);
        }
        need("dfly.output_norm.weight", out_norm);
        lay.assign((size_t)layers, Layer{});
        for (int64_t i = 0; i < layers; ++i) {
            Layer& d = lay[(size_t)i];
            d.kvl = kv[(size_t)i];
            d.ixl = idx[(size_t)i];
            d.post = post.size() > (size_t)i ? post[(size_t)i] != 0 : true;
            auto n = [&](const char* leaf) { return nm.f("dfly.blk.%lld.%s", (long long)i, leaf); };
            auto get = [&](const char* leaf, rad_weight& h, bool linear = false) {
                need_full(n(leaf), h, linear);
            };
            get("attn_norm.weight", d.attn_norm);
            get("ffn_norm.weight", d.ffn_norm);
            get("attn_q_a.weight", d.q_a, true);
            get("attn_q_a_norm.weight", d.qa_norm);
            get("attn_q_b.weight", d.q_b, true);
            get("attn_kv_a.weight", d.kv_a, true);
            get("attn_kv_a_norm.weight", d.kv_norm);
            get("attn_kv_b.weight", d.kv_b);
            get("attn_gate.weight", d.gate, true);
            get("attn_output.weight", d.out, true);
            if (d.post) get("attn_post_norm.weight", d.post_norm);
            get("attn_sinks.weight", d.sinks);
            get("ffn_gate_up.weight", d.gu, true);
            get("ffn_down.weight", d.down, true);
        }
        if (!why.empty()) {
            served = false;
            return RAD_OK;
        }
        df_codes = Codes{};
        df_codes.b = b;
        df_codes.nm = &nm;
        df_codes.rows = std::max<int64_t>(Md, M_chain);
        df_codes.init_ktq("dfly", {
            { 2 * E, 2 },
            { E, 6 },
            { s.q_lora, 2 },
            { H * VD, 2 },
            { F, 2 },
            { Cw > 0 ? Cw : 128, 2 },
            { lc_rank > 0 ? lc_rank : 128, 2 },
        });
        const CodesScope df_codes_scope(&df_codes);

        auto bf = [&](const char* n, std::initializer_list<int64_t> sh) {
            return decl_b(b, nm.f("dfly.%s", n), RAD_BF16, sh);
        };
        auto i32 = [&](const char* n, std::initializer_list<int64_t> sh, int flags = 0) {
            return decl_b(b, nm.f("dfly.%s", n), RAD_I32, sh, flags);
        };
        const int64_t Vr = g.n_vocab;
        tokens = i32("tokens", { S, depth }, RAD_BUF_PERSIST);
        x = bf("x", { Md, E });
        xn = bf("xn", { Md, E });
        y = bf("y", { Md, E });
        ffgu = bf("ffn_gate_up", { Md, 2 * F });
        ffo = bf("ffn_act", { Md, F });
        qa = bf("q_a", { Md, s.q_lora });
        q = bf("q", { Md, H, Q });
        q_nope = bf("q_nope", { Md, H * N });
        q_rope = bf("q_rope", { Md, H * RO });
        row = bf("kv_row", { Md, L + RO });
        q_lat = bf("q_latent", { Md, H * L });
        lat = bf("attn_latent", { Md, H * L });
        ao = bf("attn_value", { Md, H * VD });
        gt = bf("attn_gate", { Md, H * VD });
        ag = bf("attn_gated", { Md, H * VD });
        o = bf("o_proj", { Md, E });
        z = bf("final", { Md, E });
        row0 = i32("row0", { S });
        ea = bf("anchor_embed", { S, E });
        th = bf("target_hidden", { S, E });
        cat = bf("fusion_in", { S, 2 * E });
        fu = bf("fusion_out", { S, E });
        if (fuse012) {
            fu_g = bf("fusion_gated", { S, E });
            eb = bf("slot_embed", { S, E });
            if (block > 1) row1 = i32("row1", { S });
            if (block > 2) row2 = i32("row2", { S });
            if (!fu_g || !eb || (block > 1 && !row1) || (block > 2 && !row2)) return RAD_E_INVAL;
        }
        /* D-02 (#88): the chain's rows of z do not change once the final norm has run, so every
         * round's are gathered and normalised in one launch each, k-major (round k at rows
         * [k * n, (k + 1) * n) of a pass of n sequences), and each round reads its own rows. A row's
         * norm does not depend on how many rows its launch carries (libr4d's kR4dSumLanes), so the
         * bytes are the per-round launches'. */
        rowk = i32("rowk", { M_chain });
        zk = bf("chain_hidden", { M_chain, E });
        /* The anchors' raw embeddings from the fusion (B) through round 0, then each round's
         * previous proposal's. */
        pe = bf("chain_prev_embed", { S, E });
        if (enable_hc || enable_lc) {
            ccat = bf("chain_in", { M_chain, 2 * E });
            /* gate and up each into a buffer of its own, then copied into the halves silu_mul reads
             * (when silu_mul_split is absent): a GEMM output as a column half of one [S, 2*Cw]
             * buffer is strided once two sequences draft, and libr4d's GEMMs refuse a strided
             * output. At TP each holds this rank's width: gate's and up's rows and down's input. */
            cg = bf("chain_gate", { S, Cw });
            cup = bf("chain_up", { S, Cw });
            cff = bf("chain_act", { S, Cw });
            prev = i32("prev", { S });
            if (!ccat || !cg || !cup || !cff || !prev) return RAD_E_INVAL;
        }
        if (enable_hc) {
            cd = bf("chain_delta", { S, E });
            zc = bf("corrected", { S, E });
            if (!cd || !zc) return RAD_E_INVAL;
        } else if (enable_lc) {
            /* Keep lc_low persistent (a few KB at rank 128) so shared c_d/op_ar_c/c_out ops cannot
             * alias transient loop buffers even when lc_slots == 0. */
            lc_low = decl_b(b, nm.f("dfly.lc_low"), RAD_BF16, { S, lc_rank }, RAD_BUF_PERSIST);
            if (!lc_low) return RAD_E_INVAL;
        }
        logits = decl_b(b, nm.f("dfly.logits"), RAD_F32, { enable_lc ? M_chain : S, Vr });
        if (head_use_pad) {
            head_pad = decl_b(b, nm.f("dfly.logits_pad"), RAD_F32,
                              { enable_lc ? M_chain : S, head_rows });
            if (!head_pad) return RAD_E_INVAL;
        }
        cidx = i32("cand_idx", { S, R });
        /* f32: row_topk's and row_topk_merge's `val` is f32 by the op's contract (radiance:docs/OPS.md,
         * libref's shape hook), whatever the logits' dtype; libr4d's kernels write f32 there. A bf16
         * plane here took the card's 4-byte values in 2-byte slots (rows overlapping, the last ones
         * past the buffer): harmless to greedy proposals (ids only), fatal to a coupled law. */
        cval = decl_b(b, nm.f("dfly.cand_val"), RAD_F32, { S, R });
        if (coupled) {
            /* The engine finds the two planes by these names (core/engine_draft.cpp) and stages
             * the draws in the query pass's sequence order, which is the chain's row order. */
            couple_draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                                  { S, (int64_t)RAD_MTP_COUPLE_DRAW_WORDS }, RAD_BUF_PERSIST);
            couple_state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                                  { depth, S, (int64_t)RAD_MTP_COUPLE_STATE_WORDS }, RAD_BUF_PERSIST);
            if (!couple_draws || !couple_state) return RAD_E_INVAL;
        }
        if (s.world > 1) {
            pairs = decl_b(b, nm.f("dfly.cand_pairs"), RAD_F32, { S, R, 2 });
            gath = decl_b(b, nm.f("dfly.cand_gathered"), RAD_F32, { S, s.world * R, 2 });
            if (!pairs || !gath) return RAD_E_INVAL;
        }
        if (!tokens || !x || !xn || !y || !ffgu || !ffo || !qa || !q || !q_nope ||
            !q_rope || !row || !q_lat || !lat || !ao || !gt || !ag || !o || !z || !row0 || !ea ||
            !th || !cat || !fu || !rowk || !zk || !pe || !logits || !cidx || !cval)
            return RAD_E_INVAL;
        for (int64_t i = 0; i < layers; ++i) {
            Layer& d = lay[(size_t)i];
            d.tab = decl_b(b, nm.f("dfly.sel.%lld", (long long)i), RAD_I32, { Md, W });
            d.len = decl_b(b, nm.f("dfly.len.%lld", (long long)i), RAD_I32, { Md });
            d.cnt = decl_b(b, nm.f("dfly.count.%lld", (long long)i), RAD_I32, { Md });
            if (!d.tab || !d.len || !d.cnt) return RAD_E_INVAL;
        }

        auto gemm = [&](int64_t rows, int64_t n_out, int64_t k, rad_weight wgt, rad_buf in,
                        rad_buf out) {
            return mk(b, "gemm_nt",
                      { RAD_RANGE("M", 1, rows), RAD_INT("N", n_out), RAD_INT("K", k),
                        RAD_STR("dtype", "bf16") },
                      { wgt }, { in }, { out });
        };
        /* One draft linear: a bf16 weight is the manifest's handle under gemm_nt; a quantised one a
         * Lin over the container's own encoding (this rank's slice at TP, as the trunk's). */
        auto linear = [&](Proj& p, const std::string& base, int grp, int64_t rows, int64_t n_out,
                        int64_t n_in, rad_weight plain_w, rad_buf in, rad_buf out, int shard,
                        std::initializer_list<int64_t> parts, bool persist = false,
                        int64_t code_rows = 0) -> int {
            const std::string wn = base + ".weight";
            const char* wnc = nm.f("%s", wn.c_str());
            if (!quantised(b, wnc)) {
                p.w = plain_w;
                p.op = gemm(rows, n_out, n_in, plain_w, in, out);
                return p.op ? RAD_OK : RAD_E_INVAL;
            }
            p.q = true;
            p.lin.mapped = true;   /* the manifest made the name map */
            if (s.world <= 1) shard = RAD_SHARD_NONE;
            ActFP8 a{};
            a.x = in;
            RadEncoding we{};
            const bool have_we = weight_enc(b, wnc, &we);
            if (persist && !(have_we && ktqi_encoding_is(&we))) {
                const int64_t g8 = linear_w8h_group(we);
                bool have = false;
                for (const auto& c : chain_codes)
                    if (c.k == n_in && c.g8 == g8) {
                        p.q8 = c.q8;
                        p.s8 = c.s8;
                        have = true;
                    }
                if (!have) {
                    ChainCodes c;
                    c.k = n_in;
                    c.g8 = g8;
                    c.q8 = decl_b(b, nm.f("dfly.chain_codes.%lld.%lld.q8", (long long)n_in, (long long)g8),
                                  RAD_I8, { code_rows ? code_rows : rows, n_in }, RAD_BUF_PERSIST);
                    c.s8 = decl_b(b, nm.f("dfly.chain_codes.%lld.%lld.s8", (long long)n_in, (long long)g8),
                                  RAD_F32, { code_rows ? code_rows : rows, (n_in + g8 - 1) / g8 },
                                  RAD_BUF_PERSIST);
                    if (!c.q8 || !c.s8) return RAD_E_INVAL;
                    chain_codes.push_back(c);
                    p.q8 = c.q8;
                    p.s8 = c.s8;
                }
                p.g8 = g8;
                a.q8 = p.q8;
                a.s8 = p.s8;
                a.g8 = g8;
            }
            return p.lin.declare(b, nm, g, nm.f("%s", base.c_str()), n_out, n_in, shard,
                                 grp_layer(grp), { wnc }, a, out, rows,
                                 s.world <= 1 ? std::initializer_list<int64_t>{} : parts);
        };
        auto add = [&](int64_t rows, rad_buf a1, rad_buf a2, rad_buf out) {
            return mk(b, "add", { RAD_RANGE("M", 1, rows), RAD_INT("n", E), RAD_STR("dtype", "bf16") },
                      {}, { a1, a2 }, { out });
        };
        auto gather = [&](int64_t rows, rad_buf src, rad_buf ix, rad_buf out) {
            const RadParam ps[] = { RAD_RANGE("M", 1, rows), RAD_INT("n", E),
                                    RAD_STR("dtype", "bf16") };
            const rad_op h = rad_decl_op(b, "gather_rows", ps, 3, nullptr, 0);
            return ix ? rw(b, h, { src, ix }, { out }) : rw(b, h, { src }, { out });
        };
        auto iota = [&](int64_t start, rad_buf out, int64_t stride) {
            return mk(b, "iota",
                      { RAD_RANGE("M", 1, S), RAD_INT("start", start), RAD_INT("step", stride) },
                      {}, {}, { out });
        };

        auto predecl_base = [&](Proj& p, const std::string& base, int grp, int64_t n_out,
                                int64_t n_in, int shard,
                                std::initializer_list<int64_t> parts = {}) -> int {
            const std::string wn = base + ".weight";
            const char* wnc = nm.f("%s", wn.c_str());
            if (!quantised(b, wnc)) return RAD_OK;
            p.lin.mapped = true;
            return p.lin.declare_weight(
                b, nm, g, nm.f("%s", base.c_str()), n_out, n_in,
                s.world <= 1 ? RAD_SHARD_NONE : shard, grp_layer(grp), { wnc },
                s.world <= 1 ? std::initializer_list<int64_t>{} : parts);
        };
        /* A: the block's embeddings, straight into the residual (D-02: no copy of the block). */
        op_embed = mk(b, "embed_lookup",
                      { RAD_RANGE("M", 1, Md), RAD_INT("n_embd", E), RAD_INT("n_vocab", s.n_vocab),
                        RAD_STR("dtype", "bf16") },
                      { token }, {}, { x });
        HY4_NEED(op_embed, "embed_lookup");
        RAD_ARCH_TRY(t_embed.declare(b, nm, Md, "dfly.embed", -1, RAD_BF16, E, x));
        /* B: the fusion into each anchor row (and slots 1, 2 for fuse012). The anchors' raw
         * embeddings are gathered once, before the fusion overwrites those rows of x, and kept in
         * `pe` for the chain's first round. */
        op_row0 = iota(0, row0, block);
        if (block_lo) op_row0_lo = iota(0, row0, block_lo);
        op_ea = gather(S, x, row0, pe);
        op_th = gather(S, final_hidden, 0, th);
        op_fen = decl_rmsnorm(b, S, E, dfly_eps, f_enorm, pe, cat);
        op_fhn = decl_rmsnorm(b, S, E, dfly_eps, f_hnorm, th, cat);
        const int gtop = (int)(s.n_layer + layers);   /* the drafter's model-level weights' group */
        RAD_ARCH_TRY(predecl_base(p_fuse, "dfly.fusion", gtop, E, 2 * E, RAD_SHARD_NONE));
        if (p_fuse.lin.is_ktq()) {
            RAD_ARCH_TRY(aq_fuse.declare(b, S, 2 * E, "none", 0.0, 0.0, RAD_BF16,
                                         { &p_fuse.lin.ktq }, &df_codes.ktq_aq, cat, 0, 0, 0));
            p_fuse.lin.ktq_aq = aq_fuse.any() ? &aq_fuse : nullptr;
            p_fuse.lin.ktq_aq_plane = 0;
        }
        RAD_ARCH_TRY(linear(p_fuse, "dfly.fusion", gtop, S, E, 2 * E, fusion, cat, fu, RAD_SHARD_NONE, {}));
        const rad_buf fg_out = fuse012 ? fu_g : fu;
        op_fgate = mk(b, "mul_weight", { RAD_RANGE("M", 1, S), RAD_INT("n", E), RAD_STR("dtype", "bf16") },
                      { f_gate }, { fu }, { fg_out });
        op_fadd = add(S, pe, fg_out, ea);
        op_scatter = mk(b, "scatter_rows",
                        { RAD_RANGE("M", 1, S), RAD_INT("n", E), RAD_STR("dtype", "bf16") }, {},
                        { ea, row0, x }, { x });
        HY4_NEED(op_row0, "iota");
        HY4_NEED(!block_lo || op_row0_lo, "iota");
        HY4_NEED(op_ea && op_th, "gather_rows");
        HY4_NEED(op_fen && op_fhn, "rmsnorm");
        HY4_NEED(p_fuse.ok() && op_fgate && op_fadd, "gemm_nt / mul_weight / add");
        HY4_NEED(op_scatter, "scatter_rows");
        RAD_ARCH_TRY(t_fused.declare(b, nm, S, "dfly.fused", -1, RAD_BF16, E, ea));
        if (fuse012 && block > 1) {
            op_row1 = iota(1, row1, block);
            if (block_lo > 1) op_row1_lo = iota(1, row1, block_lo);
            op_ea1 = gather(S, x, row1, eb);
            op_fgate1 = mk(b, "mul_weight",
                           { RAD_RANGE("M", 1, S), RAD_INT("n", E), RAD_STR("dtype", "bf16") },
                           { f_gate1 }, { fu }, { fu_g });
            op_fadd1 = add(S, eb, fu_g, ea);
            op_scatter1 = mk(b, "scatter_rows",
                             { RAD_RANGE("M", 1, S), RAD_INT("n", E), RAD_STR("dtype", "bf16") }, {},
                             { ea, row1, x }, { x });
            HY4_NEED(op_row1 && (!(block_lo > 1) || op_row1_lo), "iota");
            HY4_NEED(op_ea1 && op_fgate1 && op_fadd1 && op_scatter1,
                     "gather_rows / mul_weight / add / scatter_rows");
        }
        if (fuse012 && block > 2) {
            op_row2 = iota(2, row2, block);
            if (block_lo > 2) op_row2_lo = iota(2, row2, block_lo);
            op_ea2 = gather(S, x, row2, eb);
            op_fgate2 = mk(b, "mul_weight",
                           { RAD_RANGE("M", 1, S), RAD_INT("n", E), RAD_STR("dtype", "bf16") },
                           { f_gate2 }, { fu }, { fu_g });
            op_fadd2 = add(S, eb, fu_g, ea);
            op_scatter2 = mk(b, "scatter_rows",
                             { RAD_RANGE("M", 1, S), RAD_INT("n", E), RAD_STR("dtype", "bf16") }, {},
                             { ea, row2, x }, { x });
            HY4_NEED(op_row2 && (!(block_lo > 2) || op_row2_lo), "iota");
            HY4_NEED(op_ea2 && op_fgate2 && op_fadd2 && op_scatter2,
                     "gather_rows / mul_weight / add / scatter_rows");
        }

        /* TP: the two exact reductions a layer, the output projection's and the MLP's partial sums
         * (one op each, shared by the layers), before the post norm and the residual add. */
        {
            int rc = RAD_OK;
            op_ar_o = decl_all_reduce(b, g, E, o, &rc);
            RAD_ARCH_TRY(rc);
            op_ar_y = decl_all_reduce(b, g, E, y, &rc);
            RAD_ARCH_TRY(rc);
        }
        /* C, D: the layers, each with its table. */
        const double scale = 1.0 / std::sqrt((double)Q);
        const int64_t half = (L + RO) / 2;
        for (int64_t i = 0; i < layers; ++i) {
            Layer& d = lay[(size_t)i];
            if (!snap_of(d.ixl)) return RAD_E_INVAL;   /* the draft layer's trunk selection */
            const int li = (int)i;
            d.op_tab = mk(b, "dfly_sel",
                          { RAD_RANGE("M", 1, Md), RAD_INT("blocks_in", s.ix_group_topk),
                            RAD_INT("blocks", W), RAD_INT("ratio", s.ix_pool),
                            RAD_INT("seqs", S) },
                          {}, { snap_sel, snap_nsel }, { d.tab, d.len, d.cnt });
            HY4_NEED(d.op_tab, "dfly_sel");
            d.op_attn_norm = decl_rmsnorm(b, Md, E, dfly_eps, d.attn_norm, x, xn);
            RAD_ARCH_TRY(d.t_in.declare(b, nm, Md, "dfly.attn_in_norm", li, RAD_BF16, E, xn));
            const std::string ln = nm.f("dfly.blk.%lld", (long long)i);
            const int gi = (int)(s.n_layer + i);
            /* D-01: the trunk's fused producers (radiance:docs/OPS.md), each byte-identical to the chain of
             * separate launches it replaces, so a draft layer issues fewer launches for the same
             * bytes. A producer writes the codes its reader's own quantiser would have written and
             * the reader then issues none: the norm of the attention's input (read by q_a, kv_a
             * and gate), the norm of the q residual (q_b), the feed-forward's norm (gate_up), the
             * MLP's activation (down) and the expansion with the gate (o_proj). Each needs the
             * rotated int8 codes at its reader's group; where it does not run the chain stays, and
             * q_a, kv_a and gate still share the one quantiser of xn that q_a issues. */
            const CodeForm f_qa = code_form(b, (ln + ".attn_q_a.weight").c_str());
            const CodeForm f_kva = code_form(b, (ln + ".attn_kv_a.weight").c_str());
            const CodeForm f_gate = code_form(b, (ln + ".attn_gate.weight").c_str());
            const CodeForm f_qb = code_form(b, (ln + ".attn_q_b.weight").c_str());
            const bool share_in = f_qa.i8 && f_qa.rot && f_qa.same(f_kva) && f_qa.same(f_gate) &&
                                  E % f_qa.g8 == 0;
            if (share_in) {
                d.p_qa.lin.lead = "dfly_attn_in";
                d.p_kva.lin.feed = d.p_gate.lin.feed = &d.p_qa.lin;
            }
            /* the q residual's norm writes q_b's codes and reads q_a's output, so q_a writes the
             * norm's input and the norm writes `qa` */
            if (fused_quant_on() && f_qb.i8 && f_qb.rot && f_qb.g8 == RAD_FP8_BLOCK &&
                s.q_lora % f_qb.g8 == 0) {
                if (!qa_raw) {
                    qa_raw = bf("attn_q_a_raw", { Md, s.q_lora });
                    if (!qa_raw) return RAD_E_INVAL;
                }
                d.ra = true;
            }
            /* Shared input rotation across ktqi sibling projections on xn. */
            auto predecl_dfly = [&](Proj& p, const std::string& base, int64_t n_out, int64_t n_in,
                                    int shard, std::initializer_list<int64_t> parts = {}) -> int {
                const std::string wn = base + ".weight";
                const char* wnc = nm.f("%s", wn.c_str());
                if (!quantised(b, wnc)) return RAD_OK;
                p.lin.mapped = true;
                return p.lin.declare_weight(
                    b, nm, g, nm.f("%s", base.c_str()), n_out, n_in,
                    s.world <= 1 ? RAD_SHARD_NONE : shard, grp_layer(gi), { wnc },
                    s.world <= 1 ? std::initializer_list<int64_t>{} : parts);
            };
            RAD_ARCH_TRY(predecl_dfly(d.p_qa, ln + ".attn_q_a", s.q_lora, E, RAD_SHARD_NONE));
            RAD_ARCH_TRY(predecl_dfly(d.p_kva, ln + ".attn_kv_a", L + RO, E, RAD_SHARD_NONE));
            RAD_ARCH_TRY(predecl_dfly(d.p_gate, ln + ".attn_gate", H * VD, E, RAD_SHARD_ROW));
            {
                const rad::ktq::KtqDenseWeight* kw[3] = {};
                int nkw = 0;
                if (d.p_qa.lin.is_ktq())   kw[nkw++] = &d.p_qa.lin.ktq;
                if (d.p_kva.lin.is_ktq())  kw[nkw++] = &d.p_kva.lin.ktq;
                if (d.p_gate.lin.is_ktq()) kw[nkw++] = &d.p_gate.lin.ktq;
                if (nkw >= 2) {
                    auto decl_in_grp = [&](std::initializer_list<const rad::ktq::KtqDenseWeight*> ws) -> int {
                        RAD_ARCH_TRY(d.aq_in.declare(b, Md, E, "none", 0.0, 0.0, RAD_BF16, ws,
                                                     &df_codes.ktq_aq, xn, 0, 0, 0));
                        RAD_ARCH_TRY(d.prep_in.declare(b, Md, E, RAD_BF16, ws, &df_codes.ktq_prep,
                                                       xn, &d.aq_in));
                        const rad::ktq::KtqAq* aqp = d.aq_in.any() ? &d.aq_in : nullptr;
                        const rad::ktq::KtqNtPrep* prepp = d.prep_in.op ? &d.prep_in : nullptr;
                        for (Proj* pr : { &d.p_qa, &d.p_kva, &d.p_gate }) {
                            if (!pr->lin.is_ktq()) continue;
                            const int ap_i = aqp ? rad::ktq::KtqAq::plane_of(ws, &pr->lin.ktq) : -1;
                            const int pp_i = prepp ? d.prep_in.plane_of(&pr->lin.ktq) : -1;
                            pr->lin.ktq_aq = ap_i >= 0 ? aqp : nullptr;
                            pr->lin.ktq_aq_plane = ap_i >= 0 ? ap_i : 0;
                            pr->lin.ktq_prep = pp_i >= 0 ? prepp : nullptr;
                        }
                        return RAD_OK;
                    };
                    if (nkw == 3) RAD_ARCH_TRY(decl_in_grp({ kw[0], kw[1], kw[2] }));
                    else          RAD_ARCH_TRY(decl_in_grp({ kw[0], kw[1] }));
                }
            }
            RAD_ARCH_TRY(linear(d.p_qa, ln + ".attn_q_a", gi, Md, s.q_lora, E, d.q_a, xn,
                                d.ra ? qa_raw : qa, RAD_SHARD_NONE, {}));
            /* the norm of the attention's input writes q_a's codes -- and the fed ones' of kv_a and
             * gate, which take q_a's pair -- so the three issue no quantiser */
            if (fused_quant_on() && qplans(d.p_qa) && d.p_qa.lin.form.rot &&
                d.p_qa.lin.g8 == RAD_FP8_BLOCK && E % d.p_qa.lin.g8 == 0)
                d.op_attn_norm_q = decl_norm_codes(b, g, Md, E, dfly_eps, d.attn_norm, x, xn,
                                                   d.p_qa.lin.q8, d.p_qa.lin.s8, d.p_qa.lin.g8);
            d.op_qa_norm =
                decl_rmsnorm(b, Md, s.q_lora, dfly_eps, d.qa_norm, d.ra ? qa_raw : qa, qa);
            RAD_ARCH_TRY(d.t_qres.declare(b, nm, Md, "dfly.attn_q_resid", li, RAD_BF16, s.q_lora, qa));
            const char* sec = s.mrope ? s.mrope_sparse.c_str() : nullptr;
            if (rad_op_declared(b, "q_split_rope")) {
                if (!q_flat) {
                    q_flat = bf("q_flat", { Md, H * Q });
                    if (!q_flat) return RAD_E_INVAL;
                }
                d.op_qsplit = (sec && *sec)
                    ? mk_opt(b, "q_split_rope",
                             { RAD_RANGE("M", 1, Md), RAD_INT("n_head", H), RAD_INT("nope_dim", N),
                               RAD_INT("rotary_dim", RO), RAD_F64("theta", s.theta_sparse),
                               RAD_F64("scale", 1.0), RAD_STR("mode", "imrope_gptj"),
                               RAD_STR("sections", sec) },
                             {}, { q_flat }, { q_nope, q_rope })
                    : mk_opt(b, "q_split_rope",
                             { RAD_RANGE("M", 1, Md), RAD_INT("n_head", H), RAD_INT("nope_dim", N),
                               RAD_INT("rotary_dim", RO), RAD_F64("theta", s.theta_sparse),
                               RAD_F64("scale", 1.0), RAD_STR("mode", "gptj") },
                             {}, { q_flat }, { q_nope, q_rope });
            }
            d.q_b_out = d.op_qsplit ? q_flat : q;
            RAD_ARCH_TRY(predecl_dfly(d.p_qb, ln + ".attn_q_b", H * Q, s.q_lora, RAD_SHARD_ROW));
            if (!d.ra && !taps_on() && d.p_qb.lin.is_ktq()) {
                RAD_ARCH_TRY(d.aq_qb.declare(b, Md, s.q_lora, "rmsnorm", dfly_eps, 0.0, RAD_BF16,
                                             { &d.p_qb.lin.ktq }, &df_codes.ktq_aq, qa, 0,
                                             d.qa_norm, 0));
                RAD_ARCH_TRY(d.prep_qb.declare(b, Md, s.q_lora, RAD_BF16, { &d.p_qb.lin.ktq },
                                               &df_codes.ktq_prep, qa, &d.aq_qb, "rmsnorm",
                                               dfly_eps, 0.0, 0, d.qa_norm, 0,
                                               /*allow_single=*/true));
                d.p_qb.lin.ktq_aq = d.aq_qb.any() ? &d.aq_qb : nullptr;
                d.p_qb.lin.ktq_aq_plane = 0;
                d.p_qb.lin.ktq_prep = d.prep_qb.op ? &d.prep_qb : nullptr;
            }
            RAD_ARCH_TRY(linear(d.p_qb, ln + ".attn_q_b", gi, Md, H * Q, s.q_lora, d.q_b, qa,
                                d.q_b_out, RAD_SHARD_ROW, {}));
            /* the q residual's norm writes q_b's codes: its quantiser then issues none */
            if (d.ra && fused_quant_on() && qplans(d.p_qb) && d.p_qb.lin.form.rot &&
                s.q_lora % d.p_qb.lin.g8 == 0)
                d.op_qa_norm_q = decl_norm_codes(b, g, Md, s.q_lora, dfly_eps, d.qa_norm, qa_raw, qa,
                                                 d.p_qb.lin.q8, d.p_qb.lin.s8, d.p_qb.lin.g8);
            /* q_b stays one tensor (the manifest is the checkpoint's): when q_split_rope is
             * absent, its output is split into nope and rope parts and mla_attn_sel_sink folds
             * query rotary via rpos. */
            if (!d.op_qsplit) {
                d.op_qn = decl_copy(b, Md, H * N, RAD_BF16, q, q_nope);
                d.op_qr = decl_copy(b, Md, H * RO, RAD_BF16, q, q_rope);
            }
            RAD_ARCH_TRY(linear(d.p_kva, ln + ".attn_kv_a", gi, Md, L + RO, E, d.kv_a, xn, row, RAD_SHARD_NONE, {}));
            d.op_kv_norm = decl_rmsnorm(b, Md, L, dfly_eps, d.kv_norm, row, row);
            d.op_k_rope = decl_rope_gptj(b, Md, 1, RO, s.theta_sparse, row, sec);
            RAD_ARCH_TRY(d.t_row.declare(b, nm, Md, "dfly.attn_kv_row", li, RAD_BF16, L + RO, row));
            /* X-07: draft rows go into the trunk's sparse group, so they follow its row form. */
            const bool kq8 = s.kv_i8;
            const char* kv_dt = "i8";
            d.op_store = kq8
                ? mk(b, "hy4_kv_store",
                     { RAD_RANGE("M", 1, Md), RAD_INT("head_dim", half),
                       RAD_INT("n_head_kv", 1), RAD_INT("block_size", s.ix_pool),
                       RAD_STR("kv_dtype", kv_dt), RAD_INT("rope_dim", RO) },
                     {}, { row }, {})
                : mk(b, "kv_store",
                     { RAD_RANGE("M", 1, Md), RAD_INT("head_dim", half),
                       RAD_INT("n_head_kv", 1), RAD_INT("block_size", s.ix_pool),
                       RAD_STR("kv_dtype", "bf16") },
                     {}, { row }, {});
            /* The row's front in one launch (mla_row_norm_rope_store): the latent norm, the key's
             * rotary and the store, byte-identical to the three. It is not the streamed store's,
             * nor the debug taps' (t_row reads the row between the norm and the store), nor the
             * late store's. */
            /* The Windows row reads BF16 or I8 from the cache tensor at issue. */
            if (cache_row_on() && !taps_on() && !break_store_late &&
                rad_op_declared(b, "mla_row_norm_rope_store")) {
                d.op_row_q = (sec && *sec)
                    ? mk_opt(b, "mla_row_norm_rope_store",
                             { RAD_RANGE("M", 1, Md), RAD_INT("latent", L), RAD_INT("rope_dim", RO),
                               RAD_F64("eps", dfly_eps), RAD_F64("theta", s.theta_sparse),
                               RAD_F64("scale", 1.0), RAD_STR("mode", "imrope_gptj"),
                               RAD_STR("sections", sec), RAD_INT("block_size", s.ix_pool),
                               RAD_STR("dtype", "bf16") },
                             { d.kv_norm }, { row }, { row })
                    : mk_opt(b, "mla_row_norm_rope_store",
                             { RAD_RANGE("M", 1, Md), RAD_INT("latent", L), RAD_INT("rope_dim", RO),
                               RAD_F64("eps", dfly_eps), RAD_F64("theta", s.theta_sparse),
                               RAD_F64("scale", 1.0), RAD_STR("mode", "gptj"),
                               RAD_INT("block_size", s.ix_pool), RAD_STR("dtype", "bf16") },
                             { d.kv_norm }, { row }, { row });
            }
            if (rad_op_declared(b, "kv_store_streamed"))
                d.op_store_stream = kq8
                    ? mk(b, "kv_store_streamed",
                         { RAD_RANGE("M", 1, Md), RAD_INT("head_dim", half),
                           RAD_INT("n_head_kv", 1), RAD_INT("block_size", s.ix_pool),
                           RAD_STR("kv_dtype", kv_dt), RAD_INT("rope_dim", RO) },
                         {}, { row }, {})
                    : mk(b, "kv_store_streamed",
                         { RAD_RANGE("M", 1, Md), RAD_INT("head_dim", half),
                           RAD_INT("n_head_kv", 1), RAD_INT("block_size", s.ix_pool),
                           RAD_STR("kv_dtype", "bf16") },
                         {}, { row }, {});
            RAD_ARCH_TRY(linear(d.p_gate, ln + ".attn_gate", gi, Md, H * VD, E, d.gate, xn, gt, RAD_SHARD_ROW, {}));
            RAD_ARCH_TRY(d.t_gate.declare(b, nm, Md, "dfly.attn_gate_logits", li, RAD_BF16, H * VD, gt));
            auto proj = [&](const char* mode, rad_buf in_, rad_buf out_) {
                return mk(b, "mla_project_kv",
                          { RAD_RANGE("M", 1, Md), RAD_INT("heads", H), RAD_INT("k_dim", N),
                            RAD_INT("v_dim", VD), RAD_INT("latent_dim", L), RAD_STR("mode", mode),
                            RAD_STR("dtype", "bf16") },
                          { d.kv_b }, { in_ }, { out_ });
            };
            d.op_absorb = kq8
                ? mk(b, "mla_project_kv",
                     { RAD_RANGE("M", 1, Md), RAD_INT("heads", H), RAD_INT("k_dim", N),
                       RAD_INT("v_dim", VD), RAD_INT("latent_dim", L), RAD_STR("mode", "absorb"),
                       RAD_STR("dtype", "bf16"), RAD_STR("kv_rot", "wht128") },
                     { d.kv_b }, { q_nope }, { q_lat })
                : proj("absorb", q_nope, q_lat);
            d.op_resolve = kv_resolve_declare(b, g, kvg, d.tab, d.cnt, W);
            {
                std::vector<RadParam> attn_ps = {
                    RAD_RANGE("M", 1, Md), RAD_INT("heads", H), RAD_INT("latent_dim", L),
                    RAD_INT("rope_dim", RO), RAD_INT("blocks", W),
                    RAD_INT("block_size", s.ix_pool), RAD_F64("scale", scale),
                    RAD_STR("dtype", "bf16"),
                    RAD_STR("kv_dtype", kq8 ? kv_dt : "bf16"),
                    RAD_STR("kv_rot", kq8 ? "wht128" : "none"),
                    RAD_F64("rope_theta", s.theta_sparse),
                    RAD_F64("rope_scale", 1.0),
                };
                if (sec && *sec) {
                    attn_ps.push_back(RAD_STR("rope_mode", "imrope_gptj"));
                    attn_ps.push_back(RAD_STR("rope_sections", sec));
                } else {
                    attn_ps.push_back(RAD_STR("rope_mode", "gptj"));
                }
                d.op_attn = mk_list(b, "mla_attn_sel_sink", attn_ps, { d.sinks },
                                    { q_lat, q_rope, d.tab, d.len }, { lat });
            }
            d.op_expand = proj("expand", lat, ao);
            d.op_gmul = mk(b, "gate_mul",
                           { RAD_RANGE("M", 1, Md), RAD_INT("n", H * VD), RAD_STR("dtype", "bf16") },
                           {}, { ao, gt }, { ag });
            const char* eg = std::getenv("RADIANCE_HY4_EXPAND_GATE");
            if (!(eg && !std::strcmp(eg, "0")) && rad_op_declared(b, "mla_expand_gate")) {
                d.op_expand_gate = mk_opt(b, "mla_expand_gate",
                                          { RAD_RANGE("M", 1, Md), RAD_INT("heads", H),
                                            RAD_INT("k_dim", N), RAD_INT("v_dim", VD),
                                            RAD_INT("latent_dim", L), RAD_STR("dtype", "bf16") },
                                          { d.kv_b }, { lat, gt }, { ag });
            }
            RAD_ARCH_TRY(predecl_dfly(d.p_out, ln + ".attn_output", E, H * VD, RAD_SHARD_COL));
            if (d.p_out.lin.is_ktq()) {
                RAD_ARCH_TRY(d.aq_out.declare(b, Md, H * VD, "sigmoid_mul", 0.0, 0.0, RAD_BF16,
                                              { &d.p_out.lin.ktq }, &df_codes.ktq_aq, ao, gt, 0,
                                              0));
                RAD_ARCH_TRY(d.prep_out.declare(b, Md, H * VD, RAD_BF16, { &d.p_out.lin.ktq },
                                                &df_codes.ktq_prep, ao, &d.aq_out, "sigmoid_mul",
                                                0.0, 0.0, gt, 0, 0, /*allow_single=*/true));
                d.p_out.lin.ktq_aq = d.aq_out.any() ? &d.aq_out : nullptr;
                d.p_out.lin.ktq_aq_plane = 0;
                d.p_out.lin.ktq_prep = d.prep_out.op ? &d.prep_out : nullptr;
            }
            RAD_ARCH_TRY(linear(d.p_out, ln + ".attn_output", gi, Md, E, H * VD, d.out, ag, o,
                                RAD_SHARD_COL, {}));
            /* The expansion with its gate and o_proj's quantiser in one launch
             * (mla_expand_gate_had_quant_i8g, byte-identical to the three): o_proj then reads the
             * codes and issues none. It takes at most kFuseRows rows (its range), so a taller block
             * of drafts keeps o_proj's quantiser at issue. */
            if (fused_quant_on() && qplans(d.p_out) &&
                d.p_out.lin.form.rot && d.p_out.lin.g8 == RAD_FP8_BLOCK &&
                (H * VD) % d.p_out.lin.g8 == 0 &&
                fuse_on("RADIANCE_HY4_FUSE_EXPAND_QUANT") &&
                rad_op_declared(b, "mla_expand_gate_had_quant_i8g")) {
                d.op_expand_q = mk_opt(b, "mla_expand_gate_had_quant_i8g",
                                       { RAD_RANGE("M", 1, std::min(Md, kFuseRows)),
                                         RAD_INT("heads", H), RAD_INT("k_dim", N),
                                         RAD_INT("v_dim", VD), RAD_INT("latent_dim", L),
                                         RAD_INT("group", d.p_out.lin.g8), RAD_STR("dtype", "bf16") },
                                       { d.kv_b }, { lat, gt }, { d.p_out.lin.q8, d.p_out.lin.s8 });
            }
            RAD_ARCH_TRY(d.t_oproj.declare(b, nm, Md, "dfly.attn_o_proj", li, RAD_BF16, E, o));
            if (d.post) d.op_post = decl_rmsnorm(b, Md, E, dfly_eps, d.post_norm, o, y);
            RAD_ARCH_TRY(d.t_out.declare(b, nm, Md, "dfly.attn_out", li, RAD_BF16, E, d.post ? y : o));
            d.op_add1 = add(Md, x, d.post ? y : o, x);
            RAD_ARCH_TRY(d.t_mid.declare(b, nm, Md, "dfly.resid_mid", li, RAD_BF16, E, x));
            d.op_ffn_norm = decl_rmsnorm(b, Md, E, dfly_eps, d.ffn_norm, x, xn);
            RAD_ARCH_TRY(d.t_ffn_in.declare(b, nm, Md, "dfly.ffn_in_norm", li, RAD_BF16, E, xn));
            RAD_ARCH_TRY(predecl_dfly(d.p_gu, ln + ".ffn_gate_up", 2 * F, E, RAD_SHARD_ROW, { F, F }));
            if (d.p_gu.lin.is_ktq()) {
                RAD_ARCH_TRY(d.aq_gu.declare(b, Md, E, "none", 0.0, 0.0, RAD_BF16,
                                             { &d.p_gu.lin.ktq }, &df_codes.ktq_aq, xn, 0, 0, 0));
                RAD_ARCH_TRY(d.prep_gu.declare(b, Md, E, RAD_BF16, { &d.p_gu.lin.ktq },
                                               &df_codes.ktq_prep, xn, &d.aq_gu));
                d.p_gu.lin.ktq_aq = d.aq_gu.any() ? &d.aq_gu : nullptr;
                d.p_gu.lin.ktq_aq_plane = 0;
                d.p_gu.lin.ktq_prep = d.prep_gu.op ? &d.prep_gu : nullptr;
            }
            RAD_ARCH_TRY(linear(d.p_gu, ln + ".ffn_gate_up", gi, Md, 2 * F, E, d.gu, xn, ffgu, RAD_SHARD_ROW, { F, F }));
            /* the feed-forward's norm writes gate_up's codes: its quantiser then issues none */
            if (fused_quant_on() && qplans(d.p_gu) && d.p_gu.lin.form.rot &&
                d.p_gu.lin.g8 == RAD_FP8_BLOCK && E % d.p_gu.lin.g8 == 0)
                d.op_ffn_norm_q = decl_norm_codes(b, g, Md, E, dfly_eps, d.ffn_norm, x, xn,
                                                  d.p_gu.lin.q8, d.p_gu.lin.s8, d.p_gu.lin.g8);
            if ((s.world == 2 || s.world == 4) && E <= 28672 && !taps_on() && fused_quant_on() &&
                d.op_ffn_norm_q) {
                if (!d.post && rad_op_declared(b, "ar_rmsnorm_had_quant_i8g")) {
                    d.op_ar_ffn_norm_q = mk_opt(
                        b, "ar_rmsnorm_had_quant_i8g",
                        { RAD_RANGE("M", 1, Md), RAD_INT("n", E),
                          RAD_F64("eps", dfly_eps), RAD_INT("group", d.p_gu.lin.g8),
                          RAD_INT("world_size", s.world), RAD_STR("dtype", "bf16"),
                          RAD_INT("wire", 0) },
                        { d.ffn_norm }, { o, x },
                        { o, x, d.p_gu.lin.q8, d.p_gu.lin.s8, xn });
                } else if (d.post && rad_op_declared(b, "ar_rmsnorm_post_had_quant_i8g")) {
                    d.op_ar_ffn_norm_q = mk_opt(
                        b, "ar_rmsnorm_post_had_quant_i8g",
                        { RAD_RANGE("M", 1, Md), RAD_INT("n", E),
                          RAD_F64("eps", dfly_eps), RAD_F64("post_eps", dfly_eps),
                          RAD_INT("group", d.p_gu.lin.g8),
                          RAD_INT("world_size", s.world), RAD_STR("dtype", "bf16"),
                          RAD_INT("wire", 0) },
                        { d.ffn_norm, d.post_norm }, { o, x },
                        { o, x, d.p_gu.lin.q8, d.p_gu.lin.s8, xn });
                }
            }
            d.op_silu = mk(b, "silu_mul", { RAD_RANGE("M", 1, Md), RAD_INT("n", F), RAD_STR("dtype", "bf16") },
                           {}, { ffgu }, { ffo });
            RAD_ARCH_TRY(predecl_dfly(d.p_down, ln + ".ffn_down", E, F, RAD_SHARD_COL));
            if (d.p_down.lin.is_ktq()) {
                RAD_ARCH_TRY(d.aq_down.declare(b, Md, F, "silu_mul", 0.0, 0.0, RAD_BF16,
                                               { &d.p_down.lin.ktq }, &df_codes.ktq_aq, ffgu, 0, 0, 0));
                d.p_down.lin.ktq_aq = d.aq_down.any() ? &d.aq_down : nullptr;
                d.p_down.lin.ktq_aq_plane = 0;
            }
            RAD_ARCH_TRY(linear(d.p_down, ln + ".ffn_down", gi, Md, E, F, d.down, ffo, y, RAD_SHARD_COL, {}));
            /* the activation with down's quantiser in one launch (gated_had_quant_i8g, byte-identical
             * to the two): down then reads the codes and issues none */
            if (fused_quant_on() && qplans(d.p_down) &&
                d.p_down.lin.form.rot && d.p_down.lin.g8 == RAD_FP8_BLOCK &&
                F % d.p_down.lin.g8 == 0 && rad_op_declared(b, "gated_had_quant_i8g")) {
                d.op_gated = mk_opt(b, "gated_had_quant_i8g",
                                    { RAD_RANGE("M", 1, Md), RAD_INT("n", F),
                                      RAD_INT("group", d.p_down.lin.g8), RAD_STR("dtype", "bf16"),
                                      RAD_STR("act", "silu") },
                                    {}, { ffgu }, { d.p_down.lin.q8, d.p_down.lin.s8 });
                if (d.op_gated && qplans(d.p_gu) && d.p_gu.lin.i8 && d.p_gu.lin.i8_rot &&
                    F % d.p_gu.lin.g8 == 0 && d.p_gu.lin.g8 == RAD_FP8_BLOCK &&
                    rad_op_declared(b, "gemm_nt_q_gated")) {
                    d.op_gu_gated = d.p_gu.lin.iqr
                        ? decl_gated_fold_iqr(b, Md, d.p_gu.lin.N, d.p_gu.lin.K, d.p_gu.lin.w,
                                              d.p_gu.lin.ws, { d.p_gu.lin.q8, d.p_gu.lin.s8 },
                                              { d.p_down.lin.q8, d.p_down.lin.s8 },
                                              &d.gu_gated_rows)
                        : decl_gated_fold_i8(b, Md, d.p_gu.lin.N, d.p_gu.lin.K, d.p_gu.lin.w,
                                             d.p_gu.lin.ws, { d.p_gu.lin.q8, d.p_gu.lin.s8 },
                                             { d.p_down.lin.q8, d.p_down.lin.s8 },
                                             &d.gu_gated_rows);
                }
            }
            RAD_ARCH_TRY(d.t_mlp.declare(b, nm, Md, "dfly.mlp_out", li, RAD_BF16, E, y));
            d.op_add2 = add(Md, x, y, x);
            RAD_ARCH_TRY(d.t_resid.declare(b, nm, Md, "dfly.resid", li, RAD_BF16, E, x));
            HY4_NEED(d.op_attn_norm && d.op_qa_norm && d.op_kv_norm && d.op_ffn_norm &&
                         (!d.post || d.op_post),
                     "rmsnorm");
            HY4_NEED(d.p_qa.ok() && d.p_qb.ok() && d.p_kva.ok() && d.p_gate.ok() && d.p_out.ok() &&
                         d.p_gu.ok() && d.p_down.ok(),
                     "gemm_nt (bf16)");
            HY4_NEED(d.op_qsplit || (d.op_qn && d.op_qr), "cast / q_split_rope");
            HY4_NEED(d.op_k_rope, "rope (gptj)");
            HY4_NEED(d.op_store, "kv_store");
            HY4_NEED(d.op_absorb && d.op_expand, "mla_project_kv");
            HY4_NEED(d.op_attn, "mla_attn_sel_sink");
            HY4_NEED(d.op_gmul && d.op_add1 && d.op_add2 && d.op_silu, "gate_mul / add / silu_mul");
            /* Taps: the table as group indices (dfly_sel again over the group-id snapshot and an
             * identity table, the indexer tap's trick) and its lengths. */
            if (taps_on() && snap_ids) {
                if (!ident) {
                    ident_w = iw.blocks;
                    ident = decl_b(b, nm.f("dfly.identity"), RAD_I32, { S, ident_w }, RAD_BUF_PERSIST);
                    op_ident = mk(b, "iota",
                                  { RAD_RANGE("M", 1, S * ident_w), RAD_INT("start", 0),
                                    RAD_INT("step", 1), RAD_INT("period", ident_w) },
                                  {}, {}, { ident });
                    HY4_NEED(ident && op_ident, "iota");
                }
                d.tap_tab = decl_b(b, nm.f("dbg.dfly.sel_ids.%d", li), RAD_I32, { Md, W }, RAD_BUF_PERSIST);
                rad_buf tl = decl_b(b, nm.f("dbg.dfly.len.%d", li), RAD_I32, { Md, 1 }, RAD_BUF_PERSIST);
                if (!d.tap_tab || !tl) return RAD_E_INVAL;
                d.t_len.buf = tl;
                d.t_len.width = 1;
                d.op_tap_tab = mk(b, "dfly_sel",
                                  { RAD_RANGE("M", 1, Md), RAD_INT("blocks_in", s.ix_group_topk),
                                    RAD_INT("blocks", W), RAD_INT("ratio", s.ix_pool),
                                    RAD_INT("seqs", S) },
                                  {}, { snap_ids, snap_nsel, ident }, { d.tap_tab, tl });
                HY4_NEED(d.op_tap_tab, "dfly_sel");
            }
        }
        /* E: the final norm. The last layer's residual add is folded into it where a library
         * serves add_rmsnorm (byte-identical to the add and the norm on both outputs, radiance:docs/OPS.md):
         * this norm feeds no quantiser, so nothing else can take it in. */
        if (!taps_on() && rad_op_declared(b, "add_rmsnorm")) {
            op_final_add = mk_opt(b, "add_rmsnorm",
                                  { RAD_RANGE("M", 1, Md), RAD_INT("n", E), RAD_F64("eps", dfly_eps),
                                    RAD_STR("dtype", "bf16") },
                                  { out_norm }, { x, y }, { x, z });
            if (op_final_add) {
                op_final = 0;
                if (!lay.empty()) lay.back().op_add2 = 0;   /* the add moved into the norm */
            }
        }
        if (!op_final_add) op_final = decl_rmsnorm(b, Md, E, dfly_eps, out_norm, x, z);
        HY4_NEED(op_final || op_final_add, "rmsnorm");
        RAD_ARCH_TRY(t_final.declare(b, nm, Md, "dfly.final", -1, RAD_BF16, E, z));
        if ((s.world == 2 || s.world == 4) && E <= 28672 && !taps_on() && fused_quant_on() &&
            rad_op_declared(b, "ar_rmsnorm_had_quant_i8g")) {
            for (int64_t i = 0; i + 1 < layers; ++i) {
                Layer& d = lay[(size_t)i];
                Layer& nxt = lay[(size_t)(i + 1)];
                if (!nxt.op_attn_norm_q) continue;
                d.op_ar_next_norm_q = mk_opt(
                    b, "ar_rmsnorm_had_quant_i8g",
                    { RAD_RANGE("M", 1, Md), RAD_INT("n", E),
                      RAD_F64("eps", dfly_eps), RAD_INT("group", nxt.p_qa.lin.g8),
                      RAD_INT("world_size", s.world), RAD_STR("dtype", "bf16"),
                      RAD_INT("wire", 0) },
                    { nxt.attn_norm }, { y, x },
                    { y, x, nxt.p_qa.lin.q8, nxt.p_qa.lin.s8, xn });
            }
        }

        /* F: the chain, one step a proposal. */
        steps.assign((size_t)depth, Step{});
        op_rowk_1 = mk(b, "iota", { RAD_RANGE("M", 1, depth), RAD_INT("start", slot_offset), RAD_INT("step", 1) },
                       {}, {}, { rowk });
        HY4_NEED(op_rowk_1, "iota");
        /* Every round's rows of z (declared in the order they are issued: the rows, the gather,
         * the norm / hoisted base logits, the shared correction linears, then the rounds). */
        for (int64_t k = 0; k < depth; ++k) {
            Step& st = steps[(size_t)k];
            st.rowk = rowk;
            st.op_rowk = iota(k + slot_offset, st.rowk, block);
            if (block_lo && k < lo_rounds) st.op_rowk_lo = iota(k + slot_offset, st.rowk, block_lo);
            HY4_NEED(st.op_rowk, "iota");
            HY4_NEED(!(block_lo && k < lo_rounds) || st.op_rowk_lo, "iota");
        }
        op_zk = gather(M_chain, z, rowk, zk);
        HY4_NEED(op_zk, "gather_rows");
        if (enable_hc || enable_lc) {
            op_hn = decl_rmsnorm(b, M_chain, E, dfly_eps, c_hnorm, zk, ccat);
            HY4_NEED(op_hn, "rmsnorm");
        }
        if (enable_lc) {
            /* DFly2.1: project lm_head once over all rounds into f32 base logits, then add the
             * per-round bf16 low-rank logit correction delta in place (f32 + bf16 -> f32) and
             * rank with cast_row_topk (or cast + row_topk), or logits_gemm_k128_scale_add_topk. */
            if (head_use_span) {
                op_head_all = rad::ktq::decl_ktq_proj_span(
                    b, M_chain, Vr, E, ktq_head, g.vocab_off, head_rows, zk, logits);
            } else if (head_use_pad) {
                op_head_all = rad::ktq::decl_ktq_proj(b, M_chain, head_rows, E, "bf16", ktq_head,
                                                      zk, head_pad);
                if (op_head_all) {
                    op_head_slice = decl_copy(b, M_chain, Vr, RAD_F32, head_pad, logits);
                    HY4_NEED(op_head_slice, "cast (f32 head slice)");
                }
            } else if (ktq_head.is_ktqi) {
                op_head_all = rad::ktq::decl_ktq_proj(b, M_chain, Vr, E, "bf16", ktq_head, zk,
                                                      logits);
            } else {
                op_head_all = mk(b, "logits_gemm",
                                 { RAD_RANGE("M", 1, M_chain), RAD_INT("n_vocab", Vr),
                                   RAD_INT("n_embd", E), RAD_STR("dtype", "bf16") },
                                 { head }, { zk }, { logits });
            }
            HY4_NEED(op_head_all, ktq_head.is_ktqi ? "ktqi_dense (lm_head)" : "logits_gemm");
        }
        /* The correction's linears once, their ops issued by every step: gate and up by rows, down
         * by columns, so each rank reads 1/world of each and down's partial sum is reduced
         * exactly once a step. For DFly2.1, out_proj is vocabulary-sharded identically to lm_head.
         * Use RAD_BUF_PERSIST KtqAqBuf / KtqNtPrepBuf because these linears are declared once
         * before the round loop and issued inside every round. */
        auto init_persist_aq = [&](const char* tag, int64_t rows, int64_t K_in, int max_planes,
                                   rad::ktq::KtqAqBuf& ab, rad::ktq::KtqNtPrepBuf* pb,
                                   bool need_a8, bool need_f16, bool need_prep) -> int {
            int64_t f16_cap = std::max<int64_t>(rad::ktq::ktq_aq_f16_max_rows(),
                                                (int64_t)(KTQI_FP8_MIN_ROWS - 1));
#ifdef KTQI_I8_MIN_ROWS
            f16_cap = std::max<int64_t>(f16_cap, (int64_t)(KTQI_I8_MIN_ROWS - 1));
#endif
            if (need_a8) {
                ab.name = nm.f("%s_aq", tag);
                ab.rows = rows;
                ab.width = rad::ktq::ktq_aq_row_width({ { K_in, max_planes } });
                ab.buf = decl_b(b, ab.name, RAD_U8, { ab.rows, ab.width }, RAD_BUF_PERSIST);
                ab.name_xb = nm.f("%s_aq_xb", tag);
                ab.rows_xb = std::min<int64_t>(rows, (int64_t)KTQI_AQ_XB_MAX_ROWS);
                ab.width_xb = rad::ktq::ktq_aq_xb_row_width({ { K_in, max_planes } });
                ab.buf_xb = decl_b(b, ab.name_xb, RAD_U8, { ab.rows_xb, ab.width_xb },
                                   RAD_BUF_PERSIST);
                if (!ab.buf || !ab.buf_xb) return RAD_E_INVAL;
            }
            if (need_a8 || need_f16) {
                ab.name_f16 = nm.f("%s_aq_f16", tag);
                ab.rows_f16 = std::min<int64_t>(rows, f16_cap);
                ab.width_f16 = rad::ktq::ktq_aq_f16_row_width({ { K_in, max_planes } });
                ab.buf_f16 = decl_b(b, ab.name_f16, RAD_F16, { ab.rows_f16, ab.width_f16 },
                                    RAD_BUF_PERSIST);
                ab.allow_f16_weights = true;
                if (!ab.buf_f16) return RAD_E_INVAL;
            }
            if (pb && need_prep) {
                pb->name = nm.f("%s_nt_prep", tag);
                pb->rows = rows;
                pb->width = rad::ktq::ktq_nt_prep_row_width({ { K_in, max_planes } });
                pb->buf = decl_b(b, pb->name, RAD_F16, { pb->rows, pb->width }, RAD_BUF_PERSIST);
                pb->alloc_rows = pb->rows;
                if (!pb->buf) return RAD_E_INVAL;
            }
            return RAD_OK;
        };
        if (enable_hc || enable_lc) {
            RAD_ARCH_TRY(predecl_base(c_g, "dfly.correct_gate", gtop, Cw, 2 * E, RAD_SHARD_ROW));
            RAD_ARCH_TRY(predecl_base(c_u, "dfly.correct_up", gtop, Cw, 2 * E, RAD_SHARD_ROW));
            const rad::ktq::KtqDenseWeight* ckw[2] = {};
            int nckw = 0, cplanes = 0;
            bool c_a8 = false, c_f16 = false, c_prep = false;
            if (c_g.lin.is_ktq()) {
                ckw[nckw++] = &c_g.lin.ktq;
                cplanes += c_g.lin.ktq.w_suh1 ? 2 : 1;
                c_a8 = c_a8 || rad::ktq::ktq_aq_weight(c_g.lin.ktq);
                c_f16 = c_f16 || rad::ktq::ktq_aq_f16_weight(c_g.lin.ktq);
                c_prep = c_prep || rad::ktq::ktq_nt_prep_weight(c_g.lin.ktq);
            }
            if (c_u.lin.is_ktq()) {
                ckw[nckw++] = &c_u.lin.ktq;
                cplanes += c_u.lin.ktq.w_suh1 ? 2 : 1;
                c_a8 = c_a8 || rad::ktq::ktq_aq_weight(c_u.lin.ktq);
                c_f16 = c_f16 || rad::ktq::ktq_aq_f16_weight(c_u.lin.ktq);
                c_prep = c_prep || rad::ktq::ktq_nt_prep_weight(c_u.lin.ktq);
            }
            if (nckw >= 1) {
                RAD_ARCH_TRY(init_persist_aq("dfly.chain_ktqi", S, 2 * E, std::max(1, cplanes),
                                             aq_chain_buf, &prep_chain_buf, c_a8, c_f16,
                                             cplanes >= 2 && c_prep));
                auto decl_cgrp = [&](std::initializer_list<const rad::ktq::KtqDenseWeight*> ws) -> int {
                    RAD_ARCH_TRY(aq_chain.declare(b, S, 2 * E, "none", 0.0, 0.0, RAD_BF16, ws,
                                                  &aq_chain_buf, ccat, 0, 0, 0));
                    RAD_ARCH_TRY(prep_chain.declare(b, S, 2 * E, RAD_BF16, ws, &prep_chain_buf,
                                                    ccat, &aq_chain));
                    const rad::ktq::KtqAq* aqp = aq_chain.any() ? &aq_chain : nullptr;
                    const rad::ktq::KtqNtPrep* prepp = prep_chain.op ? &prep_chain : nullptr;
                    for (Proj* pr : { &c_g, &c_u }) {
                        if (!pr->lin.is_ktq()) continue;
                        const int ap_i = aqp ? rad::ktq::KtqAq::plane_of(ws, &pr->lin.ktq) : -1;
                        const int pp_i = prepp ? prep_chain.plane_of(&pr->lin.ktq) : -1;
                        pr->lin.ktq_aq = ap_i >= 0 ? aqp : nullptr;
                        pr->lin.ktq_aq_plane = ap_i >= 0 ? ap_i : 0;
                        pr->lin.ktq_prep = pp_i >= 0 ? prepp : nullptr;
                    }
                    return RAD_OK;
                };
                if (nckw == 2) RAD_ARCH_TRY(decl_cgrp({ ckw[0], ckw[1] }));
                else           RAD_ARCH_TRY(decl_cgrp({ ckw[0] }));
            }
        }
        const int64_t cd_out = enable_lc ? lc_rank : E;
        const rad_buf cd_dst = enable_lc ? lc_low : cd;
        if (enable_hc || enable_lc) {
            RAD_ARCH_TRY(linear(c_g, "dfly.correct_gate", gtop, S, Cw, 2 * E, c_gate, ccat, cg,
                                RAD_SHARD_ROW, {}, true, M_chain));
            RAD_ARCH_TRY(linear(c_u, "dfly.correct_up", gtop, S, Cw, 2 * E, c_up, ccat, cup,
                                RAD_SHARD_ROW, {}, true, M_chain));
            RAD_ARCH_TRY(predecl_base(c_d, "dfly.correct_down", gtop, cd_out, Cw, RAD_SHARD_COL));
            if (c_d.lin.is_ktq()) {
                const int dp = c_d.lin.ktq.w_suh1 ? 2 : 1;
                RAD_ARCH_TRY(init_persist_aq("dfly.cd_ktqi", S, Cw, dp, aq_cd_buf, nullptr,
                                             rad::ktq::ktq_aq_weight(c_d.lin.ktq),
                                             rad::ktq::ktq_aq_f16_weight(c_d.lin.ktq), false));
                RAD_ARCH_TRY(aq_cd.declare(b, S, Cw, "none", 0.0, 0.0, RAD_BF16, { &c_d.lin.ktq },
                                           &aq_cd_buf, cff, 0, 0, 0));
                c_d.lin.ktq_aq = aq_cd.any() ? &aq_cd : nullptr;
                c_d.lin.ktq_aq_plane = 0;
            }
            RAD_ARCH_TRY(linear(c_d, "dfly.correct_down", gtop, S, cd_out, Cw, c_down, cff, cd_dst,
                                RAD_SHARD_COL, {}, true));
            int rc = RAD_OK;
            op_ar_c = decl_all_reduce(b, g, cd_out, cd_dst, &rc);
            RAD_ARCH_TRY(rc);
        }
        const bool want_lc_fused =
            enable_lc && !taps_on() && lc_rank == 128 && R <= 8 && lc_slots > 0 &&
            lc_slot_scale != 0 && !quantised(b, nm.f("dfly.correct_out.weight")) &&
            rad_op_declared(b, "logits_gemm_k128_scale_add_topk");
        const bool want_silu_split = (enable_hc || enable_lc) && rad_op_declared(b, "silu_mul_split");
        auto ensure_lc_unfused = [&]() -> int {
            if (!lc_delta) {
                lc_delta = bf("lc_delta", { S, Vr });
                if (!lc_delta) return RAD_E_INVAL;
            }
            if (!c_out.ok()) {
                RAD_ARCH_TRY(linear(c_out, "dfly.correct_out", gtop, S, Vr, lc_rank, lc_out,
                                    lc_low, lc_delta, RAD_SHARD_ROW, {}, true));
            }
            return RAD_OK;
        };
        if (enable_lc && !want_lc_fused) RAD_ARCH_TRY(ensure_lc_unfused());
        for (int64_t k = 0; k < depth; ++k) {
            Step& st = steps[(size_t)k];
            const int ki = (int)k;
            if (enable_hc || enable_lc) {
                /* Round 0 reads the anchors' embeddings the fusion kept in `pe`. */
                if (k > 0)
                    st.op_pe = mk(b, "embed_lookup",
                                  { RAD_RANGE("M", 1, S), RAD_INT("n_embd", E),
                                    RAD_INT("n_vocab", s.n_vocab), RAD_STR("dtype", "bf16") },
                                  { token }, { prev }, { pe });
                st.op_en = decl_rmsnorm(b, S, E, dfly_eps, c_enorm, pe, ccat);
                if (want_silu_split)
                    st.op_silu_split = mk_opt(
                        b, "silu_mul_split",
                        { RAD_RANGE("M", 1, S), RAD_INT("n", Cw), RAD_STR("dtype", "bf16") },
                        {}, { cg, cup }, { cff });
                if (!st.op_silu_split) {
                    if (!cgu) {
                        cgu = bf("chain_gate_up", { S, 2 * Cw });
                        if (!cgu) return RAD_E_INVAL;
                    }
                    st.op_gcp = decl_copy(b, S, Cw, RAD_BF16, cg, cgu);
                    st.op_ucp = decl_copy(b, S, Cw, RAD_BF16, cup, cgu);
                    st.op_silu = mk(b, "silu_mul",
                                    { RAD_RANGE("M", 1, S), RAD_INT("n", Cw),
                                      RAD_STR("dtype", "bf16") },
                                    {}, { cgu }, { cff });
                }
            }
            if (enable_lc) {
                if (lc_slots > 0) {
                    st.c_slot_scale_k = decl_w_alias(
                        b, lc_slot_scale, nm.f("dfly.correct_slot_scale.%lld", (long long)k),
                        RAD_F32, { 1 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(gtop), k);
                    if (!st.c_slot_scale_k) return RAD_E_INVAL;
                }
                if (want_lc_fused) {
                    if (s.world > 1)
                        st.op_lc_fused = mk_opt(
                            b, "logits_gemm_k128_scale_add_topk",
                            { RAD_RANGE("M", 1, S), RAD_INT("n_vocab", Vr),
                              RAD_INT("n_embd", lc_rank), RAD_INT("R", R),
                              RAD_INT("vocab_off", g.vocab_off), RAD_STR("dtype", "bf16") },
                            { lc_out, st.c_slot_scale_k }, { lc_low, logits },
                            { cidx, cval, pairs });
                    else
                        st.op_lc_fused = mk_opt(
                            b, "logits_gemm_k128_scale_add_topk",
                            { RAD_RANGE("M", 1, S), RAD_INT("n_vocab", Vr),
                              RAD_INT("n_embd", lc_rank), RAD_INT("R", R),
                              RAD_STR("dtype", "bf16") },
                            { lc_out, st.c_slot_scale_k }, { lc_low, logits },
                            { cidx, cval });
                }
                if (!st.op_lc_fused) {
                    RAD_ARCH_TRY(ensure_lc_unfused());
                    if (lc_slots > 0) {
                        st.op_slot_scale = mk(b, "mul_weight",
                                              { RAD_RANGE("M", 1, S), RAD_INT("n", lc_rank),
                                                RAD_STR("dtype", "bf16"), RAD_INT("scalar", 1) },
                                              { st.c_slot_scale_k }, { lc_low }, { lc_low });
                        HY4_NEED(st.op_slot_scale, "mul_weight (bf16 scalar)");
                    }
                    RAD_ARCH_TRY(st.t_corr.declare(b, nm, S, "dfly.corrected", ki, RAD_BF16,
                                                   lc_rank, lc_low));
                    /* add_f32 widens bf16 lc_delta into the f32 base_logits row slice in place. */
                    st.op_lc_add = mk(b, "add",
                                      { RAD_RANGE("M", 1, S), RAD_INT("n", Vr),
                                        RAD_STR("dtype", "f32") },
                                      {}, { logits, lc_delta }, { logits });
                    HY4_NEED(st.op_lc_add, "add (f32 + bf16 logits)");
                }
            } else {
                if (enable_hc) {
                    st.op_add = add(S, zk, cd, zc);
                    RAD_ARCH_TRY(st.t_corr.declare(b, nm, S, "dfly.corrected", ki, RAD_BF16, E, zc));
                }
                const rad_buf hin = enable_hc ? zc : zk;
                const rad_buf hdst = head_use_pad ? head_pad : logits;
                const int64_t hrows = head_use_pad ? head_rows : Vr;
                if (head_use_span) {
                    st.op_head = rad::ktq::decl_ktq_proj_span(
                        b, S, Vr, E, ktq_head, g.vocab_off, head_rows, hin, hdst);
                } else if (ktq_head.is_ktqi) {
                    st.op_head = rad::ktq::decl_ktq_proj(b, S, hrows, E, "bf16", ktq_head, hin,
                                                         hdst);
                    if (st.op_head && head_use_pad) {
                        st.op_head_slice = decl_copy(b, S, Vr, RAD_F32, head_pad, logits);
                        HY4_NEED(st.op_head_slice, "cast (f32 head slice)");
                    }
                } else {
                    st.op_head = mk(b, "logits_gemm",
                                    { RAD_RANGE("M", 1, S), RAD_INT("n_vocab", Vr),
                                      RAD_INT("n_embd", E), RAD_STR("dtype", "bf16") },
                                    { head }, { hin }, { logits });
                }
            }
            if (!st.op_lc_fused) {
                RAD_ARCH_TRY(st.t_logits.declare(b, nm, S, "dfly.logits", ki, RAD_F32, Vr, logits));
                /* Sharded, row_topk ranks this rank's columns, reports global ids and writes the pair
                 * plane; the merge below overwrites cidx / cval with the global top-R. Whole, no
                 * `vocab_off` (an optional parameter present at 0 is another declaration).
                 *
                 * cast_row_topk is that cast and row_topk in one op: it reads the f32 logits and
                 * rounds each as the cast does, so its outputs are the pair's bytes without the
                 * cast's launch or the bf16 plane. Taken where a library serves it; the pair
                 * otherwise. */
                if (rad_op_declared(b, "cast_row_topk")) {
                    if (s.world > 1)
                        st.op_ctopk = mk_opt(b, "cast_row_topk",
                                             { RAD_RANGE("M", 1, S), RAD_INT("N", Vr), RAD_INT("R", R),
                                               RAD_INT("vocab_off", g.vocab_off), RAD_STR("dtype", "f32") },
                                             {}, { logits }, { cidx, cval, pairs });
                    else
                        st.op_ctopk = mk_opt(b, "cast_row_topk",
                                             { RAD_RANGE("M", 1, S), RAD_INT("N", Vr), RAD_INT("R", R),
                                               RAD_STR("dtype", "f32") },
                                             {}, { logits }, { cidx, cval });
                }
                if (!st.op_ctopk) {
                    if (!lbf) {
                        lbf = bf("logits_bf16", { S, Vr });
                        if (!lbf) return RAD_E_INVAL;
                    }
                    st.op_lcast = mk(b, "cast",
                                     { RAD_RANGE("M", 1, S), RAD_INT("n", Vr), RAD_STR("from", "f32"),
                                       RAD_STR("to", "bf16") },
                                     {}, { logits }, { lbf });
                    if (s.world > 1)
                        st.op_topk = mk(b, "row_topk",
                                        { RAD_RANGE("M", 1, S), RAD_INT("N", Vr), RAD_INT("R", R),
                                          RAD_INT("vocab_off", g.vocab_off), RAD_STR("dtype", "bf16") },
                                        {}, { lbf }, { cidx, cval, pairs });
                    else
                        st.op_topk = mk(b, "row_topk",
                                        { RAD_RANGE("M", 1, S), RAD_INT("N", Vr), RAD_INT("R", R),
                                          RAD_STR("dtype", "bf16") },
                                        {}, { lbf }, { cidx, cval });
                }
            }
            if (ktq_head.is_ktqi && !st.op_lc_fused) {
                const bool dh_shard = s.world > 1;
                const rad_op ro = rad::ktq::decl_ktqi_rerank(b, ktq_head, g, S, R, dh_shard, st.rr_w);
                if (ro) {
                    const rad_buf r_in = enable_hc ? zc : zk;
                    const rad_buf rd[2] = { r_in, cidx };
                    const rad_buf wr[3] = { cidx, cval, pairs };
                    rad_op_reads(b, ro, rd, 2);
                    rad_op_writes(b, ro, wr, dh_shard ? 3 : 2);
                    st.op_rerank = ro;
                }
            }
            if (s.world > 1) {
                /* Row-interleaved, so a row's pairs from every rank are adjacent, as
                 * row_topk_merge reads them. A pair of ops a step (each step's buffers live
                 * between its own ops). */
                st.op_gather = mk(b, "all_gather",
                                  { RAD_INT("world_size", s.world), RAD_INT("numel", S * R * 2),
                                    RAD_STR("dtype", "f32"), RAD_INT("row", R * 2) },
                                  {}, { pairs }, { gath });
                st.op_merge = mk(b, "row_topk_merge",
                                 { RAD_RANGE("M", 1, S), RAD_INT("R", R),
                                   RAD_INT("world_size", s.world),
                                   RAD_STR("dtype", (!enable_lc && st.op_rerank) ? "f32" : "bf16") },
                                 {}, { gath }, { cidx, cval });
                HY4_NEED(st.op_gather, "all_gather (f32 pairs)");
                HY4_NEED(st.op_merge, "row_topk_merge");
            }
            RAD_ARCH_TRY(st.t_idx.declare(b, nm, S, "dfly.cand_idx", ki, RAD_I32, R, cidx));
            RAD_ARCH_TRY(st.t_val.declare(b, nm, S, "dfly.cand_val", ki, RAD_F32, R, cval));
            if (coupled) {
                /* Q_k = the FP64 softmax (temperature 1) of the eight best logits (bf16-rounded as
                 * the greedy chain ranks them, f32 in `cval`); x_k ~ Q_k into column 0 and Q_k
                 * into state row (k, sequence). The shortlist is the merged global one at TP, the
                 * draw the one the engine staged on every rank, so x_k is the same on every rank.
                 * A greedy request (draw mode 0) keeps the argmax: greedy text is unchanged. */
                if (sabotage) {
                    /* Tests: eight distinct ids next to the mask id (never the model's choice in
                     * general), so the coupled states are valid laws over tokens the target
                     * rejects. */
                    const int64_t base = std::min<int64_t>((int64_t)mask, s.n_vocab - R);
                    st.op_csab = mk(b, "iota",
                                    { RAD_RANGE("M", 1, S * R), RAD_INT("start", base),
                                      RAD_INT("step", 1), RAD_INT("period", R) },
                                    {}, {}, { cidx });
                    HY4_NEED(st.op_csab, "iota (period)");
                }
                const bool write_prev = (enable_hc || enable_lc) && k + 1 < depth;
                const std::initializer_list<rad_buf> wr_prev = { cidx, couple_state, tokens, prev };
                const std::initializer_list<rad_buf> wr_tok = { cidx, couple_state, tokens };
                const auto& wr = write_prev ? wr_prev : wr_tok;
                if (q_temp == 1.0) {
                    st.op_couple = mk(b, "mtp_couple_propose",
                                      { RAD_RANGE("M", 1, S), RAD_INT("n_vocab", s.n_vocab),
                                        RAD_INT("round", k + 1), RAD_INT("max_rounds", depth) },
                                      {}, { cidx, cval, couple_draws }, wr);
                } else {
                    st.op_couple = mk(b, "mtp_couple_propose",
                                      { RAD_RANGE("M", 1, S), RAD_INT("n_vocab", s.n_vocab),
                                        RAD_INT("round", k + 1), RAD_INT("max_rounds", depth),
                                        RAD_F64("q_temp", q_temp) },
                                      {}, { cidx, cval, couple_draws }, wr);
                }
                HY4_NEED(st.op_couple, "mtp_couple_propose");
            } else {
                st.op_tok = decl_copy(b, S, 1, RAD_I32, cidx, tokens);
                if ((enable_hc || enable_lc) && k + 1 < depth)
                    st.op_prev = decl_copy(b, S, 1, RAD_I32, cidx, prev);
            }
            if (enable_hc || enable_lc) {
                HY4_NEED(k == 0 || st.op_pe, "embed_lookup");
                HY4_NEED(st.op_en, "rmsnorm");
                HY4_NEED(c_g.ok() && c_u.ok() && c_d.ok() && (st.op_silu_split || st.op_silu),
                         "gemm_nt / silu_mul");
                HY4_NEED((st.op_silu_split || (st.op_gcp && st.op_ucp)) &&
                             (coupled || k + 1 == depth || st.op_prev),
                         "cast");
            }
            if (enable_hc) HY4_NEED(st.op_add, "add");
            if (enable_lc) HY4_NEED(st.op_lc_fused || c_out.ok(), "gemm_nt (logit_correction.out_proj)");
            else HY4_NEED(st.op_head, "logits_gemm");
            HY4_NEED(st.op_lc_fused || st.op_ctopk || (st.op_lcast && st.op_topk),
                     "cast and row_topk (bf16)");
            HY4_NEED(coupled || st.op_tok, "cast");
        }
        if (sabotage && !coupled) {
            op_sabotage = mk(b, "fill",
                             { RAD_RANGE("M", 1, S), RAD_INT("n", depth), RAD_STR("dtype", "i32"),
                               RAD_F64("value", (double)mask) },
                             {}, {}, { tokens });
            HY4_NEED(op_sabotage, "fill (i32)");
        }
        RAD_ARCH_TRY(t_tokens.declare(b, nm, S, "dfly.tokens", -1, RAD_I32, depth, tokens));
        if (taps_on()) {
            /* What the core handed the pass: positions, the sparse group's slots, the anchors. */
            for (auto* t : { &t_slot, &t_pos }) {
                const char* key = t == &t_slot ? "dbg.dfly.slot" : "dbg.dfly.pos";
                t->buf = decl_b(b, nm.f("%s", key), RAD_I32, { Md, 1 }, RAD_BUF_PERSIST);
                t->width = 1;
                t->op = raw_copy(b, Md, t->buf);
                HY4_NEED(t->buf && t->op, "cast (i32)");
            }
            t_anchor.buf = decl_b(b, nm.f("dbg.dfly.anchor"), RAD_I32, { S, 1 }, RAD_BUF_PERSIST);
            t_anchor.width = 1;
            t_anchor.op = raw_copy(b, S, t_anchor.buf);
            HY4_NEED(t_anchor.buf && t_anchor.op, "cast (i32)");
        }

        RadDrafterDecl dd{};
        dd.name = enable_lc ? "dfly2.1" : "dfly2";
        dd.kind = RAD_DRAFT_BLOCK;
        dd.depth = (int)depth;
        dd.proposal = tokens;
        dd.proposal_pitch = depth;
        dd.mask_token = mask;
        /* No cache of its own, so no floor: 1 rather than 0, because the core reads a window of 0
         * after a prefix hit as "the hole never closes" and would never draft.
         * The refill this asks for ends a hit one token early, which costs one row. */
        dd.window = 1;
        dd.block = block;
        RAD_ARCH_TRY(rad_declare_drafter(b, &dd));
        /* D-06: the short block, which the core stages per step under load (--draft-short-from). */
        if (block_lo) RAD_ARCH_TRY(rad_drafter_short_block(b, block_lo));
        return RAD_OK;
    }

    /* D-01: the rows mla_expand_gate_had_quant_i8g takes at most (the trunk's kFuseRows). */
    static constexpr int64_t kFuseRows = 128;

    /* rmsnorm_had_quant_i8g: the norm of `in` into `out` that writes `q8`/`s8` -- the pair of the
     * linear that reads them -- as well, byte-identical to the norm and the quantiser of that
     * linear's input it replaces. With the rank's chained quantisers (Geom::chain_q8) it carries the
     * chain, as the trunk's does. Only libr4d declares it: elsewhere (libref, libavx) the plain
     * norm and the linear's own quantiser run, as where it does not resolve. */
    static rad_op decl_norm_codes(RadBuilder* b, const Geom& g, int64_t rows, int64_t n, double eps,
                                  rad_weight gain, rad_buf in, rad_buf out, rad_buf q8,
                                  rad_buf s8, int64_t grp) {
        if (!rad_op_declared(b, "rmsnorm_had_quant_i8g")) return 0;
        return mk_opt(b, "rmsnorm_had_quant_i8g",
                      { RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", eps),
                        RAD_INT("group", grp), RAD_STR("dtype", "bf16") },
                      { gain }, { in }, { q8, s8, out });
    }
    /* Whether `p` quantises its input itself (an int8 plan of its own, not a fed one), into the
     * pair a fused producer can write instead. */
    static bool qplans(const Proj& p) { return p.q && p.lin.q8 && p.lin.s8 && !p.lin.fed; }

    /* A draft linear's step over `n` rows of `in` into `out`; `codes_ready` says a fused producer
     * wrote this step's codes, so the step issues its own quantiser not. */
    static void run(RadCtx* c, const Proj& p, rad_buf in, rad_buf out, int64_t n,
                    bool codes_ready = false) {
        if (p.q) {
            ActFP8 a{};
            a.x = in;
            a.q8 = p.q8;   /* the persist chain's pair; a layer linear takes its own */
            a.s8 = p.s8;
            if (p.q8) a.g8 = p.g8;
            p.lin.step(c, a, out, n, 0, 0, -1, codes_ready);
        } else {
            RAD_ISSUE_N(c, p.op, n, brows(in, n), RAD_W(p.w), brows(out, n));
        }
    }

    /* The query pass (draft_pass 1). */
    void query(RadCtx* c, const RadBatch* batch) const {
        const int64_t n = batch->n_seq, M = batch->n_tok;
        /* The drafter's block or, under load, its short one (D-06): as many rounds as proposals. */
        const int64_t blk = block_lo > 0 && n > 0 && M == n * block_lo ? block_lo : block;
        const int64_t rounds = depth - (block - blk);
        if (!served || n <= 0 || M != n * blk || M > Md || !batch->anchor_rows) {
            rad_step_fail(c, "hyv4flash: the DFly2 query pass needs the drafter's block (or its "
                             "short block) of rows a sequence and the anchor rows "
                             "(RadBatch::anchor_rows)");
            return;
        }
        const auto* kb = kv_batch(batch, kvg);
        if (!kb || !kb->slot_mapping || !kb->block_table) {
            rad_step_fail(c, "hyv4flash: the DFly2 query pass carries no sparse latent group");
            return;
        }
        const RadOperand pos = praw(batch->positions, RAD_I32, M);
        const RadOperand rpos = rope_pos_of(s, batch, M);
        const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, n + 1);
        const RadOperand src = praw(batch->anchor_rows, RAD_I32, n);
        const RadOperand bt = praw2(kb->block_table, RAD_I32, n, kb->block_table_pitch);
        if (t_pos.op) {
            RAD_ISSUE_N(c, t_pos.op, M, pos, brows(t_pos.buf, M));
            RAD_ISSUE_N(c, t_slot.op, M, praw(kb->slot_mapping, RAD_I32, M), brows(t_slot.buf, M));
            RAD_ISSUE_N(c, t_anchor.op, n, src, brows(t_anchor.buf, n));
        }
        /* A */
        RAD_ISSUE_N(c, op_embed, M, praw(batch->token_ids, RAD_I32, M), RAD_W(token), brows(x, M));
        t_embed.step(c, brows(x, M), M);
        /* B */
        RAD_ISSUE_N(c, blk == block ? op_row0 : op_row0_lo, n, brows(row0, n));
        RAD_ISSUE_N(c, op_ea, n, brows(x, M), brows(row0, n), brows(pe, n));
        RAD_ISSUE_N(c, op_th, n, RAD_B(final_hidden), src, brows(th, n));
        RAD_ISSUE_N(c, op_fen, n, brows(pe, n), RAD_W(f_enorm), bcol(cat, 0, E, n));
        RAD_ISSUE_N(c, op_fhn, n, brows(th, n), RAD_W(f_hnorm), bcol(cat, E, E, n));
        if (p_fuse.lin.is_ktq()) {
            const rad::ktq::KtqAq* aqf = aq_fuse.issue(c, n);
            p_fuse.lin.step_ktq(c, cat, fu, n, 0, n, -1, aqf, nullptr);
        } else {
            run(c, p_fuse, cat, fu, n);
        }
        const rad_buf fg_out = fuse012 ? fu_g : fu;
        RAD_ISSUE_N(c, op_fgate, n, brows(fu, n), RAD_W(f_gate), brows(fg_out, n));
        RAD_ISSUE_N(c, op_fadd, n, brows(pe, n), brows(fg_out, n), brows(ea, n));
        t_fused.step(c, brows(ea, n), n);
        RAD_ISSUE_N(c, op_scatter, n, brows(ea, n), brows(row0, n), brows(x, M));
        if (fuse012 && blk > 1) {
            RAD_ISSUE_N(c, blk == block ? op_row1 : op_row1_lo, n, brows(row1, n));
            RAD_ISSUE_N(c, op_ea1, n, brows(x, M), brows(row1, n), brows(eb, n));
            RAD_ISSUE_N(c, op_fgate1, n, brows(fu, n), RAD_W(f_gate1), brows(fu_g, n));
            RAD_ISSUE_N(c, op_fadd1, n, brows(eb, n), brows(fu_g, n), brows(ea, n));
            RAD_ISSUE_N(c, op_scatter1, n, brows(ea, n), brows(row1, n), brows(x, M));
        }
        if (fuse012 && blk > 2) {
            RAD_ISSUE_N(c, blk == block ? op_row2 : op_row2_lo, n, brows(row2, n));
            RAD_ISSUE_N(c, op_ea2, n, brows(x, M), brows(row2, n), brows(eb, n));
            RAD_ISSUE_N(c, op_fgate2, n, brows(fu, n), RAD_W(f_gate2), brows(fu_g, n));
            RAD_ISSUE_N(c, op_fadd2, n, brows(eb, n), brows(fu_g, n), brows(ea, n));
            RAD_ISSUE_N(c, op_scatter2, n, brows(ea, n), brows(row2, n), brows(x, M));
        }
        if (op_ident) RAD_ISSUE_N(c, op_ident, n * ident_w, bcol_at(ident, 0, ident_w, 0, ident_w, n));
        /* C, D */
        const int64_t half = (L + RO) / 2;
        bool attn_norm_done = false;
        for (size_t li = 0; li < lay.size(); ++li) {
            const Layer& d = lay[li];
            const Snap* sn = snap_of(d.ixl);
            RAD_ISSUE_N(c, d.op_tab, M, brow_slice(snap_sel, sn->base, snap_t, sn->width),
                        brow_slice(snap_nsel, sn->base, snap_t, 1), src, bt, pos, cu,
                        brows(d.tab, M), brows(d.len, M), brows(d.cnt, M));
            if (d.op_tap_tab) {
                RAD_ISSUE_N(c, d.op_tap_tab, M, brow_slice(snap_ids, sn->base, snap_t, sn->width),
                            brow_slice(snap_nsel, sn->base, snap_t, 1), src,
                            bcol_at(ident, 0, ident_w, 0, ident_w, n), pos, cu,
                            brows(d.tap_tab, M), brows(d.t_len.buf, M), RAD_NONE);
            }
            if (!attn_norm_done) {
                if (d.op_attn_norm_q)
                    RAD_ISSUE_N(c, d.op_attn_norm_q, M, brows(x, M), RAD_NONE, RAD_W(d.attn_norm),
                                brows(d.p_qa.lin.q8, M), brows(d.p_qa.lin.s8, M), brows(xn, M));
                else
                    RAD_ISSUE_N(c, d.op_attn_norm, M, brows(x, M), RAD_W(d.attn_norm), brows(xn, M));
            }
            attn_norm_done = false;
            d.t_in.step(c, brows(xn, M), M);
            const rad_buf qa_in = d.ra ? qa_raw : qa;
            const bool ac = d.op_attn_norm_q != 0;
            const rad::ktq::KtqAq* aqi = d.aq_in.issue(c, M);
            const rad::ktq::KtqNtPrep* prepi = aqi ? nullptr : d.prep_in.issue(c, M);
            if (d.p_qa.lin.is_ktq()) d.p_qa.lin.step_ktq(c, xn, qa_in, M, 0, M, -1, aqi, prepi);
            else                     run(c, d.p_qa, xn, qa_in, M, ac);
            const rad::ktq::KtqAq* aqqb = (!d.ra && d.p_qb.lin.is_ktq()) ? d.aq_qb.issue(c, M) : nullptr;
            const rad::ktq::KtqNtPrep* prepqb = (!d.ra && d.p_qb.lin.is_ktq() && !aqqb)
                ? d.prep_qb.issue(c, M) : nullptr;
            if (!aqqb && !prepqb) {
                if (d.op_qa_norm_q)
                    RAD_ISSUE_N(c, d.op_qa_norm_q, M, brows(qa_in, M), RAD_NONE, RAD_W(d.qa_norm),
                                brows(d.p_qb.lin.q8, M), brows(d.p_qb.lin.s8, M), brows(qa, M));
                else
                    RAD_ISSUE_N(c, d.op_qa_norm, M, brows(qa_in, M), RAD_W(d.qa_norm), brows(qa, M));
            }
            d.t_qres.step(c, brows(qa, M), M);
            if (d.p_qb.lin.is_ktq())
                d.p_qb.lin.step_ktq(c, qa, d.q_b_out, M, 0, M, -1, aqqb, prepqb);
            else
                run(c, d.p_qb, qa, d.q_b_out, M, d.op_qa_norm_q != 0);
            if (d.op_qsplit) {
                RAD_ISSUE_N(c, d.op_qsplit, M, brows(q_flat, M), rpos, brows(q_nope, M),
                            brows(q_rope, M));
            } else {
                RadOperand qn = brows(q, M), qr = qn;
                qn.cols = N;
                qr.offset = N;
                qr.cols = RO;
                RAD_ISSUE_N(c, d.op_qn, M, qn, brows(q_nope, M));
                RAD_ISSUE_N(c, d.op_qr, M, qr, brows(q_rope, M));
                /* q_rope stays unrotated here when q_split_rope is absent: mla_attn_sel_sink
                 * folds its rotary via rpos. */
            }
            if (d.p_kva.lin.is_ktq()) d.p_kva.lin.step_ktq(c, xn, row, M, 0, M, -1, aqi, prepi);
            else                      run(c, d.p_kva, xn, row, M, ac && d.p_kva.lin.q8 == d.p_qa.lin.q8);
            /* Every row of the block into trunk layer Lkv's cache before any row attends. The
             * row's norm, rotary and store are one launch where it is declared (and the cache
             * streams nothing: that store is kv_store_streamed). */
            const RadOperand slots = praw(kb->slot_mapping, RAD_I32, M);
            const bool row_q = d.op_row_q && !kb->stream;
            if (row_q) {
                RAD_ISSUE_N(c, d.op_row_q, M, brows(row, M), RAD_W(d.kv_norm), rpos, slots,
                            kv_cache(kvg, d.kvl));
            } else {
                RAD_ISSUE_N(c, d.op_kv_norm, M, bcol(row, 0, L, M), RAD_W(d.kv_norm), bcol(row, 0, L, M));
                RAD_ISSUE_N(c, d.op_k_rope, M, bcol(row, L, RO, M), rpos);
            }
            d.t_row.step(c, brows(row, M), M);
            if (!row_q) {
                if (break_store_late && !kb->stream) {
                    /* (test only) the attention first, over the previous pass's rows */
                } else if (!kb->stream) {
                    RAD_ISSUE_N(c, d.op_store, M, bcol(row, 0, half, M), bcol(row, half, half, M),
                                slots, kv_cache(kvg, d.kvl));
                } else {
                    const bool staged = kv_stage_wait(c, kvg, kb, d.kvl);
                    const KVStreamLayer S = kv_stream_layer(c, kvg, d.kvl, kb);
                    if (!d.op_store_stream || !S.host || S.blocks <= 0) {
                        rad_step_fail(c, "hyv4flash: the sparse latent cache streams but the build has "
                                         "no kv_store_streamed row for the DFly2 draft rows");
                        return;
                    }
                    RAD_ISSUE_N(c, d.op_store_stream, M, bcol(row, 0, half, M),
                                bcol(row, half, half, M), slots, kv_cache(kvg, d.kvl),
                                praw(S.res, RAD_I32, S.blocks),
                                praw2(S.host, RAD_U8, S.blocks, S.bbytes),
                                (staged || !S.slot_block || S.slots <= 0)
                                    ? RAD_NONE : praw(S.slot_block, RAD_I32, S.slots));
                    if (staged)
                        RAD_ISSUE_N(c, d.op_store, M, bcol(row, 0, half, M), bcol(row, half, half, M),
                                    slots, kv_cache(kvg, d.kvl));
                }
            }
            if (d.p_gate.lin.is_ktq()) d.p_gate.lin.step_ktq(c, xn, gt, M, 0, M, -1, aqi, prepi);
            else                       run(c, d.p_gate, xn, gt, M, ac && d.p_gate.lin.q8 == d.p_qa.lin.q8);
            d.t_gate.step(c, brows(gt, M), M);
            RAD_ISSUE_N(c, d.op_absorb, M, brows(q_nope, M), RAD_W(d.kv_b), brows(q_lat, M));
            if (kb->stream && !kv_stage_layer(c, kvg, kb, d.kvl)) {
                /* The table names block ids; the ring holds slots (as the trunk's sel). */
                const KVStreamLayer S = kv_stream_layer(c, kvg, d.kvl, kb);
                if (!d.op_resolve || !S.host || S.blocks <= 0 || S.slots <= 0) {
                    rad_step_fail(c, "hyv4flash: the sparse latent cache streams but the build has "
                                     "no kv_resolve for the DFly2 table");
                    return;
                }
                kv_resolve_issue(c, d.op_resolve, S, brows(d.tab, M), brows(d.cnt, M), kvg, d.kvl, M);
            }
            if (d.op_qsplit) {
                RAD_ISSUE_N(c, d.op_attn, M, brows(q_lat, M), brows(q_rope, M), kv_cache(kvg, d.kvl),
                            brows(d.tab, M), brows(d.len, M), RAD_W(d.sinks), brows(lat, M));
            } else {
                RAD_ISSUE_N(c, d.op_attn, M, brows(q_lat, M), brows(q_rope, M), kv_cache(kvg, d.kvl),
                            brows(d.tab, M), brows(d.len, M), RAD_W(d.sinks), brows(lat, M), rpos);
            }
            if (break_store_late && !kb->stream)
                RAD_ISSUE_N(c, d.op_store, M, bcol(row, 0, half, M), bcol(row, half, half, M), slots,
                            kv_cache(kvg, d.kvl));
            const bool aq_or_prep_out = d.p_out.lin.is_ktq() &&
                                        (d.aq_out.takes(M) || d.prep_out.takes(M));
            /* the fused expansion takes at most kFuseRows rows: a taller block of drafts keeps
             * mla_expand_gate (when served) or the plain expansion and o_proj's own quantiser */
            const bool xq = !aq_or_prep_out && d.op_expand_q && M <= kFuseRows;
            if (xq) {
                RAD_ISSUE_N(c, d.op_expand_q, M, brows(lat, M), RAD_W(d.kv_b), brows(gt, M),
                            brows(d.p_out.lin.q8, M), brows(d.p_out.lin.s8, M));
            } else if (!aq_or_prep_out && d.op_expand_gate) {
                RAD_ISSUE_N(c, d.op_expand_gate, M, brows(lat, M), RAD_W(d.kv_b), brows(gt, M),
                            brows(ag, M));
            } else {
                RAD_ISSUE_N(c, d.op_expand, M, brows(lat, M), RAD_W(d.kv_b), brows(ao, M));
                if (!aq_or_prep_out)
                    RAD_ISSUE_N(c, d.op_gmul, M, brows(ao, M), brows(gt, M), brows(ag, M));
            }
            if (d.p_out.lin.is_ktq()) {
                const rad::ktq::KtqAq* aqo = aq_or_prep_out ? d.aq_out.issue(c, M) : nullptr;
                const rad::ktq::KtqNtPrep* prepo = (aq_or_prep_out && !aqo)
                    ? d.prep_out.issue(c, M) : nullptr;
                d.p_out.lin.step_ktq(c, ag, o, M, 0, M, -1, aqo, prepo);
            } else {
                run(c, d.p_out, ag, o, M, xq);
            }
            if (d.op_ar_ffn_norm_q) {
                if (d.post)
                    RAD_ISSUE_N(c, d.op_ar_ffn_norm_q, M, brows(o, M), brows(x, M),
                                RAD_W(d.ffn_norm), brows(d.p_gu.lin.q8, M),
                                brows(d.p_gu.lin.s8, M), brows(xn, M), RAD_W(d.post_norm));
                else
                    RAD_ISSUE_N(c, d.op_ar_ffn_norm_q, M, brows(o, M), brows(x, M),
                                RAD_W(d.ffn_norm), brows(d.p_gu.lin.q8, M),
                                brows(d.p_gu.lin.s8, M), brows(xn, M));
                if (kb->stream) kv_stage_next(c, kvg, d.kvl);
            } else {
                issue_all_reduce(c, op_ar_o, o, M, E);
                d.t_oproj.step(c, brows(o, M), M);
                const rad_buf ab = d.post ? y : o;
                if (d.post) RAD_ISSUE_N(c, d.op_post, M, brows(o, M), RAD_W(d.post_norm), brows(y, M));
                d.t_out.step(c, brows(ab, M), M);
                RAD_ISSUE_N(c, d.op_add1, M, brows(x, M), brows(ab, M), brows(x, M));
                d.t_mid.step(c, brows(x, M), M);
                if (kb->stream) kv_stage_next(c, kvg, d.kvl);
                if (d.op_ffn_norm_q)
                    RAD_ISSUE_N(c, d.op_ffn_norm_q, M, brows(x, M), RAD_NONE, RAD_W(d.ffn_norm),
                                brows(d.p_gu.lin.q8, M), brows(d.p_gu.lin.s8, M), brows(xn, M));
                else
                    RAD_ISSUE_N(c, d.op_ffn_norm, M, brows(x, M), RAD_W(d.ffn_norm), brows(xn, M));
            }
            d.t_ffn_in.step(c, brows(xn, M), M);
            const bool gu_fold = d.op_gu_gated && M > 0 && M <= d.gu_gated_rows;
            if (gu_fold) {
                if (!d.op_ffn_norm_q) {
                    ActQ a{};
                    a.x = xn;
                    d.p_gu.lin.quantise(c, d.p_gu.lin.with_codes(a), M, 0, M);
                }
                RAD_ISSUE_N(c, d.op_gu_gated, M, brows(d.p_gu.lin.q8, M), brows(d.p_gu.lin.s8, M),
                            RAD_W(d.p_gu.lin.w), RAD_W(d.p_gu.lin.ws),
                            brows(d.p_down.lin.q8, M), brows(d.p_down.lin.s8, M));
                run(c, d.p_down, ffo, y, M, true);
            } else {
                if (d.p_gu.lin.is_ktq()) {
                    const rad::ktq::KtqAq* aqgu = d.aq_gu.issue(c, M);
                    const rad::ktq::KtqNtPrep* prepgu = aqgu ? nullptr : d.prep_gu.issue(c, M);
                    d.p_gu.lin.step_ktq(c, xn, ffgu, M, 0, M, -1, aqgu, prepgu);
                } else {
                    run(c, d.p_gu, xn, ffgu, M, d.op_ffn_norm_q != 0);
                }
                if (d.p_down.lin.is_ktq()) {
                    const rad::ktq::KtqAq* aqd = d.aq_down.issue(c, M);
                    if (!aqd) RAD_ISSUE_N(c, d.op_silu, M, brows(ffgu, M), brows(ffo, M));
                    d.p_down.lin.step_ktq(c, ffo, y, M, 0, M, -1, aqd, nullptr);
                } else {
                    if (d.op_gated)
                        RAD_ISSUE_N(c, d.op_gated, M, brows(ffgu, M), brows(d.p_down.lin.q8, M),
                                    brows(d.p_down.lin.s8, M));
                    else
                        RAD_ISSUE_N(c, d.op_silu, M, brows(ffgu, M), brows(ffo, M));
                    run(c, d.p_down, ffo, y, M, d.op_gated != 0);
                }
            }
            if (d.op_ar_next_norm_q && li + 1 < lay.size()) {
                const Layer& nxt = lay[li + 1];
                RAD_ISSUE_N(c, d.op_ar_next_norm_q, M, brows(y, M), brows(x, M),
                            RAD_W(nxt.attn_norm), brows(nxt.p_qa.lin.q8, M),
                            brows(nxt.p_qa.lin.s8, M), brows(xn, M));
                attn_norm_done = true;
            } else {
                issue_all_reduce(c, op_ar_y, y, M, E);
                d.t_mlp.step(c, brows(y, M), M);
                if (d.op_add2)   /* 0 where the last layer's add moved into the final norm (D-01) */
                    RAD_ISSUE_N(c, d.op_add2, M, brows(x, M), brows(y, M), brows(x, M));
                d.t_resid.step(c, brows(x, M), M);
            }
        }
        /* E */
        if (op_final_add)
            RAD_ISSUE_N(c, op_final_add, M, brows(x, M), brows(y, M), RAD_W(out_norm), brows(z, M));
        else
            RAD_ISSUE_N(c, op_final, M, brows(x, M), RAD_W(out_norm), brows(z, M));
        t_final.step(c, brows(z, M), M);
        /* F. Every round's rows of z and their norm first, one launch each over rounds * n rows
         * (D-02), round k at rows [k * n, (k + 1) * n). */
        const int64_t RN = rounds * n;
        const int64_t Vr = g.n_vocab;
        if (n == 1 && op_rowk_1) {
            RAD_ISSUE_N(c, op_rowk_1, rounds, brows(rowk, rounds));
        } else {
            for (int64_t k = 0; k < rounds; ++k) {
                const Step& st = steps[(size_t)k];
                RAD_ISSUE_N(c, blk == block ? st.op_rowk : st.op_rowk_lo, n, brow_slice(rowk, k * n, n, 1));
            }
        }
        RAD_ISSUE_N(c, op_zk, RN, brows(z, M), brows(rowk, RN), brows(zk, RN));
        if (enable_hc || enable_lc)
            RAD_ISSUE_N(c, op_hn, RN, brows(zk, RN), RAD_W(c_hnorm), bcol(ccat, 0, E, RN));
        if (enable_lc) {
            const rad_buf hdst = head_use_pad ? head_pad : logits;
            if (head_use_span || ktq_head.is_ktqi)
                rad::ktq::issue_ktq_proj(c, op_head_all, RN, ktq_head, zk, hdst);
            else
                RAD_ISSUE_N(c, op_head_all, RN, brows(zk, RN), RAD_W(head), brows(logits, RN));
            if (op_head_slice)
                RAD_ISSUE_N(c, op_head_slice, RN, bcol(head_pad, head_col_off, Vr, RN),
                            brows(logits, RN));
        }
        /* gate and up read one input: where both are int8 linears of one code form they share the
         * chain's code pair, so up reads the codes gate's quantiser has just written (the same op
         * over the same rows) instead of writing them again. */
        const bool up_fed = (enable_hc || enable_lc) && c_g.q && c_u.q && c_g.q8 &&
                            c_g.q8 == c_u.q8 && c_g.s8 == c_u.s8 && c_g.lin.op_q &&
                            c_g.lin.form.same(c_u.lin.form);
        /* A correction linear over round rows [r0, r0 + n) of `ccat`, into rows [0, n) of `out`. */
        auto corr = [&](const Proj& p, int64_t r0, rad_buf out, bool codes_ready,
                        const rad::ktq::KtqAq* aqc, const rad::ktq::KtqNtPrep* prepc) {
            if (p.lin.is_ktq()) {
                p.lin.step_ktq(c, ccat, out, 0, r0, n, 0, aqc, prepc);
                return;
            }
            if (!p.q) {
                RAD_ISSUE_N(c, p.op, n, brow_slice(ccat, r0, n, 2 * E), RAD_W(p.w), brows(out, n));
                return;
            }
            ActFP8 a{};
            a.x = ccat;
            a.q8 = p.q8;
            a.s8 = p.s8;
            if (p.q8) a.g8 = p.g8;
            p.lin.step(c, a, out, 0, r0, n, 0, codes_ready);
        };
        for (int64_t k = 0; k < rounds; ++k) {
            const Step& st = steps[(size_t)k];
            const int64_t r0 = break_chain_rows ? 0 : k * n;
            if (enable_hc || enable_lc) {
                if (k > 0) RAD_ISSUE_N(c, st.op_pe, n, brows(prev, n), RAD_W(token), brows(pe, n));
                RAD_ISSUE_N(c, st.op_en, n, brows(pe, n), RAD_W(c_enorm), bcol_at(ccat, r0, 2 * E, E, E, n));
                const rad::ktq::KtqAq* aqc = aq_chain.issue_rows(c, r0, n);
                const rad::ktq::KtqNtPrep* prepc = aqc ? nullptr : prep_chain.issue_rows(c, r0, n);
                corr(c_g, r0, cg, false, aqc, prepc);
                corr(c_u, r0, cup, up_fed, aqc, prepc);
                if (st.op_silu_split) {
                    RAD_ISSUE_N(c, st.op_silu_split, n, brows(cg, n), brows(cup, n), brows(cff, n));
                } else {
                    RAD_ISSUE_N(c, st.op_gcp, n, brows(cg, n), bcol(cgu, 0, Cw, n));
                    RAD_ISSUE_N(c, st.op_ucp, n, brows(cup, n), bcol(cgu, Cw, Cw, n));
                    RAD_ISSUE_N(c, st.op_silu, n, brows(cgu, n), brows(cff, n));
                }
            }
            RadOperand lrow = brows(logits, n);
            if (enable_lc) {
                if (c_d.lin.is_ktq()) {
                    const rad::ktq::KtqAq* aqd = aq_cd.issue(c, n);
                    c_d.lin.step_ktq(c, cff, lc_low, n, 0, n, -1, aqd, nullptr);
                } else {
                    run(c, c_d, cff, lc_low, n);
                }
                issue_all_reduce(c, op_ar_c, lc_low, n, lc_rank);
                lrow = brow_slice(logits, r0, n, Vr);
                if (st.op_lc_fused) {
                    RAD_ISSUE_N(c, st.op_lc_fused, n,
                                brows(lc_low, n), RAD_W(lc_out), RAD_W(st.c_slot_scale_k), lrow,
                                brows(cidx, n), brows(cval, n),
                                st.op_merge ? brows(pairs, n) : RAD_NONE);
                } else {
                    if (st.op_slot_scale)
                        RAD_ISSUE_N(c, st.op_slot_scale, n, brows(lc_low, n),
                                    RAD_W(st.c_slot_scale_k), brows(lc_low, n));
                    st.t_corr.step(c, brows(lc_low, n), n);
                    run(c, c_out, lc_low, lc_delta, n);
                    RAD_ISSUE_N(c, st.op_lc_add, n, lrow, brows(lc_delta, n), lrow);
                }
            } else {
                if (enable_hc) {
                    if (c_d.lin.is_ktq()) {
                        const rad::ktq::KtqAq* aqd = aq_cd.issue(c, n);
                        c_d.lin.step_ktq(c, cff, cd, n, 0, n, -1, aqd, nullptr);
                    } else {
                        run(c, c_d, cff, cd, n);
                    }
                    issue_all_reduce(c, op_ar_c, cd, n, E);
                    RAD_ISSUE_N(c, st.op_add, n, brow_slice(zk, r0, n, E), brows(cd, n), brows(zc, n));
                    st.t_corr.step(c, brows(zc, n), n);
                    const rad_buf hdst = head_use_pad ? head_pad : logits;
                    if (head_use_span || ktq_head.is_ktqi)
                        rad::ktq::issue_ktq_proj(c, st.op_head, n, ktq_head, zc, hdst);
                    else
                        RAD_ISSUE_N(c, st.op_head, n, brows(zc, n), RAD_W(head), lrow);
                    if (st.op_head_slice)
                        RAD_ISSUE_N(c, st.op_head_slice, n, bcol(head_pad, head_col_off, Vr, n),
                                    brows(logits, n));
                } else {
                    const rad_buf hdst = head_use_pad ? head_pad : logits;
                    const int64_t hdw = head_use_pad ? head_rows : Vr;
                    if (head_use_span || ktq_head.is_ktqi)
                        rad::ktq::issue_ktq_proj_rows(c, st.op_head, n, r0, ktq_head, zk, E,
                                                      hdst, hdw, nullptr, 0);
                    else
                        RAD_ISSUE_N(c, st.op_head, n, brow_slice(zk, r0, n, E), RAD_W(head), lrow);
                    if (st.op_head_slice)
                        RAD_ISSUE_N(c, st.op_head_slice, n, bcol(head_pad, head_col_off, Vr, n),
                                    brows(logits, n));
                }
            }
            if (st.op_lc_fused) {
                if (st.op_merge) {
                    RAD_ISSUE(c, st.op_gather, RAD_B(pairs), RAD_B(gath));
                    RAD_ISSUE_N(c, st.op_merge, n, brows(gath, n), brows(cidx, n), brows(cval, n));
                }
            } else {
                st.t_logits.step(c, lrow, n);
                if (!st.op_ctopk) RAD_ISSUE_N(c, st.op_lcast, n, lrow, brows(lbf, n));
                /* cast_row_topk reads the f32 logits where row_topk reads their bf16 copy */
                const rad_op topk = st.op_ctopk ? st.op_ctopk : st.op_topk;
                const RadOperand tin = st.op_ctopk ? lrow : brows(lbf, n);
                const RadOperand rr_in = enable_hc ? brows(zc, n) : brow_slice(zk, r0, n, E);
                if (st.op_merge) {
                    RAD_ISSUE_N(c, topk, n, tin, brows(cidx, n), brows(cval, n), brows(pairs, n));
                    /* DFly2.1 skips ktqi_rerank because ktqi_rerank recomputes raw X @ W_head^T
                     * without adding scale * lc_delta (natural-order cub K6.0 is already near-exact). */
                    if (!enable_lc && st.op_rerank)
                        RAD_ISSUE_N(c, st.op_rerank, n, rr_in, RAD_W(st.rr_w[0]), RAD_W(st.rr_w[1]),
                                    RAD_W(st.rr_w[2]), brows(cidx, n), brows(cidx, n), brows(cval, n),
                                    brows(pairs, n));
                    RAD_ISSUE(c, st.op_gather, RAD_B(pairs), RAD_B(gath));
                    RAD_ISSUE_N(c, st.op_merge, n, brows(gath, n), brows(cidx, n), brows(cval, n));
                } else {
                    RAD_ISSUE_N(c, topk, n, tin, brows(cidx, n), brows(cval, n), RAD_NONE);
                    if (!enable_lc && st.op_rerank)
                        RAD_ISSUE_N(c, st.op_rerank, n, rr_in, RAD_W(st.rr_w[0]), RAD_W(st.rr_w[1]),
                                    RAD_W(st.rr_w[2]), brows(cidx, n), brows(cidx, n), brows(cval, n),
                                    RAD_NONE);
                }
            }
            st.t_idx.step(c, brows(cidx, n), n);
            st.t_val.step(c, brows(cval, n), n);
            if (st.op_couple) {
                if (st.op_csab) RAD_ISSUE_N(c, st.op_csab, n * R, bcol_at(cidx, 0, R, 0, R, n));
                RAD_ISSUE_N(c, st.op_couple, n, brows(cidx, n), brows(cval, n),
                            praw(batch->seq_ids, RAD_I32, batch->n_seq),
                            brows(couple_draws, n), RAD_B(couple_state),
                            bcol(tokens, k, 1, n),
                            ((enable_hc || enable_lc) && k + 1 < rounds)
                                ? brows(prev, n) : RAD_NONE);
            } else {
                RAD_ISSUE_N(c, st.op_tok, n, bcol(cidx, 0, 1, n), bcol(tokens, k, 1, n));
                /* The next round's embedding reads `prev`; the last round has no reader. */
                if ((enable_hc || enable_lc) && k + 1 < rounds)
                    RAD_ISSUE_N(c, st.op_prev, n, bcol(cidx, 0, 1, n), brows(prev, n));
            }
        }
        if (op_sabotage) RAD_ISSUE_N(c, op_sabotage, n, brows(tokens, n));
        t_tokens.step(c, brows(tokens, n), n);
    }
};

}  // namespace hyv4flash
#endif
