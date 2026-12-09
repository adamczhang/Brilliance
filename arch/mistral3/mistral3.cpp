/* mistral3 -- the Mistral 3 causal decoders: Ministral 3 (3B/8B/14B) and Mistral Medium 3.5 (128B).
 *
 * ============================== WHAT IT SERVES ==============================
 *
 * transformers' `ministral3` text model (inside `Mistral3ForConditionalGeneration`, or alone as
 * `Ministral3ForCausalLM`) and llama.cpp's `mistral3` GGUF architecture: a plain pre-norm decoder.
 *
 *   x = embed(tokens)                                   no embedding scale
 *   per layer: h = rms(x) * w            (eps from the config, gain w, not 1 + w)
 *              q, k, v = h Wq, h Wk, h Wv               GQA, query head h reads KV head h / gqa
 *              q, k = rope(q, k)                        YaRN, cos and sin times the magnitude
 *              q *= 1 + beta ln(1 + floor(pos / orig))  Llama 4's temperature, when beta > 0
 *              x += attn(q, k, v) Wo                    softmax scale 1 / sqrt(head_dim)
 *              x += (silu(rms(x) Wg) * (rms(x) Wu)) Wd
 *   logits = rms(x) * w_out . lm_head                   tied or untied, as the checkpoint has it
 *
 * head_dim comes from the config (Ministral 3B: 128 with hidden 3072 and 32 heads). No biases, no
 * q/k norm, no sliding window (refused when a config sets one). The rotary is mistral3_rope.h's.
 *
 * ============================== TWO SOURCES ==============================
 *
 *   ("ministral3", "")              a bf16 safetensors checkpoint converted with
 *                                   `rad-convert --arch ministral3` (the HF id `mistral3` belongs to
 *                                   nemotron35_embed, the bidirectional embedding model), or a
 *                                   text-only Ministral3ForCausalLM. Rotate-half (NeoX) pairs.
 *   ("mistral3", "gguf_ftype_15")   llama.cpp's Q4_K_M GGUF (bartowski's Medium 3.5), imported by
 *                                   rad-convert as each tensor's own block type's planes (Q4_K,
 *                                   Q5_K, Q6_K per tensor). The converter permuted q and k rows to
 *                                   adjacent pairs, so the rotary is GPT-J's. k is q5_K in every
 *                                   layer while q and v share a type (q6_K in 44 layers, q4_K in the
 *                                   others), so q and v are one fused [q | v] projection and k its
 *                                   own (world <= n_head_kv: TP 1, 2, 4 or 8 for Medium).
 *                                   Containers converted before the fusion (707 weights for Medium:
 *                                   attn_q, attn_k, attn_v apart) are still served, as three
 *                                   projections; the layout is read from the container, layer by
 *                                   layer. A conversion fuses a layer whose q and v share a block
 *                                   type unless --set mistral3.split_qv=1 asks for the separate
 *                                   form.
 *   ("mistral3", "gguf_ftype_14")   llama.cpp's Q4_K_S GGUF the same way: q4_K mostly, q6_K q
 *                                   over q5_K v in 44 of Medium's layers (served three apart), q4_K
 *                                   q and v in the others (fused).
 *
 * ============================== PICTURES ==============================
 *
 * Mistral3ForConditionalGeneration's Pixtral tower and projector (arch/common/rad_block_pixtral.h,
 * BF16, replicated on every rank), declared when the deployment has an encoder pass
 * (max_enc_patches > 0) and the metadata names a pixtral vision_config:
 *
 *   rows = gelu(merge2x2(rms(tower(patches)) * w) W_merge W_1) W_2       no biases
 *
 * The processor (core/mm/processor.cpp, image_pixtral) lays a picture out as rows of [IMG] with
 * [IMG_BREAK] after each row and [IMG_END] after the last; the tower's rows replace the [IMG]
 * embeddings (scatter_rows before the embedding's reduction: rank 0 holds the rows, the others
 * zeros), and the break and end tokens are the vocabulary's own rows. Positions are plain 1-D.
 *
 *   Ministral 3 (bf16)   the checkpoint's vision_tower.* / multi_modal_projector.*, converted into
 *                        the container.
 *   Medium 3.5 (GGUF)    llama.cpp's mmproj as a weight sidecar that adds the same `v.*` entries and
 *                        the vision metadata to the text container (rad-sidecar --mmproj), so the
 *                        78 GB container is not rewritten.
 *
 * Every linear is a LinearQ, which reads the encoding the container holds: plain bf16 through
 * `gemm_nt`, a GGUF block type through `gemm_nt_ggml` (q4_K is served by the q5_K kernels with its
 * fifth bit zero; libr4d/r4d_ds41_ggml_layout.cpp). Activations are bf16 (Geom::w_bf16: no
 * quantised activation planes).
 */
#include <arch/rad_arch.h>
#include <arch/rad_block_mlp_q.h>
#include <arch/rad_linear.h>
#include <arch/rad_block_pixtral.h>
#include <arch/rad_block_vit.h>

#include "mistral3_chat.h"
#include "mistral3_rope.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace mistral3 {

using namespace rad::arch;

/* Attention: AttnQ's plain path with the Llama 4 query temperature between the rotary and the
 * attention (AttnQ issues its whole chain in one step, so the scale cannot be slotted in). */
struct Attn {
    struct Wire {
        rad_buf x = 0;      /* the residual stream */
        ActQ    h{};        /* normed input, then the o output */
        rad_buf qkv = 0;    /* fused projection: [q | k | v], or [q | v] when `k` is set */
        /* `k` and `v` set and `qkv` 0: q, k and v as three projections (a GGUF container converted
         * before the [q | v] fusion). */
        rad_buf q = 0, k = 0, v = 0;
        ActQ    attn{};
    };
    Geom        g{};
    Wire        w{};
    int         layer = 0;
    rad_kvgroup kv = 0;
    const char* mode = "neox";
    bool        split = false;   /* k a projection of its own: [q | v] + k, or q + k + v */
    bool        three = false;   /* q, k and v apart (the pre-fusion GGUF layout) */
    rad_weight  w_norm = 0;
    LinearQ     qkv{}, q{}, k{}, v{}, o{};
    NormQuant   nq{};
    rad_op op_rope = 0, op_rope_q = 0, op_rope_k = 0, op_qlift = 0, op_qscale = 0;
    rad_op op_attn = 0, op_kv_store = 0, op_ar = 0, op_add = 0;
    int64_t qscale_from = 0;  /* positions below this scale by exactly 1 */
    bool    qscale_ok = false;  /* a loaded kernel serves position_scale for this graph */
    /* Set before declare (speed-041, Model::fold): the norm adds the previous block's delta from
     * `h` into the stream (NormQuant's residual), and this block leaves its own add to the MLP's
     * norm after it. */
    bool    fold = false;
    /* Set before declare (speed-041, Geom::ar4_norm_rows): the norm takes the previous block's
     * all-reduce (ar_in), and the MLP's norm after this block takes this one's (ar_out). */
    bool    ar_out = false;
    /* The MLP's gate_up read into the on-die cache beside this block's all-reduce (speed-041,
     * prefetch_beside); 0 where none is declared. */
    rad_op     op_pf = 0;
    rad_weight pf_w = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup group,
                const Wire& wire, const char* src_norm, const char* sq, const char* sk,
                const char* sv, const char* so, const Rope& rope);
    void step(RadCtx* c, const RadBatch* batch) const;
};

int Attn::declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup group,
                  const Wire& wire, const char* src_norm, const char* sq, const char* sk,
                  const char* sv, const char* so, const Rope& rope) {
    g = geom; w = wire; layer = l; kv = group;
    split = w.k != 0;   /* the GGUF forms: k its own */
    three = split && w.qkv == 0;
    const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();
    if (split && g.world > g.n_head_kv_all) {
        fprintf(stderr, "radiance: mistral3: [q | v] and k cannot serve world_size %d over %lld "
                        "KV heads\n", g.world, (long long)g.n_head_kv_all);
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l), src_norm));
    w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    if (!w_norm) return RAD_E_INVAL;
    RAD_ARCH_TRY(nq.declare(b, g, w_norm, fold ? w.h.x : w.x, w.h, g.n_embd, fold ? w.x : 0, 0,
                            fold && g.ar4_norm_rows > 0 ? kArAny : kArNone));

    if (three) {
        RAD_ARCH_TRY(q.declare(b, nm, g, nm.f("blk.%d.attn_q", l), q_dim, g.n_embd,
                               RAD_SHARD_ROW, grp_layer(l), { sq }, w.h, w.q));
        RAD_ARCH_TRY(k.declare(b, nm, g, nm.f("blk.%d.attn_k", l), kv_dim, g.n_embd,
                               RAD_SHARD_ROW, grp_layer(l), { sk }, w.h, w.k));
        RAD_ARCH_TRY(v.declare(b, nm, g, nm.f("blk.%d.attn_v", l), kv_dim, g.n_embd,
                               RAD_SHARD_ROW, grp_layer(l), { sv }, w.h, w.v));
        op_rope_q = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head, 0, g.head_dim, mode),
                       {w.q}, {w.q});
        op_rope_k = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head_kv, 0, g.head_dim, mode),
                       {w.k}, {w.k});
    } else if (split) {
        /* One launch for q and v (the same block type in every layer) instead of two; v's 2 KV
         * heads a rank are too few rows to stream efficiently on their own. Each output row is the
         * same dot product either way. */
        RAD_ARCH_TRY(q.declare(b, nm, g, nm.f("blk.%d.attn_qv", l), q_dim + kv_dim, g.n_embd,
                               RAD_SHARD_ROW, grp_layer(l), { sq, sv }, w.h, w.qkv, 0,
                               { q_dim, kv_dim }));
        RAD_ARCH_TRY(k.declare(b, nm, g, nm.f("blk.%d.attn_k", l), kv_dim, g.n_embd,
                               RAD_SHARD_ROW, grp_layer(l), { sk }, w.h, w.k));
        op_qlift = cast_op(b, g.max_tok, q_dim, g.dtype, g.dtype, w.qkv, w.q);
        op_rope_q = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head, 0, g.head_dim, mode),
                       {w.q}, {w.q});
        op_rope_k = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head_kv, 0, g.head_dim, mode),
                       {w.k}, {w.k});
    } else {
        RAD_ARCH_TRY(qkv.declare(b, nm, g, nm.f("blk.%d.attn_qkv", l), q_dim + 2 * kv_dim,
                                 g.n_embd, RAD_SHARD_ROW, grp_layer(l), { sq, sk, sv }, w.h, w.qkv,
                                 0, { q_dim, kv_dim, kv_dim }));
        op_rope = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head, g.n_head_kv, g.head_dim,
                                  mode),
                     {w.qkv}, {w.qkv});
        op_qlift = cast_op(b, g.max_tok, q_dim, g.dtype, g.dtype, w.qkv, w.q);
    }
    if (rope.beta4 > 0) {
        op_qscale = rw(b, RAD_OP(b, "position_scale",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                         RAD_INT("original", rope.orig4),
                                         RAD_F64("beta", rope.beta4), RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                       {w.q}, {w.q});
        qscale_from = rope.orig4;
        qscale_ok = op_qscale && rad_op_resolved(b, op_qscale);
    }
    op_attn = rw(b, rad_decl_op(b, "attn_paged",
                     RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                RAD_INT("window", 0), RAD_INT("n_head", g.n_head),
                                RAD_INT("block_size", RAD_KV_BLOCK),
                                RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                     RAD_NOWEIGHTS),
                 {w.q}, {w.attn.x});
    op_kv_store = rw(b, RAD_OP(b, "kv_store",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                    RAD_INT("n_head_kv", g.n_head_kv),
                                    RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                    RAD_STR("kv_dtype", g.kv_dtype)),
                         RAD_NOWEIGHTS),
                     three   ? std::initializer_list<rad_buf>{w.k, w.v}
                     : split ? std::initializer_list<rad_buf>{w.k, w.qkv}
                             : std::initializer_list<rad_buf>{w.qkv}, {});
    RAD_ARCH_TRY(o.declare(b, nm, g, nm.f("blk.%d.attn_output", l), g.n_embd, q_dim,
                           RAD_SHARD_COL, grp_layer(l), { so }, w.attn, w.h.x));
    if (g.world > 1) op_ar = decl_all_reduce(b, g, w.h.x);
    if (!g.fuse_add_norm)   /* folded: the MLP's norm adds this block's delta */
        op_add = rw(b, RAD_OP(b, "add",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.x, w.h.x}, {w.x});
    return RAD_OK;
}

void Attn::step(RadCtx* c, const RadBatch* batch) const {
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int32_t* used  = kvb ? kvb->seqused      : nullptr;
    const int64_t T = batch->n_tok;
    const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();
    const auto pos = praw(batch->positions, RAD_I32, T);

    nq.step(c, T);
    if (three) {
        q.step(c, w.h, w.q, T);
        k.step(c, w.h, w.k, T);
        v.step(c, w.h, w.v, T);
        RAD_ISSUE(c, op_rope_q, brows(w.q, T), pos);
        RAD_ISSUE(c, op_rope_k, brows(w.k, T), pos);
        RAD_ISSUE(c, op_kv_store, brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T),
                  kv_cache(kv, layer));
    } else if (split) {
        q.step(c, w.h, w.qkv, T);
        k.step(c, w.h, w.k, T);
        RAD_ISSUE(c, op_qlift, bcol(w.qkv, 0, q_dim, T), brows(w.q, T));
        RAD_ISSUE(c, op_rope_q, brows(w.q, T), pos);
        RAD_ISSUE(c, op_rope_k, brows(w.k, T), pos);
        RAD_ISSUE(c, op_kv_store, brows(w.k, T), bcol(w.qkv, q_dim, kv_dim, T),
                  praw(slot, RAD_I32, T), kv_cache(kv, layer));
    } else {
        qkv.step(c, w.h, w.qkv, T);
        RAD_ISSUE(c, op_rope, brows(w.qkv, T), pos);
        RAD_ISSUE(c, op_kv_store, bcol(w.qkv, q_dim, kv_dim, T),
                  bcol(w.qkv, q_dim + kv_dim, kv_dim, T), praw(slot, RAD_I32, T),
                  kv_cache(kv, layer));
        RAD_ISSUE(c, op_qlift, bcol(w.qkv, 0, q_dim, T), brows(w.q, T));
    }
    /* Below `qscale_from` the factor is exactly 1 (ln 1 = 0), so a step whose last position is
     * below it skips the op. The bound is the host's: the context before the step plus its
     * longest query. */
    if (op_qscale && (int64_t)batch->max_ctx_len + batch->max_q_len > qscale_from) {
        if (!qscale_ok) {
            rad_step_fail(c, "mistral3: a position at or past the Llama 4 temperature's original "
                             "length needs `position_scale`, and no loaded kernel serves it here");
            return;
        }
        RAD_ISSUE(c, op_qscale, brows(w.q, T), pos);
    }
    RAD_ISSUE_N(c, op_attn, batch->max_q_len,
                brows(w.q, T), kv_cache(kv, layer),
                praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                praw(used, RAD_I32, batch->n_seq), RAD_NONE, RAD_NONE,
                praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1), brows(w.attn.x, T));
    o.step(c, w.attn, w.h.x, T);
    if (op_pf) prefetch_beside(c, op_pf, pf_w, batch->phase == RAD_PHASE_DECODE ? T : INT64_MAX);
    if (op_ar && !(ar_out && ar_fused_ok(g, T)))
        RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);
    if (op_add) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h.x, T), brows(w.x, T));
}

struct Layer {
    Attn attn;
    MlpQ mlp;
};

/* Mistral's EAGLE draft head (mistralai/Mistral-Medium-3.5-128B-EAGLE, vLLM's EagleMistralModel),
 * a serial drafter (RAD_DRAFT_SERIAL) served from a drafter container of its own (rad-drafter,
 * `draft-model:`) beside the GGUF model:
 *
 *   h = the trunk's final hidden state after its output norm, at the row the pass continues from
 *   e = embed(the token one position on)                     the trunk's embedding
 *   x = fc_e e + fc_h h                                       eagle_linear over concat(e, h), split
 *   two decoder layers like the trunk's (own KV, layers n_layer and n_layer + 1)
 *   h' = rms(x) * w_norm;  logits = the trunk's lm_head over h'
 *
 * h' is both the logits input and the next round's `h`. No norm on e or h before the fc (unlike
 * DeepSeek's MTP), and layer 0 norms its input like every layer (vLLM's MistralDecoderLayer). The
 * head's linears are llama.cpp blocks (rad-drafter writes q8_0 from the release's FP8), read by
 * the same LinearQ GGUF path as the trunk's; the rotary is the trunk's (Mistral's native weights
 * rotate adjacent pairs, as the GGUF's do) without the Llama 4 temperature (the head's params.json
 * sets llama_4_scaling null). By the sign of RadBatch::draft_pass a history pass (< 0) runs both
 * layers over every row, filling their KV for the positions the trunk just committed, and the
 * head over the proposal rows (draft_out_ids); a draft round (> 1) is one row a sequence. */
struct Eagle {
    static constexpr int kDepth = 3;   /* --num-speculative-tokens auto: vLLM's operating point */
    bool       on = false;
    int        l0 = 0;                 /* the head's first layer index (the trunk's n_layer) */
    rad_buf    final_hidden = 0;       /* persist [T, E]: the trunk's normed output */
    rad_buf    hidden = 0;             /* persist [T, E]: h, then h' */
    rad_buf    emb = 0, tmp = 0, sel = 0;
    ActQ       a_emb{}, a_hid{};
    LinearQ    fc_e{}, fc_h{};
    rad_weight w_norm = 0;
    rad_op     op_prev = 0, op_embed = 0, op_embed_ar = 0, op_add = 0, op_select = 0;
    /* speed2-041: fc_e and fc_h row-sharded (each rank E / world of the outputs, then one
     * all_gather) instead of replicated; every output is the same GEMV row, so the same bytes. */
    bool       fc_shard = false;
    rad_buf    pe = 0, ph = 0;
    rad_op     op_gath = 0;
    rad_op     op_norm_sel = 0, op_norm_all = 0, op_logits = 0;
    std::vector<Layer> layers;
    /* Brilliance (slot2-042): a picture's rows in the head's embedding, as the trunk's MediaRows puts
     * them in b_x and Qwen's and GLM's MTP heads in theirs: at a picture position the history pass
     * embeds the encoder's row, not [IMG]'s. Declared only beside an encoder pass;
     * RADIANCE_MISTRAL3_EAGLE_MM=0 keeps the token lookup. The trunk verifies the proposals. */
    MediaRows  mrows{};
};

struct Model {
    Names nm{""};
    Geom  g{};
    Rope  rope{};
    bool  gguf = false;
    bool  qv = false;    /* a GGUF source's [q | v] fusion (else q, k and v apart) */
    bool  from_gguf = false;   /* converting from the GGUF itself (no container names yet) */
    int   n_qv = 0;            /* layers declared fused */
    rad_kvgroup kv = 0;
    rad_buf b_x = 0, b_qkv = 0, b_q = 0, b_k = 0, b_v = 0, b_gate_up = 0, b_hout = 0, b_logits = 0;
    ActQ a_h{}, a_attn{}, a_ffn{};
    rad_weight w_tok = 0, w_out_norm = 0, w_head = 0;
    const char* tok_type = nullptr;
    const char* head_type = nullptr;
    rad_op op_embed = 0, op_embed_ar = 0, op_final_norm = 0, op_gather = 0, op_logits = 0;
    std::vector<Layer> layers;
    /* Pictures: the Pixtral tower (an encoder pass) and the scatter of its rows into `b_x`. */
    Names vsrc{""};
    Pixtral vis;
    MediaRows mrows{};
    rad_buf b_final = 0;   /* the output norm's rows: a_h.x, or Eagle::final_hidden when drafting */
    Eagle eagle{};
};

/* A drafter container's `draft.method` (rad-drafter writes `eagle`). */
static bool eagle_meta(const RadModelMeta* meta) {
    const char* m = rad_meta_gets(meta, "draft.method", "");
    return m && !std::strcmp(m, "eagle");
}

static Model g_model[MAX_SLOTS];

static bool false_value(const char* s) {
    return s && (!std::strcmp(s, "0") || !std::strcmp(s, "false"));
}

/* The checkpoint name prefix of the text model's tensors in a safetensors source. */
static const char* hf_prefix(const RadModelMeta* meta) {
    const char* a = rad_meta_gets(meta, "architectures", "");
    if (a && std::strstr(a, "Ministral3ForCausalLM")) return "model";
    return "language_model.model";
}

/* The EAGLE head (struct Eagle), after the trunk: its buffers, the fc halves, its layers with
 * their own KV in the trunk's group, its norm, the logits over the trunk's head, and the drafter's
 * declaration. Its geometry must be the trunk's (the head reuses the trunk's Geom). */
static int declare_eagle(RadBuilder* b, Model& m, const RadModelMeta* meta, const char* scope,
                         bool media) {
    Eagle& e = m.eagle;
    Geom& g = m.g;
    Names& nm = m.nm;
    /* The head's weights are declared like the trunk's, numbered after it (blk.88.attn_q.weight,
     * blk.88.eagle_fc_e.weight, eagle_output_norm.weight): a served container's entries are its
     * declared names, and the drafter container (rad-drafter) holds exactly these, or a container
     * with the head merged in. */
    (void)scope;
    Names& dn = nm;
    const int64_t E = g.n_embd, T = g.max_tok, R = g.max_logit_rows;
    const long long nl = rad_meta_geti(meta, "draft.n_layers", -1);
    if (rad_meta_geti(meta, "draft.dim", -1) != meta->n_embd ||
        rad_meta_geti(meta, "draft.n_heads", -1) != meta->n_head ||
        rad_meta_geti(meta, "draft.n_kv_heads", -1) != meta->n_head_kv ||
        rad_meta_geti(meta, "draft.head_dim", -1) != meta->head_dim ||
        rad_meta_geti(meta, "draft.hidden_dim", -1) != meta->n_ff || nl < 1 || nl > 8) {
        fprintf(stderr, "radiance: mistral3: the EAGLE head's geometry (draft.dim %lld, n_heads %lld, "
                        "n_kv_heads %lld, head_dim %lld, hidden_dim %lld, n_layers %lld) is not the "
                        "trunk's; the head is declared with the trunk's widths\n",
                (long long)rad_meta_geti(meta, "draft.dim", -1),
                (long long)rad_meta_geti(meta, "draft.n_heads", -1),
                (long long)rad_meta_geti(meta, "draft.n_kv_heads", -1),
                (long long)rad_meta_geti(meta, "draft.head_dim", -1),
                (long long)rad_meta_geti(meta, "draft.hidden_dim", -1), nl);
        return RAD_E_UNSUPPORTED;
    }
    e.l0 = (int)g.n_layer;
    e.hidden = decl_b(b, nm.f("eagle_hidden"), g.act_dtype, {T, E}, RAD_BUF_PERSIST);
    e.emb = decl_b(b, nm.f("eagle_emb"), g.act_dtype, {T, E});
    e.tmp = decl_b(b, nm.f("eagle_tmp"), g.act_dtype, {T, E});
    e.sel = decl_b(b, nm.f("eagle_sel"), g.act_dtype, {R, E});
    if (!e.hidden || !e.emb || !e.tmp || !e.sel) return RAD_E_INVAL;
    e.a_emb.x = e.emb;
    e.a_hid.x = e.hidden;
    e.op_prev = rw(b, RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                   {e.final_hidden}, {e.hidden});
    if (m.tok_type)
        e.op_embed = rw(b, RAD_OP(b, "embed_lookup_ggml",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                         RAD_INT("n_vocab", g.n_vocab),
                                         RAD_STR("type", m.tok_type), RAD_STR("dtype", g.dtype),
                                         RAD_INT("vocab_offset", g.vocab_off)),
                              RAD_WEIGHTS(m.w_tok)),
                        {}, {e.emb});
    else
        e.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                         RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                         RAD_INT("vocab_offset", g.vocab_off)),
                              RAD_WEIGHTS(m.w_tok)),
                        {}, {e.emb});
    /* Brilliance (slot2-042): the picture rows overwrite the lookup before its reduction, as in the
     * trunk (Eagle::mrows). */
    if (media) {
        const char* mm = std::getenv("RADIANCE_MISTRAL3_EAGLE_MM");
        if (!(mm && (!std::strcmp(mm, "0") || !std::strcmp(mm, "off"))))
            RAD_ARCH_TRY(e.mrows.declare(b, T, E, e.emb));
    }
    if (g.world > 1) e.op_embed_ar = decl_all_reduce_exact(b, g, e.emb);
    const int l0 = e.l0;
    /* fc over concat(e, h) as its two column halves. Replicated on every rank (a 12288-wide output;
     * the residual stream is replicated) or, by default at more than one rank (speed2-041),
     * row-sharded: each rank its E / world outputs of both halves, their sum, then one all_gather
     * into the stream. Each output is the same GEMV row and the same add either way, so the bytes
     * are the same, and a rank reads a quarter of the two 12288 x 12288 weights a pass.
     * RADIANCE_MISTRAL3_EAGLE_FC_SHARD=0 keeps them replicated. */
    {
        const char* fs = std::getenv("RADIANCE_MISTRAL3_EAGLE_FC_SHARD");
        e.fc_shard = g.world > 1 && E % g.world == 0 && (E / g.world) % 8 == 0 &&
                     !(fs && (!std::strcmp(fs, "0") || !std::strcmp(fs, "off"))) &&
                     rad_op_declared(b, "all_gather");
    }
    if (e.fc_shard) {
        const int64_t S = E / g.world;
        e.pe = decl_b(b, nm.f("eagle_fc_pe"), g.act_dtype, {T, S});
        e.ph = decl_b(b, nm.f("eagle_fc_ph"), g.act_dtype, {T, S});
        if (!e.pe || !e.ph) return RAD_E_INVAL;
        RAD_ARCH_TRY(e.fc_e.declare(b, dn, g, dn.f("blk.%d.eagle_fc_e", l0), S, E, RAD_SHARD_ROW,
                                    grp_layer(l0), { nm.ckpt("blk.%d.eagle_fc_e.weight", l0) },
                                    e.a_emb, e.pe));
        RAD_ARCH_TRY(e.fc_h.declare(b, dn, g, dn.f("blk.%d.eagle_fc_h", l0), S, E, RAD_SHARD_ROW,
                                    grp_layer(l0), { nm.ckpt("blk.%d.eagle_fc_h.weight", l0) },
                                    e.a_hid, e.ph));
        e.op_add = rw(b, RAD_OP(b, "add",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", S), RAD_STR("dtype", g.dtype)),
                           RAD_NOWEIGHTS),
                      {e.pe, e.ph}, {e.pe});
        e.op_gath = rw(b, RAD_OP(b, "all_gather",
                            RAD_PARAMS(RAD_INT("world_size", g.world), RAD_RANGE("numel", E, T * E),
                                       RAD_STR("dtype", g.dtype), RAD_INT("row", S)),
                            RAD_NOWEIGHTS),
                       {e.pe}, {m.b_x});
        if (!e.op_add || !e.op_gath) return RAD_E_INVAL;
    } else {
        RAD_ARCH_TRY(e.fc_e.declare(b, dn, g, dn.f("blk.%d.eagle_fc_e", l0), E, E, RAD_SHARD_NONE,
                                    grp_layer(l0), { nm.ckpt("blk.%d.eagle_fc_e.weight", l0) },
                                    e.a_emb, m.b_x));
        RAD_ARCH_TRY(e.fc_h.declare(b, dn, g, dn.f("blk.%d.eagle_fc_h", l0), E, E, RAD_SHARD_NONE,
                                    grp_layer(l0), { nm.ckpt("blk.%d.eagle_fc_h.weight", l0) },
                                    e.a_hid, e.tmp));
        e.op_add = rw(b, RAD_OP(b, "add",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("dtype", g.dtype)),
                           RAD_NOWEIGHTS),
                      {m.b_x, e.tmp}, {m.b_x});
    }

    /* The layers: q, k and v apart (the release's wq, wk, wv), the trunk's buffers. */
    Attn::Wire aw{};
    aw.x = m.b_x; aw.h = m.a_h; aw.q = m.b_q; aw.k = m.b_k;
    aw.v = m.b_v ? m.b_v : decl_b(b, nm.f("eagle_v"), g.act_dtype, {T, g.kv_dim()});
    aw.attn = m.a_attn;
    MlpQ::Wire mw{};
    mw.x = m.b_x; mw.h = m.a_h; mw.gate_up = m.b_gate_up; mw.ffn = m.a_ffn;
    Rope dr = m.rope;
    dr.beta4 = 0.0;   /* the head's params.json: llama_4_scaling null */
    e.layers.resize((size_t)nl);
    for (long long i = 0; i < nl; ++i) {
        Layer& lay = e.layers[(size_t)i];
        const int l = l0 + (int)i;
        lay.attn.mode = "gptj";
        /* As the trunk's layers (speed-041's fold and junction): the first layer's norm reads the
         * fc's output whole, each later one adds the previous MLP's delta, and only the last MLP
         * adds its own (the head's norm reads the stream). */
        lay.attn.fold = g.fuse_add_norm && i > 0;
        lay.attn.ar_out = g.ar4_norm_rows > 0;
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, m.kv));
        RAD_ARCH_TRY(lay.attn.declare(b, dn, g, l, m.kv, aw,
                                      nm.ckpt("blk.%d.attn_norm.weight", l),
                                      nm.ckpt("blk.%d.attn_q.weight", l),
                                      nm.ckpt("blk.%d.attn_k.weight", l),
                                      nm.ckpt("blk.%d.attn_v.weight", l),
                                      nm.ckpt("blk.%d.attn_output.weight", l), dr));
        MlpQ::Src ms{};
        ms.norm = nm.ckpt("blk.%d.ffn_norm.weight", l);
        ms.gate = nm.ckpt("blk.%d.ffn_gate.weight", l);
        ms.up   = nm.ckpt("blk.%d.ffn_up.weight", l);
        ms.down = nm.ckpt("blk.%d.ffn_down.weight", l);
        RAD_ARCH_TRY(lay.mlp.declare(b, dn, g, l, mw, ms, g.fuse_add_norm,
                                     !g.fuse_add_norm || i + 1 == nl,
                                     g.ar4_norm_rows > 0 ? kArAny : kArNone,
                                     g.ar4_norm_rows > 0 && i + 1 < nl));
    }

    RAD_ARCH_TRY(map_copy(b, dn.f("eagle_output_norm.weight"), nm.ckpt("eagle_output_norm.weight")));
    e.w_norm = decl_w(b, dn.f("eagle_output_norm.weight"), RAD_F32, {E}, RAD_ACCESS_PER_TOKEN,
                      RAD_SHARD_NONE, grp_layer(l0));
    if (!e.w_norm) return RAD_E_INVAL;
    e.op_select = rw(b, RAD_OP(b, "gather_rows",
                           RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", E), RAD_STR("dtype", g.dtype)),
                           RAD_NOWEIGHTS),
                     {m.b_x}, {e.sel});
    auto norm = [&](int64_t rows, rad_buf in) {
        return rw(b, RAD_OP(b, "rmsnorm",
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", E), RAD_F64("eps", g.eps),
                                    RAD_F64("wadd", 0.0), RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(e.w_norm)),
                  {in}, {e.hidden});
    };
    e.op_norm_sel = norm(R, e.sel);
    e.op_norm_all = norm(T, m.b_x);
    if (m.head_type)
        e.op_logits = g.ggml_fma
            ? rw(b, RAD_OP(b, "logits_gemm_ggml",
                     RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n_vocab", g.n_vocab),
                                RAD_INT("n_embd", E), RAD_STR("type", m.head_type),
                                RAD_STR("dtype", g.dtype), RAD_INT("fma", 1)),
                     RAD_WEIGHTS(m.w_head)),
                 {e.hidden}, {m.b_logits})
            : rw(b, RAD_OP(b, "logits_gemm_ggml",
                     RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n_vocab", g.n_vocab),
                                RAD_INT("n_embd", E), RAD_STR("type", m.head_type),
                                RAD_STR("dtype", g.dtype)),
                     RAD_WEIGHTS(m.w_head)),
                 {e.hidden}, {m.b_logits});
    else
        e.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                             RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n_vocab", g.n_vocab),
                                        RAD_INT("n_embd", E), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.w_head)),
                         {e.hidden}, {m.b_logits});
    if (!e.op_prev || !e.op_embed || !e.op_add || !e.op_select || !e.op_norm_sel ||
        !e.op_norm_all || !e.op_logits || (g.world > 1 && !e.op_embed_ar))
        return RAD_E_INVAL;
    RadDrafterDecl dd{};
    dd.name = "eagle";
    dd.kind = RAD_DRAFT_SERIAL;
    dd.depth = g.max_spec;
    dd.mask_token = -1;
    RAD_ARCH_TRY(rad_declare_drafter(b, &dd));
    e.on = true;
    rad_note(b, "mistral3: EAGLE draft head, %lld layers (%d..%d) with their own KV, fc as two "
                "halves, %d draft tokens a step%s", nl, l0, l0 + (int)nl - 1, g.max_spec,
             e.mrows.op ? "; picture rows in its embedding"
             : media    ? "; picture positions embedded as [IMG] (RADIANCE_MISTRAL3_EAGLE_MM=0)"
                        : "");
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    const char* q = meta->quant ? meta->quant : "";
    m.gguf = !std::strncmp(q, "gguf_ftype_", 11);
    if (*q && !m.gguf) {
        fprintf(stderr, "radiance: mistral3 serves bf16 containers and llama.cpp GGUF imports; "
                        "this one declares '%s'\n", q);
        return RAD_E_UNSUPPORTED;
    }
    if (meta->n_expert > 0) return RAD_E_UNSUPPORTED;
    if (!m.gguf) {
        if (false_value(rad_meta_gets(meta, "is_causal", nullptr)) ||
            false_value(rad_meta_gets(meta, "text_config.is_causal", nullptr))) {
            fprintf(stderr, "radiance: mistral3: this checkpoint is bidirectional "
                            "(is_causal false); nemotron35_embed serves it as `mistral3`\n");
            return RAD_E_UNSUPPORTED;
        }
        const char* act = rad_meta_gets(meta, "text_config.hidden_act",
                                        rad_meta_gets(meta, "hidden_act", "silu"));
        if (std::strcmp(act, "silu")) return RAD_E_UNSUPPORTED;
        const char* win = rad_meta_gets(meta, "text_config.sliding_window",
                                        rad_meta_gets(meta, "sliding_window", nullptr));
        if (win && std::strcmp(win, "null") && std::strcmp(win, "0")) {
            fprintf(stderr, "radiance: mistral3: sliding_window %s is not implemented\n", win);
            return RAD_E_UNSUPPORTED;
        }
    }
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));
    Geom& g = m.g;
    Names& nm = m.nm;
    g.w_bf16 = true;   /* every linear reads the bf16 activation: bf16 or llama.cpp's blocks */
    /* speed-041: each residual add folded into the norm after it, one add_rmsnorm launch for the
     * pair (byte-identical to add + rmsnorm). RADIANCE_MISTRAL3_FOLD=0 keeps the separate adds. */
    {
        const char* f = std::getenv("RADIANCE_MISTRAL3_FOLD");
        g.fuse_add_norm = !(f && (!std::strcmp(f, "0") || !std::strcmp(f, "off")));
    }
    /* speed2-041 (the owner, 12-06: "Yes, with a llama.cpp re-check"): the GGUF linears and the head
     * sum with fused multiply-adds in libr4d's multi-row decode form (Geom::ggml_fma), about 6 ms off
     * an EAGLE step at 4 verify rows. A 1-row decode and a 4-row verify keep the same bits as each
     * other; not the bits of the separate multiply and add. RADIANCE_MISTRAL3_FMA=0 turns it off. */
    {
        const char* fm = std::getenv("RADIANCE_MISTRAL3_FMA");
        g.ggml_fma = !(fm && (!std::strcmp(fm, "0") || !std::strcmp(fm, "off")));
    }
#if defined(_WIN32)
    /* speed-041: at four ranks the host mailbox's all-reduce and the folded norm after it as one
     * launch (libr4d ar_rmsnorm_bf16_4rank_host) at decode and verify heights, byte-identical to
     * the pair. RADIANCE_MISTRAL3_JUNCTION=0 keeps them apart. Windows only: the row runs on the
     * host mailbox, which is the only path there. */
    {
        const char* j = std::getenv("RADIANCE_MISTRAL3_JUNCTION");
        const bool jon = !(j && (!std::strcmp(j, "0") || !std::strcmp(j, "off")));
        /* The junction is a one-shot (three copies of each row out of every card); past a few
         * rows the standalone all-reduce's two-shot moves half the bytes over the slower links.
         * RADIANCE_MISTRAL3_JUNCTION_ROWS sets the bound (4: one sequence's verify at depth 3). */
        const char* jr = std::getenv("RADIANCE_MISTRAL3_JUNCTION_ROWS");
        int64_t rows = jr && *jr ? std::atoll(jr) : 4;
        if (rows > 64) rows = 64;
        if (jon && rows > 0 && g.fuse_add_norm && g.world == 4 && rad_op_declared(b, "ar_rmsnorm")) {
            const int64_t r = ar_wide_write_rows(g);
            g.ar4_norm_rows = r < rows ? r : rows;
        }
    }
#endif
    if (g.n_head_kv_all <= 0 || g.n_head_all % g.n_head_kv_all || g.head_dim % 2)
        return RAD_E_INVAL;
    const char* test = std::getenv("RADIANCE_MISTRAL3_ROPE_TEST");
    {
        const int rc = read_rope(g, meta, m.gguf, test ? test : "", &m.rope);
        if (rc < 0) {
            fprintf(stderr, "radiance: mistral3: the rotary configuration is not one this plugin "
                            "reads (%d)%s\n", rc,
                    test && *test ? "; RADIANCE_MISTRAL3_ROPE_TEST takes medium or "
                                    "medium_prefix on a config.json source" : "");
            return rc;
        }
    }

    /* The KV cache: every layer full attention. */
    RadKVGroupDecl fd{};
    fd.kind      = RAD_KV_FULL;
    fd.dtype     = rad_kv_cache_dtype(ctx, RAD_BF16);
    fd.n_head_kv = g.n_head_kv;
    fd.head_dim  = g.head_dim;
    m.kv = rad_decl_kv_group(b, nm.f("kv_attn"), &fd);
    if (!m.kv) return RAD_E_INVAL;
    g.kv_dtype = rad_dtype_name(fd.dtype);

    const int64_t Q = g.q_dim(), KV = g.kv_dim(), T = g.max_tok;
    m.b_x  = decl_b(b, nm.f("x"), g.act_dtype, {T, g.n_embd});
    m.a_h.x = decl_b(b, nm.f("h"), g.act_dtype, {T, g.n_embd});
    if (m.gguf) {
        /* Which attention layout: what the container holds, else (converting from the GGUF, where
         * neither declared name exists yet) the fused one unless mistral3.split_qv asks otherwise. A
         * container holds blk.0.attn_qv (fused, 619 weights for Medium) or blk.0.attn_q (707). */
        RadEncoding probe{};
        const bool has_qv = weight_enc(b, nm.f("blk.0.attn_qv.weight"), &probe);
        const bool has_q  = weight_enc(b, nm.f("blk.0.attn_q.weight"), &probe);
        const bool from_gguf = weight_enc(b, nm.f("blk.0.ffn_gate.weight"), &probe);
        if (has_qv)                  m.qv = true;
        else if (has_q && !from_gguf) m.qv = false;
        else                         m.qv = rad_meta_geti(meta, "mistral3.split_qv", 0) == 0;
        /* Per layer (layer_qv below): a layer is fused only where q and v share a block type,
         * which Q4_K_M's are in every layer and Q4_K_S's (q6_K over q5_K) in half; both buffers
         * are declared, the arena holding only what a step uses. */
        /* Converting: no container entry answers for either name (a checkpoint tensor answers
         * only through a name map, declared below per layer). */
        m.from_gguf = !has_qv && !has_q;
        (void)from_gguf;
        m.b_qkv = decl_b(b, nm.f("attn_qv"), g.act_dtype, {T, Q + KV});
        m.b_v = decl_b(b, nm.f("attn_v"), g.act_dtype, {T, KV});
        m.b_q = decl_b(b, nm.f("attn_q"), g.act_dtype, {T, Q});
        m.b_k = decl_b(b, nm.f("attn_k"), g.act_dtype, {T, KV});
    } else {
        m.b_qkv = decl_b(b, nm.f("attn_qkv"), g.act_dtype, {T, Q + 2 * KV});
        m.b_q   = decl_b(b, nm.f("attn_q"), g.act_dtype, {T, Q});
    }
    m.a_attn.x = decl_b(b, nm.f("attn_out"), g.act_dtype, {T, Q});
    m.b_gate_up = decl_b(b, nm.f("gate_up"), g.act_dtype, {T, 2 * g.n_ff});
    m.a_ffn.x = decl_b(b, nm.f("ffn"), g.act_dtype, {T, g.n_ff});
    m.b_hout = decl_b(b, nm.f("h_out"), g.act_dtype, {g.max_logit_rows, g.n_embd});
    m.b_logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    /* The vocabulary edges, row-sharded with the vocabulary; each read at what the container holds
     * (bf16, or a GGUF's blocks: Medium's Q4_K embedding and Q6_K head). */
    const char* hp = hf_prefix(meta);
    if (m.gguf) {
        RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("token_embd.weight")));
        RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("output_norm.weight")));
        RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("output.weight"),
                                  nm.ckpt("token_embd.weight")));
    } else {
        RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("%s.embed_tokens.weight", hp)));
        RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("%s.norm.weight", hp)));
        const char* head = std::strcmp(hp, "model") ? "language_model.lm_head.weight"
                                                    : "lm_head.weight";
        RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("%s", head),
                                  nm.ckpt("%s.embed_tokens.weight", hp)));
    }
    RadEncoding te{}, he{};
    m.tok_type  = weight_enc(b, nm.f("token_embd.weight"), &te) ? ggml_type_of(te) : nullptr;
    m.head_type = weight_enc(b, nm.f("output.weight"), &he) ? ggml_type_of(he) : nullptr;
    m.w_tok = decl_w(b, nm.f("token_embd.weight"),
                     m.tok_type ? ggml_codes_dtype(te) : (uint32_t)RAD_BF16, {g.n_vocab, g.n_embd},
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.w_head = decl_w(b, nm.f("output.weight"),
                      m.head_type ? ggml_codes_dtype(he)
                                  : weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                      {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    if (!m.w_tok || !m.w_out_norm || !m.w_head) return RAD_E_INVAL;
    if (m.tok_type)
        m.op_embed = rw(b, RAD_OP(b, "embed_lookup_ggml",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", g.n_embd),
                                         RAD_INT("n_vocab", g.n_vocab),
                                         RAD_STR("type", m.tok_type), RAD_STR("dtype", g.dtype),
                                         RAD_INT("vocab_offset", g.vocab_off)),
                              RAD_WEIGHTS(m.w_tok)),
                        {}, {m.b_x});
    else
        m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", g.n_embd),
                                         RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                         RAD_INT("vocab_offset", g.vocab_off)),
                              RAD_WEIGHTS(m.w_tok)),
                        {}, {m.b_x});
    /* A picture's rows overwrite the lookup before its reduction (MediaRows). */
    if (ctx->max_enc_patches > 0) RAD_ARCH_TRY(m.mrows.declare(b, T, g.n_embd, m.b_x));
    if (g.world > 1) m.op_embed_ar = decl_all_reduce_exact(b, g, m.b_x);

    Attn::Wire aw{};
    aw.x = m.b_x; aw.h = m.a_h; aw.qkv = m.b_qkv; aw.q = m.b_q; aw.k = m.b_k; aw.v = m.b_v;
    aw.attn = m.a_attn;
    MlpQ::Wire mw{};
    mw.x = m.b_x; mw.h = m.a_h; mw.gate_up = m.b_gate_up; mw.ffn = m.a_ffn;

    m.layers.resize((size_t)g.n_layer);
    for (int64_t l = 0; l < g.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        const long long n = (long long)l;
        lay.attn.mode = m.gguf ? "gptj" : "neox";
        lay.attn.fold = g.fuse_add_norm && l > 0;   /* layer 0's norm reads the embedding */
        lay.attn.ar_out = g.ar4_norm_rows > 0;       /* the MLP's norm takes the reduction */
        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv));
        MlpQ::Src ms{};
        if (m.gguf) {
            /* This layer's attention layout: what the container holds for it; converting from the
             * GGUF, [q | v] where q and v share a block type (and mistral3.split_qv is unset). */
            Attn::Wire awl = aw;
            bool fused = false;
            {
                RadEncoding eq{}, ev{};
                if (weight_enc(b, nm.f("blk.%lld.attn_qv.weight", n), &eq)) fused = true;
                else if (weight_enc(b, nm.f("blk.%lld.attn_q.weight", n), &eq) && !m.from_gguf) fused = false;
                else if (m.qv && m.from_gguf) {
                    /* A checkpoint tensor is searched through a name map: probe-only maps for q
                     * and v, then their encodings (the GGUF's block types) compared. */
                    const char* pq = nm.f("qvprobe.%lld.q", n);
                    const char* pv = nm.f("qvprobe.%lld.v", n);
                    fused = map_copy(b, pq, nm.ckpt("blk.%lld.attn_q.weight", n)) == RAD_OK &&
                            map_copy(b, pv, nm.ckpt("blk.%lld.attn_v.weight", n)) == RAD_OK &&
                            weight_enc(b, pq, &eq) && weight_enc(b, pv, &ev) && rad_enc_equal(&eq, &ev);
                }
            }
            awl.qkv = fused ? m.b_qkv : 0;
            m.n_qv += fused ? 1 : 0;
            RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, m.kv, awl,
                                          nm.ckpt("blk.%lld.attn_norm.weight", n),
                                          nm.ckpt("blk.%lld.attn_q.weight", n),
                                          nm.ckpt("blk.%lld.attn_k.weight", n),
                                          nm.ckpt("blk.%lld.attn_v.weight", n),
                                          nm.ckpt("blk.%lld.attn_output.weight", n), m.rope));
            ms.norm = nm.ckpt("blk.%lld.ffn_norm.weight", n);
            ms.gate = nm.ckpt("blk.%lld.ffn_gate.weight", n);
            ms.up   = nm.ckpt("blk.%lld.ffn_up.weight", n);
            ms.down = nm.ckpt("blk.%lld.ffn_down.weight", n);
        } else {
            RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, m.kv, aw,
                                          nm.ckpt("%s.layers.%lld.input_layernorm.weight", hp, n),
                                          nm.ckpt("%s.layers.%lld.self_attn.q_proj.weight", hp, n),
                                          nm.ckpt("%s.layers.%lld.self_attn.k_proj.weight", hp, n),
                                          nm.ckpt("%s.layers.%lld.self_attn.v_proj.weight", hp, n),
                                          nm.ckpt("%s.layers.%lld.self_attn.o_proj.weight", hp, n),
                                          m.rope));
            ms.norm = nm.ckpt("%s.layers.%lld.post_attention_layernorm.weight", hp, n);
            ms.gate = nm.ckpt("%s.layers.%lld.mlp.gate_proj.weight", hp, n);
            ms.up   = nm.ckpt("%s.layers.%lld.mlp.up_proj.weight", hp, n);
            ms.down = nm.ckpt("%s.layers.%lld.mlp.down_proj.weight", hp, n);
        }
        /* Folded, the MLP's norm adds the attention's delta, and only the last layer's MLP adds its
         * own (the final norm reads the stream). */
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, (int)l, mw, ms, g.fuse_add_norm,
                                     !g.fuse_add_norm || l + 1 == g.n_layer,
                                     g.ar4_norm_rows > 0 ? kArAny : kArNone,
                                     g.ar4_norm_rows > 0 && l + 1 < g.n_layer));
    }

    /* speed-041: at decode heights, each all-reduce sits beside a read of the next weight streamed
     * into the on-die cache (prefetch_beside): gate_up's first bytes beside the attention's, the next
     * layer's first projection's (after the last layer, the head's) beside the MLP's. The memory is
     * idle for the reduction's host round trips otherwise. RADIANCE_MISTRAL3_PREFETCH_MIB sets the
     * bytes; OFF by default: on the test machine at 20 MiB it cost 9.4 ms a step (57.65 against 48.27 ms), the
     * reduction being too short (about 16 us) to hide the read, which then competes with the GEMV's
     * own. --weight-prefetch off declares none. */
    {
        const char* pv = std::getenv("RADIANCE_MISTRAL3_PREFETCH_MIB");
        const int64_t pf_mib = pv && *pv ? std::atoll(pv) : 0;
        if (g.world > 1 && pf_mib > 0 && !ctx->weight_prefetch_off && rad_op_declared(b, "prefetch")) {
            const int64_t bytes = pf_mib << 20;
            for (size_t l = 0; l < m.layers.size(); ++l) {
                Layer& lay = m.layers[l];
                lay.attn.pf_w  = lay.mlp.gate_up.w;
                lay.attn.op_pf = decl_prefetch(b, lay.attn.pf_w, bytes);
                if (l + 1 < m.layers.size()) {
                    const Attn& nx = m.layers[l + 1].attn;
                    lay.mlp.pf_w = nx.split ? nx.q.w : nx.qkv.w;
                } else {
                    lay.mlp.pf_w = m.w_head;
                }
                lay.mlp.op_pf = decl_prefetch(b, lay.mlp.pf_w, bytes);
            }
            rad_note(b, "mistral3: %lld MiB of the next weight read beside each all-reduce", (long long)pf_mib);
        }
    }

    /* Speculating with an EAGLE head (a drafter container's draft.method): the output norm's rows
     * persist to the draft pass that follows the step. */
    const bool eagle = ctx->max_spec > 0 && eagle_meta(meta);
    m.b_final = m.a_h.x;
    if (eagle) {
        if (!m.gguf) {
            fprintf(stderr, "radiance: mistral3: the EAGLE head is served beside a GGUF import\n");
            return RAD_E_UNSUPPORTED;
        }
        m.eagle.final_hidden = decl_b(b, nm.f("eagle_final"), g.act_dtype, {T, g.n_embd},
                                      RAD_BUF_PERSIST);
        if (!m.eagle.final_hidden) return RAD_E_INVAL;
        m.b_final = m.eagle.final_hidden;
    }
    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.w_out_norm)),
                         {m.b_x}, {m.b_final});
    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                    RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     {m.b_final}, {m.b_hout});
    if (m.head_type)
        m.op_logits = g.ggml_fma
            ? rw(b, RAD_OP(b, "logits_gemm_ggml",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                RAD_STR("type", m.head_type), RAD_STR("dtype", g.dtype),
                                RAD_INT("fma", 1)),
                     RAD_WEIGHTS(m.w_head)),
                 {m.b_hout}, {m.b_logits})
            : rw(b, RAD_OP(b, "logits_gemm_ggml",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                RAD_STR("type", m.head_type), RAD_STR("dtype", g.dtype)),
                     RAD_WEIGHTS(m.w_head)),
                 {m.b_hout}, {m.b_logits});
    else
        m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                        RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.w_head)),
                         {m.b_hout}, {m.b_logits});
    /* Brilliance (slot2-042): the head takes picture rows when the tower below is declared. */
    if (eagle)
        RAD_ARCH_TRY(declare_eagle(b, m, meta, ctx->scope,
                                   ctx->max_enc_patches > 0 &&
                                       !std::strcmp(rad_meta_gets(meta, "vision_config.model_type", ""),
                                                    "pixtral")));

    /* The vision tower last: its blocks are movement units after every language layer. It is
     * declared only for a pixtral vision_config (a GGUF container gets one from its sidecar). */
    if (ctx->max_enc_patches > 0 &&
        !std::strcmp(rad_meta_gets(meta, "vision_config.model_type", ""), "pixtral")) {
        const int rc = m.vis.declare(b, meta, ctx, nm, m.vsrc, g.n_embd, (int)g.n_layer);
        if (rc < 0) {
            fprintf(stderr, "radiance: mistral3: the Pixtral tower was refused (%s); its "
                            "vision_config, projector or weights are not ones this plugin serves\n",
                    rad_strerror(rc));
            return rc;
        }
    }
    rad_note(b, "mistral3 rank %d/%d (%s): %lld layers, n_head=%lld n_head_kv=%lld head_dim=%lld "
                "n_ff=%lld vocab=[%lld,%lld); %s rotary, theta %g, YaRN factor %g range [%g, %g] "
                "magnitude %.7f; Llama 4 temperature beta %g over %lld",
             g.rank, g.world, m.gguf ? "llama.cpp GGUF blocks" : "bf16", (long long)g.n_layer,
             (long long)g.n_head, (long long)g.n_head_kv, (long long)g.head_dim,
             (long long)g.n_ff, (long long)g.vocab_off, (long long)(g.vocab_off + g.n_vocab),
             m.gguf ? "adjacent-pair (GPT-J)" : "rotate-half (NeoX)", (double)g.theta,
             (double)g.yarn.factor, (double)g.yarn.low, (double)g.yarn.high,
             (double)g.yarn.magnitude, m.rope.beta4, (long long)m.rope.orig4);
    if (m.tok_type || m.head_type)
        rad_note(b, "mistral3: the embedding is %s and the head %s", m.tok_type ? m.tok_type : "bf16",
                 m.head_type ? m.head_type : "bf16");
    if (g.fuse_add_norm)
        rad_note(b, "mistral3: residual adds folded into add_rmsnorm%s",
                 g.ar4_norm_rows > 0 ? "; the all-reduce and the norm after it one launch to "
                                       "the junction's row bound" : "");
    if (m.gguf)
        rad_note(b, "mistral3: attention projections: %d of %lld layers [q | v] fused and k (two "
                    "launches), the rest q, k and v apart (q and v of different block types, or a "
                    "container converted before the fusion)", m.n_qv, (long long)g.n_layer);
    if (m.vis.on)
        rad_note(b, "mistral3: Pixtral tower on: %lld layers at width %lld (%lld heads of %lld), "
                    "%lld patches a pass, rows of %lld", (long long)m.vis.depth,
                 (long long)m.vis.width, (long long)m.vis.heads, (long long)m.vis.hd,
                 (long long)m.vis.P, (long long)m.vis.embd);
    if (*m.rope.test)
        rad_note(b, "mistral3: RADIANCE_MISTRAL3_ROPE_TEST=%s replaces the checkpoint's rotary "
                    "with Mistral Medium 3.5's (validation only; outputs are not the model's)",
                 m.rope.test);
    return RAD_OK;
}

/* A draft pass of the EAGLE head (struct Eagle). The token ids are already shifted by the batch
 * builder (row i embeds the token at i + 1). */
static void eagle_pass(RadCtx* c, Model& m, const RadBatch* batch) {
    const Eagle& e = m.eagle;
    if (!e.on || batch->draft_pass == 1) {
        rad_step_fail(c, e.on ? "mistral3: EAGLE has no draft round 1 pass (the history pass carries it)"
                              : "mistral3 declares no drafter");
        return;
    }
    const int64_t T = batch->n_tok;
    const bool hist = batch->draft_pass < 0;
    if (hist && batch->n_out > 0)
        RAD_ISSUE_N(c, e.op_prev, batch->n_out, RAD_B(e.final_hidden),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(e.hidden, batch->n_out));
    RAD_ISSUE(c, e.op_embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(e.emb, T));
    e.mrows.step(c, batch, e.emb, T);   /* Brilliance (slot2-042): nothing without picture rows */
    if (e.op_embed_ar && !ar_wire_is_exact(m.g, T))
        RAD_ISSUE_N(c, e.op_embed_ar, T * m.g.n_embd, brows(e.emb, T), RAD_NONE);
    if (e.fc_shard) {
        e.fc_e.step(c, e.a_emb, e.pe, T);
        e.fc_h.step(c, e.a_hid, e.ph, T);
        RAD_ISSUE(c, e.op_add, brows(e.pe, T), brows(e.ph, T), brows(e.pe, T));
        RAD_ISSUE_N(c, e.op_gath, T * m.g.n_embd, brows(e.pe, T), brows(m.b_x, T));
    } else {
        e.fc_e.step(c, e.a_emb, m.b_x, T);
        e.fc_h.step(c, e.a_hid, e.tmp, T);
        RAD_ISSUE(c, e.op_add, brows(m.b_x, T), brows(e.tmp, T), brows(m.b_x, T));
    }
    for (const Layer& l : e.layers) {
        l.attn.step(c, batch);
        l.mlp.step(c, batch);
    }
    if (hist) {
        const int64_t L = batch->n_draft_out;
        if (L <= 0) return;   /* the history alone: the head's KV is filled */
        RAD_ISSUE_N(c, e.op_select, L, brows(m.b_x, T), praw(batch->draft_out_ids, RAD_I32, L),
                    brows(e.sel, L));
        RAD_ISSUE_N(c, e.op_norm_sel, L, brows(e.sel, L), RAD_W(e.w_norm), brows(e.hidden, L));
        RAD_ISSUE_N(c, e.op_logits, L, brows(e.hidden, L), RAD_W(m.w_head), brows(m.b_logits, L));
    } else {
        RAD_ISSUE(c, e.op_norm_all, brows(m.b_x, T), RAD_W(e.w_norm), brows(e.hidden, T));
        RAD_ISSUE_N(c, e.op_logits, T, brows(e.hidden, T), RAD_W(m.w_head), brows(m.b_logits, T));
    }
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];
    const int64_t T = batch->n_tok;
    if (batch->draft_pass != 0) {
        eagle_pass(c, m, batch);
        return;
    }
    /* An encoder pass: one batch of pictures through the tower, no text tokens and no KV. */
    if (batch->enc_n_patch > 0) {
        if (!m.vis.on) {
            rad_step_fail(c, "mistral3: an encoder pass and no Pixtral tower is declared (the "
                             "container carries no pixtral vision_config, or declare ran at "
                             "max_enc_patches 0)");
            return;
        }
        m.vis.step(c, batch);
        return;
    }
    if (batch->n_mm_rows > 0 && !m.mrows.op) {
        rad_step_fail(c, "mistral3: picture rows and no encoder pass declared");
        return;
    }
    RAD_ISSUE(c, m.op_embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.b_x, T));
    m.mrows.step(c, batch, m.b_x, T);
    if (m.op_embed_ar && !ar_wire_is_exact(m.g, T))
        RAD_ISSUE_N(c, m.op_embed_ar, T * m.g.n_embd, brows(m.b_x, T), RAD_NONE);
    for (const Layer& l : m.layers) {
        l.attn.step(c, batch);
        l.mlp.step(c, batch);
    }
    RAD_ISSUE(c, m.op_final_norm, brows(m.b_x, T), RAD_W(m.w_out_norm), brows(m.b_final, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out, brows(m.b_final, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.b_hout, batch->n_out));
        RAD_ISSUE_N(c, m.op_logits, batch->n_out, brows(m.b_hout, batch->n_out), RAD_W(m.w_head),
                    brows(m.b_logits, batch->n_out));
    }
}

/* Mistral's reply format (mistral3_chat.h): [THINK] reasoning and [TOOL_CALLS]name[ARGS]{json}. */
static const RadChatFormat* chat_format(const RadModelMeta*) { return chat_format_v13(); }

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    /* --num-speculative-tokens auto: the EAGLE head's operating point when a drafter container
     * (draft-model:) brings one, else no drafting. */
    out->draft_depth = eagle_meta(meta) ? Eagle::kDepth : 0;
    /* Pixtral's 2x2 merger: an encoder pass is whole groups of four patches. */
    if (!std::strcmp(rad_meta_gets(meta, "vision_config.model_type", ""), "pixtral")) {
        if (rad_meta_geti(meta, "spatial_merge_size", 0) != 2) return RAD_E_UNSUPPORTED;
        out->enc_merge = 4;
    }
    return RAD_OK;
}

}  // namespace mistral3

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PROBE(mistral3)
RAD_ARCH_CHAT_FORMAT(mistral3)
RAD_ARCH_PLUGIN_CLAIMS(mistral3, "0.1.0",
                       "Mistral 3 causal decoders: Ministral 3 (bf16, converted with --arch "
                       "ministral3) and Mistral Medium 3.5 from llama.cpp's Q4_K_M or Q4_K_S GGUF, with "
                       "Pixtral pictures",
                       { "ministral3", "", 0, 0 },
                       { "mistral3", "gguf_ftype_15", RAD_ARCH_CLAIM_NO_IMPORTS, 0 },
                       { "mistral3", "gguf_ftype_14", RAD_ARCH_CLAIM_NO_IMPORTS, 0 })
#endif
