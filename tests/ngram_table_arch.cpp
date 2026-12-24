/* ngram_table_arch.cpp -- a Qwen3.5 with an n-gram table, for ppc_parity_test alone.
 *
 * Brilliance. The architectures that have such a table (a weight only `embed_lookup_q` reads, which
 * --ngram-placement keeps in RAM or on disk) are too large to make tiny. This plugin is the shipped
 * Qwen3.5 graph with one more input: a table read in place, by token id, whose rows are added to the
 * hidden state before a second head pass. The table is the checkpoint's own embedding, held whole by
 * every rank, so any Qwen3.5 checkpoint converted with `--arch ngramqwen` serves here, and a wrong or
 * missing byte of the table changes the reply. */
#define RAD_ARCH_NO_EXPORTS 1
#define QWEN35_BF16 1
#define QWEN35_NS ngram_qwen
#include "../arch/qwen35_fp8/qwen35_fp8.cpp"
#undef RAD_ARCH_NO_EXPORTS

namespace ngram_table_arch {

using namespace rad::arch;

struct Extra {
    rad_weight table = 0;
    rad_buf    e = 0, e_out = 0, h = 0;
    rad_op     lookup = 0, gather = 0, add = 0, logits = 0;
};
static Extra g_extra[MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    RAD_ARCH_TRY(ngram_qwen::declare(b, meta, ctx));
    const ngram_qwen::Model& m = ngram_qwen::g_model[rad_build_slot(ctx)];
    const Geom& g = m.g;
    Extra& x = g_extra[rad_build_slot(ctx)];
    x = Extra{};
    const int64_t rows = g.n_vocab_all;
    RAD_ARCH_TRY(map_copy(b, "ngram.weight", "model.language_model.embed_tokens.weight"));
    x.table = decl_w(b, "ngram.weight", RAD_BF16, {rows, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_NONE,
                     grp_model());
    x.e     = decl_b(b, "ngram_e", g.act_dtype, {g.max_tok, g.n_embd});
    x.e_out = decl_b(b, "ngram_e_out", g.act_dtype, {g.max_logit_rows, g.n_embd});
    x.h     = decl_b(b, "ngram_h", g.act_dtype, {g.max_logit_rows, g.n_embd});
    x.lookup = rw(b, RAD_OP(b, "embed_lookup_q",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                 RAD_INT("n_vocab", rows), RAD_STR("dtype", g.dtype)),
                      RAD_WEIGHTS(x.table)),
                  {}, {x.e});
    x.gather = rw(b, RAD_OP(b, "gather_rows",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                 RAD_STR("dtype", g.dtype)),
                      RAD_NOWEIGHTS),
                  {x.e}, {x.e_out});
    x.add = rw(b, RAD_OP(b, "add",
                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                              RAD_STR("dtype", g.dtype)),
                   RAD_NOWEIGHTS),
               {m.b_hout, x.e_out}, {x.h});
    x.logits = rw(b, RAD_OP(b, "logits_gemm",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                                 RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                      RAD_WEIGHTS(m.w_lm_head)),
                  {x.h}, {m.b_logits});
    return x.table && x.lookup && x.gather && x.add && x.logits ? RAD_OK : RAD_E_INVAL;
}

static void step(RadCtx* c, const RadBatch* batch) {
    ngram_qwen::step(c, batch);
    if (batch->draft_pass != 0 || batch->n_out <= 0) return;
    const ngram_qwen::Model& m = ngram_qwen::g_model[rad_slot(c)];
    const Extra& x = g_extra[rad_slot(c)];
    const int64_t T = batch->n_tok, R = batch->n_out;
    RAD_ISSUE_N(c, x.lookup, T, praw(batch->token_ids, RAD_I32, T), RAD_W(x.table), RAD_NONE,
                brows(x.e, T));
    RAD_ISSUE_N(c, x.gather, R, brows(x.e, T), praw(batch->out_ids, RAD_I32, R), brows(x.e_out, R));
    RAD_ISSUE_N(c, x.add, R, brows(m.b_hout, R), brows(x.e_out, R), brows(x.h, R));
    RAD_ISSUE_N(c, x.logits, R, brows(x.h, R), RAD_W(m.w_lm_head), brows(m.b_logits, R));
}

}  /* namespace ngram_table_arch */

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN_CLAIMS(ngram_table_arch, "1.0.0",
                       "a test's Qwen3.5 with an n-gram table (ppc_parity_test); never installed",
                       { "ngramqwen", "", 0, 0 })
