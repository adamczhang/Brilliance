"""Generate the experimental architecture from the local KTQ source, without modifying it."""
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text('utf8')
def replace(a,b):
    global s
    if s.count(a)!=1: raise ValueError('review KTQ source change at '+a)
    s=s.replace(a,b)
replace('struct Model {','struct Model {\n    rad_op sand = 0, prepare = 0;')
replace('    const bool can_ar_write =', '''    const char* mode = std::getenv("BRL_SAND_MODE");
    if (!mode) mode = "on";
    if ((std::strcmp(mode,"on") && std::strcmp(mode,"off")) ||
        ctx->max_seqs < 1 || ctx->max_seqs > 8 || g.n_embd != 3072 || s.wr.streams != 3 ||
        ctx->max_ctx > 32768 || ctx->tp_wire_lossy || g.max_tok > 512 || world != 2 || m.layers.size() != 40) {
        fprintf(stderr, "nemosand: expected H385 TP2, 1-8 sequences, <=512 tokens/step, BRL_SAND_MODE=on or off\\n");
        return RAD_E_UNSUPPORTED;
    }
    const bool active = !std::strcmp(mode,"on");
    const bool can_ar_write =''')
replace('        const bool try_read2 =', '''        if (active && k == 1) {
            m.prepare = RAD_OP(b, "sand_prepare", RAD_PARAMS(RAD_RANGE("M",1,g.max_tok)), RAD_NOWEIGHTS);
            if (!m.prepare) return RAD_E_INVAL;
            m.sand = rw(b, RAD_OP(b, "sand_inject", RAD_PARAMS(RAD_RANGE("M",1,g.max_tok)),
                                   RAD_NOWEIGHTS), {m.S}, {m.S});
            if (!m.sand) return RAD_E_INVAL;
        }
        const bool try_read2 =''')
replace('        RAD_ARCH_TRY(lay.mix_write.declare(','''        if (active && k == 0 && !bl.ffn) mix_nr_p = nullptr;
        RAD_ARCH_TRY(lay.mix_write.declare(''')
replace('        RAD_ARCH_TRY(lay.ffn_write.declare(','''        if (active && k == 0) ffn_nr_p = nullptr;
        RAD_ARCH_TRY(lay.ffn_write.declare(''')
replace('    RAD_ISSUE_N(c, m.embed, T,', '''    if (m.prepare) {
        if (batch->n_seq < 1 || batch->n_seq > 8 || batch->spec_parent) {
            rad_step_fail(c, "nemosand: 1-8 linear sequences required");
            return;
        }
        RAD_ISSUE_N(c, m.prepare, T, praw(batch->token_ids, RAD_I32, T),
                    praw(batch->positions, RAD_I32, T),
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq+1),
                    praw(batch->seq_ids, RAD_I32, batch->n_seq));
    }
    RAD_ISSUE_N(c, m.embed, T,''')
replace('        /* Both reads of a shortcut block', '''        if (m.sand && &l == &m.layers[1]) {
            if (l.mix_read_fused_rows) {
                rad_step_fail(c, "nemosand: expected unfused input");
                return;
            }
            RAD_ISSUE_N(c, m.sand, T, brows(m.S, T));
        }
        /* Both reads of a shortcut block''')
replace('    "nemochonk_ktq",','    "nemosand",')
replace('    { "mistrallarge5", "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0 },\n    { "mistrallarge5", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0 })',
        '    { "nemosand", "ktq", RAD_ARCH_CLAIM_NO_IMPORTS, 0 })')
replace('out->chain_pays = RAD_CHAIN_ALWAYS;', 'out->chain_pays = RAD_CHAIN_NONE;')
replace('    if (rad_meta_geti(meta, "mtp.n_layers", 0) == 1)\n        out->draft_depth = rad_meta_geti(meta, "mtp.depth", 3);','    out->draft_depth = 0;')
Path(sys.argv[2]).write_bytes(s.encode())
