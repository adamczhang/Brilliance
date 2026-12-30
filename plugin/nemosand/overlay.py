"""Generate the experimental architecture from the local KTQ source, without modifying it."""
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text('utf8')
def replace(a,b):
    global s
    if s.count(a)!=1: raise ValueError('review KTQ source change at '+a)
    s=s.replace(a,b)
replace('struct Model {','struct Model {\n    rad_op sand = 0, prepare = 0, window = 0;\n    rad_kvgroup recent = 0;\n    rad_buf past = 0;\n    int recent_layer = 0;')
replace('    const bool can_ar_write =', '''    const char* mode = std::getenv("BRL_SAND_MODE");
    if (!mode) mode = "on";
    /* Each limit that is not met prints its own line, in the profile's words. */
    bool refused = false;
    if (std::strcmp(mode,"on") && std::strcmp(mode,"off")) {
        fprintf(stderr, "nemosand: BRL_SAND_MODE must be on or off (got '%s')\\n", mode);
        refused = true;
    }
    if (ctx->max_seqs < 1 || ctx->max_seqs > 8) {
        fprintf(stderr, "nemosand: max-num-seqs must be 1 to 8 (got %lld)\\n", (long long)ctx->max_seqs);
        refused = true;
    }
    if (g.n_embd != 3072 || s.wr.streams != 3 || m.layers.size() != 40) {
        fprintf(stderr, "nemosand: not the H385 backbone (width %lld, %lld layers, %lld residual streams)\\n",
                (long long)g.n_embd, (long long)m.layers.size(), (long long)s.wr.streams);
        refused = true;
    }
    if (ctx->tp_wire_lossy) {
        fprintf(stderr, "nemosand: tp-wire must be exact\\n");
        refused = true;
    }
    if (g.max_tok > 512) {
        fprintf(stderr, "nemosand: max-num-batched-tokens must be at most 512 (got %lld)\\n", (long long)g.max_tok);
        refused = true;
    }
    if (world != 2 && world != 4) {
        fprintf(stderr, "nemosand: tp must be 2 or 4, all cards in one process (got %lld)\\n", (long long)world);
        refused = true;
    }
    if (refused) return RAD_E_UNSUPPORTED;
    const bool active = !std::strcmp(mode,"on");
    if (active) {
        /* The seven tokens before a step, per sequence. As a KV group they follow slot reuse,
         * prefix checkpoints and rejected drafts with the rest of the sequence's state. */
        RadKVGroupDecl d{};
        d.kind = RAD_KV_CONV;
        d.dtype = RAD_I32;
        d.conv_width = 8;
        d.n_head_kv = d.head_dim = 1;
        m.recent = rad_decl_kv_group(b, nm.f("kv_sand_tokens"), &d);
        m.recent_layer = m.layers[0].bl.mix;
        m.past = decl_b(b, nm.f("sand_past"), RAD_I32, { ctx->max_seqs, 7 }, RAD_BUF_PERSIST);
        if (!m.recent || !m.past) return RAD_E_INVAL;
        RAD_ARCH_TRY(rad_kv_group_head_span(b, m.recent, 0, 1));
        RAD_ARCH_TRY(rad_bind_layer_kv(b, m.recent_layer, m.recent));
    }
    const bool can_ar_write =''')
replace('        const bool try_read2 =', '''        if (active && k == 1) {
            m.window = rw(b, RAD_OP(b, "sand_window", RAD_PARAMS(RAD_RANGE("M",1,ctx->max_seqs)),
                                    RAD_NOWEIGHTS), {}, {m.past});
            m.prepare = rw(b, RAD_OP(b, "sand_prepare", RAD_PARAMS(RAD_RANGE("M",1,g.max_tok)),
                                     RAD_NOWEIGHTS), {m.past}, {});
            if (!m.window || !m.prepare) return RAD_E_INVAL;
            m.sand = rw(b, RAD_OP(b, "sand_inject", RAD_PARAMS(RAD_RANGE("M",1,g.max_tok)),
                                   RAD_NOWEIGHTS), {m.S}, {m.S});
            if (!m.sand) return RAD_E_INVAL;
        }
        const bool try_read2 =''')
replace('        RAD_ARCH_TRY(lay.mix_write.declare(','''        if (active && k == 0 && !bl.ffn) mix_nr_p = nullptr;
        RAD_ARCH_TRY(lay.mix_write.declare(''')
replace('        RAD_ARCH_TRY(lay.ffn_write.declare(','''        if (active && k == 0) ffn_nr_p = nullptr;
        RAD_ARCH_TRY(lay.ffn_write.declare(''')
# The prepare/window pair runs before the step's embed issue, after the early
# returns (enc, draft_pass, inject.ok). NemoSand's residual injection is absent
# from the TBO path, so TBO is disabled only when NemoSand is active.
replace('    if (can_run_tbo(m, batch)) {', '''    if (m.prepare) {
        if (batch->n_seq < 1 || batch->n_seq > 8 || batch->spec_parent) {
            rad_step_fail(c, "nemosand: 1-8 linear sequences required");
            return;
        }
        const RadKVGroupBatch* recent = kv_batch(batch, m.recent);
        if (!recent || !recent->state_index) {
            rad_step_fail(c, "nemosand: the token window's state slots are missing");
            return;
        }
        /* The same two halves as the GDP convolution: verify rows, then prefill rows. */
        const int64_t pitch = recent->state_index_pitch > 0 ? recent->state_index_pitch : 1;
        int64_t D = 0, DT = 0;
        batch_split(batch, &D, &DT);
        for (int verify = 1; verify >= 0; --verify) {
            const int64_t at = verify ? 0 : D, seqs = verify ? D : batch->n_seq - D;
            if (!seqs) continue;
            RAD_ISSUE_N(c, m.window, seqs, praw(batch->token_ids, RAD_I32, verify ? DT : T),
                        praw(batch->cu_seqlens + at, RAD_I32, seqs + 1),
                        kv_cache(m.recent, m.recent_layer),
                        praw2(recent->state_index + at * pitch, RAD_I32, seqs, pitch),
                        brow_slice(m.past, at, seqs, 7),
                        verify && batch->num_accepted ? praw(batch->num_accepted, RAD_I32, seqs)
                                                      : RAD_NONE);
        }
        RAD_ISSUE_N(c, m.prepare, T, praw(batch->token_ids, RAD_I32, T),
                    praw(batch->positions, RAD_I32, T),
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq+1),
                    brows(m.past, batch->n_seq));
    }
    if (!m.prepare && can_run_tbo(m, batch)) {''')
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
# Keep the shipped text-only contract when generating from KTQ's Pixtral-capable source.
replace('    RAD_ARCH_TRY(m.vision.declare(b, meta, ctx, nm, g.n_embd, (int)s.n_sub + kMtpLayers));',
        '    m.vision.on = false;')
replace('''    if (PixtralNative::present(meta)) {
        if (rad_meta_geti(meta, "vision_encoder.spatial_merge_size", 0) != 2)
            return RAD_E_UNSUPPORTED;
        out->enc_merge = 4;
    }''', '')
replace('''    if (batch->enc) {
        if (!m.vision.on) {
            rad_step_fail(c, "mistrallarge5: an encoder pass, and no vision tower is declared");
            return;
        }
        if (m.g.rank == 0) m.vision.step(c, batch);''', '''    if (batch->enc || batch->n_mm_rows) {
        rad_step_fail(c, "nemochonk_ktq: this plugin serves text only");''')
replace('3-stream wide residual, Pixtral vision"', '3-stream wide residual"')
replace('; Pixtral %s"', ' (text only)"')
replace('mtp_tag, m.vision.on ? "on" : "off");', 'mtp_tag);')
# NemoSand answers the probe as it ships: no draft depth of its own, no KV streaming and whole all-reduce
# slots. KTQ r0.7.7 began to claim the last two for NemoChonk; nobody has run NemoSand with them.
replace('''    out->kv_stream_ok = 1;
    out->ar_slots_bounded = 1;
    if (dflash2_named(meta)) {
        Shape s{};
        int taps[Model::MAX_TAPS] = {};
        if (read_shape(meta, s) != RAD_OK ||
            dflash2_taps_valid(meta, (int64_t)s.blocks.size(), taps, Model::MAX_TAPS, nullptr)) {
            out->draft_depth = (int)rad_meta_geti(meta, "draft.dflash_config.block_size", 16) - 1;
            out->draft_depth_fixed = 1;
        }
    } else if (rad_meta_geti(meta, "mtp.n_layers", 0) == 1) {
        const int64_t hk = rad_meta_geti(meta, "gdp.qk_head_dim", 128);
        const int64_t hv = rad_meta_geti(meta, "gdp.v_head_dim", 64);
        const int64_t hh = rad_meta_geti(meta, "gdp.num_householder", 3);
        const int64_t tmax = (hk > 0 && hv > 0 && hh > 0) ? rad_gdp_anchor_tmax(hk, hv, hh) : 8;
        out->draft_depth = (int)std::min<int64_t>(
            rad_meta_geti(meta, "mtp.depth", 3), std::max<int64_t>(1, tmax - 1));
        out->draft_depth_fixed = 0;
    }''', '    out->draft_depth = 0;')
Path(sys.argv[2]).write_bytes(s.encode())
