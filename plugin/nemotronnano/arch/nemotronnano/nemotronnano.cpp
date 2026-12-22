/* nemotronnano -- NVIDIA Nemotron-3-Nano / Nemotron-Labs-Cascade-3 30B-A3B:
 * `model_type: nemotron_h`, `architectures: NemotronHForCausalLM`.
 *
 *   52 blocks in the order `hybrid_override_pattern` gives (23 Mamba-2, 23 routed MoE, 6 NoPE
 *   attention): a pre-norm RMSNorm, the mixer, then the residual add.
 *   Mamba-2: 64 heads of 64 in 8 groups, a 128-wide state, a 4-tap causal convolution with bias
 *   and SiLU over x|B|C, dt = softplus(dt + dt_bias), a D skip, and RMSNormGated over groups of
 *   512 of y * silu(z).
 *   attention: 32 query heads and 2 KV heads of 128, no position encoding (NoPE), no bias.
 *   MoE: a direct routed feed-forward over the hidden state (no latent projections), 128 ungated
 *   experts of 1856 columns (zero-padded to 1920 at conversion so every width is whole 128-column
 *   scale blocks), relu(x)^2, top-6, sigmoid router with a correction bias, normalised weights
 *   scaled by 2.5, plus one shared expert of 3712 columns, also relu(x)^2.
 *
 * This is the non-latent sibling of `arch/nemotronh` (Nemotron-3.5-Bolt's Puzzle latent MoE).
 * It reuses the existing Mamba-2, AttnQ and MoeQ blocks and kernels; only the block wiring and
 * the geometry are new. */
#include <arch/rad_block_attn_q.h>
#include <arch/rad_block_moe_q.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

namespace nemotronnano {
using namespace rad::arch;

enum Kind { kMamba, kMoe, kAttn };

struct Shape {
    int64_t n_embd = 0, n_layer = 0, heads = 0, head_dim = 0, state = 0, groups = 0, conv = 0,
            ff_pad = 0, ff_shared = 0;
    double route_scale = 1;
    std::vector<Kind> kind;
    std::vector<int64_t> experts, ff, top_k;   /* per layer; 0 off the routed layers */
};

static int64_t cfg(const RadModelMeta* m, const char* key, int64_t fallback) {
    return rad_meta_geti(m, key, fallback);
}

/* One all-reduce of [rows, n_embd] in place, or 0 at one rank. */
static rad_op reduce(RadBuilder* b, const Geom& g, rad_buf x, bool exact = false) {
    if (g.world <= 1) return 0;
    return rw(b, RAD_OP(b, "all_reduce",
                     RAD_PARAMS(RAD_INT("world_size", g.world),
                                RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                RAD_STR("dtype", g.dtype),
                                RAD_INT("exact", exact ? 1 : g.wire_exact),
                                RAD_INT("min_bytes", g.wire_min_bytes)),
                     RAD_NOWEIGHTS),
              { x }, { x });
}

struct Mamba {
    struct Wire {
        ActQ input{};       /* [T, n_embd]  the normed hidden state */
        rad_buf z = 0;        /* [T, W] */
        rad_buf xbc = 0;      /* [T, W + 2 GN]  the convolution's input */
        rad_buf conv = 0;     /* [T, W + 2 GN]  its output */
        rad_buf dt = 0;       /* [T, H] */
        rad_buf y = 0;        /* [T, W]  the scan's output */
        ActQ core_out{};    /* [T, W]  the gated norm's, the out-projection's input */
        rad_buf out = 0;      /* [T, n_embd] */
    };
    Geom g{};
    Wire w{};
    int layer = 0;
    /* This rank's heads, groups and widths. */
    int64_t H = 0, P = 0, N = 0, G = 0, W = 0, GN = 0, NG = 0;
    rad_kvgroup state = 0, history = 0;
    LinearQ in_z{}, in_xbc{}, in_dt{}, output{};
    QuantAct out_quant{};
    rad_weight taps = 0, bias = 0, alog = 0, dtb = 0, dskip = 0, gain = 0;
    rad_op op_conv = 0, op_prefill = 0, op_verify = 0, op_gate = 0, op_norm = 0, op_gain = 0,
           op_ar = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, const Shape& s, int l,
                const Wire& wire, const char* pre, rad_kvgroup st, rad_kvgroup cv) {
        g = geom;
        w = wire;
        layer = l;
        state = st;
        history = cv;
        H = s.heads / g.world;
        P = s.head_dim;
        N = s.state;
        G = s.groups / g.world;
        W = H * P;
        GN = G * N;
        NG = W / G;
        const int64_t Wa = s.heads * s.head_dim, GNa = s.groups * s.state;
        const auto grp = grp_layer(l);
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, st));
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, cv));
        /* in_proj as three row maps: z, x|B|C, dt. */
        const char* src = nm.ckpt("%s.in_proj.weight", pre);
        RAD_ARCH_TRY(map_rows(b, nm.f("blk.%d.ssm_in_z.weight", l), { { src, 0, Wa } }));
        RAD_ARCH_TRY(map_rows(b, nm.f("blk.%d.ssm_in_xbc.weight", l),
                              { { src, (int)Wa, Wa + 2 * GNa } }));
        RAD_ARCH_TRY(map_rows(b, nm.f("blk.%d.ssm_dt.weight", l),
                              { { src, (int)(2 * Wa + 2 * GNa), s.heads } }));
        in_z.mapped = in_xbc.mapped = in_dt.mapped = true;
        RAD_ARCH_TRY(in_z.declare(b, nm, g, nm.f("blk.%d.ssm_in_z", l), W, g.n_embd, RAD_SHARD_ROW,
                                  grp, { src }, w.input, w.z));
        RAD_ARCH_TRY(in_xbc.declare(b, nm, g, nm.f("blk.%d.ssm_in_xbc", l), W + 2 * GN, g.n_embd,
                                    RAD_SHARD_ROW, grp, { src }, w.input, w.xbc, 0,
                                    { W, GN, GN }));
        RAD_ARCH_TRY(in_dt.declare(b, nm, g, nm.f("blk.%d.ssm_dt", l), H, g.n_embd, RAD_SHARD_ROW,
                                   grp, { src }, w.input, w.dt));

        const char *tn = nm.f("blk.%d.ssm_conv1d.weight", l),
                   *bn = nm.f("blk.%d.ssm_conv1d.bias", l),
                   *an = nm.f("blk.%d.ssm_a_log", l), *dn = nm.f("blk.%d.ssm_dt.bias", l),
                   *sn = nm.f("blk.%d.ssm_d", l), *gn = nm.f("blk.%d.ssm_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, tn, nm.ckpt("%s.conv1d.weight", pre)));
        RAD_ARCH_TRY(map_copy(b, bn, nm.ckpt("%s.conv1d.bias", pre)));
        RAD_ARCH_TRY(map_copy(b, an, nm.ckpt("%s.A_log", pre)));
        RAD_ARCH_TRY(map_copy(b, dn, nm.ckpt("%s.dt_bias", pre)));
        RAD_ARCH_TRY(map_copy(b, sn, nm.ckpt("%s.D", pre)));
        RAD_ARCH_TRY(map_copy(b, gn, nm.ckpt("%s.norm.weight", pre)));
        taps = decl_w(b, tn, RAD_BF16, { W + 2 * GN, s.conv }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                      grp, 0, { W, GN, GN });
        bias = decl_w(b, bn, RAD_BF16, { W + 2 * GN }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp, 0,
                      { W, GN, GN });
        alog = decl_w(b, an, RAD_F32, { H }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
        dtb = decl_w(b, dn, RAD_F32, { H }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
        dskip = decl_w(b, sn, RAD_F32, { H }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
        gain = decl_w(b, gn, RAD_F32, { W }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
        if (!taps || !bias || !alog || !dtb || !dskip || !gain) return RAD_E_INVAL;

        op_conv = rw(b,
                     RAD_OP(b, "ple_conv_bias",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", W + 2 * GN),
                                       RAD_INT("width", s.conv), RAD_INT("dilation", 1),
                                       RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(taps, bias)),
                     { w.xbc }, { w.conv });
        for (int verify = 0; verify < 2; ++verify) {
            const rad_op op =
                rw(b,
                   RAD_OP(b, "ssd_update",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", H),
                                     RAD_INT("head_dim", P), RAD_INT("d_state", N),
                                     RAD_INT("groups", G),
                                     RAD_STR("mode", verify ? "verify" : "prefill"),
                                     RAD_STR("dtype", "bf16"),
                                     RAD_STR("state_form",
                                             g.max_spec > 0 ? "anchor" : "per_candidate")),
                          RAD_WEIGHTS(alog, dtb, dskip)),
                   { w.conv, w.dt }, { w.y });
            if (verify)
                op_verify = op;
            else
                op_prefill = op;
        }
        /* RMSNormGated: norm(y * silu(z)) * gain, normed over groups of NG = W / G. */
        op_gate = rw(b,
                     RAD_OP(b, "act_mul",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", W),
                                       RAD_STR("act", "silu"), RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                     { w.z, w.y }, { w.core_out.x });
        op_norm = rw(b,
                     RAD_OP(b, "rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * G), RAD_INT("n", NG),
                                       RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                     { w.core_out.x }, { w.core_out.x });
        op_gain = rw(b,
                     RAD_OP(b, "mul_weight",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", W),
                                       RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(gain)),
                     { w.core_out.x }, { w.core_out.x });
        if (!op_conv || !op_prefill || !op_verify || !op_gate || !op_norm || !op_gain)
            return RAD_E_INVAL;
        const char* on = nm.f("blk.%d.ssm_out", l);
        if (!output.mapped)
            RAD_ARCH_TRY(output.probe(b, nm, g, on, { nm.ckpt("%s.out_proj.weight", pre) }));
        if (!output.reads_x) RAD_ARCH_TRY(out_quant.declare(b, g, w.core_out, W));
        RAD_ARCH_TRY(output.declare(b, nm, g, on, g.n_embd, W, RAD_SHARD_COL, grp,
                                    { nm.ckpt("%s.out_proj.weight", pre) }, w.core_out, w.out));
        op_ar = reduce(b, g, w.out);
        return g.world > 1 && !op_ar ? RAD_E_INVAL : RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch) const {
        const auto *st = kv_batch(batch, state), *cv = kv_batch(batch, history);
        if (!st || !cv || !st->state_index || !cv->state_index) {
            rad_step_fail(c, "nemotronnano Mamba-2 requires recurrent and convolution state indices");
            return;
        }
        const int64_t T = batch->n_tok, S = batch->n_seq;
        const int64_t pitch = st->state_index_pitch > 0 ? st->state_index_pitch : 1;
        in_z.step(c, w.input, w.z, T);
        in_xbc.step(c, w.input, w.xbc, T);
        in_dt.step(c, w.input, w.dt, T);
        int64_t D = 0, DT = 0;
        batch_split(batch, &D, &DT);
        for (int verify = 1; verify >= 0; --verify) {
            const int64_t seq0 = verify ? 0 : D, seqs = verify ? D : S - D, rows = verify ? DT : T;
            if (!seqs) continue;
            const RadOperand cu = praw(batch->cu_seqlens + seq0, RAD_I32, seqs + 1);
            const RadOperand init = praw(batch->ctx_lens + seq0, RAD_I32, seqs);
            const RadOperand accepted =
                verify ? praw(batch->num_accepted, RAD_I32, seqs) : RAD_NONE;
            RAD_ISSUE_N(c, op_conv, rows, brows(w.xbc, rows), RAD_W(taps),
                        kv_cache(history, layer), cu, RAD_NONE,
                        praw(cv->state_index + seq0, RAD_I32, seqs), init, accepted,
                        RAD_W(bias), brows(w.conv, rows));
            RAD_ISSUE_N(c, verify ? op_verify : op_prefill, rows, bcol(w.conv, 0, W, rows),
                        bcol(w.conv, W, GN, rows), bcol(w.conv, W + GN, GN, rows),
                        brows(w.dt, rows), RAD_W(alog), RAD_W(dtb), RAD_W(dskip),
                        kv_cache(state, layer),
                        praw2(st->state_index + seq0 * pitch, RAD_I32, seqs, pitch), cu, accepted,
                        init, brows(w.y, rows));
        }
        RAD_ISSUE_N(c, op_gate, T, brows(w.z, T), brows(w.y, T), brows(w.core_out.x, T));
        RAD_ISSUE_N(c, op_norm, T * G, brows(w.core_out.x, T), RAD_NONE,
                    brows(w.core_out.x, T));
        RAD_ISSUE_N(c, op_gain, T, brows(w.core_out.x, T), RAD_W(gain), brows(w.core_out.x, T));
        out_quant.step(c, T);
        output.step(c, w.core_out, w.out, T);
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.out, T), RAD_NONE);
    }
};

/* The direct routed feed-forward plus its shared expert. The routed arm runs MoeQ over the full
 * hidden state (no latent projections); the shared expert is a plain ungated relu^2 MLP over the
 * same normed hidden state. The shared arm is issued first so the routed gather, which reuses the
 * normed input buffer for the routed delta, does not overwrite the shared arm's input. */
struct DirectMoe {
    struct Wire {
        ActQ h{};             /* [T, n_embd] the normed hidden state; gather overwrites x */
        rad_buf routed = 0;   /* [T, n_embd] the block's delta, added to the residual stream */
        rad_buf sup = 0;      /* [T, ff_shared / world] */
        ActQ sff{};           /* [T, ff_shared / world] */
        rad_buf sout = 0;     /* [T, n_embd] */
        MoeQ::Wire moe{};     /* the routed arm's planes */
    };
    Geom g{};
    Wire w{};
    int layer = 0;
    MoeQ moe{};
    LinearQ sh_up{}, sh_down{};
    GateQuant sh_act{};
    rad_op op_join = 0, op_ar = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                const char* pre, MoeQ::Src& ms, int64_t sh_lo, int64_t sh_hi, int64_t sh_w) {
        g = geom;
        w = wire;
        layer = l;
        const auto grp = grp_layer(l);
        MoeQ::Wire mw = w.moe;
        mw.h = w.h;
        Geom ge = g;
        RAD_ARCH_TRY(moe.declare(b, nm, ge, l, mw, ms, false, false));
        if (sh_w > 0) {
            const char* dn = nm.f("blk.%d.ffn_down_shexp", l);
            if (!sh_down.mapped)
                RAD_ARCH_TRY(sh_down.probe(b, nm, g, dn,
                                           { nm.ckpt("%s.shared_experts.down_proj.weight", pre) }));
            RAD_ARCH_TRY(sh_up.declare(b, nm, g, nm.f("blk.%d.ffn_up_shexp", l), sh_w, g.n_embd,
                                       RAD_SHARD_ROW, grp,
                                       { nm.ckpt("%s.shared_experts.up_proj.weight", pre) }, w.h,
                                       w.sup, 0, {}, sh_lo, sh_hi));
            sh_act.silu_only = sh_down.reads_x;
            RAD_ARCH_TRY(sh_act.declare(b, g, w.sup, w.sff, sh_w, "relu2", 0, true, false));
            RAD_ARCH_TRY(sh_down.declare(b, nm, g, dn, g.n_embd, sh_w, RAD_SHARD_COL, grp,
                                         { nm.ckpt("%s.shared_experts.down_proj.weight", pre) },
                                         w.sff, w.sout, 0, {}, sh_lo, sh_hi));
            /* The routed gather wrote the routed delta into w.h.x; add the shared output and
             * write the combined delta into the residual's mixer plane. */
            op_join = rw(b,
                         RAD_OP(b, "add",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                           RAD_STR("dtype", g.dtype)),
                                RAD_NOWEIGHTS),
                         { w.h.x, w.sout }, { w.routed });
            if (!op_join) return RAD_E_INVAL;
        }
        op_ar = reduce(b, g, w.routed);
        return g.world > 1 && !op_ar ? RAD_E_INVAL : RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        if (op_join) {
            sh_up.step(c, w.h, w.sup, T);
            sh_act.step(c, w.sup, T);
            sh_down.step(c, w.sff, w.sout, T);
        }
        moe.step(c, batch);
        if (op_join)
            RAD_ISSUE_N(c, op_join, T, brows(w.h.x, T), brows(w.sout, T), brows(w.routed, T));
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.routed, T), RAD_NONE);
    }
};

struct Layer {
    Kind kind = kMamba;
    rad_weight gain = 0;
    NormQuant norm{};
    Mamba mamba{};
    DirectMoe moe{};
    AttnQ attn{};
    rad_op op_add = 0;
};

struct Model {
    Names nm{};
    Geom g{};
    Shape s{};
    std::vector<Layer> layers;
    rad_kvgroup kv_attn = 0, kv_state = 0, kv_conv = 0;
    rad_buf x = 0, y = 0, final_hidden = 0, logit_input = 0, logits = 0;
    ActQ act{};
    bool    trunk_i8 = false;
    int64_t trunk_g8 = RAD_SCALE_GROUP;
    Mamba::Wire mw{};
    AttnQ::Wire aw{};
    DirectMoe::Wire ew{};
    using MoeClassKey = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, bool>;
    static MoeClassKey moe_class_key(const MoeQ::Config& c, int64_t T) {
        const int64_t custom_rows = (c.rows > 0 && c.rows != T) ? c.rows : 0;
        return { c.n_expert_all, c.n_expert, c.n_ff_exp, c.top_k, custom_rows, c.expert_rot != 0 };
    }
    std::map<MoeClassKey, MoeQ::Wire> classes;
    rad_weight token = 0, head = 0, final_gain = 0;
    const char* head_type = nullptr;
    rad_op embed = 0, embed_ar = 0, norm = 0, gather = 0, head_op = 0;
};
static std::unique_ptr<Model> models[MAX_SLOTS];
static thread_local std::unique_ptr<Model> probe_model;

/* One rank's slice of a width of `blocks` 128-column blocks: blocks [lo, hi) in the order of the
 * ranks starting at `first`, the first `blocks % world` ranks of that order one block wider. */
static void slice_of(int64_t blocks, int world, int rank, int first, int64_t* lo, int64_t* hi) {
    const int p = ((rank - first) % world + world) % world;
    const int64_t base = blocks / world, extra = blocks % world;
    *lo = p * base + std::min<int64_t>(p, extra);
    *hi = *lo + base + (p < extra ? 1 : 0);
}

static int read_shape(const RadModelMeta* meta, Shape& s) {
    s.n_embd = meta->n_embd;
    s.n_layer = meta->n_layers;
    s.heads = cfg(meta, "mamba_num_heads", 0);
    s.head_dim = cfg(meta, "mamba_head_dim", 0);
    s.state = cfg(meta, "ssm_state_size", 0);
    s.groups = cfg(meta, "n_groups", 0);
    s.conv = cfg(meta, "conv_kernel", 0);
    s.route_scale = rad_meta_getf(meta, "routed_scaling_factor", 0.0);
    const int64_t ff_raw = cfg(meta, "moe_intermediate_size", 0);
    s.ff_pad = ff_raw > 0
                   ? (ff_raw + RAD_SCALE_GROUP - 1) / RAD_SCALE_GROUP * RAD_SCALE_GROUP
                   : 0;
    s.ff_shared = cfg(meta, "moe_shared_expert_intermediate_size", 0) *
                  cfg(meta, "n_shared_experts", 1);

    bool kinds_ok = true;
    const char* lb = rad_meta_gets(meta, "layers_block_type", "");
    if (lb && *lb) {
        for_each_token(lb, [&](const char* t, size_t n) {
            const std::string k(t, n);
            if (k == "mamba") s.kind.push_back(kMamba);
            else if (k == "moe") s.kind.push_back(kMoe);
            else if (k == "attention") s.kind.push_back(kAttn);
            else kinds_ok = false;
            return true;
        });
    } else {
        const char* pat = rad_meta_gets(meta, "hybrid_override_pattern", "");
        for (const char* p = pat; *p; ++p) {
            if (*p == 'M') s.kind.push_back(kMamba);
            else if (*p == 'E') s.kind.push_back(kMoe);
            else if (*p == '*') s.kind.push_back(kAttn);
            else if (*p == '-') kinds_ok = false;   /* dense MLP: not this release */
            else if (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') continue;
            else kinds_ok = false;
        }
    }
    const bool kinds_supported = kinds_ok;
    s.experts.assign((size_t)s.n_layer, 0);
    s.ff.assign((size_t)s.n_layer, 0);
    s.top_k.assign((size_t)s.n_layer, 0);
    bool moe_ok = true;
    for (int64_t l = 0; l < (int64_t)s.kind.size() && l < s.n_layer; ++l) {
        if (s.kind[(size_t)l] != kMoe) continue;
        s.experts[(size_t)l] = cfg(meta, "n_routed_experts", 0);
        s.ff[(size_t)l] = s.ff_pad;
        s.top_k[(size_t)l] = cfg(meta, "num_experts_per_tok", 0);
        moe_ok = moe_ok && s.experts[(size_t)l] > 0 && ff_raw > 0 &&
                 s.top_k[(size_t)l] > 0 && s.top_k[(size_t)l] <= s.experts[(size_t)l] &&
                 s.experts[(size_t)l] <= 512 && s.ff_pad > 0 &&
                 s.ff_pad % RAD_SCALE_GROUP == 0;
    }

    /* A clamp the scan does not apply: present only when the limit is a list of numbers. */
    bool unclamped = true;
    {
        std::vector<double> lim;
        for_each_token(rad_meta_gets(meta, "time_step_limit", ""), [&](const char* t, size_t) {
            lim.push_back(std::strtod(t, nullptr));
            return true;
        });
        unclamped = lim.empty() || (lim.size() == 2 && lim[0] <= 0 && std::isinf(lim[1]));
    }
    const char* act = rad_meta_gets(meta, "mlp_hidden_act", rad_meta_gets(meta, "hidden_act", ""));
    const char* score = rad_meta_gets(meta, "scoring_func", "");
    const int64_t groups = s.groups;
    const struct {
        const char* what;
        bool ok;
    } need[] = {
        { "a hybrid block pattern of Mamba (M), MoE (E) and attention (*) blocks",
          kinds_supported && (int64_t)s.kind.size() == s.n_layer },
        { "Mamba-2 heads and groups that divide",
          s.head_dim > 0 && s.head_dim % 16 == 0 && s.head_dim <= 256 && s.heads > 0 &&
              groups > 0 && s.heads % groups == 0 },
        { "a Mamba-2 inner width in whole gated-norm groups",
          s.heads > 0 && groups > 0 && s.head_dim > 0 &&
              (s.heads * s.head_dim) % groups == 0 &&
              ((s.heads * s.head_dim) / groups) > 0 },
        { "a state of 128", s.state == 128 },
        { "a 4-tap convolution with bias", s.conv == 4 && cfg(meta, "use_conv_bias", 0) != 0 },
        { "no in_proj or out_proj bias", cfg(meta, "mamba_proj_bias", 0) == 0 &&
                                             cfg(meta, "use_bias", 0) == 0 },
        { "an unclamped dt (time_step_limit (0, inf))", unclamped },
        { "a SiLU Mamba activation",
          !std::strcmp(rad_meta_gets(meta, "mamba_hidden_act", "silu"), "silu") },
        { "relu2 experts", !std::strcmp(act, "relu2") },
        { "routed layers with experts, width and top-k", moe_ok },
        { "one shared expert of whole 128-column blocks",
          cfg(meta, "n_shared_experts", 1) == 1 && s.ff_shared > 0 &&
              s.ff_shared % RAD_SCALE_GROUP == 0 },
        { "sigmoid scoring",
          !score || !*score || !std::strcmp(score, "sigmoid") },
        { "ungrouped routing", cfg(meta, "n_group", 1) == 1 && cfg(meta, "topk_group", 1) == 1 },
        { "a positive routed_scaling_factor", s.route_scale > 0 },
        { "no attention or MLP bias", cfg(meta, "attention_bias", 0) == 0 &&
                                          cfg(meta, "mlp_bias", 0) == 0 },
        { "no MTP layers", cfg(meta, "num_nextn_predict_layers", 0) == 0 },
        { "a residual stream in the activation dtype", cfg(meta, "residual_in_fp32", 0) == 0 },
        { "untied embeddings", cfg(meta, "tie_word_embeddings", 0) == 0 },
    };
    for (const auto& n : need)
        if (!n.ok) {
            fprintf(stderr, "radiance: nemotronnano: this plugin serves %s, and the checkpoint "
                            "differs\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    return RAD_OK;
}

/* ------------------------------------------------------------------ declare */
static int buffers(RadBuilder* b, Model& m) {
    auto& g = m.g;
    auto& s = m.s;
    auto& nm = m.nm;
    const int64_t T = g.max_tok, E = g.n_embd;
    const int64_t H = s.heads / g.world, W = H * s.head_dim, GN = s.groups / g.world * s.state;
    auto bf = [&](const char* n, std::initializer_list<int64_t> shape) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, shape);
    };
    m.x = bf("residual", { T, E });
    m.y = bf("mixer_delta", { T, E });
    m.act.x = bf("normed", { T, E });
    RAD_ARCH_TRY(m.act.declare_qs(b, nm, g, "normed", E, 0, m.trunk_i8, true, m.trunk_g8));
    m.final_hidden = decl_b(b, nm.f("final_hidden"), RAD_BF16, { T, E }, RAD_BUF_PERSIST);
    m.logit_input = bf("logit_input", { g.max_logit_rows, E });
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, g.n_vocab });
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));

    auto& mw = m.mw;
    mw.input = m.act;
    mw.out = m.y;
    mw.z = bf("ssm_z", { T, W });
    mw.xbc = bf("ssm_xbc", { T, W + 2 * GN });
    mw.conv = bf("ssm_conv", { T, W + 2 * GN });
    mw.dt = bf("ssm_dt", { T, H });
    mw.y = bf("ssm_y", { T, W });
    mw.core_out.x = bf("ssm_out", { T, W });
    RAD_ARCH_TRY(mw.core_out.declare_qs(b, nm, g, "ssm_out", W, 0, m.trunk_i8, !m.trunk_i8,
                                        m.trunk_g8));

    auto& aw = m.aw;
    aw.x = m.x;
    aw.h = m.act;
    aw.qkv = bf("attn_qkv", { T, g.qkv_dim() });
    aw.q = bf("attn_q", { T, g.q_dim() });
    aw.attn.x = bf("attn_out", { T, g.q_dim() });
    RAD_ARCH_TRY(aw.attn.declare_qs(b, nm, g, "attn_out", g.q_dim(), 0, m.trunk_i8, !m.trunk_i8,
                                    m.trunk_g8));
    return RAD_OK;
}

/* The direct feed-forward's planes, and the routed arm's per (experts, width) class. */
static int moe_buffers(RadBuilder* b, Model& m, const std::vector<MoeQ::Src>& msrc,
                       int64_t sh_w) {
    auto& g = m.g;
    auto& s = m.s;
    auto& nm = m.nm;
    const int64_t T = g.max_tok, E = g.n_embd;
    auto bf = [&](const char* n, std::initializer_list<int64_t> shape) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, shape);
    };
    auto& ew = m.ew;
    ew.h = m.act;
    ew.routed = m.y;
    if (sh_w > 0) {
        ew.sup = bf("shared_up", { T, sh_w });
        ew.sff.x = bf("shared_ff", { T, sh_w });
        RAD_ARCH_TRY(ew.sff.declare_qs(b, nm, g, "shared_ff", sh_w, 0, m.trunk_i8, !m.trunk_i8,
                                       m.trunk_g8));
        ew.sout = bf("shared_out", { T, E });
    }
    for (int64_t l = 0; l < s.n_layer; ++l) {
        if (s.kind[(size_t)l] != kMoe) continue;
        const MoeQ::Config& c = msrc[(size_t)l].cfg;
        const auto key = Model::moe_class_key(c, T);
        if (m.classes.count(key)) continue;
        const int64_t F = c.n_ff_exp, k = c.top_k, rows = c.rows > 0 ? c.rows : T;
        const int64_t custom_rows = (c.rows > 0 && c.rows != T) ? c.rows : 0;
        const bool i8arm = c.expert_rot != 0;
        char tag[96];
        if (custom_rows > 0)
            std::snprintf(tag, sizeof tag, "e%lldl%lldf%lldk%lldr%lld%s", (long long)c.n_expert_all,
                          (long long)c.n_expert, (long long)F, (long long)k, (long long)custom_rows,
                          i8arm ? "i8" : "");
        else
            std::snprintf(tag, sizeof tag, "e%lldl%lldf%lldk%lld%s", (long long)c.n_expert_all,
                          (long long)c.n_expert, (long long)F, (long long)k, i8arm ? "i8" : "");
        MoeQ::Wire w{};
        w.logits = decl_b(b, nm.f("%s.router_logits", tag), RAD_F32, { T, c.n_expert_all });
        w.ids = decl_b(b, nm.f("%s.expert_ids", tag), RAD_I32, { T, k });
        w.ew = decl_b(b, nm.f("%s.expert_weights", tag), RAD_F32, { T, k });
        w.eoff = decl_b(b, nm.f("%s.expert_offsets", tag), RAD_I32, { c.n_expert + 1 });
        w.ecnt = decl_b(b, nm.f("%s.expert_counts", tag), RAD_I32, { c.n_expert }, RAD_BUF_PERSIST);
        w.sorted = decl_b(b, nm.f("%s.expert_sorted", tag), RAD_I32, { rows * k });
        w.egu = bf(nm.f("%s.expert_up", tag), { rows * k, F });
        w.eff.x = bf(nm.f("%s.expert_ff", tag), { rows * k, F });
        RAD_ARCH_TRY(w.eff.declare_qs(b, nm, g, nm.f("%s.expert_ff", tag), F, rows * k, i8arm,
                                      !i8arm, RAD_SCALE_GROUP));
        w.eff.q8_fed = w.eff.q8_rot = i8arm;
        w.edn = bf(nm.f("%s.expert_down", tag), { rows * k, E });
        if (i8arm) {
            w.hr.q8 = decl_b(b, nm.f("%s.input_rot.q8", tag), RAD_I8, { T, E });
            w.hr.s8 = decl_b(b, nm.f("%s.input_rot.s8", tag), RAD_F32, { T, E / RAD_SCALE_GROUP });
            w.hr.g8 = RAD_SCALE_GROUP;
            w.hr.q8_fed = w.hr.q8_rot = true;
            if (!w.hr.q8 || !w.hr.s8) return RAD_E_INVAL;
        }
        if (!w.logits || !w.ids || !w.ew || !w.eoff || !w.ecnt || !w.sorted || !w.egu ||
            !w.eff.x || !w.edn)
            return RAD_E_INVAL;
        m.classes[key] = w;
    }
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    const int world = ctx->world_size ? ctx->world_size : 1;
    auto& slot = ctx->shape_probe ? probe_model : models[rad_build_slot(ctx)];
    slot = std::make_unique<Model>();
    auto& m = *slot;
    auto& g = m.g;
    auto& s = m.s;
    m.nm = Names(ctx->scope);
    auto& nm = m.nm;
    RAD_ARCH_TRY(read_shape(meta, s));
    if (world != 1 && world != 2 && world != 4) {
        fprintf(stderr, "radiance: nemotronnano: --tp %d; the head and expert splits are built for "
                        "1, 2 or 4 ranks\n", world);
        return RAD_E_UNSUPPORTED;
    }
    if (s.heads % world || s.groups % world ||
        ((s.heads / world) * s.head_dim) % (s.groups / world)) {
        fprintf(stderr, "radiance: nemotronnano: %lld Mamba heads in %lld groups do not split over "
                        "%d ranks in whole gated-norm groups\n",
                (long long)s.heads, (long long)s.groups, world);
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));

    std::vector<MoeQ::Src> msrc((size_t)s.n_layer);
    const char* calib_out =
        ctx->calib_dir && *ctx->calib_dir ? ctx->calib_dir : calib_dir();
    const bool calib = calib_out != nullptr;
    bool any_bf16 = false;
    for (int l = 0; l < (int)s.n_layer; ++l) {
        if (s.kind[(size_t)l] != kMoe) continue;
        const char* pre = nm.ckpt("backbone.layers.%d.mixer", l);
        MoeQ::Src& ms = msrc[(size_t)l];
        MoeQ::Config& c = ms.cfg;
        const int64_t ne = s.experts[(size_t)l], ff = s.ff[(size_t)l];
        c.n_expert = c.n_expert_all = ne;
        c.top_k = s.top_k[(size_t)l];
        c.sigmoid_router = 1;
        c.route_scale = s.route_scale;
        c.norm_topk = cfg(meta, "norm_topk_prob", 1) != 0;
        c.ungated = 1;
        c.router_k = 0;
        c.no_reduce = 1;
        c.rows = g.max_tok;
        const bool layer_on = calib_layer_on(l) &&
                              (!ctx->calib_layer_hi ||
                               (l >= ctx->calib_layer_lo && l < ctx->calib_layer_hi));
        c.calib = calib && layer_on ? 1 : 0;
        if (c.calib) {
            c.calib_out = calib_out;
            if (ctx->calib_tokens > 0) c.calib_rows_target = ctx->calib_tokens;
        }
        c.probed_expert = (int64_t)g.rank * (ne / world);
        const int64_t eb = ff / RAD_SCALE_GROUP;
        if (eb % world == 0) {
            c.n_ff_exp = ff / world;
        } else if (world == 4) {
            int64_t widest = 0;
            for (int q = 0; q < 4; ++q) {
                int64_t lo, hi;
                slice_of(eb, world, g.rank, q, &lo, &hi);
                c.ff_lo4[q] = lo * RAD_SCALE_GROUP;
                c.ff_hi4[q] = hi * RAD_SCALE_GROUP;
                widest = std::max(widest, c.ff_hi4[q] - c.ff_lo4[q]);
            }
            c.n_ff_exp = widest;
        } else {
            fprintf(stderr, "radiance: nemotronnano: layer %d's experts of %lld do not split over "
                            "%d ranks in 128-column blocks\n",
                    l, (long long)ff, world);
            return RAD_E_UNSUPPORTED;
        }
        ms.router = nm.ckpt("%s.gate.weight", pre);
        ms.router_bias = nm.ckpt("%s.gate.e_score_correction_bias", pre);
        ms.experts = nm.ckpt("%s.experts", pre);
        ms.expert_up = "up_proj";
        ms.expert_down = "down_proj";
        c.pad_ff = s.ff_pad;
        RAD_ARCH_TRY(MoeQ::probe(b, nm, l, ms, &c));
        any_bf16 = any_bf16 || c.expert_bf16 || c.expert_ggml;
    }
    /* Whole experts per rank for a calibration run, for bf16 experts and for experts stored as
     * llama.cpp's blocks (one table of whole experts too): rank r owns experts [r E/W, (r+1) E/W)
     * of each layer. */
    if (world > 1 && (calib || any_bf16))
        for (int l = 0; l < (int)s.n_layer; ++l) {
            if (s.kind[(size_t)l] != kMoe) continue;
            auto& c = msrc[(size_t)l].cfg;
            int64_t per = 0;
            RAD_ARCH_TRY(divide_or_fail(c.n_expert_all, world, "n_routed_experts", &per));
            c.n_expert = per;
            c.expert_base = (int64_t)g.rank * per;
            c.n_ff_exp = s.ff[(size_t)l];
            for (int q = 0; q < 4; ++q) c.ff_lo4[q] = c.ff_hi4[q] = 0;
        }
    /* Whether the trunk is int8, from the first Mamba block's out projection, before the
     * activations are declared: an int8 linear reads an int8 pair its input must hold. */
    m.layers.resize((size_t)s.n_layer);
    for (int l = 0; l < (int)s.n_layer; ++l) {
        if (s.kind[(size_t)l] != kMamba) continue;
        LinearQ& out = m.layers[(size_t)l].mamba.output;
        RAD_ARCH_TRY(out.probe(b, nm, g, nm.f("blk.%d.ssm_out", l),
                               { nm.ckpt("backbone.layers.%d.mixer.out_proj.weight", l) }));
        m.trunk_i8 = out.probed_i8;
        m.trunk_g8 = out.probed_g8;
        break;
    }
    int64_t sg = m.trunk_i8 ? m.trunk_g8 : (int64_t)RAD_SCALE_GROUP;
    for (int l = 0; s.ff_shared > 0 && l < (int)s.n_layer; ++l) {
        if (s.kind[(size_t)l] != kMoe) continue;
        const char* dn = nm.f("blk.%d.ffn_down_shexp", l);
        RAD_ARCH_TRY(m.layers[(size_t)l].moe.sh_down.probe(
            b, nm, g, dn,
            { nm.ckpt("backbone.layers.%d.mixer.shared_experts.down_proj.weight", l) }));
        RadEncoding e{};
        int64_t blk = 0;
        if (weight_enc(b, nm.f("%s.weight", dn), &e) && ggml_type_of(e, &blk))
            sg = std::lcm(sg, blk);
    }
    if (s.ff_shared % sg) {
        fprintf(stderr, "radiance: nemotronnano: the shared expert's %lld columns are not whole "
                        "%lld-column scale groups\n", (long long)s.ff_shared, (long long)sg);
        return RAD_E_UNSUPPORTED;
    }
    int64_t sh_lo = 0, sh_hi = 0, sh_w = s.ff_shared / world;
    {
        const int64_t sb = s.ff_shared / sg;
        if (sb % world) {
            slice_of(sb, world, g.rank, 0, &sh_lo, &sh_hi);
            sh_lo *= sg;
            sh_hi *= sg;
            sh_w = sh_hi - sh_lo;
        }
    }
    RAD_ARCH_TRY(buffers(b, m));
    RAD_ARCH_TRY(moe_buffers(b, m, msrc, sh_w));
    {
        RadKVGroupDecl d{};
        d.kind = RAD_KV_FULL;
        d.dtype = rad_kv_cache_dtype(ctx, RAD_BF16);
        d.n_head_kv = g.n_head_kv;
        d.head_dim = g.head_dim;
        m.kv_attn = rad_decl_kv_group(b, nm.f("kv_attn"), &d);
        g.kv_dtype = rad_dtype_name(d.dtype);
        d = {};
        d.kind = RAD_KV_LINEAR;
        d.dtype = RAD_F32;
        d.n_head_kv = s.heads / world;
        d.state_dim[0] = s.head_dim;
        d.state_dim[1] = s.state;
        m.kv_state = rad_decl_kv_group(b, nm.f("kv_ssm"), &d);
        d = {};
        d.kind = RAD_KV_CONV;
        d.dtype = RAD_BF16;
        d.n_head_kv = 1;
        d.head_dim = (s.heads * s.head_dim + 2 * s.groups * s.state) / world;
        d.conv_width = s.conv;
        m.kv_conv = rad_decl_kv_group(b, nm.f("kv_ssm_conv"), &d);
        if (!m.kv_attn || !m.kv_state || !m.kv_conv) return RAD_E_INVAL;
    }

    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"),
                          nm.ckpt("backbone.embeddings.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("lm_head.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"),
                          nm.ckpt("backbone.norm_f.weight")));
    m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, g.n_embd },
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    RadEncoding he{};
    m.head_type = weight_enc(b, nm.f("output.weight"), &he) ? ggml_type_of(he) : nullptr;
    m.head = decl_w(b, nm.f("output.weight"),
                    m.head_type ? ggml_codes_dtype(he) : (uint32_t)RAD_BF16,
                    { g.n_vocab, g.n_embd }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.final_gain = decl_w(b, nm.f("output_norm.weight"), RAD_F32, { g.n_embd },
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.embed = rw(b,
                 RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.token)),
                 {}, { m.x });
    m.embed_ar = reduce(b, g, m.x, true);

    for (int l = 0; l < (int)s.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.kind = s.kind[(size_t)l];
        const char* pre = nm.ckpt("backbone.layers.%d", l);
        const char* mx = nm.ckpt("%s.mixer", pre);
        if (lay.kind == kAttn) {
            AttnQ::Src as{};
            as.norm = nm.ckpt("%s.norm.weight", pre);
            as.q = nm.ckpt("%s.q_proj.weight", mx);
            as.k = nm.ckpt("%s.k_proj.weight", mx);
            as.v = nm.ckpt("%s.v_proj.weight", mx);
            as.o = nm.ckpt("%s.o_proj.weight", mx);
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, m.kv_attn));
            RAD_ARCH_TRY(lay.attn.declare(b, nm, g, l, m.kv_attn, 0, m.aw, as));
            continue;
        }
        const char* nn = nm.f(lay.kind == kMoe ? "blk.%d.ffn_norm.weight"
                                               : "blk.%d.attn_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, nn, nm.ckpt("%s.norm.weight", pre)));
        lay.gain = decl_w(b, nn, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                          grp_layer(l));
        RAD_ARCH_TRY(lay.norm.declare(b, g, lay.gain, m.x, m.act, g.n_embd));
        if (lay.kind == kMamba) {
            RAD_ARCH_TRY(lay.mamba.declare(b, nm, g, s, l, m.mw, mx, m.kv_state, m.kv_conv));
        } else {
            DirectMoe::Wire ew = m.ew;
            const MoeQ::Config& c = msrc[(size_t)l].cfg;
            ew.moe = m.classes[Model::moe_class_key(c, g.max_tok)];
            RAD_ARCH_TRY(lay.moe.declare(b, nm, g, l, ew, mx, msrc[(size_t)l], sh_lo, sh_hi,
                                         sh_w));
        }
        lay.op_add = rw(b,
                        RAD_OP(b, "add",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                        { m.x, m.y }, { m.x });
        if (!lay.op_add) return RAD_E_INVAL;
    }
    m.norm = rw(b,
                RAD_OP(b, "rmsnorm",
                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                  RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                       RAD_WEIGHTS(m.final_gain)),
                { m.x }, { m.final_hidden });
    m.gather = rw(b,
                  RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                    RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  { m.final_hidden }, { m.logit_input });
    if (m.head_type)
        m.head_op =
            rw(b,
               RAD_OP(b, "logits_gemm_ggml",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                                 RAD_INT("n_embd", g.n_embd), RAD_STR("type", m.head_type),
                                 RAD_STR("dtype", "bf16")),
                      RAD_WEIGHTS(m.head)),
               { m.logit_input }, { m.logits });
    else
        m.head_op =
            rw(b,
               RAD_OP(b, "logits_gemm",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                                 RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", "bf16")),
                      RAD_WEIGHTS(m.head)),
               { m.logit_input }, { m.logits });
    if (!m.embed || !m.norm || !m.gather || !m.head_op) return RAD_E_INVAL;
    int64_t n_m = 0, n_e = 0, n_a = 0;
    for (Kind k : s.kind) (k == kMamba ? n_m : k == kMoe ? n_e : n_a) += 1;
    rad_note(b,
             "Nemotron-H Nano (nemotronnano): TP%d, %lld blocks: %lld Mamba-2, %lld direct MoE, "
             "%lld NoPE attention; experts %s",
             world, (long long)s.n_layer, (long long)n_m, (long long)n_e, (long long)n_a,
             world > 1 && (calib || any_bf16) ? "whole per rank" : "sliced per rank");
    return RAD_OK;
}

/* ------------------------------------------------------------------ step */
static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = *models[rad_slot(c)];
    const int64_t T = batch->n_tok, E = m.g.n_embd;
    RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token), brows(m.x, T));
    if (m.embed_ar) RAD_ISSUE_N(c, m.embed_ar, T * E, brows(m.x, T), RAD_NONE);
    for (const auto& l : m.layers) {
        if (l.kind == kAttn) {
            l.attn.step(c, batch);
        } else {
            l.norm.step(c, T);
            if (l.kind == kMamba)
                l.mamba.step(c, batch);
            else
                l.moe.step(c, batch);
            RAD_ISSUE_N(c, l.op_add, T, brows(m.x, T), brows(m.y, T), brows(m.x, T));
        }
    }
    RAD_ISSUE_N(c, m.norm, T, brows(m.x, T), RAD_W(m.final_gain), brows(m.final_hidden, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out, brows(m.final_hidden, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.logit_input, batch->n_out));
        RAD_ISSUE_N(c, m.head_op, batch->n_out, brows(m.logit_input, batch->n_out), RAD_W(m.head),
                    brows(m.logits, batch->n_out));
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->shape_probe_ok = 1;
    return RAD_OK;
}
} // namespace nemotronnano
#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(nemotronnano)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(nemotronnano, "nemotronnano", "", "0.1.0",
                "Nemotron-3-Nano/Cascade-3 hybrid: Mamba-2, direct relu^2 MoE and NoPE attention")
#endif
