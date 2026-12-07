/* rad-sidecar --mmproj: llama.cpp's Pixtral mmproj (a `clip` GGUF, projector_type pixtral) as an
 * extension sidecar for a mistral3 container (Mistral Medium 3.5 from bartowski's GGUF).
 *
 * The sidecar adds what the text container lacks and changes nothing in it
 * (core/engine_bringup.cpp, Engine::open_extension_sidecar): the tower's weights under the names
 * the mistral3 plugin declares (arch/common/rad_block_pixtral.h, `v.*`), bf16, and the metadata a
 * Hugging Face Mistral3ForConditionalGeneration config would give (vision_config.*, processor.*,
 * the projector's settings, radiance.encoder). The 78 GB container is only read for its size, entry
 * count and architecture.
 *
 *   v.patch.weight           [W, 3*14*14]  v.patch_embd.weight (ggml [14, 14, 3, W] = torch
 *                                          [W, 3, 14, 14], flattened (channel, y, x))
 *   v.pre.weight             [W]           v.pre_ln.weight
 *   v.blk.N.n1 / n2.weight   [W]           v.blk.N.ln1 / ln2.weight
 *   v.blk.N.qkv.weight       [3W, W]       attn_q, attn_k (rows un-permuted, below), attn_v
 *   v.blk.N.out.weight       [W, W]        attn_out
 *   v.blk.N.gate_up.weight   [2F, W]       ffn_gate, ffn_up
 *   v.blk.N.down.weight      [W, F]        ffn_down
 *   v.post.weight            [W]           mm.input_norm.weight
 *   v.merger.weight          [W, 4W]       mm.patch_merger.weight
 *   v.linear1.weight         [E, W]        mm.1.weight
 *   v.linear2.weight         [E, E]        mm.2.weight
 *
 * llama.cpp's converter permutes the tower's q and k rows to adjacent pairs for its rotary
 * (LlamaModel.permute: head row (a, i) -> 2i + a); the tower here rotates halves as transformers
 * does, so row a * hd/2 + i of a head is read from the GGUF's row 2i + a.
 *
 * The mmproj keeps norms, the patch embedding and the merger as F32 widened from the checkpoint's
 * bf16, so narrowing them is exact; a value that would round is counted and reported. Other
 * tensors are bf16 and copied. `v.token_embd.img_break` is not used: [IMG_BREAK] is the
 * vocabulary's own row (token 12) in the text container.
 *
 * The image size: the mmproj has no `clip.vision.preproc_image_size`. The processor takes Hugging
 * Face's longest edge, 1540 px (processor_config.json's size.longest_edge), unless --longest-edge
 * names another whole multiple of 28. */
#include "iface.h"
#include "text/gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace rad;

namespace {

constexpr uint32_t kGgmlF32 = 0, kGgmlBF16 = 30;

std::string base_name(const std::string& p) {
    const size_t s = p.find_last_of("/\\");
    return s == std::string::npos ? p : p.substr(s + 1);
}

uint16_t f32_to_bf16_rne(float f, int64_t* inexact) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0xffffu) && inexact) ++*inexact;
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0xffffu) ? 0x40 : 0));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

struct Src {
    const GgufTensor* t = nullptr;
    int64_t rows = 0, cols = 0;
};

/* One declared entry: its sources joined along rows, each a [rows, cols] ggml tensor read
 * row-major (ne[0] fastest), with an optional per-head row permutation (q and k). */
struct Entry {
    std::string name;
    std::vector<int64_t> shape;
    int32_t layer = -1;
    std::vector<Src> src;
    std::vector<bool> unpermute;   /* parallel to src */
    int64_t idx = -1;
};

}  /* namespace */

int rad_sidecar_mmproj(const std::string& model, const std::string& mmproj, const std::string& out,
                       int64_t longest_edge, bool plan_only) {
    RadFile base;
    RAD_TRY(base.open(model.c_str()));
    const std::string arch = base.str(base.header().arch_id);
    if (arch != "mistral3") {
        RAD_ERR("--mmproj: %s is a '%s' container; the Pixtral mmproj extends a mistral3 one",
                model.c_str(), arch.c_str());
        return RAD_E_UNSUPPORTED;
    }
    int64_t n_layers = 0, n_embd = 0;
    if (!base.get_i("n_layers", &n_layers) || !base.get_i("n_embd", &n_embd) || n_layers <= 0 ||
        n_embd <= 0)
        return RAD_E_FORMAT;
    if (base.find("v.patch.weight")) {
        RAD_ERR("--mmproj: %s already holds a vision tower", model.c_str());
        return RAD_E_INVAL;
    }

    GgufFile g;
    RAD_TRY(g.open(mmproj.c_str()));
    auto kv_s = [&](const char* k) -> std::string {
        const GgufKV* v = g.find(k);
        return v && !v->s.empty() ? v->s[0] : std::string();
    };
    auto kv_i = [&](const char* k, int64_t d) -> int64_t {
        const GgufKV* v = g.find(k);
        if (v && !v->i.empty()) return v->i[0];
        if (v && !v->f.empty()) return (int64_t)v->f[0];
        return d;
    };
    auto kv_f = [&](const char* k, double d) -> double {
        const GgufKV* v = g.find(k);
        if (v && !v->f.empty()) return v->f[0];
        if (v && !v->i.empty()) return (double)v->i[0];
        return d;
    };
    if (kv_s("general.architecture") != "clip" || kv_s("clip.projector_type") != "pixtral" ||
        !kv_i("clip.has_vision_encoder", 0)) {
        RAD_ERR("--mmproj: %s is not a clip GGUF with a pixtral projector", mmproj.c_str());
        return RAD_E_UNSUPPORTED;
    }
    const int64_t W = kv_i("clip.vision.embedding_length", 0), F = kv_i("clip.vision.feed_forward_length", 0),
                  D = kv_i("clip.vision.block_count", 0), H = kv_i("clip.vision.attention.head_count", 0),
                  ps = kv_i("clip.vision.patch_size", 0), img = kv_i("clip.vision.image_size", 0),
                  merge = kv_i("clip.vision.spatial_merge_size", 0),
                  E = kv_i("clip.vision.projection_dim", 0);
    const double eps = kv_f("clip.vision.attention.layer_norm_epsilon", 1e-5);
    if (W <= 0 || F <= 0 || D <= 0 || H <= 0 || W % H || (W / H) % 4 || ps != 14 || merge != 2 ||
        img < ps || E != n_embd || !kv_i("clip.use_silu", 0) || std::fabs(eps - 1e-5) > 1e-12) {
        RAD_ERR("--mmproj: the tower (width %lld, ff %lld, %lld layers, %lld heads, patch %lld, "
                "merge %lld, projection %lld, eps %g, silu %lld) is not the Pixtral this plugin "
                "serves for a container of width %lld", (long long)W, (long long)F, (long long)D,
                (long long)H, (long long)ps, (long long)merge, (long long)E, eps,
                (long long)kv_i("clip.use_silu", 0), (long long)n_embd);
        return RAD_E_UNSUPPORTED;
    }
    if (longest_edge <= 0) longest_edge = 1540;
    if (longest_edge % (ps * merge) || longest_edge > 1540) {
        RAD_ERR("--mmproj: --longest-edge %lld is not a whole multiple of %lld up to 1540",
                (long long)longest_edge, (long long)(ps * merge));
        return RAD_E_INVAL;
    }
    const int64_t hd = W / H, P = 3 * ps * ps;

    auto src = [&](const std::string& name, int64_t rows, int64_t cols, Src* s) -> int {
        const GgufTensor* t = g.tensor(name);
        if (!t) {
            RAD_ERR("--mmproj: %s has no '%s'", mmproj.c_str(), name.c_str());
            return RAD_E_NOTFOUND;
        }
        if (t->ggml_type != kGgmlF32 && t->ggml_type != kGgmlBF16) {
            RAD_ERR("--mmproj: '%s' is ggml type %u; only an f32 or bf16 mmproj is read (llama.cpp's "
                    "f16 one is incoherent for this tower)", name.c_str(), t->ggml_type);
            return RAD_E_UNSUPPORTED;
        }
        /* Row-major, the outermost (slowest) dimension the rows and everything inside it one row:
         * a matrix's ne [cols, rows], the patch embedding's [14, 14, 3, W]. */
        const int64_t total = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
        int outer = 3;
        while (outer > 0 && t->ne[outer] == 1) --outer;
        const int64_t r = rows == 1 && outer == 0 ? 1 : t->ne[outer];
        if (total != rows * cols || r != rows) {
            RAD_ERR("--mmproj: '%s' is ne [%lld, %lld, %lld, %lld], expected [%lld, %lld] "
                    "read row-major", name.c_str(), (long long)t->ne[0], (long long)t->ne[1],
                    (long long)t->ne[2], (long long)t->ne[3], (long long)rows, (long long)cols);
            return RAD_E_SHAPE;
        }
        s->t = t;
        s->rows = rows;
        s->cols = cols;
        return RAD_OK;
    };
    std::vector<Entry> ents;
    auto add = [&](const std::string& name, std::vector<int64_t> shape, int32_t layer,
                   std::vector<std::pair<std::string, bool>> parts) -> int {
        Entry e;
        e.name = name;
        e.shape = shape;
        e.layer = layer;
        const int64_t cols = shape.size() == 2 ? shape[1] : shape[0];
        const int64_t rows_all = shape.size() == 2 ? shape[0] : 1;
        const int64_t rows = rows_all / (int64_t)parts.size();
        for (const auto& [n, perm] : parts) {
            Src s;
            RAD_TRY(src(n, rows, cols, &s));
            e.src.push_back(s);
            e.unpermute.push_back(perm);
        }
        ents.push_back(std::move(e));
        return RAD_OK;
    };
    const int32_t L = (int32_t)n_layers;
    RAD_TRY(add("v.patch.weight", {W, P}, -1, {{"v.patch_embd.weight", false}}));
    RAD_TRY(add("v.pre.weight", {W}, -1, {{"v.pre_ln.weight", false}}));
    for (int64_t i = 0; i < D; ++i) {
        const std::string b = "v.blk." + std::to_string(i) + ".";
        const int32_t l = L + (int32_t)i;
        RAD_TRY(add(b + "n1.weight", {W}, l, {{b + "ln1.weight", false}}));
        RAD_TRY(add(b + "n2.weight", {W}, l, {{b + "ln2.weight", false}}));
        RAD_TRY(add(b + "qkv.weight", {3 * W, W}, l,
                    {{b + "attn_q.weight", true}, {b + "attn_k.weight", true},
                     {b + "attn_v.weight", false}}));
        RAD_TRY(add(b + "out.weight", {W, W}, l, {{b + "attn_out.weight", false}}));
        RAD_TRY(add(b + "gate_up.weight", {2 * F, W}, l,
                    {{b + "ffn_gate.weight", false}, {b + "ffn_up.weight", false}}));
        RAD_TRY(add(b + "down.weight", {W, F}, l, {{b + "ffn_down.weight", false}}));
    }
    RAD_TRY(add("v.post.weight", {W}, -1, {{"mm.input_norm.weight", false}}));
    RAD_TRY(add("v.merger.weight", {W, 4 * W}, -1, {{"mm.patch_merger.weight", false}}));
    RAD_TRY(add("v.linear1.weight", {E, W}, -1, {{"mm.1.weight", false}}));
    RAD_TRY(add("v.linear2.weight", {E, E}, -1, {{"mm.2.weight", false}}));
    /* Every tensor but the [IMG_BREAK] row is read; a tensor left over is one this mapping does
     * not know, which would be a different tower. */
    {
        size_t used = 1;   /* v.token_embd.img_break */
        for (const Entry& e : ents) used += e.src.size();
        if (!g.tensor("v.token_embd.img_break") || used != g.tensors().size()) {
            RAD_ERR("--mmproj: %s holds %zu tensors and this mapping reads %zu; not the Pixtral "
                    "mmproj it knows", mmproj.c_str(), g.tensors().size(), used);
            return RAD_E_FORMAT;
        }
    }
    int64_t bytes = 0;
    for (const Entry& e : ents) {
        int64_t n = 1;
        for (int64_t s : e.shape) n *= s;
        bytes += 2 * n;
    }
    RAD_INFO("--mmproj: %s: Pixtral tower %lld layers at width %lld (%lld heads of %lld, ff %lld), "
             "projector to %lld; %zu entries, %.2f GiB bf16; longest edge %lld px",
             base_name(mmproj).c_str(), (long long)D, (long long)W, (long long)H, (long long)hd,
             (long long)F, (long long)E, ents.size(), (double)bytes / (1 << 30),
             (long long)longest_edge);
    if (plan_only) return RAD_OK;

    RadWriter w;
    RAD_TRY(w.begin(out.c_str()));
    w.set_arch(arch);
    w.set_model_name(std::string(base.str(base.header().model_name)) + " (Pixtral mmproj sidecar)");
    w.set_quant("sidecar");
    w.set_recipe("");
    w.set_created_by("rad-sidecar --mmproj " + base_name(mmproj));
    w.meta_s("sidecar.kind", "extension");
    w.meta_i("sidecar.container_bytes", base.size());
    w.meta_i("sidecar.container_entries", base.entry_count());
    w.meta_s("sidecar.container", base_name(model));
    w.meta_s("sidecar.mmproj", base_name(mmproj));
    /* What a Hugging Face Mistral3ForConditionalGeneration config states (Mistral Medium 3.5's
     * config.json and processor_config.json), from the mmproj's header where it says it. */
    w.meta_s("model_type", "mistral3");
    w.meta_s("radiance.encoder", "vision");
    w.meta_i("image_token_index", 10);
    w.meta_i("spatial_merge_size", merge);
    w.meta_s("projector_hidden_act", "gelu");
    w.meta_i("multimodal_projector_bias", 0);
    w.meta_i("vision_feature_layer", -1);
    w.meta_s("vision_config.model_type", "pixtral");
    w.meta_s("vision_config.hidden_act", "silu");
    w.meta_i("vision_config.hidden_size", W);
    w.meta_i("vision_config.intermediate_size", F);
    w.meta_i("vision_config.num_hidden_layers", D);
    w.meta_i("vision_config.num_attention_heads", H);
    w.meta_i("vision_config.head_dim", hd);
    w.meta_i("vision_config.num_channels", 3);
    w.meta_i("vision_config.patch_size", ps);
    w.meta_i("vision_config.image_size", img);
    w.meta_s("vision_config.rope_parameters.rope_type", "default");
    w.meta_f("vision_config.rope_parameters.rope_theta", 10000.0);
    w.meta_f("vision_config.rope_theta", 10000.0);
    w.meta_s("processor.image_token", "[IMG]");
    w.meta_s("processor.image_break_token", "[IMG_BREAK]");
    w.meta_s("processor.image_end_token", "[IMG_END]");
    w.meta_s("processor.processor_class", "PixtralProcessor");
    w.meta_i("processor.patch_size", ps);
    w.meta_i("processor.spatial_merge_size", merge);
    w.meta_i("processor.image_processor.do_convert_rgb", 1);
    w.meta_i("processor.image_processor.do_normalize", 1);
    w.meta_i("processor.image_processor.do_rescale", 1);
    w.meta_i("processor.image_processor.do_resize", 1);
    w.meta_i("processor.image_processor.patch_size", ps);
    w.meta_i("processor.image_processor.resample", 3);
    w.meta_f("processor.image_processor.rescale_factor", 1.0 / 255);
    w.meta_i("processor.image_processor.size.longest_edge", longest_edge);
    for (const char* k : {"mean", "std"}) {
        const GgufKV* v = g.find(std::string("clip.vision.image_") + k);
        if (!v || v->f.size() != 3) {
            RAD_ERR("--mmproj: %s has no clip.vision.image_%s triple", mmproj.c_str(), k);
            w.abort();
            return RAD_E_FORMAT;
        }
        w.meta_s(std::string("processor.image_processor.image_") + k,
                 fmt("%.17g %.17g %.17g", v->f[0], v->f[1], v->f[2]));
    }
    const RadEncoding bf16 = rad_enc_plain(RAD_BF16);
    for (Entry& e : ents) {
        RadWriter::Weight ww;
        ww.name = e.name;
        ww.enc = bf16;
        ww.rank = (uint32_t)e.shape.size();
        for (size_t k = 0; k < e.shape.size(); ++k) ww.shape[k] = e.shape[k];
        ww.layer = e.layer;
        ww.expert = -1;
        ww.slot = 0;
        e.idx = w.add_weight(ww);
        if (e.idx < 0) { w.abort(); return (int)e.idx; }
    }
    if (w.seal() < 0) { w.abort(); return RAD_E_IO; }
    int64_t inexact = 0, off = 0;
    std::vector<uint16_t> row;
    for (const Entry& e : ents) {
        off = 0;
        for (size_t si = 0; si < e.src.size(); ++si) {
            const Src& s = e.src[si];
            const uint8_t* data = (const uint8_t*)g.tensor_data(*s.t);
            if (!data) { w.abort(); return RAD_E_IO; }
            const size_t esz = s.t->ggml_type == kGgmlF32 ? 4 : 2;
            std::vector<uint16_t> buf((size_t)(s.rows * s.cols));
            for (int64_t r = 0; r < s.rows; ++r) {
                int64_t from = r;
                if (e.unpermute[si]) {
                    /* Row r = (head h, a * hd/2 + i) of transformers' layout is the GGUF's
                     * (h, 2i + a). */
                    const int64_t h = r / hd, j = r % hd, a = j / (hd / 2), i = j % (hd / 2);
                    from = h * hd + 2 * i + a;
                }
                const uint8_t* p = data + (size_t)from * (size_t)s.cols * esz;
                uint16_t* o = buf.data() + (size_t)r * (size_t)s.cols;
                if (esz == 2) {
                    std::memcpy(o, p, (size_t)s.cols * 2);
                } else {
                    for (int64_t c = 0; c < s.cols; ++c) {
                        float f;
                        std::memcpy(&f, p + (size_t)c * 4, 4);
                        o[c] = f32_to_bf16_rne(f, &inexact);
                    }
                }
            }
            const int64_t nb = s.rows * s.cols * 2;
            if (w.write_plane(e.idx, 0, off, buf.data(), nb) < 0) { w.abort(); return RAD_E_IO; }
            off += nb;
        }
    }
    if (w.finish() < 0) return RAD_E_IO;
    if (inexact)
        RAD_WARN("--mmproj: %lld f32 values were not bf16 already and were rounded", (long long)inexact);
    RAD_INFO("--mmproj: wrote %s (%zu entries; f32 tensors narrowed %s)", out.c_str(), ents.size(),
             inexact ? "with rounding" : "exactly");
    return RAD_OK;
}
