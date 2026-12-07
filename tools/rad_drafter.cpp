/* rad-drafter -- an EAGLE draft head as a container of its own, served beside the model's.
 *
 * usage: rad-drafter <model.rad> <eagle-dir> -o <drafter.rad> [--type q8_0] [--source TEXT]
 *                    [--home DIR] [--plan-only] [-v]
 *
 * <eagle-dir> is a Mistral-format EAGLE release (mistralai/Mistral-Medium-3.5-128B-EAGLE):
 * params.json and consolidated.safetensors, whose linears are FP8 E4M3 with one bf16 weight scale
 * a tensor (`qscale_weight`; `qscale_act`, a static activation scale, is not read: the linears
 * take bf16 activations). Each linear is decoded (code x scale, exact in f32) and written as
 * llama.cpp's blocks by libquant's `ggml` quantiser (`--type`, q8_0 by default), the form the
 * mistral3 plugin already reads for a GGUF model's linears; norms are written as f32 (exact).
 *
 * Names: the names the mistral3 plugin declares the head's weights under (a served container's
 * entries are its declared names), its layers numbered after the target's (L = the target's
 * n_layers + i; 88 and 89 for Medium), so none is a name the model container holds:
 *   eagle_linear [n_embd, 2 n_embd], fc(concat(e, h)), split at column n_embd (on block
 *   boundaries, so the blocks are the ones the whole matrix would get):
 *                             blk.L0.eagle_fc_e.weight  [n_embd, n_embd]  the embedding's half
 *                             blk.L0.eagle_fc_h.weight  [n_embd, n_embd]  the hidden state's half
 *   layers.i.attention.wq|wk|wv|wo   blk.L.attn_q|attn_k|attn_v|attn_output.weight
 *   layers.i.attention_norm   blk.L.attn_norm.weight
 *   layers.i.ffn_norm         blk.L.ffn_norm.weight
 *   layers.i.feed_forward.w1 over w3  blk.L.ffn_gate_up.weight  [2 hidden_dim, n_embd], gate rows
 *                             then up rows, as the GGUF model's container holds them
 *   layers.i.feed_forward.w2  blk.L.ffn_down.weight
 *   norm                      eagle_output_norm.weight
 * There is no embedding and no lm_head: the head reads the target's.
 *
 * Metadata: params.json under `draft.` (draft.dim, draft.n_layers, draft.yarn.factor, ...) plus
 * draft.method = eagle and the target it was made for (drafter.target_*), which the engine checks
 * when it opens the drafter (`draft-model:`, Engine::open_draft_model). The model container is
 * only read: its architecture and widths name the target.
 */
#include "iface.h"
#include "format/encoding.h"
#include "format/quantise.h"
#include "format/recipe.h"
#include "format/safetensors.h"
#include "plugin/registry.h"
#include "rad_quant.h"
#include "text/tokenizer.h"
#include "util/json.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

using namespace rad;

namespace {

void usage() {
    std::printf(
        "rad-drafter -- an EAGLE draft head as its own container, served with draft-model:\n"
        "\n"
        "usage: rad-drafter <model.rad> <eagle-dir> -o <drafter.rad> [options]\n"
        "\n"
        "  -o, --out FILE     the drafter container to write\n"
        "      --into         instead, extend <model.rad> in place with the head: one container\n"
        "                     serves the model and its drafter, with no draft-model\n"
        "      --type T       the block type of the linears (llama.cpp's spelling; default q8_0)\n"
        "      --source TEXT  where the release came from (recorded as drafter.source)\n"
        "      --home DIR     $RADIANCE_HOME (its quantizers/)\n"
        "      --plan-only    print each entry's encoding, write nothing\n"
        "  -v, --verbose\n"
        "  -h, --help\n");
}

std::string enc_text(const RadEncoding& e) {
    char b[200];
    rad_enc_format(&e, b, sizeof b);
    return b;
}

/* OCP FP8 E4M3 (the "fn" variant): bias 7, no infinities, S.1111.111 NaN. */
float e4m3(uint8_t v) {
    const int s = v >> 7, e = (v >> 3) & 15, m = v & 7;
    if (e == 15 && m == 7) return NAN;
    const float mag = e ? std::ldexp(1.0f + (float)m / 8.0f, e - 7) : std::ldexp((float)m / 8.0f, -6);
    return s ? -mag : mag;
}

float bf16f(const uint8_t* p) {
    uint32_t u = (uint32_t)p[0] << 16 | (uint32_t)p[1] << 24;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Job {
    std::string     src, name;
    const StTensor* t = nullptr;       /* the FP8 codes, or the bf16 norm */
    float           scale = 1.0f;      /* qscale_weight, for a linear */
    bool            linear = false;
    int64_t         col0 = 0, cols = 0;   /* the columns of the source matrix this entry takes */
    /* A second matrix stacked under the first (gate | up): its rows follow the first's. */
    std::string     src2;
    const StTensor* t2 = nullptr;
    float           scale2 = 1.0f;
    int32_t         layer = -1;
    RadQuantWeight  qw{};
    RadEncoding     enc{};
    int64_t         idx = -1;
};

}  /* namespace */

int main(int argc, char** argv) {
    std::string in, dir, out, type = "q8_0", source, home = rad_home();
    bool plan_only = false, into = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) { return rad_flag_value("rad-drafter", argc, argv, &i, what); };
        if (a == "-h" || a == "--help") { usage(); return 0; }
        else if (a == "-o" || a == "--out") out = next("--out");
        else if (a == "--type") type = next("--type");
        else if (a == "--source") source = next("--source");
        else if (a == "--home") home = next("--home");
        else if (a == "--plan-only") plan_only = true;
        else if (a == "--into") into = true;
        else if (a == "-v" || a == "--verbose") log_set_level(Log::Debug);
        else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "rad-drafter: unrecognised argument '%s'. Try --help.\n", a.c_str());
            return 2;
        } else if (in.empty()) in = a;
        else if (dir.empty()) dir = a;
        else { std::fprintf(stderr, "rad-drafter: more than two inputs given\n"); return 2; }
    }
    if (in.empty() || dir.empty() || (out.empty() && !plan_only && !into) || (into && !out.empty())) {
        usage();
        return 2;
    }

    /* ---- the target */
    RadFile f;
    RAD_TRY(f.open(in.c_str()));
    int64_t t_embd = 0, t_vocab = 0, t_layers = 0;
    f.get_i("n_embd", &t_embd);
    f.get_i("n_vocab", &t_vocab);
    f.get_i("n_layers", &t_layers);
    const std::string t_arch = f.str(f.header().arch_id), t_name = f.str(f.header().model_name);

    /* ---- params.json */
    std::string text;
    if (!read_file_bytes(dir + "/params.json", &text)) {
        RAD_ERR("%s/params.json cannot be read: a Mistral-format EAGLE release carries one", dir.c_str());
        return 2;
    }
    Json p;
    try { p = Json::parse(text); } catch (const std::exception& e) {
        RAD_ERR("%s/params.json: %s", dir.c_str(), e.what());
        return 2;
    }
    auto num = [&](const char* k) -> int64_t {
        return p.contains(k) && p[k].is_number() ? p[k].get<int64_t>() : -1;
    };
    const int64_t dim = num("dim"), n_layers = num("n_layers"), hidden = num("hidden_dim");
    const int64_t n_heads = num("n_heads"), n_kv = num("n_kv_heads"), head_dim = num("head_dim");
    const int64_t vocab = num("vocab_size");
    if (dim <= 0 || n_layers <= 0 || hidden <= 0 || n_heads <= 0 || n_kv <= 0 || head_dim <= 0) {
        RAD_ERR("%s/params.json lacks the decoder's geometry (dim, n_layers, hidden_dim, n_heads, "
                "n_kv_heads, head_dim)", dir.c_str());
        return 2;
    }
    if (dim != t_embd || (vocab > 0 && vocab != t_vocab)) {
        RAD_ERR("the drafter is %lld wide over a %lld-token vocabulary and %s is %lld wide over %lld: "
                "an EAGLE head reads its target's hidden states and embedding", (long long)dim,
                (long long)vocab, in.c_str(), (long long)t_embd, (long long)t_vocab);
        return 2;
    }
    const Json* qz = p.contains("quantization") ? &p["quantization"] : nullptr;
    if (!qz || !qz->is_object() || !qz->contains("qformat_weight") ||
        (*qz)["qformat_weight"].get<std::string>() != "fp8_e4m3") {
        RAD_ERR("%s/params.json: rad-drafter reads FP8 E4M3 weights with one scale a tensor "
                "(quantization.qformat_weight fp8_e4m3)", dir.c_str());
        return 2;
    }

    /* ---- the tensors */
    SafeTensorsFile st;
    RAD_TRY(st.open(dir + "/consolidated.safetensors"));
    std::vector<Job> jobs;
    auto linear = [&](const std::string& src, const std::string& name, int32_t layer,
                      int64_t col0 = 0, int64_t cols = 0, const std::string& src2 = "") -> int {
        Job j;
        j.src = src; j.name = name; j.linear = true; j.layer = layer; j.col0 = col0; j.cols = cols;
        j.t = st.find(src + ".weight");
        const StTensor* s = st.find(src + ".qscale_weight");
        if (!j.t || j.t->dtype != RAD_F8E4M3 || j.t->shape.size() != 2 || !s || s->bytes != 2 ||
            s->dtype != RAD_BF16) {
            RAD_ERR("'%s.weight' is not an FP8 E4M3 matrix beside a bf16 qscale_weight", src.c_str());
            return RAD_E_FORMAT;
        }
        j.scale = bf16f(s->data);
        if (!src2.empty()) {
            j.src2 = src2;
            j.t2 = st.find(src2 + ".weight");
            const StTensor* s2 = st.find(src2 + ".qscale_weight");
            if (!j.t2 || j.t2->dtype != RAD_F8E4M3 || j.t2->shape != j.t->shape || !s2 || s2->bytes != 2 ||
                s2->dtype != RAD_BF16) {
                RAD_ERR("'%s.weight' is not an FP8 E4M3 matrix of '%s''s shape beside a bf16 "
                        "qscale_weight", src2.c_str(), src.c_str());
                return RAD_E_FORMAT;
            }
            j.scale2 = bf16f(s2->data);
        }
        if (!j.cols) j.cols = j.t->shape[1];
        if (j.col0 < 0 || j.col0 + j.cols > j.t->shape[1]) return RAD_E_SHAPE;
        jobs.push_back(std::move(j));
        return RAD_OK;
    };
    auto norm = [&](const std::string& src, const std::string& name, int32_t layer) -> int {
        Job j;
        j.src = src; j.name = name; j.layer = layer;
        j.t = st.find(src);
        if (!j.t || j.t->dtype != RAD_BF16 || j.t->shape.size() != 1 || j.t->shape[0] != dim) {
            RAD_ERR("'%s' is not a bf16 [%lld] norm", src.c_str(), (long long)dim);
            return RAD_E_FORMAT;
        }
        jobs.push_back(std::move(j));
        return RAD_OK;
    };
    const int32_t L0 = (int32_t)t_layers;   /* the head's layers follow the target's */
    const std::string f0 = "blk." + std::to_string(L0) + ".";
    RAD_TRY(linear("eagle_linear", f0 + "eagle_fc_e.weight", L0, 0, dim));
    RAD_TRY(linear("eagle_linear", f0 + "eagle_fc_h.weight", L0, dim, dim));
    for (int64_t i = 0; i < n_layers; ++i) {
        const int32_t L = L0 + (int32_t)i;
        const std::string s = "layers." + std::to_string(i) + ".", d = "blk." + std::to_string(L) + ".";
        RAD_TRY(norm(s + "attention_norm.weight", d + "attn_norm.weight", L));
        RAD_TRY(linear(s + "attention.wq", d + "attn_q.weight", L));
        RAD_TRY(linear(s + "attention.wk", d + "attn_k.weight", L));
        RAD_TRY(linear(s + "attention.wv", d + "attn_v.weight", L));
        RAD_TRY(linear(s + "attention.wo", d + "attn_output.weight", L));
        RAD_TRY(norm(s + "ffn_norm.weight", d + "ffn_norm.weight", L));
        RAD_TRY(linear(s + "feed_forward.w1", d + "ffn_gate_up.weight", L, 0, 0, s + "feed_forward.w3"));
        RAD_TRY(linear(s + "feed_forward.w2", d + "ffn_down.weight", L));
    }
    RAD_TRY(norm("norm.weight", "eagle_output_norm.weight", -1));
    {
        /* Every tensor of the release is accounted for: a weight, its scale, or a linear's
         * static activation scale (not read). */
        int64_t unread = 0;
        for (const StTensor& t : st.tensors()) {
            const std::string& n = t.name;
            if (n.size() > 11 && n.compare(n.size() - 11, 11, ".qscale_act") == 0) continue;
            bool seen = false;
            for (const Job& j : jobs)
                seen = seen || n == (j.linear ? j.src + ".weight" : j.src) ||
                       (j.linear && n == j.src + ".qscale_weight") ||
                       (!j.src2.empty() && (n == j.src2 + ".weight" || n == j.src2 + ".qscale_weight"));
            if (!seen) { RAD_ERR("'%s' in the release is not one rad-drafter places", n.c_str()); ++unread; }
        }
        if (unread) return 2;
    }

    /* ---- the quantiser: libquant's ggml at --type */
    Recipe recipe;
    {
        std::string why;
        if (recipe.add_flag("*=ggml:type=" + type, &why) < 0) { RAD_ERR("--type %s: %s", type.c_str(), why.c_str()); return 2; }
    }
    Registry& reg = rad_tools_registry();
    if (rad_load_quantizers(reg, home) < 0) return 1;
    std::deque<CompiledRule> compiled;
    {
        std::string why;
        compiled.emplace_back();
        if (compiled.back().build(recipe.rules().front(), reg, &why) < 0) { RAD_ERR("%s", why.c_str()); return 2; }
    }
    const CompiledRule& c = compiled.front();
    for (Job& j : jobs) {
        j.qw.name = j.name.c_str();
        j.qw.layer = j.layer;
        j.qw.expert = -1;
        j.qw.importance = nullptr;
        if (j.linear) {
            j.qw.rank = 2;
            j.qw.shape[0] = j.t->shape[0] * (j.t2 ? 2 : 1);
            j.qw.shape[1] = j.cols;
            j.qw.rows = j.qw.shape[0];
            j.qw.cols = j.cols;
            const int s = c.q->encoding(c.params.data(), (int)c.params.size(), &j.qw, &j.enc);
            if (s != RAD_OK || !rad_enc_valid(&j.enc)) {
                RAD_ERR("ggml type=%s refuses '%s' [%lld, %lld]: %s", type.c_str(), j.name.c_str(),
                        (long long)j.qw.rows, (long long)j.qw.cols, rad_strerror(s));
                return 2;
            }
        } else {
            j.qw.rank = 1;
            j.qw.shape[0] = dim;
            j.qw.rows = 1;
            j.qw.cols = dim;
            j.enc = rad_enc_plain(RAD_F32);
        }
    }
    int64_t total = 0;
    for (const Job& j : jobs) {
        int64_t b = 0;
        for (int k = 0; k < j.enc.n_planes; ++k) b += rad_enc_plane_bytes(&j.enc.plane[k], j.qw.rows, j.qw.cols);
        total += b;
        if (plan_only)
            std::printf("%-34s %-30s [%lld, %lld] scale %-12g -> %-40s %11lld bytes\n", j.name.c_str(),
                        j.src.c_str(), (long long)j.qw.rows, (long long)j.qw.cols, (double)j.scale,
                        enc_text(j.enc).c_str(), (long long)b);
    }
    if (plan_only) {
        std::printf("plan: %zu entries, %lld bytes of planes\n", jobs.size(), (long long)total);
        return 0;
    }

    /* ---- the container: a drafter container of its own, or (--into) the model container extended
     * in place: its entries kept where they are (add_existing), its metadata, profile and vocab
     * written again with the head's keys, the head's planes past its end, the header last. */
    RadWriter w;
    if (into) {
        for (int64_t i = 0; i < f.meta_count(); ++i)
            if (std::string(f.str(f.meta_at(i).key)).rfind("draft.", 0) == 0) {
                RAD_ERR("--into: %s already carries a drafter (its '%s' key)", in.c_str(),
                        f.str(f.meta_at(i).key));
                return 2;
            }
        for (const Job& j : jobs)
            if (f.find(j.name)) {
                RAD_ERR("--into: %s already holds '%s'", in.c_str(), j.name.c_str());
                return 2;
            }
        RAD_TRY(w.begin_append(in.c_str(), f));
        const RadFileHeader& h = f.header();
        w.set_arch(t_arch);
        w.set_model_name(t_name);
        w.set_quant(f.str(h.quant));
        w.set_recipe(f.str(h.recipe));
        w.set_created_by(std::string(f.str(h.created_by)) + "; EAGLE head appended by rad-drafter");
        for (int64_t i = 0; i < f.meta_count(); ++i) {
            const RadFileKV& kv = f.meta_at(i);
            const char* key = f.str(kv.key);
            if (kv.type == RAD_P_INT) w.meta_i(key, kv.v.i);
            else if (kv.type == RAD_KV_F64) w.meta_f(key, kv.v.f);
            else w.meta_s(key, f.str(kv.v.s));
        }
        for (int64_t i = 0; i < f.profile_count(); ++i) {
            const RadFileProfile& pr = f.profile()[i];
            w.add_profile(pr.layer, pr.expert, pr.share);
        }
        struct Sink : StringSink {
            RadWriter& writer;
            explicit Sink(RadWriter& x) : writer(x) {}
            rad_stroff intern(std::string_view v) override { return writer.intern_string(v); }
        } sink(w);
        for (int aux = 0; aux < 2; ++aux) {
            const VocabSection section = aux ? f.aux_vocab() : f.vocab();
            if (!section) continue;
            VocabBuild vb;
            std::vector<uint8_t> blob;
            if (vocab_deserialize(f.base(), (uint64_t)f.size(), section.h, vb) < 0 ||
                vocab_serialize(vb, sink, 0, blob) < 0 ||
                (aux ? w.set_aux_vocab_section(blob.data(), (int64_t)blob.size())
                     : w.set_vocab_section(blob.data(), (int64_t)blob.size())) < 0) {
                RAD_ERR("--into: the container's %svocabulary could not be written again",
                        aux ? "auxiliary " : "");
                w.abort();
                return 1;
            }
        }
        for (int64_t i = 0; i < f.entry_count(); ++i) {
            const RadFileEntry& e = f.entry(i);
            RadWriter::Weight ww;
            ww.name = f.str(e.name);
            ww.quantizer = f.str(e.quantizer);
            ww.options = f.str(e.options);
            ww.enc = f.encoding(e);
            ww.rank = e.rank;
            for (uint32_t k = 0; k < RAD_MAX_RANK; ++k) ww.shape[k] = e.shape[k];
            ww.layer = e.layer;
            ww.expert = e.expert;
            ww.slot = e.slot;
            if (w.add_existing(ww, f, e) < 0) {
                RAD_ERR("--into: '%s' could not be kept in place", ww.name.c_str());
                w.abort();
                return 1;
            }
        }
    } else {
        RAD_TRY(w.begin(out.c_str()));
        w.set_arch(t_arch);
        w.set_model_name(t_name + " (EAGLE drafter)");
        w.set_quant("drafter");
        w.set_recipe("*  ggml  type=" + type + "\n");
        w.set_created_by("rad-drafter");
    }
    w.meta_s("draft.method", "eagle");
    w.meta_s("draft.architectures", "EagleMistralForCausalLM");
    w.meta_s("drafter.target_arch", t_arch);
    w.meta_s("drafter.target", t_name);
    w.meta_i("drafter.target_n_embd", t_embd);
    w.meta_i("drafter.target_n_vocab", t_vocab);
    w.meta_i("drafter.target_n_layers", t_layers);
    if (!source.empty()) w.meta_s("drafter.source", source);
    /* params.json under draft., objects flattened with dots (draft.yarn.factor). */
    std::vector<std::pair<std::string, const Json*>> stack{ { "draft", &p } };
    while (!stack.empty()) {
        auto [pre, v] = stack.back();
        stack.pop_back();
        for (auto it = v->begin(); it != v->end(); ++it) {
            const Json& x = it.value();
            const std::string key = pre + "." + it.key();
            if (x.is_object()) stack.push_back({ key, &x });
            else if (x.is_number_integer() || x.is_number_unsigned()) w.meta_i(key, x.get<int64_t>());
            else if (x.is_number()) w.meta_f(key, x.get<double>());
            else if (x.is_boolean()) w.meta_i(key, x.get<bool>() ? 1 : 0);
            else if (x.is_string()) w.meta_s(key, x.get<std::string>());
            else if (x.is_null()) w.meta_s(key, "null");
        }
    }
    for (Job& j : jobs) {
        RadWriter::Weight ww;
        ww.name = j.name;
        ww.quantizer = j.linear ? "ggml" : "";
        ww.options = j.linear ? "type=" + type : "";
        ww.enc = j.enc;
        ww.rank = j.qw.rank;
        for (uint32_t k = 0; k < RAD_MAX_RANK; ++k) ww.shape[k] = j.qw.shape[k];
        ww.layer = j.layer;
        ww.expert = -1;
        ww.slot = 0;
        j.idx = w.add_weight(ww);
        if (j.idx < 0) {
            RAD_ERR("'%s' could not be added (%lld)", j.name.c_str(), (long long)j.idx);
            w.abort();
            return 1;
        }
    }
    /* An append writes past the old end directly; only a new container is sealed. */
    if (!into && w.seal() < 0) {
        RAD_ERR("the container's layout could not be sealed");
        w.abort();
        return 1;
    }
    float lut[256];
    for (int i = 0; i < 256; ++i) lut[i] = e4m3((uint8_t)i);
    int64_t written = 0;
    for (Job& j : jobs) {
        if (!j.linear) {
            std::vector<float> v((size_t)dim);
            for (int64_t i = 0; i < dim; ++i) v[(size_t)i] = bf16f(j.t->data + 2 * i);
            if (w.write_plane(j.idx, 0, 0, v.data(), dim * 4) < 0) { w.abort(); return 1; }
            written += dim * 4;
            std::printf("  %-34s %-30s bf16 [%lld] -> f32\n", j.name.c_str(), j.src.c_str(), (long long)dim);
            continue;
        }
        const int64_t C = j.qw.cols;
        double num2 = 0, den2 = 0;
        QuantIo io;
        io.read = [&](int64_t r0, int64_t n, float* o, std::string*) {
            const int64_t W = j.t->shape[1], R1 = j.t->shape[0];
            for (int64_t r = 0; r < n; ++r) {
                const int64_t row = r0 + r;
                const bool second = j.t2 && row >= R1;
                const uint8_t* s = (second ? j.t2->data + (row - R1) * W : j.t->data + row * W) + j.col0;
                const float sc = second ? j.scale2 : j.scale;
                for (int64_t i = 0; i < C; ++i) o[r * C + i] = lut[s[i]] * sc;
            }
            return RAD_OK;
        };
        io.write = [&](int k, int64_t off, const void* data, int64_t bytes) {
            return w.write_plane(j.idx, k, off, data, bytes);
        };
        std::vector<float> dec;
        io.band = [&](int64_t, int64_t n, const float* ref, const void* const* pd) {
            EncodedView v;
            std::string why;
            enc_view(j.enc, n, C, pd, &v);
            dec.resize((size_t)(n * C));
            if (enc_decode_rows(v, 0, n, dec.data(), &why) != RAD_OK) return;
            for (int64_t i = 0; i < n * C; ++i) {
                const double d = (double)ref[(size_t)i] - dec[(size_t)i];
                num2 += d * d;
                den2 += (double)ref[(size_t)i] * ref[(size_t)i];
            }
        };
        std::string why;
        if (quantise_weight(*c.q, c.params.data(), (int)c.params.size(), j.qw, j.enc, kQuantBandBytes,
                            io, &why) != RAD_OK) {
            RAD_ERR("'%s': %s", j.name.c_str(), why.c_str());
            w.abort();
            return 1;
        }
        int64_t b = 0;
        for (int k = 0; k < j.enc.n_planes; ++k) b += w.plane_bytes(j.idx, k);
        written += b;
        std::printf("  %-34s %-30s fp8 x %-10g [%lld, %lld] -> %s, %lld bytes, rel %.3e\n",
                    j.name.c_str(), j.src.c_str(), (double)j.scale, (long long)j.qw.rows,
                    (long long)C, enc_text(j.enc).c_str(), (long long)b,
                    den2 > 0 ? std::sqrt(num2 / den2) : -1.0);
    }
    if (w.finish() < 0) {
        RAD_ERR("the container could not be finished");
        return 1;
    }
    std::printf("rad-drafter: %s: %zu entries, %lld bytes of planes, for %s (%s)\n",
                into ? in.c_str() : out.c_str(),
                jobs.size(), (long long)written, t_name.c_str(), t_arch.c_str());
    return 0;
}
