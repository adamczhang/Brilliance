/* ppc_parity_test.cpp -- what each feature does in one process and with one process per card.
 *
 * Brilliance. One process per card exists only to give Windows more pinned memory, so a model that
 * serves in one process must serve the same under it. Each case here starts the real binary twice
 * on the host backend over a tiny model (tests/tiny_model.h), once in one process and once with
 * --process-per-card, asks both the same and holds the pair to one expectation:
 *
 *   Refused   one process serves it; the job says the refusal's own words (core/ppc/refusals.h)
 *   Differs   both serve and the answers are not the same: a gap no refusal names
 *   Equal     both serve and every answer is the same
 *
 * A stage that closes a gap changes that one word to Equal, and deletes the refusal's row in
 * refusals.cpp and in tests/ppc_refusals_test.cpp. Refusals no tiny model can show are listed in
 * kNoCase with the reason; the coverage case holds the two lists to the table. What the job carries
 * already is compared in engine_e2e_test.cpp (tp 2 and 4: greedy, sampled, a prefix hit, logprobs,
 * two requests at once). */
#include "decision_e2e.h"
#include "gguf_writer.h"
#include "mm/media.h"
#include "ppc/refusals.h"
#if defined(_WIN32)
#include "httplib.h"
#endif
#include "server/oai.h"

#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <thread>

using namespace rad::ppc;
using decision_e2e::Call;
using decision_e2e::json;
using decision_e2e::tail;

namespace {

/* The features with a case below, by the refusal table's ids. */
const std::set<std::string> kCases = {
    "generator-adapters", "mailbox-sections-off", "model-placement", "p2p-on",
};
const std::map<std::string, const char*> kNoCase = {
    { "pipeline-prototype", "the one architecture that hands its rows on needs cards; its refusal is held below" },
};

#if defined(_WIN32)

enum class Ppc { Refused, Differs, Equal };

/* One start: whether it served, what it answered, and its log (every rank's, for a job). */
struct Run {
    bool served = false;
    std::string said, log;
};
using Runner = std::function<Run(bool ppc)>;

const char* const kOperatorAuth = "Authorization: Bearer parity-operator\r\n";
const char* const kOperatorEnv = "RAD_PARITY_KEY=parity-operator";

std::vector<std::string> plus(std::vector<std::string> a, const std::vector<std::string>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

/* Never a card, whichever build this is, and never the real hub: a server that looks for a control
 * vector would ask it. Port 9 answers nothing, and the cache is the test's own. A job's rank processes
 * hold one host device each. */
std::vector<std::string> child_env(bool ppc, int tp, const std::string& base) {
    std::vector<std::string> e = { "BRILLIANCE_DEVICE=host", "HIP_VISIBLE_DEVICES=-1", kOperatorEnv,
                                   "HF_ENDPOINT=http://127.0.0.1:9",
                                   "BRILLIANCE_HF_CACHE=" + radtest::tmp_path("parity-hf") };
    if (ppc) e.push_back("BRILLIANCE_PPC_LOG=" + base);
    else e.push_back("RADIANCE_HOST_DEVICES=" + std::to_string(tp));
    return e;
}

std::string log_base() {
    static int n = 0;
    return radtest::tmp_path("parity" + std::to_string(n++) + ".log");
}

std::string rank_logs(const std::string& base, int tp) {
    std::string out;
    for (int r = 0; r < tp; ++r) out += tiny::read_text(base + ".rank" + std::to_string(r) + ".log");
    return out;
}

json post(int port, const std::string& path, const json& body, int* status = nullptr) {
    Call c;
    c.headers = kOperatorAuth;
    std::string out;
    const int st = c.send(port, "POST", path, body.dump()) ? c.read(&out) : -1;
    if (status) *status = st;
    return json::parse(out, nullptr, false);
}

std::string words(uint64_t seed, size_t n) {
    static const char* const w[] = { "the ", "cat ", "sat ", "on ", "under ", "a ", "river ", "stone " };
    tiny::Rng r(seed);
    std::string s;
    while (s.size() < n) s += w[r.next() % 8];
    s.resize(n);
    return s;
}

/* A greedy (or seeded) reply as its token ids, and of a drafting model the steps it took and the
 * drafts proposed and accepted; the error's status and body otherwise. `top_k` 0: unrestricted. */
int64_t g_drafted = 0, g_accepted = 0;   /* over every reply */
std::string reply(int port, const std::string& prompt, int n, const std::string& model = "",
                  double temp = 0.0, int top_k = 0) {
    json b = { { "prompt", tiny::byte_ids(prompt) }, { "n_predict", n }, { "temperature", temp },
               { "ignore_eos", true }, { "return_tokens", true } };
    if (temp > 0) b["seed"] = 7;
    if (top_k > 0) b["top_k"] = top_k;
    if (!model.empty()) b["model"] = model;
    int st = 0;
    const json r = post(port, "/completion", b, &st);
    if (st != 200 || !r.is_object() || !r.contains("tokens"))
        return "status " + std::to_string(st) + " " + (r.is_discarded() ? "without JSON" : r.dump()) + "\n";
    std::string s = r["tokens"].dump();
    if (r.contains("timings") && r["timings"].contains("draft_n")) {
        const json& t = r["timings"];
        g_drafted += t["draft_n"].get<int64_t>();
        g_accepted += t["draft_n_accepted"].get<int64_t>();
        s += " steps " + t["draft_steps"].dump() + ", drafted " + t["draft_n"].dump() + ", accepted " +
             t["draft_n_accepted"].dump();
    }
    return s + "\n";
}

/* What most cases ask: a prompt, the prompt extended (a prefix hit), the first again, a sampled
 * reply, and text that repeats itself (prompt lookup's case). */
std::string replies(int port) {
    const std::string p = words(3, 150);
    return reply(port, p, 16) + reply(port, p + words(4, 40), 16) + reply(port, p, 16) +
           reply(port, words(5, 60), 12, "", 0.8) + reply(port, "one two three one two three one two", 24);
}

/* The same of a model that drafts, with sampled replies whose candidates are few enough for the
 * narrow merge, and it must have drafted. */
std::string drafted_replies(int port) {
    const int64_t before = g_drafted;
    std::string s = replies(port);
    s += reply(port, words(3, 150), 32, "", 0.8, 20) + reply(port, words(7, 90), 32, "", 1.0, 8);
    CHECK(g_drafted > before);
    return s;
}

/* Replies without their step counts. */
std::string tokens_only(std::string s) {
    for (size_t at; (at = s.find(" steps ")) != std::string::npos;) s.erase(at, s.find('\n', at) - at);
    return s;
}

const std::string& world_corpus();

/* A server of `model` over `tp` cards: started, asked, stopped. */
Runner served(const std::string& model, int tp, const std::vector<std::string>& args,
              const std::function<std::string(int port)>& ask,
              const std::vector<std::string>& env = {}, int host_vram_mib = 512) {
    return [=](bool ppc) {
        Run r;
        const std::string base = log_base();
        decision_e2e::Server s;
        s.host_vram_mib = host_vram_mib;
        s.quiet = ppc;
        std::vector<std::string> a = plus({ "--tp", std::to_string(tp), "--max-num-seqs", "2" }, args);
        if (ppc) a.push_back("--process-per-card");
        r.served = s.start(model, a, plus(child_env(ppc, tp, base), env));
        if (r.served) {
            r.said = ask(s.port);
            CHECK_EQ(s.stop(), 0);
        } else {
            const int st = s.wait_exit(60);
            CHECK(st != 0);
            CHECK(st != 124);
        }
        r.log = s.output() + rank_logs(base, tp);
        return r;
    };
}

/* A run that serves nobody and leaves files (KL, calibration, diagnosis). `args` and `read` are given
 * a directory of the run's own; `read` says what the files hold. */
Runner finished(const std::string& model, int tp,
                const std::function<std::vector<std::string>(const std::string& dir)>& args,
                const std::function<std::string(const std::string& dir)>& read) {
    return [=](bool ppc) {
        Run r;
        tiny::TempDir d("parity_out");
        const std::string base = log_base();
        std::vector<std::string> a = plus({ "--tp", std::to_string(tp) }, args(d.path));
        if (ppc) a.push_back("--process-per-card");
        const int st = tiny::run(decision_e2e::engine_argv(model, a),
                                 decision_e2e::engine_env(child_env(ppc, tp, base), 512), &r.log, 180);
        CHECK(st != 124);
        r.served = st == 0;
        if (r.served) r.said = read(d.path);
        r.log += rank_logs(base, tp);
        return r;
    };
}

std::string file_line(const std::string& name, const std::string& bytes) {
    return name + " " + std::to_string(bytes.size()) + " " +
           decision_e2e::hex16(decision_e2e::fnv1a_bytes(bytes)) + "\n";
}

/* The KL reference of the corpus. */
Runner kl_recording(const std::string& model, int tp) {
    return finished(model, tp, [](const std::string& dir) {
        return std::vector<std::string>{ "--max-num-seqs", "1", "--kld-corpus", world_corpus(),
                                         "--kld-record", dir + "/out" };
    }, [](const std::string& dir) {
        std::string s;
        for (const char* f : { "tokens.i32", "logp.f16", "rows.f32" }) {
            const std::string bytes = tiny::read_text(dir + "/out/" + f);
            CHECK(!bytes.empty());
            s += file_line(f, bytes);
        }
        return s;
    });
}

/* What a server gave as its errors, which may lie far above the end of its log. */
std::string errors_in(const std::string& log) {
    std::string out;
    for (size_t at = 0; at < log.size();) {
        const size_t nl = std::min(log.find('\n', at), log.size());
        if (log[at] == 'E' && nl > at + 1 && (log[at + 1] == ' ' || log[at + 1] == '['))
            out += "      " + log.substr(at, nl - at) + "\n";
        at = nl + 1;
    }
    return out;
}

/* What the startup report of `model` says the fleet was asked for: "needs 1.00 MiB, could use 2.00 MiB". */
std::string claim_in(const std::string& log, const std::string& model) {
    std::string text;
    for (size_t at = 0; at < log.size();) {
        const size_t nl = std::min(log.find('\n', at), log.size());
        const std::string line = log.substr(at, nl - at);
        const size_t tag = line.find("] ");
        if (line.rfind("I[" + model, 0) == 0 && tag != std::string::npos) text += line.substr(tag + 1);
        at = nl + 1;
    }
    const std::string said = "granted by the fleet: ";
    std::string squeezed;
    for (char c : text)
        if (c != '\r' && (c != ' ' || squeezed.empty() || squeezed.back() != ' ')) squeezed += c;
    const size_t at = squeezed.find(said);
    if (at == std::string::npos) return "";
    std::istringstream words(squeezed.substr(at + said.size()));
    std::string out, w;
    for (int n = 0; n < 7 && words >> w; ++n) out += (n ? " " : "") + w;
    return out;
}

/* The job's run is returned for what its log must say besides. */
Run check(const std::string& id, Ppc today, const std::string& refusal, const Runner& run) {
    if (!id.empty()) CHECK(kCases.count(id));
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const Run one = run(false);
    const auto t1 = Clock::now();
    const bool ok = one.served && !one.said.empty() && !has(one.said, "status ");
    if (!ok)
        fprintf(stderr, "    one process does not serve it:\n%s\n%s%s\n", one.said.c_str(),
                errors_in(one.log).c_str(), tail(one.log, 60).c_str());
    CHECK(ok);
    const Run job = run(true);
    fprintf(stderr, "    one process %.1f s, the job %.1f s\n", std::chrono::duration<double>(t1 - t0).count(),
            std::chrono::duration<double>(Clock::now() - t1).count());
    const char* got = !job.served ? "Refused" : job.said == one.said ? "Equal" : "Differs";
    const char* want = today == Ppc::Refused ? "Refused" : today == Ppc::Equal ? "Equal" : "Differs";
    const bool named = today != Ppc::Refused || has(job.log, refusal);
    if (std::string(got) != want || !named)
        fprintf(stderr, "    %s: expected %s, and it is %s%s\n    one process: %s\n    the job:     %s\n%s%s\n",
                id.c_str(), want, got, named ? "" : " without the table's words", one.said.c_str(),
                job.said.c_str(), errors_in(job.log).c_str(), tail(job.log, 40).c_str());
    CHECK_EQ(std::string(got), std::string(want));
    CHECK(named);
    return job;
}

/* ------------------------------------------------------------------ the models */

struct World {
    tiny::TempDir dir{ "parity", std::getenv("RAD_E2E_KEEP") != nullptr };
    std::string qwen, experts, padded, tree, base, block, readout, mica, by_name, corpus, lora, lora2, looks;
    std::string vectors[2];
    bool ok = false;

    bool convert(const std::vector<std::string>& args) {
        std::string log;
        const int st = tiny::run(plus({ RAD_E2E_CONVERT }, args), decision_e2e::engine_env(), &log, 300);
        if (st != 0) fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(log).c_str());
        return st == 0;
    }
    bool make(std::string* path, const char* name) {
        *path = dir / name;
        return ::mkdir(path->c_str(), 0755) == 0;
    }

    World() {
        if (!dir.ok()) return;
        tiny::Qwen35 q;
        q.branch = 0.33f;   /* its replies repeat, so prompt lookup finds drafts */
        if (!make(&qwen, "qwen35") || !tiny::write_qwen35(qwen, q)) return;
        lora = dir / "adapter";
        if (!tiny::write_lora(lora, qwen, { "q_proj", "v_proj", "gate_proj", "down_proj" }, 8, 16.0, 21,
                              0.5f)) return;
        lora2 = dir / "adapter2";
        if (!tiny::write_lora(lora2, qwen, { "q_proj", "gate_proj" }, 4, 8.0, 22, 0.8f)) return;

        /* Two control vectors for `qwen`: one direction for each layer above the first. */
        for (int v = 0; v < 2; ++v) {
            std::vector<ggufw::GKv> kv = { { "general.architecture", 8, 0.0, { "controlvector" } } };
            std::vector<ggufw::GTensor> ts;
            tiny::Rng r(60 + v);
            for (int64_t l = 1; l < q.layers; ++l) {
                std::vector<float> d((size_t)q.hidden);
                float n = 0;
                for (float& x : d) {
                    x = (float)(r.next() % 2001) / 1000.0f - 1.0f;
                    n += x * x;
                }
                for (float& x : d) x /= std::sqrt(n);
                std::vector<uint8_t> bytes(d.size() * sizeof(float));
                std::memcpy(bytes.data(), d.data(), bytes.size());
                ts.push_back({ "direction." + std::to_string(l), 0, { (uint64_t)q.hidden }, bytes });
            }
            vectors[v] = dir / ("vector" + std::to_string(v) + ".gguf");
            if (!ggufw::write_gguf(vectors[v], kv, ts)) return;
        }

        /* `padded`: 20 rows of the head are padding, all on the second card, which alone declares
         * the op that blanks them. The other expert models have none. */
        tiny::Inkling2 e;
        e.vocab = 320;
        e.route_bias = 2.0f;
        e.head = 1.0f;
        if (!make(&padded, "padded") || !tiny::write_inkling2(padded, e)) return;
        e.vocab_real = 320;
        if (!make(&experts, "experts") || !tiny::write_inkling2(experts, e)) return;

        tiny::Gemma4 g;
        g.layers = 6;
        g.interval = 6;
        g.hidden = 256;
        g.ffn = 512;
        g.heads = 2;
        g.head_dim = 128;
        g.global_head_dim = 256;
        g.window = 64;
        std::string gemma, drafter;
        if (!make(&gemma, "gemma") || !tiny::write_gemma4(gemma, g) || !make(&drafter, "drafter") ||
            !tiny::write_dflash2(drafter, {})) return;
        tree = dir / "tree.rad";
        if (!convert({ gemma, "--draft-model", drafter, "-o", tree, "--recipe",
                       RAD_E2E_RECIPES "/gemma4-31b-dense-bf16-w4a8-df2.recipe", "--set",
                       "quantization_config.quant_method=compressed-tensors", "--kernels", "libref" }))
            return;

        /* `base`: a Qwen 3.5 wide enough for four cards and for the delta net's window of a deep draft.
         * `block`: it with a block drafter (DFlash2, a chain here) whose walk can be coupled to the
         * target's draws. The drafter's linears and head are at int8, as in the tree's container. */
        std::string chain;
        tiny::Qwen35 dq;
        dq.layers = 6;
        dq.hidden = 256;
        dq.ffn = 512;
        dq.head_dim = 64;
        dq.lin_k_heads = dq.lin_v_heads = 4;
        dq.lin_k_dim = dq.lin_v_dim = 64;
        dq.branch = 0.33f;
        dq.favoured = 6.0f;
        tiny::DFlash2 native;
        native.speculators = false;
        native.kv_heads = 4;
        native.head_dim = 128;
        block = dir / "block.rad";
        const std::string i8 = " rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n";
        std::string rules = "dflash.draft_head.weight rtn codes=i8 group=128 scale=f16 clamp=sym\n"
                            "dflash.fc.weight" + i8;
        for (const char* w : { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_up", "ffn_down" })
            rules += std::string("dflash.blk.*.") + w + ".weight" + i8;
        if (!make(&base, "base") || !tiny::write_qwen35(base, dq) || !make(&chain, "chain") ||
            !tiny::write_dflash2(chain, native) || !tiny::write_text(dir / "block.recipe", rules) ||
            !convert({ base, "--draft-model", chain, "-o", block, "--recipe", dir / "block.recipe",
                       "--kernels", "libref" }))
            return;

        /* A 255-code readout, the program kind that pools a row instead of sampling one
         * (readout_decision_test.cpp has the full release). */
        std::string rd;
        tiny::Qwen35 rq;
        rq.seed = 11;
        rq.layers = 6;
        tiny::Rng rng(311);
        json codes = json::array();
        for (char c = 'A'; c <= 'Z'; ++c) codes.push_back(std::string(1, c));
        for (char a = 'A'; codes.size() < 255; ++a)
            for (char b = 'A'; b <= 'Z' && codes.size() < 255; ++b) codes.push_back(std::string{ a, b });
        const json dc = { { "format_version", 1 }, { "attention_mode", "noncausal_full_attention" },
                          { "pooling", "last" }, { "prompt_format", "quick-empty-think-medium-v1" },
                          { "codes", codes }, { "temperature", 0.8 }, { "model_name", "glide-tiny" } };
        readout = dir / "readout.rad";
        if (!make(&rd, "readout") || !tiny::write_qwen35(rd, rq) ||
            !tiny::write_safetensors(rd + "/readout.safetensors",
                                     { tiny::linear("weight", 255, rq.hidden, rng, 4.0f) }) ||
            !tiny::write_text(rd + "/decision_config.json", dc.dump(2)) ||
            !convert({ rd, "-o", readout, "--arch", "readout", "--set", "decision.type=readout" })) return;

        /* Mica reads the logits of the tokens `A` and `B`. Its tokenizer here gives `B` an id in
         * the second card's half of the vocabulary (160 of 320 rows each). */
        std::string mk;
        if (!make(&mk, "mica") || !tiny::write_qwen35(mk, q)) return;
        json tok = json::parse(tiny::read_text(mk + "/tokenizer.json"), nullptr, false);
        if (!tok.is_object()) return;
        json& vocab = tok["model"]["vocab"];
        std::swap(vocab[tiny::byte_symbol('B')], vocab[tiny::byte_symbol(200)]);
        mica = dir / "mica.rad";
        if (!tiny::write_text(mk + "/tokenizer.json", tok.dump()) ||
            !convert({ mk, "-o", mica, "--set", "decision.type=mica" })) return;

        /* A container with the file name the bound launch looks for, and nothing else of it. */
        by_name = dir / "deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad";
        if (!convert({ qwen, "-o", by_name })) return;

        if (!make(&looks, "looks") || !tiny::write_qwen3vl(looks, {})) return;

        corpus = dir / "corpus.jsonl";
        std::string docs;
        for (int i = 0; i < 2; ++i)
            docs += json{ { "prompt", words(20 + i, 130) }, { "source", "d" + std::to_string(i) } }.dump() + "\n";
        ok = tiny::write_text(corpus, docs);
    }
};
World& world() {
    static World w;
    return w;
}
const std::string& world_corpus() { return world().corpus; }

/* 150 MiB of experts, 75 a card of two: past what a 160 MiB card holds beside its cache. Made for the
 * cases that stream them; empty if it could not be written. */
const std::string& big_experts() {
    static const std::string path = [] {
        tiny::Inkling2 e;
        e.vocab = e.vocab_real = 320;
        e.route_bias = 2.0f;
        e.head = 1.0f;
        e.heads = 8;      /* over two cards and over four */
        e.kv_heads = 4;
        e.experts = 32;
        e.ffn = 512;
        std::string p;
        return world().make(&p, "big_experts") && tiny::write_inkling2(p, e) ? p : std::string();
    }();
    return path;
}

/* The tiny model whose plugin sizes its activation arena at smaller steps, so that the arena lends
 * too. Its experts are made large enough that a card does not hold them all. */
const std::string& arena_experts() {
    static const std::string path = [] {
        tiny::NemoChonk e;
        e.experts = 256;
        e.expert_ff = 1024;
        std::string p;
        return world().make(&p, "arena_experts") && tiny::write_nemochonk(p, e) ? p : std::string();
    }();
    return path;
}

/* The tiny Qwen-Image pipeline as a container, and an adapter for it: a generator, whose passes a
 * driver stages in place of the scheduler. Empty if it could not be made. */
struct Pictures { std::string model, adapter; };
const Pictures& pictures() {
    static const Pictures p = [] {
        World& w = world();
        Pictures out;
        std::string source;
        tiny::QwenImage shape;
        shape.te_hidden = 128;
        shape.te_head_dim = 32;
        shape.te_ffn = 256;
        const std::string rad = w.dir / "pictures.rad", adapter = w.dir / "pictures.safetensors";
        tiny::Rng rng(81);
        const std::string key = "transformer.transformer_blocks.0.attn.to_q";
        if (w.make(&source, "pictures") && tiny::write_qwen_image(source, shape) &&
            w.convert({ source, "-o", rad }) &&
            tiny::write_safetensors(adapter, {
                tiny::noise(key + ".lora_A.weight", { 1, 128 }, rng, 1.0f, 0, "F32"),
                tiny::noise(key + ".lora_B.weight", { 128, 1 }, rng, 1.0f, 0, "F32") }))
            out = { rad, adapter };
        return out;
    }();
    return p;
}
const std::vector<std::string> kPictureArgs = { "--image-gen-max-pixels", "4096" };

/* Pictures as their files' bytes: one conditioning, guidance with a second, and two at once from one
 * request. */
std::string picture_replies(int port) {
    std::string s;
    for (int k = 0; k < 3; ++k) {
        json q = { { "prompt", "a red cat on a blue mat" }, { "size", "64x64" }, { "seed", 7 + k },
                   { "num_inference_steps", 3 }, { "output_format", "png" },
                   { "response_format", "b64_json" }, { "true_cfg_scale", k == 1 ? 3.0 : 1.0 } };
        if (k == 1) q["negative_prompt"] = "a dark river";
        if (k == 2) q["n"] = 2;
        int st = 0;
        const json r = post(port, "/v1/images/generations", q, &st);
        if (st != 200 || !r.is_object() || !r.contains("data"))
            return "status " + std::to_string(st) + " " + (r.is_discarded() ? "without JSON" : r.dump());
        CHECK_EQ(r["data"].size(), (size_t)(k == 2 ? 2 : 1));
        for (const json& d : r["data"]) {
            const std::string png = d.value("b64_json", std::string());
            CHECK(png.size() > 100);
            s += file_line("picture", png);
        }
    }
    return s;
}

/* What each rank's log of a job says it moved (Engine::ppc_log_moves). */
struct LoggedMoves {
    unsigned long long to_card = 0, off_card = 0, offers = 0, fills = 0, back = 0;
    long long held = 0;
    bool said = false;
};
LoggedMoves logged_moves(const std::string& log, int rank) {
    LoggedMoves m;
    const size_t at = log.find("rank " + std::to_string(rank) + " moved experts: ");
    if (at == std::string::npos) return m;
    int r = 0;
    m.said = std::sscanf(log.c_str() + at,
                         "rank %d moved experts: %llu to the card, %llu off it; the cache's loan: %llu "
                         "offers, at most %lld tokens held, %llu idle fills, taken back %llu times",
                         &r, &m.to_card, &m.off_card, &m.offers, &m.held, &m.fills, &m.back) == 7;
    return m;
}

/* Wide enough for four cards. */
const std::string& wide() {
    static const std::string path = [] {
        tiny::Qwen35 q;
        q.layers = 6;
        q.hidden = 256;
        q.ffn = 512;
        q.head_dim = 64;
        q.lin_k_heads = q.lin_v_heads = 4;
        q.lin_k_dim = q.lin_v_dim = 64;
        q.branch = 0.33f;
        std::string p;
        return world().make(&p, "wide") && tiny::write_qwen35(p, q) ? p : std::string();
    }();
    return path;
}

/* Sparse attention, whose cache can stream; four cards split it evenly. */
const std::string& sparse() {
    static const std::string path = [] {
        tiny::Qwen4Exp q;
        q.head_dim = 64;
        q.branch = 0.33f;
        std::string p;
        return world().make(&p, "sparse") && tiny::write_qwen4exp(p, q) ? p : std::string();
    }();
    return path;
}

/* Three KV heads, which neither two cards nor four can split: at two the first card holds them all,
 * at four the last holds none. */
const std::string& uneven() {
    static const std::string path = [] {
        tiny::Qwen4Exp q;
        q.head_dim = 64;
        q.heads = 6;
        q.kv_heads = 3;
        q.branch = 0.33f;
        std::string p;
        return world().make(&p, "uneven") && tiny::write_qwen4exp(p, q) ? p : std::string();
    }();
    return path;
}

/* An int8 Qwen 3.5 with the release's own serial head, whose 2-bit projection a coupled walk needs; the
 * bf16 build declares no such head. For four cards: at two the int8 build joins the all-reduce to the
 * norm after it, which no host kernel does. Every int8 linear has 128 inputs or more on each card.
 * Empty if it could not be made. */
const std::string& serial() {
    static const std::string path = [] {
        World& w = world();
        tiny::Qwen35 q;
        q.layers = 6;
        q.hidden = 256;
        q.ffn = 512;
        q.heads = 4;
        q.head_dim = 128;   /* the host's gate and quantiser, three operations here, need whole 128s */
        q.lin_k_heads = q.lin_v_heads = 8;
        q.lin_k_dim = q.lin_v_dim = 64;
        q.branch = 0.33f;
        q.mtp = true;
        q.favoured = 6.0f;
        std::string source;
        if (!w.make(&source, "serial") || !tiny::write_qwen35(source, q)) return std::string();
        const std::string i8 = " rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n";
        std::string rules = "mtp.draft_head.weight rtn codes=u2 zero=u8 group=128 scale=f16\n"
                            "output.weight rtn codes=i8 group=128 scale=bf16 clamp=sym\n";
        for (const char* n : { "attn_qg", "attn_k", "attn_v", "attn_output", "ssm_in*", "ssm_out",
                               "ffn_gate_up", "ffn_down" })
            rules += std::string("blk.*.") + n + ".weight" + i8;
        const std::string out = w.dir / "serial.rad";
        return tiny::write_text(w.dir / "serial.recipe", rules) &&
               w.convert({ source, "-o", out, "--recipe", w.dir / "serial.recipe",
                           "--set", "quantization_config.quant_method=w8a8",
                           "--set", "quantization_config.fmt=fwht128", "--kernels", "libref" })
               ? out : std::string();
    }();
    return path;
}

const std::vector<std::string> kNoDraft = { "--num-speculative-tokens", "0" };

#endif

}  /* namespace */

TEST(every_refusal_has_a_case_or_a_reason) {
    std::set<std::string> table, listed = kCases;
    size_t n = 0;
    const Refusal* all = refusals(&n);
    for (size_t i = 0; i < n; ++i) table.insert(all[i].id);
    for (const auto& [id, why] : kNoCase) {
        CHECK(!kCases.count(id));
        CHECK(why && *why);
        listed.insert(id);
    }
    for (const std::string& id : table)
        if (!listed.count(id)) fprintf(stderr, "    no case and no reason: %s\n", id.c_str());
    for (const std::string& id : listed)
        if (!table.count(id)) fprintf(stderr, "    not a refusal any more: %s\n", id.c_str());
    CHECK(table == listed);
}

#if defined(_WIN32)

/* ================================================================== refused by name, or carried */

TEST(tp_1) {
    REQUIRE(world().ok);
    const Run job = check("", Ppc::Equal, "", served(world().qwen, 1, kNoDraft, replies));
    CHECK(has(job.log, "one card is one process, so this one serves it"));
}

/* No kernel library joins more than eight cards, so neither shape serves nine. */
TEST(tp_9) {
    REQUIRE(world().ok);
    const Runner run = served(world().qwen, 9, kNoDraft, replies);
    CHECK(!run(false).served);
    const Run job = run(true);
    CHECK(!job.served);
    CHECK(has(job.log, "a job is tp 2 to 8"));
}

/* The ranks read the container once between them: together the bytes one process reads, and their
 * answers are its answers (core/ppc/load_share.h). A container, not a checkpoint: only a container is
 * swept. */
TEST(one_read_of_the_container) {
    REQUIRE(world().ok);
    for (int tp : { 2, 4 }) {
        std::string alone;
        const Run job = check("", Ppc::Equal, "", [&](bool ppc) {
            const Run r = served(world().block, tp, kNoDraft, replies)(ppc);
            if (!ppc) alone = r.log;
            return r;
        });
        auto amount = [](const std::string& log) {
            const std::string head = "one pass over the container, ";
            const size_t at = log.find(head);
            return at == std::string::npos ? std::string("none")
                                           : log.substr(at + head.size(), log.find(" read in", at) - at - head.size());
        };
        CHECK(amount(alone) != "none");
        CHECK_EQ(amount(job.log), amount(alone));
        long long sum = 0, all = -1;
        int ranks = 0;
        const std::string mine = "this rank read ";
        for (size_t at = 0; (at = job.log.find(mine, at)) != std::string::npos; ++at) {
            long long n = 0, of = 0;
            if (std::sscanf(job.log.c_str() + at, "this rank read %lld of the %lld bytes", &n, &of) != 2) continue;
            CHECK(all < 0 || all == of);
            all = of;
            sum += n;
            ++ranks;
        }
        CHECK_EQ(ranks, tp);
        CHECK_EQ(sum, all);
        if (ranks != tp)
            for (size_t at = 0; (at = job.log.find("load: ", at)) != std::string::npos; ++at)
                fprintf(stderr, "    %s\n", job.log.substr(at, job.log.find('\n', at) - at).c_str());
    }
}

TEST(a_lora_adapter) {
    REQUIRE(world().ok);
    const Run job = check("", Ppc::Equal, "",
          served(world().qwen, 2, plus(kNoDraft, { "--served-model-name", "base", "--lora", "ad=" + world().lora,
                                                   "--operator-key-env", "RAD_PARITY_KEY",
                                                   "--max-loras", "2", "--lora-target-modules",
                                                   "q_proj,v_proj,gate_proj,down_proj" }),
                 [](int port) {
                     const std::string p = words(8, 90);
                     auto ask = [&](const char* path, json body, int want) {
                         int st = 0;
                         const json r = post(port, path, body, &st);
                         CHECK_EQ(st, want);
                         return std::to_string(st) + r.dump() + "\n";
                     };
                     auto load = [&](const char* name, const std::string& dir, int want) {
                         return ask("/v1/load_lora_adapter", { { "lora_name", name }, { "lora_path", dir } }, want);
                     };
                     /* 202 while the last reply's hold is still being let go. */
                     auto unload = [&](const char* name) {
                         int st = 202;
                         for (int i = 0; i < 1000 && st == 202; ++i) {
                             if (i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                             post(port, "/v1/unload_lora_adapter", { { "lora_name", name } }, &st);
                         }
                         CHECK(st == 200 || st == 404);
                         return std::string("unloaded ") + name + "\n";
                     };
                     const std::string plain = reply(port, p, 16, "base");
                     const std::string first = reply(port, p, 16, "base:ad");
                     CHECK(plain != first);
                     /* While it serves: a second adapter, in a slot nothing was in. One statement for each
                      * step: the operands of one expression may run in any order. */
                     std::string s = load("two", world().lora2, 200);
                     const std::string second = reply(port, p, 16, "base:two");
                     CHECK(second != first && second != plain);
                     s += plain + first + second;
                     /* The first one's slot again, after requests that read it. */
                     s += unload("ad");
                     s += load("three", world().lora2, 200);
                     const std::string third = reply(port, p, 16, "base:three");
                     CHECK_EQ(third, second);
                     s += third + unload("two");
                     s += load("none", world().lora + "_missing", 400);   /* with a slot free for it */
                     s += load("ad", world().lora, 200);
                     CHECK_EQ(reply(port, p, 16, "base:ad"), first);
                     CHECK_EQ(reply(port, p, 16, "base"), plain);
                     /* A load while a reply runs. */
                     std::string long_reply;
                     std::thread t([&] { long_reply = reply(port, words(9, 60), 64, "base:ad"); });
                     s += unload("three");
                     s += load("four", world().lora2, 200);
                     t.join();
                     return s + long_reply + reply(port, p, 16, "base:four");
                 }));
    CHECK(has(job.log, "LORA 4"));
}

/* The leader's driver stages every pass; the other processes run it from what it staged. The same with
 * both ranks in one process and their records crossing as bytes. */
TEST(a_generator) {
    REQUIRE(world().ok);
    if (!rad::mm::decoder_available()) SKIP("this build has no image codec");
    REQUIRE(!pictures().model.empty());
    const Runner run = served(pictures().model, 2, kPictureArgs, picture_replies, {}, 2048);
    const Run job = check("", Ppc::Equal, "", run);
    CHECK(has(job.log, "takes the generator's passes"));
    CHECK(has(job.log, "GENPASS"));
    const Run seam = served(pictures().model, 2, kPictureArgs, picture_replies,
                            { "BRILLIANCE_PPC_SEAM=1" }, 2048)(false);
    CHECK(seam.served);
    CHECK_EQ(seam.said, job.said);
}

TEST(a_generators_adapters) {
    REQUIRE(world().ok);
    if (!rad::mm::decoder_available()) SKIP("this build has no image codec");
    REQUIRE(!pictures().model.empty());
    check("generator-adapters", Ppc::Refused, refusal_text(Refuse::GeneratorAdapters),
          served(pictures().model, 2,
                 plus(kPictureArgs, { "--lora", "a=" + pictures().adapter, "--max-loras", "1",
                                      "--max-lora-rank", "1" }),
                 picture_replies, {}, 2048));
}

TEST(a_pooled_program) {
    REQUIRE(world().ok);
    std::ifstream gf(RAD_READOUT_GOLDEN);
    REQUIRE(gf.is_open());
    const json request = json::parse(gf).begin().value()["request"];
    check("", Ppc::Equal, "",
          served(world().readout, 2, {}, [request](int port) {
              int st = 0;
              const json r = post(port, "/v1/systemone", request, &st);
              return st == 200 ? r["answers"].dump() : "status " + std::to_string(st) + r.dump();
          }));
}

TEST(a_kl_recording) {
    REQUIRE(world().ok);
    const Run job = check("", Ppc::Equal, "", kl_recording(world().qwen, 2));
    CHECK(has(job.log, "KEEP "));   /* the second card's columns came from its own process */
}

TEST(a_kl_recording_on_four_cards) {
    REQUIRE(world().ok);
    REQUIRE(!serial().empty());
    check("", Ppc::Equal, "", kl_recording(serial(), 4));
}

/* A model scored against a reference recorded in one process: every position's numbers. */
TEST(a_kl_scoring) {
    REQUIRE(world().ok);
    tiny::TempDir ref("parity_ref");
    std::string log;
    REQUIRE_EQ(tiny::run(decision_e2e::engine_argv(world().qwen, { "--tp", "2", "--max-num-seqs", "1",
                             "--kld-corpus", world().corpus, "--kld-record", ref / "out" }),
                         decision_e2e::engine_env(child_env(false, 2, ""), 512), &log, 180), 0);
    /* Through an adapter, so that the divergence is not zero. */
    check("", Ppc::Equal, "", finished(world().qwen, 2, [&](const std::string& dir) {
        return std::vector<std::string>{ "--max-num-seqs", "1", "--kld-ref", ref / "out", "--kld-out",
                                         dir + "/kld.json", "--lora", "one=" + world().lora,
                                         "--kld-lora", "one" };
    }, [](const std::string& dir) {
        const json rep = json::parse(tiny::read_text(dir + "/kld.json"), nullptr, false);
        const std::string rows = tiny::read_text(dir + "/kld.json.rows");
        CHECK(!rows.empty());
        CHECK(rep.is_object() && rep.contains("all") && rep["all"]["kld"]["mean"].get<double>() > 0.0);
        return file_line("rows", rows) + (rep.is_object() && rep.contains("all") ? rep["all"].dump() : "") + "\n";
    }));
}

/* Each rank records its own layers' inputs and writes their files itself; rank 0's program also records
 * the head's input, an operation of its own. */
TEST(a_calibration) {
    REQUIRE(world().ok);
    check("", Ppc::Equal, "", finished(world().qwen, 2, [](const std::string& dir) {
        CHECK_EQ(::mkdir((dir + "/out").c_str(), 0755), 0);
        return std::vector<std::string>{ "--max-num-seqs", "1", "--max-num-batched-tokens", "512",
                                         "--calib-corpus", world().corpus, "--calib-dir", dir + "/out" };
    }, [](const std::string& dir) {
        std::map<std::string, std::string> files;
        for (const auto& e : std::filesystem::directory_iterator(dir + "/out"))
            files[e.path().filename().string()] = tiny::read_text(e.path().string());
        CHECK(files.size() > 1);
        std::string s;
        for (const auto& [name, bytes] : files) s += file_line(name, bytes);
        return s;
    }));
}

/* Every request's tokens in a part of a diagnosis report. */
void collect_outputs(const json& j, std::string* s) {
    if (j.is_object()) {
        for (const auto& [key, v] : j.items())
            if (key == "outputs" || key == "cached_prompt_tokens") *s += key + " " + v.dump() + "\n";
            else collect_outputs(v, s);
    } else if (j.is_array()) {
        for (const json& v : j) collect_outputs(v, s);
    }
}

TEST(a_diagnosis) {
    REQUIRE(world().ok);
    const std::string corpus = world().dir / "diagnose.jsonl";
    std::string body;
    for (int i = 0; i < 2; ++i)
        body += json{ { "category", "prose" }, { "prompt", words(40 + i, 120) }, { "max_tokens", 8 } }.dump() + "\n";
    REQUIRE(tiny::write_text(corpus, body));
    check("", Ppc::Equal, "", finished(world().qwen, 2, [&](const std::string& dir) {
        return std::vector<std::string>{
            "--diagnose", dir + "/out", "--diagnose-corpus", corpus, "--diagnose-tokens", "8",
            "--diagnose-runs", "1", "--diagnose-concurrency", "1", "--diagnose-prefill", "512",
            "--max-model-len", "1024", "--max-num-seqs", "2", "--max-num-batched-tokens", "256" };
    }, [](const std::string& dir) {
        const json rep = json::parse(tiny::read_text(dir + "/out/diagnose.json"), nullptr, false);
        CHECK(rep.is_object());
        if (!rep.is_object()) return std::string();
        /* The interference point is left out: there a request arrives by the clock. */
        std::string s = "verdict " + rep.value("verdict", "none") + "\n";
        for (const char* k : { "categories", "concurrency", "prefill" })
            if (rep.contains(k)) collect_outputs(rep[k], &s);
        CHECK(has(s, "outputs"));
        return s;
    }));
}

TEST(peer_to_peer_on) {
    REQUIRE(world().ok);
    check("p2p-on", Ppc::Refused, refusal_text(Refuse::P2pLauncher),
          served(world().qwen, 2, plus(kNoDraft, { "--p2p", "on" }), replies));
}

/* A reply with `vector` as the request's control_vector: true, false or a slot's name. Its first line
 * is the text, the second the log probabilities, which a steered row changes even where its text is
 * the plain one. */
std::string steered(int port, const std::string& prompt, const json& vector) {
    int st = 0;
    const json r = post(port, "/v1/completions",
                        { { "prompt", prompt }, { "max_tokens", 16 }, { "temperature", 0.0 },
                          { "ignore_eos", true }, { "logprobs", 3 }, { "control_vector", vector } }, &st);
    if (st != 200 || !r.is_object() || !r.contains("choices"))
        return "status " + std::to_string(st) + " " + (r.is_discarded() ? "" : r.dump()) + "\n";
    const json& c = r["choices"][0];
    return c["text"].dump() + "\n" + c["logprobs"].dump() + "\n";
}
std::string text_of(const std::string& steered_reply) { return steered_reply.substr(0, steered_reply.find('\n')); }

TEST(a_control_vector) {
    REQUIRE(world().ok);
    check("", Ppc::Equal, "",
          served(world().qwen, 2, plus(kNoDraft, { "--control-vector", "off", "--control-vector-file",
                                                   world().vectors[0] }),
                 [](int port) {
                     const std::string p = words(8, 200);
                     const std::string plain = steered(port, p, false), with = steered(port, p, true);
                     CHECK(plain != with);
                     return plain + with + steered(port, p + " and", true) + steered(port, p, false);
                 }));
}

TEST(control_vector_slots) {
    REQUIRE(world().ok);
    const Run job = check("", Ppc::Equal, "",
          served(world().qwen, 2, plus(kNoDraft, { "--control-vector-slots", "2", "--operator-key-env", "RAD_PARITY_KEY" }), [](int port) {
              const std::string p = words(8, 200);
              auto change = [&](const std::string& path, const json& body) {
                  int st = 0;
                  const json r = post(port, "/admin/control-vectors" + path, body, &st);
                  CHECK_EQ(st, 200);
                  return std::to_string(st) + (r.is_object() ? "" : " no listing") + "\n";
              };
              const std::string plain = steered(port, p, false);
              std::string s = plain + change("", { { "name", "one" }, { "path", world().vectors[0] } });
              const std::string one = steered(port, p, "one");
              CHECK(one != plain);
              s += one + change("", { { "name", "two" }, { "path", world().vectors[1] } });
              const std::string two = steered(port, p, "two");
              CHECK(two != one && two != plain);
              /* The slot again at another strength, then with the other vector. */
              s += two + change("/one", { { "strength", 0.25 } });
              const std::string weaker = steered(port, p, "one");
              CHECK(weaker != one);
              s += weaker + change("", { { "name", "one" }, { "path", world().vectors[1] } });
              CHECK_EQ(text_of(steered(port, p, "one")), text_of(two));
              /* Written while a reply runs. */
              std::string running;
              std::thread t([&] { running = reply(port, words(9, 60), 64); });
              s += change("", { { "name", "one" }, { "path", world().vectors[0] } });
              t.join();
              CHECK_EQ(text_of(steered(port, p, "one")), text_of(one));
              CHECK_EQ(text_of(steered(port, p, false)), text_of(plain));
              return s + running;
          }));
    CHECK(has(job.log, "ROWS 5"));
}

TEST(expert_statistics) {
    REQUIRE(world().ok);
    const std::string file = world().dir / "expert-stats.json";
    const Runner serve = served(world().experts, 2, plus(kNoDraft, { "--expert-stats", file }),
                                [](int port) { return reply(port, words(9, 80), 12); });
    check("", Ppc::Equal, "", [&](bool ppc) {
        std::filesystem::remove(file);
        Run r = serve(ppc);
        if (r.served) {
            const json stats = json::parse(tiny::read_text(file), nullptr, false);
            CHECK(stats.is_object() && stats.contains("counts"));
            if (stats.is_object() && stats.contains("counts")) r.said += stats["counts"].dump();
        }
        return r;
    });
}

/* The start compares every operation of every rank, not only the ones the ranks do together, so a
 * model that gives one card an operation of its own is refused. */
TEST(a_model_with_an_operation_on_one_card) {
    REQUIRE(world().ok);
    check("", Ppc::Equal, "",
          served(world().padded, 2, kNoDraft, replies));
}

/* Expert streaming: units move between the card and host memory while it serves, and the cache lends
 * them its idle blocks. Every card moves its own, by the requests all of them serve. */
const std::vector<std::string> kStream = { "--num-speculative-tokens", "0", "--placement", "expert_tiered",
                                           "--max-model-len", "1024", "--max-num-batched-tokens", "256",
                                           "--host-pool-mib", "256" };
const std::vector<std::string> kSmallCard = { "RADIANCE_HOST_VRAM_MIB=160" };

/* The same with a longer cache, so that two long requests fit at once. */
const std::vector<std::string> kLongStream = { "--num-speculative-tokens", "0", "--placement", "expert_tiered",
                                               "--max-model-len", "4096", "--max-num-batched-tokens", "256",
                                               "--host-pool-mib", "256" };

/* Waits until rank 0's cache offers idle blocks (`flex_capacity`) or its experts sit in some
 * (`flex_bytes`), however slow this machine is; `when` names the wait if it gives up. An idle server
 * always comes to the first. It comes to the second without serving only if it has served nothing and
 * the cache offers more slots than the mover keeps free for its swaps (MoverConfig::turnover_floor,
 * 32): the idle fill takes what is above those, so an offer of 32 is never filled, in one process
 * either. After a busy spell the mover keeps more free, and only steps bring that down. */
bool wait_for_loan(int port, const char* what, const std::string& when) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    int st = 0;
    std::string last;
    do {
        Call c;
        c.headers = kOperatorAuth;
        std::string out;
        st = c.send(port, "GET", "/stats", "") ? c.read(&out) : -1;
        if (st != 200) break;
        const json s = json::parse(out, nullptr, false);
        const json e = s.is_object() && s.contains("experts") ? s["experts"] : json();
        if (e.is_object() && e.value(what, 0.0) > 0) return true;
        last = e.dump();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    } while (std::chrono::steady_clock::now() < until);
    fprintf(stderr, "    %s: gave up waiting for experts.%s above 0 (status %d); last /stats experts: %s\n",
            when.c_str(), what, st, last.c_str());
    return false;
}

/* Experts in the cache's idle blocks, then two long requests at once, of about `n` tokens each, that
 * need the blocks back. A second round, with its own prompts so that none is a prefix hit, has the cache
 * lend again; the two slowest cases leave that to the others. */
std::string long_pairs(int port, size_t n, int rounds) {
    std::string said;
    for (int round = 0; round < rounds; ++round) {
        CHECK(wait_for_loan(port, round ? "flex_capacity" : "flex_bytes", "round " + std::to_string(round + 1)));
        std::string a, b;
        std::thread other([&] { b = reply(port, words(40 + 2 * round, n), 24); });
        a = reply(port, words(41 + 2 * round, n - 60), 24);
        other.join();
        said += a + b;
    }
    return said;
}
std::string lent_and_taken_back(int port) { return long_pairs(port, 960, 2); }

/* A job that lent and took back on every rank, and never met the check on an open release. The log's
 * figure for the blocks held is a sample, and only printed. */
Runner lends(const Runner& run, int tp) {
    return [=](bool ppc) {
        const Run r = run(ppc);
        if (!ppc) return r;
        CHECK(!has(r.log, "internal fault"));
        for (int k = 0; k < tp; ++k) {
            const LoggedMoves m = logged_moves(r.log, k);
            const bool ok = m.said && m.to_card > 0 && m.offers > 0 && m.back > 0;
            fprintf(stderr, "    rank %d: %llu to the card, %llu off it, %llu offers, %lld tokens held, "
                            "%llu fills, taken back %llu times\n",
                    k, m.to_card, m.off_card, m.offers, m.held, m.fills, m.back);
            CHECK(ok);
        }
        return r;
    };
}

TEST(streamed_experts_and_the_cache_they_borrow) {
    REQUIRE(world().ok);
    REQUIRE(!big_experts().empty());
    check("", Ppc::Equal, "", served(big_experts(), 2, kStream, replies, kSmallCard));
}

TEST(streamed_experts_through_the_seam) {
    REQUIRE(world().ok);
    REQUIRE(!big_experts().empty());
    const Runner one = served(big_experts(), 2, kStream, replies, kSmallCard);
    const Runner seam = served(big_experts(), 2, kStream, replies, plus(kSmallCard, { "BRILLIANCE_PPC_SEAM=1" }));
    check("", Ppc::Equal, "", [&](bool ppc) { return ppc ? seam(false) : one(false); });
}

TEST(lent_cache_blocks_come_back_under_load) {
    REQUIRE(world().ok);
    REQUIRE(!big_experts().empty());
    check("", Ppc::Equal, "", lends(served(big_experts(), 2, kLongStream, lent_and_taken_back, kSmallCard), 2));
}

TEST(lent_cache_blocks_come_back_under_load_on_four_cards) {
    REQUIRE(world().ok);
    REQUIRE(!big_experts().empty());
    check("", Ppc::Equal, "", lends(served(big_experts(), 4, kStream, [](int port) { return long_pairs(port, 960, 1); },
                                           { "RADIANCE_HOST_VRAM_MIB=120" }), 4));
}

/* The same without virtual memory, as several cards run by default: the planner gives the experts the
 * card first and the cache one full-length sequence, and the cache still lends its idle blocks. Of 8192
 * tokens an idle cache offers 7936, which is 80 slots, ten in each layer's stretch at 768 tokens a slot.
 * A fresh server fills the 48 past the mover's 32, up to token 4640 of the loan, and two prompts of 1900
 * leave the loan less than that, so blocks that hold experts are taken back. */
TEST(lent_cache_blocks_come_back_without_virtual_memory) {
    REQUIRE(world().ok);
    REQUIRE(!big_experts().empty());
    std::vector<std::string> args = kLongStream;
    std::replace(args.begin(), args.end(), std::string("4096"), std::string("8192"));
    const Runner run = lends(served(big_experts(), 2, args, [](int port) { return long_pairs(port, 1900, 1); },
                                    plus(kSmallCard, { "RAD_E2E_HOST_NO_VMEM=1" })), 2);
    check("", Ppc::Equal, "", [&](bool ppc) {
        const Run r = run(ppc);
        CHECK(has(r.log, "this device has no virtual memory management"));
        CHECK(has(r.log, "can be lent out of the KV cache"));
        return r;
    });
}

/* What /stats says of each rank's moves; empty when it did not answer. A rank busy past the leader's
 * wait gives its last figures, marked `fresh: false`: ask again, for up to 20 s. */
json per_rank(int port) {
    json rows = json::array();
    for (int k = 0; k < 100; ++k) {
        Call c;
        c.headers = kOperatorAuth;
        std::string out;
        if (!c.send(port, "GET", "/stats", "") || c.read(&out) != 200) return json::array();
        const json s = json::parse(out, nullptr, false);
        if (!s.is_object() || !s.contains("experts") || !s["experts"].contains("per_rank")) return json::array();
        rows = s["experts"]["per_rank"];
        bool fresh = rows.size() == 2;
        for (const json& r : rows) fresh = fresh && r.value("fresh", false);
        if (fresh) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return rows;
}

/* Start both requests in the same order in the two server layouts. Whichever
 * request is admitted first reserves its whole prompt and sets the batch boundaries. */
bool wait_running(int port, int wanted) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    do {
        Call c;
        c.headers = kOperatorAuth;
        std::string out;
        if (!c.send(port, "GET", "/stats", "") || c.read(&out) != 200) return false;
        const json s = json::parse(out, nullptr, false);
        if (s.is_object() && s.value("running", 0) == wanted) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } while (std::chrono::steady_clock::now() < until);
    return false;
}

/* Every rank tells its own take-backs, in the log and in /stats, and the bytes compared at each one are
 * right: the sizes of the test above, with the ask held until every rank has filled its lent slots. */
TEST(every_card_tells_what_it_gave_back) {
    REQUIRE(world().ok);
    REQUIRE(!big_experts().empty());
    std::vector<std::string> args = kLongStream;
    std::replace(args.begin(), args.end(), std::string("4096"), std::string("8192"));
    // Auto interleave uses elapsed time. A different number of decode-only
    // steps changes which rows share the last prefill batch and can change
    // greedy tokens even in one process. Compare the same mixed schedule.
    args.insert(args.end(), { "--prefill-interleave", "1" });
    const auto ask = [](int port) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        // The idle fill above occupies 48 slots of 48 KiB on each rank. Two equal
        // samples can also mean that a partial fill paused between moves.
        json before;
        bool full = false;
        while (!full && std::chrono::steady_clock::now() < until) {
            before = per_rank(port);
            full = before.size() == 2;
            for (const json& m : before)
                full = full && m.value("fresh", false) && m.value("lent_bytes", 0LL) >= 48 * 48 * 1024;
            if (!full) std::this_thread::sleep_for(std::chrono::milliseconds(400));
        }
        if (!full) fprintf(stderr, "    waiting for both ranks to fill the loan: %s\n", before.dump().c_str());
        CHECK(full);
        CHECK(wait_for_loan(port, "flex_bytes", "round 1"));
        // Only the first prompt reserves its entire length at admission. Use
        // the same prompt first in both layouts and prove they still overlap
        // before comparing both complete greedy continuations.
        std::string a, b;
        std::thread first([&] { a = reply(port, words(41, 2244), 24); });
        const bool admitted = wait_running(port, 1);
        std::thread second([&] { b = reply(port, words(40, 2304), 24); });
        const bool overlap = wait_running(port, 2);
        first.join();
        second.join();
        CHECK(admitted);
        CHECK(overlap);
        const std::string said = a + b;
        const json ranks = per_rank(port);
        CHECK_EQ(ranks.size(), (size_t)2);
        for (size_t k = 0; k < ranks.size(); ++k) {
            fprintf(stderr, "    %s\n", ranks[k].dump().c_str());
            CHECK_EQ(ranks[k].value("rank", -1), (int)k);
            CHECK(ranks[k].value("promotions", 0.0) > 0);
            CHECK(ranks[k].value("loan_changes", 0.0) > 0);
            CHECK(ranks[k].value("loan_recalls_kv", 0.0) > 0);
            CHECK(ranks[k].value("recalled_slots", 0.0) > 0);
            CHECK_EQ(ranks[k].value("lent_stranded", -1.0), 0.0);
        }
        return said;
    };
    const Runner run = served(big_experts(), 2, args, ask,
                              plus(kSmallCard, { "RAD_E2E_HOST_NO_VMEM=1", "BRILLIANCE_LOAN_LOG=2" }));
    check("", Ppc::Equal, "", [&](bool ppc) {
        const Run r = run(ppc);
        int recalls = 0, compared = 0;
        const std::string line = "loan recall bytes: ", still = " weights still read from the slots given back";
        for (size_t at = r.log.find(line); at != std::string::npos; at = r.log.find(line, at + 1)) {
            int stale = -1, torn = -1;
            long long of = 0, moved = 0, unread = -1;
            CHECK_EQ(std::sscanf(r.log.c_str() + at,
                                 "loan recall bytes: %d of %lld lent slots differ from their host copy, %d of "
                                 "%lld moved experts differ from where they were, %lld not read",
                                 &stale, &of, &torn, &moved, &unread), 5);
            CHECK_EQ(stale, 0);
            CHECK_EQ(torn, 0);
            CHECK_EQ(unread, 0ll);
            compared += of > 0;
            ++recalls;
        }
        for (size_t at = r.log.find(still); at != std::string::npos; at = r.log.find(still, at + 1))
            CHECK(at > 1 && r.log[at - 1] == '0' && r.log[at - 2] == ' ');
        CHECK(recalls >= 2);
        CHECK(compared >= 2);
        return r;
    });
}

/* Nothing reads a lent block before writing it: the slots taken back are filled with NaN bytes in both
 * shapes, and each says what one process says without the fill. */
TEST(lent_cache_blocks_come_back_with_nothing_in_them) {
    REQUIRE(world().ok);
    REQUIRE(!big_experts().empty());
    std::vector<std::string> args = kLongStream;
    std::replace(args.begin(), args.end(), std::string("4096"), std::string("8192"));
    const auto ask = [](int port) { return long_pairs(port, 1900, 1); };
    const std::vector<std::string> env = plus(kSmallCard, { "RAD_E2E_HOST_NO_VMEM=1" });
    const Run plain = served(big_experts(), 2, args, ask, env)(false);
    REQUIRE(plain.served);
    REQUIRE(!plain.said.empty());
    CHECK(!has(plain.said, "status "));
    CHECK(!has(plain.log, "loan recall"));
    const Runner filled = served(big_experts(), 2, args, ask, plus(env, { "BRILLIANCE_LOAN_LOG=3" }));
    for (const bool split : { false, true }) {
        const Run r = filled(split);
        CHECK_EQ(r.said, plain.said);
        const std::string line = "loan recall filled ";
        long long slots = 0;
        for (size_t at = r.log.find(line); at != std::string::npos; at = r.log.find(line, at + 1)) {
            long long did = -1, of = -2;
            CHECK_EQ(std::sscanf(r.log.c_str() + at, "loan recall filled %lld of %lld slots", &did, &of), 2);
            CHECK_EQ(did, of);
            slots += did;
        }
        fprintf(stderr, "    %s: %lld slots filled\n", split ? "one process per card" : "one process", slots);
        CHECK(slots > 0);
    }
}

/* One prompt after another, with no reset between them: the second starts above the first's cached rows
 * and runs in three pieces, full, full and short, so the cache takes blocks back before a middle piece
 * and writes that piece and the next into them. The answers are those of a server that lends nothing, in
 * one process and with one per card. Every slot given back is filled with NaN bytes first. */
std::string one_then_a_longer(int port, size_t chunk) {
    std::string said;
    for (int round = 0; round < 2; ++round) {
        CHECK(wait_for_loan(port, "flex_capacity", "round " + std::to_string(round + 1)));
        said += reply(port, words(80 + 2 * round, chunk + chunk * 5 / 8), 8);
        /* The cache offers what the first left idle. */
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        said += reply(port, words(81 + 2 * round, 2 * chunk + chunk * 3 / 8), 8);
    }
    return said;
}

void lends_between_pieces(const std::string& model, size_t chunk, const char* card,
                          const std::vector<std::string>& env) {
    const std::vector<std::string> args = { "--num-speculative-tokens", "0", "--max-model-len", "4096",
                                            "--max-num-batched-tokens", std::to_string(chunk) };
    const auto ask = [chunk](int port) { return one_then_a_longer(port, chunk); };
    const Run still = served(model, 2, args, [chunk](int port) {
        std::string said;
        for (int k = 0; k < 4; ++k)
            said += reply(port, words(80 + k, k % 2 ? 2 * chunk + chunk * 3 / 8 : chunk + chunk * 5 / 8), 8);
        return said;
    }, { "RADIANCE_HOST_VRAM_MIB=2048" })(false);
    REQUIRE(still.served);
    REQUIRE(!still.said.empty());
    CHECK(!has(still.said, "status "));
    CHECK(!has(still.log, "loan recall"));
    const Runner run = served(model, 2, plus(args, { "--placement", "expert_tiered", "--host-pool-mib", "256" }),
                              ask, plus(env, { std::string("RADIANCE_HOST_VRAM_MIB=") + card,
                                               "BRILLIANCE_LOAN_LOG=3" }));
    int taken = 0;
    for (const bool split : { false, true }) {
        const Run r = run(split);
        CHECK(r.served);
        CHECK_EQ(r.said, still.said);
        int kv = 0, arena = 0;
        const std::string line = "loan recall filled ";
        for (size_t at = r.log.find(line); at != std::string::npos; at = r.log.find(line, at + 1)) {
            const std::string s = r.log.substr(at, r.log.find('\n', at) - at);
            ++(has(s, "KV cache") ? kv : arena);
        }
        fprintf(stderr, "    %s: %d fills behind the KV cache's take-backs, %d behind the arena's\n",
                split ? "one process per card" : "one process", kv, arena);
        taken += kv;
    }
    /* Whether a loan stands when a prompt comes is a matter of time, so not in each form. */
    CHECK(taken > 0);
}

TEST(lent_cache_blocks_come_back_between_the_pieces_of_a_prompt) {
    REQUIRE(world().ok);
    REQUIRE(!big_experts().empty());
    lends_between_pieces(big_experts(), 512, "192", { "RAD_E2E_HOST_NO_VMEM=1" });
}

/* The same where the arena lends too, so the last piece runs at a smaller level than the others. */
TEST(lent_cache_and_arena_come_back_between_the_pieces_of_a_prompt) {
    REQUIRE(world().ok);
    REQUIRE(!arena_experts().empty());
    lends_between_pieces(arena_experts(), 512, "256", { "RAD_E2E_HOST_NO_VMEM=1" });
}

/* Drafts verified while experts move and the cache lends: a verify's rows need blocks too. The drafts
 * are the harness's, which are always verified; the lookup's own are held back when they do not pay at
 * the measured step cost, so whether it drafts would depend on this machine's load. */
TEST(lent_cache_blocks_come_back_while_it_drafts) {
    REQUIRE(world().ok);
    REQUIRE(!big_experts().empty());
    /* Without the "--num-speculative-tokens 0", which --spec-ngram contradicts. */
    std::vector<std::string> drafting(kLongStream.begin() + 2, kLongStream.end());
    const std::string oracle = world().dir / "oracle.txt";
    std::string ids;
    for (int k = 0; k < 64; ++k) ids += std::to_string(32 + k) + " ";
    REQUIRE(tiny::write_text(oracle, ids));
    drafting = plus(drafting, { "--debug-draft-oracle", oracle });
    check("", Ppc::Equal, "",
          lends(served(big_experts(), 2, plus(drafting, { "--spec-ngram", "4", "--spec-ngram-min", "1" }),
                       [](int port) {
                           const int64_t before = g_drafted;
                           const std::string s = tokens_only(lent_and_taken_back(port));
                           CHECK(g_drafted > before);
                           return s;
                       }, kSmallCard), 2));
}

/* The activation arena lends what a small step leaves idle. A prefill takes it back on every card. */
const std::vector<std::string> kArena = { "--num-speculative-tokens", "0", "--placement", "expert_tiered",
                                          "--max-model-len", "1024", "--max-num-batched-tokens", "512",
                                          "--host-pool-mib", "256" };
const std::vector<std::string> kArenaCard = { "RADIANCE_HOST_VRAM_MIB=256" };

std::string long_and_short(int port) {
    return reply(port, words(60, 900), 40) + reply(port, words(61, 100), 40) + reply(port, words(62, 900), 16);
}

TEST(the_arena_lends_on_every_card) {
    REQUIRE(world().ok);
    REQUIRE(!arena_experts().empty());
    const Runner run = served(arena_experts(), 2, kArena, long_and_short, kArenaCard);
    check("", Ppc::Equal, "", [&](bool ppc) {
        const Run r = run(ppc);
        CHECK(has(r.log, "activation arena: lends "));
        CHECK(!has(r.log, "nothing is lent"));
        for (int k = 0; ppc && k < 2; ++k) CHECK(logged_moves(r.log, k).to_card > 0);
        return r;
    });
}

/* A level that will not bind on the second card: every rank says which, lends nothing and serves. */
TEST(an_arena_level_that_fails_on_one_card) {
    REQUIRE(world().ok);
    REQUIRE(!arena_experts().empty());
    const Runner run = served(arena_experts(), 2, kArena, long_and_short,
                              plus(kArenaCard, { "RAD_E2E_ARENA_BIND_FAIL=1" }));
    check("", Ppc::Equal, "", [&](bool ppc) {
        const Run r = run(ppc);
        const std::string line = "activation arena: a level would not bind on rank 1; nothing is lent";
        size_t n = 0;
        for (size_t at = r.log.find(line); at != std::string::npos; at = r.log.find(line, at + 1)) ++n;
        CHECK_EQ(n, ppc ? 2u : 1u);
        CHECK(!has(r.log, "activation arena: lends "));
        return r;
    });
}

/* An --expert-ram-mib past any machine's RAM, of a model whose experts the cards and the pinned pool
 * hold between them: the host check charges what the placement holds in RAM, nothing, so both shapes
 * start, and say what they say without that budget. */
TEST(a_ram_budget_the_placement_leaves_empty) {
    REQUIRE(world().ok);
    REQUIRE(!big_experts().empty());
    const std::vector<std::string> args = { "--num-speculative-tokens", "0", "--placement", "expert_tiered",
                                            "--max-model-len", "1024", "--max-num-batched-tokens", "256",
                                            "--host-pool-mib", "1024", "--weights-disk-tier" };
    const Run plain = served(big_experts(), 2, args, replies, kSmallCard)(true);
    if (!plain.served) fprintf(stderr, "    the job did not start:\n%s\n", tail(plain.log, 60).c_str());
    REQUIRE(plain.served);
    const Runner run = served(big_experts(), 2, plus(args, { "--expert-ram-mib", "33554432" }), replies, kSmallCard);
    const Run job = check("", Ppc::Equal, "", [&](bool ppc) {
        const Run r = run(ppc);
        /* Either shape's host check has the reading from before the start (device/before_start.h). */
        CHECK(has(r.log, ppc ? "before the ranks started" : "before this start"));
        return r;
    });
    CHECK_EQ(job.said, plain.said);
    CHECK(has(job.log, "the placement holds 0 B of experts in RAM, of the 16.00 TiB --expert-ram-mib allows this rank"));
    CHECK(has(job.log, "expert RAM 0.00 GiB"));
}

/* A table a model gathers rows of a token from, kept in RAM: the job holds one copy, which rank 0 fills
 * and every process reads. The architecture is this test's own (ngram_table_arch.cpp). */
TEST(an_n_gram_table) {
    REQUIRE(world().ok);
    std::string dir;
    REQUIRE(world().make(&dir, "ngram"));
    tiny::Qwen35 q;
    q.hidden = 128;   /* a table of 80 KiB: one under 64 KiB is each process's own copy */
    REQUIRE(tiny::write_qwen35(dir, q));
    const std::string model = world().dir / "ngram.rad";
    const std::string homes = RAD_E2E_HOME "/testarch/ngram;" RAD_E2E_HOME;
    REQUIRE(world().convert({ dir, "-o", model, "--arch", "ngramqwen", "--home", homes }));
    const std::vector<std::string> home = { "--radiance-home", homes };
    const Run ram = check("", Ppc::Equal, "", served(model, 2, plus(home, { "--ngram-placement", "ram" }), replies));
    CHECK(has(ram.log, "held once for the job's 2 processes, filled beside the container pass"));
    CHECK(has(ram.log, "held once for the job's 2 processes, filled by rank 0"));
    const Run disk = check("", Ppc::Equal, "", served(model, 2, plus(home, { "--ngram-placement", "disk" }), replies));
    CHECK_EQ(disk.said, ram.said);

    /* One process's host check counts the copy, and runs for it with no expert tier asked for. */
    const Run one = served(model, 2, plus(home, { "--ngram-placement", "ram" }), replies)(false);
    REQUIRE(one.served);
    CHECK(has(one.log, "host admission: the n-gram table's copy, 2.00 MiB, is counted with "));
    CHECK(has(one.log, "locked, not pinned for a card): 2.00 MiB in all") || has(one.log, "the pinned pools: "));
    CHECK(has(one.log, "host admission (before the pools): admitted"));
    const Run file = served(model, 2, plus(home, { "--ngram-placement", "disk" }), replies)(false);
    CHECK(!has(file.log, "host admission"));
}

TEST(the_lossy_wire) {
    REQUIRE(world().ok);
    check("", Ppc::Equal, "",
          served(world().qwen, 2, plus(kNoDraft, { "--tp-wire", "wht6" }), replies));
}

TEST(mailboxes_without_sections) {
    REQUIRE(world().ok);
    check("mailbox-sections-off", Ppc::Refused, refusal_text(Refuse::MailboxSections, { "0" }),
          served(world().qwen, 2, kNoDraft, replies, { "BRILLIANCE_MAILBOX_SECTIONS=0" }));
}

/* A file's name decides nothing: this container is the tiny qwen35 under a name that once asked for
 * a launcher of its own. */
TEST(a_container_of_any_name) {
    REQUIRE(world().ok);
    check("", Ppc::Equal, "",
          served(world().by_name, 2, { "--num-speculative-tokens", "2", "--draft-hybrid", "off" }, replies));
}

/* Several models in one file: `head` the levels above them, `a` and `b` what each entry adds. */
Runner two_models(const std::string& head, const std::string& a, const std::string& b, int cards,
                  const std::function<std::string(int port)>& ask) {
    const std::string model = json(world().qwen).dump();
    const std::string yaml =
        "server: {host: 127.0.0.1, port: 0, http-threads: 4, kernels: libref,\n"
        "         operator-key-env: RAD_PARITY_KEY, debug-accept-reference-kernels: true}\n" + head +
        "defaults: {max-num-seqs: 2, gpu-memory-mib: 200, num-speculative-tokens: 0, tp: 2}\n"
        "models:\n  a: {model: " + model + a + "}\n  b: {model: " + model + b + "}\n";
    return [=](bool ppc) {
        Run r;
        const std::string base = log_base();
        decision_e2e::Server s;
        s.host_vram_mib = 512;
        s.quiet = ppc;
        std::vector<std::string> env = child_env(ppc, cards, base);
        if (ppc) env = plus(env, { "BRILLIANCE_PPC=1", "RADIANCE_HOST_DEVICES=" + std::to_string(cards) });
        r.served = s.start_yaml(yaml, env);
        if (r.served) {
            r.said = ask(s.port);
            CHECK_EQ(s.stop(), 0);
        } else {
            const int st = s.wait_exit(60);
            CHECK(st != 0);
            CHECK(st != 124);
        }
        r.log = s.output() + rank_logs(base, cards);
        return r;
    };
}
std::string both(int port) {
    return reply(port, words(6, 40), 8, "a") + reply(port, words(6, 40), 8, "b") +
           reply(port, words(7, 60), 8, "a");
}

TEST(two_models_in_one_file) {
    REQUIRE(world().ok);
    check("", Ppc::Equal, "", two_models("", "", "", 2, both));
}

/* Both models generate at once on the same cards, every second time with one of them loading beside the
 * other's steps: their collectives cross between the same processes, and neither waits for the other's. */
std::string at_once(int port) {
    std::string s = both(port);
    for (int k = 0; k < 4; ++k) {
        if (k % 2) {
            int st = 0;
            post(port, "/admin/models/b/unload", json::object(), &st);
            s += "unload " + std::to_string(st) + "\n";
        }
        std::string b;
        std::thread other([&] { b = reply(port, words(20 + k, 50), 48, "b"); });
        const std::string a = reply(port, words(30 + k, 50), 48, "a");
        other.join();
        s += a + b;
    }
    return s;
}

TEST(two_models_at_once) {
    REQUIRE(world().ok);
    check("", Ppc::Equal, "", two_models("", "", "", 2, at_once));
}

/* One process would put each where it finds room; the split says it cannot, before anything loads. */
TEST(two_models_that_may_go_on_any_card) {
    REQUIRE(world().ok);
    check("model-placement", Ppc::Refused, refusal_text(Refuse::ModelCardsOpen, { "a", "4", "2" }),
          two_models("", "", "", 4, both));
}

TEST(two_models_without_a_common_card) {
    REQUIRE(world().ok);
    check("model-placement", Ppc::Refused, refusal_text(Refuse::ModelsApart),
          two_models("", ", cards: [0, 1]", ", cards: [2, 3]", 4, both));
}

/* ================================================================== carried: drafting */

/* Every way to draft gives one process's tokens, and a drafter one process's steps (the replies say
 * both). Prompt lookup alone verifies a proposal when the measured time of a step says it pays
 * (core/sched/lookup.h), so its steps differ from one start to the next and only its tokens are
 * compared. */
TEST(prompt_lookup) {
    REQUIRE(world().ok);
    check("", Ppc::Equal, "", served(world().base, 2, { "--spec-ngram", "4", "--spec-ngram-min", "1" },
                                     [](int port) { return tokens_only(drafted_replies(port)); }));
}

TEST(a_tree_drafter) {
    REQUIRE(world().ok);
    const Run job = check("", Ppc::Equal, "",
                          served(world().tree, 2, { "--num-speculative-tokens", "7" }, drafted_replies));
    CHECK(has(job.log, "COMPACT"));   /* the follower moved the accepted paths */
}

TEST(a_serial_head) {
    REQUIRE(world().ok);
    REQUIRE(!serial().empty());
    check("", Ppc::Equal, "", served(serial(), 4, { "--num-speculative-tokens", "3" }, drafted_replies));
}

TEST(a_block_drafter) {
    REQUIRE(world().ok);
    check("", Ppc::Equal, "", served(world().block, 2, { "--num-speculative-tokens", "7" }, drafted_replies));
}

/* --draft-hybrid either way (on is the default), said by the file: the job follows one process. */
TEST(a_block_drafter_with_and_without_hybrid) {
    REQUIRE(world().ok);
    for (const char* v : { "on", "off" })
        check("", Ppc::Equal, "", served(world().block, 2, { "--num-speculative-tokens", "7", "--draft-hybrid", v },
                                         drafted_replies));
}

/* Coupled drafting, with each verify. The follower has the draws and the bound states from records. */
void check_coupled(const std::string& model, int tp, const char* depth, const std::vector<std::string>& more) {
    const int64_t accepted = g_accepted;
    const Run job = check("", Ppc::Equal, "",
                          served(model, tp, plus({ "--num-speculative-tokens", depth, "--draft-coupling", "on",
                                                   "--kernels", "libref,spechub" }, more), drafted_replies));
    CHECK(g_accepted > accepted);
    for (const char* line : { "coupled LIVE", "MTP coupled verify completed", "DRAWS" }) {
        if (!has(job.log, line)) fprintf(stderr, "    the job never said: %s\n", line);
        CHECK(has(job.log, line));
    }
}

TEST(a_coupled_block_drafter) {
    REQUIRE(world().ok);
    check_coupled(world().block, 2, "7", {});
    check_coupled(world().block, 2, "7", { "--draft-verify", "block" });
}

TEST(a_coupled_block_drafter_verified_by_traversal) {
    REQUIRE(world().ok);
    check_coupled(world().block, 2, "7", { "--draft-verify", "traversal", "--draft-suffix", "on" });
}

TEST(a_coupled_block_drafter_on_four_cards) {
    REQUIRE(world().ok);
    check_coupled(world().block, 4, "7", { "--draft-verify", "traversal" });
}

/* The leader chooses how much of each block a step verifies, from the walk's own laws. The prices are the
 * built-in ones: calibrated online they follow measured times, and one process drafts differently from
 * one start to the next as well. */
TEST(a_coupled_block_drafter_of_adaptive_depth) {
    REQUIRE(world().ok);
    check_coupled(world().block, 4, "7", { "--draft-verify", "traversal", "--draft-suffix", "on",
                                           "--draft-depth", "adaptive", "--draft-depth-load", "on",
                                           "--draft-depth-load-from", "1", "--draft-depth-load-calib", "static" });
}

TEST(a_coupled_serial_head) {
    REQUIRE(world().ok);
    REQUIRE(!serial().empty());
    check_coupled(serial(), 4, "3", {});
    check_coupled(serial(), 4, "5", { "--draft-verify", "traversal", "--draft-suffix", "on" });
}

/* ================================================================== carried: settings keyed by card */

/* The file numbers the cards as one process counts them, and a rank sees one card. Four cards: each
 * rank applies its own card's reserve and no other's, and the split, which the card with least room
 * after its reserve sets, is the one that one process has. */
TEST(a_reserve_on_one_card_of_four) {
    REQUIRE(world().ok);
    struct Shape { const char *top, *model; int rank; };
    const Shape shapes[] = {
        { "memory: {gpu-headroom-mib: 48, card-headroom-mib: {3: 160}}\n", "", 3 },
        { "memory: {gpu-headroom-mib: 48}\n", ", card-headroom-mib: {3: 160}, cards: [2, 3, 0, 1]", 1 },
        { "cards: [3, 2, 1, 0]\nmemory: {gpu-headroom-mib: 48, card-headroom-mib: {3: 160}}\n", "", 0 },
    };
    for (const Shape& sh : shapes) {
        std::vector<std::string> ranks(4);
        const Run job = check("", Ppc::Equal, "", [&](bool ppc) {
            Run r;
            const std::string base = log_base();
            decision_e2e::Server s;
            s.host_vram_mib = 512;
            std::vector<std::string> env = child_env(ppc, 4, base);
            if (ppc) env.push_back("BRILLIANCE_PPC=1");
            r.served = s.start_yaml("server: {host: 127.0.0.1, port: 0, http-threads: 4, kernels: libref,\n"
                                    "         debug-accept-reference-kernels: true}\n" + std::string(sh.top) +
                                    "models:\n  a: {model: " + json(world().base).dump() +
                                    ", tp: 4, max-num-seqs: 2, num-speculative-tokens: 0" + sh.model + "}\n", env);
            if (r.served) {
                r.said = replies(s.port);
                CHECK_EQ(s.stop(), 0);
            }
            r.log = s.output() + rank_logs(base, 4);
            /* The cache the start resolved, in tokens a card. The leader's lines are the job's own. */
            const std::string lead = s.output();
            const size_t at = lead.rfind(" a card: ");
            CHECK(at != std::string::npos);
            if (at != std::string::npos) r.said += "cache " + lead.substr(at, lead.find(" tokens", at) - at) + "\n";
            ranks[0] = lead;
            for (int i = 1; ppc && i < 4; ++i)
                ranks[(size_t)i] = tiny::read_text(base + ".rank" + std::to_string(i) + ".log");
            return r;
        });
        CHECK(has(job.log, "rank " + std::to_string(sh.rank) + " holds card 3, which keeps 160 MiB free"));
        for (int i = 0; i < 4; ++i) {
            const std::string& log = ranks[(size_t)i];
            const bool own = has(log, "holds card 3 and keeps 160 MiB of it free (card-headroom-mib)");
            const bool common = has(log, "and keeps 48 MiB of it free (--gpu-headroom-mib)");
            if (own != (i == sh.rank) || common == own)
                fprintf(stderr, "    rank %d of %s%s:\n%s\n", i, sh.top, sh.model, tail(log, 40).c_str());
            CHECK_EQ(own, i == sh.rank);
            CHECK_EQ(common, i != sh.rank);
        }
    }
}

/* A card no process here has is refused, as one process refuses it. */
TEST(a_reserve_on_a_card_that_is_not_there) {
    REQUIRE(world().ok);
    for (const bool ppc : { false, true }) {
        const std::string base = log_base();
        decision_e2e::Server s;
        s.host_vram_mib = 512;
        s.quiet = true;
        std::vector<std::string> env = child_env(ppc, 2, base);
        if (ppc) env.push_back("BRILLIANCE_PPC=1");
        CHECK(!s.start_yaml("server: {host: 127.0.0.1, port: 0, kernels: libref, debug-accept-reference-kernels: true}\n"
                            "memory: {card-headroom-mib: {5: 64}}\n"
                            "models:\n  a: {model: " + json(world().qwen).dump() +
                            ", tp: 2, max-num-seqs: 2, num-speculative-tokens: 0}\n", env));
        const int st = s.wait_exit(60);
        CHECK(st != 0);
        CHECK(st != 124);
        const std::string log = s.output() + rank_logs(base, 2);
        if (!has(log, "names card 5")) fprintf(stderr, "    ppc %d:\n%s\n", (int)ppc, tail(log, 30).c_str());
        CHECK(has(log, "names card 5"));
    }
}

/* ================================================================== carried: the KV cache */

/* A finished conversation's copy to host memory goes out while the server is idle: time for it. */
void settle() { std::this_thread::sleep_for(std::chrono::milliseconds(150)); }

/* What /sessions says has moved between the card and host memory. Once a server: the front repeats an
 * answer for five seconds (Front::kSessionsKeepNs), so only the first is what the tier says now. */
json moved(int port) {
    settle();
    Call c;
    c.headers = kOperatorAuth;
    std::string out;
    const int st = c.send(port, "GET", "/sessions", "") ? c.read(&out) : -1;
    const json r = json::parse(out, nullptr, false);
    return st == 200 && r.is_object() && r.contains("moved") ? r["moved"] : json();
}

/* Conversations that do not fit on the card together, so the earlier ones are held in host memory
 * alone when they return. Each answer comes with how much of its prompt the cache had. `full`: the
 * host tier is too small for all of them as well. */
std::string returning(int port, bool full) {
    std::string said;
    auto ask = [&](int which, size_t n) {
        const json b = { { "prompt", tiny::byte_ids(words(30 + which, n)) }, { "n_predict", 12 },
                         { "temperature", 0.0 }, { "ignore_eos", true }, { "return_tokens", true } };
        int st = 0;
        const json r = post(port, "/completion", b, &st);
        if (st != 200 || !r.is_object() || !r.contains("tokens")) {
            said += "status " + std::to_string(st) + "\n";
            return (int64_t)-1;
        }
        const int64_t hit = r["timings"].value("cache_n", (int64_t)-1);
        said += std::to_string(which) + ": cached " + std::to_string(hit) + " " + r["tokens"].dump() + "\n";
        settle();
        return hit;
    };
    for (int i = 0; i < 6; ++i) CHECK_EQ(ask(i, 300), (int64_t)0);
    int64_t back = 0;
    for (int i : { 0, 3, 5, 0, 1, 4 }) back += ask(i, i == 3 ? 340 : 300);
    const json m = moved(port);
    /* In a full tier, which copies are held back depends on when they were asked for. */
    if (!full && m.is_object())
        said += "to host " + std::to_string(m.value("to_host", -1)) + ", back " +
                std::to_string(m.value("promoted", -1)) + "\n";
    CHECK(back > 0);
    CHECK(m.is_object() && m.value("to_host", 0) > 0 && m.value("dropped", 0) > 0);
    CHECK(m.is_object() && m.value("promoted", 0) > 0 && m.value("failures", -1) == 0);
    if (full) CHECK(m.is_object() && m.value("host_drops", 0) > 0);
    return said;
}

const std::vector<std::string> kTier = { "--max-model-len", "512", "--checkpoint-interval", "64",
                                         "--checkpoint-slots", "32" };

void host_tier(const std::string& model, int tp, const char* mib, const std::vector<std::string>& more = {},
               const char* drafts = "0") {
    const bool full = std::string(mib) == "2";
    const Runner run = served(model, tp, plus(plus(kTier, { "--prefix-cache-mib", mib,
                                                            "--num-speculative-tokens", drafts }), more),
                              [full](int port) { return returning(port, full); });
    check("", Ppc::Equal, "", [&](bool ppc) {
        const Run r = run(ppc);
        /* Every rank moved entries out and back. */
        for (int q = 0; ppc && r.served && q < tp; ++q)
            CHECK(has(r.log, "process-per-card: rank " + std::to_string(q) + " host tier: "));
        return r;
    });
}

TEST(the_host_prefix_tier) {
    REQUIRE(world().ok);
    REQUIRE(!wide().empty());
    host_tier(wide(), 2, "64");
    host_tier(wide(), 4, "64");
}
TEST(a_host_prefix_tier_that_fills) {
    REQUIRE(world().ok);
    REQUIRE(!wide().empty());
    host_tier(wide(), 2, "2");
    host_tier(wide(), 4, "2");
}
TEST(host_prefix_tier_restores_beside_the_step) {
    REQUIRE(world().ok);
    REQUIRE(!wide().empty());
    host_tier(wide(), 2, "64", { "--tier-restore", "async" });
    host_tier(wide(), 4, "64", { "--tier-restore", "async" });
}
TEST(the_host_prefix_tier_of_an_expert_model) {
    REQUIRE(world().ok);
    host_tier(world().experts, 2, "64");
}

/* Lending and the host tier at once: five conversations of 900 tokens in a cache of 4096, each asked
 * when its idle blocks are offered, so a restore takes them back from every card first; this cache offers
 * a fresh server 32 slots, which only the requests' own swaps put experts in (wait_for_loan). What a
 * prompt found in the cache depends on when its copies landed, so only the answers are compared; that
 * entries went out and came back is asserted in both shapes. */
std::string lent_and_returning(int port) {
    std::string said;
    int64_t back = 0;
    int asked = 0;
    for (int which : { 0, 1, 2, 3, 4, 0, 1 }) {
        settle();
        CHECK(wait_for_loan(port, "flex_capacity", "request " + std::to_string(++asked)));
        const json b = { { "prompt", tiny::byte_ids(words(70 + which, 900)) }, { "n_predict", 8 },
                         { "temperature", 0.0 }, { "ignore_eos", true }, { "return_tokens", true } };
        int st = 0;
        const json r = post(port, "/completion", b, &st);
        if (st != 200 || !r.is_object() || !r.contains("tokens")) return said + "status " + std::to_string(st) + "\n";
        back += r["timings"].value("cache_n", (int64_t)0);
        said += std::to_string(which) + ": " + r["tokens"].dump() + "\n";
    }
    const json m = moved(port);
    fprintf(stderr, "    host tier beside the loan: %lld prompt tokens found, moved %s\n", (long long)back,
            m.dump().c_str());
    CHECK(back > 0);
    CHECK(m.is_object() && m.value("to_host", 0) > 0 && m.value("promoted", 0) > 0 && m.value("failures", -1) == 0);
    return said;
}

void lending_beside_the_host_tier(const std::vector<std::string>& more) {
    const Runner run = lends(served(big_experts(), 2,
                                    plus(plus(kLongStream, { "--checkpoint-interval", "256", "--checkpoint-slots", "32",
                                                             "--prefix-cache-mib", "64" }), more),
                                    lent_and_returning, plus(kSmallCard, { "RAD_E2E_HOST_NO_VMEM=1" })), 2);
    check("", Ppc::Equal, "", [&](bool ppc) {
        const Run r = run(ppc);
        for (int q = 0; ppc && q < 2; ++q)
            CHECK(has(r.log, "process-per-card: rank " + std::to_string(q) + " host tier: "));
        return r;
    });
}
TEST(lending_beside_the_host_prefix_tier) {
    REQUIRE(world().ok);
    REQUIRE(!big_experts().empty());
    lending_beside_the_host_tier({});
}
TEST(lending_beside_restores_that_run_with_the_step) {
    REQUIRE(world().ok);
    REQUIRE(!big_experts().empty());
    lending_beside_the_host_tier({ "--tier-restore", "async" });
}

/* A block drafter's own cache is held whole on every card, beside the target's shards. */
TEST(the_host_prefix_tier_with_a_block_drafter) {
    REQUIRE(world().ok);
    host_tier(world().block, 2, "64", {}, "7");
}

/* Conversations asked, saved over HTTP and again at the stop, and asked once more by a second server
 * that loaded them. `between` sees the file's path while neither runs. */
Runner saved_and_loaded(const std::string& model, int tp, bool warm,
                        const std::function<void(const std::string& file)>& between = {}) {
    return [=](bool ppc) {
        const std::string file = log_base() + ".pcs";
        const std::vector<std::string> args =
            plus(kTier, { "--num-speculative-tokens", "0", "--prefix-cache-mib", "64",
                          "--prefix-cache-save", file, "--operator-key-env", "RAD_PARITY_KEY" });
        auto ask = [](int port, int which, int64_t* hit) {
            const json b = { { "prompt", tiny::byte_ids(words(30 + which, 300)) }, { "n_predict", 12 },
                             { "temperature", 0.0 }, { "ignore_eos", true }, { "return_tokens", true } };
            int st = 0;
            const json r = post(port, "/completion", b, &st);
            if (st != 200 || !r.is_object() || !r.contains("tokens")) return "status " + std::to_string(st) + "\n";
            *hit = r["timings"].value("cache_n", (int64_t)-1);
            return std::to_string(which) + ": cached " + std::to_string(*hit) + " " + r["tokens"].dump() + "\n";
        };
        const Run first = served(model, tp, args, [&](int port) {
            std::string said;
            int64_t hit = 0;
            for (int i = 0; i < 3; ++i) said += ask(port, i, &hit);
            settle();
            int st = 0;
            const json r = post(port, "/admin/prefix-cache/save", json::object(), &st);
            CHECK_EQ(st, 200);
            CHECK(r.is_object() && r.value("entries", 0) > 0 && r.value("sessions", 0) == 3);
            if (r.is_object())
                said += "saved " + std::to_string(r.value("entries", 0)) + " entries, " +
                        std::to_string(r.value("snapshots", 0)) + " snapshots\n";
            return said + ask(port, 3, &hit);
        })(ppc);
        if (!first.served) return first;
        CHECK(!tiny::read_text(file).empty());
        for (int q = 1; q < tp; ++q)
            CHECK_EQ(!tiny::read_text(file + ".rank" + std::to_string(q)).empty(), ppc);
        if (between) between(file);
        Run then = served(model, tp, args, [&](int port) {
            std::string said;
            for (int i = 0; i < 4; ++i) {
                int64_t hit = 0;
                said += ask(port, i, &hit);
                if (warm) CHECK(hit > 0);
                else CHECK_EQ(hit, (int64_t)0);
            }
            return said;
        })(ppc);
        then.said = first.said + then.said;
        return then;
    };
}

const std::string& wide_rad() {
    static const std::string path = [] {
        const std::string p = world().dir / "wide.rad";
        return !wide().empty() && world().convert({ wide(), "-o", p }) ? p : std::string();
    }();
    return path;
}

TEST(a_saved_prefix_cache) {
    REQUIRE(world().ok);
    REQUIRE(!wide_rad().empty());
    for (int tp : { 2, 4 }) {
        const Runner run = saved_and_loaded(wide_rad(), tp, true);
        check("", Ppc::Equal, "", [&](bool ppc) {
            const Run r = run(ppc);
            for (int q = 1; ppc && q < tp; ++q)
                CHECK(has(r.log, "process-per-card: rank " + std::to_string(q) + " loaded its share"));
            return r;
        });
    }
}

/* One rank's share is damaged: no rank may serve from the others'. */
TEST(a_saved_prefix_cache_with_one_bad_share) {
    REQUIRE(world().ok);
    REQUIRE(!wide_rad().empty());
    const Run r = saved_and_loaded(wide_rad(), 2, false, [](const std::string& file) {
        const std::string share = file + ".rank1";
        std::string b = tiny::read_text(share);
        REQUIRE(b.size() > 1000);
        b[b.size() / 2] ^= 1;
        std::fstream f(share, std::ios::in | std::ios::out | std::ios::binary);
        f.write(b.data(), (std::streamsize)b.size());
    })(true);
    CHECK(r.served);
    CHECK(!has(r.said, "status "));
    CHECK(has(r.log, "rank 1 could not load its share"));
    CHECK(has(r.log, "every rank starts cold"));
}

/* Two sequences of 32K tokens are past the ring's floor of 48K, so the attention cache streams.
 * Prefill runs on the stage and decode on the ring; a prompt that comes back is read from the
 * mirror each rank holds for its own card. */
const std::vector<std::string> kKvStream = { "--num-speculative-tokens", "0", "--kv-streaming", "on",
                                             "--max-model-len", "32768" };

void kv_streaming(const std::string& model, int tp, const std::vector<std::string>& more = {}) {
    const Runner run = served(model, tp, plus(kKvStream, more), replies);
    check("", Ppc::Equal, "", [&](bool ppc) {
        const Run r = run(ppc);
        CHECK(has(r.log, "kv streaming: " + std::to_string(tp) + " group(s) stream (kv_attn)"));
        CHECK(has(r.log, "over " + std::to_string(tp) + "), "));
        return r;
    });
}

TEST(a_streamed_attention_cache) {
    REQUIRE(world().ok);
    REQUIRE(!sparse().empty());
    kv_streaming(sparse(), 2);
    kv_streaming(sparse(), 4);
}
TEST(a_streamed_attention_cache_beside_the_host_prefix_tier) {
    REQUIRE(world().ok);
    REQUIRE(!sparse().empty());
    kv_streaming(sparse(), 2, { "--prefix-cache-mib", "64" });
}

/* Cards with different shares: one holds no attention cache and more of the delta net or the
 * experts. The common token count is the dearest card's; under expert_tiered the others' spare cache
 * room goes to their weights. */
void uneven_world(const std::string& model, int tp, const std::vector<std::string>& more = {},
                  const std::function<std::string(int port)>& ask = replies) {
    const Runner run = served(model, tp, plus(kNoDraft, more), ask);
    check("", Ppc::Equal, "", [&](bool ppc) {
        const Run r = run(ppc);
        CHECK(has(r.log, "carry no attention"));
        CHECK(has(r.log, "this rank keeps no cache for it"));
        return r;
    });
}

TEST(a_world_with_cards_that_hold_no_attention) {
    REQUIRE(world().ok);
    REQUIRE(!uneven().empty() && !sparse().empty());
    const std::vector<std::string> fits = { "--max-model-len", "4096" };
    uneven_world(uneven(), 2, fits);
    uneven_world(sparse(), 3, fits);
    uneven_world(uneven(), 4, fits);
}
TEST(an_uneven_world_splits_its_pools_again) {
    REQUIRE(world().ok);
    REQUIRE(!uneven().empty());
    const std::vector<std::string> tiered = { "--deterministic", "--placement", "expert_tiered",
                                              "--max-model-len", "4096" };
    uneven_world(uneven(), 2, tiered);
    uneven_world(uneven(), 4, tiered);
}
TEST(an_uneven_world_with_a_reserve_among_several_models) {
    REQUIRE(world().ok);
    REQUIRE(!uneven().empty());
    /* The fleet grants each load its room, so no rank spends its own spare: only the leader's process has
     * the fleet, and a follower that did not know would size its pools differently.
     *
     * Without flex, as on several cards under Windows, whose device layer has no elastic memory there. With
     * it one process does not load this model: a rank that keeps no cache for a group (rad_kv_group_zero)
     * counts that group's blocks up to the claim, the others up to the whole reserve (KVManager::carve_into). */
    check("", Ppc::Equal, "", [&](bool ppc) {
        Run r;
        const std::string base = log_base();
        decision_e2e::Server s;
        s.host_vram_mib = 512;
        std::vector<std::string> env = child_env(ppc, 4, base);
        if (ppc) env = plus(env, { "BRILLIANCE_PPC=1", "RADIANCE_HOST_DEVICES=4" });
        r.served = s.start_yaml("server: {host: 127.0.0.1, port: 0, http-threads: 4, kernels: libref,\n"
                                "         debug-accept-reference-kernels: true}\n"
                                "memory: {gpu-headroom-mib: 48, card-headroom-mib: {1: 160}}\n"
                                "defaults: {max-num-seqs: 2, num-speculative-tokens: 0}\n"
                                "models:\n  a: {model: " + json(uneven()).dump() +
                                ", tp: 4, deterministic: true, placement: expert_tiered, max-model-len: 4096, flex: false}\n"
                                "  b: {model: " + json(world().qwen).dump() + ", tp: 2, cards: [0, 1]}\n", env);
        if (r.served) {
            r.said = both(s.port);
            CHECK_EQ(s.stop(), 0);
        }
        r.log = s.output() + rank_logs(base, 4);
        CHECK(has(r.log, "carry no attention"));
        CHECK(!has(r.log, "of room above its own headroom"));
        /* The ask is every rank's, whichever process the fleet is in. */
        const std::string asked = claim_in(s.output(), "a");
        CHECK(!asked.empty());
        r.said += "a " + asked + "\n";
        return r;
    });
}
/* One card of an uneven world keeps more free than the others. */
TEST(an_uneven_world_with_a_reserve_on_one_card) {
    REQUIRE(world().ok);
    REQUIRE(!uneven().empty());
    check("", Ppc::Equal, "", [&](bool ppc) {
        Run r;
        const std::string base = log_base();
        decision_e2e::Server s;
        s.host_vram_mib = 512;
        std::vector<std::string> env = child_env(ppc, 4, base);
        if (ppc) env.push_back("BRILLIANCE_PPC=1");
        r.served = s.start_yaml("server: {host: 127.0.0.1, port: 0, http-threads: 4, kernels: libref,\n"
                                "         debug-accept-reference-kernels: true}\n"
                                "memory: {gpu-headroom-mib: 48, card-headroom-mib: {1: 160}}\n"
                                "models:\n  a: {model: " + json(uneven()).dump() +
                                ", tp: 4, max-num-seqs: 2, num-speculative-tokens: 0, deterministic: true, "
                                "placement: expert_tiered, max-model-len: 4096}\n", env);
        if (r.served) {
            r.said = replies(s.port);
            CHECK_EQ(s.stop(), 0);
        }
        r.log = s.output() + rank_logs(base, 4);
        const std::string lead = s.output();
        const size_t at = lead.rfind(" a card: ");
        CHECK(at != std::string::npos);
        if (at != std::string::npos) r.said += "cache " + lead.substr(at, lead.find(" tokens", at) - at) + "\n";
        return r;
    });
}

TEST(an_uneven_world_keeps_the_host_prefix_tier) {
    REQUIRE(world().ok);
    REQUIRE(!uneven().empty());
    host_tier(uneven(), 4, "64");
}
/* A streamed cache beside a card that holds none starts in neither form: the ring's block ids run over
 * every sequence's context and the empty card's over the common token count (Engine::serve). */
TEST(an_uneven_world_does_not_stream_in_either_form) {
    REQUIRE(world().ok);
    REQUIRE(!uneven().empty());
    const Runner run = served(uneven(), 4, kKvStream, replies);
    const Run one = run(false), job = run(true);
    CHECK(!one.served);
    CHECK(has(one.log, "One block table serves every rank, so they must agree."));
    CHECK(!job.served);
    CHECK(has(job.log, "carved its KV groups differently from rank 0"));
}

/* ================================================================== what the leader prepares for every card */

/* A picture of smooth colour, `w` by `h`, as a chat message's part. */
json picture(int w, int h, int seed) {
    std::vector<uint8_t> rgb((size_t)w * h * 3), png;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* p = &rgb[((size_t)y * w + x) * 3];
            p[0] = (uint8_t)((x * 255 / w + 40 * seed) & 255);
            p[1] = (uint8_t)((y * 255 / h + 70 * seed) & 255);
            p[2] = (uint8_t)(((x / 16 + y / 16 + seed) % 2) * 200);
        }
    std::string why;
    if (rad::mm::encode_image(rgb.data(), w, h, 3, "png", 0, &png, &why) < 0) {
        fprintf(stderr, "    no picture: %s\n", why.c_str());
        return nullptr;
    }
    return { { "type", "image_url" },
             { "image_url", { { "url", "data:image/png;base64," +
                                           rad::server::base64_encode(png.data(), png.size()) } } } };
}

/* A greedy chat reply over `parts`: its tokens with their log-probabilities, and the usage. */
std::string looked_at(int port, json parts, int n = 12) {
    parts.push_back({ { "type", "text" }, { "text", "what is this" } });
    int st = 0;
    const json r = post(port, "/v1/chat/completions",
                        { { "messages", json::array({ { { "role", "user" }, { "content", std::move(parts) } } }) },
                          { "max_tokens", n }, { "temperature", 0.0 }, { "ignore_eos", true },
                          { "logprobs", true }, { "top_logprobs", 2 } }, &st);
    if (st != 200 || !r.is_object() || !r.contains("choices"))
        return "status " + std::to_string(st) + " " + r.dump(-1, ' ', false, json::error_handler_t::replace) + "\n";
    return r["choices"][0].dump(-1, ' ', false, json::error_handler_t::replace) + r["usage"].dump() + "\n";
}

/* Pictures: the encoder's pass, the rows a step puts in the embeddings and the planes it adds to
 * the first layers. A small one; one of 1,428 patches, whose 17 MiB of input goes in several pieces
 * and a record of its own and whose 357 rows span two steps; two in one message; one seen before,
 * from the encoder cache; and one beside a text request. */
TEST(pictures) {
    if (!rad::mm::decoder_available()) SKIP("no media decoder in this build");
    REQUIRE(world().ok);
    const Run job = check("", Ppc::Equal, "", served(world().looks, 2,
        plus(kNoDraft, { "--mm-max-patches", "2048", "--max-num-batched-tokens", "256" }), [](int port) {
            const json small = picture(256, 192, 1), big = picture(1344, 1088, 2), other = picture(192, 256, 3);
            std::string s = looked_at(port, json::array({ small }));
            s += looked_at(port, json::array({ big }));
            s += looked_at(port, json::array({ other, small }));
            s += looked_at(port, json::array({ big }));
            std::string text;
            std::thread t([&] { text = reply(port, words(5, 60), 24); });
            s += looked_at(port, json::array({ picture(320, 256, 4) }), 24);
            t.join();
            CHECK(!has(s, "status "));
            return s + text;
        }));
    CHECK(has(job.log, "ENCODER"));
}

/* A server with the host tier; in a job, every rank must have moved its own share. */
void beside_the_host_tier(const std::string& model, const std::vector<std::string>& more,
                          const std::function<std::string(int port)>& ask) {
    const Runner run = served(model, 2, plus(plus(kNoDraft, { "--prefix-cache-mib", "64" }), more), ask);
    check("", Ppc::Equal, "", [&](bool ppc) {
        const Run r = run(ppc);
        for (int q = 0; ppc && r.served && q < 2; ++q)
            CHECK(has(r.log, "process-per-card: rank " + std::to_string(q) + " host tier: "));
        return r;
    });
}

/* What the leader prepares for every card, between the host tier's own records: a picture's prompt goes
 * out to host memory, other conversations take its blocks, and it comes back from there. */
/* The tower in host memory. In one process the ranks read one pinned copy; each rank process pins its
 * own and fills it itself, so a rank whose copy stayed empty would see another picture. */
TEST(pictures_from_a_tower_in_host_memory) {
    if (!rad::mm::decoder_available()) SKIP("no media decoder in this build");
    REQUIRE(world().ok);
    auto ask = [](int port) {
        std::string s = looked_at(port, json::array({ picture(256, 192, 1) }));
        s += looked_at(port, json::array({ picture(192, 256, 3), picture(256, 192, 1) }));
        CHECK(!has(s, "status "));
        return s;
    };
    const std::vector<std::string> args = plus(kNoDraft, { "--mm-max-patches", "2048",
                                                           "--max-num-batched-tokens", "256" });
    const Run job = check("", Ppc::Equal, "",
                          served(world().looks, 2, plus(args, { "--vision-tower-placement", "ram" }), ask));
    /* Each rank process pins and fills a copy of its own. */
    size_t held = 0;
    const std::string said = " pinned for 1 rank(s), ";
    for (size_t at = 0; (at = job.log.find(said, at)) != std::string::npos; at += said.size()) ++held;
    if (held < 2) fprintf(stderr, "%s\n", job.log.c_str());
    CHECK(held >= 2);
    const Run on_card = served(world().looks, 2, args, ask)(false);
    CHECK_EQ(job.said, on_card.said);
}

TEST(pictures_beside_the_host_prefix_tier) {
    if (!rad::mm::decoder_available()) SKIP("no media decoder in this build");
    REQUIRE(world().ok);
    for (const char* restore : { "sync", "async" })
        beside_the_host_tier(world().looks, { "--max-model-len", "512", "--mm-max-patches", "2048",
                                              "--max-num-batched-tokens", "256", "--tier-restore", restore },
                             [](int port) {
            const json big = picture(1344, 1088, 2), small = picture(256, 192, 1);
            std::string s = looked_at(port, json::array({ big }));
            settle();
            s += looked_at(port, json::array({ small }));
            s += returning(port, false);
            const std::string again = looked_at(port, json::array({ big }));
            CHECK(has(again, "\"cached_tokens\":"));
            CHECK(!has(again, "\"cached_tokens\":0"));   /* only host memory still had it */
            s += again + looked_at(port, json::array({ picture(320, 256, 4) }));
            CHECK(!has(s, "status "));
            return s;
        });
}

/* Rows read back from every card, between the same records. */
TEST(token_scores_beside_the_host_prefix_tier) {
    REQUIRE(world().ok);
    beside_the_host_tier(world().mica, { "--max-model-len", "1024", "--checkpoint-interval", "64",
                                         "--checkpoint-slots", "32" }, [](int port) {
        std::string s;
        for (int i : { 0, 1, 2, 3, 0, 1 }) {
            const json q = { { "state", words(50 + i, 300) },
                             { "questions", { { "act", { { "type", "choice" }, { "instructions", "Which action?" },
                                                         { "criteria", { { "confirm", "Ask first" },
                                                                         { "delete", "Delete it" } } } } } } } };
            int st = 0;
            const json r = post(port, "/v1/systemone", q, &st);
            CHECK_EQ(st, 200);
            s += st == 200 ? r["answers"].dump() + "\n" : "status " + std::to_string(st) + r.dump() + "\n";
            settle();
        }
        fprintf(stderr, "    scores beside the host tier: moved %s\n", moved(port).dump().c_str());
        return s;
    });
}

/* ================================================================== not refused, and not the same */

/* A decision model's answers come from the logits of a few tokens. The leader reads only its own
 * card's part of the vocabulary, so a token on another card scores 0. */
TEST(token_scores_from_every_card) {
    REQUIRE(world().ok);
    check("", Ppc::Equal, "", served(world().mica, 2, kNoDraft, [](int port) {
        const json q = { { "state", "The user asked to delete a file." },
                         { "questions", { { "act", { { "type", "choice" }, { "instructions", "Which action?" },
                                                     { "criteria", { { "confirm", "Ask first" },
                                                                     { "delete", "Delete it" } } } } } } } };
        int st = 0;
        const json r = post(port, "/v1/systemone", q, &st);
        return st == 200 ? r["answers"].dump() : "status " + std::to_string(st) + r.dump();
    }));
}

TEST(the_cards_server_info_lists) {
    REQUIRE(world().ok);
    check("", Ppc::Equal, "", served(world().qwen, 2, kNoDraft, [](int port) {
        int st = 0;
        const json r = decision_e2e::call(port, "GET", "/server_info", json(), &st);
        std::string ranks;
        std::function<void(const json&)> walk = [&](const json& j) {
            if (!j.is_object()) return;
            for (const auto& kv : j.items())
                if (kv.key() == "devices" && kv.value().is_array())
                    for (const json& d : kv.value()) ranks += "rank " + d["rank"].dump() + "\n";
                else walk(kv.value());
        };
        walk(r);
        return st == 200 ? ranks : "status " + std::to_string(st);
    }));
}

/* The dashboard's figures cover every rank: how many there are, what each one's collectives did, and
 * the passes of all of them. The page's snapshot trails the last step, so it is read until it rests. */
TEST(the_dashboard_counts_every_rank) {
    REQUIRE(world().ok);
    check("", Ppc::Equal, "", served(world().qwen, 2, kNoDraft, [](int port) {
        std::string said = replies(port), last;
        for (int k = 0; k < 40; ++k) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            int st = 0;
            const json r = decision_e2e::call(port, "GET", "/stats", json(), &st);
            if (st != 200) return "status " + std::to_string(st);
            std::string now;
            bool fresh = true;
            std::function<void(const json&)> walk = [&](const json& j) {
                if (!j.is_object()) return;
                for (const auto& kv : j.items())
                    if (kv.key() == "link" && kv.value().contains("ranks")) {
                        for (const json& q : kv.value()["ranks"]) fresh = fresh && q.value("fresh", false);
                        if (!fresh) return;   /* a busy rank's older figures: read again */
                        now += "world " + kv.value()["world"].dump() + "\n";
                        for (const json& q : kv.value()["ranks"])
                            now += "collectives " + q["ar_calls"].dump() + " bytes " + q["ar_bytes"].dump() + "\n";
                    } else walk(kv.value());
            };
            walk(r);
            if (!now.empty() && now == last) return said + now;
            last = now;
        }
        return "status never rests: " + last;
    }));
}

/* The two-stage pipeline: each stage is already a process of its own with its pair of cards. A job in
 * the place of a stage is refused before anything loads. */
TEST(a_pipeline_stage_is_refused_by_name) {
    REQUIRE(world().ok);
    const Run job = served(world().qwen, 2, kNoDraft, replies, { "RADIANCE_PIPE_STAGE=0/2" })(true);
    CHECK(!job.served);
    CHECK(has(job.log, std::string("RADIANCE_PIPE_STAGE=0/2 is refused with ") + refusal_text(Refuse::PipelineStart)));
}

/* A reload may not move the job to a card no process holds; one process may. It is refused by name and
 * the models go on serving. */
TEST(a_reload_that_needs_another_card) {
    REQUIRE(world().ok);
    const std::string model = json(world().qwen).dump();
    const auto yaml = [&](const char* cards) {
        return "server: {host: 127.0.0.1, port: 0, http-threads: 4, kernels: libref,\n"
               "         operator-key-env: RAD_PARITY_KEY, debug-accept-reference-kernels: true}\n"
               "defaults: {max-num-seqs: 2, gpu-memory-mib: 200, num-speculative-tokens: 0, tp: 2}\n"
               "models:\n  a: {model: " + model + ", cards: " + cards + "}\n";
    };
    for (bool ppc : { false, true }) {
        const std::string base = log_base();
        decision_e2e::Server s;
        s.host_vram_mib = 512;
        std::vector<std::string> env = child_env(ppc, 4, base);
        if (ppc) env = plus(env, { "BRILLIANCE_PPC=1", "RADIANCE_HOST_DEVICES=4" });
        REQUIRE(s.start_yaml(yaml("[0, 1]"), env));
        for (const char* cards : { "[0, 1]", "[0, 2]" }) {
            Call c;
            c.headers = kOperatorAuth;
            std::string out;
            const int st = c.send(s.port, "POST", "/admin/reload/check", yaml(cards)) ? c.read(&out) : -1;
            const bool refused = ppc && cards[4] == '2';
            CHECK_EQ(st, refused ? 400 : 200);
            const std::string words = refusal_text(Refuse::ModelCardsFixed, { "a", "2", "0" });
            if (refused && !has(json::parse(out, nullptr, false).dump(), words)) {
                fprintf(stderr, "    the reload check answered: %s\n", out.c_str());
                CHECK(false);
            }
        }
        CHECK(!has(reply(s.port, words(6, 40), 4, "a"), "status "));
        CHECK_EQ(s.stop(), 0);
    }
}

/* An admin unload, then a request that loads the model again, three times over: the rank processes
 * stay, and every load is a session of its own. */
TEST(an_unload_and_the_load_after_it) {
    REQUIRE(world().ok);
    const Run job = check("", Ppc::Equal, "", [&](bool ppc) {
        Run r;
        const std::string base = log_base();
        decision_e2e::Server s;
        s.host_vram_mib = 512;
        std::vector<std::string> args = { "--tp", "2", "--max-num-seqs", "2", "--num-speculative-tokens", "0",
                                          "--served-model-name", "q", "--operator-key-env", "RAD_PARITY_KEY" };
        if (ppc) args.push_back("--process-per-card");
        r.served = s.start(world().qwen, args,
                           plus(child_env(ppc, 2, base), { "BRILLIANCE_PPC_STOP_GRACE_MS=3000" }));
        if (r.served) {
            r.said = reply(s.port, words(6, 40), 8);
            for (int k = 0; k < 3; ++k) {
                int st = 0;
                post(s.port, "/admin/models/q/unload", json::object(), &st);
                r.said += "unload " + std::to_string(st) + "\n" + reply(s.port, words(6 + k, 40), 8);
            }
            CHECK_EQ(s.stop(), 0);
        }
        r.log = s.output() + rank_logs(base, 2);
        return r;
    });
    CHECK(has(job.log, ".s4)"));   /* the fourth load's session */
}

/* The prefix cache's host tier and its saved copy over an unload: each load is a session of its own, and
 * the next one loads what the last one's ranks wrote. */
TEST(an_unload_keeps_a_saved_prefix_cache) {
    REQUIRE(world().ok);
    REQUIRE(!wide().empty());
    check("", Ppc::Equal, "", [](bool ppc) {
        const std::string file = log_base() + ".pcs";
        return served(wide(), 2, plus(kTier, { "--num-speculative-tokens", "0", "--prefix-cache-mib", "64",
                                               "--prefix-cache-save", file, "--served-model-name", "q",
                                               "--operator-key-env", "RAD_PARITY_KEY" }),
                      [](int port) {
                          std::string s;
                          for (int k = 0; k < 3; ++k) {
                              for (int i = 0; i < 2; ++i) s += reply(port, words(30 + i, 300), 12);
                              settle();
                              int st = 0;
                              post(port, "/admin/models/q/unload", json::object(), &st);
                              s += "unload " + std::to_string(st) + "\n";
                          }
                          return s + reply(port, words(30, 300), 12);
                      })(ppc);
    });
}

/* A Hugging Face hub on 127.0.0.1 with one container, which counts what it is asked. */
struct Hub {
    httplib::Server srv;
    std::thread th;
    std::string bytes = tiny::read_text(world().by_name);
    std::atomic<int> listings{ 0 }, files{ 0 };
    int port = 0;
    Hub() {
        srv.Get(R"(/api/models/.*)", [this](const httplib::Request&, httplib::Response& r) {
            ++listings;
            r.set_content(json::array({ { { "type", "file" }, { "path", "m.rad" }, { "size", bytes.size() } } }).dump(),
                          "application/json");
        });
        srv.Get(R"(/[^/]+/[^/]+/resolve/.*)", [this](const httplib::Request&, httplib::Response& r) {
            ++files;
            r.set_content(bytes, "application/octet-stream");
        });
        port = srv.bind_to_any_port("127.0.0.1");
        th = std::thread([this] { srv.listen_after_bind(); });
        srv.wait_until_ready();
    }
    ~Hub() {
        srv.stop();
        th.join();
    }
    std::string endpoint() const { return "HF_ENDPOINT=http://127.0.0.1:" + std::to_string(port); }
    std::string said() const {
        return "hub: " + std::to_string(listings) + " listings, " + std::to_string(files) + " files\n";
    }
};
const char* const kRepo = "radiance-test-owner/radiance-test-model";

/* A model named by its repository: one check and one download a load, whatever the ranks. The second
 * load checks again, as one process does. */
TEST(a_model_named_by_its_repository) {
    REQUIRE(world().ok);
    const Run job = check("", Ppc::Equal, "", [](bool ppc) {
        tiny::TempDir cache("parity_hf");
        Hub hub;
        return served(kRepo, 2, plus(kNoDraft, { "--download-dir", cache / "hf", "--served-model-name", "q",
                                                 "--operator-key-env", "RAD_PARITY_KEY" }),
                      [&](int port) {
                          std::string s = hub.said() + reply(port, words(6, 40), 8);
                          int st = 0;
                          post(port, "/admin/models/q/unload", json::object(), &st);
                          return s + "unload " + std::to_string(st) + "\n" + reply(port, words(7, 40), 8) + hub.said();
                      },
                      { hub.endpoint() })(ppc);
    });
    CHECK(has(job.said, ", 1 files"));
}

/* A model a reload adds: the leader fetches it and tells its followers where it is. */
TEST(a_reload_that_adds_a_repository) {
    REQUIRE(world().ok);
    check("", Ppc::Equal, "", [](bool ppc) {
        Run r;
        tiny::TempDir cache("parity_hf");
        Hub hub;
        const std::string base = log_base();
        const std::string head =
            "server: {host: 127.0.0.1, port: 0, http-threads: 4, kernels: libref,\n"
            "         operator-key-env: RAD_PARITY_KEY, debug-accept-reference-kernels: true,\n"
            "         download-dir: " + json(std::string(cache / "hf")).dump() + "}\n"
            "defaults: {max-num-seqs: 2, gpu-memory-mib: 200, num-speculative-tokens: 0, tp: 2}\n"
            "models:\n  a: {model: " + json(world().qwen).dump() + ", preload: true}\n";
        decision_e2e::Server s;
        s.host_vram_mib = 512;
        std::vector<std::string> env = plus(child_env(ppc, 2, base), { hub.endpoint() });
        if (ppc) env = plus(env, { "BRILLIANCE_PPC=1", "RADIANCE_HOST_DEVICES=2" });
        r.served = s.start_yaml(head, env);
        if (r.served) {
            r.said = reply(s.port, words(6, 40), 8, "a") + hub.said();
            std::ofstream(s.yaml_path) << head << "  b: {model: " << kRepo << "}\n";
            int st = 0;
            post(s.port, "/admin/reload", json::object(), &st);
            r.said += "reload " + std::to_string(st) + "\n" + reply(s.port, words(7, 40), 8, "b") + hub.said();
            CHECK_EQ(s.stop(), 0);
        }
        r.log = s.output() + rank_logs(base, 2);
        return r;
    });
}

/* A control vector looked for among the published ones: the leader asks the hub, and its followers take
 * what it found, or nothing, without asking again. */
TEST(a_control_vector_looked_for_on_the_hub) {
    REQUIRE(world().ok);
    const Run job = check("", Ppc::Equal, "", [](bool ppc) {
        tiny::TempDir cache("parity_hf");
        Hub hub;
        return served(world().qwen, 2, plus(kNoDraft, { "--control-vector-slots", "2", "--download-dir", cache / "hf" }),
                      [&](int port) { return reply(port, words(6, 40), 8) + hub.said(); }, { hub.endpoint() })(ppc);
    });
    CHECK(!has(job.said, "hub: 0 listings"));
}

/* A repository nobody can fetch is reported once, by name, and no rank starts. */
TEST(a_repository_that_cannot_be_fetched) {
    for (bool ppc : { false, true }) {
        tiny::TempDir cache("parity_hf");
        const std::string base = log_base();
        decision_e2e::Server s;
        s.quiet = true;
        std::vector<std::string> args = { "--tp", "2", "--download-dir", cache / "hf" };
        if (ppc) args.push_back("--process-per-card");
        CHECK(!s.start(kRepo, args, child_env(ppc, 2, base)));
        CHECK_EQ(s.wait_exit(60), 1);
        const std::string log = s.output() + rank_logs(base, 2), tag = "fetching it as a Hugging Face repo into";
        const size_t at = log.find(tag);
        CHECK(has(log, std::string("--model ") + kRepo + ": not a path here"));
        CHECK(at != std::string::npos && log.find(tag, at + 1) == std::string::npos);
        CHECK(!has(log, "differs from rank 0"));
        CHECK_EQ(has(log, "no rank was started"), ppc);
    }
}

#endif

RAD_TEST_MAIN()
