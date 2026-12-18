"""mknemochonkgolden.py CKPTDIR OUT.h -- the NemoChonk (mistrallarge5) golden for
tests/engine_e2e_test.cpp.

Mistral's only modelling code for MistralLarge5ForCausalLM is its vLLM fork
(github.com/mistral/Mistral5-NemoChonk-Preview, 16916ca8), whose kernels need CUDA. The reference here is
that code's forward written out in float32 torch, read from vllm/models/mistral/mistral_large5/nvidia/
model.py (blocks, wide-residual reads and writes), wide_residual.py, gdp.py (Gated DeltaProduct:
_expand_householder_updates, compute_log_decay, the silu conv and RMSNormGated over head_v),
moe.py (sigmoid_bias_routing, clamped_relu2, MistralLatentMoE), sparse_mqa.py (MQA at head_dim ** -0.5)
and vllm/models/mistral/common/layer_pattern.py. The decode recurrence follows
tests/models/nemotron_shortcut/test_gdp_kernels.py's _step: decay first, then one delta step per
Householder, q read after the last. The prompt is shorter than the indexer's top 2048, so the sparse
attention selects every earlier token and is dense here.

CKPTDIR holds the tiny checkpoints: run `RAD_E2E_KEEP=1 build/tests/rad_suite_e2e --suite engine_e2e_test nemochonk_` and pass the
directory it prints. The header records the FNV-1a hash of nemochonk/consolidated.safetensors (the test
refuses a golden made from other weights) and at every position of mktinygolden.py's prompt the four
most likely next tokens with their log-probabilities."""
import json, os, re, sys
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

ckpt_dir, out = sys.argv[1], sys.argv[2]
FORK = "16916ca8d880553d3fa46e40715654c1b6d2f2c3"
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPT = json.loads(re.search(r"kTinyGoldPrompt\[\] = (\".*\");",
                              open(os.path.join(here, "tiny_golden.h")).read()).group(1))
ids = list(PROMPT.encode())
TOP = 4


def fnv(path):
    h = 0xcbf29ce484222325
    for b in open(path, "rb").read():
        h = ((h ^ b) * 0x100000001b3) & (2**64 - 1)
    return h


d = os.path.join(ckpt_dir, "nemochonk")
P = json.load(open(os.path.join(d, "params.json")))
raw = load_file(os.path.join(d, "consolidated.safetensors"))
W = {k: (v if v.dtype == torch.uint8 else v.float()) for k, v in raw.items()}
eps = P["norm_eps"]
clamp = P["squared_relu_tanh_clamp_scale"]
gdp, moe = P["gdp"], P["moe"]
max_forget = P["residual"]["wide_residual"]["retention"]["max_forget"]
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


def mxfp4(name):
    """Packed [N, K/2] codes (element 2j in the low nibble) and [N, K/32] e8m0 exponents."""
    c, e = W[name + ".weight"].long(), W[name + ".weight_scale"].float()
    v = torch.stack([E2M1[c & 15], E2M1[c >> 4]], -1).flatten(1)
    return v * torch.exp2(e - 127).repeat_interleave(32, 1)


def mxfp8(x):
    """x through the routed experts' input quantiser: per 32 E4M3 under a power-of-two scale, the
    smallest at or above amax / 448 (the release's SM100 serving path, which the engine mirrors)."""
    g = x.reshape(*x.shape[:-1], -1, 32)
    m, e = torch.frexp(g.abs().amax(-1, keepdim=True) / 448)
    sc = torch.where(m == 0, torch.ones_like(m), torch.ldexp(torch.ones_like(m), e - (m == 0.5).int()))
    return ((g / sc).clamp(-448, 448).to(torch.float8_e4m3fn).float() * sc).reshape(x.shape)


def rms(x, w, e=eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + e) * w


def crelu2(x):
    return torch.relu(clamp * torch.tanh(x / clamp)).square()


def read(logit, X):
    return torch.einsum("s,tsh->th", torch.sigmoid(W[logit]), X)


def write(pre, X, U):
    w = 2 * torch.sigmoid(W[pre + "write_logit"])
    ret = 1 - max_forget * torch.sigmoid(-W[pre + "discount.retention_logit"])
    return X * ret[None, :, None] + U[:, None, :] * w[None, :, None]


def lin(x, name):
    return x @ W[name].T


def gdp_mixer(p, x):
    T = x.shape[0]
    G, hk, hv, hh, kc = (gdp["n_qk_heads"], gdp["qk_head_dim"], gdp["v_head_dim"],
                         gdp["num_householder"], gdp["conv_kernel_size"])
    a = p + "attention."
    mixed = torch.cat([lin(x, a + "wq.weight"), lin(x, a + "wk.weight"), lin(x, a + "wv.weight")], -1)
    cw = torch.cat([W[a + "q_conv1d.weight"], W[a + "k_conv1d.weight"], W[a + "v_conv1d.weight"]], 0)
    pad = torch.cat([mixed.new_zeros(kc - 1, mixed.shape[1]), mixed], 0)
    conv = sum(cw[:, j] * pad[j:j + T] for j in range(kc))
    conv = F.silu(conv)
    q, k, v = conv.split([G * hk, G * hh * hk, G * hh * hv], -1)
    l2 = lambda t: t * torch.rsqrt(t.pow(2).sum(-1, keepdim=True) + 1e-6)
    q = l2(q.view(T, G, hk))
    k = l2(k.view(T, G, hh, hk))
    v = v.view(T, G, hh, hv)
    g = -torch.exp(W[a + "decay.A_log"]) * F.softplus(lin(x, a + "w_decay.weight") +
                                                       W[a + "decay.dt_bias"])
    beta = torch.sigmoid(lin(x, a + "w_beta.weight")).view(T, G, hh)
    S = x.new_zeros(G, hv, hk)
    o = x.new_zeros(T, G, hv)
    for t in range(T):
        S = S * torch.exp(g[t])[:, None, None]
        for j in range(hh):
            kj = k[t, :, j]
            res = v[t, :, j] - torch.einsum("gvk,gk->gv", S, kj)
            S = S + beta[t, :, j][:, None, None] * res[:, :, None] * kj[:, None, :]
        o[t] = torch.einsum("gvk,gk->gv", S, q[t]) / hk ** 0.5
    y = o * F.silu(lin(x, a + "wo_gate.weight").view(T, G, hv))
    y = rms(y, W[a + "o_norm.weight"].view(G, hv)).reshape(T, G * hv)
    return lin(y, a + "wo.weight")


def sdsa_mixer(p, x):
    T, H, D = x.shape[0], P["n_heads"], P["head_dim"]
    a = p + "attention."
    q = lin(x, a + "wq.weight").view(T, H, D)
    k, v = lin(x, a + "wk.weight"), lin(x, a + "wv.weight")
    s = torch.einsum("thd,sd->hts", q, k) * D ** -0.5
    s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
    o = torch.einsum("hts,sd->thd", torch.softmax(s, -1), v).reshape(T, H * D)
    return lin(o, a + "wo.weight")


def latent_moe(m, xs, xf):
    logits = lin(xs, m + "gate.weight")
    scores = torch.sigmoid(logits)
    top = torch.topk(scores + W[m + "router_biases"], moe["num_experts_per_tok"], -1).indices
    wts = scores.gather(1, top)
    wts = wts / wts.sum(-1, keepdim=True) * moe["routed_scale"]
    lat = lin(xs, m + "routed_expert_down_proj.weight")
    routed = torch.zeros_like(lat)
    for e in range(moe["num_experts"]):
        rows, slot = (top == e).nonzero(as_tuple=True)
        if rows.numel() == 0:
            continue
        x = m + f"experts.{e}."
        y = mxfp8(crelu2(mxfp8(lat[rows]) @ mxfp4(x + "w1").T)) @ mxfp4(x + "w2").T
        routed.index_add_(0, rows, y * wts[rows, slot][:, None])
    routed = lin(rms(routed, W[m + "routed_expert_norm.weight"]), m + "routed_expert_up_proj.weight")
    shared = lin(crelu2(lin(xf, m + "shared_experts.w1.weight")), m + "shared_experts.w2.weight")
    return routed + shared


with torch.no_grad():
    X = W["tok_embeddings.weight"][torch.tensor(ids)][:, None, :].repeat(1, 3, 1)
    pat = P["hybrid_layer_pattern"]
    for i, c in enumerate(pat):
        if c not in "M*":
            continue
        ffn = pat[i + 1] if i + 1 < len(pat) and pat[i + 1] in "-E" else None
        p = f"layers.{i}."
        xm = rms(read(p + "attention_connection.reader.read_logit", X), W[p + "attention_norm.weight"])
        if ffn == "E":
            xs = rms(read(p + "shortcut_moe_reader.read_logit", X), W[p + "shortcut_moe_pre_norm.weight"])
        U = gdp_mixer(p, xm) if c == "M" else sdsa_mixer(p, xm)
        X = write(p + "attention_connection.writer.", X, U)
        if ffn:
            f = p if ffn == "E" else f"layers.{i + 1}."
            xf = rms(read(f + "ffn_connection.reader.read_logit", X), W[f + "ffn_norm.weight"])
            if ffn == "E":
                U = latent_moe(f, xs, xf)
            else:
                U = lin(crelu2(lin(xf, f + "ffn.ffn.w1.weight")), f + "ffn.ffn.w2.weight")
            X = write(f + "ffn_connection.writer.", X, U)
    h = rms(read("wide_residual_readout.read_logit", X), W["norm.weight"])
    lp = torch.log_softmax(lin(h, "output.weight"), -1)
v, i = torch.topk(lp, TOP, dim=-1)


def rows(t, fmt):
    return ", ".join("{ " + ", ".join(fmt(x) for x in row) + " }" for row in t)


L = ["/* nemochonk_golden.h -- GENERATED by mknemochonkgolden.py from a float32 transcription of",
     f" * Mistral's vLLM fork ({FORK}) under torch {torch.__version__}; do not edit. */",
     "#pragma once", '#include "tiny_golden.h"', "",
     f"static_assert(kTinyGoldPositions == {len(ids)} && kTinyGoldTop == {TOP}, "
     '"nemochonk_golden.h was made for another prompt");',
     "static const TinyGold kNemoChonkGold = {",
     f"    \"nemochonk\", 0x{fnv(os.path.join(d, 'consolidated.safetensors')):016x}ull,",
     "    { " + rows(i, lambda x: str(int(x))) + " },",
     "    { " + rows(v, lambda x: f"{float(x):.6g}f") + " } };"]
open(out, "w").write("\n".join(L) + "\n")
