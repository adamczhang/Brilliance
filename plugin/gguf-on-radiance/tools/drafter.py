"""The MTP draft head, taken from a Radiance container that already holds one.

rad-convert copies a weight from a --reuse container when encoding, quantiser, options and shape
match. So the skeleton only has to declare the head under the checkpoint names the architecture
maps (Hugging Face's `mtp.` spellings) and the recipe has to repeat the donor's rules:

  * quantised weights: BF16 holes of the right shape (the planes come from the donor);
  * plain bf16 weights: the donor's own bytes.

The donor is described by `rad-info -v` output."""
import re
import struct

LAYER = "blk.48."
_ENTRY = re.compile(r"^\s+((?:mtp|blk\.48)\.[\w.]+)\s+(\S+)\s+(\d+(?:x\d+)*)\s+[\d.]+ \w+\s+"
                    r"@(\d+)\s+(.+?)\s*$")
_HC = {"attn_hc": "mtp.layers.0.attn_hyper_connection",
       "ffn_hc": "mtp.layers.0.mlp_hyper_connection",
       "output_hc": "mtp.hyper_connection_mixer"}
_HC_PART = {"norm": "hc_norm", "down": "input_mix_weight_down", "up": "input_mix_weight_up",
            "inject": "block_inject_weight"}
_BLOCK = {"attn_qg": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
          "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
          "attn_k_norm": "self_attn.k_norm", "attn_q_norm": "self_attn.q_norm",
          "qsa_qk": "self_attn.indexer.index_qk_proj",
          "qsa_q_norm": "self_attn.indexer.q_layernorm",
          "qsa_k_norm": "self_attn.indexer.k_layernorm",
          "ffn_gate_inp": "mlp.gate", "ffn_gate_shexp": "mlp.shared_expert_gate",
          "ffn_down_shexp": "mlp.shared_expert.down_proj"}


def entries(listing):
    """{target name: (encoding, shape, offset, rule)} for the head's weights."""
    found = {}
    with open(listing, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _ENTRY.match(line)
            if m:
                name, enc, shape, offset, rule = m.groups()
                if name in found:
                    raise ValueError(f"duplicate draft tensor: {name}")
                found[name] = (enc, [int(v) for v in shape.split("x")], int(offset), rule)
    if "mtp.draft_head.weight" not in found or LAYER + "attn_qg.weight" not in found:
        raise ValueError(f"{listing}: no draft head listed (rad-info -v of the donor)")
    return found


def sources(name, shape):
    """The checkpoint tensors behind one container weight: [(name, shape)], concatenated rows."""
    stem = name.removesuffix(".weight")
    expert = re.match(r"blk\.48\.ffn_(gate_up|down)_exps\.(\d+)$", stem)
    if expert or stem == LAYER + "ffn_gate_up_shexp":
        pre = (f"mtp.layers.0.mlp.experts.{expert.group(2)}" if expert
               else "mtp.layers.0.mlp.shared_expert")
        if expert and expert.group(1) == "down":
            return [(f"{pre}.down_proj.weight", shape)]
        half = [shape[0] // 2] + shape[1:]
        return [(f"{pre}.gate_proj.weight", half), (f"{pre}.up_proj.weight", half)]
    if stem == "mtp.draft_head":            # made from the model's head by the donor's recipe
        return [("lm_head.weight", shape)]
    if stem.startswith(LAYER):
        return [(f"mtp.layers.0.{_BLOCK[stem[len(LAYER):]]}.weight", shape)]
    hc = re.match(r"mtp\.(attn_hc|ffn_hc|output_hc)_(norm|down|up|inject)$", stem)
    if hc:
        return [(f"{_HC[hc.group(1)]}.{_HC_PART[hc.group(2)]}.weight", shape)]
    return [(name, shape)]                  # mtp.fc_*, mtp.pre_fc_norm_*


def add_one(data):
    """bf16 norm gains, plus one. A Hugging Face Qwen4 checkpoint (and the donor) stores gain - 1;
    a GGUF stores the gain, and the GGUF arch reads it so (wadd = 0). Copied unchanged, the head
    drafted nothing that was ever accepted."""
    n = len(data) // 2
    floats = struct.pack(f"<{n}I", *(u << 16 for u in struct.unpack(f"<{n}H", data)))
    bits = struct.unpack(f"<{n}I", struct.pack(f"<{n}f", *(v + 1.0 for v in struct.unpack(f"<{n}f", floats))))
    return struct.pack(f"<{n}H", *(((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF for b in bits))


def tensors(listing, donor, as_is=False):
    """Yields (name, dtype, shape, nbytes, data or None for a hole), as skeleton.tensors_from.

    as_is: the donor's norm gains are copied unchanged, for a donor that already stores the gain
    (the served Coder container, whose head's gains were patched +1 by hand): re-encoding that
    container's head in place must leave its plain weights as they are."""
    with open(donor, "rb") as f:
        for name, (enc, shape, offset, rule) in entries(listing).items():
            parts = sources(name, shape)
            plain = enc == "bf16" and rule == "checkpoint"
            if plain and len(parts) != 1:
                raise ValueError(f"{name}: a plain weight of several checkpoint tensors")
            for source, dims in parts:
                size = 2
                for d in dims:
                    size *= d
                data = None
                if plain:
                    f.seek(offset)
                    data = f.read(size)
                    if len(data) != size or not any(data):
                        raise ValueError(f"{name}: the donor's bytes are not there")
                    if "norm" in name and not as_is:
                        data = add_one(data)
                yield source, "BF16", dims, size, data


def recipe(listing):
    """Rule lines, to go ahead of the trunk's: the first matching rule decides."""
    rules = {}
    for name, (_, _, _, rule) in entries(listing).items():
        if rule == "checkpoint":
            continue
        pattern = re.sub(r"_exps\.\d+\.", "_exps.*.", name)
        text = rule.replace(",", " ")
        if rules.setdefault(pattern, text) != text:
            raise ValueError(f"{pattern}: the donor quantised it under more than one rule")
    return [f"{pattern}  {text}" for pattern, text in rules.items()]


def config(listing):
    shape = entries(listing)[LAYER + "ffn_gate_inp.weight"][1]
    return {"mtp_num_hidden_layers": 1, "mtp_num_experts": shape[0],
            "mtp_use_dedicated_embeddings": 0}
