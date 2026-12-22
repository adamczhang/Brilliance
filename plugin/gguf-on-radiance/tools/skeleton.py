#!/usr/bin/env python3
"""P0: turn the Coder GGUF into a "skeleton" checkpoint that rad-convert can read.

Radiance cannot open this GGUF itself (tensor type 42 means something else to it, and its
qwen4exp reader refuses ssm_out's 256-value blocks), so the converter reads a safetensors
checkpoint under the GGUF's own tensor names instead:

  * block-quantised tensors: I8 stubs of the right shape, left as holes in a sparse file. The
    ggufimport quantiser ignores them and reads the GGUF.
  * float tensors: the real data, with the delta net's value heads regrouped as core's GGUF
    reader regroups them.
  * what core derives while reading a GGUF: ssm_a_log, the PLE hash constants, and the metadata
    spellings (core/format/checkpoint.cpp: meta_from_gguf, qwen4exp_layouts; v2.9.0).

Also writes recipe.txt (every block tensor to ggufimport), and rebuilds tokenizer.json,
tokenizer_config.json and the chat template from the GGUF's metadata (tools/tokenizer.py).
With --mmproj the vision tower goes in too, as float tensors (tools/vision.py).
With --mtp-list and --mtp-donor, so does the draft head of another container (tools/drafter.py)."""
import argparse
import itertools
import json
import math
import os
import shutil
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # also under python -I
import drafter  # noqa: E402
import gguflib  # noqa: E402
import tokenizer  # noqa: E402
import vision  # noqa: E402

HEAD_ROWS = ("attn_qkv.weight", "ssm_conv1d.weight", "attn_gate.weight")   # last `inner` rows
PER_HEAD = ("ssm_alpha.weight", "ssm_beta.weight", "ssm_a", "ssm_dt.bias")  # `hv` rows
ENGINE_PATTERNS = (
    "*ffn_gate_up_exps*", "*ffn_down_exps*", "*attn_qkv*",
    "*attn_gate*", "*ssm_out*", "*attn_q.*", "*attn_k.*", "*attn_v.*", "*attn_output*",
    "*shexp*", "*attn_qg*", "*ple_ngram*", "*token_embd*", "output.weight",
)


def regroup_rows(data, n_rows, vrows, hv, hk):
    """GGUF head r*hk + k -> grouped head k*R + r, over the last `vrows` of `n_rows` rows."""
    if n_rows < vrows or len(data) % n_rows or vrows % hv:
        raise ValueError("tensor does not hold whole value heads")
    row = len(data) // n_rows
    base, unit, ratio = (n_rows - vrows) * row, vrows // hv * row, hv // hk
    out = bytearray(data)
    for p in range(hv):
        dst = (p % hk) * ratio + p // hk
        out[base + dst * unit:base + (dst + 1) * unit] = data[base + p * unit:base + (p + 1) * unit]
    return bytes(out)


def stringify(kind, value):
    """core's pass-through spelling of a GGUF key (arrays summarised)."""
    if isinstance(value, list):
        if value and len(value) <= 8 and all(isinstance(v, int) for v in value):
            return ",".join(str(int(v)) for v in value)
        return f"[{len(value)} values]"
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)[:240]


def config_from(g):
    a = "qwen4exp"
    if g.get("general.architecture") != a:
        raise ValueError("this skeleton generator only knows qwen4exp")

    def gi(key, default=0):
        return int(g.get(f"{a}.{key}", default))

    cfg = {}

    def put(dotted, value):
        node = cfg
        *path, leaf = dotted.split(".")
        for p in path:
            node = node.setdefault(p, {})
        node[leaf] = value

    for key, (kind, value) in g.kv.items():
        if key.startswith(a + "."):
            put(key, stringify(kind, value))

    n_ff = gi("expert_feed_forward_length", gi("feed_forward_length"))
    token = g.tensors.get("token_embd.weight")
    cfg.update({
        "model_type": a,
        "_name_or_path": g.get("general.name", a),
        "num_hidden_layers": gi("block_count"),
        "hidden_size": gi("embedding_length"),
        "num_attention_heads": gi("attention.head_count"),
        "num_key_value_heads": gi("attention.head_count_kv", gi("attention.head_count")),
        "head_dim": gi("attention.key_length"),
        "intermediate_size": n_ff,
        "max_position_embeddings": gi("context_length"),
        "num_experts": gi("expert_count"),
        "num_experts_per_tok": gi("expert_used_count"),
        "num_shared_experts": gi("expert_shared_count"),
        "rms_norm_eps": float(g.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-6)),
        "rope_theta": float(g.get(f"{a}.rope.freq_base", 10000.0)),
        "output_gate_type": "sigmoid",
        "gguf_source": "1",
    })
    if token is not None:
        cfg["vocab_size"] = token.shape[0]

    put("qwen4exp.gguf_source", "1")
    for alias, key in (("hc_count", "hyper_connection.count"),
                       ("hc_lowrank", "hyper_connection.low_rank"),
                       ("ssm.key_head_dim", "ssm.state_size"),
                       ("ssm.key_head_count", "ssm.group_count"),
                       ("ssm.conv_kernel", "ssm.conv_kernel"),
                       ("indexer_n_heads", "attention.indexer.head_count"),
                       ("indexer_head_dim", "attention.indexer.key_length"),
                       ("indexer_budget", "attention.indexer.top_k"),
                       ("ngram_size", "ple.ngram_size"),
                       ("heads_per_ngram", "ple.heads_per_ngram"),
                       ("ple_conv_kernel_size", "ple.conv_kernel")):
        put(f"qwen4exp.{alias}", str(gi(key)))

    state, inner = gi("ssm.state_size"), gi("ssm.inner_size")
    value_dim = gi("ssm.value_head_dim", state)
    if state <= 0 or inner <= 0 or value_dim <= 0 or inner % value_dim:
        raise ValueError("bad ssm geometry")
    put("qwen4exp.ssm.value_head_dim", str(value_dim))
    put("qwen4exp.ssm.value_head_count", str(inner // value_dim))

    ratios = {v for v in g.get(f"{a}.attention.compress_ratios", []) if v > 1}
    if len(ratios) != 1:
        raise ValueError("expected exactly one compress ratio above 1")
    put("qwen4exp.indexer_compress_ratio", str(ratios.pop()))

    heads = max(gi("ple.ngram_size") - 1, 0) * gi("ple.heads_per_ngram")
    if heads and gi("embedding_length_per_layer_input"):
        put("qwen4exp.ple_embed_dim", str(heads * gi("embedding_length_per_layer_input")))
    eos = g.get(f"{a}.ple.eos_token_id", g.get("tokenizer.ggml.eos_token_id"))
    if eos is not None:
        put("qwen4exp.eos_token_id", str(eos))
    divisor = gi("make_ngram_vocab_size_divisible_by", 128)
    put("qwen4exp.make_ngram_vocab_size_divisible_by", str(divisor))
    base = gi("ngram_vocab_size_base") or (g.get(f"{a}.ple.head_vocab_sizes") or [0])[0]
    if base:
        put("qwen4exp.ngram_vocab_size_base", str(base))

    if gi("rope.dimension_count") and cfg["head_dim"]:
        factor = gi("rope.dimension_count") / cfg["head_dim"]
        put("text_config.rope_parameters.partial_rotary_factor", f"{factor:.17g}")
    sections = [v for v in g.get(f"{a}.rope.dimension_sections", []) if v > 0][:3]
    if len(sections) == 3:
        text = " ".join(map(str, sections))
        for prefix in ("", "text_config."):
            put(prefix + "rope_parameters.mrope_section", text)
            put(prefix + "rope_parameters.mrope_interleaved", "1")
    layers = g.get(f"{a}.ple.layers")
    if layers:
        cfg["ple_layer_ids"] = ",".join(str(v + 1) for v in layers)
    return cfg


def ple_key(g, path):
    """{name: bf16 bytes} of the n-gram key projection, which the Q2_0 build's GGUF holds quantised."""
    names = [n for n, t in g.tensors.items() if n.endswith(".ple_key.weight") and t.type not in gguflib.FLOAT_TYPES]
    if not names:
        return {}
    if not path:
        raise SystemExit(f"{names[0]} is quantised in this GGUF: supply the original BF16 projection with --ple-key FILE")
    if len(names) != 1:
        raise ValueError("expected a single quantised PLE key")
    with open(path, "rb") as f:
        data = f.read(2 * g.tensors[names[0]].count + 1)
    if len(data) != 2 * g.tensors[names[0]].count:
        raise SystemExit(f"{path}: {len(data)} bytes, not {names[0]}'s {g.tensors[names[0]].shape} in bf16")
    return {names[0]: data}


def tensors_from(g, stub="I8", plain=None):
    """Yields (name, dtype, shape, nbytes, data or None for a stub). plain: {name: bf16 bytes} to store in place of blocks."""
    a = "qwen4exp"
    hk = int(g.get(f"{a}.ssm.group_count", 0))
    hv = int(g.get(f"{a}.ssm.time_step_rank", 0))
    inner = int(g.get(f"{a}.ssm.inner_size", 0))
    regroup = hk > 0 and hv > hk
    if regroup and (hv % hk or inner % hv):
        raise ValueError("value heads do not divide into key groups")

    for name, t in g.tensors.items():
        if t.type not in gguflib.TYPES:
            raise ValueError(f"{name}: GGUF type {t.type} is not handled")
        if plain and name in plain:
            yield name, "BF16", t.shape, len(plain[name]), plain[name]
            continue
        if t.type not in gguflib.FLOAT_TYPES:
            yield name, stub, t.shape, t.count * {"I8": 1, "BF16": 2}[stub], None
            continue
        data = g.data(name)
        dtype = gguflib.FLOAT_TYPES[t.type]
        if dtype == "F16":
            # The arch declares bf16 and rad-convert will not narrow f16 to it; f32 holds every
            # f16 value exactly and is narrowed like the GGUF's other f32 tensors.
            data = struct.pack(f"<{t.count}f", *struct.unpack(f"<{t.count}e", data))
            dtype = "F32"
        leaf = name.split(".", 2)[-1]
        layer = name.rsplit(".", name.count(".") - 1)[0] if name.startswith("blk.") else None
        if regroup and layer and f"{layer}.ssm_out.weight" in g.tensors:
            if leaf in HEAD_ROWS:
                data = regroup_rows(data, t.shape[0], inner, hv, hk)
            elif leaf in PER_HEAD:
                data = regroup_rows(data, t.shape[0], hv, hv, hk)
        yield name, dtype, t.shape, len(data), data
        if leaf == "ssm_a" and layer:
            # llama.cpp stores -exp(A_log); the kernels read A_log. `data` is already regrouped.
            if t.type != 0:
                raise ValueError(f"{name}: expected F32")
            values = struct.unpack(f"<{t.count}f", data)
            if any(not v < 0 for v in values):
                raise ValueError(f"{name}: every entry must be negative")
            log = struct.pack(f"<{t.count}f", *(math.log(-v) for v in values))
            yield f"{layer}.ssm_a_log", "F32", t.shape, len(log), log

    layers = g.get(f"{a}.ple.layers")
    if layers:
        layer = layers[0]
        for suffix, key in (("ple_mult", "layer_multipliers"),
                            ("ple_vocab_sizes", "head_vocab_sizes"),
                            ("ple_offsets", "head_offsets")):
            values = g.get(f"{a}.ple.{key}")
            if not values:
                raise ValueError(f"the GGUF lacks {a}.ple.{key}")
            blob = struct.pack(f"<{len(values)}q", *values)
            yield f"blk.{layer}.{suffix}", "I64", [len(values)], len(blob), blob


def mark_sparse(f):
    """On Windows, seeking alone can allocate the entire I8 placeholder file."""
    if os.name != "nt":
        return
    import ctypes
    import msvcrt
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    returned = ctypes.c_ulong()
    handle = ctypes.c_void_p(msvcrt.get_osfhandle(f.fileno()))
    if not kernel.DeviceIoControl(handle, 0x900C4, None, 0, None, 0,  # FSCTL_SET_SPARSE
                                 ctypes.byref(returned), None):
        raise ctypes.WinError(ctypes.get_last_error())


def write_safetensors(path, tensors):
    tensors = list(tensors)
    header, offset = {}, 0
    for name, dtype, shape, size, _ in tensors:
        if name in header:
            raise ValueError(f"duplicate checkpoint tensor: {name}")
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    stubs = 0
    with open(path, "xb") as f:
        mark_sparse(f)
        f.write(struct.pack("<Q", len(blob)) + blob)
        start = f.tell()
        for name, _, _, size, data in tensors:
            if data is None:
                stubs += size
                f.seek(size, os.SEEK_CUR)
            else:
                f.write(data)
        f.truncate(start + offset)
    return len(tensors), stubs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gguf", help="the GGUF (first shard of a split one)")
    ap.add_argument("out", help="skeleton directory to create (must be empty or absent)")
    ap.add_argument("--src-path", help="path of the GGUF as the converter will see it "
                                       "(default: the input's absolute path)")
    ap.add_argument("--mmproj", help="the mmproj GGUF, to carry the vision tower")
    ap.add_argument("--tokenizer", help="a tokenizer.json to copy in place of the rebuilt one")
    ap.add_argument("--quant-method", default="gguf",
                    help="quantization_config.quant_method, which with the architecture selects "
                         "the arch plugin (default gguf, for the GGUF-serving arch; empty: none)")
    ap.add_argument("--stub-dtype", choices=("I8", "BF16"), default="I8",
                    help="BF16 stubs let the stock bf16 arch plan the skeleton, which checks the "
                         "names, shapes and metadata (rad-convert --plan-only)")
    ap.add_argument("--ple-key", help="the n-gram key projection as raw bf16, used only when the "
                                      "GGUF holds it quantised")
    ap.add_argument("--mtp-list", help="`rad-info -v` of a container with the MTP draft head")
    ap.add_argument("--mtp-donor", help="that container, for the head's plain tensors")
    ap.add_argument("--mtp-as-is", action="store_true",
                    help="copy the donor's norm gains unchanged (the donor already stores the gain, "
                         "as the served Coder container does), instead of adding one")
    args = ap.parse_args(argv)
    if bool(args.mtp_list) != bool(args.mtp_donor):
        ap.error("--mtp-list and --mtp-donor go together")
    if args.mtp_as_is and not args.mtp_list:
        ap.error("--mtp-as-is needs --mtp-list and --mtp-donor")

    g = gguflib.GGUF(args.gguf)
    plain = ple_key(g, args.ple_key)
    os.makedirs(args.out, exist_ok=True)
    if os.listdir(args.out):
        sys.exit(f"{args.out} is not empty")
    mm = vision.load(args.mmproj) if args.mmproj else None
    with open(os.path.join(args.out, "config.json"), "x") as f:
        cfg = config_from(g)
        if args.quant_method:
            cfg["quantization_config"] = {"quant_method": args.quant_method}
        if mm:
            cfg.update(vision.config(mm, g.get("tokenizer.ggml.tokens")))
        if args.mtp_list:
            cfg.update(drafter.config(args.mtp_list))
        json.dump(cfg, f, indent=1)
    parts = tensors_from(g, args.stub_dtype, plain)
    if mm:
        parts = itertools.chain(parts, vision.tensors(mm))
        vision.write(mm, args.out)
    if args.mtp_list:
        parts = itertools.chain(parts, drafter.tensors(args.mtp_list, args.mtp_donor, args.mtp_as_is))
    n, stubs = write_safetensors(os.path.join(args.out, "model.safetensors"), parts)
    if g.get("tokenizer.ggml.model"):
        tokenizer.write(g, args.out, skip_json=bool(args.tokenizer))
    if args.tokenizer:
        with open(args.tokenizer, "rb") as src, open(os.path.join(args.out, "tokenizer.json"), "xb") as dst:
            shutil.copyfileobj(src, dst)
    src = args.src_path or os.path.abspath(args.gguf)
    with open(os.path.join(args.out, "recipe.txt"), "x", encoding="utf-8", newline="\n") as f:
        if args.mtp_list:
            f.writelines(line + "\n" for line in drafter.recipe(args.mtp_list))
        for pattern in ENGINE_PATTERNS:
            globs = [pattern]
            if args.mtp_list and pattern.startswith("*") and "embd" not in pattern \
                    and "ngram" not in pattern:
                # The head is layer 48 and some of its plain weights match these patterns: keep
                # the trunk's rules to layers 0-47.
                globs = [f"blk.{n}.{pattern}" for n in range(cfg["num_hidden_layers"])]
            for glob in globs:
                f.write(f"{glob}  ggufimport src={src}\n")
    print(f"{args.out}: {n} tensors, {stubs / 2**30:.2f} GiB of it holes ({args.stub_dtype} stubs)")


if __name__ == "__main__":
    main()
