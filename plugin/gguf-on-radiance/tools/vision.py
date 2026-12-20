"""The vision tower, from the mmproj GGUF into the skeleton under the checkpoint names Radiance's
Qwen-VL tower reads (arch/common/rad_block_vit.h). Float data only, so the stock kernels serve it.

Nothing here is quantised: BF16 matrices are copied as they are, F32 vectors are narrowed by the
converter like any other float tensor. The one rearrangement is the patch embedding, which
llama.cpp splits into one 2-D convolution a frame."""
import json
import os

import gguflib

# GGUF leaf -> checkpoint leaf, per block
BLOCK = {"ln1": "norm1", "ln2": "norm2", "attn_qkv": "attn.qkv", "attn_out": "attn.proj",
         "ffn_up": "mlp.linear_fc1", "ffn_down": "mlp.linear_fc2"}
TOKENS = {"image_token_id": "<|image_pad|>", "video_token_id": "<|video_pad|>",
          "vision_start_token_id": "<|vision_start|>", "vision_end_token_id": "<|vision_end|>"}
# The mmproj states no resize bounds: Qwen3-VL's published processor defaults.
SIZE = {"shortest_edge": 65536, "longest_edge": 16777216}


def load(path):
    v = gguflib.GGUF(path)
    if v.get("general.architecture") != "clip" or v.get("clip.projector_type") != "qwen3vl_merger":
        raise ValueError("expected a Qwen3-VL mmproj")
    if any(v.get("clip.vision.is_deepstack_layers", [])):
        raise ValueError("this tower has deepstack taps, which the qwen4exp arch does not serve")
    return v


def config(v, tokens):
    def gi(key):
        return int(v.get(f"clip.vision.{key}"))

    side = gi("image_size") // gi("patch_size")
    cfg = {"vision_config": {
        "depth": gi("block_count"), "hidden_size": gi("embedding_length"),
        "num_heads": gi("attention.head_count"),
        "intermediate_size": gi("feed_forward_length"), "patch_size": gi("patch_size"),
        "temporal_patch_size": 2, "in_channels": 3,
        "spatial_merge_size": gi("spatial_merge_size"),
        "out_hidden_size": gi("projection_dim"), "num_position_embeddings": side * side,
        "hidden_act": "gelu_pytorch_tanh",
    }}
    ids = {t: i for i, t in enumerate(tokens)}
    for key, token in TOKENS.items():
        cfg[key] = ids[token]
    return cfg


def preprocessor(v):
    return {"patch_size": int(v.get("clip.vision.patch_size")), "temporal_patch_size": 2,
            "merge_size": int(v.get("clip.vision.spatial_merge_size")),
            "image_mean": v.get("clip.vision.image_mean"),
            "image_std": v.get("clip.vision.image_std"), "size": SIZE}


def tensors(v):
    """Yields (name, dtype, shape, nbytes, data), as skeleton.tensors_from does."""
    used = set()

    def one(src, dst):
        t = v.tensors[src]
        data = v.data(src)
        used.add(src)
        return "model.visual." + dst, gguflib.FLOAT_TYPES[t.type], t.shape, len(data), data

    # [width, C, ps, ps] per frame -> [width, C, frames, ps, ps]
    a, b = (v.tensors[n] for n in ("v.patch_embd.weight", "v.patch_embd.weight.1"))
    if a.shape != b.shape or a.type != b.type or a.type != 0 or len(a.shape) != 4:
        raise ValueError("unexpected patch embedding")
    f0, f1 = v.data("v.patch_embd.weight"), v.data("v.patch_embd.weight.1")
    used.update(("v.patch_embd.weight", "v.patch_embd.weight.1"))
    plane = a.shape[2] * a.shape[3] * 4
    joined = b"".join(f[i:i + plane] for i in range(0, len(f0), plane) for f in (f0, f1))
    shape = [a.shape[0], a.shape[1], 2, a.shape[2], a.shape[3]]
    yield "model.visual.patch_embed.proj.weight", "F32", shape, len(joined), joined
    yield one("v.patch_embd.bias", "patch_embed.proj.bias")
    yield one("v.position_embd.weight", "pos_embed.weight")
    for i in range(int(v.get("clip.vision.block_count"))):
        for src, dst in BLOCK.items():
            for leaf in ("weight", "bias"):
                yield one(f"v.blk.{i}.{src}.{leaf}", f"blocks.{i}.{dst}.{leaf}")
    for src, dst in (("v.post_ln", "merger.norm"), ("mm.0", "merger.linear_fc1"),
                     ("mm.2", "merger.linear_fc2")):
        for leaf in ("weight", "bias"):
            yield one(f"{src}.{leaf}", f"{dst}.{leaf}")
    left = set(v.tensors) - used
    if left:
        raise ValueError(f"mmproj tensors with no place in the tower: {sorted(left)[:4]}")


def write(v, out):
    with open(os.path.join(out, "preprocessor_config.json"), "x") as f:
        json.dump(preprocessor(v), f, indent=1)
