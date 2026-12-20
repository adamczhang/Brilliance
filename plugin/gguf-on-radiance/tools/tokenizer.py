#!/usr/bin/env python3
"""Rebuild tokenizer.json, tokenizer_config.json and the chat template from a GGUF's own metadata.

Only the vocabulary this model uses is handled: byte-level BPE (`tokenizer.ggml.model` gpt2) with
llama.cpp's `qwen35` pre-tokeniser. The split pattern is the one Radiance's GGUF reader uses for
that name (core/text/tokenizer_json.cpp, v2.9.0). Anything else is refused, not guessed."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # also under python -I
import gguflib  # noqa: E402

QWEN35_SPLIT = (r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
                r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
                r"|\s*[\r\n]+|\s+(?!\S)|\s+")
NORMAL, CONTROL, USER_DEFINED, UNUSED = 1, 3, 4, 5


def build(g):
    """(tokenizer.json, tokenizer_config.json, chat template or None) as Python objects."""
    model, pre = g.get("tokenizer.ggml.model"), g.get("tokenizer.ggml.pre")
    if model != "gpt2" or pre != "qwen35":
        raise ValueError(f"only gpt2/qwen35 is handled, this GGUF says {model}/{pre}")
    tokens = g.get("tokenizer.ggml.tokens")
    types = g.get("tokenizer.ggml.token_type")
    merges = g.get("tokenizer.ggml.merges")
    if not tokens or not merges or len(types) != len(tokens):
        raise ValueError("incomplete tokenizer metadata")

    vocab, added = {}, []
    for i, (text, kind) in enumerate(zip(tokens, types)):
        if kind == NORMAL:
            vocab[text] = i
        elif kind in (CONTROL, USER_DEFINED):
            added.append({"id": i, "content": text, "single_word": False, "lstrip": False,
                          "rstrip": False, "normalized": False, "special": kind == CONTROL})
        elif kind != UNUSED:
            raise ValueError(f"token {i}: unhandled type {kind}")

    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
                  "use_regex": False}
    tokenizer = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": QWEN35_SPLIT}, "behavior": "Isolated",
             "invert": False},
            byte_level]},
        "post_processor": dict(byte_level),
        "decoder": dict(byte_level),
        "model": {"type": "BPE", "dropout": None, "unk_token": None,
                  "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": False,
                  "byte_fallback": False, "ignore_merges": False, "vocab": vocab, "merges": merges},
    }

    config = {"tokenizer_class": "Qwen2Tokenizer",
              "add_bos_token": bool(g.get("tokenizer.ggml.add_bos_token", False)),
              "add_eos_token": bool(g.get("tokenizer.ggml.add_eos_token", False))}
    for key, name in (("bos_token_id", "bos_token"), ("eos_token_id", "eos_token"),
                      ("padding_token_id", "pad_token")):
        i = g.get("tokenizer.ggml." + key)
        # a bos id the GGUF states but never adds (add_bos_token false) is a placeholder
        if i is not None and (name != "bos_token" or config["add_bos_token"]):
            config[name] = tokens[i]
    return tokenizer, config, g.get("tokenizer.chat_template")


def write(g, out, *, skip_json=False):
    tokenizer, config, template = build(g)
    for name, obj in (("tokenizer.json", tokenizer), ("tokenizer_config.json", config)):
        if skip_json and name == "tokenizer.json":
            continue
        with open(os.path.join(out, name), "x", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f, ensure_ascii=False)
    if template:
        with open(os.path.join(out, "chat_template.jinja"), "x", encoding="utf-8", newline="\n") as f:
            f.write(template)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: tokenizer.py MODEL.gguf OUT_DIR")
    os.makedirs(sys.argv[2], exist_ok=True)
    write(gguflib.GGUF(sys.argv[1]), sys.argv[2])
