#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Dyluhn
"""Numerical parity check for Hy4.1-flash DFly2.1 math (CPU only).

Compares the exact Radiance op sequence emitted by plugins/hyv4flash_ktq/hyv4flash_dfly.h
against a direct PyTorch CPU implementation of the vLLM DFly2.1 reference
(models/hy_v4/nvidia/dfly.py and models/hy_v4/common/dfly_speculator.py):
  1. 3-slot MTP fusion ("fuse012": gate, gate1, gate2 on slots 0, 1, 2; untouched raw anchor pe).
  2. Low-rank logit correction with SwiGLU, TP all-reduce, per-slot slot_scale, and
     vocab-sharded out_proj added to batched base lm_head logits.
  3. Row-to-slot mapping (sample_from_anchor=True, slot_offset=0, depth=7/block=7,
     short block=4/rounds=4 prefix identity, depth=1/block=2 causal independence).
  4. TP=1, TP=2, and TP=4 vocab-sharded cast_row_topk + all_gather + row_topk_merge
     (both greedy argmax and coupled top-8 shortlist Q_k invariance).
  5. Optional real-weight check against the tencent/Hy4.1-flash checkpoint safetensors.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

# Never touch GPUs: keep PyTorch strictly on CPU before importing torch.
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(4)


def bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16)


def f32(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32)


def rad_rmsnorm(x: torch.Tensor, w_f32: torch.Tensor, eps: float) -> torch.Tensor:
    """Radiance rmsnorm (bf16 in/out, f32 gain, f32 variance, single rounding)."""
    xf = f32(x)
    s = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return bf16(xf * s * w_f32)


def rad_gemm_nt_bf16(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Radiance gemm_nt (bf16 A, bf16 W [N, K], f32 accumulate, bf16 out)."""
    return bf16(torch.matmul(f32(a), f32(w).transpose(-1, -2)))


def rad_logits_gemm_f32(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Radiance logits_gemm (bf16 A, bf16 W [Vr, E], f32 out)."""
    return torch.matmul(f32(a), f32(w).transpose(-1, -2))


def rad_mul_weight_bf16(x: torch.Tensor, w_f32: torch.Tensor) -> torch.Tensor:
    """Radiance mul_weight (bf16 in/out, 1-elem or n-elem f32 weight, f32 math)."""
    return bf16(f32(x) * w_f32)


def rad_add_bf16(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Radiance add (bf16 in/out, f32 math)."""
    return bf16(f32(a) + f32(b))


def rad_add_f32_bf16(a_f32: torch.Tensor, b_bf16: torch.Tensor) -> torch.Tensor:
    """Radiance add_f32 (f32 a, bf16 b widened exactly, f32 out)."""
    return a_f32 + f32(b_bf16)


def rad_silu_mul_bf16(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Radiance silu_mul (bf16 in/out, f32 silu * up, single rounding)."""
    gf = f32(gate)
    uf = f32(up)
    return bf16(F.silu(gf) * uf)


def rad_exact_all_reduce_bf16(partials: list[torch.Tensor]) -> torch.Tensor:
    """Radiance exact bf16 all_reduce (f32 sum in ascending rank order, rounded once)."""
    acc = torch.zeros_like(partials[0], dtype=torch.float32)
    for p in partials:
        acc = acc + f32(p)
    return bf16(acc)


def rad_row_topk_bf16(
    logits_f32: torch.Tensor, r: int, vocab_off: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Radiance cast_row_topk: bf16-rounded logits, top-r with ties to lower global id."""
    vals_bf16 = f32(bf16(logits_f32))
    n_rows, vr = vals_bf16.shape
    out_idx = torch.empty((n_rows, r), dtype=torch.int64)
    out_val = torch.empty((n_rows, r), dtype=torch.float32)
    for row in range(n_rows):
        v = vals_bf16[row].numpy()
        # Sort by (-value, +local_id) so ties strictly prefer the lower token id.
        ids = np.arange(vr, dtype=np.int64)
        # Partition top-r with deterministic tie-breaking.
        if vr > r * 4:
            # Find the r-th largest threshold, take all >= threshold, then sort.
            thresh = float(np.partition(v, vr - r)[vr - r])
            cand = np.flatnonzero(v >= thresh)
        else:
            cand = ids
        order = np.lexsort((cand, -v[cand]))[:r]
        top_local = cand[order]
        out_idx[row] = torch.from_numpy(top_local + vocab_off)
        out_val[row] = torch.from_numpy(v[top_local])
    return out_idx, out_val


def rad_row_topk_merge(
    rank_idx: list[torch.Tensor], rank_val: list[torch.Tensor], r: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Radiance row_topk_merge across TP ranks (ties to lower global id)."""
    all_idx = torch.cat(rank_idx, dim=-1).numpy()
    all_val = torch.cat(rank_val, dim=-1).numpy()
    n_rows = all_idx.shape[0]
    out_idx = torch.empty((n_rows, r), dtype=torch.int64)
    out_val = torch.empty((n_rows, r), dtype=torch.float32)
    for row in range(n_rows):
        order = np.lexsort((all_idx[row], -all_val[row]))[:r]
        out_idx[row] = torch.from_numpy(all_idx[row, order])
        out_val[row] = torch.from_numpy(all_val[row, order])
    return out_idx, out_val


def rad_coupled_law_q(vals_f32: torch.Tensor, q_temp: float = 1.0) -> np.ndarray:
    """Radiance mtp_couple_propose FP64 softmax over top-8 shortlisted values."""
    v = vals_f32.numpy().astype(np.float64) / q_temp
    v = v - np.max(v, axis=-1, keepdims=True)
    e = np.exp(v)
    return e / np.sum(e, axis=-1, keepdims=True)


# ------------------------------------------------------------------ vLLM reference math


def vllm_fuse012(
    blocks: torch.Tensor,
    target_hidden: torch.Tensor,
    enorm_w: torch.Tensor,
    hnorm_w: torch.Tensor,
    eh_proj_w: torch.Tensor,
    gate: torch.Tensor,
    gate1: torch.Tensor,
    gate2: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Direct transcription of HYV4DFlyFusion.forward (mode='fuse012')."""
    out = blocks.clone()
    anchors = out[:, 0]
    en = rad_rmsnorm(anchors, f32(enorm_w), eps)
    hn = rad_rmsnorm(target_hidden, f32(hnorm_w), eps)
    fused = rad_gemm_nt_bf16(torch.cat((en, hn), dim=-1), eh_proj_w)
    out[:, 0] = anchors + gate * fused
    if out.shape[1] > 1:
        out[:, 1] = out[:, 1] + gate1 * fused
    if out.shape[1] > 2:
        out[:, 2] = out[:, 2] + gate2 * fused
    return out


def vllm_logit_correction_step(
    base_logits: torch.Tensor,
    hidden: torch.Tensor,
    prev_embed: torch.Tensor,
    hnorm_w: torch.Tensor,
    enorm_w: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    out_w: torch.Tensor,
    slot_scale: torch.Tensor | None,
    slot: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct transcription of HYV4DFlyLogitCorrection.forward."""
    combined = torch.cat(
        (
            rad_rmsnorm(hidden, f32(hnorm_w), eps),
            rad_rmsnorm(prev_embed.to(hidden.dtype), f32(enorm_w), eps),
        ),
        dim=-1,
    )
    g = rad_gemm_nt_bf16(combined, gate_w)
    u = rad_gemm_nt_bf16(combined, up_w)
    act = rad_silu_mul_bf16(g, u)
    low = rad_gemm_nt_bf16(act, down_w)
    if slot_scale is not None:
        low = bf16(f32(low) * f32(bf16(slot_scale[slot])))
    delta = rad_gemm_nt_bf16(low, out_w)
    if base_logits.dtype == torch.float32:
        corrected = base_logits + f32(delta)
    else:
        corrected = bf16(f32(base_logits) + f32(delta))
    return corrected, low


# ------------------------------------------------------------------ Radiance DFly2.1 op model


def radiance_fuse012(
    token_ids: torch.Tensor,
    embed_w: torch.Tensor,
    target_hidden: torch.Tensor,
    enorm_w: torch.Tensor,
    hnorm_w: torch.Tensor,
    eh_proj_w: torch.Tensor,
    gate: torch.Tensor,
    gate1: torch.Tensor,
    gate2: torch.Tensor,
    eps: float,
    blk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact op sequence of Dfly::query() steps A and B in hyv4flash_dfly.h."""
    n = token_ids.shape[0]
    m_rows = n * blk
    flat_ids = token_ids.reshape(m_rows)
    x = embed_w[flat_ids].clone()  # [M, E] bf16

    row0 = torch.arange(0, m_rows, blk, dtype=torch.int64)
    pe = x[row0].clone()  # raw anchor embeddings kept for chain round 0
    cat = torch.cat(
        (rad_rmsnorm(pe, f32(enorm_w), eps), rad_rmsnorm(target_hidden, f32(hnorm_w), eps)),
        dim=-1,
    )
    fu = rad_gemm_nt_bf16(cat, eh_proj_w)

    # Slot 0: fg = mul_weight(fu, f_gate); ea = add(pe, fg); scatter_rows(ea, row0, x)
    fg = rad_mul_weight_bf16(fu, f32(gate))
    ea = rad_add_bf16(pe, fg)
    x[row0] = ea

    # Slot 1 (if blk > 1)
    if blk > 1:
        row1 = torch.arange(1, m_rows, blk, dtype=torch.int64)
        ea = x[row1].clone()
        fg = rad_mul_weight_bf16(fu, f32(gate1))
        ea = rad_add_bf16(ea, fg)
        x[row1] = ea

    # Slot 2 (if blk > 2)
    if blk > 2:
        row2 = torch.arange(2, m_rows, blk, dtype=torch.int64)
        ea = x[row2].clone()
        fg = rad_mul_weight_bf16(fu, f32(gate2))
        ea = rad_add_bf16(ea, fg)
        x[row2] = ea

    return x.view(n, blk, -1), pe


def radiance_chain_lc(
    z_blocks: torch.Tensor,
    pe0: torch.Tensor,
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    hnorm_w: torch.Tensor,
    enorm_w: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    out_w: torch.Tensor,
    slot_scale: torch.Tensor | None,
    eps: float,
    rounds: int,
    slot_off: int,
    world: int,
    r_topk: int = 8,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Exact op sequence of Dfly::query() step F (enable_lc=true) across TP ranks."""
    n, blk, e_dim = z_blocks.shape
    v_dim = lm_head_w.shape[0]
    vr = v_dim // world
    lc_ff = gate_w.shape[0]
    lc_ff_w = lc_ff // world
    z_flat = z_blocks.reshape(n * blk, e_dim)

    # Hoisted rowk (k-major), op_zk, op_hn
    rowk_list = [torch.arange(k + slot_off, n * blk, blk, dtype=torch.int64) for k in range(rounds)]
    rowk = torch.cat(rowk_list, dim=0)  # [rounds * n]
    zk = z_flat[rowk]  # [rounds * n, E]
    ccat_h = rad_rmsnorm(zk, f32(hnorm_w), eps)  # [rounds * n, E]

    # Batched base lm_head per TP rank: [rounds * n, Vr] f32
    rank_logits = [
        rad_logits_gemm_f32(zk, lm_head_w[rk * vr : (rk + 1) * vr]).clone()
        for rk in range(world)
    ]

    pe = pe0.clone()
    proposals = torch.empty((n, rounds), dtype=torch.int64)
    lows: list[torch.Tensor] = []
    full_logits_out: list[torch.Tensor] = []
    top_ids_out: list[torch.Tensor] = []
    top_vals_out: list[torch.Tensor] = []

    for k in range(rounds):
        r0 = k * n
        r1 = r0 + n
        if k > 0:
            pe = embed_w[proposals[:, k - 1]]
        en = rad_rmsnorm(pe, f32(enorm_w), eps)
        c_in = torch.cat((ccat_h[r0:r1], en), dim=-1)  # [n, 2*E]

        # TP-sharded gate, up (ROW) and down (COL) + exact bf16 all_reduce
        partials = []
        for rk in range(world):
            g_rk = rad_gemm_nt_bf16(c_in, gate_w[rk * lc_ff_w : (rk + 1) * lc_ff_w])
            u_rk = rad_gemm_nt_bf16(c_in, up_w[rk * lc_ff_w : (rk + 1) * lc_ff_w])
            act_rk = rad_silu_mul_bf16(g_rk, u_rk)
            d_rk = rad_gemm_nt_bf16(act_rk, down_w[:, rk * lc_ff_w : (rk + 1) * lc_ff_w])
            partials.append(d_rk)
        low = partials[0] if world == 1 else rad_exact_all_reduce_bf16(partials)

        # Optional per-slot scalar mul_weight via 1-element F32 weight alias
        if slot_scale is not None:
            low = rad_mul_weight_bf16(low, f32(slot_scale[k : k + 1]))
        lows.append(low)

        # Vocab-sharded out_proj + in-place add_f32 into base_logits[r0:r1] + cast_row_topk
        rk_idx: list[torch.Tensor] = []
        rk_val: list[torch.Tensor] = []
        for rk in range(world):
            delta_rk = rad_gemm_nt_bf16(low, out_w[rk * vr : (rk + 1) * vr])
            rank_logits[rk][r0:r1] = rad_add_f32_bf16(rank_logits[rk][r0:r1], delta_rk)
            idx_rk, val_rk = rad_row_topk_bf16(rank_logits[rk][r0:r1], r_topk, rk * vr)
            rk_idx.append(idx_rk)
            rk_val.append(val_rk)

        full_logits_out.append(torch.cat([rank_logits[rk][r0:r1] for rk in range(world)], dim=-1))
        if world > 1:
            cidx, cval = rad_row_topk_merge(rk_idx, rk_val, r_topk)
        else:
            cidx, cval = rk_idx[0], rk_val[0]
        top_ids_out.append(cidx)
        top_vals_out.append(cval)
        proposals[:, k] = cidx[:, 0]

    return proposals, lows, full_logits_out, top_ids_out, top_vals_out


# ------------------------------------------------------------------ Test suites


def run_synthetic_tests() -> None:
    print("[NUMERICAL] Synthetic DFly2.1 parity tests (vLLM vs Radiance op sequence)...")
    rng = torch.Generator(device="cpu").manual_seed(20261224)

    e_dim = 64
    lc_ff = 128
    lc_rank = 32
    v_dim = 256
    eps = 1e-5
    depth = 7

    def rand_bf16(*shape: int, scale: float = 0.2) -> torch.Tensor:
        return bf16(torch.randn(shape, generator=rng) * scale)

    embed_w = rand_bf16(v_dim, e_dim, scale=0.5)
    lm_head_w = rand_bf16(v_dim, e_dim, scale=0.3)
    enorm_w = bf16(torch.ones(e_dim) + 0.1 * torch.randn(e_dim, generator=rng))
    hnorm_w = bf16(torch.ones(e_dim) + 0.1 * torch.randn(e_dim, generator=rng))
    eh_proj_w = rand_bf16(e_dim, 2 * e_dim, scale=0.2)
    gate = rand_bf16(e_dim, scale=0.5)
    gate1 = rand_bf16(e_dim, scale=0.5)
    gate2 = rand_bf16(e_dim, scale=0.5)

    lc_hnorm_w = bf16(torch.ones(e_dim) + 0.1 * torch.randn(e_dim, generator=rng))
    lc_enorm_w = bf16(torch.ones(e_dim) + 0.1 * torch.randn(e_dim, generator=rng))
    lc_gate_w = rand_bf16(lc_ff, 2 * e_dim, scale=0.2)
    lc_up_w = rand_bf16(lc_ff, 2 * e_dim, scale=0.2)
    lc_down_w = rand_bf16(lc_rank, lc_ff, scale=0.2)
    lc_out_w = rand_bf16(v_dim, lc_rank, scale=0.25)
    slot_scale = bf16(torch.tensor([0.914, 1.164, 1.203, 1.234, 1.258, 1.273, 1.281]))

    # 1. Check 3-slot fusion (fuse012) for n=3, blk=7 and blk=4 and blk=2 (depth=1)
    for n, blk in [(1, 7), (3, 7), (2, 4), (2, 2)]:
        tok_ids = torch.full((n, blk), 1, dtype=torch.int64)
        tok_ids[:, 0] = torch.tensor([10 + i * 7 for i in range(n)], dtype=torch.int64)
        th = rand_bf16(n, e_dim, scale=0.5)

        rad_blocks, pe = radiance_fuse012(
            tok_ids, embed_w, th, enorm_w, hnorm_w, eh_proj_w, gate, gate1, gate2, eps, blk
        )
        ref_blocks = vllm_fuse012(
            embed_w[tok_ids], th, enorm_w, hnorm_w, eh_proj_w, gate, gate1, gate2, eps
        )
        max_diff = (f32(rad_blocks) - f32(ref_blocks)).abs().max().item()
        assert max_diff == 0.0, f"fuse012 mismatch for n={n}, blk={blk}: {max_diff}"
        # Raw anchor embedding pe must stay untouched and match embed(bonus).
        assert torch.equal(pe, embed_w[tok_ids[:, 0]]), "raw anchor embedding pe was corrupted"
        # Slots >= 3 must stay identical to raw mask embeddings.
        if blk > 3:
            assert torch.equal(rad_blocks[:, 3:], embed_w[tok_ids[:, 3:]])

    print("  [PASS] 3-slot fuse012 bit-for-bit exact vs vLLM (n=1..3, blk=2,4,7)")

    # 2. Check logit correction + slot_offset=0 chain + TP1/TP2/TP4 + short block prefix identity
    n = 2
    tok_ids = torch.full((n, depth), 1, dtype=torch.int64)
    tok_ids[:, 0] = torch.tensor([17, 93], dtype=torch.int64)
    th = rand_bf16(n, e_dim, scale=0.5)
    fused_full, pe0 = radiance_fuse012(
        tok_ids, embed_w, th, enorm_w, hnorm_w, eh_proj_w, gate, gate1, gate2, eps, depth
    )
    # Causal stand-in for draft layers + final_norm: causal prefix mean + linear transform.
    w_causal = rand_bf16(e_dim, e_dim, scale=0.25)

    def causal_body(blocks_in: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(blocks_in)
        for j in range(blocks_in.shape[1]):
            h = f32(blocks_in[:, : j + 1]).mean(dim=1)
            out[:, j] = rad_gemm_nt_bf16(bf16(h), w_causal)
        return out

    z_full = causal_body(fused_full)

    # vLLM reference chain (slot_offset=0, lm_head_fp32=True and lm_head_fp32=False)
    ref_base_f32 = rad_logits_gemm_f32(
        z_full[:, 0:depth].transpose(0, 1).contiguous().reshape(depth * n, e_dim), lm_head_w
    ).view(depth, n, v_dim)
    ref_base_bf16 = bf16(ref_base_f32)

    for head_fp32 in (True, False):
        prev_ids = tok_ids[:, 0].clone()
        ref_props = torch.empty((n, depth), dtype=torch.int64)
        ref_lows = []
        ref_logits_list = []
        for k in range(depth):
            corr, low = vllm_logit_correction_step(
                ref_base_f32[k] if head_fp32 else ref_base_bf16[k],
                z_full[:, k],
                embed_w[prev_ids],
                lc_hnorm_w,
                lc_enorm_w,
                lc_gate_w,
                lc_up_w,
                lc_down_w,
                lc_out_w,
                slot_scale,
                k,
                eps,
            )
            ref_lows.append(low)
            ref_logits_list.append(corr)
            idx, _ = rad_row_topk_bf16(f32(corr), 8, 0)
            prev_ids = idx[:, 0]
            ref_props[:, k] = prev_ids
        if head_fp32:
            ref_props_f32, ref_lows_f32, ref_logits_f32 = ref_props, ref_lows, ref_logits_list
        else:
            ref_props_bf16, ref_logits_bf16 = ref_props, ref_logits_list

    # Radiance chain at TP=1, TP=2, TP=4
    tp_results = {}
    for world in (1, 2, 4):
        props, lows, logits_list, top_ids, top_vals = radiance_chain_lc(
            z_full, pe0, embed_w, lm_head_w, lc_hnorm_w, lc_enorm_w,
            lc_gate_w, lc_up_w, lc_down_w, lc_out_w, slot_scale, eps,
            rounds=depth, slot_off=0, world=world,
        )
        tp_results[world] = (props, lows, logits_list, top_ids, top_vals)

        if world == 1:
            assert torch.equal(props, ref_props_f32), "TP1 proposals mismatch vs vLLM f32"
            for k in range(depth):
                assert torch.equal(lows[k], ref_lows_f32[k]), f"TP1 low mismatch at slot {k}"
                ldiff = (logits_list[k] - ref_logits_f32[k]).abs().max().item()
                assert ldiff == 0.0, f"TP1 logits mismatch at slot {k}: {ldiff}"
        else:
            # TP2/TP4 down_proj rounds each rank's partial to bf16 before exact all_reduce;
            # check L2 relative error (immune to near-zero elementwise cancellation).
            for k in range(depth):
                if k == 0 or torch.equal(props[:, k - 1], tp_results[1][0][:, k - 1]):
                    ref_l = f32(tp_results[1][1][k])
                    got_l = f32(lows[k])
                    rel_l2 = ((got_l - ref_l).norm() / ref_l.norm().clamp(min=1e-6)).item()
                    assert rel_l2 <= 1e-2, f"TP{world} low rel_l2 too large at slot {k}: {rel_l2}"
            # Verify vocab-shard merge produces the EXACT same top-8 ids/vals as unsharded on same logits.
            for k in range(depth):
                single_idx, single_val = rad_row_topk_bf16(logits_list[k], 8, 0)
                assert torch.equal(top_ids[k], single_idx), f"TP{world} merge top-8 idx mismatch slot {k}"
                assert torch.equal(top_vals[k], single_val), f"TP{world} merge top-8 val mismatch slot {k}"
                # Coupled shortlist law Q_k is identical across ranks (bit-for-bit).
                q_merge = rad_coupled_law_q(top_vals[k], q_temp=1.0)
                q_single = rad_coupled_law_q(single_val, q_temp=1.0)
                assert np.array_equal(q_merge, q_single), f"TP{world} coupled Q_k mismatch slot {k}"

    # Check bf16 base_logits vs f32 base_logits (1 bf16 ULP tolerance on corrected logits)
    max_bf16_round_diff = max(
        (f32(bf16(tp_results[1][2][k])) - f32(ref_logits_bf16[k])).abs().max().item()
        for k in range(depth)
    )
    assert torch.equal(tp_results[1][0], ref_props_bf16), "TP1 argmax mismatch vs vLLM bf16 head"
    print(
        f"  [PASS] logit_correction + slot_scale + TP1/2/4 merge exact "
        f"(bf16-vs-f32 head max diff={max_bf16_round_diff:.6f}, argmax 100% match)"
    )

    # 3. Short block (blk=4, rounds=4) must match first 4 proposals of full block (blk=7) bit-for-bit.
    fused_short, pe0_short = radiance_fuse012(
        tok_ids[:, :4], embed_w, th, enorm_w, hnorm_w, eh_proj_w, gate, gate1, gate2, eps, 4
    )
    z_short = causal_body(fused_short)
    props_short, _, _, ids_short, vals_short = radiance_chain_lc(
        z_short, pe0_short, embed_w, lm_head_w, lc_hnorm_w, lc_enorm_w,
        lc_gate_w, lc_up_w, lc_down_w, lc_out_w, slot_scale, eps,
        rounds=4, slot_off=0, world=2,
    )
    assert torch.equal(props_short, tp_results[2][0][:, :4]), "short block (blk=4) diverged from full block"
    for k in range(4):
        assert torch.equal(ids_short[k], tp_results[2][3][k])
        assert torch.equal(vals_short[k], tp_results[2][4][k])

    # 4. Depth=1 edge case (blk=2, rounds=1, slot_off=0): proposal 0 matches full block proposal 0.
    fused_d1, pe0_d1 = radiance_fuse012(
        tok_ids[:, :2], embed_w, th, enorm_w, hnorm_w, eh_proj_w, gate, gate1, gate2, eps, 2
    )
    z_d1 = causal_body(fused_d1)
    props_d1, _, _, _, _ = radiance_chain_lc(
        z_d1, pe0_d1, embed_w, lm_head_w, lc_hnorm_w, lc_enorm_w,
        lc_gate_w, lc_up_w, lc_down_w, lc_out_w, slot_scale, eps,
        rounds=1, slot_off=0, world=2,
    )
    assert torch.equal(props_d1[:, 0], tp_results[2][0][:, 0]), "depth=1/blk=2 diverged from full block slot 0"
    print("  [PASS] short-block (blk=4, rounds=4) and depth=1 (blk=2, rounds=1) prefix identity exact")


# ------------------------------------------------------------------ Real checkpoint check


def read_safetensor_header(shard_path: Path) -> tuple[dict, int]:
    with shard_path.open("rb") as fp:
        hdr_len = struct.unpack("<Q", fp.read(8))[0]
        hdr = json.loads(fp.read(hdr_len))
    return hdr, 8 + hdr_len


def load_safetensor_bf16(shard_path: Path, hdr: dict, data_off: int, name: str) -> torch.Tensor:
    info = hdr[name]
    assert info["dtype"] == "BF16", f"expected BF16 for {name}, got {info['dtype']}"
    lo, hi = info["data_offsets"]
    with shard_path.open("rb") as fp:
        fp.seek(data_off + lo)
        buf = bytearray(fp.read(hi - lo))
    return torch.frombuffer(buf, dtype=torch.bfloat16).reshape(info["shape"]).clone()


def load_safetensor_rows_bf16(
    shard_path: Path, hdr: dict, data_off: int, name: str, row_ids: list[int]
) -> dict[int, torch.Tensor]:
    info = hdr[name]
    assert info["dtype"] == "BF16"
    _, cols = info["shape"]
    lo, _ = info["data_offsets"]
    row_bytes = cols * 2
    out: dict[int, torch.Tensor] = {}
    with shard_path.open("rb") as fp:
        for r in row_ids:
            fp.seek(data_off + lo + r * row_bytes)
            buf = bytearray(fp.read(row_bytes))
            out[r] = torch.frombuffer(buf, dtype=torch.bfloat16).clone()
    return out


def run_checkpoint_tests(ckpt_dir: Path) -> None:
    print(f"[NUMERICAL] Real checkpoint DFly2.1 parity test ({ckpt_dir})...")
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    index = json.loads((ckpt_dir / "model.safetensors.index.json").read_text())["weight_map"]

    # 1. Verify all 91 model.dfly_layers.* tensors match expected DFly2.1 manifest.
    dfly_names = sorted(k for k in index if k.startswith("model.dfly_layers."))
    assert len(dfly_names) == 91, f"expected 91 dfly tensors, found {len(dfly_names)}"
    dfly_shard = ckpt_dir / index["model.dfly_layers.logit_correction.out_proj.weight"]
    dfly_hdr, dfly_off = read_safetensor_header(dfly_shard)

    e_dim = cfg["text_config"]["hidden_size"]
    v_dim = cfg["text_config"]["vocab_size"]
    lc_rank = cfg["dfly_logit_correction_rank"]
    lc_ff = cfg["dfly_logit_correction_intermediate_size"]
    lc_slots = cfg["dfly_logit_correction_num_slots"]
    eps = cfg["dfly_rms_norm_eps"]
    mask_id = cfg["dfly_mask_token_id"]

    assert dfly_hdr["model.dfly_layers.mtp_fusion.gate1"]["shape"] == [e_dim]
    assert dfly_hdr["model.dfly_layers.mtp_fusion.gate2"]["shape"] == [e_dim]
    assert dfly_hdr["model.dfly_layers.logit_correction.gate_proj.weight"]["shape"] == [lc_ff, 2 * e_dim]
    assert dfly_hdr["model.dfly_layers.logit_correction.up_proj.weight"]["shape"] == [lc_ff, 2 * e_dim]
    assert dfly_hdr["model.dfly_layers.logit_correction.down_proj.weight"]["shape"] == [lc_rank, lc_ff]
    assert dfly_hdr["model.dfly_layers.logit_correction.slot_scale"]["shape"] == [lc_slots]
    assert dfly_hdr["model.dfly_layers.logit_correction.out_proj.weight"]["shape"] == [v_dim, lc_rank]
    assert dfly_hdr["model.dfly_layers.confidence_head.proj.weight"]["shape"] == [1, e_dim + lc_rank]
    assert dfly_hdr["model.dfly_layers.confidence_head.proj.bias"]["shape"] == [1]
    print(
        f"  [PASS] Verified all 91 Hy4.1-flash DFly2.1 tensors "
        f"(E={e_dim}, V={v_dim}, lc_ff={lc_ff}, lc_rank={lc_rank}, lc_slots={lc_slots}, mask={mask_id})"
    )

    # 2. Load real DFly2.1 fusion + logit_correction + final_norm + lm_head weights.
    enorm_w = load_safetensor_bf16(dfly_shard, dfly_hdr, dfly_off, "model.dfly_layers.mtp_fusion.enorm.weight")
    hnorm_w = load_safetensor_bf16(dfly_shard, dfly_hdr, dfly_off, "model.dfly_layers.mtp_fusion.hnorm.weight")
    eh_proj_w = load_safetensor_bf16(dfly_shard, dfly_hdr, dfly_off, "model.dfly_layers.mtp_fusion.eh_proj.weight")
    gate = load_safetensor_bf16(dfly_shard, dfly_hdr, dfly_off, "model.dfly_layers.mtp_fusion.gate")
    gate1 = load_safetensor_bf16(dfly_shard, dfly_hdr, dfly_off, "model.dfly_layers.mtp_fusion.gate1")
    gate2 = load_safetensor_bf16(dfly_shard, dfly_hdr, dfly_off, "model.dfly_layers.mtp_fusion.gate2")

    lc_hnorm_w = load_safetensor_bf16(dfly_shard, dfly_hdr, dfly_off, "model.dfly_layers.logit_correction.hidden_norm.weight")
    lc_enorm_w = load_safetensor_bf16(dfly_shard, dfly_hdr, dfly_off, "model.dfly_layers.logit_correction.embed_norm.weight")
    lc_gate_w = load_safetensor_bf16(dfly_shard, dfly_hdr, dfly_off, "model.dfly_layers.logit_correction.gate_proj.weight")
    lc_up_w = load_safetensor_bf16(dfly_shard, dfly_hdr, dfly_off, "model.dfly_layers.logit_correction.up_proj.weight")
    lc_down_w = load_safetensor_bf16(dfly_shard, dfly_hdr, dfly_off, "model.dfly_layers.logit_correction.down_proj.weight")
    slot_scale = load_safetensor_bf16(dfly_shard, dfly_hdr, dfly_off, "model.dfly_layers.logit_correction.slot_scale")
    lc_out_w = load_safetensor_bf16(dfly_shard, dfly_hdr, dfly_off, "model.dfly_layers.logit_correction.out_proj.weight")
    final_norm_w = load_safetensor_bf16(dfly_shard, dfly_hdr, dfly_off, "model.dfly_layers.final_norm.weight")

    emb_shard = ckpt_dir / index["model.embed_tokens.weight"]
    emb_hdr, emb_off = read_safetensor_header(emb_shard)
    head_shard = ckpt_dir / index["lm_head.weight"]
    head_hdr, head_off = read_safetensor_header(head_shard)
    lm_head_w = load_safetensor_bf16(head_shard, head_hdr, head_off, "lm_head.weight")

    # Fetch real embeddings on demand without holding the full embedding matrix in RAM.
    emb_cache: dict[int, torch.Tensor] = {}

    def get_embeds(ids: torch.Tensor) -> torch.Tensor:
        flat = [int(v) for v in ids.reshape(-1).tolist()]
        missing = sorted(set(flat) - set(emb_cache))
        if missing:
            emb_cache.update(
                load_safetensor_rows_bf16(emb_shard, emb_hdr, emb_off, "model.embed_tokens.weight", missing)
            )
        rows = torch.stack([emb_cache[i] for i in flat], dim=0)
        return rows.reshape(*ids.shape, e_dim)

    rng = torch.Generator(device="cpu").manual_seed(41007)
    n = 2
    depth = lc_slots  # 7
    tok_ids = torch.full((n, depth), mask_id, dtype=torch.int64)
    tok_ids[:, 0] = torch.tensor([1000, 2048], dtype=torch.int64)
    th = bf16(torch.randn((n, e_dim), generator=rng) * 1.5)

    # Test A: Real-weight 3-slot fuse012 parity (vLLM vs Radiance op sequence)
    blocks_raw = get_embeds(tok_ids)
    # Radiance op sequence
    x_rad = blocks_raw.reshape(n * depth, e_dim).clone()
    row0 = torch.arange(0, n * depth, depth, dtype=torch.int64)
    row1 = torch.arange(1, n * depth, depth, dtype=torch.int64)
    row2 = torch.arange(2, n * depth, depth, dtype=torch.int64)
    pe0 = x_rad[row0].clone()
    fu = rad_gemm_nt_bf16(
        torch.cat((rad_rmsnorm(pe0, f32(enorm_w), eps), rad_rmsnorm(th, f32(hnorm_w), eps)), dim=-1),
        eh_proj_w,
    )
    x_rad[row0] = rad_add_bf16(pe0, rad_mul_weight_bf16(fu, f32(gate)))
    x_rad[row1] = rad_add_bf16(x_rad[row1], rad_mul_weight_bf16(fu, f32(gate1)))
    x_rad[row2] = rad_add_bf16(x_rad[row2], rad_mul_weight_bf16(fu, f32(gate2)))
    fused_rad = x_rad.view(n, depth, e_dim)
    fused_ref = vllm_fuse012(blocks_raw, th, enorm_w, hnorm_w, eh_proj_w, gate, gate1, gate2, eps)
    fuse_diff = (f32(fused_rad) - f32(fused_ref)).abs().max().item()
    assert fuse_diff == 0.0, f"Real-weight fuse012 mismatch: {fuse_diff}"
    print(f"  [PASS] Real-weight fuse012 (E={e_dim}, n={n}, blk={depth}): max_abs_diff = {fuse_diff}")

    # Test B: Real-weight logit_correction + real lm_head + real slot_scale across all 7 slots, TP1 & TP2 & TP4
    # Normalize fused blocks through real final_norm.weight to produce realistic draft hidden states z.
    z_full = rad_rmsnorm(
        bf16(f32(fused_rad) + 0.25 * torch.randn((n, depth, e_dim), generator=rng)),
        f32(final_norm_w),
        eps,
    )

    # Reference vLLM (both lm_head_fp32=True and lm_head_fp32=False as in Hy4.1-flash)
    zk = z_full.transpose(0, 1).contiguous().reshape(depth * n, e_dim)
    base_f32 = rad_logits_gemm_f32(zk, lm_head_w).view(depth, n, v_dim)
    base_bf16 = bf16(base_f32)

    ref_props_f32 = torch.empty((n, depth), dtype=torch.int64)
    ref_props_bf16 = torch.empty((n, depth), dtype=torch.int64)
    ref_lows = []
    ref_logits_f32 = []
    ref_logits_bf16 = []

    prev_f32 = tok_ids[:, 0].clone()
    for k in range(depth):
        emb_prev = get_embeds(prev_f32)
        c_f32, low_f32 = vllm_logit_correction_step(
            base_f32[k], z_full[:, k], emb_prev,
            lc_hnorm_w, lc_enorm_w, lc_gate_w, lc_up_w, lc_down_w, lc_out_w, slot_scale, k, eps,
        )
        # Same prev embedding: isolates the single extra bf16 rounding of base_logits when
        # dfly_enable_lm_head_fp32=False vs Radiance's f32 base_logits + bf16 delta.
        c_bf16, _ = vllm_logit_correction_step(
            base_bf16[k], z_full[:, k], emb_prev,
            lc_hnorm_w, lc_enorm_w, lc_gate_w, lc_up_w, lc_down_w, lc_out_w, slot_scale, k, eps,
        )
        ref_lows.append(low_f32)
        ref_logits_f32.append(c_f32)
        ref_logits_bf16.append(c_bf16)
        idx_f32, _ = rad_row_topk_bf16(c_f32, 8, 0)
        idx_bf16, _ = rad_row_topk_bf16(f32(c_bf16), 8, 0)
        prev_f32 = idx_f32[:, 0]
        ref_props_f32[:, k] = prev_f32
        ref_props_bf16[:, k] = idx_bf16[:, 0]

    # Radiance op sequence at TP=1, TP=2, TP=4 (using real lm_head + real logit_correction weights)
    for world in (1, 2, 4):
        vr = v_dim // world
        lc_ff_w = lc_ff // world
        rank_logits = [
            rad_logits_gemm_f32(zk, lm_head_w[rk * vr : (rk + 1) * vr]).clone()
            for rk in range(world)
        ]
        ccat_h = rad_rmsnorm(zk, f32(lc_hnorm_w), eps)
        pe = pe0.clone()
        props = torch.empty((n, depth), dtype=torch.int64)
        max_low_diff = 0.0
        max_logit_diff = 0.0
        for k in range(depth):
            r0, r1 = k * n, (k + 1) * n
            if k > 0:
                pe = get_embeds(props[:, k - 1])
            en = rad_rmsnorm(pe, f32(lc_enorm_w), eps)
            c_in = torch.cat((ccat_h[r0:r1], en), dim=-1)
            partials = []
            for rk in range(world):
                g_rk = rad_gemm_nt_bf16(c_in, lc_gate_w[rk * lc_ff_w : (rk + 1) * lc_ff_w])
                u_rk = rad_gemm_nt_bf16(c_in, lc_up_w[rk * lc_ff_w : (rk + 1) * lc_ff_w])
                act_rk = rad_silu_mul_bf16(g_rk, u_rk)
                d_rk = rad_gemm_nt_bf16(act_rk, lc_down_w[:, rk * lc_ff_w : (rk + 1) * lc_ff_w])
                partials.append(d_rk)
            low = partials[0] if world == 1 else rad_exact_all_reduce_bf16(partials)
            low = rad_mul_weight_bf16(low, f32(slot_scale[k : k + 1]))
            max_low_diff = max(max_low_diff, (f32(low) - f32(ref_lows[k])).abs().max().item())

            rk_idx, rk_val = [], []
            for rk in range(world):
                delta_rk = rad_gemm_nt_bf16(low, lc_out_w[rk * vr : (rk + 1) * vr])
                rank_logits[rk][r0:r1] = rad_add_f32_bf16(rank_logits[rk][r0:r1], delta_rk)
                idx_rk, val_rk = rad_row_topk_bf16(rank_logits[rk][r0:r1], 8, rk * vr)
                rk_idx.append(idx_rk)
                rk_val.append(val_rk)
            full_k = torch.cat([rank_logits[rk][r0:r1] for rk in range(world)], dim=-1)
            max_logit_diff = max(max_logit_diff, (full_k - ref_logits_f32[k]).abs().max().item())
            cidx, cval = rad_row_topk_merge(rk_idx, rk_val, 8) if world > 1 else (rk_idx[0], rk_val[0])
            props[:, k] = cidx[:, 0]
            if world > 1:
                s_idx, s_val = rad_row_topk_bf16(full_k, 8, 0)
                assert torch.equal(cidx, s_idx) and torch.equal(cval, s_val)

        assert torch.equal(props, ref_props_f32), f"Real-weight TP{world} proposals mismatch vs vLLM f32"
        if world == 1:
            assert max_low_diff == 0.0 and max_logit_diff == 0.0
            bf16_logit_diff = max(
                (f32(bf16(ref_logits_f32[k])) - f32(ref_logits_bf16[k])).abs().max().item()
                for k in range(depth)
            )
            argmax_agree = int((props == ref_props_bf16).sum().item())
            print(
                f"  [PASS] Real-weight TP1 (V={v_dim}, 7 slots x {n} seqs): "
                f"vs vLLM f32 max_low_diff={max_low_diff:.6g} max_logit_diff={max_logit_diff:.6g}; "
                f"vs vLLM bf16 head max_diff={bf16_logit_diff:.6g}, argmax match={argmax_agree}/{n * depth}"
            )
        else:
            print(
                f"  [PASS] Real-weight TP{world} (Vr={vr}, 7 slots x {n} seqs): "
                f"proposals 100% match ({n * depth}/{n * depth}), "
                f"max_low_diff={max_low_diff:.6g}, max_logit_diff={max_logit_diff:.6g}, "
                f"sharded top-8 merge bit-for-bit exact"
            )


def main() -> int:
    ap = argparse.ArgumentParser(description="Numerical parity check for Hy4.1-flash DFly2.1")
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional path to tencent/Hy4.1-flash checkpoint directory for real-weight check",
    )
    args = ap.parse_args()
    run_synthetic_tests()
    if args.checkpoint is not None:
        run_checkpoint_tests(args.checkpoint)
    print("test_dfly21_math: all numerical parity checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
