// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Dylan Johnston
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Nunze
// SPDX-FileCopyrightText: Copyright 2026 eddie168
// Derived from StillDeadcode/radiance arch/common/rad_block_moe_q.h (v2.10.1) and Dyluhn/radiance-exl3, modified for KTQ.
/* rad_block_moe_q_ktq.h -- the routed feed-forward block over quantised experts (MoeQKTQ).
 *
 * This out-of-tree copy of Radiance's MoeQ adds KTQ (ktqi) expert and shared-expert paths and
 * renames the class and helpers (as in rad_block_gdn_ktq.h) so symbols stay separate from the
 * installed Radiance SDK.
 *
 *   rmsnorm -> quant_act_fp8 -> router gemm -> router_topk -> moe_scatter
 *                            -> gate_up moe_gemm_q -> silu_mul + quant -> down moe_gemm_q
 *                            -> moe_gather
 *                            -> [shared expert: gate_up -> silu_mul + quant -> down -> gate]
 *                            -> add -> [all_reduce] -> residual add
 *
 * Extends rad_block_mlp_ktq.h with routed experts; that header covers the gate/up fusion, the
 * fused norm/residual/collective, and the bf16 activations. This one covers what routing changes.
 *
 * ============================== THE SHARED EXPERT ==============================
 *
 * Qwen3.5-MoE runs a dense expert beside the routed ones on every token, gated by a one-output
 * projection: `y = routed(x) + sigmoid(shared_gate(x)) * shared(x)` (`mlp.shared_expert.*` and
 * `mlp.shared_expert_gate.weight`). `moe_gather` applies the gate to the scalar and multiplies as
 * it sums the routed slots (radiance:docs/OPS.md's `scale_rows` says why `mul` cannot). A family without
 * one passes `Src::shared` null and the arm, buffers included, is not declared.
 *
 * ============================== ROW SLICING ==============================
 *
 * The expert intermediates are `top_k` times as tall as the step: at an 8192-token chunk and
 * top_k 8 the down projection's input is 65536 rows, 256 MiB at n_embd 2048. So the block runs in
 * passes of at most `Config::rows` tokens and declares those buffers at that height. Routing is
 * per pass (`expert_offset` and `sorted_tok` describe one pass), which is exact because a token's
 * routing depends only on that token.
 *
 * The default is 2048, the prefill chunk: core/sched/geometry.cpp clamps the chunk to the
 * linear-state checkpoint interval (2048 on this family), so the shipped configuration is one
 * pass. Slicing serves deployments with a larger chunk.
 *
 * ============================== EXPERT WEIGHT RUNS ==============================
 *
 * `moe_gemm_q` takes weights as tables (RAD_OPD_WTAB): a run of consecutively declared handles,
 * `RAD_WTAB(first, n)`. Each projection's experts are two tables by parity, because all entries of
 * a table share one geometry and a rank holding an uneven slice of each expert has two (see
 * Config::ff_lo). So the arrays are declared in separate loops (gate_up codes, gate_up scales,
 * down codes, down scales, each even then odd), never grouped per expert, which would give strided
 * runs the operand cannot express. When four ranks split every expert there are four classes by
 * number mod 4 (`moe_gemm_q_mod4`, Config::ff_lo4), declared the same way class by class.
 *
 * A projection's codes run and scale run are two views of one stored weight
 * (RadWeightDecl::source). Each expert holds two logical weights, gate_up and down, and is its own
 * movement unit (`grp_expert_slot`, slots 0 and 1) with RAD_ACCESS_CONDITIONAL, so the placement
 * planner can tier experts and the heat engine can promote hot ones.
 */
#ifndef RAD_BLOCK_MOE_Q_KTQ_H
#define RAD_BLOCK_MOE_Q_KTQ_H

#include <arch/rad_linear.h>
#include <arch/rad_block_glm_router.h>
#include <rad_device.h>
/* KTQ experts (ktqi records; plugins/ktqi's moe_ktq_gate_up / moe_ktq_down): the encoding, the op schemas and
 * operand positions. Header-only; one copy in the tree (no vendored twin to keep equal). */
#include "ktqi_moe_abi.h"
#include "ktqi_moe_bank.h"
#include "heph_moe_bank.h"
#include "ktq_dense_op.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace rad::ktq {

using namespace rad::arch;

/* Wide-world fused norm (ar_mhc_post_collapse_rmsnorm / ar_gather_mhc_post_collapse_rmsnorm)
 * handoff tag and row caps for OOT architectures (matches stock ArOut values 0..2). */
static constexpr int     kArOutWideNormKtq = 3;
static constexpr int64_t kArWideNormRowsKtq = 32;
static constexpr int64_t kAr8WideNormRowsKtq = 64;
inline int64_t ar_wide_norm_max_rows_ktq(const Geom& g) {
    return g.world == 8 ? kAr8WideNormRowsKtq : kArWideNormRowsKtq;
}
inline bool ar_wide_norm_takes_ktq(const Geom& g, int64_t T) {
    if (g.world == 3) return g.wire_exact && T >= 1 && T <= ar_wide_norm_max_rows_ktq(g);
    if (g.world != 4 && g.world != 8) return false;
    if (T < 1 || T > ar_wide_norm_max_rows_ktq(g) || T > ar_wide_write_rows(g)) return false;
    if (g.wire_exact) return true;
    if (g.world == 8) return false;
    const int64_t numel = T * g.n_embd;
    if (numel <= 0) return false;
    if (numel % kArWideWireTile) return true;
    return numel * 2 < g.wire_min_bytes;
}

/* Most routing slots the sort serves in one workgroup, bounding `router_topk_scatter` (libr4d's
 * `kScatterSmall`). Fixed here so every rank decides identically at declare whether the op
 * exists. */
static const int64_t kMoeQKTQSortRows = 1024;

/* The skinny bf16 GEMM's decode band, within which the fused router op reproduces that GEMM's
 * arithmetic; above it the router uses the tiled kernel and the unfused pair. */
static const int64_t kMoeQKTQRouterFusedRows = 64;

/* ---- RADIANCE_DEBUG_ROUTING: prints token 0's routing weights once per layer.
 *
 * The core's histogram (core/runtime/ctx.cpp) shows which experts were chosen and dbg_resid shows
 * each arm's magnitude; neither shows the weights, so a top-k that sums to 0.4 instead of 1 would
 * go unnoticed. Synchronises the stream. Off unless set: a layer number, or negative for all.
 * `f32`: the weights are f32 rather than bf16 (the sigmoid router). */
inline void moe_qktq_debug_weights(RadCtx* c_, int layer, int64_t top_k, rad_buf ids, rad_buf ew,
                              bool f32 = false) {
    static const char* dbg = std::getenv("RADIANCE_DEBUG_ROUTING");
    if (!dbg || !ids || !ew) return;
    static const int want = (int)std::strtol(dbg, nullptr, 10);
    if ((want >= 0 && layer != want) || !dbg_first(layer, "moe")) return;

    void* pi = rad_buf_ptr(c_, ids);
    void* pw = rad_buf_ptr(c_, ew);
    if (!pi || !pw) return;
    RadStream s = rad_stream(c_);
    std::vector<int32_t>  vi((size_t)top_k);
    std::vector<uint16_t> vw((size_t)top_k);
    std::vector<float> vf((size_t)top_k);
    if (rad_memcpy_async(vi.data(), pi, top_k * 4, s) < 0 ||
        rad_memcpy_async(f32?(void*)vf.data():(void*)vw.data(), pw, top_k * (f32?4:2), s) < 0 ||
        rad_stream_sync(s) < 0)
        return;

    std::string line;
    double sum = 0.0;
    for (int64_t r = 0; r < top_k; ++r) {
        const uint32_t u = (uint32_t)vw[(size_t)r] << 16;
        float f;
        std::memcpy(&f, &u, 4);
        if (f32) f = vf[(size_t)r];
        sum += f;
        char b[48];
        std::snprintf(b, sizeof b, "%s%d:%.4f", r ? " " : "", vi[(size_t)r], f);
        line += b;
    }
    std::fprintf(stderr, "D moe layer %d token 0 top_k = %s  (sum %.4f)\n",
                 layer, line.c_str(), sum);
}

/* Most experts a layer protects on one rank (MoeQKTQ::prot): libr4d's sort takes at most eight in
 * its `protect` list. */
constexpr int64_t kMoeQKTQMaxProtected = 8;
constexpr int64_t kMoeQKTQMaxCohorts = 8;

struct MoeQKTQ {
    struct Config {
        /* Routed experts this rank owns. Equal to `n_expert_all` unless experts are split across
         * ranks, which only a calibration run does (a Hessian spans an expert's whole K); otherwise
         * each rank holds a slice of every expert (see ff_lo). */
        int64_t n_expert     = 0;
        /* The model's expert count: the router's width and what top_k picks from. 0 means
         * n_expert.
         *
         * The router stays replicated under expert parallelism: every rank scores every expert from
         * the same residual stream and picks the same top_k, so ranks agree on routing without a
         * collective. Each sorts only the slots in its own range and the end-of-block all-reduce
         * sums the partials. */
        int64_t n_expert_all = 0;
        /* This rank's first expert id in the model's numbering. moe_scatter subtracts it so the
         * offsets, counts and weight table are local. */
        int64_t expert_base  = 0;
        /* The model's expert behind each of this rank's n_expert, when the router numbers its
         * experts otherwise than the checkpoint does (a plugin that relabels experts and permutes
         * its router to match, rad_weight_row_order): local expert e is router label
         * expert_base + e and checkpoint expert expert_ids[e]. Null: expert_base + e for both. It
         * names the weights only; the scatter, offsets and counts stay in router labels. */
        const int32_t* expert_ids = nullptr;
        int64_t top_k        = 0;
        int64_t n_ff_exp     = 0;   /* one expert's intermediate width, per rank */
        int64_t n_ff_exp_full = 0;  /* full unsharded expert width when sliced (0 = n_ff_exp) */
        /* This rank's slice of each routed expert when the width does not halve into whole fp8
         * scale blocks: expert e's intermediate columns [ff_lo[e % 2], ff_hi[e % 2]) in model
         * numbering, by parity. hi 0 is the even split (or none). `n_ff_exp` is then the wider
         * slice, the width of the buffers between the two grouped GEMMs.
         *
         * This family's expert is 640 columns (five 128-blocks), so two ranks split each expert
         * three blocks and two. Alternating by parity balances the ranks on average; the imbalance
         * is a fifth of an expert per unit of even/odd difference, versus whole experts under
         * expert parallelism, which the all-reduce turns into waiting (about 1 ms a step at one
         * sequence).
         *
         * Each rank computes its gate/up rows and its K slice of down for every routed expert; the
         * routing weight scales each partial and the all-reduce sums them. Rounding differs (two
         * partial sums), so this is checked by agreement, not bytes. */
        int64_t ff_lo[2] = { 0, 0 }, ff_hi[2] = { 0, 0 };
        /* Or by number mod 4 when four ranks split each expert: expert e's columns
         * [ff_lo4[e % 4], ff_hi4[e % 4]), served by `moe_gemm_q_mod4`, taking precedence over the
         * parity slices. hi 0 offers none.
         *
         * By parity at four ranks, two ranks would carry three blocks of every even/odd pair and
         * two would carry two. With four classes each rank takes two blocks of one class and one of
         * each other: five per four experts. Any expert count works; with 510 quantised experts
         * (two kept bf16) the first two classes hold one more (the first tables of a table op take
         * the remainder). `n_ff_exp` is the widest slice; "e" is the expert's place in the sort. */
        /* Five blocks rotate over six ranks by sorted regular expert and layer.
         * Protected BF16 experts retain their independently sliced trailing arm. */
        bool cyclic6 = false;
        int64_t ff_lo4[4] = { 0, 0, 0, 0 }, ff_hi4[4] = { 0, 0, 0, 0 };
        int64_t n_ff_shared  = 0;   /* the shared expert's, per rank; 0 = no shared expert */
        /* The shared arm's slice on this rank when its width does not halve into whole fp8 scale
         * blocks: columns [shared_lo, shared_hi) in model numbering, `n_ff_shared` its width. hi 0
         * is the even split (or none at world 1); an empty slice declares no arm on this rank.
         *
         * The 640-column shared expert is split three blocks and two rather than run on one rank,
         * which would leave the other waiting at the all-reduce (about 20 us a layer at one
         * sequence). Each rank computes its gate/up columns and K slice of down, scales the partial
         * by the replicated per-token gate, and the all-reduce sums them:
         * `sgate * (down_0 + down_1)`. Checked by agreement, not bytes.
         *
         * The arm runs behind the routed stages on the same queue (see pass()), filling compute
         * units a routed GEMM's tail leaves idle. */
        int64_t shared_lo = 0, shared_hi = 0;
        /* Unsharded shared intermediate width per part when shared_lo/shared_hi span a slice. */
        int64_t n_ff_shared_all = 0;
        /* Routed-row threshold (rows * top_k) from which the shared arm's first stage runs ahead
         * of a trellis routed gate_up (format 11 or 15). Default 100; <= 0 disables sh_first. */
        int64_t sh_first_rows = 100;
        int     norm_topk    = 1;   /* renormalise the kept routing weights to sum to one */
        /* GLM routing (GlmRouter): sigmoid scores with a correction bias, top-k, `route_scale` on
         * the kept weights, which are then f32 in `ew`. */
        int     sigmoid_router = 0;
        /* With `sigmoid_router`: 1 adds correction bias in logit space (NemoChonk-Flash),
         * 0 adds it in sigmoid score space (NemoChonk-Nano / GLM). Weights stay unbiased sigmoid. */
        int     router_bias_logit = 0;
        /* Softmax router keeping logits in f32 through top-k (stock `gemm_nt_f32` plus OOT
         * `router_topk_f32` / `router_topk_scatter_f32` / `router_gemm_topk_scatter_f32` from
         * `libr4d_qwen4moe`), while keeping bf16 routing weights `ew`. Off by default. */
        int     f32_router = 0;
        /* With `sigmoid_router`: the score function by name instead of the sigmoid
         * (GlmRouter::Config::score, router_scored_topk); null keeps the sigmoid. */
        const char* router_score = nullptr;
        /* With `sigmoid_router`: the selection, the scatter and an ungated shared arm's gate fill in
         * one launch (`router_sigmoid_topk_scatter`) wherever the pass fits the sort's one
         * workgroup; the separate ops otherwise. Byte-identical either way. */
        int     router_fuse = 0;
        int64_t router_fuse_rows = 0;
        /* Block-fp8 experts whose scale plane is f32 (format 9, dtype fp8a8f32). */
        int     expert_f32_scale = 0;
        double  route_scale = 1.0;
        /* With `sigmoid_router`: group-limited selection over `n_group` groups, `topk_group` kept
         * (router_sigmoid_group_topk; Ling-3.0). 1 is GLM's single group. The fused selection and
         * sort is single-group, so a grouped router runs the separate pair. */
        int64_t n_group = 1, topk_group = 1;
        /* Clamp of the SwiGLU product (swiglu_clamped); 0 is none. */
        double  swiglu_limit = 0.0;
        /* The shared arm's clamp where it differs from the routed one (Ling-3.0 clamps its shared
         * expert at 5 or 7 and its routed ones at 4, in different layers); negative: the routed
         * arm's. */
        double  shared_swiglu_limit = -1.0;
        /* Clip after the SiLU (`swiglu_step`) rather than before it (`swiglu_clamped`), for both
         * arms. */
        int     swiglu_step = 0;
        /* With `swiglu_limit`: the clamped product and its quantiser as one launch
         * (GateQuant::fuse_clamped), for the routed and the shared arm. */
        int     swiglu_quant = 0;
        /* A shared arm without its sigmoid gate: the gate plane is filled with 1. */
        int     shared_ungated = 0;
        /* At TP1 the caller may fill the ungated arm's ones plane once for the whole step,
         * rather than each layer/pass filling the same plane again. */
        int     shared_one_external = 0;
        /* Add the already-rounded routed and shared BF16 outputs in FP32, then round to BF16.
         * At TP1 the ungated gather preserves both roundings; TP>1 reduces each arm separately
         * before combining, so its gather cannot fold the shared output. */
        int     shared_fp32_combine = 0;
        /* Experts without a gate (Nemotron-H): one projection up (`up_proj`), relu(x)^2, and down,
         * so the first GEMM is n_ff_exp wide rather than 2 * n_ff_exp and the quantiser between
         * the GEMMs squares rather than gates (GateQuant's "relu2"). The routed arm only: such a
         * family's shared expert is the caller's. */
        int     ungated = 0;
        /* With `ungated`: Mistral's tanh-clamped relu^2 instead of plain relu^2,
         * max(c tanh(x / c), 0)^2 at c = relu2_limit (16.0 on NemoChonk). 0 is unclamped. */
        double  relu2_limit = 0.0;
        /* With `relu2_limit`: round the clamp to bf16 before squaring (routed-expert reference). */
        int     relu2_round = 1;
        /* The router's input width when it is not the experts' (Nemotron-H's latent experts: the
         * router scores the full hidden state, the experts read a narrower projection of it, and
         * this block's Geom is the experts'). 0 means n_embd. With it the router reads
         * Wire::route. The sigmoid router only. */
        int64_t router_k = 0;
        /* Bypass GlmRouter row-split and column-split all_gather collectives when the caller
         * overlaps the router with a concurrent collective on another lane (upstream #1453). */
        bool    no_router_row_split = false;
        /* The caller reduces the block's delta across ranks, because it applies more linear work
         * to it first (Nemotron-H's latent up-projection); no all-reduce is declared. */
        int     no_reduce = 0;
        /* 4-bit experts (`i4*bf16[1x128]`) rather than E4M3 (`fp8_e4m3*bf16[128x128]`); for
         * Qwen3.8-Flash-Next this decides whether the model fits two cards (see the `moe_gemm_w4a8`
         * registry row). It is the stored encoding: probe() reads it from the first expert's
         * encoding (container, checkpoint or rad-convert recipe) and declare() refuses an expert
         * whose encoding differs.
         *
         * A packed 4-bit row is K/2 bytes, so a width shard must fall on a scale group; declare()
         * checks this per rank. */
        int     expert_w4    = 0;
        /* OCP E2M1 codes with E8M0 scales per 32 of K; kept canonical for host-tier reads. */
        int     expert_mx    = 0;
        /* HEPH records (heph_record.h): MXFP4 weights as trellis labels, on the MXFP4 experts'
         * activations. Ungated relu^2 experts only. */
        int     expert_heph  = 0;
        /* Rotated: a 128-wide Walsh-Hadamard along K baked into the stored expert weight and the
         * activation meeting it (the encoding's `fwht128` transform, dtype `w4a8h`; only with
         * `expert_w4`).
         *
         * Runtime cost: the rotation rides in the quantiser's registers. The down projection's
         * input comes from this block's own gated quantiser, which simply becomes the rotated one.
         * The gate_up input is the normed activation, which the shared expert also reads and which
         * must stay unrotated, so it costs a second (q, scale) pair and one `had_quant_act_fp8`
         * launch per layer.
         *
         * Alone, rotation is worse for round-to-nearest (2x for RTN int4 on the 27B; group-128
         * absmax already handles range). It is the basis GPTQ's error feedback quantises in. */
        int     expert_rot   = 0;
        /* Codebook: the rotated codes index a sixteen-entry `table` plane (libquant's
         * `table=w4nl`, non-uniform levels) instead of -8..7 (dtype `w4nla8h`). Only with
         * `expert_rot`. The codes view selects the table beside the codes so the kernel's relayout
         * can check it. */
        int     expert_nl    = 0;
        /* Scales per 64 of K: one E4M3 byte under a fixed 2^-13 (dtype `w4nl64a8h`, libr4d's
         * kW4G64Scale), the same bytes as one bf16 per 128. Only with `expert_nl`. The scale views
         * select the fixed second level, which the relayout checks against the kernel's constant.
         * The value is scale groups per 128 of K: 2 for 64, 4 for 32 (`w4nl32a8h`). */
        int     expert_g64   = 0;
        /* 5-bit codes: libquant's 32-level `table=w5nl` at w4nl64a8h's scales (dtype
         * `w5nl64a8h`), sign in the high bit. Only with `expert_g64` 2. This is the probed
         * layer's; the 64-group codebook forms may differ by layer and projection, and declare()
         * resolves each layer's (MoeQKTQ::fmt). */
        int     expert_w5    = 0;
        int     expert_w6    = 0; /* six-bit codebook, E4M3 scale per 64 */
        /* Int8 experts (`i8*bf16[1x128]/fwht128`): codes -127..127 with a bf16 scale per (row, 128
         * of K), each 128 of K rotated as `expert_rot` describes, read against int8 activations
         * (dtype `i8a8h`). The eight-bit expert of an int8 model, where block fp8 is that of an
         * E4M3 one. Set with `expert_rot`. */
        int     expert_i8    = 0;
        /* Experts as IQR weights: the rotated computed trellis (libquant's tcq_code=mad) under one
         * f32 scale a row, two to six bits a code, each expert decoded where the grouped GEMM
         * reads it against the rotated int8 activations (dtype `i8a8h`, libr4d's moe_gemm_iqr).
         * Set with `expert_rot`. */
        int     expert_iqr   = 0;
        /* KTQ trellis experts (the `ktqi` encoding (and legacy `exl3i` until r0.9.0) of common/ktqimport: gate_up stacked with suh.1, down
         * plain; what ktqquant write for a trunk weight): whole experts like bf16, read by
         * moe_ktq_gate_up / moe_ktq_down (common/ktqimport/include/ktqi_moe_abi.h), which take the bf16
         * activation and do the rotations and silu(gate) * up (with swiglu_limit) themselves. The rate and the
         * codebook are each layer's and projection's own. Format 15. */
        int     expert_ktqi = 0;
        /* Ragged-KTQ-v1 experts (ktqi_ragged_abi.h): ungated per-expert variable intermediate width
         * W_e <= n_ff_exp packed into 8 disjoint whole-expert U32/U8 chunk blobs
         * (`blk.<l>.ffn_{up,down}_exps.rk.<c>`). Served whole-expert (EP) via moe_ktq_up_ragged /
         * moe_ktq_down_ragged across TP1/TP2/TP4/TP8. */
        int     expert_ragged = 0;
        int64_t rk_chunk_exp = 64;
        int64_t rk_chunk_base = 0;
        int64_t rk_n_chunks = 0;
        int     rk_chunk0_mapped = 0;
        /* Optional gated activation for KTQ gate_up (null keeps default silu; e.g. "gelu_tanh"). */
        const char* glu = nullptr;
        /* Plain bf16 experts (no quantising recipe). Both GEMMs are `moe_gemm` over one table of
         * whole experts with `silu_mul` between, and the shared arm follows the trunk
         * (Geom::w_bf16). Not sliced by parity: each expert is served whole on its rank, which
         * also keeps it one container run for the file tier. */
        int     expert_bf16  = 0;
        /* llama.cpp's blocks (a GGUF's experts, imported as their type's planes; rad_ggml.h): whole
         * experts like bf16, read by `moe_gemm_ggml` against the bf16 activation. The type is each
         * layer's and projection's own (declare reads it), since a release mixes them. */
        int     expert_ggml  = 0;
        /* The layer and global expert whose gate_up probe() read the format from (and so mapped);
         * declare() maps the rest. Layer -1: none. */
        int64_t probed_layer = -1;
        int64_t probed_expert = 0;
        /* Experts from `probed_expert` on that probe() mapped: it skips experts a quantised layer
         * keeps bf16 (see `prot`) to reach the first in the layer's format. */
        int64_t probed_count = 1;
        /* The GPTQ calibration tap (rad_arch.h). On, the block declares an f32 [K, K] PERSIST
         * accumulator and a `gram_accum` for each expert projection, runs until
         * RADIANCE_CALIB_TOKENS tokens, writes them to RADIANCE_CALIB_DIR and switches off.
         *
         * A separate run, not a serving mode: the accumulators are 1.34 GB over 48 layers at this
         * model's widths and the dump synchronises the stream. rad-convert reads the files.
         *
         * It taps the quantiser's output, the operand the expert GEMM contracts; under
         * `expert_rot` that is rotated, the same basis the packer quantises in. */
        int     calib        = 0;
        /* Where the tap writes and after how many tokens: the plugin's --calib-dir and the
         * --calib-corpus token count (RadBuildCtx::calib_dir, calib_tokens). Empty and 0 fall
         * back to RADIANCE_CALIB_DIR and RADIANCE_CALIB_TOKENS (calib_dir(), calib_target()). */
        std::string calib_out;
        long long   calib_rows_target = 0;
        const char* calib_out_dir() const {
            return calib_out.empty() ? calib_dir() : calib_out.c_str();
        }
        long long   calib_rows_goal() const {
            return calib_rows_target > 0 ? calib_rows_target : calib_target();
        }
        int64_t rows         = 0;   /* tokens per pass; 0 means the whole step */
        /* The caller routes (ERNIE-5.5's split-feature router, rad_block_ernie_moe.h): it writes
         * Wire::ids (i32) and Wire::ew (f32) for the whole step before step(), and this block
         * declares no router, no selection and none of their fused forms; the scatter starts the
         * routed arm. Not with `sigmoid_router`. */
        int     ext_router   = 0;
        /* SiTU experts (ERNIE-5.5's SituAndMul, beta 4 and linear_beta 25): situ_mul then
         * quant_act_fp8 between the GEMMs (GateQuant's "situ"), for the routed arm and a shared
         * one. Unclamped and gated. */
        int     situ         = 0;
        /* Serve OCP MXFP4 experts as stored rather than refusing them by name (ERNIE-5.5's W4A8
         * QAT routed experts). Set by the plugin before probe(). */
        int     allow_mxfp4  = 0;
        /* A BF16 residual stream can feed quantised experts without an upstream quantiser. */
        int     quantize_expert_input = 0;
    };

    /* Only the four planes with one row per (token, slot) are a pass tall; everything else has one
     * row per token, is sized at max_tok and sliced by the pass offset. This is required, not an
     * optimisation: LinearQ and GateQuant slice input and output with the same `r0`, so a
     * pass-tall shared-expert output would be overrun on the second pass. */
    struct Wire {
        rad_buf x       = 0;   /* [max_tok, n_embd]  the residual stream */
        ActQ  h{};           /* [max_tok, n_embd]  normed input, then the block's delta */
        /* The router's input when Config::router_k is set; `h` otherwise. */
        rad_buf route   = 0;   /* [max_tok, router_k]  bf16 */
        /* Rotated codes of the same input (only `q` and `s`; `x` is `h`'s). Declared only with
         * `expert_rot`: the routed gate_up reads them, the shared expert reads `h`'s. */
        ActQ  hr{};          /* [max_tok, n_embd]  q + scale only */
        /* the routing, one row per token */
        rad_buf logits  = 0;   /* [max_tok, n_expert_all] bf16, the model's expert count */
        rad_buf ids     = 0;   /* [max_tok, top_k]      i32 */
        rad_buf ew      = 0;   /* [max_tok, top_k]      F32 for sigmoid_router, BF16 otherwise */
        rad_buf eoff    = 0;   /* [n_expert + 1]        i32 */
        rad_buf ecnt    = 0;   /* [n_expert]            i32 */
        /* Above 0, `ecnt` is the model's routing table (rad_route_table), [layers, ecnt_pitch],
         * and this block's counts are its row `layer`: the report then costs no copy and every
         * layer keeps its own counts. 0: `ecnt` is one row, which the layers sharing the wire
         * overwrite in turn. */
        int64_t ecnt_pitch = 0;
        /* the expert planes, one row per (token, slot), a pass tall */
        rad_buf sorted  = 0;   /* [rows * top_k]               i32, pass-relative slot indices */
        /* Each slot's row in `sorted`, -1 when dropped; with it the sort writes the gather's slot
         * table (moe_scatter_inv, moe_gather_inv). Optional. */
        rad_buf inv     = 0;   /* [rows * top_k]               i32 */
        rad_buf egu     = 0;   /* [rows * top_k, 2 * n_ff_exp] bf16 */
        ActQ  eff{};         /* [rows * top_k, n_ff_exp] */
        rad_buf edn     = 0;   /* [rows * top_k, n_embd]       bf16, in sorted order */
        rad_buf gather_q8 = 0; /* optional rotated int8 codes written by moe_gather_inv_i8g */
        rad_buf gather_s8 = 0; /* optional rotated int8 scales written by moe_gather_inv_i8g */
        int64_t gather_g8 = 0; /* scale group for gather_q8 (128 or 256); 0 disables */
        /* back in token order, and the shared expert, one row per token */
        rad_buf moe     = 0;   /* [max_tok, n_embd]           bf16; separate routed output if needed */
        rad_buf sgu     = 0;   /* [max_tok, 2 * n_ff_shared]  bf16 */
        ActQ  sff{};         /* [max_tok, n_ff_shared] */
        rad_buf sout    = 0;   /* [max_tok, n_embd]           bf16 */
        rad_buf sgate   = 0;   /* [max_tok, 1]                bf16 */
        KtqAqBuf* aq    = nullptr; /* optional shared KTQ AQ row buffer for KTQ shared experts */
        const KtqAq* aq_in = nullptr; /* optional caller KtqAq site on w.h.x for KTQ op_sh_gu */
        int     aq_in_plane = 0;   /* plane index inside w.aq_in for op_sh_gu */
        KtqNtPrepBuf* nt_prep = nullptr; /* optional shared multi-plane f16 rotation buffer */
    };

    /* Checkpoint names. `experts` is a prefix ("....mlp.experts") from which per-expert names are
     * built; `shared` likewise for the dense expert, null when the family has none (then
     * `shared_gate` must be null too).
     *
     * The config travels here, not as a declare() argument, so declare() has the same signature
     * as MlpQ's and MtpBlockQ can be a template over both. */
    struct Src {
        Config      cfg{};
        const char* norm        = nullptr;
        const char* router      = nullptr;   /* mlp.gate.weight, [n_expert, n_embd] bf16 */
        const char* router_bias = nullptr;   /* GLM noaux_tc correction bias */
        /* DeepSeek-V4.1's image-span correction (layers.*.ffn.gate.bias_vl): selects experts on
         * rows whose RadBatch::vl_mask is 1 instead of `router_bias`. Null: the text bias only. */
        const char* router_bias_vl = nullptr;
        const char* experts     = nullptr;   /* prefix; ".<e>.{gate,up,down}_proj.weight" */
        /* The per-expert tensors' names under `experts` (".<e>.<name>.weight"): Hugging Face's
         * spelling unless a family ships its own (DeepSeek's release: w1, w3, w2). */
        const char* expert_gate = "gate_proj";
        const char* expert_up   = "up_proj";
        const char* expert_down = "down_proj";
        const char* shared      = nullptr;   /* prefix; ".{gate,up,down}_proj.weight" */
        /* Stacked checkpoints (recent releases) store all experts in two tensors:
         * `mlp.experts.gate_up_proj` [n_expert, 2*n_ff, n_embd] and `mlp.experts.down_proj`
         * [n_expert, n_embd, n_ff]. Set these instead of `experts`; each expert maps to a dim-0
         * slice (rad_arch.h: map_slice; core/format/checkpoint.cpp takes it as a view, with a
         * block-fp8 checkpoint's stacked `_scale_inv` at the same index). The stacked gate_up is
         * already fused gate rows first, as this block wants. */
        const char* experts_gate_up = nullptr;
        const char* experts_down    = nullptr;
        /* Some GGUF writers retain gate and up as separate stacked tensors. These three fields
         * describe that layout; each expert's gate/up slices are fused at conversion. */
        const char* experts_gate = nullptr;
        const char* experts_up   = nullptr;
        const char* shared_mlp_gate = nullptr;
        const char* shared_mlp_up   = nullptr;
        const char* shared_mlp_down = nullptr;
        const char* shared_gate = nullptr;   /* mlp.shared_expert_gate.weight, [1, n_embd] */
        const char* router_linear_bias = nullptr;
    };

    Geom   g{};
    Config c{};
    Wire   w{};
    int    layer = 0;

    /* Local expert e's number in the checkpoint (Config::expert_ids). */
    long long gid(int64_t e) const {
        return c.expert_ids ? (long long)c.expert_ids[e] : (long long)(c.expert_base + e);
    }

    rad_weight w_norm = 0, w_router = 0, w_router_bias = 0, w_sgate = 0;
    GlmRouter glm_router{};
    /* The input was normed and quantised by the caller; this block declares no norm. */
    bool       ext_in = false;
    /* The weight runs. Only the first handle and the count reach an issue (RAD_WTAB); the rest are
     * kept so a declaration failure can name its expert. */
    std::vector<rad_weight> w_gu, w_gus, w_dn, w_dns;

    NormQuant nq_h{};
    GateQuant gq_exp{}, gq_sh{};
    /* The shared arm's gate_up and its quantiser as one launch (decl_gated_fold_iqr), and the rows
     * it serves; 0 where the pair runs. */
    rad_op     op_sh_gated = 0;
    int64_t    sh_gated_rows = 0;
    /* Whether the routed gate_up is a trellis weight (moe_gemm_iqr), and the routed rows from
     * which the shared arm's first stage then runs beside the router instead (pass()). */
    bool       gu_trellis = false;
    static constexpr int64_t kSharedFirstRows = 100;
    /* The steps, by their rows [lo, hi], whose shared down projection is issued in front of the
     * routed down GEMM instead of behind it (pass()); hi 0, the default, keeps it behind on
     * every step. */
    int64_t    sh_down_first_lo = 0, sh_down_first_hi = 0;
    LinearQ         sh_gate_up{}, sh_down{};
    KtqDenseWeight wt_sh_gu{}, wt_sh_dn{};
    KtqAq           aq_sh_dn{};
    KtqNtPrep       prep_sh_gu{};
    KtqI8In         i8_sh_gu{}, i8_sh_dn{};
    rad_op          op_sh_gu = 0, op_sh_dn = 0;
    bool            sh_gu_ktq = false, sh_dn_ktq = false, sh_gu_uses_aq_in = false;
    rad_op op_router = 0, op_topk = 0, op_scatter = 0;
    /* `op_scatter` is moe_scatter_inv and `op_gather` moe_gather_inv: the sort writes `w.inv` and
     * the gather reads it (Wire::inv). `gather_q8` is true when `op_gather` resolves to
     * `moe_gather_inv_i8g`, writing rotated int8 codes and scales alongside the bf16 sum. */
    bool   scatter_inv = false, gather_inv = false, gather_q8 = false;
    /* `router_topk_scatter`, if it resolves: topk and scatter in one launch. The pair is declared
     * either way, since the fused form is bounded by the sort's single workgroup and a prefill
     * chunk exceeds it. */
    rad_op  op_topk_scatter = 0;
    int64_t topk_scatter_rows = 0;
    /* `router_gemm_topk_scatter`, if it resolves: the router GEMM fused in front, up to
     * `router_fused_rows` tokens, plus the shared expert's gate (`op_sgate`) when
     * `router_fused_gate`. Otherwise, or for larger passes, the separate ops run. */
    rad_op  op_router_fused = 0;
    int64_t router_fused_rows = 0;
    bool    router_fused_gate = false;
    /* `router_sigmoid_topk_scatter` (Config::router_fuse), up to `sigmoid_scatter_rows` tokens,
     * writing the shared gate's fill too when `sigmoid_scatter_gate`. */
    rad_op  op_sigmoid_scatter = 0;
    int64_t sigmoid_scatter_rows = 0;
    bool    sigmoid_scatter_gate = false;
    /* `router_sigmoid_gemm_topk_scatter` (libr4d_nemochonk), fusing the sigmoid router GEMM +
     * bias top-k + counting scatter into one chained launch for small steps (M <= 64). */
    rad_op  op_sigmoid_gemm_scatter = 0;
    int64_t sigmoid_gemm_rows = 0;
    /* `bailing_router_sigmoid_gemm_group_topk_scatter` (libr4d_bailing), fusing the BF16/F32
     * router GEMM + group-limited sigmoid top-k + stable counting scatter (+ optional gate fill
     * and inverse map) into one chained launch for M <= 64. */
    rad_op  op_sigmoid_group_gemm_scatter = 0;
    int64_t sigmoid_group_gemm_rows = 0;
    bool    sigmoid_group_gemm_gate = false;
    /* Persistent chained MXFP4 direct-dot decode kernels (libr4d_nemochonk).
     * Empirical RDNA 4 crossover: direct-dot wins at M <= 8..12 (rows*top_k <= 128, c=1..2),
     * while WMMA tensor cores win at M >= 16 (c=4/c=8). Override via RADIANCE_NEMO_MX_MAX_ACT. */
    rad_op  op_mx_up_relu2 = 0;
    rad_op  op_mx_down = 0;
    int64_t mx_decode_max_rows = 0;
    int64_t mx_up_max_rows = 0;
    int64_t mx_down_max_rows = 0;
    static bool want_mxfp4_decode() {
        const char* e = std::getenv("RADIANCE_NEMO_MXFP4_DECODE");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_mxfp4_prefill_fused_up() {
        const char* e = std::getenv("RADIANCE_NEMO_MXFP4_PF_FUSED_UP");
        return !(e && e[0] == '0' && !e[1]);
    }
    static int64_t mx_max_act_rows() {
        const char* e = std::getenv("RADIANCE_NEMO_MX_MAX_ACT");
        if (e && *e) {
            const long long v = std::strtoll(e, nullptr, 10);
            if (v >= 1 && v <= 320) return (int64_t)v;
        }
        return 128;
    }
    bool use_mx_up_relu2(int64_t rows) const {
        return op_mx_up_relu2 != 0 && rows >= 1 && rows <= mx_up_max_rows &&
               rows * c.top_k <= mx_max_act_rows() && !c.calib;
    }
    bool use_mx_down(int64_t rows) const {
        return op_mx_down != 0 && rows >= 1 && rows <= mx_down_max_rows &&
               rows * c.top_k <= mx_max_act_rows() && !c.calib;
    }
    /* The rotated re-quantisation of the block input, declared only when `expert_rot` is set and
     * the caller does not already write `w.hr`. */
    rad_op op_hq = 0;
    /* The caller's read writes the rotated pair (HyperConn::Config::rotate), so this block declares
     * no quantiser for it. Set before declare. */
    bool   hr_in = false;
    rad_op op_gu = 0, op_gu_gated = 0, op_gu_relu2_fp8 = 0, op_dn = 0, op_gather = 0;
    /* The routed arm's activations are int8: rotated codes with an f32 scale per (row, group),
     * which the grouped GEMMs meet with the iu8 WMMA (the `a8i8` and `i8a8h` dtypes). The
     * architecture asks for it by feeding `Wire::eff` int8 (ActQ::q8_fed with q8_rot); int8
     * experts take nothing else, and the rotated four-bit forms take either. Resolved by
     * declare(). */
    bool    a8 = false;
    /* The codes gate_up reads and the K one of their scales covers: `h`'s own pair where the
     * trunk feeds rotated int8 (at its group, 128 or IQ8R's 256), else `hr`'s. */
    rad_buf gin_q = 0, gin_s = 0;
    int64_t gin_g = RAD_SCALE_GROUP;
    /* Protected experts: local experts a quantised layer keeps bf16, the few whose output dwarfs
     * the rest (radiance:docs/MOE-W4.md). The scatter sorts them last (`protect`, `prot_list`), the
     * quantised GEMMs serve the other `n_reg`, and a bf16 grouped GEMM pair serves these over the
     * trailing offsets: gate_up into `b_pgu`, the gate into `pff`, down into the `edn` rows the
     * quantised down left zero. */
    std::vector<int64_t>    prot;
    const char*             prot_list = nullptr;
    /* Next-layer expert prefetch (rad_expert_prefetch). `xp_next` is the next routed layer, which
     * this one predicts for from its router input; the architecture links them after declare.
     * `xp` describes this layer to its predecessor: its router and, per model expert, the four
     * handles its table entries hold and its place in the routing counts. Quantised experts only;
     * a layer without a description gets no prediction. */
    const MoeQKTQ*           xp_next = nullptr;
    RadPrefetchNext         xp{};
    std::vector<rad_weight> xp_parts;
    std::vector<int32_t>    xp_count_at;
    int64_t                 n_reg = 0;
    /* How many weight-table classes the quantised GEMMs take: 2 by parity (`moe_gemm_q`), or 4 by
     * number mod 4 (`moe_gemm_q_mod4`, Config::ff_lo4). */
    int                     ncls = 2;
    /* This layer's gate_up and down formats (format_of's numbers), resolved by declare(): the
     * probed layer's, except that among the forms reading one input (declare()'s `family`: the
     * codebook forms at E4M3 scales, or under an int8 routed arm every form with an int8 row) each
     * projection of each layer takes its own experts'. */
    int                     fmt[2] = { 0, 0 };
    /* The encoding of the layer's first quantised expert, per projection: a trellis's code width
     * is the views' dtype. */
    RadEncoding             fenc[2]{};
    std::vector<rad_weight> w_pgu, w_pdn;
    rad_buf                 b_pgu = 0;
    ActQ                  pff{};
    GateQuant            gq_prot{};
    rad_op                  op_pgu = 0, op_pdn = 0;
    /* The gather folds in the shared arm when there is one, reading `sout` and `sgate` and writing
     * the block's delta straight into `h.x`; `w.moe` is then unused. */
    bool   gfold = false;
    /* The following write performs the gather up to this many tokens, per wire (HyperConn's
     * gather_rows / gather_rows6, set by the architecture after that write is declared; 0 where
     * not). Where gather_taken() agrees, the block leaves its routed rows unsummed. */
    int64_t gather_out_rows = 0;
    int64_t gather_out_rows6 = 0;
    int64_t gather_norm_rows = 0;
    int64_t gather_lat_ar_rows = 0;
    bool selection_fused(int64_t rows, const int32_t* vl_mask) const {
        return op_sigmoid_scatter && rows <= sigmoid_scatter_rows &&
               !(glm_router.masked() && vl_mask);
    }
    bool group_gemm_fused(int64_t rows, const int32_t* vl_mask) const {
        return op_sigmoid_group_gemm_scatter && rows <= sigmoid_group_gemm_rows &&
               !(glm_router.masked() && vl_mask);
    }
    bool selection_fills_gate(int64_t rows, const int32_t* vl_mask) const {
        if (rows > c.rows) return false;
        return (router_fused_gate && rows <= router_fused_rows) ||
               (sigmoid_group_gemm_gate && group_gemm_fused(rows, vl_mask)) ||
               (sigmoid_scatter_gate && selection_fused(rows, vl_mask));
    }
    bool gather_norm_takes(int64_t T) const {
        return gather_norm_rows > 0 && T <= gather_norm_rows && T <= c.rows && !op_combine &&
               ar_out && ar_out_take == kArOutWideNormKtq && ar_wide_norm_takes_ktq(g, T);
    }
    bool gather_lat_ar_takes(int64_t T) const {
        return gather_lat_ar_rows > 0 && T <= gather_lat_ar_rows && T <= c.rows && !op_combine;
    }
    /* The calibration tap's accumulators and ops; zero unless `Config::calib`. `calib_rows` and
     * `calib_done` are mutable because `pass` is const. The count is per block, so every block
     * reaches its target on the same pass. */
    rad_buf b_gram_gu = 0, b_gram_dn = 0;
    rad_op  op_gram_gu = 0, op_gram_dn = 0;
    /* The domain the tap sums in, recorded in its files (calib_write): the rotation width when the
     * GEMMs read rotated codes, else 0. */
    uint32_t gram_domain = 0;
    /* Files are named after the weight they will pack, minus the expert index. That is the whole
     * protocol with the GPTQ quantiser: the recipe gives the directory (`calib=`), rad-convert the
     * weight's logical name, and libquant strips `.<e>.weight` to find the file. */
    const char* gram_gu_stem = nullptr;
    const char* gram_dn_stem = nullptr;
    mutable long long calib_rows = 0;
    mutable bool      calib_done = false;
    /* Per-expert down-projection Hessians (rad_arch.h: CalibExperts), beside the pooled one: a
     * layer-sized scratch of `ne` [n_ff_exp, n_ff_exp] squares, a `gram_accum` into each over that
     * expert's rows, summed on the host. */
    rad_buf b_gram_dne = 0;
    rad_op  op_gram_dne = 0;
    mutable CalibExperts calib_dne;
    mutable bool         calib_dne_failed = false;
    void calib_experts_pass(RadCtx* c_, const std::vector<int32_t>& off) const;
    bool calib_read_offsets(RadCtx* c_, int64_t slots, std::vector<int32_t>* off) const;
    mutable bool calib_rows_failed = false;
    /* RADIANCE_CALIB_ROWS (rad_calib_rows.h): row samples of the same inputs. */
    mutable CalibRows rows_gu, rows_dn;
    mutable std::vector<CalibRows> rows_e_gu, rows_e_dn;
    void calib_rows_pass(RadCtx* c_, int64_t r0, int64_t rows, int64_t live) const;
    void calib_rows_experts(RadCtx* c_, const std::vector<int32_t>& off, int64_t r0) const;
    bool calib_rows_write(const char* dir, int rank) const;
    rad_op op_sgate = 0;
    bool   has_shared = false;
    rad_op op_combine = 0; /* BF16 inputs, FP32 addition, one BF16 rounding */
    rad_op op_moe_ar = 0, op_shared_ar = 0;
    rad_op op_ar = 0, op_add = 0;
    bool   ar_out = false;
    /* Which wires the consumer of this block's all-reduce takes. Set before declare; see
     * AttnGatedQ::ar_out_take. */
    int    ar_out_take = kArOutNorm;
    /* Optional row bounds on folding all_reduce into the next block's op_arn (0 = unbounded):
     * when set, the consumer folds this block's all_reduce only for [ar_out_min_rows, ar_out_max_rows]
     * (e.g. skipping T=1 when the next block runs ktqi_actq form=xb, and T >= aq.min_rows when it
     * runs int8 ktqi_actq); outside that band this block issues its own op_ar. */
    int64_t ar_out_min_rows = 0;
    int64_t ar_out_max_rows = 0;

    /* Reads the stored expert format from layer `l`'s first expert's gate_up encoding into `cfg`
     * (expert_w4, expert_rot, ...). That name map is declared here and skipped by declare(). Called
     * before any layer is declared, because the architecture sizes the rotated activation and
     * tells the preceding connection to write it. An unknown encoding (no model behind the
     * builder) means block fp8. */
    static int probe(RadBuilder* b, Names& nm, int l, const Src& src, Config* cfg);
    /* The format `e` names: 0 block fp8, 1 four-bit, 2 four-bit rotated, 3 plain bf16, 4 the
     * rotated w4nl codebook, 5 and 6 that codebook at E4M3 scales per 64 and 32 of K, 7 its
     * five-bit form per 64, 8 OCP MXFP4, 9 block fp8 at f32 scales, 10 rotated int8, 11 the rotated
     * computed trellis under one f32 scale a row (an IQR weight an expert), 12 the codebook's
     * six-bit form per 64, 13 llama.cpp's blocks of any GGUF type moe_gemm_ggml reads,
     * 15 KTQ trellis records (the ktqi encoding, plus legacy exl3i until r0.9.0), 16 HEPH records (no
     * row in kServed: their ops are HephMoeBank's); RAD_E_DTYPE otherwise. */
    static int format_of(const RadEncoding& e);
    /* format_of's numbers as the grouped GEMMs' dtype strings against an E4M3 activation, and
     * against an int8 one (null: the format has no such row). Int8 experts read int8 only. 13,
     * llama.cpp's blocks, names the family: moe_gemm_ggml takes the type itself. */
    static constexpr const char* kServed[16] = { "fp8a8", "w4a8", "w4a8h", "bf16", "w4nla8h",
                                                 "w4nl64a8h", "w4nl32a8h", "w5nl64a8h", "mxfp4a8",
                                                 "fp8a8f32", nullptr, nullptr, "w6nl64a8h", "ggml",
                                                 nullptr, "ktqi" };
    static constexpr const char* kServed8[16] = { nullptr, nullptr, "w4a8i8h", nullptr, nullptr,
                                                 "w4nl64a8i8h", "w4nl32a8i8h", nullptr, nullptr,
                                                 nullptr, "i8a8h", "i8a8h", nullptr, nullptr, nullptr,
                                                 nullptr };
    struct EFmt {
        uint32_t    cdt;
        const char* cplanes;
        uint32_t    sdt;
        int64_t     sgk;
        const char* splanes;
    };
    static EFmt efmt_of(int f, const RadEncoding& fe);
    struct Serve {
        int         f = 0;
        EFmt        ef{ 0, nullptr, 0, 0, nullptr };
        int         ktq_m = 0;
        int         ktq_cb = -1;
        RadEncoding enc{};
        int64_t     ff = 0;   /* full unsharded expert intermediate width (0 = layer default) */
    };
    static bool same_serve(const Serve& a, const Serve& b) {
        const auto seq = [](const char* x, const char* y) {
            return x == y || (x && y && !std::strcmp(x, y));
        };
        return a.f == b.f && a.ff == b.ff && a.ktq_m == b.ktq_m && a.ktq_cb == b.ktq_cb &&
               a.ef.cdt == b.ef.cdt && a.ef.sdt == b.ef.sdt &&
               a.ef.sgk == b.ef.sgk && seq(a.ef.cplanes, b.ef.cplanes) &&
               seq(a.ef.splanes, b.ef.splanes);
    }
    static size_t cohort_of(std::vector<Serve>& ex_gu, std::vector<Serve>& ex_dn,
                            const Serve& gu, const Serve& dn) {
        size_t g = 0;
        while (g < ex_gu.size() && !(same_serve(ex_gu[g], gu) && same_serve(ex_dn[g], dn))) ++g;
        if (g == ex_gu.size()) { ex_gu.push_back(gu); ex_dn.push_back(dn); }
        return g;
    }
    struct Cohort {
        int64_t base = 0, len = 0;
        int64_t w_local = 0;  /* per-rank intermediate width when cohort is narrower than layer max */
        Serve   s[2]{};
        rad_op  op[2] = { 0, 0 };
        rad_op  op_gu_relu2_fp8 = 0;
    };
    std::vector<Cohort>  cohorts;
    std::vector<int32_t> label_ids;
    static int rate_groups(RadBuilder* b, Names& nm, int l, int64_t n_expert_all,
                           std::vector<int>* group);
    /* Per projection (gate_up, down), the GGUF type and its block along K of this layer's experts
     * under expert_ggml. */
    const char* ggml_ty[2] = { nullptr, nullptr };
    int64_t     ggml_blk[2] = { 0, 0 };
    /* Shared KTQ expert bank (ktqi_moe_bank.h): rates, codebooks, parity weight tables, ops. */
    KtqiMoeBank ktq_bank{};
    /* HEPH experts: their labels and exps are w_gu / w_gus and w_dn / w_dns, in place order. */
    rad::ktq::HephMoeBank heph_bank{};
    /* A step of T tokens reads w.h.x alone: no pass of it is taller than the up op quantises. */
    bool heph_up_reads_x(int64_t T) const {
        return c.expert_heph && rad::ktq::HephMoeBank::up_reads_x(T) && T <= c.rows;
    }
    bool        ktq_up_mod4 = false;
    rad_buf     b_xih = 0;      /* gate_up's f16 h (rotated for down, h_rot 1), [rows * top_k, n_ff_exp] */
    int declare_ktqi(RadBuilder* b, Names& nm, int l, const std::vector<int64_t>& reg);
    int declare_ktqi_up_mod4(RadBuilder* b, Names& nm, int l, const std::vector<int64_t>& reg);
    void issue_ktqi_up_mod4(RadCtx* c_, rad_op op_h, int64_t rows, RadOperand in,
                            RadOperand out) const;
    /* Ragged-KTQ-v1 chunk weights and geometry (when Config::expert_ragged != 0). */
    std::vector<rad_weight> w_rk_up, w_rk_dn;
    int64_t     rk_max_W_layer = 0;
    int         rk_m_up = 0, rk_m_dn = 0;
    int declare_ragged(RadBuilder* b, Names& nm, int l);
    void issue_ragged(RadCtx* c_, rad_op op_h, int op, int64_t rows, RadOperand in, RadOperand out) const;
    /* Optional prefill fused down + deterministic int32 gather + optional shared/HyperConn write. */
    rad_op      op_dn_gather = 0;
    rad_buf     dng_hc_inj = 0;
    rad_buf     dng_hc_h = 0;
    int64_t     dng_hc_n = 0;
    int64_t     dng_min_rows = 65;
    bool dng_writes_hc() const { return op_dn_gather != 0 && dng_hc_n > 0 && dng_hc_h != 0; }
    bool use_dn_gather(int64_t step_rows) const {
        const int64_t min_r = (gather_q8 && dng_min_rows < 129) ? 129 : dng_min_rows;
        return (c.expert_ktqi || c.expert_ragged) && op_dn_gather != 0 && step_rows >= min_r &&
               (c.expert_ragged || ktq_bank.cohorts.size() <= 1) && !op_pgu && !op_combine;
    }
    void declare_ktqi_down_gather(RadBuilder* b, rad_buf hc_inj = 0, rad_buf hc_h = 0, int64_t hc_n = 0) {
        const char* env = std::getenv("RADIANCE_KTQ_DOWN_GATHER");
        if (env && env[0] == '0' && !env[1]) return;
        if (op_pgu || op_combine) return;
        const bool with_hc = hc_n > 0 && hc_inj != 0 && hc_h != 0;
        const rad_buf y_out = with_hc ? (rad_buf)0 : w.h.x;
        if (c.expert_ragged) {
            if (w_rk_dn.empty() || !rad_op_declared(b, "moe_ktq_down_ragged_gather")) return;
            const int64_t nc = (int64_t)w_rk_dn.size();
            const RadParam dp[] = {
                RAD_INT("n_expert", c.n_expert),
                RAD_INT("n_chunks", nc),
                RAD_INT("chunk_exp", c.rk_chunk_exp),
                RAD_INT("top_k", c.top_k),
                RAD_INT("K", rk_max_W_layer),
                RAD_INT("N", g.n_embd),
                RAD_INT("m", rk_m_dn),
                RAD_STR("codebook", "mad"),
                RAD_INT("h_rot", 1),
                RAD_INT("hc_n", with_hc ? hc_n : 0),
                RAD_INT("gated", (gfold && !c.shared_ungated) ? 1 : 0),
                RAD_RANGE("M", 1, c.rows),
                RAD_INT("chain", 0),
            };
            const rad_op op = rad_decl_op_optional(b, "moe_ktq_down_ragged_gather",
                                                   dp, (int)(sizeof dp / sizeof *dp),
                                                   w_rk_dn.data(), (int)w_rk_dn.size());
            if (!op || !rad_op_resolved(b, op)) return;
            std::vector<rad_buf> rd = { b_xih, w.sorted, w.eoff, w.ew };
            if (gfold && w.sout && w.sgate) { rd.push_back(w.sout); rd.push_back(w.sgate); }
            if (with_hc) { rd.push_back(hc_inj); rd.push_back(hc_h); }
            std::vector<rad_buf> wr;
            if (y_out) wr.push_back(y_out);
            if (with_hc) wr.push_back(hc_h);
            rad_op_reads(b, op, rd.data(), (int)rd.size());
            rad_op_writes(b, op, wr.data(), (int)wr.size());
            op_dn_gather = op;
            dng_hc_inj = with_hc ? hc_inj : 0;
            dng_hc_h = with_hc ? hc_h : 0;
            dng_hc_n = with_hc ? hc_n : 0;
            return;
        }
        if (!c.expert_ktqi || ktq_bank.cohorts.size() > 1) return;
        const rad_op op = ktq_bank.declare_down_gather(
            b, n_reg, c.top_k, c.rows, g.n_embd, c.n_ff_exp, with_hc ? hc_n : 0,
            gfold && !c.shared_ungated, b_xih, w.sorted, w.eoff, w.ew, y_out,
            gfold ? w.sout : (rad_buf)0, gfold ? w.sgate : (rad_buf)0,
            with_hc ? hc_inj : (rad_buf)0, with_hc ? hc_h : (rad_buf)0);
        if (op) {
            op_dn_gather = op;
            dng_hc_inj = with_hc ? hc_inj : 0;
            dng_hc_h = with_hc ? hc_h : 0;
            dng_hc_n = with_hc ? hc_n : 0;
        }
    }
    void issue_ktqi(RadCtx* c_, rad_op op_h, int op, int64_t rows, RadOperand in, RadOperand out) const;
    /* bf16, GGUF-block, KTQ and Ragged-KTQ experts all read the bf16 activation, whole on their rank. */
    bool act_bf16() const { return c.expert_bf16 || c.expert_ggml || c.expert_ktqi || c.expert_ragged; }
    bool calib_bf16() const { return act_bf16() || c.expert_mx != 0; }

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                 const Wire& wire, const Src& src, bool fold = false, bool add_out = true,
                 int ar_in = kArNone, bool ar_out_ = false);
    /* `side`: an independent chain's ops, issued behind this block's ordered launches (SideOps,
     * rad_arch.h), for a caller whose shared expert is its own (Config::n_ff_shared 0). The pass
     * asks for stage k where it issues its own shared arm's stage k (pass()): 0 behind the routed
     * gate_up (behind the router where `sh_first` would put it), 1 behind the routed quantiser,
     * 2 behind the routed down (in front of it on an `sh_dn_first` step). A step of more than one
     * pass asks nothing; the caller issues whatever is left once the block returns. */
    void step(RadCtx* c, const RadBatch* batch, const SideOps* side = nullptr) const;
    /* Opt-in: work the caller issues inside the block, behind the first pass's routed gate_up and
     * the shared arm's gate_up, so a recorded pass can overlap it with those GEMMs
     * (Ctx::haz_mark). It must touch nothing the block reads or writes. Without it (every other
     * caller) the block issues only its own work, in its usual order. */
    struct Beside {
        void (*fn)(RadCtx*, void*) = nullptr;
        void* arg = nullptr;
        rad_op     op_pf = 0;
        rad_weight pf_w  = 0;
        int64_t    pf_h  = 1;
    };
    /* Optional pre-AR weight prefetch (decl_prefetch, rad_arch.h) issued immediately before op_ar. */
    rad_op     op_pf = 0;
    rad_weight pf_w  = 0;
    void step(RadCtx* c, const RadBatch* batch, const Beside& beside,
              const SideOps* side = nullptr) const;
    void step(RadCtx* c, const RadBatch* batch, const Beside* beside,
              const SideOps* side, bool routed = false) const;
    /* The router, top-k and scatter of a pass: its first launches, which read the router's input
     * and write only the routing buffers (logits, ids, ew, sorted, eoff, ecnt, inv). A caller may
     * issue them ahead of a one-pass step (T <= Config::rows), e.g. on the second lane beside
     * other work, and then passes `routed` to step(). `vl_mask`: the batch's. */
    void route(RadCtx* c, int64_t r0, int64_t rows, const int32_t* vl_mask) const;
    /* The block over the first `T` rows of its buffers, for passes that need fewer rows than the
     * batch (the MTP head's history pass reads its output only at drafting rows). */
    void step_rows(RadCtx* c, int64_t T, const Beside* beside = nullptr,
                   const int32_t* vl_mask = nullptr, const int32_t* split_tok = nullptr,
                   const SideOps* side = nullptr, bool routed = false) const;
    /* One pass of at most `c.rows` tokens. `own_ar` false: the caller issues the pass's
     * all-reduce itself (issue_ar), as GdnQ::step describes. `side`: as step(). */
    void pass(RadCtx* c, int64_t T, int64_t r0, int64_t rows, bool own_ar = true,
              const Beside* beside = nullptr, const int32_t* vl_mask = nullptr,
              const int32_t* split_tok = nullptr, const SideOps* side = nullptr,
              bool routed = false) const;
    /* The heat engine's handoff, after a step's last pass (step() says what it reports). */
    void route_report(RadCtx* c) const;
    bool ar_folded(int64_t T, int64_t /*rows*/) const {
        /* A consumer that folds the all-reduce runs once for the whole step, deciding on T. */
        const bool taken = ar_out_take == kArOutWideNormKtq
                               ? (ar_out && ar_wide_norm_takes_ktq(g, T))
                               : ar_taken(g, T, ar_out, ar_out_take);
        if (!taken) return false;
        if (ar_out_min_rows > 0 && T < ar_out_min_rows) return false;
        if (ar_out_max_rows > 0 && T > ar_out_max_rows) return false;
        return true;
    }
    bool issues_ar(int64_t T, int64_t rows) const {
        return op_ar && !ar_folded(T, rows);
    }
    /* `beside` false: the collective runs on its own (a pass that owns it), so it takes the
     * size-chosen block count and not the overlap cap, which only pays beside other work. */
    void issue_ar(RadCtx* c, int64_t r0, int64_t rows, bool beside = true) const {
        RAD_ISSUE_N(c, beside && op_ar_ov ? op_ar_ov : op_ar, rows * g.n_embd,
                    brow_slice(w.h.x, r0, rows, g.n_embd), RAD_NONE);
    }
    /* Set before declare: the `overlap` issue_ar's collective is declared at, 0 for none. */
    int    ar_overlap = 0;
    rad_op op_ar_ov = 0;
    void shared_up(RadCtx* c, int64_t T, int64_t r0, int64_t rows, bool gate_done = false) const;
};

inline int MoeQKTQ::format_of(const RadEncoding& e) {
    if (ktqi_encoding_is(&e)) return 15;
    if (heph_encoding_is(&e)) return 16;
    if (linear_is_mxfp4(e)) return 8;
    if (ggml_type_of(e)) return 13;
    if (rad_enc_is(&e, "plain") && e.n_planes == 1 && e.plane[0].dtype == RAD_BF16) return 3;
    /* The computed trellis under one f32 scale a row, rotated (IQR-V4's feed-forward form). */
    if (rad_enc_is(&e, "trellis"))
        return std::strcmp(e.transform, "fwht128") == 0 && linear_w8h_mad(e) &&
               linear_w8h_rowf(e) ? 11 : RAD_E_DTYPE;
    if (!rad_enc_is(&e, "affine")) return RAD_E_DTYPE;
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    /* The codebook at E4M3 scales per 64 or 32 of K under one fixed f32 (w4nl64a8h, w4nl32a8h),
     * and its five- and six-bit forms per 64 (w5nl64a8h, w6nl64a8h). */
    if (e.n_planes == 4 && sc && sc->dtype == RAD_F8E4M3) {
        const RadEncPlane* s2 = rad_enc_plane(&e, "scale.1");
        const RadEncPlane* t  = rad_enc_plane(&e, "table");
        if (!(s2 && s2->dtype == RAD_F32 && s2->block[0] == 0 && s2->block[1] == 0 && t &&
              t->kind == RAD_PLANE_TABLE && t->dtype == RAD_F32 && t->extent[0] == 1 &&
              sc->block[0] == 1 && std::strcmp(e.transform, "fwht128") == 0))
            return RAD_E_DTYPE;
        if (t->extent[1] == 16 && e.plane[0].dtype == RAD_U4 &&
            (sc->block[1] == RAD_SCALE_GROUP / 2 || sc->block[1] == RAD_SCALE_GROUP / 4))
            return sc->block[1] == RAD_SCALE_GROUP / 2 ? 5 : 6;
        if (t->extent[1] == 32 && e.plane[0].dtype == RAD_U5 && sc->block[1] == RAD_SCALE_GROUP / 2)
            return 7;
        if (t->extent[1] == 64 && e.plane[0].dtype == RAD_U6 && sc->block[1] == RAD_SCALE_GROUP / 2)
            return 12;
        return RAD_E_DTYPE;
    }
    if (!sc) return RAD_E_DTYPE;
    if (e.n_planes == 2 && e.plane[0].dtype == RAD_F8E4M3 && sc->dtype == RAD_F32 &&
        !e.transform[0] && sc->block[0] == 128 && sc->block[1] == 128)
        return 9;
    if (sc->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (e.n_planes == 3) {
        const RadEncPlane* t = rad_enc_plane(&e, "table");
        if (t && t->kind == RAD_PLANE_TABLE && t->dtype == RAD_F32 && t->extent[0] == 1 &&
            t->extent[1] == 16 && e.plane[0].dtype == RAD_U4 && sc->block[0] == 1 &&
            sc->block[1] == RAD_SCALE_GROUP && std::strcmp(e.transform, "fwht128") == 0)
            return 4;
        return RAD_E_DTYPE;
    }
    if (e.n_planes != 2) return RAD_E_DTYPE;
    if (e.plane[0].dtype == RAD_F8E4M3 && !e.transform[0] && sc->block[0] == RAD_SCALE_GROUP &&
        sc->block[1] == RAD_SCALE_GROUP)
        return 0;
    if (e.plane[0].dtype == RAD_I4 && sc->block[0] == 1 && sc->block[1] == RAD_SCALE_GROUP) {
        if (!e.transform[0]) return 1;
        if (std::strcmp(e.transform, "fwht128") == 0) return 2;
    }
    if (e.plane[0].dtype == RAD_I8 && sc->block[0] == 1 && sc->block[1] == RAD_SCALE_GROUP &&
        std::strcmp(e.transform, "fwht128") == 0)
        return 10;
    return RAD_E_DTYPE;
}

inline MoeQKTQ::EFmt MoeQKTQ::efmt_of(int f, const RadEncoding& fe) {
    switch (f) {
    case 16: return { RAD_U32, "labels", RAD_U8, 1, "exps" };
    case 15: return { RAD_U32, "record", RAD_F16, 1, "suh" };
    case 12: return { RAD_U6, "codes,table", RAD_F8E4M3, 1, "scale,scale.1" };
    case 11: return { fe.plane[0].dtype, "codes,trellis,trellis.mad", RAD_F32, 1,
                      "scale,scale.col" };
    case 10: return { RAD_I8, "codes", RAD_BF16, RAD_SCALE_GROUP, "scale" };
    case 9:  return { RAD_F8E4M3, "codes", RAD_F32, RAD_SCALE_GROUP, "scale" };
    case 8:  return { RAD_FP4E2M1, "codes", RAD_E8M0, RAD_MX_GROUP, "scale" };
    case 7:  return { RAD_U5, "codes,table", RAD_F8E4M3, 1, "scale,scale.1" };
    case 5: case 6: return { RAD_U4, "codes,table", RAD_F8E4M3, 1, "scale,scale.1" };
    case 4:  return { RAD_U4, "codes,table", RAD_BF16, RAD_SCALE_GROUP, "scale" };
    case 1: case 2: return { RAD_I4, "codes", RAD_BF16, RAD_SCALE_GROUP, "scale" };
    default: return { RAD_F8E4M3, "codes", RAD_BF16, RAD_SCALE_GROUP, "scale" };
    }
}

inline int MoeQKTQ::rate_groups(RadBuilder* b, Names& nm, int l, int64_t n, std::vector<int>* group) {
    if (!b || !group || n <= 0) return RAD_E_INVAL;
    group->assign((size_t)n, 0);
    std::vector<Serve> ex_gu, ex_dn;
    for (int64_t e = 0; e < n; ++e) {
        Serve s[2]{};
        for (int i = 0; i < 2; ++i) {
            RadEncoding enc{};
            const bool known = weight_enc(b, nm.f("blk.%d.ffn_%s_exps.%lld.weight", l,
                                                  i ? "down" : "gate_up", (long long)e), &enc);
            const int f = known ? format_of(enc) : 0;
            s[i].f   = f < 0 ? 0 : f;
            s[i].ef  = efmt_of(f < 0 ? 0 : f, enc);
            s[i].enc = enc;
            if (s[i].f == 15) {
                int em = 0, ecb = 0, st = 0, r16 = 0;
                int64_t er = 0, ec = 0;
                if (ktqi_encoding_read_r16(&enc, &em, &ecb, &st, &er, &ec, &r16) == RAD_OK) {
                    s[i].ktq_m  = em;
                    s[i].ktq_cb = ecb;
                }
            }
        }
        (*group)[(size_t)e] = (int)cohort_of(ex_gu, ex_dn, s[0], s[1]);
    }
    return RAD_OK;
}

/* Fills `src` with whether the checkpoint stores a layer's experts stacked
 * (`<prefix>.gate_up_proj`, `<prefix>.down_proj`; recent releases) or one by one
 * (`<prefix>.<e>.{gate,up,down}_proj`; e.g. AutoRound exports), by probing a name mapped to the
 * per-expert form's first expert. Defaults to stacked: a container is read by declared name, the
 * same under both maps. `tag` keeps different callers' probe names apart. */
inline int moe_qktq_expert_sources(RadBuilder* b, Names& nm, const char* tag, const char* prefix,
                              MoeQKTQ::Src* src) {
    const char* gu = nm.ckpt("%s.gate_up_proj", prefix);
    const char* probe = nm.f("probe.%s.%s.0", tag, prefix);
    RadEncoding e{};
    RAD_ARCH_TRY(map_concat(b, probe, { nm.ckpt("%s.0.gate_proj.weight", prefix),
                                        nm.ckpt("%s.0.up_proj.weight", prefix) }));
    if (weight_enc(b, probe, &e)) {
        src->experts = nm.ckpt("%s", prefix);
        src->experts_gate_up = src->experts_down = nullptr;
    } else {
        src->experts = nullptr;
        src->experts_gate_up = gu;
        src->experts_down    = nm.ckpt("%s.down_proj", prefix);
    }
    return RAD_OK;
}

/* The gate_up and down name maps of one expert: a dim-0 slice of the stacked tensors, or the
 * checkpoint's per-expert gate and up joined along rows. `gate_up` false maps down alone. */
inline int moe_qktq_map_gate_up(RadBuilder* b, Names& nm, const MoeQKTQ::Src& src, const char* guw,
                           long long ge, bool ungated = false) {
    if (src.experts_gate_up) return map_slice(b, guw, src.experts_gate_up, (int)ge);
    if (src.experts_gate && src.experts_up)
        return map_slice_concat(b, guw, {src.experts_gate, src.experts_up}, (int)ge);
    /* Ungated experts (Nemotron-H) have no gate_proj: the first GEMM is up_proj alone. */
    if (ungated) return map_copy(b, guw, nm.ckpt("%s.%lld.%s.weight", src.experts, ge, src.expert_up));
    return map_concat(b, guw, {nm.ckpt("%s.%lld.%s.weight", src.experts, ge, src.expert_gate),
                                nm.ckpt("%s.%lld.%s.weight", src.experts, ge, src.expert_up)});
}

inline int moe_qktq_map_expert(RadBuilder* b, Names& nm, const MoeQKTQ::Src& src, const char* guw,
                          const char* dnw, long long ge, bool gate_up) {
    if (gate_up) RAD_ARCH_TRY(moe_qktq_map_gate_up(b, nm, src, guw, ge, src.cfg.ungated));
    if (src.experts_gate_up || src.experts_gate)
        return map_slice(b, dnw, src.experts_down, (int)ge);
    return map_copy(b, dnw, nm.ckpt("%s.%lld.%s.weight", src.experts, ge, src.expert_down));
}

inline int MoeQKTQ::probe(RadBuilder* b, Names& nm, int l, const Src& src, Config* cfg) {
    if (!cfg || (!src.experts && !src.experts_gate_up && !src.experts_gate)) return RAD_E_INVAL;
    const bool split_stack = src.experts_gate || src.experts_up;
    if ((src.experts_gate_up && split_stack) ||
        (split_stack && (!src.experts_gate || !src.experts_up || !src.experts_down ||
                         src.experts)) ||
        (src.experts_gate_up && (!src.experts_down || src.experts))) return RAD_E_INVAL;
    /* The caller names the expert in model numbering (the first this rank owns under expert
     * parallelism); declare() skips the ones mapped here.
     *
     * A bf16 expert does not settle the format: a quantised layer keeps up to kMoeQKTQMaxProtected
     * experts bf16, so the probe reads on to the first expert in another format, and only a longer
     * run of bf16 ones means the model is bf16. */
    const long long g0 = (long long)cfg->probed_expert;
    const long long all = cfg->n_expert_all > 0 ? (long long)cfg->n_expert_all
                                                : (long long)cfg->n_expert;
    const long long gn = all > g0 ? all : g0 + 1;
    cfg->probed_layer = l;
    int f = 0;
    for (long long ge = g0; ge < gn && ge <= g0 + kMoeQKTQMaxProtected; ++ge) {
        const char* guw = nm.f("blk.%d.%s.%lld.weight", l,
                               cfg->ungated ? "ffn_up_exps" : "ffn_gate_up_exps", ge);
        RAD_ARCH_TRY(moe_qktq_map_gate_up(b, nm, src, guw, ge, cfg->ungated));
        cfg->probed_count = ge - g0 + 1;
        RadEncoding e{};
        f = 0;
        const bool known = weight_enc(b, guw, &e);
        if (known && (f = format_of(e)) < 0) {
            char en[256];
            rad_enc_format(&e, en, sizeof en);
            fprintf(stderr, "radiance: '%s' is %s, and the routed experts are served as block fp8 "
                            "(fp8_e4m3*bf16[128x128]), four-bit (i4*bf16[1x128], optionally "
                            "/fwht128; or u4 codes into a 16-entry f32 table, /fwht128) or plain "
                            "bf16; or the codebook at E4M3 scales a 64 or 32 of K under a fixed "
                            "f32, or its 32-entry five-bit form at a 64, or OCP MXFP4 "
                            "(fp4_e2m1*e8m0[1x32]), or rotated int8 (i8*bf16[1x128]/fwht128), or "
                            "the rotated computed trellis under one f32 scale a row, or a GGUF's "
                            "llama.cpp blocks, or KTQ trellis records (ktqi). "
                            "Convert it with a recipe that "
                            "makes one of them.\n",
                    guw, en);
            return RAD_E_DTYPE;
        }
        if (known && (f == 0 || f == 9 || (f == 8 && !cfg->allow_mxfp4)))
            return linear_refuse_retired(guw, f == 8 ? "MXFP4" : "block fp8");
        if (f != 3) break;
    }
    cfg->expert_w4   = (f == 1 || f == 2 || f == 4 || f == 5 || f == 6 || f == 7 || f == 12) ? 1 : 0;
    cfg->expert_rot  = (f == 2 || f == 4 || f == 5 || f == 6 || f == 7 || f == 10 || f == 11 || f == 12) ? 1 : 0;
    cfg->expert_i8   = f == 10 ? 1 : 0;
    cfg->expert_iqr  = f == 11 ? 1 : 0;
    cfg->expert_nl   = (f == 4 || f == 5 || f == 6 || f == 7 || f == 12) ? 1 : 0;
    cfg->expert_g64  = (f == 5 || f == 7 || f == 12) ? 2 : f == 6 ? 4 : 0;
    cfg->expert_ktqi = f == 15 ? 1 : 0;
    cfg->expert_w5   = f == 7 ? 1 : 0;
    cfg->expert_w6   = f == 12 ? 1 : 0;
    cfg->expert_bf16 = f == 3 ? 1 : 0;
    cfg->expert_ggml = f == 13 ? 1 : 0;
    cfg->expert_mx   = f == 8 ? 1 : 0;
    cfg->expert_heph = f == 16 ? 1 : 0;
    cfg->expert_f32_scale = f == 9 ? 1 : 0;
    return RAD_OK;
}

inline int MoeQKTQ::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                           const Wire& wire, const Src& src, bool fold, bool add_out,
                           int ar_in, bool ar_out_) {
    g = geom; c = src.cfg; w = wire; layer = l;
    ar_out = ar_out_;
    /* Grouped sigmoid routers without custom score fuse via router_sigmoid_group_topk_scatter. */
    if (!w.h.cq() && !w.h.cs() && ar_out && ar_out_take == kArOutNorm) ar_out_take = kArOutExact;
    if (c.n_group > 1 && c.router_score) c.router_fuse = 0;
    const double sh_limit = c.shared_swiglu_limit < 0 ? c.swiglu_limit : c.shared_swiglu_limit;
    /* 0 means not expert-parallel: this rank owns every expert. */
    if (c.n_expert_all <= 0) c.n_expert_all = c.n_expert;
    if (c.n_expert <= 0 || c.top_k <= 0 || c.top_k > c.n_expert_all || c.n_ff_exp <= 0)
        return RAD_E_INVAL;
    /* The expert slice must lie inside the model, or tokens routed past it are silently dropped. */
    if (c.expert_base < 0 || c.expert_base + c.n_expert > c.n_expert_all) return RAD_E_INVAL;
    /* Cap pass slice rows under AMDGPU raw_buffer_load's 2 GiB num_records bound using actual I8
     * prefill row bytes (dot_run only runs at T <= KTQI_MOE_DOT_ROWS * n_expert). */
    const int64_t max_rsrc_rows = (g.n_embd > 0 && c.top_k > 0)
        ? std::max<int64_t>(2048, ((int64_t)0x70000000LL) /
                                  (c.top_k * 2 * ((g.n_embd + 12 * ((g.n_embd + 127) / 128) + 255) / 256 * 256)))
        : g.max_tok;
    if (c.rows <= 0) c.rows = std::min(g.max_tok, max_rsrc_rows);
    else if ((c.expert_ktqi || c.expert_ragged) && c.rows > max_rsrc_rows) c.rows = max_rsrc_rows;
    /* A rank whose slice of the shared arm is empty (see Config) declares no arm, and the
     * all-reduce carries the others' share. */
    const bool split_shared = src.shared_mlp_gate || src.shared_mlp_up || src.shared_mlp_down;
    if (split_shared && (!src.shared_mlp_gate || !src.shared_mlp_up || !src.shared_mlp_down ||
                         src.shared)) return RAD_E_INVAL;
    const bool shared = c.n_ff_shared > 0 && (src.shared || src.shared_mlp_gate);
    if (shared && c.shared_ungated && src.shared_gate) return RAD_E_INVAL;
    if (c.shared_one_external && (!shared || !c.shared_ungated || !w.sgate))
        return RAD_E_INVAL;
    if (c.shared_fp32_combine && (!shared || !w.moe || std::strcmp(g.dtype, "bf16"))) {
        fprintf(stderr, "radiance: layer %d requests an FP32 shared/routed combine without its "
                        "BF16 shared arm and routed output\n", l);
        return RAD_E_INVAL;
    }
    /* The first GEMM's rows per intermediate column (gate and up, or up alone) and the activation
     * between the GEMMs. */
    const int64_t gu = c.ungated ? 1 : 2;
    const char* const gact = c.ungated ? "relu2" : c.situ ? "situ" : "silu";
    const double act_limit = c.ungated ? c.relu2_limit : c.swiglu_limit;
    if (c.situ && (c.ungated || c.swiglu_limit > 0 || sh_limit > 0)) {
        fprintf(stderr, "radiance: SiTU experts are gated and unclamped\n");
        return RAD_E_INVAL;
    }
    if (c.ext_router && (c.sigmoid_router || !w.ids || !w.ew)) {
        fprintf(stderr, "radiance: a routed feed-forward routed by its caller reads Wire::ids and "
                        "Wire::ew and declares no router of its own\n");
        return RAD_E_INVAL;
    }
    if (c.ungated && (shared || src.experts_gate_up || src.experts_gate ||
                      c.swiglu_limit > 0 || c.swiglu_step)) {
        fprintf(stderr, "radiance: ungated experts are served one by one (`up_proj`), without a "
                        "SwiGLU clamp (relu2_limit is theirs) and without a shared arm in this block\n");
        return RAD_E_INVAL;
    }
    if (!std::isfinite(c.relu2_limit) || c.relu2_limit < 0 ||
        (c.relu2_limit > 0 && !c.ungated)) {
        fprintf(stderr, "radiance: layer %d: a relu^2 clamp is for ungated experts and finite\n", l);
        return RAD_E_INVAL;
    }
    if (c.router_k && (!c.sigmoid_router || !w.route)) {
        fprintf(stderr, "radiance: a router over another input than the experts' is the sigmoid "
                        "router reading Wire::route\n");
        return RAD_E_INVAL;
    }
    /* Whether `w.sgate` is excluded from buffer sharing; set with the shared arm and required by
     * the fused router's gate write (see there). */
    bool sgate_concurrent = false;

    /* `src.norm == nullptr`: the architecture prepares the input (rad_block_hc.h's `hc_read`), so
     * `wire.h` is already normed and quantised and no norm weight is declared. `ar_in` is then
     * refused, since the fused all-reduce lives inside the norm. See rad_block_attn_gated_ktq.h. */
    ext_in = (src.norm == nullptr);
    if (ext_in) {
        if (!w.h.x || (!g.w_bf16 && !act_bf16() && (!w.h.cq() || !w.h.cs())) || ar_in != kArNone)
            return RAD_E_INVAL;
    } else {
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l), src.norm));
        w_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_F32, {g.n_embd},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    }

    /* ---- The experts' name maps (one per logical weight, gate_up and down; scale views have
     * none; the probed experts' gate_up is already mapped), and from their encodings the experts
     * this layer protects. One table takes one encoding, but a quantised layer may keep a few
     * whole experts bf16: those whose output dwarfs the rest, where the same relative rounding
     * error is large in absolute terms (radiance:docs/MOE-W4.md). They are sorted last and served by their
     * own bf16 GEMM pair, so they must be known before the sort is declared. */
    const int64_t ne = c.n_expert;
    const char* const gu_stem = c.ungated ? "ffn_up_exps" : "ffn_gate_up_exps";
    /* The routed arm's activations (see `a8`), known before the layer's formats are resolved:
     * which forms may share a model depends on the codes they read. */
    a8 = w.eff.q8_fed && !act_bf16();
    prot.clear();
    prot_list = nullptr;
    cohorts.clear();
    label_ids.clear();
    w_router_bias = 0;
    ggml_ty[0] = ggml_ty[1] = nullptr;
    ggml_blk[0] = ggml_blk[1] = 0;
    n_reg = ne;
    w_rk_up.clear();
    w_rk_dn.clear();
    rk_max_W_layer = 0;
    rk_m_up = rk_m_dn = 0;
    if (!c.expert_ragged) {
    for (int64_t e = 0; e < ne; ++e) {
        const long long ge = gid(e);   /* the checkpoint's numbering */
        const bool probed = c.probed_layer == l && ge >= (long long)c.probed_expert &&
                            ge < (long long)(c.probed_expert + c.probed_count);
        RAD_ARCH_TRY(moe_qktq_map_expert(b, nm, src, nm.f("blk.%d.%s.%lld.weight", l, gu_stem, ge),
                                    nm.f("blk.%d.ffn_down_exps.%lld.weight", l, ge), ge, !probed));
    }
    std::vector<Serve> srv_gu((size_t)ne), srv_dn((size_t)ne);
    {
        const int want = c.expert_heph ? 16 : c.expert_ktqi ? 15 : c.expert_ggml ? 13 : c.expert_iqr ? 11 : c.expert_i8 ? 10 : c.expert_f32_scale ? 9 : c.expert_mx ? 8 : c.expert_bf16 ? 3 : c.expert_w6 ? 12 : c.expert_w5 ? 7 : c.expert_g64 == 4 ? 6
                       : c.expert_g64 ? 5 : c.expert_nl ? 4
                       : c.expert_w4 ? (c.expert_rot ? 2 : 1) : 0;
        auto fmt_of = [&](int64_t e, RadEncoding (&enc)[2], int (&fe)[2], const char* (&nmv)[2]) {
            const long long ge = gid(e);
            nmv[0] = nm.f("blk.%d.%s.%lld.weight", l, gu_stem, ge);
            nmv[1] = nm.f("blk.%d.ffn_down_exps.%lld.weight", l, ge);
            for (int i = 0; i < 2; ++i) {
                fe[i] = want;
                if (weight_enc(b, nmv[i], &enc[i])) fe[i] = format_of(enc[i]);
            }
        };
        /* The forms that read one input may differ by layer and projection: against E4M3 codes the
         * codebook forms at E4M3 scales (same rotated input, scale views, fixed second level,
         * accumulators; only the GEMM's dtype differs), and against the rotated int8 pair every
         * form with a row for it (four-bit, the codebook at a 64 or 32 of K, int8), whose views
         * efmt_of states per projection. The layer's first non-bf16 expert decides both
         * projections; every other must match. Outside its family a layer uses the probed
         * layer's form. */
        const bool a8f = a8;
        auto family = [a8f](int f) {
            return a8f ? (f == 2 || f == 5 || f == 6 || f == 10 || f == 11)
                       : (f == 5 || f == 6 || f == 7 || f == 12);
        };
        fmt[0] = fmt[1] = want;
        fenc[0] = fenc[1] = RadEncoding{};
        for (int64_t e = 0; e < ne; ++e) {
            RadEncoding enc[2]{};
            int fe[2];
            const char* nmv[2];
            fmt_of(e, enc, fe, nmv);
            if (fe[0] == 3 && fe[1] == 3) continue;
            for (int i = 0; i < 2; ++i) {
                /* A trellis gate_up reads rotated int8, but the down projection can use the
                 * W5NL or W6NL E4M3 kernel: its gated intermediate is quantised independently
                 * below. */
                const bool mixed_codebook_down = a8f && want == 11 && i == 1 &&
                                                     (fe[i] == 7 || fe[i] == 12);
                if (family(want) && (family(fe[i]) || mixed_codebook_down)) fmt[i] = fe[i];
                fenc[i] = enc[i];
            }
            break;
        }
        if (c.expert_ktqi) {
            const bool mod4 = c.ff_hi4[0] > 0;
            if (c.ff_hi[0] > 0 && !mod4) {
                fprintf(stderr, "radiance: layer %d's KTQ experts require even width shards, whole experts, "
                                "or four classes by mod 4 (Config::ff_lo4)\n", l);
                return RAD_E_UNSUPPORTED;
            }
            if (c.n_ff_exp % RAD_SCALE_GROUP || g.n_embd % RAD_SCALE_GROUP) {
                fprintf(stderr, "radiance: an expert is %lldx%lld per rank, which is not a whole number "
                                "of %dx%d scale blocks\n",
                        (long long)c.n_ff_exp, (long long)g.n_embd, RAD_SCALE_GROUP, RAD_SCALE_GROUP);
                return RAD_E_INVAL;
            }
            const bool ep_probe = c.n_expert != c.n_expert_all;
            if (!ep_probe && g.world > 1 && c.n_ff_exp > INT64_MAX / g.world) return RAD_E_INVAL;
            const int64_t F_full = c.n_ff_exp_full > 0 ? c.n_ff_exp_full : (ep_probe ? c.n_ff_exp : c.n_ff_exp * g.world);
            bool any_ktq = false;
            for (int64_t e = 0; e < ne; ++e) {
                RadEncoding enc[2]{};
                int fe[2];
                const char* names[2];
                fmt_of(e, enc, fe, names);
                if (fe[0] == 3 && fe[1] == 3) {
                    prot.push_back(e);
                    continue;
                }
                if (fe[0] == 3 || fe[1] == 3) {
                    const int i = fe[0] == 3 ? 0 : 1;
                    fprintf(stderr, "radiance: '%s' is plain bf16 while the expert's other projection is not; "
                                    "only a whole expert kept plain bf16 is served beside KTQ experts\n",
                            names[i]);
                    return RAD_E_DTYPE;
                }
                int em[2] = { 0, 0 };
                const char* ecb[2] = { nullptr, nullptr };
                std::string kname[2];
                RAD_ARCH_TRY(ktq_bank.read_expert_enc(
                    b, nm, l, e, g.n_embd, F_full, c.ungated != 0,
                    [this](int64_t idx) { return gid(idx); }, "ktq", em, ecb, kname));
                if (!ecb[0] || !ecb[1]) {
                    fprintf(stderr, "radiance: ktq: layer %d's experts: gate_up is %s and down %s; "
                                    "unknown codebook\n",
                            l, ecb[0] ? ecb[0] : "(none)", ecb[1] ? ecb[1] : "(none)");
                    return RAD_E_DTYPE;
                }
                int dm0 = 0, cbid0 = 0, dst0 = 0, dr160 = 0;
                int dm1 = 0, cbid1 = 0, dst1 = 0, dr161 = 0;
                int64_t dr = 0, dc = 0;
                (void)ktqi_encoding_read_r16(&enc[0], &dm0, &cbid0, &dst0, &dr, &dc, &dr160);
                (void)ktqi_encoding_read_r16(&enc[1], &dm1, &cbid1, &dst1, &dr, &dc, &dr161);
                srv_gu[(size_t)e] = { 15, efmt_of(15, enc[0]), em[0], cbid0, enc[0] };
                srv_dn[(size_t)e] = { 15, efmt_of(15, enc[1]), em[1], cbid1, enc[1] };
                any_ktq = true;
            }
            if (!any_ktq) {
                fprintf(stderr, "radiance: layer %d has no KTQ experts left after protected bf16 experts\n", l);
                return RAD_E_DTYPE;
            }
        } else {
            auto serves = [&](int i, int f) {
                if (a8f && want == 11 && i == 1 && (fmt[1] == 7 || fmt[1] == 12))
                    return f == 7 || f == 12;
                if (!family(fmt[i])) return f == fmt[i];
                if (f == fmt[i] || family(f)) return true;
                return a8f && want == 11 && i == 1 && (f == 7 || f == 12);
            };
            for (int64_t e = 0; e < ne; ++e) {
                RadEncoding enc[2]{};
                int fe[2];
                const char* names[2];
                fmt_of(e, enc, fe, names);
                int64_t eff_full = 0;
                if (fe[0] == 8 && fe[1] == 8) {
                    int64_t sh0[RAD_MAX_RANK]{}, sh1[RAD_MAX_RANK]{};
                    uint32_t rk0 = 0, rk1 = 0;
                    RadEncoding e0{}, e1{};
                    if (rad_weight_encoding(b, names[0], &e0, sh0, &rk0) == RAD_OK && rk0 == 2 &&
                        rad_weight_encoding(b, names[1], &e1, sh1, &rk1) == RAD_OK && rk1 == 2 &&
                        sh0[0] > 0 && (sh0[0] % gu) == 0) {
                        const int64_t cand = sh0[0] / gu;
                        if (sh1[1] == cand || sh1[1] * 2 == cand) {
                            const bool may_tp = c.cyclic6 || c.ff_hi[0] > 0 || c.ff_hi4[0] > 0 ||
                                                (g.world > 1 && c.n_expert == c.n_expert_all);
                            const int64_t full_def = c.n_ff_exp_full > 0 ? c.n_ff_exp_full
                                : (g.n_ff_all > 0 ? g.n_ff_all
                                                  : (may_tp ? c.n_ff_exp * g.world : c.n_ff_exp));
                            if (cand != full_def) eff_full = cand;
                        }
                    }
                }
                for (int i = 0; i < 2; ++i) {
                    Serve& s = (i ? srv_dn : srv_gu)[(size_t)e];
                    s.f = fe[i];
                    s.ff = eff_full;
                    s.enc = enc[i];
                    s.ef = efmt_of(fe[i] >= 0 ? fe[i] : want, enc[i]);
                    if (want == 16 && fe[i] == 16) {
                        const int64_t F_full = c.n_ff_exp_full > 0 ? c.n_ff_exp_full : c.n_ff_exp;
                        HephWeight hw{};
                        RAD_ARCH_TRY(rad::ktq::HephMoeBank::read(b, names[i], i ? g.n_embd : F_full,
                                                                 i ? F_full : g.n_embd, &hw));
                        s.ktq_m = hw.r4;
                        s.ktq_cb = hw.ring;
                    }
                }
                /* One GGUF type per projection across the layer's experts: the first expert's sets it,
                 * every other must match (a table of experts takes one type). */
                if (want == 13 && fe[0] == 13 && fe[1] == 13) {
                    for (int i = 0; i < 2; ++i) {
                        int64_t blk = 0;
                        const char* t = ggml_type_of(enc[i], &blk);
                        if (!ggml_ty[i]) {
                            ggml_ty[i] = t;
                            ggml_blk[i] = blk;
                        } else if (!t || std::strcmp(t, ggml_ty[i]) != 0) {
                            fprintf(stderr, "radiance: '%s' is GGUF %s and the layer's first expert %s; "
                                            "one table of experts takes one type\n", names[i],
                                    t ? t : "?", ggml_ty[i]);
                            return RAD_E_DTYPE;
                        }
                    }
                    continue;
                }
                /* A whole expert kept bf16 is served beside quantised ones, not beside llama.cpp's
                 * blocks: those are one table of whole experts already (KTQ experts are handled above). */
                if (want != 3 && want != 13 && want != 15 && fe[0] == 3 && fe[1] == 3) {
                    prot.push_back(e);
                    continue;
                }
                for (int i = 0; i < 2; ++i) {
                    if (serves(i, fe[i])) continue;
                    char en[256];
                    rad_enc_format(&enc[i], en, sizeof en);
                    fprintf(stderr, "radiance: '%s' is %s, and this layer's experts read %s: that form "
                                    "has no row against those activations. A layer's experts may differ "
                                    "in code width and in which of one family's forms they use, not in "
                                    "the arm they read; only a whole expert kept plain bf16 is served "
                                    "beside any of them.\n", names[i], en,
                            a8f ? "the rotated int8 pair" : "E4M3 codes");
                    return RAD_E_DTYPE;
                }
            }
        }
    }
    n_reg = ne - (int64_t)prot.size();
    std::vector<std::vector<int64_t>> groups;
    std::vector<Serve> ex_gu, ex_dn;
    for (int64_t e = 0; e < ne; ++e) {
        if (std::find(prot.begin(), prot.end(), e) != prot.end()) continue;
        const size_t grp = cohort_of(ex_gu, ex_dn, srv_gu[(size_t)e], srv_dn[(size_t)e]);
        if (grp == groups.size()) groups.emplace_back();
        groups[grp].push_back(e);
    }
    if (groups.size() > (size_t)kMoeQKTQMaxCohorts) {
        fprintf(stderr, "radiance: layer %d's %lld experts are served as %zu forms; one layer holds "
                        "%lld, and a GEMM pair a form is %zu launches a pass.\n",
                l, (long long)ne, groups.size(), (long long)kMoeQKTQMaxCohorts, groups.size() * 2);
        return RAD_E_DTYPE;
    }
    std::vector<int64_t> at((size_t)ne);
    for (int64_t e = 0; e < ne; ++e) at[(size_t)e] = e;
    const auto cohort_list = [&]() {
        std::string lst;
        for (size_t grp = 0; grp < groups.size(); ++grp) {
            if (ex_gu[grp].f == 15) {
                char r0[16], r1[16];
                ktqi_rate_str(ex_gu[grp].ktq_m, r0);
                ktqi_rate_str(ex_dn[grp].ktq_m, r1);
                lst += (grp ? " + " : "") + std::to_string(groups[grp].size()) + "x ktqi(k" +
                       r0 + "/k" + r1 + ")";
            } else {
                char en[256];
                rad_enc_format(&ex_gu[grp].enc, en, sizeof en);
                lst += (grp ? " + " : "") + std::to_string(groups[grp].size()) + "x " + en;
            }
        }
        return lst;
    };
    if (groups.size() > 1) {
        if (c.expert_ids) {
            if (!prot.empty()) {
                fprintf(stderr, "radiance: layer %d keeps experts plain bf16 among %zu rates under "
                                "an order its architecture owns; the protected experts would have to "
                                "be the last labels, and only the block's own relabel puts them "
                                "there\n", l, groups.size());
                return RAD_E_UNSUPPORTED;
            }
            if (c.calib) {
                fprintf(stderr, "radiance: calibrate the bf16 container: layer %d of this one keeps "
                                "its experts at %zu rates, and the tap names its files by expert "
                                "while the counts are numbered by the architecture's order\n",
                        l, groups.size());
                return RAD_E_INVAL;
            }
            for (const std::vector<int64_t>& grp : groups)
                if (grp.back() - grp.front() + 1 != (int64_t)grp.size()) {
                    std::string who;
                    for (size_t j = 0; j < grp.size() && j < 12; ++j)
                        who += (who.empty() ? "" : ",") + std::to_string(gid(grp[j]));
                    if (grp.size() > 12) who += ",...";
                    fprintf(stderr, "radiance: layer %d's experts are at %zu rates and the order its "
                                    "architecture gives them does not keep one rate in a single run "
                                    "of labels (the experts left apart: %s)\n", l, groups.size(),
                            who.c_str());
                    return RAD_E_UNSUPPORTED;
                }
            rad_note(b, "layer %d serves its experts as %zu grouped GEMMs a projection over the "
                        "order its architecture gives them: %s", l, groups.size(),
                        cohort_list().c_str());
        } else {
            if (c.n_expert != c.n_expert_all) {
                fprintf(stderr, "radiance: layer %d's experts are at %zu rates and this rank holds a "
                                "slice of the model's experts without an order to put each rate in one "
                                "run of labels: the architecture would have to relabel the layer "
                                "(Config::expert_ids)\n", l, groups.size());
                return RAD_E_UNSUPPORTED;
            }
            if (c.expert_bf16 || c.expert_ggml) {
                fprintf(stderr, "radiance: layer %d's experts are at %zu rates; %s experts are one table "
                                "a projection, in the checkpoint's order and at one type.\n", l,
                        groups.size(), c.expert_ggml ? "GGUF-block" : "plain bf16");
                return RAD_E_UNSUPPORTED;
            }
            /* The plain sigmoid router's rows and bias take the order below; HEPH layers alone ask. */
            const bool own_sigmoid = c.expert_heph && c.sigmoid_router && c.n_group <= 1 &&
                                     !src.router_bias_vl && ne == c.n_expert_all;
            if ((c.ext_router || c.sigmoid_router) && !own_sigmoid) {
                fprintf(stderr, "radiance: layer %d's experts are at %zu rates, which needs its router "
                                "read in that order; this layer's router is declared by the "
                                "architecture (%s), which would have to reorder it.\n",
                        l, groups.size(), c.sigmoid_router ? "the sigmoid router" : "an external one");
                return RAD_E_UNSUPPORTED;
            }
            if (c.calib) {
                fprintf(stderr, "radiance: calibrate the bf16 container: layer %d of this one keeps its "
                                "experts at %zu rates, and the tap names its files by expert while the "
                                "counts would be numbered by rate\n", l, groups.size());
                return RAD_E_INVAL;
            }
            const std::vector<Serve> was_gu(srv_gu), was_dn(srv_dn);
            int64_t t = 0;
            for (const std::vector<int64_t>& grp : groups)
                for (const int64_t e : grp) at[(size_t)(t++)] = e;
            const int64_t prot_base = t;
            for (const int64_t e : prot) at[(size_t)(t++)] = e;
            prot.clear();
            for (int64_t p = prot_base; p < ne; ++p) prot.push_back(p);
            label_ids.resize((size_t)ne);
            for (int64_t p = 0; p < ne; ++p) label_ids[(size_t)p] = (int32_t)gid(at[(size_t)p]);
            c.expert_ids = label_ids.data();
            for (int64_t p = 0; p < ne; ++p) {
                srv_gu[(size_t)p] = was_gu[(size_t)at[(size_t)p]];
                srv_dn[(size_t)p] = was_dn[(size_t)at[(size_t)p]];
            }
            rad_note(b, "layer %d serves its experts as %zu grouped GEMMs a projection and reads its "
                        "router in that order: %s", l, groups.size(), cohort_list().c_str());
        }
    }
    cohorts.clear();
    for (int64_t base = 0, p = 0; p < (int64_t)groups.size(); ++p) {
        Cohort co;
        co.base = base;
        co.len  = (int64_t)groups[(size_t)p].size();
        co.s[0] = ex_gu[(size_t)p];
        co.s[1] = ex_dn[(size_t)p];
        base += co.len;
        cohorts.push_back(co);
    }
    if (!prot.empty()) {
        if ((int64_t)prot.size() > kMoeQKTQMaxProtected) {
            fprintf(stderr, "radiance: layer %d keeps %zu experts plain bf16 on this rank; the sort "
                            "places at most %lld last\n", l, prot.size(), (long long)kMoeQKTQMaxProtected);
            return RAD_E_INVAL;
        }
        /* The quantised GEMM takes two equal tables by parity; with four classes
         * (Config::ff_lo4), four tables with the first n_reg % 4 one longer, so any count works.
         * A rank owning whole experts takes four whole-width classes when its count is odd (see
         * `ncls` below). */
        const bool whole = c.n_expert != c.n_expert_all && !(c.ff_hi[0] > 0) &&
                           !c.expert_ktqi && !c.expert_heph && !c.expert_mx;
        if (!(c.ff_hi4[0] > 0) && !whole && n_reg % 2) {
            fprintf(stderr, "radiance: layer %d keeps %zu experts plain bf16 on this rank, which "
                            "leaves %lld quantised; they come in pairs on a rank so the rest split "
                            "into two equal tables by parity\n", l, prot.size(), (long long)n_reg);
            return RAD_E_INVAL;
        }
        /* The tap's per-expert files are named by expert, but this sort numbers by place. */
        if (c.calib) {
            fprintf(stderr, "radiance: calibrate the bf16 container: layer %d of this one keeps "
                            "experts plain bf16 and sorts them out of order\n", l);
            return RAD_E_INVAL;
        }
        std::string lst;
        for (int64_t e : prot) lst += (lst.empty() ? "" : ",") + std::to_string(e);
        prot_list = nm.ckpt("%s", lst.c_str());
    }
    } /* !c.expert_ragged */

    /* The router is replicated (see Config::n_expert_all): every rank computes the same routing
     * from the full residual stream, so `sorted_tok` and `expert_offset` agree across ranks
     * without a collective. The sigmoid router (GlmRouter) declares its own projection. */
    if (!c.sigmoid_router && !c.ext_router) {
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_gate_inp.weight", l), src.router));
    w_router = decl_w(b, nm.f("blk.%d.ffn_gate_inp.weight", l), RAD_BF16,
                      {c.n_expert_all, g.n_embd},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    if (src.router_linear_bias) {
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_gate_inp.bias", l), src.router_linear_bias));
        w_router_bias = decl_w(b, nm.f("blk.%d.ffn_gate_inp.bias", l), RAD_BF16,
                               {c.n_expert_all},
                               RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        if (!w_router_bias) return RAD_E_INVAL;
    }
    if (w_router && !label_ids.empty()) {
        if ((int64_t)label_ids.size() != c.n_expert_all) return RAD_E_INVAL;
        for (const int32_t id : label_ids)
            if (id < 0 || id >= (int32_t)c.n_expert_all) return RAD_E_INVAL;
        RAD_ARCH_TRY(rad_weight_row_order(b, w_router, label_ids.data(), c.n_expert_all));
        if (w_router_bias)
            RAD_ARCH_TRY(rad_weight_row_order(b, w_router_bias, label_ids.data(),
                                              c.n_expert_all));
    }
    }

    if (!ext_in)
        RAD_ARCH_TRY(nq_h.declare(b, g, w_norm, fold ? w.h.x : w.x, w.h, g.n_embd,
                                  fold ? w.x : 0, 0, ar_in));

    if (c.sigmoid_router) {
        GlmRouter::Config rc;
        rc.experts = c.n_expert_all;
        rc.top_k = c.top_k;
        rc.rows = c.rows;
        rc.norm = c.norm_topk;
        rc.route_scale = c.route_scale;
        rc.score = c.router_score;
        rc.groups = c.n_group;
        rc.topk_groups = c.topk_group;
        rc.vl = src.router_bias_vl != nullptr ? 1 : 0;
        const GlmRouter::Wire wire{ c.router_k ? w.route : w.h.x, w.logits, w.ids, w.ew };
        const GlmRouter::Src rs{ src.router, src.router_bias, src.router_bias_vl };
        Geom rg = g;
        if (c.router_k) rg.n_embd = c.router_k;
        /* GlmRouter::declare scopes `name` via `nm` itself: prefer clean unscoped stem on new
         * containers while remaining compatible with legacy double-scoped `mtp.mtp.*` containers
         * (upstream #1589). */
        char grn[64];
        std::snprintf(grn, sizeof grn, "blk.%d.glm_router", l);
        const char* gr_stem = grn;
        {
            RadEncoding ge{};
            if (!weight_enc(b, nm.f("%s.weight", grn), &ge)) {
                const char* legacy = nm.f("%s", grn);
                if (std::strcmp(legacy, grn) != 0 && weight_enc(b, nm.f("%s.weight", legacy), &ge))
                    gr_stem = legacy;
            }
        }
        RAD_ARCH_TRY(glm_router.declare(b, nm, rg, l, gr_stem, rc, wire, rs));
        if (c.no_router_row_split) glm_router.split.min_rows = 0;
        w_router = glm_router.projection;
        if (c.expert_heph && !label_ids.empty()) {
            RAD_ARCH_TRY(rad_weight_row_order(b, w_router, label_ids.data(), c.n_expert_all));
            if (glm_router.correction)
                RAD_ARCH_TRY(rad_weight_row_order(b, glm_router.correction, label_ids.data(),
                                                  c.n_expert_all));
        }
        op_router = glm_router.op_project;
        op_topk = glm_router.op_select;
        if (c.router_bias_logit) {
            if (rad_op_declared(b, "nemo_router_sigmoid_topk")) {
                const rad_op hs = rw(b, RAD_OP(b, "nemo_router_sigmoid_topk",
                                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows),
                                                          RAD_INT("n_expert", c.n_expert_all),
                                                          RAD_INT("top_k", c.top_k),
                                                          RAD_INT("norm", c.norm_topk),
                                                          RAD_INT("bias_logit", 1),
                                                          RAD_F64("route_scale", c.route_scale),
                                                          RAD_STR("dtype", "f32")),
                                               RAD_WEIGHTS(glm_router.correction)),
                                     { w.logits }, { w.ids, w.ew });
                if (!hs) return RAD_E_INVAL;
                glm_router.op_select = hs;
                op_topk = hs;
            } else if (rad_op_declared(b, "router_sigmoid_topk")) {
                const rad_op hs = rw(b, RAD_OP(b, "router_sigmoid_topk",
                                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows),
                                                          RAD_INT("n_expert", c.n_expert_all),
                                                          RAD_INT("top_k", c.top_k),
                                                          RAD_INT("norm", c.norm_topk),
                                                          RAD_F64("route_scale", c.route_scale),
                                                          RAD_STR("dtype", "f32"),
                                                          RAD_INT("logit_bias", 1)),
                                               RAD_WEIGHTS(glm_router.correction)),
                                     { w.logits }, { w.ids, w.ew });
                if (!hs) return RAD_E_INVAL;
                glm_router.op_select = hs;
                op_topk = hs;
            } else {
                fprintf(stderr, "radiance: layer %d: router_bias_space=logit requires "
                                "nemo_router_sigmoid_topk or stock router_sigmoid_topk(logit_bias)\n", l);
                return RAD_E_UNSUPPORTED;
            }
        }
    } else if (!c.ext_router && c.f32_router) {
        if (w_router_bias) {
            fprintf(stderr, "radiance: layer %d: f32_router is unsupported with a router bias\n", l);
            return RAD_E_UNSUPPORTED;
        }
        if (!rad_op_declared(b, "router_topk_f32")) {
            fprintf(stderr, "radiance: layer %d: f32_router requires kernel op 'router_topk_f32' "
                            "(load libr4d_qwen4moe in server.kernels)\n", l);
            return RAD_E_UNSUPPORTED;
        }
        op_router = rw(b, RAD_OP(b, "gemm_nt_f32",
                                 RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", c.n_expert_all),
                                            RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype),
                                            RAD_STR("w_dtype", g.dtype)),
                                 RAD_WEIGHTS(w_router)),
                       {w.h.x}, {w.logits});
        op_topk = rw(b, RAD_OP(b, "router_topk_f32",
                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows),
                                          RAD_INT("n_expert", c.n_expert_all),
                                          RAD_INT("top_k", c.top_k), RAD_INT("norm", c.norm_topk),
                                          RAD_STR("dtype", "f32")),
                               RAD_NOWEIGHTS),
                     {w.logits}, {w.ids, w.ew});
        if (!op_router || !op_topk) return RAD_E_INVAL;
    } else if (!c.ext_router) {
    op_router = w_router_bias
        ? rw(b, RAD_OP(b, "gemm_nt_bias",
                       RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", c.n_expert_all),
                                  RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                       RAD_WEIGHTS(w_router, w_router_bias)),
             {w.h.x}, {w.logits})
        : rw(b, RAD_OP(b, "gemm_nt",
                       RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", c.n_expert_all),
                                  RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                       RAD_WEIGHTS(w_router)),
             {w.h.x}, {w.logits});
    op_topk = rw(b, RAD_OP(b, "router_topk",
                    RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n_expert", c.n_expert_all),
                               RAD_INT("top_k", c.top_k), RAD_INT("norm", c.norm_topk),
                               RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
                {w.logits}, {w.ids, w.ew});
    }
    /* Protected experts are sorted last (`protect`); layers without them declare no protect
     * list, so it is the last parameter and cut off. */
    const int n_prot = prot_list ? 1 : 0;
    {
        const RadParam ps[] = { RAD_RANGE("M", 1, c.rows), RAD_INT("n_expert", c.n_expert),
                                RAD_INT("top_k", c.top_k), RAD_INT("expert_base", c.expert_base),
                                RAD_STR("protect", prot_list) };
        /* With `w.inv` the sort also writes the gather's slot table. It writes everything
         * moe_scatter does, so a moe_gather_inv that does not resolve leaves moe_gather to serve. */
        if (w.inv && rad_op_declared(b, "moe_scatter_inv") && rad_op_declared(b, "moe_gather_inv"))
            op_scatter = rw(b, rad_decl_op(b, "moe_scatter_inv", ps, 4 + n_prot, RAD_NOWEIGHTS),
                            {w.ids}, {w.sorted, w.eoff, w.ecnt, w.inv});
        scatter_inv = op_scatter != 0;
        if (!op_scatter)
            op_scatter = rw(b, rad_decl_op(b, "moe_scatter", ps, 4 + n_prot, RAD_NOWEIGHTS),
                            {w.ids}, {w.sorted, w.eoff, w.ecnt});
    }

    /* topk and scatter in one launch. At decode each is a single 256-thread workgroup ranking
     * about a kilobyte, so each is a dispatch with almost no work, and the sort reads only what
     * the selection writes.
     *
     * Bounded by the sort's single-workgroup form: `moe_scatter` is one launch at
     * M*top_k <= 1024 and three above (for a stable sort without atomics), and only the first is
     * fusible. That covers decode (eight sequences at depth 3 and top_k 10 is 320); prefill
     * chunks exceed it. The pair is declared either way, so the graph and buffer plan do not
     * depend on it. The sigmoid router selects in its own op and takes no fused pair. */
    topk_scatter_rows = (int64_t)c.rows * c.top_k <= kMoeQKTQSortRows ? c.rows
                                                                   : kMoeQKTQSortRows / c.top_k;
    if (c.sigmoid_router || c.ext_router || scatter_inv) topk_scatter_rows = 0;
    /* Asked for only where a loaded library declares it: a CPU-only engine would refuse the
     * declare, and the two separate ops serve without it. */
    const char* const rts_op = c.f32_router ? "router_topk_scatter_f32" : "router_topk_scatter";
    const char* const rts_dt = c.f32_router ? "f32" : g.dtype;
    if (topk_scatter_rows > 0 && rad_op_declared(b, rts_op)) {
        const RadParam ps[] = { RAD_RANGE("M", 1, topk_scatter_rows),
                                RAD_INT("n_expert", c.n_expert_all), RAD_INT("n_local", c.n_expert),
                                RAD_INT("top_k", c.top_k), RAD_INT("norm", c.norm_topk),
                                RAD_STR("dtype", rts_dt), RAD_INT("expert_base", c.expert_base),
                                RAD_STR("protect", prot_list) };
        op_topk_scatter = rw(b, rad_decl_op(b, rts_op, ps, 7 + n_prot,
                                            RAD_NOWEIGHTS),
                             {w.logits}, {w.ids, w.ew, w.sorted, w.eoff, w.ecnt});
    }

    /* Exactly one of a per-expert prefix, fused stacked gate_up, or separate stacked gate/up. */
    if (!c.expert_ragged) {
    const bool split_stack = src.experts_gate || src.experts_up;
    const bool stacked = src.experts_gate_up || split_stack;
    if ((src.experts_gate_up && split_stack) ||
        (split_stack && (!src.experts_gate || !src.experts_up)) ||
        stacked != (src.experts_down != nullptr) || (stacked == (src.experts != nullptr))) {
        fprintf(stderr, "radiance: a routed feed-forward needs a per-expert prefix or complete "
                        "stacked expert tensors; prefix %s, gate_up %s, gate %s, up %s, down %s\n",
                src.experts ? "yes" : "no", src.experts_gate_up ? "yes" : "no",
                src.experts_gate ? "yes" : "no", src.experts_up ? "yes" : "no",
                src.experts_down ? "yes" : "no");
        return RAD_E_INVAL;
    }

    }
    /* The quantised experts by place in the sort (protected ones excluded). Each is declared in
     * its place's slot, so routing counts written in place order credit the right unit. */
    std::vector<int64_t> reg;
    reg.reserve((size_t)n_reg);
    for (int64_t e = 0; e < ne; ++e)
        if (std::find(prot.begin(), prot.end(), e) == prot.end()) reg.push_back(e);
    w_gu.resize((size_t)ne); w_gus.resize((size_t)ne);
    w_dn.resize((size_t)ne); w_dns.resize((size_t)ne);
    /* Each class's width on this rank: the Config's slice when split unevenly, else `n_ff_exp`.
     * The buffers between the GEMMs take the widest. Four classes when Config::ff_lo4 is set, else
     * the parity classes. */
    const bool split = c.cyclic6 || c.ff_hi[0] > 0 || c.ff_hi4[0] > 0;
    ncls = c.cyclic6 ? 1 : c.ff_hi4[0] > 0 ? 4 : 2;
    const int skip_mod6 = c.cyclic6 ? (g.rank - l % 6 + 7) % 6 : -1;
    auto local_expert = [&](int64_t s) { return !c.cyclic6 || s % 6 != skip_mod6; };
    if (c.cyclic6 && (!a8 || c.expert_bf16 || c.expert_mx || c.expert_ktqi ||
                      c.expert_heph || c.expert_ggml || c.expert_ragged)) {
        fprintf(stderr, "radiance: cyclic TP6 requires rotated int8-activation experts\n");
        return RAD_E_UNSUPPORTED;
    }
    /* A rank owning whole experts (more ranks than an expert has blocks) holds an odd count of
     * one rate when the layer keeps an unpaired expert of its range plain bf16. Parity tables
     * would then differ by one, so that layer takes four classes, each the whole width
     * (`moe_gemm_q_mod4` with no slicing): four tables, the first n % 4 one longer. */
    if (!split && !c.expert_mx && !c.expert_heph && !act_bf16() && c.n_expert != c.n_expert_all)
        for (const Cohort& co : cohorts)
            if (co.len % 2) ncls = 4;
    if (c.expert_mx && ncls == 4) {
        fprintf(stderr, "radiance: MXFP4 experts use two parity tables; use equal TP width slices\n");
        return RAD_E_UNSUPPORTED;
    }
    const bool whole_bf16 = c.expert_bf16 || c.expert_ggml || c.expert_ragged;
    if (ncls == 4 && n_reg < 4) {
        fprintf(stderr, "radiance: layer %d serves %lld quantised experts on this rank; four "
                        "classes need at least one each\n", l, (long long)n_reg);
        return RAD_E_INVAL;
    }
    for (const Cohort& co : cohorts) {
        if (!whole_bf16 && !c.expert_heph && ncls == 2 && (co.len % 2)) {
            std::string who;
            for (int64_t j = 0; j < co.len && j < 12; ++j)
                who += (who.empty() ? "" : ",") + std::to_string(gid(reg[(size_t)(co.base + j)]));
            if (co.len > 12) who += ",...";
            fprintf(stderr, "radiance: layer %d serves %lld experts of one rate on this rank "
                            "(%s); the grouped GEMM takes them as two equal tables by parity, so the "
                            "count must be even (or run it with four classes, ff_lo4)\n",
                    l, (long long)co.len, who.c_str());
            return RAD_E_INVAL;
        }
        if (ncls == 4 && co.len < 4) {
            fprintf(stderr, "radiance: layer %d serves %lld experts of one rate on this rank; four "
                            "classes need at least one each\n", l, (long long)co.len);
            return RAD_E_INVAL;
        }
    }
    int64_t qlo[4] = { 0, 0, 0, 0 }, qhi[4] = { 0, 0, 0, 0 };
    int64_t wq[4] = { c.n_ff_exp, c.n_ff_exp, c.n_ff_exp, c.n_ff_exp };
    if (split && !c.cyclic6)
        for (int q = 0; q < ncls; ++q) {
            qlo[q] = ncls == 4 ? c.ff_lo4[q] : c.ff_lo[q];
            qhi[q] = ncls == 4 ? c.ff_hi4[q] : c.ff_hi[q];
            wq[q]  = qhi[q] - qlo[q];
        }
    if (split && !c.cyclic6) {
        int64_t widest = 0;
        bool    bad = false;
        for (int q = 0; q < ncls; ++q) {
            bad = bad || wq[q] <= 0;
            widest = wq[q] > widest ? wq[q] : widest;
        }
        if (bad || c.n_ff_exp != widest) {
            fprintf(stderr, "radiance: the routed experts' %d class slices, the first [%lld, %lld) "
                            "and [%lld, %lld), do not describe a width of %lld\n", ncls,
                    (long long)qlo[0], (long long)qhi[0], (long long)qlo[1], (long long)qhi[1],
                    (long long)c.n_ff_exp);
            return RAD_E_INVAL;
        }
    }
    const bool width_tp = split || (g.world > 1 && c.n_expert == c.n_expert_all);
    for (Cohort& co : cohorts) {
        if (co.s[0].ff > 0) {
            if (width_tp && (co.s[0].ff % g.world)) return RAD_E_SHAPE;
            const int64_t wl = width_tp ? co.s[0].ff / g.world : co.s[0].ff;
            if (wl <= 0 || wl > c.n_ff_exp || (wl % RAD_SCALE_GROUP)) {
                fprintf(stderr, "radiance: layer %d cohort width %lld (local %lld) invalid "
                                "(max %lld, must divide by %d)\n",
                        l, (long long)co.s[0].ff, (long long)wl, (long long)c.n_ff_exp,
                        RAD_SCALE_GROUP);
                return RAD_E_SHAPE;
            }
            co.w_local = wl;
        }
    }
    if (!whole_bf16)
        for (int q = 0; q < ncls; ++q)
            if (wq[q] % RAD_SCALE_GROUP || g.n_embd % RAD_SCALE_GROUP ||
                (split && qlo[q] % RAD_SCALE_GROUP)) {
                fprintf(stderr, "radiance: an expert is %lldx%lld per rank, which is not a whole number "
                                "of %dx%d scale blocks\n",
                        (long long)wq[q], (long long)g.n_embd, RAD_SCALE_GROUP, RAD_SCALE_GROUP);
                return RAD_E_INVAL;
            }
    /* Under expert parallelism each owned expert is whole, so its weights are not sharded;
     * RAD_SHARD_ROW would make the loader slice it again (and refuse). */
    const bool ep = c.n_expert != c.n_expert_all;
    if (ep && split) {
        fprintf(stderr, "radiance: a rank either owns whole experts or a slice of every one; this "
                        "configuration asks for both\n");
        return RAD_E_INVAL;
    }
    /* A packed 4-bit row (K/2 bytes, eight codes per dword) shards along K only on 128-groups,
     * which the check above requires; row shards are whole rows. The 128-wide rotation lies within
     * a group, so neither cuts it.
     *
     * Rotation exists only for the 4-bit plane (the fp8 layout hook has no rotated form), and the
     * codebook only with rotation; other combinations are refused. */
    if ((c.expert_rot && !c.expert_w4 && !c.expert_i8 && !c.expert_iqr) ||
        (c.expert_nl && !c.expert_rot) || ((c.expert_i8 || c.expert_iqr) && !c.expert_rot)) {
        fprintf(stderr, "radiance: rotated experts (expert_rot) require the 4-bit or the int8 "
                        "expert format, and a codebook (expert_nl) or int8 experts the rotated "
                        "one; there is no rotated E4M3 expert plane, no unrotated codebook and no "
                        "unrotated int8 expert\n");
        return RAD_E_INVAL;
    }
    /* ---- The routed arm's activations (see `a8`). */
    bool down_codebook_fp8 = false;
    for (size_t ci = 0; ci < cohorts.size(); ++ci) {
        const int f0 = cohorts[ci].s[0].f, f1 = cohorts[ci].s[1].f;
        const bool dcf = a8 && f0 == 11 && (f1 == 7 || f1 == 12);
        if (ci && dcf != down_codebook_fp8) {
            fprintf(stderr, "radiance: layer %d's experts read the gated product two ways, an int8 "
                            "pair and the rotated E4M3 codes: one quantiser writes it between the "
                            "GEMMs, so that choice is the layer's, not a rate's.\n", l);
            return RAD_E_UNSUPPORTED;
        }
        if (!ci) down_codebook_fp8 = dcf;
        const bool want8 = f0 == 10 || f0 == 11 || f1 == 10 || f1 == 11;
        if ((c.expert_i8 || c.expert_iqr || want8) && !a8) {
            fprintf(stderr, "radiance: layer %d's experts read int8 activations (int8, or an IQR "
                            "weight); the architecture declared the routed arm's codes E4M3\n", l);
            return RAD_E_UNSUPPORTED;
        }
    }
    if (c.cyclic6 && (cohorts.size() != 1 || n_reg < 2)) {
        fprintf(stderr, "radiance: cyclic TP6 needs one quantised expert cohort per layer\n");
        return RAD_E_UNSUPPORTED;
    }
    if (c.cyclic6 && down_codebook_fp8) {
        fprintf(stderr, "radiance: layer %d: cyclic TP6 experts have no W5NL/W6NL E4M3 down "
                        "kernel; use int8-activation down experts\n", l);
        return RAD_E_UNSUPPORTED;
    }
    if (a8) {
        const bool pair = w.eff.q8 && w.eff.s8 && w.eff.q8_rot && w.eff.g8 == RAD_SCALE_GROUP;
        const bool clamp_codebook = down_codebook_fp8 && c.swiglu_limit > 0;
        for (const Cohort& co : cohorts) {
            const int f0 = co.s[0].f, f1 = co.s[1].f;
            const bool down_supported = down_codebook_fp8
                ? (w.eff.q && w.eff.s && f1 >= 0 && f1 < 16 && kServed[f1])
                : (f1 >= 0 && f1 < 16 && kServed8[f1] != nullptr);
            if (!pair || !c.expert_rot || !(f0 >= 0 && f0 < 16 && kServed8[f0]) ||
                !down_supported || c.calib || clamp_codebook) {
                fprintf(stderr, "radiance: layer %d: int8 activations meet rotated experts (int8, "
                                "four-bit, or the codebook at E4M3 scales a 64 or 32 of K) through "
                                "rotated codes at one scale a 128 of K, outside calibration; these "
                                "are %s / %s%s%s\n", l,
                        (f0 >= 0 && f0 < 16 && (kServed[f0] || kServed8[f0]))
                            ? (kServed[f0] ? kServed[f0] : kServed8[f0]) : "?",
                        (f1 >= 0 && f1 < 16 && (kServed[f1] || kServed8[f1]))
                            ? (kServed[f1] ? kServed[f1] : kServed8[f1]) : "?",
                        pair ? "" : ", and the gated product's int8 pair is not that",
                        clamp_codebook ? ", and a W5NL or W6NL down projection is served unclamped only"
                                       : "");
                return RAD_E_UNSUPPORTED;
            }
        }
    }
    const int  sh_row = ep ? RAD_SHARD_NONE : RAD_SHARD_ROW;
    const int  sh_col = ep ? RAD_SHARD_NONE : RAD_SHARD_COL;
    const int  n_parts = (ep || c.ungated) ? 0 : (int)gu;
    /* The scale grid: one per 128x128 tile for E4M3, one per row per 128 of K for 4-bit (per 32
     * for MXFP4). `sdiv` is how many weight rows or columns one scale covers along the split
     * dimension. */
    const bool rowscale = c.expert_w4 || c.expert_mx || c.expert_i8 || c.expert_iqr;
    const int64_t sdiv = rowscale ? 1 : RAD_SCALE_GROUP;
    /* The dtype string per projection selects the grouped GEMM; its layout hook then accepts the
     * experts' encoding or the kernel is not a candidate. */
    gu_trellis = !cohorts.empty();
    for (const Cohort& co : cohorts)
        if (co.s[0].f != 11 && co.s[0].f != 15) gu_trellis = false;
    auto edtype_of = [&](const Cohort& co, int i) -> const char* {
        const int f = co.s[i].f;
        if (f < 0 || f >= 16) return nullptr;
        return (i == 0 ? a8 : (a8 && !down_codebook_fp8)) ? kServed8[f] : kServed[f];
    };
    /* This class's slice of each expert: gate and up rows [lo, hi), down columns [lo, hi), scale
     * planes the same in their own units. */
    auto span = [&](rad_weight h, int q, int64_t unit, int64_t s, int64_t co_w = 0) -> int {
        if (!h) return RAD_OK;
        if (co_w > 0) {
            if (!split && (ep || g.world <= 1)) return RAD_OK;
            const int64_t lo = g.rank * co_w;
            return rad_weight_shard_span(b, h, lo / unit, (lo + co_w) / unit);
        }
        if (!split) return RAD_OK;
        if (c.cyclic6) {
            const int64_t block = (g.rank - (s + l) % 6 + 6) % 6;
            if (block >= 5) return RAD_E_INVAL;
            return rad_weight_shard_span(b, h, block * RAD_SCALE_GROUP / unit,
                                         (block + 1) * RAD_SCALE_GROUP / unit);
        }
        return rad_weight_shard_span(b, h, qlo[q] / unit, qhi[q] / unit);
    };
    const bool rot = c.expert_rot != 0;
    if (c.expert_ragged) {
        RAD_ARCH_TRY(declare_ragged(b, nm, l));
    } else if (c.expert_heph) {
        if (!c.ungated || !(c.relu2_limit > 0) || split || c.calib || a8 || !w.h.q || !w.h.s ||
            w.h.group != RAD_MX_GROUP || !w.h.ue8m0 || !w.eff.q || !w.eff.s ||
            w.eff.group != RAD_MX_GROUP || !w.eff.ue8m0) {
            fprintf(stderr, "radiance: layer %d: HEPH experts are ungated clamped relu^2 ones on "
                            "MXFP8 activations (32 of K under an E8M0 scale), outside calibration\n", l);
            return RAD_E_UNSUPPORTED;
        }
        rad::ktq::HephMoeBank::Shape hs{};
        hs.n = n_reg;
        hs.top_k = c.top_k;
        hs.rows = c.rows;
        hs.D = g.n_embd;
        hs.F = c.n_ff_exp;
        hs.F_full = c.n_ff_exp_full > 0 ? c.n_ff_exp_full : c.n_ff_exp;
        hs.F_at = hs.F != hs.F_full ? g.rank * hs.F : 0;
        hs.limit = c.relu2_limit;
        hs.round = c.relu2_round ? 1 : 0;
        std::vector<rad::ktq::HephMoeBank::Run> runs;
        for (const Cohort& co : cohorts)
            runs.push_back({ co.base, co.len, { co.s[0].ktq_m, co.s[1].ktq_m },
                             { co.s[0].ktq_cb, co.s[1].ktq_cb } });
        std::vector<rad_weight>* const labels[2] = { &w_gu, &w_dn };
        std::vector<rad_weight>* const exps[2] = { &w_gus, &w_dns };
        const rad_buf in[2] = { w.h.q, w.h.s }, mid[2] = { w.eff.q, w.eff.s };
        RAD_ARCH_TRY(heph_bank.declare(
            b, nm, l, hs, runs, [this, &reg](int64_t s) { return gid(reg[(size_t)s]); }, labels, exps,
            w.h.x, in, mid, w.sorted, w.eoff, w.edn));
        op_gu = heph_bank.launches[0].op[0];
        op_dn = heph_bank.launches[0].op[1];
    } else if (c.expert_ktqi) {
        const int64_t F_full = c.n_ff_exp_full > 0 ? c.n_ff_exp_full
                                                   : (ep ? c.n_ff_exp : c.n_ff_exp * g.world);
        RAD_ARCH_TRY(ktq_bank.probe_cohorts(
            b, nm, l, n_reg, g.n_embd, F_full, c.ungated != 0,
            [this, &reg](int64_t s) { return gid(reg[(size_t)s]); }));
        RAD_ARCH_TRY(declare_ktqi(b, nm, l, reg));
    } else if (act_bf16()) {
        /* ---- Plain bf16 experts: one table per projection of whole experts in expert order
         * (`moe_gemm`, expert e at entry e), so the two loops must not be merged. Each expert is
         * its own movement unit, and its container bytes are what the kernel reads, so the file
         * tier can serve it directly.
         *
         * GGUF-block experts (expert_ggml) take the same tables declared at their codes' dtype and
         * logical extents, every plane selected, and `moe_gemm_ggml` with the projection's type:
         * the kernel's layout hook packs the planes into llama.cpp's blocks at load. A block's
         * values run along K, so both projections' K must be whole blocks. */
        const bool gg = c.expert_ggml != 0;
        if (split || rot || c.expert_w4) {
            fprintf(stderr, "radiance: %s experts are whole on their rank (expert parallel, or "
                            "one rank) and unrotated; this configuration %s\n",
                    gg ? "GGUF-block" : "bf16",
                    split ? "slices every expert" : "rotates or packs them");
            return RAD_E_INVAL;
        }
        uint32_t edt[2] = { RAD_BF16, RAD_BF16 };
        if (gg) {
            const int64_t kk[2] = { g.n_embd, c.n_ff_exp };
            for (int i = 0; i < 2; ++i) {
                if (!ggml_ty[i] || ggml_blk[i] <= 0 || kk[i] % ggml_blk[i]) {
                    fprintf(stderr, "radiance: layer %d's %s experts are GGUF %s, whose blocks cover "
                                    "%lld of K, and K is %lld\n", l, i ? "down" : "gate_up",
                            ggml_ty[i] ? ggml_ty[i] : "?", (long long)ggml_blk[i], (long long)kk[i]);
                    return RAD_E_SHAPE;
                }
                edt[i] = ggml_codes_dtype(fenc[i]);
            }
        }
        for (int64_t e = 0; e < ne; ++e) {
            const int64_t parts[2] = { c.n_ff_exp, c.n_ff_exp };   /* gate, up (up alone: one) */
            w_gu[(size_t)e] = decl_w_n(b, nm.f("blk.%d.%s.%lld.weight", l, gu_stem,
                                               gid(e)),
                                       edt[0], {gu * c.n_ff_exp, g.n_embd}, RAD_ACCESS_CONDITIONAL,
                                       sh_row, grp_expert_slot(l, (int)e, 0), 0, parts, n_parts);
            if (!w_gu[(size_t)e]) return RAD_E_INVAL;
        }
        for (int64_t e = 0; e < ne; ++e) {
            w_dn[(size_t)e] = decl_w(b, nm.f("blk.%d.ffn_down_exps.%lld.weight", l,
                                             gid(e)),
                                     edt[1], {g.n_embd, c.n_ff_exp}, RAD_ACCESS_CONDITIONAL,
                                     sh_col, grp_expert_slot(l, (int)e, 1));
            if (!w_dn[(size_t)e]) return RAD_E_INVAL;
        }
        /* Row orders as for the quantised GEMMs (see `a_order` below): gate_up gathers token rows,
         * down reads sorted rows. */
        auto grouped = [&](int i, int64_t N, int64_t K, const char* order, rad_weight* tab) {
            if (!gg)
                return rad_decl_op(b, "moe_gemm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", N),
                                              RAD_INT("K", K), RAD_INT("n_expert", ne),
                                              RAD_INT("top_k", c.top_k), RAD_STR("a_order", order),
                                              RAD_STR("dtype", "bf16")),
                                   tab, (int)ne);
            return rad_decl_op(b, "moe_gemm_ggml",
                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", N),
                                          RAD_INT("K", K), RAD_INT("n_expert", ne),
                                          RAD_INT("top_k", c.top_k), RAD_STR("a_order", order),
                                          RAD_STR("type", ggml_ty[i]), RAD_STR("dtype", "bf16")),
                               tab, (int)ne);
        };
        op_gu = rw(b, grouped(0, gu * c.n_ff_exp, g.n_embd, "token", w_gu.data()),
                   {w.h.x, w.sorted, w.eoff}, {w.egu});
        /* silu(gate) * up into the bf16 plane the down GEMM reads, regardless of the trunk's format
         * (rad_linear.h: GateQuant). */
        Geom gx = g;
        gx.w_bf16 = true;
        gq_exp.relu2_round = c.relu2_round != 0;
        RAD_ARCH_TRY(gq_exp.declare(b, gx, w.egu, w.eff, c.n_ff_exp, gact, c.rows * c.top_k,
                                    true, false, act_limit, c.swiglu_step != 0));
        op_dn = rw(b, grouped(1, g.n_embd, c.n_ff_exp, "sorted", w_dn.data()),
                   {w.eff.x, w.sorted, w.eoff}, {w.edn});
        if (!op_gu || !op_dn) return RAD_E_INVAL;
    } else {
    /* ---- the runs: each cohort's experts, in its own window of the routing counts, and within it
     * by class (entry j / ncls of class j % ncls). Declared cohort by cohort, class by class, so a
     * (cohort, class) run is consecutive handles -- RAD_WTAB(first, count) with `first` at the
     * cohort's place base + class. These loops must not be merged. */
    for (const Cohort& co : cohorts)
        for (int q = 0; q < ncls; ++q)
            for (int64_t j = q; j < co.len; j += ncls) {
                const int64_t s = co.base + j;
                if (!local_expert(s)) continue;
                const int64_t e = reg[(size_t)s];
                const int64_t ew = co.w_local > 0 ? co.w_local : wq[q];
                const int64_t parts[2] = { ew, ew };
                rad_weight& h = w_gu[(size_t)s];
                h = decl_view(b, nm.f("blk.%d.%s.%lld.weight", l, gu_stem,
                                      gid(e)),
                              nullptr, co.s[0].ef.cplanes, co.s[0].ef.cdt, {gu * ew, g.n_embd},
                              RAD_ACCESS_CONDITIONAL, sh_row, grp_expert_slot(l, (int)s, 0),
                              parts, n_parts);
                if (!h) return RAD_E_INVAL;
                RAD_ARCH_TRY(span(h, q, 1, s, co.w_local));
            }
    for (const Cohort& co : cohorts)
        for (int q = 0; q < ncls; ++q)
            for (int64_t j = q; j < co.len; j += ncls) {
                const int64_t s = co.base + j;
                if (!local_expert(s)) continue;
                const int64_t e = reg[(size_t)s];
                const EFmt& ef = co.s[0].ef;
                const int64_t ew = co.w_local > 0 ? co.w_local : wq[q];
                const int64_t parts[2] = { ew / sdiv, ew / sdiv };
                rad_weight& h = w_gus[(size_t)s];
                h = decl_view(b, nm.f("blk.%d.%s.%lld.scale", l, gu_stem,
                                      gid(e)),
                              nm.f("blk.%d.%s.%lld.weight", l, gu_stem,
                                   gid(e)),
                              ef.splanes, ef.sdt,
                              {rowscale ? gu * ew : scale_groups(gu * ew),
                               rowscale ? g.n_embd / ef.sgk : scale_groups(g.n_embd)},
                              RAD_ACCESS_CONDITIONAL, sh_row, grp_expert_slot(l, (int)s, 0),
                              parts, n_parts);
                if (!h) return RAD_E_INVAL;
                RAD_ARCH_TRY(span(h, q, sdiv, s, co.w_local));
            }
    for (const Cohort& co : cohorts)
        for (int q = 0; q < ncls; ++q)
            for (int64_t j = q; j < co.len; j += ncls) {
                const int64_t s = co.base + j;
                if (!local_expert(s)) continue;
                const int64_t e = reg[(size_t)s];
                const EFmt& ef = co.s[1].ef;
                const int64_t ew = co.w_local > 0 ? co.w_local : wq[q];
                rad_weight& h = w_dn[(size_t)s];
                h = decl_view(b, nm.f("blk.%d.ffn_down_exps.%lld.weight", l,
                                      gid(e)),
                              nullptr, ef.cplanes, ef.cdt, {g.n_embd, ew},
                              RAD_ACCESS_CONDITIONAL, sh_col, grp_expert_slot(l, (int)s, 1));
                if (!h) return RAD_E_INVAL;
                RAD_ARCH_TRY(span(h, q, 1, s, co.w_local));
            }
    for (const Cohort& co : cohorts)
        for (int q = 0; q < ncls; ++q)
            for (int64_t j = q; j < co.len; j += ncls) {
                const int64_t s = co.base + j;
                if (!local_expert(s)) continue;
                const int64_t e = reg[(size_t)s];
                const EFmt& ef = co.s[1].ef;
                const int64_t ew = co.w_local > 0 ? co.w_local : wq[q];
                rad_weight& h = w_dns[(size_t)s];
                h = decl_view(b, nm.f("blk.%d.ffn_down_exps.%lld.scale", l,
                                      gid(e)),
                              nm.f("blk.%d.ffn_down_exps.%lld.weight", l,
                                   gid(e)),
                              ef.splanes, ef.sdt,
                              {rowscale ? g.n_embd : scale_groups(g.n_embd), ew / ef.sgk},
                              RAD_ACCESS_CONDITIONAL, sh_col, grp_expert_slot(l, (int)s, 1));
                if (!h) return RAD_E_INVAL;
                RAD_ARCH_TRY(span(h, q, ef.sgk, s, co.w_local));
            }

    /* ---- the two grouped GEMMs. `M` is a pass's token count, not the sorted row count: kernels
     * read the row count from `y`, and the scratch hook and operand descriptions size from `M`.
     *
     * `a_order` differs between them. gate_up reads the normed input, one row per token, so sorted
     * row i gathers `a[sorted_tok[i] / top_k]`. down reads the gated quantiser's output, already
     * one row per (token, slot) in sorted order, so row i is row i. Gathering there too would give
     * every slot the first slot's intermediate (at decode, all top_k experts read slot 0), and a
     * reference that made the same mistake would agree; the parameter states which order is
     * meant. */
    /* The routed arm's rotated copy of the input. Not in place: the shared expert also reads
     * `w.h.q` with an unrotated weight (see Config::expert_rot). Declared just before its one
     * consumer so graph and issue order agree. */
    gin_q = w.h.q;
    gin_s = w.h.s;
    gin_g = w.h.group;
    if (a8 && w.h.q8_fed && w.h.q8_rot) {
        /* The trunk's own rotated int8 codes, at its group: no second quantiser. */
        gin_q = w.h.q8;
        gin_s = w.h.s8;
        gin_g = w.h.g8;
    } else if (rot) {
        if (a8 ? !(w.hr.q8 && w.hr.s8 && w.hr.q8_fed && w.hr.q8_rot) : !(w.hr.q && w.hr.s)) {
            fprintf(stderr, "radiance: rotated experts need the `hr` (q, scale) pair on the wire%s; "
                            "the architecture declares the buffers\n",
                    a8 ? ", int8 and fed" : "");
            return RAD_E_INVAL;
        }
        gin_q = w.hr.cq();
        gin_s = w.hr.cs();
        gin_g = w.hr.cg();
        if (!hr_in) {
            op_hq = rw(b, RAD_OP(b, a8 ? "had_quant_act_i8g" : "had_quant_act_fp8",
                          RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                     RAD_INT("group", gin_g), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
                      {w.h.x}, {gin_q, gin_s});
            if (!op_hq) return RAD_E_UNSUPPORTED;
        }
    }
    if (!gin_q || !gin_s || g.n_embd % gin_g) return RAD_E_INVAL;
    if (c.quantize_expert_input && c.expert_mx) {
        if (rot || a8 || !w.h.ue8m0) return RAD_E_INVAL;
        op_hq = decl_trunk_quant(b, c.rows, g.n_embd, w.h);
        if (!op_hq) return RAD_E_UNSUPPORTED;
    }
    /* An E4M3 activation at another group than 128 (MXFP8's 32) is read by the MXFP4 GEMM alone,
     * which takes `a_group` 32 (libr4d's moe_gemm_mxfp4a8); the down projection's input likewise. */
    const int64_t dn_g = (a8 && !down_codebook_fp8) ? (int64_t)RAD_SCALE_GROUP : w.eff.group;
    for (const Cohort& co : cohorts) {
        if ((!a8 && gin_g != RAD_SCALE_GROUP && co.s[0].f != 8) ||
            (dn_g != RAD_SCALE_GROUP && co.s[1].f != 8) ||
            (c.calib && !calib_bf16() && (gin_g != RAD_SCALE_GROUP || dn_g != RAD_SCALE_GROUP))) {
            fprintf(stderr, "radiance: layer %d's routed activations are quantised at one scale a "
                            "%lld (gate_up) and %lld (down) of K, which only MXFP4 experts read, "
                            "outside calibration\n", l, (long long)gin_g, (long long)dn_g);
            return RAD_E_UNSUPPORTED;
        }
    }
    auto tables = [&](const Cohort& co, const std::vector<rad_weight>& wc,
                      const std::vector<rad_weight>& ws) {
        std::vector<rad_weight> tab;
        tab.reserve((size_t)co.len * 2);
        for (int q = 0; q < ncls; ++q) {
            for (int64_t j = q; j < co.len; j += ncls)
                if (local_expert(co.base + j)) tab.push_back(wc[(size_t)(co.base + j)]);
            for (int64_t j = q; j < co.len; j += ncls)
                if (local_expert(co.base + j)) tab.push_back(ws[(size_t)(co.base + j)]);
        }
        return tab;
    };
    auto decl_q = [&](const char* op, const RadParam* p, int n,
                      const std::vector<rad_weight>& tab, bool optional = false,
                      bool no_zero_tail = false) {
        std::vector<RadParam> ps(p, p + n);
        if (rad_deterministic_on()) ps.push_back(RAD_INT("dot_wide", 1));
        if (no_zero_tail) ps.push_back(RAD_INT("no_zero_tail", 1));
        return optional
            ? rad_decl_op_optional(b, op, ps.data(), (int)ps.size(), tab.data(), (int)tab.size())
            : rad_decl_op(b, op, ps.data(), (int)ps.size(), tab.data(), (int)tab.size());
    };
    const bool ep_no_tail = c.n_expert < c.n_expert_all && cohorts.size() == 1 && prot.empty() &&
                            !c.calib && ncls == 2 && !c.cyclic6;
    const bool gq_skips_tail =
        ep_no_tail && c.ungated && act_limit > 0 && !rot && !w.eff.q8_fed && w.eff.ue8m0 &&
        w.eff.cg() == 32 && (c.n_ff_exp & 31) == 0 && !gq_exp.silu_only &&
        rad_op_declared(b, "relu2_clamped_quant_fp8");
    for (Cohort& co : cohorts) {
        const std::vector<rad_weight> tab = tables(co, w_gu, w_gus);
        const char* const dtype = edtype_of(co, 0);
        if (!dtype) {
            char en[256];
            rad_enc_format(&co.s[0].enc, en, sizeof en);
            fprintf(stderr, "radiance: layer %d's %s gate_up experts have no row against this "
                            "layer's activations\n", l, en);
            return RAD_E_UNSUPPORTED;
        }
        const RadParam p4[] = { RAD_RANGE("M", 1, c.rows), RAD_INT("N", gu * wq[0]),
                                RAD_INT("K", g.n_embd), RAD_INT("n_expert", co.len),
                                RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_SCALE_GROUP),
                                RAD_STR("a_order", "token"), RAD_STR("dtype", dtype),
                                RAD_INT("N_1", gu * wq[1]), RAD_INT("K_1", g.n_embd),
                                RAD_INT("N_2", gu * wq[2]), RAD_INT("K_2", g.n_embd),
                                RAD_INT("N_3", gu * wq[3]), RAD_INT("K_3", g.n_embd),
                                RAD_INT("parts", gu), RAD_INT("a_group", gin_g) };
        const int64_t w0 = co.w_local > 0 ? co.w_local : wq[0];
        const int64_t w1 = co.w_local > 0 ? co.w_local : wq[1];
        const bool is_last_co = (&co == &cohorts.back());
        const RadParam p2[] = { RAD_RANGE("M", 1, c.rows), RAD_INT("N", gu * w0),
                                RAD_INT("K", g.n_embd), RAD_INT("n_expert", co.len),
                                RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_SCALE_GROUP),
                                RAD_STR("a_order", "token"), RAD_STR("dtype", dtype),
                                RAD_INT("N_odd", gu * w1), RAD_INT("K_odd", g.n_embd),
                                RAD_INT("parts", gu), RAD_INT("a_group", gin_g) };
        const int cut = a8 || gin_g != RAD_SCALE_GROUP ? 0 : 1;
        rad_op h = c.cyclic6
            ? rad_decl_op(b, "moe_gemm_q_sparse6",
                RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", gu * w0),
                           RAD_INT("K", g.n_embd), RAD_INT("n_expert", n_reg),
                           RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_SCALE_GROUP),
                           RAD_STR("a_order", "token"), RAD_STR("dtype", dtype),
                           RAD_INT("parts", gu), RAD_INT("a_group", gin_g),
                           RAD_INT("skip_mod6", skip_mod6)), tab.data(), (int)tab.size())
            : ncls == 4
            ? decl_q("moe_gemm_q_mod4", p4, (int)(sizeof p4 / sizeof *p4) - cut, tab)
            : decl_q("moe_gemm_q", p2, (int)(sizeof p2 / sizeof *p2) - cut, tab, false,
                     (gq_skips_tail || !is_last_co) && co.s[0].f == 8);
        co.op[0] = rw(b, h, {gin_q, gin_s, w.sorted, w.eoff}, {w.egu});
        if (!co.op[0]) return RAD_E_INVAL;
    }
    op_gu = cohorts.empty() ? 0 : cohorts[0].op[0];
    /* The down projection's input can be rotated in place: `w.eff` is read only by the down GEMM,
     * which takes the codes alone (no bf16 product is written), so the gated quantiser resolves to
     * the rotated op at no extra launch. */
    gq_exp.fuse_clamped = c.swiglu_quant != 0;
    /* Gate_up and down are separate GEMMs. A trellis gate uses int8 input while a codebook (W5NL,
     * W6NL) down reads rotated E4M3: select the latter pair only for the gated intermediate. */
    ActQ down_eff = w.eff;
    if (down_codebook_fp8) down_eff.q8_fed = down_eff.q8_rot = false;
    Geom g_exp = g;
    if (!act_bf16()) g_exp.w_bf16 = false;
    gq_exp.relu2_round = c.relu2_round != 0;
    if (c.n_expert < c.n_expert_all) {
        gq_exp.active_rows_buf = w.eoff;
        gq_exp.active_rows_off = c.n_expert;
    }
    RAD_ARCH_TRY(gq_exp.declare(b, g_exp, w.egu, down_eff, c.n_ff_exp, gact, c.rows * c.top_k,
                                c.calib && calib_bf16(), rot && (!a8 || down_codebook_fp8),
                                act_limit, c.swiglu_step != 0));
    if (gq_skips_tail && cohorts[0].s[0].f == 8 && !gq_exp.clamped_fp8) return RAD_E_STATE;
    op_gu_relu2_fp8 = 0;
    /* Fused routed MXFP4 w1 + clamped relu^2 + per-32 UE8M0 FP8 quantisation (moe_gemm_q_relu2_fp8)
     * when two-class MXFP4 cohorts are ungated with no protected experts and 32-aligned width.
     * Eliminates the intermediate bf16 plane and relu2_clamped_quant_fp8 launch; unfused op_gu +
     * gq_exp stay declared for fallback or RADIANCE_NEMO_MXFP4_PF_FUSED_UP=0 A/B comparison. */
    if (want_mxfp4_prefill_fused_up() && !cohorts.empty() && ncls == 2 && !c.cyclic6 &&
        prot.empty() && gu == 1 && !a8 && !rot && down_eff.q && down_eff.s &&
        !down_eff.q8_fed && down_eff.group == 32 && down_eff.ue8m0 && !gq_exp.silu_only &&
        (wq[0] % 32) == 0 && (wq[1] % 32) == 0 && (g.n_embd % RAD_SCALE_GROUP) == 0 &&
        !std::strcmp(gact, "relu2") && act_limit > 0.0 && c.swiglu_limit == 0.0 &&
        c.swiglu_step == 0 && !c.calib && rad_op_declared(b, "moe_gemm_q_relu2_fp8")) {
        bool all_r2 = true;
        for (Cohort& co : cohorts) {
            if (co.len < 2 || co.s[0].f != 8) { all_r2 = false; break; }
            const char* const dtype = edtype_of(co, 0);
            if (!dtype || std::strcmp(dtype, "mxfp4a8") != 0) { all_r2 = false; break; }
            const int64_t w0 = co.w_local > 0 ? co.w_local : wq[0];
            const int64_t w1 = co.w_local > 0 ? co.w_local : wq[1];
            const bool is_last_co = (&co == &cohorts.back());
            const std::vector<rad_weight> tab = tables(co, w_gu, w_gus);
            const RadParam pr[] = { RAD_RANGE("M", 1, c.rows), RAD_INT("N", w0),
                                    RAD_INT("K", g.n_embd), RAD_INT("n_expert", co.len),
                                    RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_SCALE_GROUP),
                                    RAD_STR("a_order", "token"), RAD_STR("dtype", dtype),
                                    RAD_INT("N_odd", w1), RAD_INT("K_odd", g.n_embd),
                                    RAD_INT("parts", 1), RAD_INT("a_group", gin_g),
                                    RAD_F64("limit", act_limit),
                                    RAD_INT("round", c.relu2_round ? 1 : 0),
                                    RAD_INT("out_group", 32), RAD_INT("ue8m0", 1) };
            rad_op hr = decl_q("moe_gemm_q_relu2_fp8", pr, (int)(sizeof pr / sizeof *pr), tab,
                               true, ep_no_tail || !is_last_co);
            if (hr && rad_op_resolved(b, hr)) {
                co.op_gu_relu2_fp8 = rw(b, hr, {gin_q, gin_s, w.sorted, w.eoff},
                                        {down_eff.cq(), down_eff.cs()});
            }
            if (!co.op_gu_relu2_fp8) all_r2 = false;
        }
        if (all_r2) op_gu_relu2_fp8 = cohorts[0].op_gu_relu2_fp8;
    }
    /* Fused routed gate_up + SiLU + FWHT-128 + int8 quantisation (moe_gemm_q_gated) when a single
     * two-class plain rotated-int8 (fmt 10) cohort has no clamps, no protected experts, and
     * 128-aligned width. Eliminates the intermediate bf16 plane write/read and the
     * gated_had_quant_i8g launch; unfused op_gu + gq_exp stay declared for fallback (split_tok,
     * dot_wide, or non-supporting backend). */
    if (cohorts.size() == 1 && cohorts[0].len >= 2 && ncls == 2 && !c.cyclic6 && prot.empty() &&
        gu == 2 && cohorts[0].s[0].f == 10 && !down_codebook_fp8 && a8 && rot &&
        dn_g == RAD_SCALE_GROUP && (wq[0] % RAD_SCALE_GROUP) == 0 && (wq[1] % RAD_SCALE_GROUP) == 0 &&
        !std::strcmp(gact, "silu") && c.swiglu_limit == 0.0 && c.swiglu_step == 0 &&
        !c.calib && rad_op_declared(b, "moe_gemm_q_gated")) {
        const Cohort& co = cohorts[0];
        const char* const dtype = edtype_of(co, 0);
        if (dtype && !std::strcmp(dtype, "i8a8h")) {
            const std::vector<rad_weight> tab = tables(co, w_gu, w_gus);
            std::vector<RadParam> pg = { RAD_RANGE("M", 1, c.rows), RAD_INT("N", gu * wq[0]),
                                         RAD_INT("K", g.n_embd), RAD_INT("n_expert", co.len),
                                         RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_SCALE_GROUP),
                                         RAD_STR("a_order", "token"), RAD_STR("dtype", dtype),
                                         RAD_INT("N_odd", gu * wq[1]), RAD_INT("K_odd", g.n_embd),
                                         RAD_INT("parts", gu), RAD_INT("a_group", gin_g) };
            if (rad_deterministic_on()) pg.push_back(RAD_INT("dot_wide", 1));
            const rad_op hg = rad_decl_op_optional(b, "moe_gemm_q_gated", pg.data(), (int)pg.size(),
                                                   tab.data(), (int)tab.size());
            if (hg && rad_op_resolved(b, hg))
                op_gu_gated = rw(b, hg, {gin_q, gin_s, w.sorted, w.eoff},
                                 {down_eff.cq(), down_eff.cs()});
        }
    }
    for (Cohort& co : cohorts) {
        const std::vector<rad_weight> tab = tables(co, w_dn, w_dns);
        const char* const dtype = edtype_of(co, 1);
        if (!dtype) {
            char en[256];
            rad_enc_format(&co.s[1].enc, en, sizeof en);
            fprintf(stderr, "radiance: layer %d's %s down experts have no row against the gated "
                            "product this layer writes\n", l, en);
            return RAD_E_UNSUPPORTED;
        }
        const RadParam p4[] = { RAD_RANGE("M", 1, c.rows), RAD_INT("N", g.n_embd),
                                RAD_INT("K", wq[0]), RAD_INT("n_expert", co.len),
                                RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_SCALE_GROUP),
                                RAD_STR("a_order", "sorted"), RAD_STR("dtype", dtype),
                                RAD_INT("N_1", g.n_embd), RAD_INT("K_1", wq[1]),
                                RAD_INT("N_2", g.n_embd), RAD_INT("K_2", wq[2]),
                                RAD_INT("N_3", g.n_embd), RAD_INT("K_3", wq[3]),
                                RAD_INT("parts", 1), RAD_INT("a_group", dn_g) };
        const int64_t w0 = co.w_local > 0 ? co.w_local : wq[0];
        const int64_t w1 = co.w_local > 0 ? co.w_local : wq[1];
        const bool is_last_co = (&co == &cohorts.back());
        const RadParam p2[] = { RAD_RANGE("M", 1, c.rows), RAD_INT("N", g.n_embd),
                                RAD_INT("K", w0), RAD_INT("n_expert", co.len),
                                RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_SCALE_GROUP),
                                RAD_STR("a_order", "sorted"), RAD_STR("dtype", dtype),
                                RAD_INT("N_odd", g.n_embd), RAD_INT("K_odd", w1),
                                RAD_INT("parts", 1), RAD_INT("a_group", dn_g) };
        const int cut = (a8 && !down_codebook_fp8) || dn_g != RAD_SCALE_GROUP ? 0 : 1;
        rad_op h = c.cyclic6
            ? rad_decl_op(b, "moe_gemm_q_sparse6",
                RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", g.n_embd),
                           RAD_INT("K", w0), RAD_INT("n_expert", n_reg),
                           RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_SCALE_GROUP),
                           RAD_STR("a_order", "sorted"), RAD_STR("dtype", dtype),
                           RAD_INT("parts", 1), RAD_INT("a_group", dn_g),
                           RAD_INT("skip_mod6", skip_mod6)), tab.data(), (int)tab.size())
            : ncls == 4
            ? decl_q("moe_gemm_q_mod4", p4, (int)(sizeof p4 / sizeof *p4) - cut, tab)
            : decl_q("moe_gemm_q", p2, (int)(sizeof p2 / sizeof *p2) - cut, tab, false,
                     (ep_no_tail || !is_last_co) && co.s[1].f == 8);
        co.op[1] = rw(b, h, {down_eff.cq(), down_eff.cs(), w.sorted, w.eoff}, {w.edn});
        if (!co.op[1]) return RAD_E_INVAL;
    }
    op_dn = cohorts.empty() ? 0 : cohorts[0].op[1];

    /* Persistent chained MXFP4 decode kernels (M <= 32, T <= 1024, single uniform cohort, ungated
     * clamped ReLU^2, per-32 UE8M0 MXFP8). Stock op_gu/op_dn stay declared for prefill (M > cap).
     * Up supports K <= 1536 (packed E4M3 LDS); down is decoupled from up's K cap. */
    op_mx_up_relu2 = 0;
    op_mx_down = 0;
    mx_decode_max_rows = 0;
    mx_up_max_rows = 0;
    mx_down_max_rows = 0;
    if (want_mxfp4_decode() && !c.calib && !c.expert_ktqi && !act_bf16() && c.expert_mx &&
        c.ungated && c.relu2_limit > 0.0 && cohorts.size() == 1 && !c.cyclic6 &&
        !cohorts[0].w_local && ncls == 2 && prot.empty() &&
        wq[0] == wq[1] && cohorts[0].len >= 2 && cohorts[0].len <= 512 &&
        cohorts[0].s[0].f == 8 && cohorts[0].s[1].f == 8 &&
        !a8 && !rot && down_eff.group == 32 && down_eff.ue8m0 && !down_eff.q8_fed &&
        down_eff.q && down_eff.s && g.n_embd >= 128 && (g.n_embd % 128) == 0 &&
        (wq[0] % 128) == 0) {
        const Cohort& co = cohorts[0];
        int64_t max_slots = 1024;
        if (const char* es = std::getenv("RADIANCE_NEMO_MX_MAX_SLOTS")) {
            const long long v = std::atoll(es);
            if (v >= 32 && v <= 4096) max_slots = (int64_t)v;
        }
        const int64_t slot_cap = max_slots / std::max<int64_t>(1, c.top_k);
        if (g.n_embd <= 1536 && rad_op_declared(b, "moe_mxfp4_up_relu2_fp8")) {
            const int64_t k_max_m_up = g.n_embd <= 768 ? 32 : (g.n_embd <= 1024 ? 16 : 8);
            const int64_t cap_up = std::min<int64_t>(c.rows, std::min<int64_t>(k_max_m_up, slot_cap));
            if (cap_up >= 1) {
                const std::vector<rad_weight> tab_up = tables(co, w_gu, w_gus);
                const RadParam pup[] = {
                    RAD_RANGE("M", 1, cap_up), RAD_INT("N", wq[0]), RAD_INT("K", g.n_embd),
                    RAD_INT("n_expert", co.len), RAD_INT("top_k", c.top_k),
                    RAD_F64("limit", c.relu2_limit), RAD_INT("round", c.relu2_round ? 1 : 0),
                    RAD_STR("dtype", "mxfp4a8"),
                };
                const rad_op hu = rad_decl_op_optional(b, "moe_mxfp4_up_relu2_fp8",
                                                       pup, (int)(sizeof pup / sizeof pup[0]),
                                                       tab_up.data(), (int)tab_up.size());
                if (hu && rad_op_resolved(b, hu)) {
                    op_mx_up_relu2 = rw(b, hu, { w.h.x, w.sorted, w.eoff }, { down_eff.q, down_eff.s });
                    if (op_mx_up_relu2) mx_up_max_rows = cap_up;
                }
            }
        }
        if (rad_op_declared(b, "moe_mxfp4_down_decode")) {
            const int64_t k_max_m_dn = g.n_embd <= 768 ? 32 : 16;
            const int64_t cap_dn = std::min<int64_t>(c.rows, std::min<int64_t>(k_max_m_dn, slot_cap));
            if (cap_dn >= 1) {
                const std::vector<rad_weight> tab_dn = tables(co, w_dn, w_dns);
                const RadParam pdn[] = {
                    RAD_RANGE("M", 1, cap_dn), RAD_INT("N", g.n_embd), RAD_INT("K", wq[0]),
                    RAD_INT("n_expert", co.len), RAD_INT("top_k", c.top_k),
                    RAD_STR("dtype", "mxfp4a8"),
                };
                const rad_op hd = rad_decl_op_optional(b, "moe_mxfp4_down_decode",
                                                       pdn, (int)(sizeof pdn / sizeof pdn[0]),
                                                       tab_dn.data(), (int)tab_dn.size());
                if (hd && rad_op_resolved(b, hd)) {
                    op_mx_down = rw(b, hd, { down_eff.q, down_eff.s, w.sorted, w.eoff }, { w.edn });
                    if (op_mx_down) mx_down_max_rows = cap_dn;
                }
            }
        }
        mx_decode_max_rows = std::max(mx_up_max_rows, mx_down_max_rows);
    }
    }
    /* ---- The protected experts' own GEMM pair. Shared by quantised and KTQ routed layers. Their
     * weights belong to the layer group, not to expert slots: each container expert unit has a
     * fixed size and these are larger, so they are static and resident with the router. One run
     * per projection, a table of `prot.size()`; the GEMMs take the trailing offsets, the rows the
     * quantised or KTQ down GEMM left zero.
     *
     * When every rank holds a slice of every expert, it holds a slice of these too. A bf16 expert
     * has no scale blocks, so the slice is even where possible (rank r takes intermediate units
     * [r*w, (r+1)*w)), and the all-reduce sums the partials as for the other experts. */
    if (!prot.empty()) {
        const int64_t np = (int64_t)prot.size();
        const bool shard_w = !ep && g.world > 1;
        int64_t wp = c.n_ff_exp;
        int     psh_row = shard_w ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        int     psh_col = shard_w ? RAD_SHARD_COL : RAD_SHARD_NONE;
        int     pparts  = (shard_w && !c.ungated) ? 2 : 0;
        /* This rank's range within one plain expert, in model numbering; `phi` 0 is the even split,
         * which the loader divides itself. */
        int64_t plo = 0, phi = 0;
        if (split) {
            /* The expert's whole width: `n_ff_all` (the max of `ff_hi` is the whole width only at
             * two ranks). A plain expert has no scale blocks, so the unit is the GEMM's 64-wide
             * output tile. */
            const int64_t full = g.n_ff_all > 0 ? g.n_ff_all
                                                : (c.ff_hi[0] > c.ff_hi[1] ? c.ff_hi[0]
                                                                          : c.ff_hi[1]);
            /* One slice per rank, possibly uneven in whole 64-wide tiles: 640 columns are ten
             * tiles, which four ranks take as 3, 3, 2, 2 (lower ranks take the extra). Each tile
             * has one owner and the all-reduce sums the partials. An evenly divisible width uses
             * the plain even split with no span. */
            psh_row = RAD_SHARD_ROW;
            psh_col = RAD_SHARD_COL;
            pparts  = c.ungated ? 0 : 2;
            if (full % g.world == 0 && (full / g.world) % 64 == 0) {
                wp = full / g.world;
            } else if (full % 64 || full / 64 < g.world) {
                fprintf(stderr, "radiance: layer %d's plain experts are %lld wide, which %d ranks "
                                "cannot share in 64-wide tiles\n", l, (long long)full, g.world);
                return RAD_E_INVAL;
            } else {
                const int64_t nt = full / 64, base = nt / g.world, extra = nt % g.world;
                const int64_t t0 = (int64_t)g.rank * base + std::min<int64_t>(g.rank, extra);
                const int64_t t1 = t0 + base + ((int64_t)g.rank < extra ? 1 : 0);
                plo = t0 * 64;
                phi = t1 * 64;
                wp  = phi - plo;
            }
        }
        w_pgu.assign((size_t)np, 0);
        w_pdn.assign((size_t)np, 0);
        for (int64_t j = 0; j < np; ++j) {
            const int64_t parts[2] = { wp, wp };
            w_pgu[(size_t)j] = decl_w_n(b, nm.f("blk.%d.%s.%lld.weight", l, gu_stem,
                                                gid(prot[(size_t)j])),
                                        RAD_BF16, {gu * wp, g.n_embd}, RAD_ACCESS_PER_TOKEN,
                                        psh_row, grp_layer(l), 0, parts, pparts);
            if (!w_pgu[(size_t)j]) return RAD_E_INVAL;
            if (phi > 0) RAD_ARCH_TRY(rad_weight_shard_span(b, w_pgu[(size_t)j], plo, phi));
        }
        for (int64_t j = 0; j < np; ++j) {
            w_pdn[(size_t)j] = decl_w(b, nm.f("blk.%d.ffn_down_exps.%lld.weight", l,
                                              gid(prot[(size_t)j])),
                                      RAD_BF16, {g.n_embd, wp}, RAD_ACCESS_PER_TOKEN, psh_col,
                                      grp_layer(l));
            if (!w_pdn[(size_t)j]) return RAD_E_INVAL;
            if (phi > 0) RAD_ARCH_TRY(rad_weight_shard_span(b, w_pdn[(size_t)j], plo, phi));
        }
        /* The gate_up and gate outputs, bf16, one sorted row each; regular experts' rows are
         * unused. */
        b_pgu = decl_b(b, nm.f("blk.%d.moe_prot_gu", l), RAD_BF16, {c.rows * c.top_k, gu * wp});
        pff.x = decl_b(b, nm.f("blk.%d.moe_prot_ff", l), RAD_BF16, {c.rows * c.top_k, wp});
        if (!b_pgu || !pff.x) return RAD_E_INVAL;
        op_pgu = rw(b, rad_decl_op(b, "moe_gemm",
                           RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", gu * wp),
                                      RAD_INT("K", g.n_embd), RAD_INT("n_expert", np),
                                      RAD_INT("top_k", c.top_k), RAD_STR("a_order", "token"),
                                      RAD_STR("dtype", "bf16")),
                           w_pgu.data(), (int)np),
                    {w.h.x, w.sorted, w.eoff}, {b_pgu});
        Geom gx = g;
        gx.w_bf16 = true;
        const char* const pgact = (!c.ungated && c.glu && *c.glu) ? c.glu : gact;
        gq_prot.relu2_round = c.relu2_round != 0;
        RAD_ARCH_TRY(gq_prot.declare(b, gx, b_pgu, pff, wp, pgact, c.rows * c.top_k, true,
                                     false, act_limit, c.swiglu_step != 0));
        op_pdn = rw(b, rad_decl_op(b, "moe_gemm",
                           RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", g.n_embd),
                                      RAD_INT("K", wp), RAD_INT("n_expert", np),
                                      RAD_INT("top_k", c.top_k), RAD_STR("a_order", "sorted"),
                                      RAD_STR("dtype", "bf16")),
                           w_pdn.data(), (int)np),
                    {pff.x, w.sorted, w.eoff}, {w.edn});
        if (!op_pgu || !op_pdn) return RAD_E_INVAL;
        if (c.expert_ktqi) {
            rad_note(b, "layer %d: %lld protected bf16 expert(s) beside %lld KTQ experts (%s)",
                     l, (long long)np, (long long)n_reg,
                     shard_w ? "width-sharded" : "whole");
        }
    }
    /* ---- the calibration tap, declared after the routed arm. Its PERSIST buffers would not be
     * aliased anyway, but declaration order is the buffer plan, so keep it last. */
    if (c.calib) {
        /* A rank holding a slice of each expert sees a slice of K, and the packer needs the full
         * Hessian, so calibration runs without expert slicing. */
        if (split) {
            fprintf(stderr, "radiance: calibration runs at one rank; this rank holds a slice of "
                            "every expert's width, and its Hessians would be of the slice\n");
            return RAD_E_INVAL;
        }
        if (!c.calib_out_dir()) {
            fprintf(stderr, "radiance: calibration is configured but neither --calib-dir nor "
                            "RADIANCE_CALIB_DIR is set; there is nowhere to write the Hessians\n");
            return RAD_E_INVAL;
        }
        /* Both K must be multiples of 128 (as `expert_rot` also requires). gram_accum needs only a
         * multiple of four, but 128 keeps each 64-wide output tile inside one scale group. */
        if (!act_bf16() && ((g.n_embd % RAD_SCALE_GROUP) || (c.n_ff_exp % RAD_SCALE_GROUP)))
            return RAD_E_SHAPE;
        gram_gu_stem = nm.f("blk.%d.%s", l, gu_stem);
        gram_dn_stem = nm.f("blk.%d.ffn_down_exps", l);
        b_gram_gu = decl_b(b, nm.f("blk.%d.gram_gu", l), RAD_F32, {g.n_embd, g.n_embd},
                           RAD_BUF_PERSIST);
        b_gram_dn = decl_b(b, nm.f("blk.%d.gram_dn", l), RAD_F32, {c.n_ff_exp, c.n_ff_exp},
                           RAD_BUF_PERSIST);
        /* bf16 experts read the model's activation and the tap sums that; quantised ones read
         * codes, rotated when the plane is; the files record which. */
        gram_domain = rot ? (uint32_t)RAD_SCALE_GROUP : 0u;
        if (calib_bf16()) {
            op_gram_gu = rw(b, RAD_OP(b, "gram_accum",
                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                          RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                           {w.h.x, b_gram_gu}, {b_gram_gu});
            op_gram_dn = rw(b, RAD_OP(b, "gram_accum",
                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows * c.top_k),
                                          RAD_INT("n", c.n_ff_exp),
                                          RAD_INT("group", RAD_SCALE_GROUP),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                           {w.eff.x, b_gram_dn}, {b_gram_dn});
        } else {
        op_gram_gu = rw(b, RAD_OP(b, "gram_accum",
                           RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                      RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "fp8a8")),
                           RAD_NOWEIGHTS),
                       {gin_q, gin_s, b_gram_gu}, {b_gram_gu});
        /* The down tap's M is the sorted height `rows * top_k` (one row per (token, slot)).
         * gate_up's is the token height: every token goes to exactly top_k experts, so the gathered
         * distribution is the token distribution scaled by top_k, and H is used only up to scale. */
        op_gram_dn = rw(b, RAD_OP(b, "gram_accum",
                           RAD_PARAMS(RAD_RANGE("M", 1, c.rows * c.top_k),
                                      RAD_INT("n", c.n_ff_exp),
                                      RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "fp8a8")),
                           RAD_NOWEIGHTS),
                       {w.eff.q, w.eff.s, b_gram_dn}, {b_gram_dn});
        }
        /* One launch per expert over its run of sorted rows, into its square of the scratch.
         * Transient: it is copied to the host before the next op is issued. Skip when the
         * per-expert scratch exceeds 4 GiB per rank (for example 7168-wide experts), unless
         * RADIANCE_CALIB_EXPERTS=1 explicitly asks for it (upstream #1538). */
        b_gram_dne = 0;
        op_gram_dne = 0;
        const char* ce_env = std::getenv("RADIANCE_CALIB_EXPERTS");
        const int64_t dne_bytes = (int64_t)c.n_expert * (int64_t)c.n_ff_exp * (int64_t)c.n_ff_exp * 4LL;
        const bool want_dne = ce_env ? (std::atoi(ce_env) != 0) : (dne_bytes <= (4LL << 30));
        if (want_dne) {
            b_gram_dne = decl_b(b, nm.f("blk.%d.gram_dn_experts", l), RAD_F32,
                                {c.n_expert * c.n_ff_exp, c.n_ff_exp});
            if (calib_bf16())
                op_gram_dne = rw(b, RAD_OP(b, "gram_accum",
                                    RAD_PARAMS(RAD_RANGE("M", 1, c.rows * c.top_k),
                                               RAD_INT("n", c.n_ff_exp),
                                               RAD_INT("group", RAD_SCALE_GROUP),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_NOWEIGHTS),
                                 {w.eff.x, b_gram_dne}, {b_gram_dne});
            else
                op_gram_dne = rw(b, RAD_OP(b, "gram_accum",
                                    RAD_PARAMS(RAD_RANGE("M", 1, c.rows * c.top_k),
                                               RAD_INT("n", c.n_ff_exp),
                                               RAD_INT("group", RAD_SCALE_GROUP),
                                               RAD_STR("dtype", "fp8a8")),
                                    RAD_NOWEIGHTS),
                                 {w.eff.q, w.eff.s, b_gram_dne}, {b_gram_dne});
            if (!b_gram_dne || !op_gram_dne) return RAD_E_INVAL;
        }
    }

    /* The gather rounds the routed sum to BF16 before adding the rounded shared product.
     * At TP1 a unity gate therefore preserves HYV3's FP32 combine exactly. TP>1 must first
     * reduce each arm independently, and cannot combine them inside the local gather. */
    const bool separate_fp32_combine = shared && c.shared_fp32_combine &&
                                       (g.world > 1 || !c.shared_ungated);
    gfold = shared && !separate_fp32_combine;
    gather_q8 = false;
    const bool want_gather_q8 = w.gather_q8 && w.gather_s8 &&
                                (w.gather_g8 == 128 || w.gather_g8 == 256) &&
                                !shared && scatter_inv &&
                                c.top_k == 16 && (g.n_embd % 256 == 0) &&
                                std::strcmp(g.dtype, "bf16") == 0;
    if (want_gather_q8 && rad_op_declared(b, "moe_gather_inv_i8g")) {
        op_gather = RAD_OP_OPT(b, "moe_gather_inv_i8g",
                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                          RAD_INT("top_k", c.top_k), RAD_STR("dtype", g.dtype),
                                          RAD_INT("group", w.gather_g8)),
                               RAD_NOWEIGHTS);
        if (op_gather) {
            const rad_buf grd[3] = { w.edn, w.ew, w.inv };
            const rad_buf gwr[3] = { w.gather_q8, w.gather_s8, w.h.x };
            rad_op_reads (b, op_gather, grd, 3);
            rad_op_writes(b, op_gather, gwr, 3);
            gather_inv = true;
            gather_q8 = true;
        }
    }
    for (int form = scatter_inv ? 0 : 1; form < 2 && !op_gather; ++form) {
        rad_buf grd[5] = { w.edn, w.ew, form ? w.sorted : w.inv, w.sout, w.sgate };
        rad_buf gwr[1] = { separate_fp32_combine ? w.moe : w.h.x };
        op_gather = form
            ? RAD_OP(b, "moe_gather",
                     RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                RAD_INT("top_k", c.top_k), RAD_STR("dtype", g.dtype),
                                RAD_STR("act", gfold && !c.shared_ungated ? "sigmoid" : "none")),
                     RAD_NOWEIGHTS)
            : RAD_OP_OPT(b, "moe_gather_inv",
                         RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                    RAD_INT("top_k", c.top_k), RAD_STR("dtype", g.dtype),
                                    RAD_STR("act", gfold && !c.shared_ungated ? "sigmoid" : "none")),
                         RAD_NOWEIGHTS);
        if (!op_gather) continue;
        gather_inv = !form;
        rad_op_reads (b, op_gather, grd, gfold ? 5 : 3);
        rad_op_writes(b, op_gather, gwr, 1);
    }
    if (!op_gather) return RAD_E_INVAL;

    /* ---- the shared expert. Ordinary dense linears over the same normed input. */
    has_shared = shared;
    if (shared) {
        /* The shared arm runs concurrently with the routed GEMMs, so its buffers are excluded from
         * sharing (rad_buf_concurrent). Otherwise the linear order would allow `sgu` over `egu`,
         * two streams writing the same bytes. Costs a few MiB of arena. */
        RAD_ARCH_TRY(rad_buf_concurrent(b, w.sgu));
        /* Probe the down projection first: what it reads (codes, or the bf16 plane for a plain
         * weight) decides what the gate writes. */
        const char* down_base = nm.f("blk.%d.ffn_down_shexp", l);
        const char* down_wn   = nm.f("%s.weight", down_base);
        const char* gu_base   = nm.f("blk.%d.ffn_gate_up_shexp", l);
        const char* gu_wn     = nm.f("%s.weight", gu_base);
        const char* shared_down = src.shared_mlp_down
                                      ? src.shared_mlp_down
                                      : nm.ckpt("%s.down_proj.weight", src.shared);
        const char* shared_gate = src.shared_mlp_gate
                                      ? src.shared_mlp_gate
                                      : nm.ckpt("%s.gate_proj.weight", src.shared);
        const char* shared_up = src.shared_mlp_up
                                    ? src.shared_mlp_up
                                    : nm.ckpt("%s.up_proj.weight", src.shared);
        /* An architecture that sized the gate's code pair from this weight has probed it. */
        /* mlp.shared_expert.down_proj is a LoRA module kind, carried on its own i8a8h GEMM (see
         * the gated attention block). */
        Geom sh_dn_g = g;
        if (!w.sff.cq() && !w.sff.cs()) sh_dn_g.w_bf16 = true;
        const bool was_mapped = sh_down.mapped;
        if (!was_mapped) {
            RAD_ARCH_TRY(map_linear(b, down_wn, { shared_down }));
            sh_down.mapped = true;
        }
        RadEncoding sh_dn_enc{}, sh_gu_enc{};
        const bool sh_dn_known = weight_enc(b, down_wn, &sh_dn_enc);
        sh_dn_ktq = sh_dn_known &&
                    (ktqi_encoding_is(&sh_dn_enc) ||
                     (!w.sff.cq() && !w.sff.cs() && ktq_i8_encoding(sh_dn_enc)));
        if (sh_dn_ktq) {
            sh_down.reads_x = true;   /* ktqi_dense / KtqI8In reads BF16 sff.x, never q8/fp8 */
        } else if (!was_mapped) {
            const bool plain = sh_dn_known && rad_enc_is(&sh_dn_enc, "plain") &&
                               sh_dn_enc.n_planes == 1 && sh_dn_enc.plane[0].dtype == RAD_BF16;
            sh_down.probed_i8 = sh_dn_known &&
                                (linear_is_w8(sh_dn_enc) || linear_is_w8h(sh_dn_enc) ||
                                 linear_is_wnh(sh_dn_enc));
            sh_down.probed_g8 = sh_dn_known ? linear_w8h_group(sh_dn_enc)
                                            : (int64_t)RAD_SCALE_GROUP;
            const bool blocks = sh_dn_known && ggml_type_of(sh_dn_enc);
            sh_down.reads_x = sh_dn_g.w_bf16 || plain || sh_down.probed_i8 || blocks ||
                              (sh_dn_known &&
                               (linear_is_w4(sh_dn_enc) || linear_is_row_i8(sh_dn_enc)));
        }
        /* The code pair the gate writes, E4M3 or int8 (ActQ::q8_fed); an int8 down projection
         * that quantises for itself also writes the int8 pair on this lane. */
        if (w.sff.cq()) {
            RAD_ARCH_TRY(rad_buf_concurrent(b, w.sff.cq()));
            RAD_ARCH_TRY(rad_buf_concurrent(b, w.sff.cs()));
        }
        if (w.sff.q8 && !w.sff.q8_fed && sh_down.probed_i8) {
            RAD_ARCH_TRY(rad_buf_concurrent(b, w.sff.q8));
            RAD_ARCH_TRY(rad_buf_concurrent(b, w.sff.s8));
        }
        if (!w.sff.q || sh_limit>0 || (sh_down.reads_x && !(w.sff.q8_fed && sh_down.probed_i8)))
            RAD_ARCH_TRY(rad_buf_concurrent(b, w.sff.x));
        RAD_ARCH_TRY(rad_buf_concurrent(b, w.sout));
        if (w.sgate) {
            RAD_ARCH_TRY(rad_buf_concurrent(b, w.sgate));
            sgate_concurrent = true;
        }
        if (!sh_gate_up.mapped) {
            RAD_ARCH_TRY(map_linear(b, gu_wn, { shared_gate, shared_up }));
            sh_gate_up.mapped = true;
        }
        sh_gu_ktq = weight_enc(b, gu_wn, &sh_gu_enc) &&
                    (ktqi_encoding_is(&sh_gu_enc) ||
                     (!w.h.cq() && !w.h.cs() && ktq_i8_encoding(sh_gu_enc)));
        const int64_t sh_lo  = c.shared_hi > 0 ? c.shared_lo : 0;
        const int64_t sh_hi  = c.shared_hi > 0 ? c.shared_hi : 0;
        const int64_t sh_tot = c.shared_hi > 0 ? (c.n_ff_shared_all > 0 ? c.n_ff_shared_all : 0) : 0;
        if ((sh_gu_ktq || sh_dn_ktq) && sh_hi > 0 && sh_tot <= 0) return RAD_E_INVAL;
        /* gate/up rows and down columns of this rank's slice (even, or Config's uneven split); the
         * gate/up row parts stay, as a property of the stacked checkpoint tensor. */
        if (sh_gu_ktq) {
            const int64_t sh_parts[2] = { c.n_ff_shared, c.n_ff_shared };
            RAD_ARCH_TRY(decl_ktq_weight_span(b, gu_wn, 2 * c.n_ff_shared, g.n_embd,
                                               RAD_SHARD_ROW, grp_layer(l), 2, sh_parts, &wt_sh_gu,
                                               g.world, sh_lo, sh_hi, sh_tot));
            const bool aq_serves_sh_gu = w.aq_in && w.aq_in->any() && wt_sh_gu.is_ktqi &&
                                         w.aq_in_plane >= 0 &&
                                         w.aq_in_plane + 1 < w.aq_in->planes &&
                                         w.aq_in->s[w.aq_in_plane] == wt_sh_gu.w_suh &&
                                         w.aq_in->s[w.aq_in_plane + 1] == wt_sh_gu.w_suh1;
            const KtqAq* sh_aq_site = aq_serves_sh_gu ? w.aq_in : nullptr;
            sh_gu_uses_aq_in = sh_aq_site != nullptr;
            if (w.nt_prep && wt_sh_gu.is_ktqi && wt_sh_gu.w_suh1 &&
                (!sh_aq_site || sh_aq_site->planes == 2)) {
                RAD_ARCH_TRY(prep_sh_gu.declare(b, c.rows, g.n_embd, g.act_dtype,
                                                { &wt_sh_gu }, w.nt_prep, w.h.x, sh_aq_site));
                if (prep_sh_gu.buf) RAD_ARCH_TRY(rad_buf_concurrent(b, prep_sh_gu.buf));
            }
            RAD_ARCH_TRY(i8_sh_gu.declare(b, nm.f("blk.%d.ffn_gate_up_shexp_in", l), g.max_tok,
                                          g.n_embd, w.h.x, { &wt_sh_gu }));
            if (i8_sh_gu.q8) RAD_ARCH_TRY(rad_buf_concurrent(b, i8_sh_gu.q8));
            if (i8_sh_gu.s8) RAD_ARCH_TRY(rad_buf_concurrent(b, i8_sh_gu.s8));
            op_sh_gu = decl_ktq_proj(b, c.rows, 2 * c.n_ff_shared, g.n_embd, g.dtype,
                                      wt_sh_gu, w.h.x, w.sgu, sh_aq_site,
                                      sh_aq_site ? w.aq_in_plane : 0,
                                      prep_sh_gu.op ? &prep_sh_gu : nullptr);
            if (!op_sh_gu) return RAD_E_INVAL;
        } else {
            Geom sh_gu_g = g;
            if (!w.h.cq() && !w.h.cs()) sh_gu_g.w_bf16 = true;
            RAD_ARCH_TRY(sh_gate_up.declare(b, nm, sh_gu_g, gu_base,
                                            2 * c.n_ff_shared, g.n_embd, RAD_SHARD_ROW, grp_layer(l),
                                            { shared_gate, shared_up },
                                            w.h, w.sgu, c.rows,
                                            { c.n_ff_shared, c.n_ff_shared },
                                            c.shared_lo, c.shared_hi));
        }
        /* An int8 down projection fed the int8 pair reads no bf16 plane, so none is written. */
        Geom sh_g = g;
        if (sh_dn_ktq || (!w.sff.cq() && !w.sff.cs())) sh_g.w_bf16 = true;
        gq_sh.fuse_clamped = c.swiglu_quant != 0;
        RAD_ARCH_TRY(gq_sh.declare(b, sh_g, w.sgu, w.sff, c.n_ff_shared, c.situ ? "situ" : "silu",
                                   c.rows, sh_down.reads_x && !(w.sff.q8_fed && sh_down.probed_i8),
                                   false, sh_limit, c.swiglu_step != 0));
        /* An IQR gate_up between the rotated int8 trunk's fed pairs folds SwiGLU and the rotating
         * quantiser into its epilogue, to 16 rows: one launch a layer less than the pair, which
         * stays declared for longer steps, other encodings and a clamped product. */
        if (sh_limit <= 0 && !c.situ && !sh_gu_ktq && !sh_dn_ktq && sh_gate_up.iqr &&
            w.h.q8_fed && w.h.q8_rot && w.sff.q8_fed && w.sff.q8_rot)
            op_sh_gated = decl_gated_fold_iqr(
                b, c.rows, sh_gate_up.N, sh_gate_up.K, sh_gate_up.w, sh_gate_up.ws,
                { w.h.q8, w.h.s8 },
                gq_sh.want_x ? std::initializer_list<rad_buf>{ w.sff.q8, w.sff.s8, w.sff.x }
                             : std::initializer_list<rad_buf>{ w.sff.q8, w.sff.s8 },
                &sh_gated_rows);
        else if (sh_limit <= 0 && !c.situ && !sh_gu_ktq && !sh_dn_ktq && sh_gate_up.i8 &&
                 sh_gate_up.i8_rot && !sh_gate_up.iqr && !sh_gate_up.w4 &&
                 sh_gate_up.ws && w.h.q8_fed && w.h.q8_rot &&
                 w.h.g8 == RAD_SCALE_GROUP && w.sff.q8_fed && w.sff.q8_rot &&
                 w.sff.g8 == RAD_SCALE_GROUP)
            op_sh_gated = decl_gated_fold_i8(
                b, c.rows, sh_gate_up.N, sh_gate_up.K, sh_gate_up.w, sh_gate_up.ws,
                { w.h.q8, w.h.s8 },
                gq_sh.want_x ? std::initializer_list<rad_buf>{ w.sff.q8, w.sff.s8, w.sff.x }
                             : std::initializer_list<rad_buf>{ w.sff.q8, w.sff.s8 },
                &sh_gated_rows);
        if (sh_dn_ktq) {
            RAD_ARCH_TRY(decl_ktq_weight_span(b, down_wn, g.n_embd, c.n_ff_shared,
                                               RAD_SHARD_COL, grp_layer(l), 0, nullptr, &wt_sh_dn,
                                               g.world, sh_lo, sh_hi, sh_tot));
            if (!c.situ && sh_limit <= 0 && w.aq) {
                if (ktq_act_is_twopass_prefill_str(wt_sh_dn.act)) {
                    const bool prev_f16w = w.aq->allow_f16_weights;
                    w.aq->allow_f16_weights = true;
                    const int rc_shd = aq_sh_dn.declare(b, c.rows, c.n_ff_shared, "silu_mul", 0.0, 0.0,
                                                        g.act_dtype, {&wt_sh_dn}, w.aq, w.sgu, 0, 0, 0);
                    w.aq->allow_f16_weights = prev_f16w;
                    RAD_ARCH_TRY(rc_shd);
                } else {
                    RAD_ARCH_TRY(aq_sh_dn.declare(b, c.rows, c.n_ff_shared, "silu_mul", 0.0, 0.0,
                                                  g.act_dtype, {&wt_sh_dn}, w.aq, w.sgu, 0, 0, 0));
                }
                if (aq_sh_dn.aq) RAD_ARCH_TRY(rad_buf_concurrent(b, aq_sh_dn.aq));
                if (aq_sh_dn.aq_xb) RAD_ARCH_TRY(rad_buf_concurrent(b, aq_sh_dn.aq_xb));
                if (aq_sh_dn.aq_f16) RAD_ARCH_TRY(rad_buf_concurrent(b, aq_sh_dn.aq_f16));
            }
            RAD_ARCH_TRY(i8_sh_dn.declare(b, nm.f("blk.%d.ffn_down_shexp_in", l), g.max_tok,
                                          c.n_ff_shared, w.sff.x, { &wt_sh_dn }));
            if (i8_sh_dn.q8) RAD_ARCH_TRY(rad_buf_concurrent(b, i8_sh_dn.q8));
            if (i8_sh_dn.s8) RAD_ARCH_TRY(rad_buf_concurrent(b, i8_sh_dn.s8));
            op_sh_dn = decl_ktq_proj(b, c.rows, g.n_embd, c.n_ff_shared, g.dtype,
                                      wt_sh_dn, w.sff.x, w.sout, &aq_sh_dn, 0);
            if (!op_sh_dn) return RAD_E_INVAL;
        } else {
            RAD_ARCH_TRY(sh_down.declare(b, nm, sh_dn_g, down_base,
                                         g.n_embd, c.n_ff_shared, RAD_SHARD_COL, grp_layer(l),
                                         { shared_down },
                                         w.sff, w.sout, c.rows, {},
                                         c.shared_lo, c.shared_hi));
        }
        /* The shared gate, replicated like the router so every rank computes the same gate. One
         * output column: the skinny GEMM kernel clamps its N tile rather than masking, so N = 1 is
         * legal. An ungated arm (shared_ungated) fills the gate with 1 instead. */
        if (c.shared_ungated) {
            if (w.sgate) {
                op_sgate = rw(b, RAD_OP(b, "fill",
                                 RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", 1),
                                            RAD_STR("dtype", g.dtype), RAD_F64("value", 1.0)),
                                 RAD_NOWEIGHTS),
                             {}, {w.sgate});
                if (!op_sgate) return RAD_E_INVAL;
            } else if (!separate_fp32_combine) {
                return RAD_E_INVAL;
            }
        } else {
            if (!w.sgate) return RAD_E_INVAL;
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_gate_shexp.weight", l), src.shared_gate));
            w_sgate = decl_w(b, nm.f("blk.%d.ffn_gate_shexp.weight", l), RAD_BF16, {1, g.n_embd},
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
            op_sgate = rw(b, RAD_OP(b, "gemm_nt",
                             RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", 1),
                                        RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(w_sgate)),
                         {w.h.x}, {w.sgate});
            if (!w_sgate || !op_sgate) return RAD_E_INVAL;
        }
    }

    if (separate_fp32_combine) {
        /* BF16 add widens both inputs to FP32, adds, then rounds once to BF16: the same bytes as
         * cast + cast + F32 add + cast. The routed gather's BF16 rounding and the separate TP
         * reductions stay; a local gather cannot fold those reductions. */
        op_combine = rw(b, RAD_OP(b, "add",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                      RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                       {w.moe, w.sout}, {w.h.x});
        if (!op_combine) return RAD_E_INVAL;
    }

    /* ---- The router GEMM and `router_topk_scatter` as one op, plus the shared gate when the
     * layer has one; up to the pair's row bound and the skinny GEMM's decode band. Unresolved, the
     * separate ops run. Declared here, after the gate weight, because it names both weights;
     * declaring late only lengthens its buffers' planned lifetimes, since each is also declared by
     * the op it replaces.
     *
     * Exception: it writes `w.sgate` before `op_sgate`'s declared index, so the planner could lend
     * those bytes to a buffer live in between. That is safe only because the shared arm excluded
     * `w.sgate` from sharing (rad_buf_concurrent); otherwise the fused gate is refused.
     *
     * The parameter list, weights and write set are conditional, so each is an array cut to
     * length. */
    const char* const rg_op = c.f32_router ? "router_gemm_topk_scatter_f32"
                                           : "router_gemm_topk_scatter";
    const char* const rg_dt = c.f32_router ? "f32" : g.dtype;
    if (op_topk_scatter && !w_router_bias && !c.shared_ungated &&
        rad_op_declared(b, rg_op)) {
        router_fused_rows = topk_scatter_rows < kMoeQKTQRouterFusedRows ? topk_scatter_rows
                                                                    : kMoeQKTQRouterFusedRows;
        const bool gate = op_sgate != 0;
        if (gate && !sgate_concurrent) {
            fprintf(stderr, "radiance: layer %d: the fused router writes the shared gate ahead of "
                            "its declared writer, which needs `sgate` out of the sharing pool, "
                            "and it is not\n", l);
            return RAD_E_STATE;
        }
        const RadParam fp[] = {
            RAD_RANGE("M", 1, router_fused_rows), RAD_INT("K", g.n_embd),
            RAD_INT("n_expert", c.n_expert_all), RAD_INT("n_local", c.n_expert),
            RAD_INT("top_k", c.top_k), RAD_INT("norm", c.norm_topk),
            RAD_STR("dtype", rg_dt), RAD_INT("expert_base", c.expert_base),
            RAD_STR("protect", prot_list),
        };
        const int n_fp = (int)(sizeof(fp) / sizeof(fp[0])) - (prot_list ? 0 : 1);
        const rad_weight fw[2] = { w_router, w_sgate };
        op_router_fused = rad_decl_op_optional(b, rg_op, fp, n_fp, fw, gate ? 2 : 1);
        if (op_router_fused) {
            const rad_buf rd[1] = { w.h.x };
            const rad_buf wr[7] = { w.logits, w.ids, w.ew, w.sorted, w.eoff, w.ecnt, w.sgate };
            rad_op_reads (b, op_router_fused, rd, 1);
            rad_op_writes(b, op_router_fused, wr, gate ? 7 : 6);
        }
        router_fused_gate = op_router_fused && gate;
    }

    /* GLM/Bailing sigmoid selection and the sort as one op, plus the ungated shared arm's gate fill.
     * Supports single-group (`router_sigmoid_topk_scatter` / `router_scored_topk_scatter`) and
     * grouped (`n_group > 1`, `router_sigmoid_group_topk_scatter`). Declared here for the reason
     * the fused router above is: it writes `w.sgate` ahead of `op_sgate`'s declared index, which
     * is safe only with `sgate` out of the sharing pool. Its other outputs and its input are also
     * declared by the ops it replaces, so their planned lifetimes cover it. Undeclared or
     * unresolved, the separate ops serve. */
    if (c.sigmoid_router && c.router_fuse && !glm_router.masked()) {
        const bool grouped = c.n_group > 1 && !c.router_score;
        const bool logit_fused = c.router_bias_logit && !grouped && !c.router_score &&
                                 rad_op_declared(b, "nemo_router_sigmoid_topk_scatter");
        const bool stock_logit_fused = c.router_bias_logit && !grouped && !c.router_score &&
                                       !logit_fused;
        const char* const fop = logit_fused    ? "nemo_router_sigmoid_topk_scatter"
                              : grouped        ? "router_sigmoid_group_topk_scatter"
                              : c.router_score ? "router_scored_topk_scatter"
                                               : "router_sigmoid_topk_scatter";
        sigmoid_scatter_rows = (int64_t)c.rows * c.top_k <= kMoeQKTQSortRows
                                   ? c.rows : kMoeQKTQSortRows / c.top_k;
        if (c.router_fuse_rows > 0 && c.router_fuse_rows < sigmoid_scatter_rows)
            sigmoid_scatter_rows = c.router_fuse_rows;
        if (logit_fused && sigmoid_scatter_rows > 64)
            sigmoid_scatter_rows = 64;
        if (sigmoid_scatter_rows < 1)
            sigmoid_scatter_rows = 1;
        const bool gate = op_sgate != 0 && c.shared_ungated && !c.shared_fp32_combine &&
                          !c.shared_one_external;
        if (!c.router_bias_logit || logit_fused || stock_logit_fused) {
            if (!rad_op_declared(b, fop)) {
                if (l == 0) rad_note(b, "no loaded library declares %s; the selection and the sort "
                                        "stay separate launches", fop);
            } else {
                if (gate && !sgate_concurrent) {
                    fprintf(stderr, "radiance: layer %d: the fused selection writes the shared gate "
                                    "ahead of its declared writer, which needs `sgate` out of the "
                                    "sharing pool, and it is not\n", l);
                    return RAD_E_STATE;
                }
                RadParam sp[13] = {
                    RAD_RANGE("M", 1, sigmoid_scatter_rows), RAD_INT("n_expert", c.n_expert_all),
                    RAD_INT("n_local", c.n_expert), RAD_INT("top_k", c.top_k),
                };
                int n_sp = 4;
                if (grouped) {
                    sp[n_sp++] = RAD_INT("n_group", c.n_group);
                    sp[n_sp++] = RAD_INT("topk_group", c.topk_group);
                }
                sp[n_sp++] = RAD_INT("norm", c.norm_topk);
                sp[n_sp++] = RAD_F64("route_scale", c.route_scale);
                sp[n_sp++] = RAD_STR("dtype", "f32");
                sp[n_sp++] = RAD_INT("expert_base", c.expert_base);
                if (!grouped && c.router_score) sp[n_sp++] = RAD_STR("score", c.router_score);
                if (prot_list) sp[n_sp++] = RAD_STR("protect", prot_list);
                if (logit_fused) sp[n_sp++] = RAD_INT("bias_logit", 1);
                else if (stock_logit_fused) sp[n_sp++] = RAD_INT("logit_bias", 1);
                const rad_op hs = rad_decl_op_optional(b, fop, sp, n_sp,
                                                       &glm_router.correction, 1);
                if (hs && rad_op_resolved(b, hs)) {
                    const rad_buf rd[1] = { w.logits };
                    rad_buf wr[7] = { w.ids, w.ew, w.sorted, w.eoff, w.ecnt };
                    int n_wr = 5;
                    if (gate) wr[n_wr++] = w.sgate;
                    if (scatter_inv) wr[n_wr++] = w.inv;
                    rad_op_reads (b, hs, rd, 1);
                    rad_op_writes(b, hs, wr, n_wr);
                    op_sigmoid_scatter = hs;
                }
                sigmoid_scatter_gate = op_sigmoid_scatter && gate;
            }
        }
        op_sigmoid_gemm_scatter = 0;
        sigmoid_gemm_rows = 0;
        const bool has_nemo_sg = rad_op_declared(b, "nemo_router_sigmoid_gemm_topk_scatter") != 0;
        const char* sg_op = has_nemo_sg
                                ? "nemo_router_sigmoid_gemm_topk_scatter"
                                : (glm_router.w_bf16 &&
                                   rad_op_declared(b, "router_sigmoid_gemm_topk_scatter")
                                       ? "router_sigmoid_gemm_topk_scatter"
                                       : nullptr);
        if (!grouped && !c.router_score && !prot_list && !scatter_inv && !gate && sg_op) {
            const int64_t rk = c.router_k ? c.router_k : g.n_embd;
            int64_t smax = std::min<int64_t>(sigmoid_scatter_rows, 64);
            if (smax * c.top_k > 1024) smax = 1024 / c.top_k;
            if (smax >= 1 && (rk % 16) == 0 && c.n_expert_all <= 512 && c.top_k <= 32) {
                RadParam sgp[10] = {
                    RAD_RANGE("M", 1, smax), RAD_INT("K", rk),
                    RAD_INT("n_expert", c.n_expert_all), RAD_INT("n_local", c.n_expert),
                    RAD_INT("top_k", c.top_k), RAD_INT("norm", c.norm_topk),
                    RAD_F64("route_scale", c.route_scale),
                    RAD_STR("dtype", g.dtype),
                    RAD_INT("expert_base", c.expert_base),
                };
                int n_sgp = 9;
                if (has_nemo_sg && c.router_bias_logit)
                    sgp[n_sgp++] = RAD_INT("bias_logit", 1);
                else if (!has_nemo_sg && c.router_bias_logit)
                    sgp[n_sgp++] = RAD_INT("logit_bias", 1);
                const rad_weight sgw[2] = { glm_router.projection, glm_router.correction };
                const rad_op hsg = rad_decl_op_optional(b, sg_op, sgp, n_sgp, sgw, 2);
                if (hsg && rad_op_resolved(b, hsg)) {
                    const rad_buf rd[1] = { w.route ? w.route : w.h.x };
                    const rad_buf wr[6] = { w.logits, w.ids, w.ew, w.sorted, w.eoff, w.ecnt };
                    rad_op_reads (b, hsg, rd, 1);
                    rad_op_writes(b, hsg, wr, 6);
                    op_sigmoid_gemm_scatter = hsg;
                    sigmoid_gemm_rows = smax;
                }
            }
        }
        op_sigmoid_group_gemm_scatter = 0;
        sigmoid_group_gemm_rows = 0;
        sigmoid_group_gemm_gate = false;
        if (grouped && !c.router_bias_logit && !c.router_score &&
            rad_op_declared(b, "bailing_router_sigmoid_gemm_group_topk_scatter")) {
            const int64_t rk = c.router_k ? c.router_k : g.n_embd;
            int64_t smax = std::min<int64_t>(sigmoid_scatter_rows, kMoeQKTQRouterFusedRows);
            if (smax * c.top_k > kMoeQKTQSortRows) smax = kMoeQKTQSortRows / c.top_k;
            const int64_t gs = c.n_group > 0 ? (c.n_expert_all / c.n_group) : 0;
            const bool shape_ok = smax >= 1 && rk >= 16 && (rk % 16) == 0 &&
                                  c.n_expert_all >= 2 && c.n_expert_all <= 512 &&
                                  c.top_k >= 1 && c.top_k <= 32 &&
                                  c.n_group >= 1 && c.n_group <= 32 &&
                                  (c.n_expert_all % c.n_group) == 0 && gs >= 2 &&
                                  c.topk_group >= 1 && c.topk_group <= c.n_group &&
                                  c.top_k <= c.topk_group * gs &&
                                  !std::strcmp(g.dtype, "bf16");
            if (shape_ok) {
                if (gate && !sgate_concurrent) {
                    fprintf(stderr, "radiance: layer %d: the fused grouped router writes the "
                                    "shared gate ahead of its declared writer, which needs "
                                    "`sgate` out of the sharing pool, and it is not\n", l);
                    return RAD_E_STATE;
                }
                RadParam sgp[12] = {
                    RAD_RANGE("M", 1, smax),
                    RAD_INT("K", rk),
                    RAD_INT("n_expert", c.n_expert_all),
                    RAD_INT("n_local", c.n_expert),
                    RAD_INT("top_k", c.top_k),
                    RAD_INT("n_group", c.n_group),
                    RAD_INT("topk_group", c.topk_group),
                    RAD_INT("norm", c.norm_topk),
                    RAD_F64("route_scale", c.route_scale),
                    RAD_STR("dtype", g.dtype),
                    RAD_INT("expert_base", c.expert_base),
                };
                int n_sgp = 11;
                if (prot_list) sgp[n_sgp++] = RAD_STR("protect", prot_list);
                const rad_weight sgw[2] = { glm_router.projection, glm_router.correction };
                const int n_sgw = glm_router.correction ? 2 : 1;
                const rad_op hsg = rad_decl_op_optional(
                    b, "bailing_router_sigmoid_gemm_group_topk_scatter", sgp, n_sgp, sgw, n_sgw);
                if (hsg && rad_op_resolved(b, hsg)) {
                    const rad_buf rd[1] = { w.route ? w.route : w.h.x };
                    rad_buf wr[8] = { w.logits, w.ids, w.ew, w.sorted, w.eoff, w.ecnt };
                    int n_wr = 6;
                    if (gate) wr[n_wr++] = w.sgate;
                    if (scatter_inv) wr[n_wr++] = w.inv;
                    rad_op_reads (b, hsg, rd, 1);
                    rad_op_writes(b, hsg, wr, n_wr);
                    op_sigmoid_group_gemm_scatter = hsg;
                    sigmoid_group_gemm_rows = smax;
                    sigmoid_group_gemm_gate = gate;
                }
            }
        }
    }

    if (g.world > 1 && !c.no_reduce) {
        const auto all_reduce = [&](const char* dtype, rad_buf buffer) {
            return decl_all_reduce(b, g, buffer, g.n_embd, g.max_tok, dtype);
        };
        if (separate_fp32_combine) {
            /* Each arm is a tensor-parallel partial. Reduce the BF16 arm outputs independently,
             * then perform HYV3's shared+routed addition in F32 before the final BF16 cast. */
            op_moe_ar = all_reduce(g.dtype, w.moe);
            op_shared_ar = all_reduce(g.dtype, w.sout);
        } else {
            op_ar = all_reduce(g.dtype, w.h.x);
        }
    }
    /* The same collective for a caller that runs it beside other work (issue_ar, a pipelined
     * prefill): at `overlap` 1 it gets the rows that hold fewer CUs while waiting on the link. */
    if (g.world > 1 && !c.no_reduce && ar_overlap > 0)
        op_ar_ov = decl_all_reduce_overlap(b, g, w.h.x, ar_overlap);

    if (add_out) {
        op_add = rw(b, RAD_OP(b, "add",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.x, w.h.x}, {w.x});
        if (!op_add) return RAD_E_INVAL;
    }
    if (g.world > 1 && !c.no_reduce &&
        (separate_fp32_combine ? (!op_moe_ar || !op_shared_ar) : !op_ar))
        return RAD_E_INVAL;

    /* The layer as the prefetch sees it, indexed by what the router ranks (model expert number,
     * or place + expert_base when experts were relabelled by rate). A plain sigmoid router
     * (no named score, no groups, GlmRouter's projection in bf16 or f32 and its correction) is
     * ranked as sigmoid + correction. Supports both standard FP8/MXFP4 experts and KTQ-v1 experts. */
    const bool xp_sig = c.sigmoid_router && !c.router_score && c.n_group <= 1 &&
                        glm_router.projection && !glm_router.correction_vl_w;
    const bool xp_ktq = c.expert_ktqi && ktq_bank.ncls > 0 &&
                        ktq_bank.gu[0].size() == (size_t)n_reg &&
                        ktq_bank.gu[1].size() == (size_t)n_reg &&
                        ktq_bank.dn[0].size() == (size_t)n_reg &&
                        ktq_bank.dn[1].size() == (size_t)n_reg;
    const bool xp_std = !act_bf16() && !c.expert_ktqi &&
                        w_gu.size() >= (size_t)n_reg && w_gus.size() >= (size_t)n_reg &&
                        w_dn.size() >= (size_t)n_reg && w_dns.size() >= (size_t)n_reg;
    if ((!c.sigmoid_router || xp_sig) && !c.ext_router && (xp_std || xp_ktq) &&
        c.n_expert_all > 0 && n_reg > 0) {
        const int64_t na = c.n_expert_all;
        xp_parts.assign((size_t)(na * 4), 0);
        xp_count_at.assign((size_t)na, -1);
        if (xp_ktq) {
            const int ncls = ktq_bank.ncls;
            size_t pos = 0;
            for (const KtqiMoeBank::Cohort& co : ktq_bank.cohorts) {
                for (int q = 0; q < ncls; ++q) {
                    for (int64_t j = q; j < co.len; j += ncls) {
                        const int64_t s = co.base + j;
                        const int64_t e = label_ids.empty() ? c.expert_base + reg[(size_t)s]
                                                            : c.expert_base + s;
                        if (e >= 0 && e < na && pos < (size_t)n_reg) {
                            xp_parts[(size_t)(e * 4 + 0)] = ktq_bank.gu[0][pos];
                            xp_parts[(size_t)(e * 4 + 1)] = ktq_bank.gu[1][pos];
                            xp_parts[(size_t)(e * 4 + 2)] = ktq_bank.dn[0][pos];
                            xp_parts[(size_t)(e * 4 + 3)] = ktq_bank.dn[1][pos];
                            xp_count_at[(size_t)e] = (int32_t)s;
                        }
                        ++pos;
                    }
                }
            }
        } else {
            for (int64_t s = 0; s < n_reg; ++s) {
                const int64_t e = label_ids.empty() ? c.expert_base + reg[(size_t)s]
                                                    : c.expert_base + s;
                if (e < 0 || e >= na) continue;
                xp_parts[(size_t)(e * 4 + 0)] = w_gu[(size_t)s];
                xp_parts[(size_t)(e * 4 + 1)] = w_gus[(size_t)s];
                xp_parts[(size_t)(e * 4 + 2)] = w_dn[(size_t)s];
                xp_parts[(size_t)(e * 4 + 3)] = w_dns[(size_t)s];
                xp_count_at[(size_t)e] = (int32_t)s;
            }
        }
        xp.layer = layer;
        xp.router = w_router;
        xp.sigmoid = xp_sig ? 1 : 0;
        xp.router_f32 = xp_sig && !glm_router.w_bf16 ? 1 : 0;
        xp.score_bias = xp_sig ? glm_router.correction : 0;
        xp.n_expert = na;
        xp.top_k = c.top_k;
        xp.n_parts = 4;
        xp.parts = xp_parts.data();
        xp.count_at = xp_count_at.data();
    }
    return RAD_OK;
}

/* ---- KTQ experts (expert_ktqi): plugins/ktqi's routed-expert ops over this rank's experts, the ktqi record
 * under the same op names AND the same schema as expert_ktqi (the rows apart by their constraints: the format's
 * rate in the dtype slot, codebook mad, a_rot = 0 -- a stock dtype value is refused by name).
 *
 * Each rank holds either whole experts (expert parallel, ep = (n_expert != n_expert_all), RAD_SHARD_NONE) or an
 * even width shard of every expert (ep == false, F = F_all / world, F % 128 == 0): gate_up [2 * F, D] (or up
 * [F, D]) and down [D, F], in two parity tables (expert e at entry e / 2 of class e % 2). One run a plane --
 * gate_up's record, suh, suh.1, svh; down's record, suh, svh -- each declared as the even experts then the odd ones,
 * so a (plane, class) table is RAD_WTAB(run[q * ne / 2], ne / 2). gate_up reads the bf16 normed input (one row a
 * token) and writes f16 h already rotated for down (h_rot 1, with down's suh run as its dn_suh table); down reads h
 * in the scatter's order and writes the bf16 `edn` rows the gather sums. The silu(gate) * up and the swiglu_limit
 * clamp are the op's (the shared stock schema's `limit` slot, gate_up only).
 *
 * Stock Radiance loader and tiering behavior for width-sharded views (RAD_ACCESS_CONDITIONAL +
 * RAD_SHARD_ROW / RAD_SHARD_COL):
 *   1. Single-plane decl_view declarations slice cleanly in share.cpp in element units: gate_up record and svh
 *      use RAD_SHARD_ROW with 2 row_parts ({F/16, F/16} and {F, F} when !ep && world > 1) so each half slices
 *      evenly by rank; ungated up record and svh use RAD_SHARD_ROW; down record and suh use RAD_SHARD_COL;
 *      gate_up suh/suh.1 and down svh stay RAD_SHARD_NONE. F % 128 == 0 keeps F / 16 and ktqi_row_words(F, m)
 *      exact across ranks.
 *   2. In planner.cpp, Tier::VRAM (Site::Device) and Tier::HostPinned (Site::DeviceZeroCopy via host-pool-mib)
 *      work with expert-profile and expert-pin-top on width-sharded views. Because every rank owns all
 *      n_expert_all experts at 1/world width, grp_expert_slot(l, e, proj) maps 1:1 to global (layer, expert)
 *      on all ranks and matches route_report's n_expert_all counts.
 *   3. weight_file_direct() in planner.cpp returns false for sharded weights at world > 1 (and for non-identity
 *      ktqi records), so Tier::SSD (--weights-disk-tier) stays unsupported, the same as EP. */
inline int MoeQKTQ::declare_ktqi(RadBuilder* b, Names& nm, int l, const std::vector<int64_t>& reg) {
    const bool ep = c.n_expert != c.n_expert_all;
    const bool mod4 = c.ff_hi4[0] > 0;
    if (c.ff_hi[0] > 0 && !mod4) {
        fprintf(stderr, "radiance: layer %d's KTQ experts require even width shards, whole experts, "
                        "or four classes by mod 4 (Config::ff_lo4)\n", l);
        return RAD_E_UNSUPPORTED;
    }
    if (c.calib || c.expert_rot || c.expert_w4) {
        fprintf(stderr, "radiance: layer %d: KTQ experts take no calibration tap or "
                        "rotated/four-bit form\n", l);
        return RAD_E_UNSUPPORTED;
    }
    b_xih = decl_b(b, nm.f("blk.%d.moe_ktqi_h", l), RAD_F16, {c.rows * c.top_k, c.n_ff_exp});
    if (!b_xih) return RAD_E_INVAL;
    ktq_up_mod4 = false;
    const int rc = (mod4 && c.ungated)
        ? declare_ktqi_up_mod4(b, nm, l, reg)
        : mod4
        ? ktq_bank.declare_mod4(
            b, nm, l, n_reg, c.top_k, c.rows, g.n_embd, c.ff_lo4, c.ff_hi4,
            c.swiglu_limit, c.glu, [this, &reg](int64_t s) { return gid(reg[(size_t)s]); },
            w.h.x, w.sorted, w.eoff, b_xih, w.edn)
        : ktq_bank.declare(
            b, nm, l, g.world, ep, n_reg, c.top_k, c.rows, g.n_embd, c.n_ff_exp, c.ungated != 0,
            c.ungated ? c.relu2_limit : c.swiglu_limit, c.glu, [this, &reg](int64_t s) { return gid(reg[(size_t)s]); }, w.h.x,
            w.sorted, w.eoff, b_xih, w.edn);
    if (rc != RAD_OK) return rc;
    op_gu = ktq_bank.op_gu;
    op_dn = ktq_bank.op_dn;
    return RAD_OK;
}

/* Four-class (e mod 4) ungated KTQ up + down (`moe_ktq_up_mod4` / `moe_ktq_down_mod4`). */
inline int MoeQKTQ::declare_ktqi_up_mod4(RadBuilder* b, Names& nm, int l,
                                         const std::vector<int64_t>& reg) {
    if (!rad_op_declared(b, "moe_ktq_up_mod4") || !rad_op_declared(b, KTQI_OP_MOE_DN4)) {
        fprintf(stderr, "radiance: layer %d: ungated 4-class KTQ experts require "
                        "moe_ktq_up_mod4 and %s\n", l, KTQI_OP_MOE_DN4);
        return RAD_E_UNSUPPORTED;
    }
    const int64_t D = g.n_embd;
    if (n_reg < 4 || (ktq_bank.cohorts.size() <= 1 && (n_reg % 4))) return RAD_E_INVAL;
    const int crc = ktq_bank.ensure_cohorts(l, n_reg);
    if (crc != RAD_OK) return crc;
    for (const KtqiMoeBank::Cohort& co : ktq_bank.cohorts)
        if (co.len < 4) return RAD_E_INVAL;
    if (c.top_k < 1 || c.rows < 1 || D < 128 || (D % 128)) return RAD_E_SHAPE;
    int64_t wq[4] = { 0, 0, 0, 0 };
    for (int q = 0; q < 4; ++q) {
        wq[q] = c.ff_hi4[q] - c.ff_lo4[q];
        if (c.ff_lo4[q] < 0 || wq[q] < 128 || (c.ff_lo4[q] % 128) || (wq[q] % 128))
            return RAD_E_SHAPE;
    }
    auto gid_fn = [this, &reg](int64_t s) { return gid(reg[(size_t)s]); };
    ktq_bank.ncls = 4;
    static const char* const kRole[3] = { "record", "suh", "svh" };
    for (int proj = 0; proj < 2; ++proj) {
        const char* stem = proj == 0 ? "ffn_up_exps" : "ffn_down_exps";
        for (int p = 0; p < 3; ++p) {
            const char* role = kRole[p];
            const bool rec = p == 0;
            const bool per_row = std::strcmp(role, "svh") == 0;
            const bool cut = proj == 0 ? (rec || per_row) : !per_row;
            const int shard = !cut ? RAD_SHARD_NONE : (proj == 0 ? RAD_SHARD_ROW : RAD_SHARD_COL);
            std::vector<rad_weight>& run = proj == 0 ? ktq_bank.gu[p] : ktq_bank.dn[p];
            run.clear();
            run.reserve((size_t)n_reg);
            for (const KtqiMoeBank::Cohort& co : ktq_bank.cohorts) {
                for (int q = 0; q < 4; ++q) {
                    const int64_t R = proj == 0 ? wq[q] : D;
                    const int64_t C = proj == 0 ? D : wq[q];
                    const int64_t r_dim = rec ? R / 16 : per_row ? R : 1;
                    const int64_t c_dim = rec ? ktqi_row_words(C, co.m[proj]) : per_row ? 1 : C;
                    const int64_t sp_lo = !cut ? 0
                                        : proj == 0 ? (rec ? c.ff_lo4[q] / 16 : c.ff_lo4[q])
                                                    : (rec ? ktqi_row_words(c.ff_lo4[q], co.m[1]) : c.ff_lo4[q]);
                    const int64_t sp_hi = !cut ? 0
                                        : proj == 0 ? (rec ? c.ff_hi4[q] / 16 : c.ff_hi4[q])
                                                    : (rec ? ktqi_row_words(c.ff_hi4[q], co.m[1]) : c.ff_hi4[q]);
                    for (int64_t j = q; j < co.len; j += 4) {
                        const int64_t e = co.base + j;
                        const long long ge = (long long)gid_fn(e);
                        const std::string weight = nm.f("blk.%d.%s.%lld.weight", l, stem, ge);
                        const rad_weight h = decl_view(
                            b, nm.f("blk.%d.%s.%lld.weight.%s", l, stem, ge, role),
                            weight.c_str(), role, rec ? (uint32_t)RAD_U32 : (uint32_t)RAD_F16,
                            { r_dim, c_dim }, RAD_ACCESS_CONDITIONAL, shard,
                            grp_expert_slot(l, (int)e, proj), nullptr, 0);
                        if (!h) return RAD_E_INVAL;
                        if (cut) RAD_ARCH_TRY(rad_weight_shard_span(b, h, sp_lo, sp_hi));
                        run.push_back(h);
                    }
                }
            }
        }
    }
    std::vector<rad_weight> tab;
    auto tables_u4 = [&](const KtqiMoeBank::Cohort& co, bool first_proj) {
        tab.clear();
        /* Keep dn[1] in rad_decl_op() for schema WTAB alignment even when co.h_rot == 0. */
        const int n_t = first_proj ? 4 : 3;
        int64_t off_q = 0;
        for (int q = 0; q < 4; ++q) {
            const int64_t nq = ktqi_moe_class_entries(co.len, 4, q);
            for (int t = 0; t < n_t; ++t) {
                const std::vector<rad_weight>& run =
                    first_proj ? (t < 3 ? ktq_bank.gu[t] : ktq_bank.dn[1]) : ktq_bank.dn[t];
                for (int64_t i = 0; i < nq; ++i)
                    tab.push_back(run[(size_t)(co.base + off_q + i)]);
            }
            off_q += nq;
        }
    };
    for (KtqiMoeBank::Cohort& co : ktq_bank.cohorts) {
        tables_u4(co, true);
        std::vector<RadParam> gp = {
            RAD_RANGE("M", 1, c.rows), RAD_INT("N", wq[0]), RAD_INT("K", D),
            RAD_INT("n_expert", co.len), RAD_INT("top_k", c.top_k),
            RAD_STR("dtype", co.rate[0]), RAD_STR("codebook", co.cb[0]),
            RAD_INT("N_1", wq[1]), RAD_INT("K_1", D),
            RAD_INT("N_2", wq[2]), RAD_INT("K_2", D),
            RAD_INT("N_3", wq[3]), RAD_INT("K_3", D),
            RAD_INT("h_rot", co.h_rot), RAD_STR("act", "relu2")
        };
        if (c.relu2_limit > 0.0) gp.push_back(RAD_F64("limit", c.relu2_limit));
        const rad_op hu = rad_decl_op_optional(b, "moe_ktq_up_mod4", gp.data(), (int)gp.size(),
                                               tab.data(), (int)tab.size());
        if (!hu || !rad_op_resolved(b, hu)) return RAD_E_UNSUPPORTED;
        co.op_gu = rw(b, hu, { w.h.x, w.sorted, w.eoff }, { b_xih });
        if (!co.op_gu) return RAD_E_INVAL;
    }
    for (KtqiMoeBank::Cohort& co : ktq_bank.cohorts) {
        tables_u4(co, false);
        std::vector<RadParam> dp = {
            RAD_RANGE("M", 1, c.rows), RAD_INT("N", D), RAD_INT("K", wq[0]),
            RAD_INT("n_expert", co.len), RAD_INT("top_k", c.top_k),
            RAD_STR("dtype", co.rate[1]), RAD_STR("codebook", co.cb[1]),
            RAD_INT("N_1", D), RAD_INT("K_1", wq[1]),
            RAD_INT("N_2", D), RAD_INT("K_2", wq[2]),
            RAD_INT("N_3", D), RAD_INT("K_3", wq[3]),
            RAD_INT("h_rot", co.h_rot)
        };
        co.op_dn = rw(b, rad_decl_op(b, KTQI_OP_MOE_DN4, dp.data(), (int)dp.size(),
                                     tab.data(), (int)tab.size()),
                      { b_xih, w.sorted, w.eoff }, { w.edn });
        if (!co.op_dn) return RAD_E_INVAL;
    }
    ktq_bank.op_gu = ktq_bank.cohorts[0].op_gu;
    ktq_bank.op_dn = ktq_bank.cohorts[0].op_dn;
    ktq_up_mod4 = true;
    return RAD_OK;
}

inline void MoeQKTQ::issue_ktqi_up_mod4(RadCtx* c_, rad_op op_h, int64_t rows, RadOperand in,
                                        RadOperand out) const {
    auto emit_one = [&](rad_op oh, int64_t base, int64_t len, int h_rot, const RadOperand& off_opd) {
        RadOperand opd[20];
        for (RadOperand& o : opd) o = RAD_NONE;
        opd[0] = in;
        opd[5] = brows(w.sorted, rows * c.top_k);
        opd[6] = off_opd;
        opd[19] = out;
        static const int cls_base[4] = { 1, 7, 11, 15 };
        const int n_t = h_rot ? 4 : 3;
        int64_t off_q = 0;
        for (int q = 0; q < 4; ++q) {
            const int64_t nq = ktqi_moe_class_entries(len, 4, q);
            for (int t = 0; t < n_t; ++t) {
                const std::vector<rad_weight>& run =
                    t < 3 ? ktq_bank.gu[t] : ktq_bank.dn[1];
                opd[cls_base[q] + t] = RAD_WTAB(run[(size_t)(base + off_q)], nq);
            }
            off_q += nq;
        }
        rad_issue(c_, oh, opd, 20, rows);
    };
    if (ktq_bank.cohorts.size() <= 1) {
        const int h_rot = !ktq_bank.cohorts.empty() ? ktq_bank.cohorts[0].h_rot : 1;
        emit_one(op_h, 0, n_reg, h_rot, brows(w.eoff, n_reg + 1));
        return;
    }
    for (const KtqiMoeBank::Cohort& co : ktq_bank.cohorts)
        emit_one(co.op_gu, co.base, co.len, co.h_rot, brow_slice(w.eoff, co.base, co.len + 1, 1));
}

/* One KTQ op over this rank's tables, each operand where ktqi_moe_positions() puts it. */
inline void MoeQKTQ::issue_ktqi(RadCtx* c_, rad_op op_h, int op, int64_t rows, RadOperand in,
                               RadOperand out) const {
    if (ktq_up_mod4 && op == KTQI_MOE_UP) {
        issue_ktqi_up_mod4(c_, op_h, rows, in, out);
        return;
    }
    ktq_bank.issue(c_, op_h, op, n_reg, c.top_k, rows, in, w.sorted, w.eoff, out);
}

/* Ragged-KTQ-v1 experts (expert_ragged): 1..8 disjoint whole-expert U32/U8 chunk blobs per
 * projection (`blk.<l>.ffn_{up,down}_exps.rk.<gc>`), with 3D shape `[m, chunk_max_W/128, slice]`.
 * Each rank maps and declares only its owned chunks `[rk_chunk_base, rk_chunk_base + rk_n_chunks)`
 * with RAD_SHARD_NONE, and never maps uncompacted per-expert weights. */
inline int MoeQKTQ::declare_ragged(RadBuilder* b, Names& nm, int l) {
    if (!c.ungated || c.calib || c.expert_rot || c.expert_w4 || c.ff_hi[0] > 0 || c.ff_hi4[0] > 0) {
        fprintf(stderr, "radiance: layer %d: ragged KTQ experts require ungated whole-expert EP "
                        "without calibration or width splitting\n", l);
        return RAD_E_UNSUPPORTED;
    }
    if (c.rk_n_chunks < 1 || c.rk_n_chunks > 8 || c.rk_chunk_exp < 1 ||
        c.rk_chunk_base < 0 || c.n_expert > c.rk_n_chunks * c.rk_chunk_exp ||
        (g.n_embd % 128) != 0) {
        fprintf(stderr, "radiance: layer %d: invalid ragged chunk geometry "
                        "(n_chunks=%lld chunk_exp=%lld n_expert=%lld n_embd=%lld)\n",
                l, (long long)c.rk_n_chunks, (long long)c.rk_chunk_exp,
                (long long)c.n_expert, (long long)g.n_embd);
        return RAD_E_SHAPE;
    }
    if (!rad_op_declared(b, KTQI_OP_MOE_UP_RK) || !rad_op_declared(b, KTQI_OP_MOE_DN_RK)) {
        fprintf(stderr, "radiance: layer %d: ragged KTQ experts require %s and %s "
                        "(load updated ktqi plugin)\n", l, KTQI_OP_MOE_UP_RK, KTQI_OP_MOE_DN_RK);
        return RAD_E_UNSUPPORTED;
    }

    const int64_t nc = c.rk_n_chunks;
    w_rk_up.assign((size_t)nc, 0);
    w_rk_dn.assign((size_t)nc, 0);
    rk_max_W_layer = 0;
    rk_m_up = 0;
    rk_m_dn = 0;

    for (int64_t ci = 0; ci < nc; ++ci) {
        const long long gc = (long long)(c.rk_chunk_base + ci);
        const char* up_decl = nm.f("blk.%d.ffn_up_exps.rk.%lld", l, gc);
        const char* dn_decl = nm.f("blk.%d.ffn_down_exps.rk.%lld", l, gc);
        const char* up_src  = nm.ckpt("blk.%d.ffn_up_exps.rk.%lld", l, gc);
        const char* dn_src  = nm.ckpt("blk.%d.ffn_down_exps.rk.%lld", l, gc);
        if (!(ci == 0 && c.rk_chunk0_mapped))
            RAD_ARCH_TRY(map_copy(b, up_decl, up_src));
        RAD_ARCH_TRY(map_copy(b, dn_decl, dn_src));

        RadEncoding eu{}, ed{};
        int64_t su[RAD_MAX_RANK]{}, sd[RAD_MAX_RANK]{};
        uint32_t ru = 0, rd = 0;
        if (rad_weight_encoding(b, up_decl, &eu, su, &ru) != RAD_OK ||
            rad_weight_encoding(b, dn_decl, &ed, sd, &rd) != RAD_OK) {
            fprintf(stderr, "radiance: layer %d: missing ragged chunk '%s' or '%s'\n",
                    l, up_decl, dn_decl);
            return RAD_E_NOTFOUND;
        }
        const bool eu_ok = rad_enc_is(&eu, "plain") && eu.n_planes == 1 &&
                           (eu.plane[0].dtype == RAD_U32 || eu.plane[0].dtype == RAD_U8) && ru == 3;
        const bool ed_ok = rad_enc_is(&ed, "plain") && ed.n_planes == 1 &&
                           (ed.plane[0].dtype == RAD_U32 || ed.plane[0].dtype == RAD_U8) && rd == 3;
        if (!eu_ok || !ed_ok) {
            fprintf(stderr, "radiance: layer %d: ragged chunk '%s' / '%s' must be plain 3D U32 or U8\n",
                    l, up_decl, dn_decl);
            return RAD_E_DTYPE;
        }
        if (!ktqi_rate_ok((int)su[0]) || !ktqi_rate_ok((int)sd[0]) ||
            su[1] < 1 || sd[1] < 1 || su[2] < 1 || sd[2] < 1) {
            fprintf(stderr, "radiance: layer %d: invalid ragged chunk shape [%lld,%lld,%lld] / [%lld,%lld,%lld]\n",
                    l, (long long)su[0], (long long)su[1], (long long)su[2],
                    (long long)sd[0], (long long)sd[1], (long long)sd[2]);
            return RAD_E_SHAPE;
        }
        if (ci == 0) {
            rk_m_up = (int)su[0];
            rk_m_dn = (int)sd[0];
        } else if ((int)su[0] != rk_m_up || (int)sd[0] != rk_m_dn) {
            fprintf(stderr, "radiance: layer %d: ragged chunks disagree on rate "
                            "(chunk %lld: %d/%d vs chunk 0: %d/%d)\n",
                    l, gc, (int)su[0], (int)sd[0], rk_m_up, rk_m_dn);
            return RAD_E_DTYPE;
        }
        const int64_t cw = (su[1] > sd[1] ? su[1] : sd[1]) * 128;
        if (cw > rk_max_W_layer) rk_max_W_layer = cw;

        w_rk_up[(size_t)ci] = decl_w(b, up_decl, eu.plane[0].dtype, {su[0], su[1], su[2]},
                                     RAD_ACCESS_CONDITIONAL, RAD_SHARD_NONE, grp_layer(l));
        w_rk_dn[(size_t)ci] = decl_w(b, dn_decl, ed.plane[0].dtype, {sd[0], sd[1], sd[2]},
                                     RAD_ACCESS_CONDITIONAL, RAD_SHARD_NONE, grp_layer(l));
        if (!w_rk_up[(size_t)ci] || !w_rk_dn[(size_t)ci]) return RAD_E_INVAL;
    }

    b_xih = decl_b(b, nm.f("blk.%d.moe_rk_h", l), RAD_F16, {c.rows * c.top_k, rk_max_W_layer});
    if (!b_xih) return RAD_E_INVAL;

    char dt_up[16] = {}, dt_dn[16] = {};
    ktqi_rate_str(rk_m_up, dt_up);
    ktqi_rate_str(rk_m_dn, dt_dn);

    /* Interleaved chunk weights match KTQI_UPRK_UP(ci), KTQI_UPRK_DN(ci) 1:1 for nc in 1..8. */
    std::vector<rad_weight> wu;
    wu.reserve((size_t)(2 * nc));
    for (int64_t ci = 0; ci < nc; ++ci) {
        wu.push_back(w_rk_up[(size_t)ci]);
        wu.push_back(w_rk_dn[(size_t)ci]);
    }
    std::vector<RadParam> pu = {
        RAD_RANGE("M", 1, c.rows),
        RAD_INT("N", rk_max_W_layer),
        RAD_INT("K", g.n_embd),
        RAD_INT("n_expert", c.n_expert),
        RAD_INT("top_k", c.top_k),
        RAD_INT("chunk_exp", c.rk_chunk_exp),
        RAD_STR("dtype", dt_up),
        RAD_STR("codebook", "mad"),
        RAD_INT("h_rot", 1),
        RAD_STR("act", "relu2"),
    };
    if (c.relu2_limit > 0.0) pu.push_back(RAD_F64("limit", c.relu2_limit));
    op_gu = rw(b, rad_decl_op(b, KTQI_OP_MOE_UP_RK, pu.data(), (int)pu.size(),
                              wu.data(), (int)wu.size()),
               {w.h.x, w.sorted, w.eoff}, {b_xih});
    if (!op_gu) return RAD_E_INVAL;

    const RadParam pd[] = {
        RAD_RANGE("M", 1, c.rows),
        RAD_INT("N", g.n_embd),
        RAD_INT("K", rk_max_W_layer),
        RAD_INT("n_expert", c.n_expert),
        RAD_INT("top_k", c.top_k),
        RAD_INT("chunk_exp", c.rk_chunk_exp),
        RAD_STR("dtype", dt_dn),
        RAD_STR("codebook", "mad"),
        RAD_INT("h_rot", 1),
    };
    op_dn = rw(b, rad_decl_op(b, KTQI_OP_MOE_DN_RK, pd, (int)(sizeof pd / sizeof *pd),
                              w_rk_dn.data(), (int)w_rk_dn.size()),
               {b_xih, w.sorted, w.eoff}, {w.edn});
    if (!op_dn) return RAD_E_INVAL;
    return RAD_OK;
}

inline void MoeQKTQ::issue_ragged(RadCtx* c_, rad_op op_h, int op, int64_t rows, RadOperand in,
                                  RadOperand out) const {
    const int64_t ne = c.n_expert, k = c.top_k;
    const int64_t nc = (int64_t)w_rk_up.size();
    if (op == KTQI_MOE_UP_RK) {
        RadOperand o[KTQI_UPRK_N_OPD];
        for (int i = 0; i < KTQI_UPRK_N_OPD; ++i) o[i] = RAD_NONE;
        o[KTQI_UPRK_A]      = in;
        o[KTQI_UPRK_SORTED] = brows(w.sorted, rows * k);
        o[KTQI_UPRK_OFFSET] = brows(w.eoff, ne + 1);
        for (int64_t ci = 0; ci < nc; ++ci) {
            o[KTQI_UPRK_UP(ci)] = RAD_W(w_rk_up[(size_t)ci]);
            o[KTQI_UPRK_DN(ci)] = RAD_W(w_rk_dn[(size_t)ci]);
        }
        o[KTQI_UPRK_H] = out;
        rad_issue(c_, op_h, o, KTQI_UPRK_N_OPD, rows);
    } else {
        RadOperand o[KTQI_DNRK_N_OPD];
        for (int i = 0; i < KTQI_DNRK_N_OPD; ++i) o[i] = RAD_NONE;
        o[KTQI_DNRK_H]      = in;
        o[KTQI_DNRK_SORTED] = brows(w.sorted, rows * k);
        o[KTQI_DNRK_OFFSET] = brows(w.eoff, ne + 1);
        for (int64_t ci = 0; ci < nc; ++ci)
            o[KTQI_DNRK_DN0 + ci] = RAD_W(w_rk_dn[(size_t)ci]);
        o[KTQI_DNRK_Y] = out;
        rad_issue(c_, op_h, o, KTQI_DNRK_N_OPD, rows);
    }
}

/* The shared arm's first stage: its one-column gate and its gate_up over the normed input. Its
 * buffers are step-tall, so the pass offset applies as in an MlpQ slice. */
inline void MoeQKTQ::shared_up(RadCtx* c_, int64_t T, int64_t r0, int64_t rows,
                              bool gate_done) const {
    /* `gate_done`: the fused router already wrote this pass's gate. A separate FP32 combine
     * reads no ones plane. At TP1 an ungated folded gather does, unless the caller prepared the
     * whole step's ones plane once (shared_one_external). */
    if (!gate_done && c.shared_ungated) {
        if (gfold && !c.shared_one_external && op_sgate)
            RAD_ISSUE_N(c_, op_sgate, rows, brow_slice(w.sgate, r0, rows, 1));
    } else if (!gate_done && op_sgate) {
        RAD_ISSUE_N(c_, op_sgate, rows, brow_slice(w.h.x, r0, rows, g.n_embd), RAD_W(w_sgate),
                    brow_slice(w.sgate, r0, rows, 1));
    }
    if (op_sh_gated && rows <= sh_gated_rows)
        RAD_ISSUE_N(c_, op_sh_gated, rows, brow_slice(w.h.cq(), r0, rows, g.n_embd),
                    brow_slice(w.h.cs(), r0, rows, g.n_embd / RAD_SCALE_GROUP), RAD_W(sh_gate_up.w),
                    RAD_W(sh_gate_up.ws), brow_slice(w.sff.cq(), r0, rows, c.n_ff_shared),
                    brow_slice(w.sff.cs(), r0, rows, c.n_ff_shared / RAD_SCALE_GROUP),
                    gq_sh.want_x ? brow_slice(w.sff.x, r0, rows, c.n_ff_shared) : RAD_NONE);
    else if (sh_gu_ktq) {
        /* w.aq_in stores step-wide rows from offset 0, so only a single-pass step can read it here. */
        const KtqAq* aq_gu = (r0 == 0 && rows == T && sh_gu_uses_aq_in && w.aq_in &&
                              w.aq_in->takes(rows)) ? w.aq_in : nullptr;
        const KtqNtPrep* prep_gu = aq_gu ? nullptr : prep_sh_gu.issue_rows(c_, r0, rows);
        i8_sh_gu.issue_rows(c_, r0, rows);
        issue_ktq_proj_rows(c_, op_sh_gu, rows, r0, wt_sh_gu, w.h.x, g.n_embd, w.sgu,
                            2 * c.n_ff_shared, aq_gu, -1, prep_gu);
    }
    else
        sh_gate_up.step(c_, w.h, w.sgu, T, r0, rows);
}

inline void MoeQKTQ::route(RadCtx* c_, int64_t r0, int64_t rows, const int32_t* vl_mask) const {
    /* `ne` is this rank's expert count, `ne_all` the model's: logits and top-k are model-wide,
     * the scatter's outputs are this rank's slice. */
    const int64_t ne = c.n_expert, ne_all = c.n_expert_all, k = c.top_k;
    /* Predict the next routed layer's experts from this router's input, on the compute stream
     * (rad_expert_prefetch). A failure only loses the prediction. */
    if (xp_next && xp_next->xp.n_parts > 0)
        (void)rad_expert_prefetch(c_, &xp_next->xp, c.router_k ? w.route : w.h.x, r0, rows,
                                  c.router_k ? c.router_k : g.n_embd);
    /* Bind the block's own ecnt buffer, never the core's raw routing row: a raw-pointer operand
     * does not survive the step tape's replay (the decode path re-issues ops from the tape), so
     * the histogram the kernel writes there never lands, and a consumer reading the reported
     * counts -- the file stager, at the layer's trigger -- sees zeros and skips every expert's
     * weights. The declared buffer is stable across record and replay, and route_report hands
     * the same buffer on, so the stager's stream-ordered read sees this pass's counts. With a
     * routing table (Wire::ecnt_pitch) the buffer is the core's rows too, and this is the
     * layer's. */
    const RadOperand ecnt = w.ecnt_pitch > 0 ? brow_slice(w.ecnt, layer, 1, w.ecnt_pitch)
                                             : brows(w.ecnt, ne);
    /* The fused router when it resolved and the pass fits: router, topk + scatter and (with
     * `router_fused_gate`) the shared gate in one launch. Otherwise the separate ops. */
    const bool rfused   = op_router_fused && rows <= router_fused_rows;
    const bool sggfused = group_gemm_fused(rows, vl_mask);
    const bool sgfused  = !sggfused && op_sigmoid_gemm_scatter && rows <= sigmoid_gemm_rows &&
                          !(glm_router.masked() && vl_mask);
    const bool sfused   = !sggfused && !sgfused && selection_fused(rows, vl_mask);
    if (sggfused) {
        const rad_buf r_in = w.route ? w.route : w.h.x;
        const int64_t rk   = c.router_k ? c.router_k : g.n_embd;
        RAD_ISSUE_N(c_, op_sigmoid_group_gemm_scatter, rows,
                    brow_slice(r_in, r0, rows, rk),
                    RAD_W(glm_router.projection),
                    glm_router.correction ? RAD_W(glm_router.correction) : RAD_NONE,
                    brow_slice(w.logits, r0, rows, ne_all),
                    brow_slice(w.ids, r0, rows, k), brow_slice(w.ew, r0, rows, k),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt,
                    sigmoid_group_gemm_gate ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE,
                    scatter_inv ? brows(w.inv, rows * k) : RAD_NONE);
    } else if (sgfused) {
        const rad_buf r_in = w.route ? w.route : w.h.x;
        const int64_t rk   = c.router_k ? c.router_k : g.n_embd;
        RAD_ISSUE_N(c_, op_sigmoid_gemm_scatter, rows,
                    brow_slice(r_in, r0, rows, rk),
                    RAD_W(glm_router.projection),
                    glm_router.correction ? RAD_W(glm_router.correction) : RAD_NONE,
                    brow_slice(w.logits, r0, rows, ne_all),
                    brow_slice(w.ids, r0, rows, k), brow_slice(w.ew, r0, rows, k),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt);
    } else if (sfused) {
        glm_router.project(c_, r0, rows, r0);
        RAD_ISSUE_N(c_, op_sigmoid_scatter, rows, brow_slice(w.logits, r0, rows, ne_all),
                    RAD_W(glm_router.correction), brow_slice(w.ids, r0, rows, k),
                    brow_slice(w.ew, r0, rows, k), brows(w.sorted, rows * k),
                    brows(w.eoff, ne + 1), ecnt,
                    sigmoid_scatter_gate ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE,
                    scatter_inv ? brows(w.inv, rows * k) : RAD_NONE);
    } else if (c.sigmoid_router) {
        if (glm_router.masked() && vl_mask)
            glm_router.step_masked(c_, r0, rows, r0, praw(vl_mask + r0, RAD_I32, rows));
        else if (c.no_router_row_split) {
            glm_router.project(c_, r0, rows, r0);
            glm_router.select(c_, rows, r0);
        } else
            glm_router.step(c_, r0, rows, r0);
    } else if (c.ext_router) {
        /* the caller wrote ids and ew for the whole step */
    } else if (rfused)
        RAD_ISSUE_N(c_, op_router_fused, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                    RAD_W(w_router), router_fused_gate ? RAD_W(w_sgate) : RAD_NONE,
                    brow_slice(w.logits, r0, rows, ne_all),
                    brow_slice(w.ids, r0, rows, k), brow_slice(w.ew, r0, rows, k),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt,
                    router_fused_gate ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE);
    else if (w_router_bias)
        RAD_ISSUE_N(c_, op_router, rows, brow_slice(w.h.x, r0, rows, g.n_embd), RAD_W(w_router),
                    RAD_W(w_router_bias), RAD_NONE, brow_slice(w.logits, r0, rows, ne_all));
    else
        RAD_ISSUE_N(c_, op_router, rows, brow_slice(w.h.x, r0, rows, g.n_embd), RAD_W(w_router),
                    brow_slice(w.logits, r0, rows, ne_all));
    /* topk + scatter fused, or the pair. In the fused op `w.ids` is an output. */
    if (rfused || sfused || sgfused || sggfused) {
        /* the fused router wrote all five */
    } else if (op_topk_scatter && rows <= topk_scatter_rows) {
        RAD_ISSUE_N(c_, op_topk_scatter, rows, brow_slice(w.logits, r0, rows, ne_all),
                    brow_slice(w.ids, r0, rows, k), brow_slice(w.ew, r0, rows, k),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt);
    } else {
        if (!c.sigmoid_router && !c.ext_router)
        RAD_ISSUE_N(c_, op_topk, rows, brow_slice(w.logits, r0, rows, ne_all),
                    brow_slice(w.ids, r0, rows, k), brow_slice(w.ew, r0, rows, k));
        if (scatter_inv)
            RAD_ISSUE_N(c_, op_scatter, rows, brow_slice(w.ids, r0, rows, k),
                        brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt,
                        brows(w.inv, rows * k));
        else
            RAD_ISSUE_N(c_, op_scatter, rows, brow_slice(w.ids, r0, rows, k),
                        brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt);
    }
}

/* One pass of at most `c.rows` tokens. Every op is per row (norm and quantiser within a row,
 * router and top-k per row, per-sorted-row GEMM accumulation, the gather per token), so a pass
 * computes exactly its rows.
 *
 * The expert buffers are addressed from zero, not `r0`: they are a pass tall and `sorted_tok` is
 * pass-relative. Only step-tall operands (residual stream, normed input) carry the offset. */
inline void MoeQKTQ::pass(RadCtx* c_, int64_t T, int64_t r0, int64_t rows, bool own_ar,
                           const Beside* beside, const int32_t* vl_mask,
                           const int32_t* split_tok, const SideOps* side, bool routed) const {
    const int64_t ne = c.n_expert, k = c.top_k;   /* this rank's experts */
    const bool shared = has_shared;

    if (!ext_in) nq_h.step(c_, T, r0, rows);

    /* The shared arm is interleaved with the routed arm on the same queue. It reads the same
     * input and writes nothing the routed arm touches before the gather, so each of its stages
     * (gate + gate_up, quantiser, down) is issued right behind the matching routed stage (its
     * first stage behind the router instead where `sh_first` below says so). A recorded pass
     * leaves each such pair unordered (Ctx::haz_mark), so they overlap without a second queue's
     * fork/join cost. The arm's buffers are excluded from sharing (see declare), so
     * issuing them ahead of their declared position is safe. */

    /* The routed arm. */
    if (!routed) route(c_, r0, rows, vl_mask);
    /* The shared gate, when route()'s fused launch wrote it. */
    const bool gate_fused = [&] {
        if (group_gemm_fused(rows, vl_mask)) return sigmoid_group_gemm_gate;
        if (op_sigmoid_gemm_scatter && rows <= sigmoid_gemm_rows &&
            !(glm_router.masked() && vl_mask))
            return op_router_fused && rows <= router_fused_rows && router_fused_gate;
        if (selection_fused(rows, vl_mask)) return sigmoid_scatter_gate;
        return op_router_fused && rows <= router_fused_rows && router_fused_gate;
    }();

    /* The rotated quantisation of the input, when the experts are rotated and the caller did not
     * write it. Unrotated, the GEMM reads `h`'s pair. */
    const bool rot = c.expert_rot != 0;
    if (op_hq)
        RAD_ISSUE_N(c_, op_hq, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                    brow_slice(gin_q, r0, rows, g.n_embd),
                    brow_slice(gin_s, r0, rows, g.n_embd / gin_g));

    /* The grouped GEMMs: each table operand is the first handle of its run plus its length; the
     * run layouts are declare()'s, and the cohort launch helper below reads them. */
    /* Behind a trellis gate_up from kSharedFirstRows routed rows, the shared arm's first stage is
     * issued here, so it overlaps the router and the routed gate_up runs alone: that GEMM is
     * compute-bound at such heights, and with the arm beside it the pair ends later than the two
     * in turn. Flash-Next's 16- and 32-row verify passes on two R9700: 22.1 -> 21.9 ms and
     * 31.6 -> 30.95 ms. Below, the arm fits inside the routed GEMM's time and stays beside it. */
    const bool sh_first = shared && gu_trellis && c.sh_first_rows > 0 && rows * k >= c.sh_first_rows;
    /* A caller's shared arm (`side`) takes the same three places as this block's own. */
    const bool side_first = side && gu_trellis && c.sh_first_rows > 0 && rows * k >= c.sh_first_rows;
    /* The routed GEMMs' `split` (split_tok), on a pass that is the whole step. */
    const int skip6 = c.cyclic6 ? (g.rank - layer % 6 + 7) % 6 : -1;
    const int first_local = skip6 == 0 ? 1 : 0;
    const int64_t n_local = c.cyclic6 ? n_reg - (n_reg + 5 - skip6) / 6 : n_reg;
    const bool split_on = split_tok && r0 == 0 && rows == T;
    const RadOperand sp = split_on ? praw(split_tok, RAD_I32, 1) : RAD_NONE;
    auto issue_cohorts = [&](int which, const std::vector<rad_weight>& wt,
                             const std::vector<rad_weight>& ws, const RadOperand& in_q,
                             const RadOperand& in_s, const RadOperand& out) {
        const int nc = ncls == 4 ? 4 : 2;
        for (const Cohort& co : cohorts) {
            const int64_t b0 = co.base;
            const int64_t nq[4] = { (co.len + nc - 1) / nc, (co.len + nc - 2) / nc,
                                    (co.len + nc - 3) / nc, (co.len + nc - 4) / nc };
            const RadOperand coff = cohorts.size() == 1 ? brows(w.eoff, n_reg + 1)
                                                        : brow_slice(w.eoff, b0, co.len + 1, 1);
            RadOperand o[16];
            size_t n = 0;
            o[n++] = in_q;
            o[n++] = in_s;
            for (int q = 0; q < nc; ++q) {
                if (q == 1) {
                    o[n++] = brows(w.sorted, rows * k);
                    o[n++] = coff;
                }
                o[n++] = RAD_WTAB(wt[(size_t)(b0 + q)], nq[q]);
                o[n++] = RAD_WTAB(ws[(size_t)(b0 + q)], nq[q]);
            }
            o[n++] = out;
            if (split_on) o[n++] = sp;
            rad_issue(c_, co.op[which], o, (int)n, rows);
        }
    };
    if (sh_first)
        shared_up(c_, T, r0, rows, gate_fused);
    if (side_first) side->at(0);
    /* Apply the previous layer's prefetch prediction: substitute the copied experts into the
     * tables. */
    (void)rad_expert_prefetch_step(c_, layer);
    const bool use_gu_gated = op_gu_gated && !c.expert_ktqi && !c.expert_ragged &&
                              !c.expert_heph && !act_bf16() && !split_on;
    const bool use_mx_up = !split_on && !c.expert_ktqi && !c.expert_ragged && !c.expert_heph &&
                           !act_bf16() && use_mx_up_relu2(rows);
    const bool use_gu_relu2_fp8 = !use_gu_gated && !use_mx_up && op_gu_relu2_fp8 &&
                                  !c.expert_ktqi && !c.expert_ragged && !c.expert_heph &&
                                  !act_bf16() && !split_on;
    const bool use_gu_fused = use_gu_gated || use_gu_relu2_fp8;
    if (c.expert_ragged)
        issue_ragged(c_, op_gu, KTQI_MOE_UP_RK, rows,
                     brow_slice(w.h.x, r0, rows, g.n_embd), brows(b_xih, rows * k));
    else if (c.expert_heph)
        heph_bank.issue_up(c_, rows, w_gu, w_gus, brow_slice(w.h.x, r0, rows, g.n_embd),
                           brow_slice(w.h.q, r0, rows, g.n_embd),
                           brow_slice(w.h.s, r0, rows, g.n_embd / RAD_MX_GROUP), w.sorted, w.eoff,
                           brows(w.eff.q, rows * k), brows(w.eff.s, rows * k));
    else if (c.expert_ktqi)
        issue_ktqi(c_, op_gu, c.ungated ? KTQI_MOE_UP : KTQI_MOE_GATE_UP, rows,
                    brow_slice(w.h.x, r0, rows, g.n_embd), brows(b_xih, rows * k));
    else if (act_bf16())
        RAD_ISSUE_N(c_, op_gu, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                    RAD_WTAB(w_gu[0], ne), brows(w.sorted, rows * k), brows(w.eoff, ne + 1),
                    brows(w.egu, rows * k));
    else if (c.cyclic6) {
        /* `split` only where set, as below; the sparse6 tables hold this rank's experts only. */
        const RadOperand o_[] = {
            brow_slice(gin_q, r0, rows, g.n_embd),
            brow_slice(gin_s, r0, rows, g.n_embd / gin_g),
            RAD_WTAB(w_gu[first_local], n_local), RAD_WTAB(w_gus[first_local], n_local),
            brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1), brows(w.egu, rows * k), sp };
        rad_issue(c_, op_gu, o_, (int)(sizeof o_ / sizeof *o_) - (split_on ? 0 : 1), rows);
    } else if (use_mx_up) {
        const Cohort& co = cohorts[0];
        const int64_t b = co.base;
        const int64_t n0 = (co.len + 1) / 2, n1 = co.len / 2;
        const RadOperand coff = brow_slice(w.eoff, b, co.len + 1, 1);
        const RadOperand o_[] = {
            brow_slice(w.h.x, r0, rows, g.n_embd),
            RAD_WTAB(w_gu[(size_t)(b + 0)], n0), RAD_WTAB(w_gus[(size_t)(b + 0)], n0),
            brows(w.sorted, rows * k), coff,
            RAD_WTAB(w_gu[(size_t)(b + 1)], n1), RAD_WTAB(w_gus[(size_t)(b + 1)], n1),
            brows(w.eff.q, rows * k), brows(w.eff.s, rows * k) };
        rad_issue(c_, op_mx_up_relu2, o_, (int)(sizeof o_ / sizeof *o_), rows);
    } else if (use_gu_fused) {
        for (const Cohort& co : cohorts) {
            const int64_t b = co.base;
            const int64_t n0 = (co.len + 1) / 2, n1 = co.len / 2;
            const RadOperand coff = brow_slice(w.eoff, b, co.len + 1, 1);
            const RadOperand o_[] = {
                brow_slice(gin_q, r0, rows, g.n_embd),
                brow_slice(gin_s, r0, rows, g.n_embd / gin_g),
                RAD_WTAB(w_gu[(size_t)(b + 0)], n0), RAD_WTAB(w_gus[(size_t)(b + 0)], n0),
                brows(w.sorted, rows * k), coff,
                RAD_WTAB(w_gu[(size_t)(b + 1)], n1), RAD_WTAB(w_gus[(size_t)(b + 1)], n1),
                brows(gq_exp.a.cq(), rows * k), brows(gq_exp.a.cs(), rows * k) };
            rad_issue(c_, use_gu_gated ? op_gu_gated : co.op_gu_relu2_fp8, o_,
                      (int)(sizeof o_ / sizeof *o_), rows);
            if (use_gu_gated) break;
        }
    } else
        issue_cohorts(0, w_gu, w_gus, brow_slice(gin_q, r0, rows, g.n_embd),
                      brow_slice(gin_s, r0, rows, g.n_embd / gin_g), brows(w.egu, rows * k));
    if (shared && !sh_first)
        shared_up(c_, T, r0, rows, gate_fused);
    if (side && !side_first) side->at(0);
    if (beside && beside->fn && r0 == 0) beside->fn(c_, beside->arg);
    if (!c.expert_ktqi && !c.expert_ragged && !c.expert_heph && !use_gu_fused && !use_mx_up) {
        gq_exp.step(c_, w.egu, rows * k, 0, rows * k);   /* KTQ: inside gate_up */
    }
    const KtqAq* aq_sh = nullptr;
    if (shared && !(op_sh_gated && rows <= sh_gated_rows)) {
        if (sh_dn_ktq && aq_sh_dn.any()) {
            aq_sh = (r0 == 0) ? aq_sh_dn.issue(c_, rows) : aq_sh_dn.issue_rows(c_, r0, rows);
        }
        if (!aq_sh) gq_sh.step(c_, w.sgu, T, r0, rows);
    }
    if (side) side->at(1);
    /* The shared arm's down projection in front of the routed down GEMM on a step of
     * [sh_down_first_lo, sh_down_first_hi] rows. Behind it (below) the two still run together,
     * but the card launches the arm only once every block of the routed GEMM is on it; at a
     * verify step's forty routed rows that is a few microseconds before that GEMM ends, and the
     * gather then waits for the arm. In front, the arm is the ordered launch behind the two
     * quantisers and the routed GEMM starts beside it (it reads nothing the arm writes): the same
     * start for the routed GEMM, and the arm is done long before it. At one row the routed GEMM
     * is a quarter of the blocks, the arm behind it is launched in time, and in front it only
     * delays that GEMM's launch (+0.38% a step), hence the lower bound. The arm's buffers are
     * excluded from sharing (declare), so the order is free. Qwen3.8-Flash-Next at tp 2 with
     * coupling, chain 1 / 2 / 3 (two / three / four rows): -0.28% / -0.21% / -0.25% a step. */
    auto issue_sh_dn = [&]() {
        if (sh_dn_ktq) {
            i8_sh_dn.issue_rows(c_, r0, rows);
            issue_ktq_proj_rows(c_, op_sh_dn, rows, r0, wt_sh_dn, w.sff.x, c.n_ff_shared,
                                w.sout, g.n_embd, aq_sh);
        } else
            sh_down.step(c_, w.sff, w.sout, T, r0, rows);
    };
    const bool gather_folded_out =
        !op_combine && (gather_taken(g, T, gather_out_rows, gather_out_rows6) ||
                        gather_norm_takes(T) || gather_lat_ar_takes(T));
    const bool do_dng = !gather_folded_out && use_dn_gather(dng_writes_hc() ? T : rows);
    const bool sh_dn_first = shared && ((T >= sh_down_first_lo && T <= sh_down_first_hi) || (do_dng && gfold));
    if (sh_dn_first) issue_sh_dn();
    const bool side_dn_first = side && T >= sh_down_first_lo && T <= sh_down_first_hi;
    if (side_dn_first) side->at(2);
    if (do_dng) {
        const bool with_hc = dng_writes_hc();
        if (c.expert_ragged) {
            const int64_t nc = (int64_t)w_rk_dn.size();
            RadOperand o[17];
            for (int i = 0; i < 17; ++i) o[i] = RAD_NONE;
            o[0] = brows(b_xih, rows * k);
            o[1] = brows(w.sorted, rows * k);
            o[2] = brows(w.eoff, n_reg + 1);
            o[3] = brow_slice(w.ew, r0, rows, k);
            for (int64_t ci = 0; ci < nc && ci < 8; ++ci)
                o[4 + ci] = RAD_W(w_rk_dn[(size_t)ci]);
            o[12] = gfold ? brow_slice(w.sout, r0, rows, g.n_embd) : RAD_NONE;
            o[13] = gfold ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE;
            o[14] = with_hc ? brow_slice(dng_hc_inj, r0, rows, dng_hc_n) : RAD_NONE;
            o[15] = with_hc ? RAD_NONE : brow_slice(w.h.x, r0, rows, g.n_embd);
            o[16] = with_hc ? brow_slice(dng_hc_h, r0, rows, dng_hc_n * g.n_embd) : RAD_NONE;
            rad_issue(c_, op_dn_gather, o, 17, rows);
        } else {
            ktq_bank.issue_down_gather(
                c_, op_dn_gather, n_reg, c.top_k, rows,
                brows(b_xih, rows * k), w.sorted, w.eoff,
                brow_slice(w.ew, r0, rows, k),
                with_hc ? RAD_NONE : brow_slice(w.h.x, r0, rows, g.n_embd),
                gfold ? brow_slice(w.sout, r0, rows, g.n_embd) : RAD_NONE,
                gfold ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE,
                with_hc ? brow_slice(dng_hc_inj, r0, rows, dng_hc_n) : RAD_NONE,
                with_hc ? brow_slice(dng_hc_h, r0, rows, dng_hc_n * g.n_embd) : RAD_NONE);
        }
    } else if (c.expert_ragged)
        issue_ragged(c_, op_dn, KTQI_MOE_DN_RK, rows, brows(b_xih, rows * k), brows(w.edn, rows * k));
    else if (c.expert_heph)
        heph_bank.issue_down(c_, rows, w_dn, w_dns, brows(w.eff.q, rows * k),
                             brows(w.eff.s, rows * k), w.sorted, w.eoff, brows(w.edn, rows * k));
    else if (c.expert_ktqi)
        issue_ktqi(c_, op_dn, KTQI_MOE_DOWN, rows, brows(b_xih, rows * k), brows(w.edn, rows * k));
    else if (act_bf16())
        RAD_ISSUE_N(c_, op_dn, rows, brows(w.eff.x, rows * k), RAD_WTAB(w_dn[0], ne),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), brows(w.edn, rows * k));
    else if (c.cyclic6) {
        const RadOperand o_[] = {
            brows(gq_exp.a.cq(), rows * k), brows(gq_exp.a.cs(), rows * k),
            RAD_WTAB(w_dn[first_local], n_local), RAD_WTAB(w_dns[first_local], n_local),
            brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1), brows(w.edn, rows * k), sp };
        rad_issue(c_, op_dn, o_, (int)(sizeof o_ / sizeof *o_) - (split_on ? 0 : 1), rows);
    }
    else if (!split_on && use_mx_down(rows)) {
        const Cohort& co = cohorts[0];
        const int64_t b = co.base;
        const int64_t n0 = (co.len + 1) / 2, n1 = co.len / 2;
        const RadOperand coff = brow_slice(w.eoff, b, co.len + 1, 1);
        const RadOperand o_[] = {
            brows(w.eff.q, rows * k), brows(w.eff.s, rows * k),
            RAD_WTAB(w_dn[(size_t)(b + 0)], n0), RAD_WTAB(w_dns[(size_t)(b + 0)], n0),
            brows(w.sorted, rows * k), coff,
            RAD_WTAB(w_dn[(size_t)(b + 1)], n1), RAD_WTAB(w_dns[(size_t)(b + 1)], n1),
            brows(w.edn, rows * k) };
        rad_issue(c_, op_mx_down, o_, (int)(sizeof o_ / sizeof *o_), rows);
    } else
        issue_cohorts(1, w_dn, w_dns, brows(gq_exp.a.cq(), rows * k),
                      brows(gq_exp.a.cs(), rows * k), brows(w.edn, rows * k));
    /* This layer's streamed experts are consumed; the next layer's copies may start. */
    (void)rad_expert_prefetch_mark(c_);
    /* The protected experts, over the trailing offsets: the quantised down GEMM zeroed their
     * sorted rows as past its live count, and this down GEMM writes them afterwards (ordered by
     * the shared `edn`). */
    if (op_pgu) {
        const int64_t np = (int64_t)prot.size();
        const RadOperand poff = brow_slice(w.eoff, n_reg, np + 1, 1);
        RAD_ISSUE_N(c_, op_pgu, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                    RAD_WTAB(w_pgu[0], np), brows(w.sorted, rows * k), poff,
                    brows(b_pgu, rows * k));
        gq_prot.step(c_, b_pgu, rows * k, 0, rows * k);
        RAD_ISSUE_N(c_, op_pdn, rows, brows(pff.x, rows * k), RAD_WTAB(w_pdn[0], np),
                    brows(w.sorted, rows * k), poff, brows(w.edn, rows * k));
    }
    if (shared && !sh_dn_first) issue_sh_dn();
    if (side && !side_dn_first) side->at(2);
    /* The calibration tap reads the GEMMs' operands and writes nothing they touch, so it does not
     * change the model's output. */
    if (op_gram_gu && !calib_done) {
        if (calib_rows == 0) {
            /* The accumulators are arena memory, so zero them first. */
            rad_memset_async(rad_buf_ptr(c_, b_gram_gu), 0,
                             g.n_embd * g.n_embd * 4, rad_stream(c_));
            rad_memset_async(rad_buf_ptr(c_, b_gram_dn), 0,
                             c.n_ff_exp * c.n_ff_exp * 4, rad_stream(c_));
        }
        if (calib_bf16()) {
            RAD_ISSUE_N(c_, op_gram_gu, rows, brow_slice(w.h.x, r0, rows, g.n_embd), RAD_NONE,
                        brows(b_gram_gu, g.n_embd));
            RAD_ISSUE_N(c_, op_gram_dn, rows * k, brows(w.eff.x, rows * k), RAD_NONE,
                        brows(b_gram_dn, c.n_ff_exp));
        } else {
        RAD_ISSUE_N(c_, op_gram_gu, rows,
                    brow_slice(rot ? w.hr.q : w.h.q, r0, rows, g.n_embd),
                    brow_slice(rot ? w.hr.s : w.h.s, r0, rows,
                               g.n_embd / RAD_SCALE_GROUP),
                    brows(b_gram_gu, g.n_embd));
        RAD_ISSUE_N(c_, op_gram_dn, rows * k,
                    brows(w.eff.q, rows * k), brows(w.eff.s, rows * k),
                    brows(b_gram_dn, c.n_ff_exp));
        }
        {
            const bool rows_on = calib_rows_cap() > 0 && !calib_rows_failed;
            const bool dne_on = op_gram_dne && b_gram_dne && !calib_dne_failed;
            std::vector<int32_t> off;
            const bool off_ok = (!rows_on && !dne_on) || calib_read_offsets(c_, rows * k, &off);
            if (rows_on) {
                if (off_ok) {
                    calib_rows_pass(c_, r0, rows, off[(size_t)c.n_expert]);
                    if (calib_rows_expert_cap() > 0) calib_rows_experts(c_, off, r0);
                } else {
                    calib_rows_failed = true;
                }
            }
            if (dne_on) {
                if (off_ok) calib_experts_pass(c_, off);
                else calib_dne_failed = true;
            }
        }
        calib_rows += rows;
        if (calib_rows >= c.calib_rows_goal()) {
            const char* dir = c.calib_out_dir();
            const bool a = calib_write_to(c_, b_gram_gu, g.n_embd, calib_rows, gram_gu_stem,
                                          gram_domain, dir);
            const bool bb = calib_write_to(c_, b_gram_dn, c.n_ff_exp, calib_rows * k,
                                           gram_dn_stem, gram_domain, dir);
            const bool ce = !(op_gram_dne && b_gram_dne) ||
                            (!calib_dne_failed &&
                             calib_dne.write(dir, gram_dn_stem, c.expert_base, gram_domain,
                                             rad_rank(c_)));
            /* Written: the host sums are done with (a layer's can be gigabytes). */
            calib_dne.acc = {};
            calib_dne.rows = {};
            if (calib_rows_cap() > 0 && !calib_rows_write(dir, rad_rank(c_)))
                std::fprintf(stderr, "radiance: layer %d's calibration rows were not all written\n", layer);
            calib_done = true;
            if (layer == 0)
                std::fprintf(stderr, "radiance: calibration wrote layer Hessians after %lld "
                                     "tokens to %s%s\n", calib_rows, dir ? dir : "(null)",
                             (a && bb && ce) ? "" : ", with errors");
        }
    }

    /* The gather last, since with the fold it reads the shared arm (`sout`, `sgate`); it writes
     * the block's delta into `h.x`. Skipped when `moe_ktq_down_gather` already ran or folded out. */
    if (!do_dng && !gather_folded_out) {
        if (gather_q8)
            RAD_ISSUE_N(c_, op_gather, rows,
                        brows(w.edn, rows * k),
                        brow_slice(w.ew, r0, rows, k),
                        brows(w.inv, rows * k),
                        brow_slice(w.gather_q8, r0, rows, g.n_embd),
                        brow_slice(w.gather_s8, r0, rows, g.n_embd / w.gather_g8),
                        brow_slice(w.h.x, r0, rows, g.n_embd));
        else
            RAD_ISSUE_N(c_, op_gather, rows, brows(w.edn, rows * k), brow_slice(w.ew, r0, rows, k),
                        brows(gather_inv ? w.inv : w.sorted, rows * k),
                        gfold ? brow_slice(w.sout, r0, rows, g.n_embd) : RAD_NONE,
                        gfold ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE,
                        brow_slice(op_combine ? w.moe : w.h.x, r0, rows, g.n_embd));
    }
    auto issue_pre_ar_pf = [&]() {
        if (r0 != 0) return;
        if (beside && beside->op_pf && beside->pf_w)
            prefetch_beside(c_, beside->op_pf, beside->pf_w, beside->pf_h);
        else if (op_pf && pf_w)
            prefetch_beside(c_, op_pf, pf_w, T);
    };
    if (op_moe_ar) {
        issue_pre_ar_pf();
        RAD_ISSUE_N(c_, op_moe_ar, rows * g.n_embd,
                    brow_slice(w.moe, r0, rows, g.n_embd), RAD_NONE);
    }
    if (op_shared_ar)
        RAD_ISSUE_N(c_, op_shared_ar, rows * g.n_embd,
                    brow_slice(w.sout, r0, rows, g.n_embd), RAD_NONE);
    if (op_combine)
        RAD_ISSUE_N(c_, op_combine, rows, brow_slice(w.moe, r0, rows, g.n_embd),
                    brow_slice(w.sout, r0, rows, g.n_embd),
                    brow_slice(w.h.x, r0, rows, g.n_embd));

    /* A write that takes the all-reduce does it once for the whole step, deciding on T, so this
     * pass must ask with T, not its own rows. */
    if (own_ar && issues_ar(T, rows)) {
        if (!op_moe_ar) issue_pre_ar_pf();
        issue_ar(c_, r0, rows, false);
    }
    if (op_add)
        RAD_ISSUE_N(c_, op_add, rows, brow_slice(w.x, r0, rows, g.n_embd),
                    brow_slice(w.h.x, r0, rows, g.n_embd),
                    brow_slice(w.x, r0, rows, g.n_embd));
}

/* One pass of the per-expert tap. The scatter's expert offsets are copied back first (they decide
 * the launches); then the scratch is zeroed, each expert's run of the `slots` sorted rows is summed
 * into its square, and the scratch is copied back and added on the host. Both syncs are on the
 * block's stream with nothing issued after the tap, so the transient scratch never overlaps a live
 * buffer's use. */
inline bool MoeQKTQ::calib_read_offsets(RadCtx* c_, int64_t slots, std::vector<int32_t>* off) const {
    const int64_t ne = c.n_expert;
    const RadStream s = rad_stream(c_);
    off->assign((size_t)(ne + 1), 0);
    if (rad_memcpy_async(off->data(), rad_buf_ptr(c_, w.eoff), (ne + 1) * 4, s) < 0 || rad_stream_sync(s) < 0) {
        std::fprintf(stderr, "radiance: layer %d's expert offsets could not be read; the per-expert "
                             "calibration and the row samples stop\n", layer);
        return false;
    }
    if ((*off)[0] != 0 || (*off)[(size_t)ne] < 0 || (*off)[(size_t)ne] > slots) {
        std::fprintf(stderr, "radiance: layer %d's expert offsets end at %d of %lld sorted rows; "
                             "the per-expert calibration and the row samples stop\n",
                     layer, (*off)[(size_t)ne], (long long)slots);
        return false;
    }
    return true;
}

inline void MoeQKTQ::calib_experts_pass(RadCtx* c_, const std::vector<int32_t>& off) const {
    if (calib_dne_failed || !op_gram_dne || !b_gram_dne) return;
    const int64_t ne = c.n_expert, K = c.n_ff_exp;
    const RadStream s = rad_stream(c_);
    if (calib_dne.ne == 0) calib_dne.init(ne, K);

    const int64_t bytes = ne * K * K * 4;
    float* staging = calib_staging(c_, bytes);
    if (!staging) { calib_dne_failed = true; return; }
    void* scratch = rad_buf_ptr(c_, b_gram_dne);
    rad_memset_async(scratch, 0, bytes, s);
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t r0 = off[(size_t)e], n = off[(size_t)e + 1] - r0;
        if (n <= 0) continue;
        if (calib_bf16())
            RAD_ISSUE_N(c_, op_gram_dne, n, brow_slice(w.eff.x, r0, n, K), RAD_NONE,
                        brow_slice(b_gram_dne, e * K, K, K));
        else
            RAD_ISSUE_N(c_, op_gram_dne, n, brow_slice(w.eff.q, r0, n, K),
                        brow_slice(w.eff.s, r0, n, K / RAD_SCALE_GROUP),
                        brow_slice(b_gram_dne, e * K, K, K));
        calib_dne.rows[(size_t)e] += n;
    }
    if (rad_memcpy_async(staging, scratch, bytes, s) < 0 || rad_stream_sync(s) < 0) {
        std::fprintf(stderr, "radiance: layer %d's per-expert calibration copy failed; "
                             "the per-expert calibration stops\n", layer);
        calib_dne_failed = true;
        return;
    }
    calib_dne.add(staging);
}

inline void MoeQKTQ::calib_rows_pass(RadCtx* c_, int64_t r0, int64_t rows, int64_t live) const {
    const int64_t E = g.n_embd, K = c.n_ff_exp;
    if (calib_bf16()) {
        rows_gu.offer_bf16(c_, w.h.x, r0, rows, E, E);
        rows_dn.offer_bf16(c_, w.eff.x, 0, live, K, K);
    } else {
        const ActQ& hq = c.expert_rot ? w.hr : w.h;
        rows_gu.offer_q8(c_, hq.q, hq.s, rows, E, RAD_SCALE_GROUP, RowCodes::FP8E4M3, r0);
        rows_dn.offer_q8(c_, w.eff.q, w.eff.s, live, K, RAD_SCALE_GROUP, RowCodes::FP8E4M3, 0);
    }
}

inline void MoeQKTQ::calib_rows_experts(RadCtx* c_, const std::vector<int32_t>& off, int64_t r0) const {
    const int64_t ne = c.n_expert, k = c.top_k, E = g.n_embd, K = c.n_ff_exp, slots = off[(size_t)ne];
    if ((int64_t)rows_e_dn.size() != ne) {
        rows_e_dn.assign((size_t)ne, CalibRows{});
        rows_e_gu.assign((size_t)ne, CalibRows{});
        for (CalibRows& r : rows_e_dn) r.cap = calib_rows_expert_cap();
        for (CalibRows& r : rows_e_gu) r.cap = calib_rows_expert_cap();
    }
    if (slots <= 0) return;
    const RadStream s = rad_stream(c_);
    std::vector<int32_t> tok((size_t)slots);
    if (rad_memcpy_async(tok.data(), rad_buf_ptr(c_, w.sorted), slots * 4, s) < 0 || rad_stream_sync(s) < 0) {
        std::fprintf(stderr, "radiance: layer %d: reading the sorted rows failed; the per-expert row samples stop\n", layer);
        for (CalibRows& r : rows_e_dn) r.failed = true;
        for (CalibRows& r : rows_e_gu) r.failed = true;
        return;
    }
    const bool bf16 = calib_bf16();
    const uint8_t* hx = bf16 ? static_cast<const uint8_t*>(rad_buf_ptr(c_, w.h.x)) : nullptr;
    const uint8_t* ex = bf16 ? static_cast<const uint8_t*>(rad_buf_ptr(c_, w.eff.x)) : nullptr;
    const ActQ& hq = c.expert_rot ? w.hr : w.h;
    const int8_t* hqq = bf16 ? nullptr : static_cast<const int8_t*>(rad_buf_ptr(c_, hq.q));
    const uint8_t* hqs = bf16 ? nullptr : static_cast<const uint8_t*>(rad_buf_ptr(c_, hq.s));
    const int8_t* eq = bf16 ? nullptr : static_cast<const int8_t*>(rad_buf_ptr(c_, w.eff.q));
    const uint8_t* es = bf16 ? nullptr : static_cast<const uint8_t*>(rad_buf_ptr(c_, w.eff.s));
    RowStager st(c_);
    std::vector<int64_t> src;
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t first = off[(size_t)e], n = off[(size_t)e + 1] - first;
        if (n <= 0) continue;
        src.resize((size_t)n);
        for (int64_t j = 0; j < n; ++j) src[(size_t)j] = r0 + tok[(size_t)(first + j)] / k;
        if (bf16) {
            st.bf16(rows_e_dn[(size_t)e], ex, first, n, K, K);
            st.bf16(rows_e_gu[(size_t)e], hx, 0, n, E, E, src.data());
        } else {
            st.q8(rows_e_dn[(size_t)e], eq, es, first, n, K, RAD_SCALE_GROUP, RowCodes::FP8E4M3);
            st.q8(rows_e_gu[(size_t)e], hqq, hqs, 0, n, E, RAD_SCALE_GROUP, RowCodes::FP8E4M3, src.data());
        }
    }
    st.flush();
}

inline bool MoeQKTQ::calib_rows_write(const char* dir, int rank) const {
    bool ok = !calib_rows_failed;
    if (ok) {
        ok = rows_gu.write(dir, gram_gu_stem, rank, gram_domain);
        ok = rows_dn.write(dir, gram_dn_stem, rank, gram_domain) && ok;
        for (size_t e = 0; e < rows_e_dn.size(); ++e) {
            char what[256];
            std::snprintf(what, sizeof what, "%s.%lld", gram_dn_stem, (long long)(c.expert_base + (int64_t)e));
            ok = rows_e_dn[e].write(dir, what, rank, gram_domain) && ok;
            std::snprintf(what, sizeof what, "%s.%lld", gram_gu_stem, (long long)(c.expert_base + (int64_t)e));
            ok = rows_e_gu[e].write(dir, what, rank, gram_domain) && ok;
        }
    }
    rows_gu = CalibRows{};
    rows_dn = CalibRows{};
    rows_e_gu.clear();
    rows_e_dn.clear();
    return ok;
}

inline void MoeQKTQ::step(RadCtx* c_, const RadBatch* batch, const Beside* beside,
                           const SideOps* side, bool routed) const {
    const int32_t* const vl_mask = batch->vl_mask;
    const int64_t T = batch->n_tok, ck = batch->ckpt_cut;
    const bool cut = ck > 0 && ck < T && batch->ckpt_cu;
    Beside merged{};
    const Beside* eff_beside = beside;
    if (op_pf && pf_w && (!beside || !beside->op_pf)) {
        if (beside) merged = *beside;
        merged.op_pf = op_pf;
        merged.pf_w = pf_w;
        merged.pf_h = (batch->phase == RAD_PHASE_DECODE && T <= 32) ? 1 : INT64_MAX;
        eff_beside = &merged;
    }
    if (cut && T > c.rows) {
        /* A checkpoint inside a step wider than a pass: the passes start again at the checkpoint
         * (as HyperConn::read_pieces does), so the rows before it are passed as a chunk ending
         * there passes them, and the rows after it as the next chunk would. More than one pass:
         * `side` is asked nothing (step()). */
        for (int64_t a = 0; a < T; a = ck > a ? ck : T) {
            const int64_t b = ck > a ? ck : T;
            for (int64_t r0 = a; r0 < b; r0 += c.rows)
                pass(c_, T, r0, b - r0 < c.rows ? b - r0 : c.rows, true, eff_beside, vl_mask, nullptr);
        }
        route_report(c_);
        return;
    }
    /* One pass over the whole step: `split` gives the rows before the checkpoint runs of their
     * own (split_tok). */
    const int32_t* const split_tok = cut ? batch->ckpt_cu + 1 : nullptr;
    step_rows(c_, T, eff_beside, vl_mask, split_tok, side, routed);
}

inline void MoeQKTQ::step(RadCtx* c_, const RadBatch* batch, const SideOps* side) const {
    step(c_, batch, nullptr, side);
}

inline void MoeQKTQ::step(RadCtx* c_, const RadBatch* batch, const Beside& beside,
                           const SideOps* side) const {
    step(c_, batch, &beside, side);
}

inline void MoeQKTQ::step_rows(RadCtx* c_, int64_t T, const Beside* beside,
                                const int32_t* vl_mask, const int32_t* split_tok,
                                const SideOps* side, bool routed) const {
    /* `side` only where the step is one pass (step()). */
    const SideOps* one = T <= c.rows ? side : nullptr;
    for (int64_t r0 = 0; r0 < T; r0 += c.rows) {
        const int64_t n = (T - r0 < c.rows) ? (T - r0) : c.rows;
        pass(c_, T, r0, n, true, beside, vl_mask, split_tok, one, routed);
    }
    route_report(c_);
}

inline void MoeQKTQ::route_report(RadCtx* c_) const {
    /* ---- Hand the routing to the heat engine. `rad_route_report` copies the histogram back
     * asynchronously and the engine consumes it next step, so the compute stream is not blocked
     * (spec sec. 5.5). Without it, expert-tiered placement has nothing to promote on.
     *
     * It reports the last pass, which is the whole step by default (`c.rows` is the prefill
     * chunk). With more passes it is a sample, adequate for a popularity estimate.
     *
     * `expert_w` stays null: RadRouting declares it `const float*` but these weights are bf16
     * (f32 under the sigmoid router). Nothing in the core reads it (the heat engine uses
     * `expert_count`). */
    /* The router kernel writes the block's own ecnt buffer (w.ecnt) every pass, so report THAT
     * pointer: a consumer reading it stream-ordered (the file stager's trigger runs after this
     * layer's router on the same stream) sees this pass's counts. Reporting rad_route_counts'
     * row instead names a buffer the router never writes; the pointer then equals the report's
     * destination row, the copy here is skipped, and the row stays zero -- which the file stager
     * read as "no expert routed" and skipped every layer's weights (NaN logits, empty text).
     * Copying w.ecnt into the row (the pointers now differ) also feeds the heat engine real
     * histograms instead of the zeros it saw before. With a routing table (Wire::ecnt_pitch) the
     * router did write the core's row, as a declared operand, and the report copies nothing. */
    moe_qktq_debug_weights(c_, layer, c.top_k, w.ids, w.ew, c.sigmoid_router != 0 || c.ext_router != 0);
    RadRouting r{};
    r.expert_ids    = (const int32_t*)rad_buf_ptr(c_, w.ids);
    r.expert_w      = nullptr;
    r.expert_count  = (const int32_t*)rad_buf_ptr(c_, w.ecnt) + (int64_t)layer * w.ecnt_pitch;
    r.sorted_tok    = (const int32_t*)rad_buf_ptr(c_, w.sorted);
    r.expert_offset = (const int32_t*)rad_buf_ptr(c_, w.eoff);
    r.top_k         = c.top_k;
    r.n_expert      = c.n_expert;
    rad_route_report(c_, layer, &r);
}

}  /* namespace rad::ktq */

#endif /* RAD_BLOCK_MOE_Q_KTQ_H */
