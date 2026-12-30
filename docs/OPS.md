# Op Schema Contract

This document is the machine-checked op contract between architecture plugins (`arch/`) and kernel libraries (`libr4d`, `libhalo`, `libr3d`, `libr2d`, `libv20`, `libcdna`, `libgeneric`, `libavx`, `libref`, `plugin/*`). `tools/ops_doc_check.sh` (run by `ctest -R ops_doc`) verifies every table row below against `rad-schemas` output from the built plugins.

## Conventions & Schema Notation

- **Types:** Integer parameters are bare names (`M`, `K`); floating-point parameters carry `:f64` (`eps:f64`); string parameters are bare names (`act`).
- **Parameter modifiers:** `/opt` = optional (has a kernel default); `/der` = derived (read back from the resolved kernel at declare time, e.g., KV `block_size`); `(range)` = declared as a runtime range so the core builds a bucket table (`spec.md` §2.2).
- **Operands:** Listed as `inputs → outputs` in exact positional order (`RadArgs::t`).
  - `w` = weight operand (`RAD_OPD_WEIGHT`).
  - `wt` = weight-table operand (a run of weight handles, `RAD_WTAB`).
  - `:inout` = read and mutated in place.
  - `?` = optional operand (may be null/omitted).
- **Empty batches & errors:** Zero-row launches must return `RAD_E_SHAPE` without writing outputs. Tie-breaking in top-k/argmax selects the lower index.
- **Loader checks:** The first kernel plugin to declare an op fixes its schema; subsequent plugins declaring the same op must agree on parameter names/types/modifiers and operand roles/order (`rad-schemas` prints every plugin's declarations).

## Elementwise and norms

Pointwise activations, residual/hyper-connection adds, norms, RoPE variants and tensor indexing/packing.

| op | params | operands |
|---|---|---|
| `rmsnorm` | `M`(range) `n` `eps`:f64 `dtype` `wadd`:f64/opt `mult`:f64/opt | `x`, `w`w? → `y` (no gain operand: a gain of one) |
| `rmsnorm_rows` | `M`(range) `n` `eps`:f64 `dtype` `wadd`:f64/opt `mult`:f64/opt | `x`, `w`w? → `y` (the same norm; at n <= 256 with 1024+ rows a wave a row, byte-identical) |
| `rmsnorm_p` | `M`(range) `n` `eps`:f64 `dtype` | `x` → `y` |
| `rmsnorm_add` | `M`(range) `n` `eps`:f64 `dtype` `wadd`:f64/opt | `x`, `residual`, `w`w → `y`, `residual_out` |
| `hc_enter` | `M`(range) `n` `hc` `dtype` | `x` → `h` |
| `mhc_pre` | `M`(range) `n` `hc` `iterations` `eps`:f64 `hc_eps`:f64 `eps_outside`/opt `dtype` | `h`, `fn`w, `scale`w, `base`w → `x`, `post`, `comb` |
| `mhc_pre_rmsnorm_had_quant_i8g` | `M`(range) `n` `hc` `iterations` `eps`:f64 `hc_eps`:f64 `eps_outside`/opt `norm_eps`:f64/opt `group` `wadd`:f64 `dtype` | `h`, `fn`w, `scale`w, `base`w, `gain`w → `x` (scratch for projection partials; not populated with collapsed `x`), `post`, `comb`, `q`, `q_scale`, `out_bf16`? |
| `mhc_pre_partial` | `M`(range) `n` `hc` `chunk` `first` `chunks` `dtype` | `h`, `fn`w → `part` |
| `mhc_pre_finish` | `M`(range) `n` `hc` `iterations` `eps`:f64 `hc_eps`:f64 `chunk` `eps_outside`/opt `dtype` | `part`, `h`, `scale`w, `base`w → `x`, `post`, `comb` |
| `mhc_post` | `M`(range) `n` `hc` `dtype` | `x`, `h`, `post`, `comb` → `out` |
| `mhc_contract` | `M`(range) `n` `hc` `dtype` | `h` → `x` |
| `mhc_mix` | `M`(range) `n` `hc` `iterations` `eps`:f64 `hc_eps`:f64 `dtype` | `h`, `fn`w, `scale`w, `base`w → `pre`, `post`, `comb` |
| `mhc_collapse` | `M`(range) `n` `hc` `dtype` | `h`, `pre` → `x` |
| `mhc_collapse_rmsnorm` | `M`(range) `n` `hc` `eps`:f64 `dtype` `wadd`:f64/opt `mult`:f64/opt | `h`, `pre` → `x`; `w`w → `y` (device-only: mhc_collapse then rmsnorm, x rounded before the norm reads it) |
| `mhc_post_collapse_rmsnorm` | `M`(range) `n` `hc` `eps`:f64 `dtype` `wadd`:f64/opt `mult`:f64/opt | `x`, `h`, `post`, `comb` → `out`; `pre` → `xc`; `w`w → `y` (device-only: mhc_post, mhc_collapse over out, rmsnorm over xc; each rounded before the next reads it; out must not alias h) |
| `mhc_head` | `M`(range) `n` `hc` `eps`:f64 `hc_eps`:f64 `eps_outside`/opt `dtype` | `h`, `fn`w, `scale`w, `base`w → `x` |
| `hc_read` | `M`(range) `n` `hc` `lowrank` `eps`:f64 `dtype` `wadd`:f64/opt `inject`/opt `group`/opt `rotate`/opt `mix`/opt | `h`, `w`w, `mix_down`w, `mix_up`w, `inject_w`w? → `x`, `inj`?, `q`?, `scale`?, `rq`?, `rscale`? |
| `hc_write` | `M`(range) `n` `hc` `dtype` | `y`, `inj`, `h`:inout |
| `hc_write_read` | `M`(range) `n` `hc` `lowrank` `eps`:f64 `dtype` `wadd`:f64/opt `inject`/opt `group`/opt `rotate`/opt `mix`/opt | `h`:inout, `w`w, `mix_down`w, `mix_up`w, `inject_w`w?, `x`:inout, `inj`?, `q`?, `scale`?, `rq`?, `rscale`?, `inj_prev` (device-only: previous `hc_write` fused ahead of `hc_read`) |
| `hc_project` | `M`(range) `n` `hc` `vsep`/opt `scale`:f64 `dtype` | `h`:inout, `v`, `on` |
| `hc_project_mean` | `M`(range) `n` `hc` `scale`:f64 `dtype` | `h`:inout, `v`, `on` (device-only: GLP's fold site, the streams' mean projected and the one term subtracted from every stream) |
| `hc_cast_route` | `M`(range) `n` `hc` `n_routes` `max_slots` `min_margin`:f64 `dtype` `ood_rank`/opt `ood_max_dist`:f64/opt `ood_norm`/opt | `h`, `rtbl`, `on` → `seq_route`, `ood_basis`?, `ood_inv_std`?, `trace_out`? |
| `hc_cast_add` | `M`(range) `n` `hc` `n_routes` `n_experts` `max_slots` `scale`:f64 `dtype` | `h`:inout, `v`, `on`, `seq_route`, `rmap`, `ecfg`? |
| `hc_token_gate_eval` | `M`(range) `n` `hc` `n_gates` `dtype` `eval_mask`/opt `raw_mode`/opt | `h`, `gtbl`, `gcfg`, `on` → `row_gates` |
| `hc_token_gate_pid` | `M`(range) `n_gates` `max_slots` `pid_hist` `eval_mask`/opt | `row_gates`:inout, `pid_cfg`, `gcfg`, `on`, `cu_seqlens`, `num_accepted`?, `pid_state`:inout |
| `hc_token_gate_add` | `M`(range) `n` `hc` `n_gates` `scale`:f64 `dtype` `gate_mask`/opt | `h`:inout, `v`, `row_gates`, `gsteer`? |
| `hc_cast_tgate_add` | `M`(range) `n` `hc` `n_routes` `n_experts` `max_slots` `n_gates` `scale`:f64 `tscale`:f64 `dtype` `gate_mask`/opt | `h`:inout, `v`, `on`, `seq_route`, `rmap`, `tv`, `row_gates`, `ecfg`?, `gsteer`? |
| `raon_mhc_route` | `M`(range) `n` `streams` `dtype` `eps`:f64 `post_factor`:f64 | `stream`, `fn`w, `scale`w, `base`w → `h_pre`, `h_post`, `h_res` (fused selector: fn rows phi_pre\|phi_post\|phi_z, scale (a_pre, a_post, a_z, eta), base b_pre\|b_post\|b_z; GEMM in model dtype rounded before its RMS scale; f32 gates and Helmert chart coefficients) |
| `raon_mhc_agg` | `M`(range) `n` `streams` `dtype` | `stream`, `h_pre` → `y` (gate-weighted sum of the streams, one rounding) |
| `raon_mhc_mix` | `M`(range) `n` `streams` `dtype` | `stream`, `branch`, `h_post`, `h_res` → `out` (`h_res @ stream + h_post ⊗ branch`, one rounding) |
| `wres_read` | `M`(range) `n` `streams` `dtype` | `s`, `r`w → `y` (NemoChonk wide residual read: `sum_k bf16(sigmoid(r_k)) * s_k`, one rounding; factors not normalised) |
| `wres_write` | `M`(range) `n` `streams` `max_forget`:f64 `dtype` | `u`, `u2`?, `w`w, `ret`w, `s`:inout (`s_k = rd(rd(s_k*gamma_k) + U*beta_k)`, `beta = 2 sigmoid(w)`, `gamma = 1 - max_forget*sigmoid(-ret)`, `U = rd(u + u2)` when `u2` is present) |
| `layernorm` | `M`(range) `n` `eps`:f64 `dtype` | `x`, `w`w, `b`w? → `y` |
| `grid_embed` | `M`(range) `n` `side` `dtype` | `x`:inout, `table`w, `coord` |
| `grid_embed_pad` | `M`(range) `n` `side` `dtype` | `x`:inout, `table`w, `coord` |
| `window_order` | `M`(range) `window` | `crd`, `cu`? → `idx`, `inv`, `pos`, `cuw` |
| `grid_embed_aa` | `M`(range) `n` `side` `dtype` | `x`:inout, `table`w, `coord` |
| `grid_embed_cpe` | `M`(range) `n` `side` `dtype` `n_prefix`/opt | `x`:inout, `table`w, `coord`, `prefix`w? |
| `grid_embed_hw` | `M`(range) `n` `side` `dtype` `n_prefix`/opt | `x`:inout, `table`w, `coord`, `prefix`w? |
| `posemb_resample` | `S_h` `S_w` `T_h` `T_w` `n` `dtype` | `table`w → `y` |
| `grid_embed_sf` | `M`(range) `n` `side` `dtype` `offset`:f64/opt | `x`:inout, `table`w, `coord` |
| `add` | `M`(range) `n` `dtype` `div`:f64/opt | `a`, `b` → `y` |
| `mul` | `M`(range) `n` `dtype` | `a`, `b` → `y` |
| `silu_mul` | `M`(range) `n` `dtype` | `gate_up` → `y` (splits `[M,2n]` into gate·up) |
| `situ_mul` | `M`(range) `n` `dtype` `gate_cap`:f64/opt `up_cap`:f64/opt | `gate_up` → `y` (splits `[M,2n]` into SiTU(gate, up): `capped(gate)·sigmoid(gate)·capped(up)`, a cap of 0 none) |
| `swiglu_clamped` | `M`(range) `n` `limit`:f64 `dtype` | `gate_up` → `y` |
| `swiglu_oss` | `M`(range) `n` `alpha`:f64 `limit`:f64 `dtype` | `gate_up` → `y` |
| `swiglu_step` | `M`(range) `n` `limit`:f64 `dtype` | `gate_up` → `y` |
| `mul_weight` | `M`(range) `n` `dtype` `scalar`/opt | `x`, `w`w → `y` (w one element or one row) |
| `act_mul` | `M`(range) `n` `act` `dtype` | `a`, `b` → `y` (act(a)·b, two operands) |
| `seg_mean` | `M`(range) `n` `dtype` | `x`, `cu_seqlens` → `y` (one mean row a segment) |
| `stats_pool` | `M`(range) `n` `dtype` | `x`, `cu_seqlens` → `y` (mean and unbiased std, a row a segment) |
| `seg_softmax_pool` | `M`(range) `n` `dtype` | `score`, `v`, `cu_seqlens` → `y` (one softmax-weighted row a segment) |
| `seg_mean_bf16_sum` | `M`(range) `n` `dtype` | `x`, `cu_seqlens` → `y` (BF16 sum, then BF16 quotient) |
| `pool_rows` | `M`(range) `n` `k` `mult`:f64/opt `dtype` | `x` → `y` (one mean row a window of k rows) |
| `pool_cols` | `M`(range) `n` `k` `mult`:f64/opt `dtype` | `x` → `y` (one mean column a window of k columns) |
| `relu` | `M`(range) `n` `dtype` | `x` → `y` |
| `relu2_clamped` | `M`(range) `n` `limit`:f64 `round`/opt `dtype` | `x` → `y` (`max(limit·tanh(x/limit), 0)²` in f32, rounded once; `round` 1 rounds the clamp to y's dtype before squaring) |
| `clamp` | `M`(range) `n` `dtype` | `x`, `lo`w, `hi`w → `y` |
| `conv2d` | `M`(range) `width` `cin` `cout` `kh` `kw` `stride` `pad` `cu_div`/opt `valid_stride`/opt `dtype` `t_last`/opt `act`/opt `stride_w`/opt `groups`/opt | `x`, `w`w, `cu_seqlens`, `valid`? → `y`; `b`w? |
| `conv2d_unfold` | `M`(range) `width` `cin` `kh` `kw` `stride` `pad` `cu_div`/opt `valid_stride`/opt `t_last`/opt `dtype` | `x`, `cu_seqlens`, `valid`? → `y` |
| `pixtral_merge` | `M`(range) `n` `merge` `dtype` | `x`, `coord` → `y` |
| `conv1d_dw` | `M`(range) `n` `k` `causal`/opt `pad`/opt `cu_div`/opt `dil`/opt `dtype` | `x`, `w`w, `cu_seqlens` → `y`; `b`w? |
| `rel_sinusoid` | `M`(range) `n` `max_timescale`:f64/opt `dtype` | → `y` |
| `gelu_mul` | `M`(range) `n` `dtype` | `gate_up` → `y` (splits `[M,2n]` into gelu·up, tanh approx) |
| `seg_sinusoid` | `M`(range) `n` `period` `max_timescale`:f64/opt `cu_div`/opt `dtype` | `cu_seqlens` → `y` |
| `gelu` / `silu` | `M`(range) `n` `dtype` | `x` → `y` |
| `gelu_quick` | `M`(range) `n` `dtype` | `x` → `y` |
| `add_scaled` | `M`(range) `n` `alpha`:f64 `dtype` | `a`, `b` → `y` |
| `cast` | `M`(range) `n` `from` `to` | `x` → `y` |
| `softmax` | `M`(range) `n` `dtype` | `x` → `y` |
| `sigmoid` | `M`(range) `n` `dtype` | `x` → `y` |
| `logit_softcap` | `M`(range) `n` `cap`:f64 `dtype` | `x` → `y` |
| `multimax` | `M`(range) `n` `dtype` | `x`, `r`w, `t`w → `y` |
| `scale` | `M`(range) `n` `dtype` | `x`, `s`w → `y` |
| `silu` | `M` `n` `dtype` | `x` → `y` |
| `fill` | `M`(range) `n` `dtype` `value`:f64/opt | → `y` |
| `norm_add_norm` | `M`(range) `n` `eps`:f64 `dtype` | `a`, `w_a`w, `x`:inout, `w_y`w → `y` |
| `norm_add_norm_route` | `M`(range) `n` `eps`:f64 `dtype` `mult`:f64 `group` | `a`, `w_a`w, `x`:inout, `w_y`w → `y`; `w_r`w → `r`; `w_e`w → `q`, `qs` |
| `norm_add_norm_route_i8g` | `M`(range) `n` `eps`:f64 `dtype` `mult`:f64 `group` | `a`, `w_a`w, `x`:inout, `w_y`w → `y`; `w_r`w → `r`; `w_e`w → `q`, `qs` (`q` int8) |
| `join_add_scale` | `M`(range) `n` `eps`:f64 `dtype` | `d`, `w_d`w, `r`, `w_r`w, `w_j`w, `x`:inout, `s`w, `w_n`w? → `y`? |
| `expert_scale` | `M`(range) `n_expert` `top_k` `dtype` | `ids`, `w_e`w, `ew`:inout |
| `attn_paged_qrow` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out` |
| `attn_paged_quant_i8` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out`, `q8`, `q8_scale` |
| `attn_paged_tree` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out`; `spec_parent` |
| `attn_paged_qrow_tree` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out`; `spec_parent` |
| `attn_paged_ahead` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out` |
| `attn_paged_qrow_ahead` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out` |

## Quantisation and rotation

Activation quantisers, FWHT/block rotations, and KV/state packing (see `docs/IQR.md`, `docs/MOE-W4.md`).

| op | params | operands |
|---|---|---|
| `quant_act_i8` | `M`(range) `n` `group` `dtype` | `x` → `q`, `scale`, `asum`? |
| `quant_act_i8g` | `M`(range) `n` `group` `dtype` | `x` → `q`, `scale` |
| `had_quant_act_i8` | `M`(range) `n` `group` `dtype` | `x` → `q`, `scale` |
| `rmsnorm_had_quant_i8` | `M`(range) `n` `eps`:f64 `group` `dtype` `wadd`:f64/opt | `x`, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`? |
| `gated_had_quant_i8` | `M`(range) `n` `group` `dtype` `act`:str/opt `mode`/opt `gate_cap`:f64/opt `up_cap`:f64/opt | `a`, `b`? → `q`, `scale` |
| `dequant` | `M`(range) `n` `group` `dtype` | `q`, `scale` → `y` |
| `gram_accum` | `M`(range) `n` `group` `dtype` `upper`/opt | `a`, `a_scale`?, `h`:inout |
| `quant_act_fp8` | `M` `n` `group` `dtype` `ue8m0`/opt | `x` → `q`, `scale` |
| `quant_act_fp8_token` | `M` `n` `group` `dtype` | `x` → `q`, `scale` |
| `had_quant_act_fp8` | `M` `n` `group` `dtype` `chained`/opt | `x` → `q`, `scale` |
| `quant_cols_fp8` | `M` `n` `dtype` | `x` → `y`, `scale` |
| `rmsnorm_quant_fp8` | `M` `n` `eps`:f64 `group` `dtype` `wadd`:f64/opt | `x`, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`? |
| `gated_quant_fp8` | `M` `n` `group` `dtype` `act`:str/opt `gate_cap`:f64/opt `up_cap`:f64/opt `ue8m0`/opt | `gate_up` → `q`, `scale`, `out_bf16`? |
| `gated_had_quant_fp8` | `M` `n` `group` `dtype` `act`:str/opt | `gate_up` → `q`, `scale`, `out_bf16`? |
| `gemm_nt_q_gated` | `M` `N` `K` `group` `dtype` `act` | `a`, `a_scale`, `b`w, `b_scale`w → `q`, `scale`, `out_bf16`? |
| `gemm_nt_q_quant_fp8` | `M` `N` `K` `group` `out_group` `ue8m0`/opt `dtype` | `a`, `a_scale`, `b`w, `b_scale`w → `q`, `scale`, `out_bf16`? |
| `gemm_nt_q_relu2_had_i8g` | `M` `N` `K` `group` `limit`:f64 `round`/opt `dtype` | `a`, `a_scale`, `b`w, `b_scale`w → `q`, `scale`, `out_bf16`? |
| `had_quant_act_i8g` | `M` `n` `group` `dtype` `chained`/opt | `x` → `q`, `scale` |
| `gated_had_quant_i8g` | `M` `n` `group` `dtype` `act`:str/opt | `gate_up` → `q`, `scale`, `out_bf16`? |
| `swiglu_clamped_had_quant_i8g` | `M`(range) `n` `limit`:f64 `group` `dtype` | `gate_up` → `q`, `scale`, `out_bf16`? |
| `rmsnorm_had_quant_i8g` | `M` `n` `eps`:f64 `group` `dtype` `wadd`:f64/opt `chained`/opt | `x`, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`? |
| `gate_quant_fp8` | `M` `n` `group` `dtype` `act`:str/opt | `gate`, `x` → `q`, `scale`, `out_bf16`? |
| `gate_had_quant_i8g` | `M` `n` `group` `dtype` `act`:str/opt | `gate`, `x` → `q`, `scale`, `out_bf16`? |
| `rmsnorm_quant_i8` | `M` `n` `eps`:f64 `dtype` `wadd`:f64/opt | `x`, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`?; `w_post`w?, `scalar`w? |
| `rmsnorm_quant_i8g` | `M` `n` `eps`:f64 `dtype` `wadd`:f64/opt | `x`, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`?; `w_post`w?, `scalar`w? |
| `gelu_mul_quant_i8` | `M` `n` `dtype` | `gate_up` → `q`, `scale`, `out_bf16`? |
| `gelu_mul_quant_i8g` | `M` `n` `dtype` | `gate_up` → `q`, `scale`, `out_bf16`? |
| `gemm_nt_q_dual` | `M`(range) `N` `N2` `K` `group` `dtype` | `a`, `a_scale`, `b`w, `b_scale`w → `y`; `b2`w, `b2_scale`w → `y2` |
| `dequant_w4` | `N` `K` `group` `dtype` `twos` | `wq`w, `ws`w → `y` |
| `had_rotate` | `M`(range) `n` `block` `inverse`/opt `dtype` | `x`, `signs`w? → `y` (each row's `block`-wide groups by the orthonormal Walsh-Hadamard transform, the signs before it, or with `inverse` 1 after it: the input of a linear trained in a Walsh-Hadamard basis, as Ternary Bonsai's are, and a row looked up from a token table stored in it; `y` may be `x`) |

## GEMM

Dense, quantised, trellis (`exl3i`), GGML and batched matrix multiplications.

| op | params | operands |
|---|---|---|
| `gemm_nt` | `M`(range) `N` `K` `dtype` | `a`, `b`w → `y` |
| `gemm_nt_multi` | `M`(range) `K` `N0` `N1`/opt `N2`/opt `dtype` `src0`/opt `src1`/opt `src2`/opt | `a0`, `b0`w, `b1`w?, `b2`w?, `y0`, `y1`?, `y2`?, `a1`? |
| `gemm_nt_f32` | `M`(range) `N` `K` `dtype` `weight_bf16`/opt `w_dtype`:str/opt | `a`, `b`w → `y` |
| `gemm_nt_bias` | `M`(range) `N` `K` `dtype` `act`/opt `allow_split_k`/der | `a`, `b`w, `bias`w, `res`? → `y` (set `allow_split_k=0` to require unsplit accumulation, or omit it for automatic selection) |
| `gemm_nt_q` | `M`(range) `N` `K` `group` `dtype` `pb1`/opt `pb2`/opt `split_n`/opt `w_rb`/opt | `a`, `a_scale`?, `b`w, `b_scale`w → `y`; `a_sum`?, `b_ref`w? |
| `gemm_nt_q_bias` | `M`(range) `N` `K` `group` `dtype` | `a`, `a_scale`, `b`w, `b_scale`w, `bias`w → `y` |
| `gemm_nt_ggml` | `M`(range) `N` `K` `type` `dtype` `fma`/opt | `a`, `w`w → `y` |
| `gemm_nt_q_multi` | `M`(range) `K` `group` `dtype` `N0` `N1`/opt `N2`/opt `N3`/opt `N4`/opt `src0`/opt `src1`/opt `src2`/opt `src3`/opt `src4`/opt | `a0`, `a0_scale`, `a1`?, `a1_scale`?, `a2`?, `a2_scale`?, `b0`w, `b0_scale`w, `b1`w?, `b1_scale`w?, `b2`w?, `b2_scale`w?, `b3`w?, `b3_scale`w?, `b4`w?, `b4_scale`w? → `y0`, `y1`?, `y2`?, `y3`?, `y4`? |
| `lora_shrink` | `M`(range) `K` `R` `S` `group`/opt `dtype` | `a`, `a_scale`?, `slot`, `lora_a` → `t` |
| `lora_expand` | `M`(range) `N` `R` `S` `dtype` | `t`, `slot`, `lora_b`, `scale`, `y`:inout |
| `lora_expand_mm` | `M`(range) `N` `R` `S` `dtype` | `t`, `slot`, `lora_b`, `scale`, `y`:inout |
| `kv_len_trim` | `trim` `max_seqs` | `seqused`, `tail` → `out` |
| `prefetch` | `bytes` `blocks`/opt | `w`w |

## Attention

Paged decode/prefill attention, MLA, sliding-window/ring/sink attention, KV store and host-streamed KV resolve (see `docs/KV-STREAMING.md`).

| op | params | operands |
|---|---|---|
| `attn_paged` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out` |
| `attn_paged_anchor_window` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out` (`attn_paged`'s) |
| `attn_paged_sink` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`?, `sinks`w → `out` |
| `attn_paged_rel` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt `d_rel` `extent` | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`?, `r`, `rel_proj`w, `sink` → `out` |
| `attn_dense` | `M`(range) `head_dim` `gqa` `causal` `dtype` `scale`:f64/opt `max_seqlen`/opt `window`/opt `cu_div`/opt `block`/opt `window_right`/opt | `q`, `k`, `v`, `cu_seqlens` → `out` |
| `attn_dense_rope` | `M`(range) `head_dim` `n_head` `rot` `mode` `dtype` `scale`:f64/opt `max_seqlen` | `q`, `k`, `v`, `cos_sin`, `positions`, `cu_seqlens` → `out` |
| `attn_cross` | `M`(range) `head_dim` `gqa` `causal` `dtype` `scale`:f64/opt | `q`, `k`, `v`, `cu_seqlens`, `cu_k` → `out` |
| `attn_na3d` | `M`(range) `head_dim` `kt` `kh` `kw` `dtype` `scale`:f64/opt | `q`, `k`, `v`, `geom` → `out` |
| `attn_local_rel` | `M`(range) `head_dim` `n_head` `left` `right` `softcap`:f64 `cu_div`/opt `dtype` | `q`, `k`, `v`, `relk`, `pds`w, `cu_seqlens` → `out` |
| `sam_attn` | `M`(range) `head_dim` `n_head` `grid_h` `grid_w` `window` `scale`:f64 `dtype` | `q`, `k`, `v`, `cu_seqlens`, `out`, `rel_pos_h`w, `rel_pos_w`w |
| `kv_store` | `M`(range) `head_dim` `n_head_kv` `block_size` `kv_dtype` `k_scale`:f64/opt `v_scale`:f64/opt `rope_dim`/opt | `k`, `v`, `slot_mapping`, `kv_cache`:inout |
| `kv_store_fp8ds` | `M`(range) `head_dim` `block_size` | `k`, `v`, `slot_mapping`, `kv_cache`:inout (one K/V head as K e4m3, V e4m3, then an f32 scale per 128 values: 528 bytes at head_dim 256) |
| `rmsnorm_kv_store` | `M`(range) `n` `head_dim` `n_head_kv` `block_size` `kv_dtype` `eps`:f64 `wadd`:f64/opt `dtype` `k_scale`:f64/opt `v_scale`:f64/opt | `x`, `w`w, `y`, `slot_mapping`, `kv_cache`:inout |
| `kv_store_streamed` | `M`(range) `head_dim` `n_head_kv` `block_size` `kv_dtype` `k_scale`:f64/opt `v_scale`:f64/opt `rope_dim`/opt | `k`, `v`, `slot_mapping`, `kv_cache`:inout, `res`:inout, `host`:inout, `slot_block`?:inout |
| `rope` | `M`(range) `head_dim` `n_head` `n_head_kv` `theta`:f64 `scale`:f64 `mode` `rotary_dim`/opt `sections`/opt `yarn_factor`:f64/opt `yarn_low`:f64/opt `yarn_high`:f64/opt `yarn_magnitude`:f64/opt `ladder`/opt `llama3_factor`:f64/opt `llama3_low`:f64/opt `llama3_high`:f64/opt `llama3_orig`:f64/opt `rotary_offset`/opt `inverse`/opt | `qkv`:inout, `positions` |
| `rope_rows` | `M`(range) `head_dim` `n_head` `n_head_kv` `theta`:f64 `scale`:f64 `mode` `rotary_dim`/opt `sections`/opt `yarn_factor`:f64/opt `yarn_low`:f64/opt `yarn_high`:f64/opt `yarn_magnitude`:f64/opt `ladder`/opt `llama3_factor`:f64/opt `llama3_low`:f64/opt `llama3_high`:f64/opt `llama3_orig`:f64/opt `rotary_offset`/opt `inverse`/opt | `qkv`:inout, `positions` (the same rotation; at 64+ rows and 4+ heads one angle a (token, pair), byte-identical) |
| `rope_table` | `M`(range) `rot` `theta`:f64 `scale`:f64 `dtype` `yarn_factor`:f64/opt `yarn_low`:f64/opt `yarn_high`:f64/opt `yarn_magnitude`:f64/opt `head_dim`/opt `ladder`/opt | `positions` → `cos_sin` |
| `rope_rows` | `M`(range) `n_head` `head_dim` `rot` `off` `mode` `inverse` `dtype` | `x`:inout, `cos_sin`, `positions` |
| `quant_roundtrip` | `M`(range) `n` `block` `format`:str `scale`:str `dtype` | `x`:inout |
| `rope_rows_roundtrip` | `M`(range) `n_head` `head_dim` `rot` `off` `mode` `inverse` `block` `format`:str `scale`:str `dtype` | `x`:inout, `cos_sin`, `positions` (device-only: rope_rows then quant_roundtrip over n_head * head_dim columns) |
| `rmsnorm_rope_roundtrip` | `M`(range) `n` `eps`:f64 `n_head` `head_dim` `rot` `off` `mode` `inverse` `block` `format`:str `scale`:str `dtype` `wadd`:f64/opt `mult`:f64/opt | `x`, `w`w → `y`; `cos_sin`, `positions` (device-only: rmsnorm, then rope_rows and quant_roundtrip over y; n = n_head * head_dim) |
| `softmax_pool` | `M`(range) `n` `ratio` `dtype` | `stage` → `out`; `page`? |
| `attn_sparse_sink` | `M`(range) `heads` `dim` `window` `ratio` `topk` `scale`:f64 `dtype` `latent_format`/opt | `q`, `window_cache`, `window_bt`, `window_used`, `comp_cache`?, `comp_bt`?, `sel`?, `positions`, `cu_seqlens`, `sinks`w → `out` |
| `index_score` | `M`(range) `heads` `dim` `ratio` `width` `wscale`:f64 `dtype` `row_part`/opt `key_format`/opt `block`/opt | `q`, `w`, `index_cache`, `bt`, `positions`, `cu_seqlens`, `keep`? → `score` |
| `index_candidates` | `M`(range) `width` `block` `topk_blocks` `ratio` | `score`, `positions` → `keep` |
| `index_topk` | `M`(range) `width` `topk` `ratio` `block`/opt | `score`, `keep`?, `positions` → `sel` |
| `entry_store` | `M`(range) `n` `block_size` `dtype` `format`/opt | `x`, `page`, `cache`:inout |
| `token_map` | `M`(range) `n_vocab` | `ids`, `table`w → `mapped` |
| `stream_gate_add` | `M`(range) `n` `hc` `eps`:f64 `gate_eps`:f64 `dtype` | `h`, `k`, `v`, `w`w → `out` |
| `position_scale` | `M`(range) `n` `original` `beta`:f64 `dtype` | `x`:inout, `positions` |
| `embed_attn` | `M`(range) `head_dim` `gqa` `causal` `max_seqlen`/opt `dtype` `scale`:f64/opt | `q`, `k`, `v`, `cu_seqlens` → `out` |
| `ministral_rope` | `M`(range) `head_dim` `n_head` `n_head_kv` `theta`:f64 `dtype` `yarn_factor`:f64/opt `yarn_low`:f64/opt `yarn_high`:f64/opt `yarn_magnitude`:f64/opt | `qkv`:inout, `pos` |
| `pixtral_rope` | `M`(range) `head_dim` `n_head` `theta`:f64 `dtype` | `qkv`:inout, `coord` |
| `qk_norm_rope` | `M`(range) `head_dim` `n_head` `n_head_kv` `theta`:f64 `eps`:f64 `scale`:f64/opt `mode`/opt `rotary_dim`/opt `wadd`:f64/opt `v_norm`/opt `sections`/opt `comps`/opt | `qkv`:inout, `positions`?, `q_w`w?, `k_w`w? |
| `qkv_norm_rope` | `M`(range) `head_dim` `n_head` `n_head_kv` `theta`:f64 `eps`:f64 `scale`:f64/opt `mode`/opt `rotary_dim`/opt `ladder`/opt `wadd`:f64/opt `q_mult`:f64/opt `v_from_k`/opt `v_norm`/opt `dtype` `yarn_*`:f64/opt | `q`:inout, `k`:inout, `v`:inout, `positions`?, `q_w`w?, `k_w`w? |
| `q_norm_rope` | `M`(range) `head_dim` `n_head` `theta`:f64 `eps`:f64 `scale`:f64/opt `mode`/opt `rotary_dim`/opt `ladder`/opt `wadd`:f64/opt `dtype` | `q`:inout, `positions`, `q_w`w |
| `qkv_norm_rope_kv_store` | `M`(range) `head_dim` `n_head` `n_head_kv` `theta`:f64 `eps`:f64 `scale`:f64/opt `mode`/opt `rotary_dim`/opt `ladder`/opt `wadd`:f64/opt `q_mult`:f64/opt `v_from_k`/opt `dtype` `v_norm`/opt `block_size` `kv_dtype` `k_scale`:f64/opt `v_scale`:f64/opt `yarn_*`:f64/opt | `q`:inout, `k`:inout, `v`:inout, `positions`?, `q_w`w?, `k_w`w?, `slot_mapping`, `kv_cache`:inout |
| `attn_paged_gate_quant` | `q_len`(range) `head_dim` `gqa` `block_size` `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt:capacity `group` `act` | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out`; `gate` → `q8`, `q8_scale` |
| `attn_paged_gate_had_quant` | `q_len`(range) `head_dim` `gqa` `block_size` `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt:capacity `group` `act` | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out`; `gate` → `q8`, `q8_scale` |
| `qk_norm_rope_gate` | `M` `head_dim` `n_head` `n_head_kv` `rot` `q_dtype` `eps`:f64/opt `wadd`:f64/opt `cs_f32`/opt `pos_i64`/opt `no_norm`/opt | `q_gate`?, `k`, `cos_sin`, `positions`, `q_w`w?, `k_w`w? → `q_out`?, `k_out`, `gate_out`? |
| `qk_norm_rope_gate_kv_store` | `M` `head_dim` `n_head` `n_head_kv` `rot` `q_dtype` `eps`:f64/opt `wadd`:f64/opt `cs_f32`/opt `pos_i64`/opt `no_norm`/opt `block_size` `kv_dtype` `k_scale`:f64/opt `v_scale`:f64/opt | `q_gate`?, `k`, `cos_sin`, `positions`, `q_w`w?, `k_w`w? → `q_out`?, `k_out`, `gate_out`?; `v`, `slot_mapping`, `kv_cache`:inout |
| `qk_norm_rope_gate_kv_store_streamed` | `M` `head_dim` `n_head` `n_head_kv` `rot` `q_dtype` `eps`:f64/opt `wadd`:f64/opt `cs_f32`/opt `pos_i64`/opt `no_norm`/opt `block_size` `kv_dtype` `k_scale`:f64/opt `v_scale`:f64/opt | `q_gate`?, `k`, `cos_sin`, `positions`, `q_w`w?, `k_w`w? → `q_out`?, `k_out`, `gate_out`?; `v`, `slot_mapping`, `kv_cache`:inout, `res`:inout, `host`:inout, `slot_block`?:inout |

## Image generation

2D VAE, AdaLN/timestep modulation, patchify/unpatchify and spatial conv/upsample ops for image DiTs.

| op | params | operands |
|---|---|---|
| `ln_mod` | `M`(range) `n` `eps`:f64 `dtype` | `x`, `s`, `cu_seqlens` → `y` |
| `gate_add` | `M`(range) `n` `dtype` `act`/opt | `y`, `g`, `cu_seqlens`, `x`:inout |
| `ln_mod_had_quant_i8g` | `M`(range) `n` `eps`:f64 `group` `gated` `dtype` | `y`?, `g`?, `s`, `cu_seqlens`, `x`:inout → `q`, `scale`, `z`? |
| `timestep_embed` | `M`(range) `n` `scale`:f64 `max_period`:f64 `round`/opt `clamp_min`:f64/opt `curve`/opt `dtype` | `t` → `y`, `table`w? |
| `gather_rows2` | `M`(range) `n` `dtype` | `a`, `b`, `idx` → `y` |
| `table_add` | `M`(range) `n` `L` `dtype` | `x`, `t`w → `y` |
| `mix_rows` | `M`(range) `n` `k` `dtype` | `x`, `w`w → `y` |
| `chan_stats` | `M`(range) `n` `mode` `var`/opt `eps`:f64/opt `dtype` | `x`, `mean`w, `s`w → `y` |
| `seg_groupnorm` | `M`(range) `n` `eps`:f64 `dtype` | `x`, `w`w, `b`w, `cu_seqlens`, `mask`? → `y` (a clip-wide GroupNorm whose statistics leave the masked rows out) |
| `subframe_expand` | `M`(range) `n` `mult` `dtype` | `x`, `w`w → `y` (one encoder row's `mult` subframes, each the row's projection plus its own learned embedding) |
| `lane_gather` | `M`(range) `n` `stride` `dtype` | `src`, `lane`, `cu_seqlens` → `y` |
| `lane_store` | `M`(range) `n` `stride` `dtype` | `src`, `lane`, `dst`:inout |
| `randn_lanes` | `M`(range) `n` `stride` `dtype` | `flags`, `seed`, `lane`, `cu_seqlens`, `dst`:inout, `sigma`?, `inp_lat`? |
| `flow_euler` | `M`(range) `n` `stride` `dtype` `renorm`/opt | `v`, `sigma`, `sigma_next`, `cfg`, `pair`, `lane`, `flags`, `seed`, `cu_seqlens`, `inp_lat`?, `inp_mask`?, `state`:inout, `preview`:inout? |
| `flow_sampler` | `M`(range) `n` `stride` `dtype` | `v`, `sigma`, `sigma_next`, `sigma_prev`, `sigma_prev2`, `cfg`, `pair`, `lane`, `flags`, `seed`, `sampler`, `step`, `cu_seqlens`, `state`:inout, `hist`:inout, `preview`:inout?, `inp_lat`?, `inp_mask`? |
| `kd_input` | `M`(range) `n` `stride` `dtype` | `sigma`, `pair`, `lane`, `flags`, `seed`, `cu_seqlens`, `state`:inout → `y` |
| `kd_step` | `M`(range) `n` `stride` `pred` `dtype` | `out`, `sigma`, `sigma_next`, `sigma_prev`, `cfg`, `pair`, `lane`, `flags`, `seed`, `sampler`, `step`, `cu_seqlens`, `state`:inout, `hist`:inout, `preview`:inout? |
| `chan_affine` | `M`(range) `n` `mul` `add` `mode` `dtype` `round`/opt | `x` → `y` |
| `conv2d_nhwc` | `M`(range) `cin` `cout` `k` `stride` `pad` `up` `dtype` | `x`, `w`w, `b`w → `y` |
| `im2col_nhwc` | `M`(range) `cin` `k` `stride` `pad` `up` `dtype` `dil`/opt | `x` → `y` |
| `max_pool_nhwc` | `M`(range) `cin` `k` `stride` `dtype` | `x` → `y` (torch's ceil-mode max pool, no padding) |
| `pixel_unshuffle` | `M`(range) `C` `r` `dtype` | `x` → `y` |
| `pixel_shuffle` | `M`(range) `C` `r` `dtype` | `x`, `res`? → `y` |
| `conv2d_dw` | `M`(range) `n` `width` `k` `act` `dtype` | `x`, `w`w, `b`w?, `g`? → `y` (depthwise k x k over row-held pixels, then act and gate) |
| `wavelet_blur` | `M`(range) `n` `dtype` | `x`, `geom` → `y` (a dilated 3 x 3 binomial blur of each frame, edges replicated) |
| `attn_swin` | `M`(range) `head_dim` `n_head` `width` `win_h` `win_w` `shift_h` `shift_w` `scale`:f64 `dtype` | `q`, `k`, `v`, `bias`w → `out` (shifted-window attention, position-bias table, Swin masks) |
| `attn_xca_map` | `M`(range) `head_dim` `n_head` `dtype` | `q`, `k`, `temp`w → `A` (channel attention's map, f32) |
| `attn_xca_apply` | `M`(range) `head_dim` `n_head` `dtype` | `A`, `v` → `out` |
| `gate_mix` | `M`(range) `n` `dtype` | `a`, `gc`, `b`, `gr` → `y` (a gc[col] + b gr[row]) |
| `l2norm_chan` | `M`(range) `n` `act` `dtype` `round_length`/opt | `x`, `gamma`w → `y` |
| `d2s_add` | `M`(range) `cin` `cout` `ft` `dtype` | `x`, `y`:inout |
| `s2d_avg_add` | `M`(range) `cin` `cout` `ft` `dtype` | `x`, `y`:inout |
| `to_rgba8` | `M`(range) `n` `dtype` | `x` → `y` |
| `gelu_tanh` | `M`(range) `n` `dtype` | `x` → `y` |
| `scatter_add_rows` | `M`(range) `n` `dtype` | `v`, `idx`, `x`:inout |
| `attn_prefix_self` | `q_len` `head_dim` `gqa` `block_size`/der `causal` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `qk`/opt `pv`/opt | `q`, `k`, `v`, `kv_cache`?, `block_table`?, `seqused`?, `cu_seqlens`, `k_descale`?, `v_descale`?, `k_i8`?, `k_scale`? → `out`, `v_scale`? |

## Audio generation

1D conv/Snake/vocoder/mel/codebook ops for TTS, ASR and music generation.

| op | params | operands |
|---|---|---|
| `conv1d` | `M`(range) `cin` `cout` `k` `dil` `act`/opt `dtype` `causal`/opt `stride`/opt `pad`/opt `cu_div`/opt | `x`, `w`w, `cu_seqlens`, `res`? → `y`; `b`w? |
| `conv_t1d` | `M`(range) `cin` `cout` `stride` `dtype` `pad`/opt `k`/opt | `x`, `w`w, `b`w, `cu_seqlens` → `y` |
| `snake` | `M`(range) `n` `dtype` `log`/opt | `x`, `alpha`w → `y`; `beta`w? |
| `snake_aa` | `M`(range) `n` `ratio` `k` `log`/opt `dtype` | `x`, `alpha`w, `beta`w, `f_up`w, `f_down`w, `cu_seqlens` → `y` |
| `cfg_topk_sample` | `M`(range) `n_vocab` `k` `rep` `cond_k`/opt `cfg`:f64 `temp`:f64/opt `stream` `dtype` `sup_lo`/opt `sup_hi`/opt `penalty`:f64/opt `top_p`:f64/opt | `logits`, `seed`, `frame` → `ids`; `cfg`?, `lane`?, `hist`:inout? |
| `rvq_embed` | `M`(range) `n_embd` `n_codes` `vocab` `off0` `scale`:f64 `dtype` `round`/opt `clamp`/opt | `codes`, `t0`w, `t1`w → `y` |
| `vq_encode` | `M`(range) `n` `dim` `bins` `dtype` | `x`:inout, `in_w`w, `in_b`w, `cb`w, `out_w`w, `out_b`w → `codes` |
| `vq_euclidean` | `M`(range) `n` `bins` `dtype` | `x`:inout, `cb`w → `codes` |
| `elu` | `M`(range) `n` `dtype` | `x` → `y` |
| `frame_mix_store` | `M`(range) `n_embd` `L` `stride` `rep`/opt `dtype` | `hid`, `logits`w, `scale`w, `lane`, `frame`, `status`, `dst`:inout |
| `end_status` | `M`(range) `end` `rep` | `ids`, `lane`, `status`:inout |
| `stop_status` | `M`(range) `min_frame` `cap` | `logits`, `lane`, `frame`, `pos`, `ended`:inout, `status`:inout |
| `spec_polar` | `M`(range) `n` `dtype` `clip`:f64 | `x` → `y` |
| `irfft` | `M`(range) `n_fft` | `x`, `w`w → `y` |
| `istft_ola` | `M`(range) `n_fft` `hop` `lead` | `frames`, `w`w → `y` |
| `kaldi_fbank` | `M`(range) `frame` `shift` `bins` `n_mel` `cmn`/opt `dtype` | `x`, `basis`w, `mel`w → `y` |
| `gauss_sample` | `M`(range) `n` `stream` `min_std`:f64 `dtype` | `x`, `seed` → `y` |
| `ras_pick` | `M`(range) `win` `lo` `hi` `rep`/opt `clear`/opt | `first`, `alt`, `lane`, `hist`:inout → `ids` |
| `frame_store` | `M`(range) `n_codes` `stride` `rep`/opt `skip`/opt | `codes`, `lane`, `frame`, `status`, `dst`:inout |
| `resample_nearest` | `M`(range) `n` `dtype` | `x` → `y` |
| `fourier_embed` | `M`(range) `n` `round`/opt `dtype` | `t`, `w`w → `y` |
| `win_input` | `M`(range) `n_lat` `n_zero` `n_cond` `stride` `dtype` | `lat`, `cond`, `lat_cu`, `win_lane`, `pair` → `y` |
| `win_prep` | `M`(range) `n` `stride` `ov` `dtype` | `flags`, `t`, `seed`, `win_index`, `win_lane`, `pair`, `lat_cu`, `prev`, `noise`:inout, `lat`:inout |
| `win_finish` | `M`(range) `n` `n_cond` `stride` `ov` `dtype` | `flags`, `pair`, `win_lane`, `lat_cu`, `cond`, `lat`:inout, `prev`:inout, `prev_cond`:inout |
| `chan_split` | `M`(range) `n` `parts` `dtype` | `x` → `y` |
| `interleave2` | `M`(range) `dtype` | `a`, `b` → `y` |
| `iota` | `M`(range) `start` `step` `period`/opt | → `y` |
| `fsq_tanh_round` | `M`(range) `n` `scale`:f64 `dtype` | `x` → `y` |
| `cfg_zero_euler` | `M`(range) `n` `dtype` | `x`, `vel`, `cfg`, `dt`w → `y` |
| `cu_repeat` | `M`(range) `mult` | `len` → `y` |
| `int_affine` | `M`(range) `src` `mul` `add` | `x` → `y` |
| `sub_i32` | `M`(range) | `x`, `s` → `y` |

## Video generation

3D VAE, tiled encoding, latent upscaler and video sparse attention ops. `vsa_select` keeps each video query tile's top k tiles (`sparsity`, MiniMax-H3's VSA) or its top-CDF tiles unioned with a sliding-tile window (`cdf` and `sta_*`, Kandinsky's NABLA); `attn_vsa` without `sparsity` reads rows of any length, padded with -1. The `sol_*` ops decode one 5-latent block whole (Sol VAE): gather, window-local rotary positions, one attention segment, window-major permutation and its inverse, window cu boundaries, qkv reordering, and the unpatchify with the block's first 3 frames trimmed.

| op | params | operands |
|---|---|---|
| `rms_mod` | `M`(range) `n` `eps`:f64 `gated`/opt `dtype` `wadd`:f64/opt `norm_once`/opt `norm`/opt | `y`?, `g`?, `s`, `w`w?, `cu_seqlens`, `x`:inout → `z`, `colmap`? |
| `rms_mod_quant_i8` | `M`(range) `n` `eps`:f64 `group` `gated` `dtype` `wadd`:f64/opt `norm_once`/opt `norm`/opt | `y`?, `g`?, `s`, `w`w?, `cu_seqlens`, `x`:inout → `q`, `scale`, `z`?, `colmap`? |
| `rms_mod_had_quant_i8g` | `M`(range) `n` `eps`:f64 `group` `gated` `dtype` `wadd`:f64/opt `norm_once`/opt `norm`/opt | `y`?, `g`?, `s`, `w`w?, `cu_seqlens`, `x`:inout → `q`, `scale`, `z`?, `colmap`? |
| `flow_x0_step` | `M`(range) `n` `dtype` | `v`, `t`, `sigma`, `sigma_next`, `x`:inout |
| `flow_res_multistep` | `M`(range) `n` `dtype` | `v`, `x0`:inout, `sigma`, `r`, `hb1`, `hb2`, `order`, `x`:inout |
| `patch_unfold` | `M`(range) `C` `pt` `ph` `pw` `mul` `add` `dtype` | `x`, `geom` → `y` |
| `vtile_gather` | `M`(range) `n` `tile` `overlap` `frames` `period` `n_reg` `dtype` | `x`, `reg`w, `geom` → `y` |
| `vtile_stitch` | `M`(range) `tile` `overlap` `scale` `pt` `skip` `keep` `blend` `period` `mean` `std` | `x`, `geom`, `prev`:inout → `y` |
| `vtile_plan` | `M`(range) `tile` `overlap` `ratio` | `geom` → `y` |
| `vtile_crop` | `M`(range) `tile` `overlap` `ratio` `dtype` | `x`, `geom` → `y` |
| `vtile_join` | `M`(range) `tile` `overlap` `n` `dtype` | `x`, `geom` → `y` |
| `grid_pos3` | `M`(range) `T` `H` `W` `period` `scale`:f64 | → `y` |
| `sol_gather` | `M`(range) `n` `dtype` | `x`, `reg`w, `geom` → `y` |
| `sol_pos3` | `M`(range) `win` `scale`:f64 `shift`/opt `tshift`/opt | `geom` → `y` |
| `sol_cu` | `M`(range) | `geom` → `y` |
| `sol_perm` | `M`(range) `n` `win` `dtype` `shift`/opt `tshift`/opt `globals`/opt | `x`, `geom` → `y` |
| `sol_unperm` | `M`(range) `n` `win` `dtype` `shift`/opt `tshift`/opt `globals`/opt | `x`, `geom` → `y` |
| `sol_wcu` | `M`(range) `win` `shift`/opt `tshift`/opt `globals`/opt | `geom` → `y` |
| `sol_qkv_perm` | `M`(range) `head_dim` `n_head` | `x` → `y` |
| `sol_stitch` | `M`(range) `scale` `pt` `mean` `std` | `x`, `geom` → `y` |
| `vsa_select` | `M`(range) `head_dim` `tile_t` `tile_h` `tile_w` `patch` `sparsity`:f64/opt `scale`:f64/opt `cdf`:f64/opt `sta_t`/opt `sta_h`/opt `sta_w`/opt | `q`, `k`, `v`?, `segs`, `geom` → `sel`, `coarse`? |
| `attn_vsa` | `M`(range) `head_dim` `tile_t` `tile_h` `tile_w` `patch` `sparsity`:f64/opt `scale`:f64/opt `qk`/opt `pv`/opt | `q`, `k`, `v`, `segs`, `geom`, `sel`, `coarse`?, `gate`? → `out`, `k_i8`?, `k_scale`?, `v_scale`? |
| `conv3d_ndhwc` | `M`(range) `cin` `cout` `k` `kt` `dtype` `stride`/opt `stride_t`/opt `causal`/opt `pad`/opt `reflect`/opt `tpad`/opt `tpre`/opt | `x`, `w`w, `b`w, `geom`, `res`? → `y` |
| `attn_block_select` | `M`(range) `heads` `head_dim` `grid_h` `grid_w` `radius` `topk` | `q`, `k` → `p`, `mask`, `geom`? (positional slots: `q`, `k`, `p`, `mask`, `geom`?) |
| `attn_block_sparse` | `M`(range) `heads` `head_dim` `block` `dtype` | `q`, `k`, `v`, `mask`? → `out` |
| `group_norm` | `M`(range) `n` `groups` `eps`:f64 `act` `dtype` | `x`, `w`w, `b`w, `mod`?, `stats`:inout → `y` |
| `tconv_dw` | `M`(range) `n` `k` `dtype` | `x`, `w`w, `b`w, `geom` → `y` |
| `resize_bilinear` | `M`(range) `n` `dtype` | `x`, `geom` → `y` |
| `patch_fold` | `M`(range) `C` `pt` `ph` `pw` `mul` `add` `dtype` | `x`, `geom` → `y` |
| `flow_renoise` | `M`(range) `n` `stream` `dtype` | `sigma`, `seed`, `x`:inout |
| `cond_aug` | `M`(range) `n` `stream` `aug`:f64 `dtype` | `seed`, `x`:inout |

## Shape generation

3D mesh/shape generation ops (Hunyuan3D-2).

| op | params | operands |
|---|---|---|
| `point_fourier` | `M`(range) `n` `freqs` `pi`/opt `dtype` | `x` → `y` |

## LTX-2

Fractional-coordinate RoPE and audio-video cross-attention/modulation ops for LTX-2.5.

| op | params | operands |
|---|---|---|
| `rope_split` | `M`(range) `n_head` `head_dim` `dim` `n_dims` `theta`:f64 `max` `head0`/opt `dtype` | `x`:inout, `positions` |
| `head_gate` | `M`(range) `n_head` `head_dim` `dtype` | `g`, `x`:inout |
| `ltx_guide` | `M`(range) `n` `dtype` | `vc`, `vu`?, `vs`?, `vm`?, `scales`, `sched`, `stats`:inout, `x`:inout |
| `pixel_norm` | `M`(range) `n` `eps`:f64 `form` `act`/opt `ileave`/opt `dtype` `mult`:f64/opt | `x` → `y` |
| `d2s3d` | `M`(range) `C` `st` `sh` `sw` `drop`/opt `dtype` | `x`, `geom` → `y` |
| `s2d3d` | `M`(range) `C` `st` `sh` `sw` `tpre`/opt `group`/opt `mode` `add`/opt `dtype` | `x`, `geom`, `y`:inout |
| `pix_patch` | `M`(range) `p` `C` `order`/opt `dtype` | `x` → `y` |
| `stft_logmel` | `M`(range) `hop` `nfft` `n_mel` `ch` `dtype` | `x`, `basis`w, `mel`w → `y` |
| `bwe_up` | `M`(range) `ratio` `ch` `dtype` | `x`, `res` → `y` |
| `vol_index` | `M`(range) | `geom` → `y` |
| `tile_grid` | `M`(range) `tile` `stride` `rule`/opt `min`/opt `tile_t`/opt `stride_t`/opt `min_t`/opt `tail`/opt | `geom` → `y` |
| `tile_crop` | `M`(range) `C` `dtype` | `x`, `geom`, `box` → `y` |
| `tile_stitch` | `M`(range) `tile` `stride` `rule`/opt `min`/opt `tile_t`/opt `stride_t`/opt `min_t`/opt `scale` `scale_t`/opt `p` `C` `order`/opt `dtype` | `x`, `geom`, `first` → `y` |

## Mixture of experts

Router selection, token/expert dispatch, grouped GEMMs, scatter/gather and heat tracking (see `docs/MOE-W4.md`, `docs/IQR.md`).

| op | params | operands |
|---|---|---|
| `router_topk` | `M`(range) `n_expert` `top_k` `norm` `dtype` | `logits` → `expert_ids`, `expert_w` |
| `moe_scatter` | `M`(range) `n_expert` `top_k` `expert_base`/opt `protect`:str/opt | `expert_ids` → `sorted_tok`, `expert_offset`, `expert_count` |
| `router_topk_scatter` | `M`(range) `n_expert` `n_local`/opt `top_k` `norm` `dtype` `expert_base`/opt `protect`:str/opt | `logits` → `expert_ids`, `expert_w`, `sorted_tok`, `expert_offset`, `expert_count` |
| `router_gemm_topk_scatter` | `M`(range) `K` `n_expert` `n_local`/opt `top_k` `norm` `dtype` `expert_base`/opt `protect`:str/opt | `a`, `b`w, `gate_b`w? → `logits`, `expert_ids`, `expert_w`, `sorted_tok`, `expert_offset`, `expert_count`, `gate`? |
| `moe_gemm` | `M`(range) `N` `K` `n_expert` `top_k` `a_order` `dtype` | `a`, `w`wt, `sorted_tok`, `expert_offset` → `y` |
| `moe_gemm_ggml` | `M`(range) `N` `K` `n_expert` `top_k` `a_order` `type` `dtype` | `a`, `w`wt, `sorted_tok`, `expert_offset` → `y` |
| `router_sigmoid_topk` | `M`(range) `n_expert` `top_k` `norm` `route_scale`:f64 `dtype` `logit_bias`/opt | `logits`, `bias`w → `ids`, `weights` |
| `router_scored_topk` | `M`(range) `n_expert` `top_k` `norm` `route_scale`:f64 `score`:str `dtype` | `logits`, `bias`w → `ids`, `weights` |
| `router_sigmoid_group_topk` | `M`(range) `n_expert` `top_k` `n_group` `topk_group` `norm` `route_scale`:f64 `dtype` | `logits`, `bias`w → `ids`, `weights` |
| `router_sigmoid_group_topk_scatter` | `M`(range) `n_expert` `n_local`/opt `top_k` `n_group` `topk_group` `norm` `route_scale`:f64 `dtype` `expert_base`/opt `protect`:str/opt | `logits`, `bias`w → `ids`, `weights`, `sorted_tok`, `expert_offset`, `expert_count`, `gate`?, `inverse`? |
| `router_ernie_topk` | `M`(range) `n_expert` `top_k` `norm` `dtype` | `logits`, `bias`w, `scale`w → `ids`, `weights` |
| `router_ernie_topk_scatter` | `M`(range) `n_expert` `n_local`/opt `top_k` `norm` `dtype` `expert_base`/opt `protect`:str/opt | `logits`, `bias`w, `scale`w → `ids`, `weights`, `sorted_tok`, `expert_offset`, `expert_count`, `inverse`? |
| `router_sigmoid_topk_scatter` | `M`(range) `n_expert` `n_local`/opt `top_k` `norm` `route_scale`:f64 `dtype` `expert_base`/opt `protect`:str/opt `logit_bias`/opt | `logits`, `bias`w → `ids`, `weights`, `sorted_tok`, `expert_offset`, `expert_count`, `gate`?, `inverse`? |
| `router_sigmoid_gemm_topk_scatter` | `M`(range) `K` `n_expert` `n_local`/opt `top_k` `norm` `route_scale`:f64 `dtype` `expert_base`/opt `protect`:str/opt `logit_bias`/opt | `a`, `b`w, `bias`w? → `logits`, `ids`, `weights`, `sorted_tok`, `expert_offset`, `expert_count`, `inverse`? |
| `moe_scatter_inv` | `M`(range) `n_expert` `top_k` `expert_base`/opt `protect`:str/opt | `expert_ids` → `sorted_tok`, `expert_offset`, `expert_count`, `inverse` |
| `moe_gather_inv` | `M`(range) `n` `top_k` `dtype` `act`:str/opt | `y_expert`, `expert_w`, `inverse`, `shared`?, `shared_gate`? → `y` |
| `moe_gather_inv_i8g` | `M`(range) `n` `top_k` `dtype` `group` | `y_expert`, `expert_w`, `inverse` → `q8`, `q8_scale`, `y` |
| `moe_gather` | `M`(range) `n` `top_k` `dtype` `act`:str/opt | `y_expert`, `expert_w`, `sorted_tok`, `shared`?, `shared_gate`? → `y` |
| `moe_bias_add` | `M`(range) `N` `n_expert` `top_k` `dtype` | `y`:inout, `bias`w, `expert_offset` |
| `row_topk` | `M`(range) `N` `R` `vocab_off`/opt `dtype` | `x` → `idx`, `val`, `pairs`? |
| `row_topk_merge` | `M` `R` `world_size` `dtype` | `gathered` → `idx`, `val` |
| `pair_argmax` | `M`(range) `n` `dtype` | `pairs` → `idx`, `val`? |
| `logit_rerank` | `M`(range) `R` `n_vocab` `n_embd` `vocab_off`/opt `dtype` | `x`, `head`w, `idx_in` → `idx`, `val`, `pairs`? |
| `moe_gemm_q` | `M`(range) `N` `K` `n_expert` `top_k` `group` `a_order` `dtype` `N_odd`/opt `K_odd`/opt `parts`/opt `a_group`/opt `dot_wide`/opt `no_zero_tail`/opt | `a`, `a_scale`?, `w`wt, `w_scale`wt, `sorted_tok`, `expert_offset`, `w_odd`wt, `w_odd_scale`wt → `y`, `split`? |
| `moe_gemm_q_mod4` | `M`(range) `N` `K` `n_expert` `top_k` `group` `a_order` `dtype` `N_1`/opt `K_1`/opt `N_2`/opt `K_2`/opt `N_3`/opt `K_3`/opt `parts`/opt `a_group`/opt `dot_wide`/opt | `a`, `a_scale`?, `w`wt, `w_scale`wt, `sorted_tok`, `expert_offset`, `w_1`wt, `w_1_scale`wt, `w_2`wt, `w_2_scale`wt, `w_3`wt, `w_3_scale`wt → `y`, `split`? |
| `moe_gemm_q_relu2_fp8` | `M`(range) `N` `K` `n_expert` `top_k` `group` `a_order` `dtype` `N_odd`/opt `K_odd`/opt `parts`/opt `a_group`/opt `dot_wide`/opt `no_zero_tail`/opt `limit`:f64 `round`/opt `out_group`/opt `ue8m0`/opt | `a`, `a_scale`?, `w`wt, `w_scale`wt, `sorted_tok`, `expert_offset`, `w_odd`wt, `w_odd_scale`wt → `q`, `q_scale`, `split`? |
| `moe_gemm_q_sparse6` | `M`(range) `N` `K` `n_expert` `top_k` `group` `a_order` `dtype` `parts`/opt `a_group`/opt `skip_mod6` | `a`, `a_scale`?, `w`wt, `w_scale`wt, `sorted_tok`, `expert_offset` → `y`, `split`? |
| `scale_rows` | `M`(range) `n` `act` `dtype` (`act`: `none`, `sigmoid`, `softplus`, applied to the row scalar) | `x`, `s`, `add`? → `y` |

## Linear attention (gated delta net)

Short causal convolution, recurrent/chunked delta-net state update and checkpoint replay (see `docs/TP3.md`).

| op | params | operands |
|---|---|---|
| `kda_update` | `M`(range) `heads` `head_k` `head_v` `lower_bound`:f64 `scale`:f64 `l2_eps`:f64 `mode` `dtype` `state_form`/opt `state_fp16`/opt | `q`, `k`, `v`, `a`, `b`, `A_log`w, `dt_bias`w, `state`:inout, `state_idx`, `cu`, `num_accepted`?, `has_init`? → `o` |
| `gdp_update` | `M`(range) `heads` `head_k` `head_v` `householder` `scale`:f64 `l2_eps`:f64 `mode` `dtype` `state_form`/opt `norm_eps`:f64/opt | `q`, `k`, `v`, `a`?, `b`?, `A_log`w, `dt_bias`w, `state`:inout, `state_idx`, `cu`, `num_accepted`?, `has_init`? → `o`, `conv_w`w?, `conv_state`:inout?, `conv_idx`?, `in_x`?, `ab_w`w?, `z_gate`?, `o_norm_w`w?, `o_q`?, `o_scale`? (NemoChonk's gated DeltaProduct a token at a time with optional fused conv, a/b projection, and gated RMSNorm + FWHT128 int8 quant) |
| `gdp_chunk` | `M`(range) `heads` `head_k` `head_v` `householder` `chunk`/opt `scale`:f64 `l2_eps`:f64 `dtype` | `q`, `k`, `v`, `a`, `b`, `A_log`w, `dt_bias`w, `state`:inout, `state_idx`, `cu`, `has_init`? → `o` (the same over prefill rows in the chunked WY form, `chunk` steps a block, default 64) |
| `rda_v_scale` | `M`(range) `heads` `head_v` `dtype` | `v`, `beta`, `delta` → `o` |
| `ssd_update` | `M`(range) `heads` `head_dim` `d_state` `groups` `mode` `dtype` `state_form`/opt | `x`, `B`, `C`, `dt`, `A_log`w, `dt_bias`w, `D`w, `state`:inout, `state_idx`, `cu`, `num_accepted`?, `has_init`? → `o` |
| `gdn_conv_prep` | `M`(range) `head_k` `head_v` `chunk`/der `conv_width` `l2_eps`:f64/opt `softplus_thr`:f64/opt | `x`, `w`w, `b`w?, `A_log`w, `dt_bias`w, `conv_state`:inout, `cu`, `a`?, `b_gate`?, `cache_idx`?, `has_init`? → `q`,`k`,`v`,`g`,`beta` |
| `gdn_conv_update` | `q_len`(range) `head_k` `head_v` `conv_width` `max_query_len`/opt | `x`, `w`w, `b`w?, `conv_state`:inout, `state_idx`, `num_accepted`, `cu` → `q`,`k`,`v` |
| `gdn_kkt_solve` | `M`(range) `head_k` `chunk`/der `head_ratio`/opt | `k`, `beta`, `g`, `cu` → `A` (`head_ratio`: value heads per key head) |
| `gdn_chunk_scan` | `M`(range) `head_k` `head_v` `chunk`/der `scale`:f64/opt `state_fp16`/opt | `q`,`k`,`v`,`A`,`g`,`beta`,`h0`?,`cu` → `o`, `ht`?; `state_idx`? |
| `gdn_recurrent_update` | `q_len`(range) `head_k` `head_v` `n_head_v`/opt `scale`:f64/opt `eps`:f64/opt `l2_eps`:f64/opt `softplus_thr`:f64/opt `act`:str/opt `state_fp16`/opt `state_form`:str/opt | `q`,`k`,`v`,`a`,`b`,`A_log`w,`dt_bias`w,`state`:inout,`state_idx`,`num_accepted`,`cu`,`z`?,`norm_w`w? → `o`,`o_q`?,`o_scale`? |
| `gdn_conv_recurrent_update` | `q_len`(range) `head_k` `head_v` `conv_width` `n_head_v`/opt `scale`:f64/opt `eps`:f64/opt `l2_eps`:f64/opt `softplus_thr`:f64/opt `act`:str/opt `state_fp16`/opt `state_form`:str/opt | `x`, `conv_w`w, `conv_b`w?, `conv_state`:inout, `conv_idx`, `a`,`b`,`A_log`w,`dt_bias`w,`state`:inout,`state_idx`,`num_accepted`,`cu`,`z`,`norm_w`w → `o`,`o_q`?,`o_scale`? |
| `gdn_conv_recurrent_update_had` | `q_len`(range) `head_k` `head_v` `conv_width` `n_head_v`/opt `scale`:f64/opt `eps`:f64/opt `l2_eps`:f64/opt `softplus_thr`:f64/opt `act`:str/opt `state_fp16`/opt `state_form`:str/opt `group`/opt | `x`, `conv_w`w, `conv_b`w?, `conv_state`:inout, `conv_idx`, `a`,`b`,`A_log`w,`dt_bias`w,`state`:inout,`state_idx`,`num_accepted`,`cu`,`z`,`norm_w`w → `o`,`o_q`,`o_scale` |
| `gdn_conv_update_tree` | as `gdn_conv_update` | as `gdn_conv_update`; `spec_parent` |
| `gdn_recurrent_update_tree` | as `gdn_recurrent_update` | as `gdn_recurrent_update`; `spec_parent` |
| `gdn_conv_recurrent_update_tree` | as `gdn_conv_recurrent_update` | as `gdn_conv_recurrent_update`; `spec_parent` |
| `gdn_gated_rmsnorm` | `M`(range) `channels` `eps`:f64 `act`:str | `x`, `z`, `w`w → `o` |

## Collectives

Tensor-parallel all-reduce (exact and lossy `wht6`), all-gather, reduce-scatter and weight prefetch (see `docs/TP3.md`).

| op | params | operands |
|---|---|---|
| `all_reduce` | `world_size` `numel`(range) `dtype` `exact` `min_bytes`/opt `hops`/opt `overlap`/opt | `x`:inout, `y`:out? |
| `all_gather` | `world_size` `numel` `dtype` `row`/opt | `x` → `y` |
| `ar_rmsnorm_quant_fp8` | `M` `n` `eps`:f64 `group` `world_size` `dtype` `wadd`:f64/opt `wire`/opt | `x`:inout, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`? |
| `ar_rmsnorm` | `M` `n` `eps`:f64 `world_size` `dtype` `wadd`:f64/opt | `x`:inout, `residual`:inout?, `w`w → `y` |
| `ar_sandwich_rmsnorm` | `M` `n` `eps`:f64 `world_size` `dtype` `wadd`:f64/opt | `x`:inout, `residual`:inout?, `w`w → `y`; `w_post`w?, `scalar`w? |
| `ar_rmsnorm_had_quant_i8g` | `M` `n` `eps`:f64 `group` `world_size` `dtype` `wadd`:f64/opt `wire`/opt `overlap`/opt | `x`:inout, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`? |
| `ar_rmsnorm_post_had_quant_i8g` | `M` `n` `eps`:f64 `post_eps`:f64 `group` `world_size` `dtype` `wadd`:f64/opt `wire`/opt `sp`/opt | `x`:inout, `residual`:inout, `w`w → `q`, `scale`, `out_bf16`?; `w_post`w |
| `ar_rmsnorm_quant_i8` | `M` `n` `eps`:f64 `world_size` `dtype` `wadd`:f64/opt `sp`/opt | `x`:inout, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`?; `w_post`w?, `scalar`w? |
| `ar_rmsnorm_quant_i8g` | `M` `n` `eps`:f64 `world_size` `dtype` `wadd`:f64/opt | `x`:inout, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`?; `w_post`w?, `scalar`w? |
| `ar_hc_write` | `M`(range) `n` `hc` `world_size` `dtype` `wire`/opt | `y`:inout, `inj`, `h`:inout |
| `ar_rmsnorm_ihc_junction` | `M`(range) `n` `hc` `rows` `eps`:f64 `ihc_eps`:f64/opt `hc_eps`:f64/opt `post_mag`:f64/opt `tail`/opt `world_size` `dtype` `overlap`/opt | as `rmsnorm_ihc_junction`; `a` is the message (see "Hy4-flash") |
| `ar_gather_hc_write` | `M`(range) `n` `hc` `top_k` `world_size` `dtype` `act`/opt `wire`/opt | `y_expert`, `expert_w`, `sorted_tok`, `shared`?, `shared_gate`?, `y`:inout, `inj`, `h`:inout |
| `ar_ln_had_quant_i8` | `M` `n` `eps`:f64 `group` `world_size` `dtype` `wadd`:f64/opt `wire`/opt | `x`, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`? |
| `gdn_gated_norm_had_quant_i8` | `M` `n` `head_dim` `group` `eps`:f64 `dtype` `zgrp`/opt `zblk`/opt | `x`, `z`, `w`w → `q`, `scale` |

## Vocabulary edges

Token/n-gram/PLE embeddings, tied/sharded LM heads and vocab-parallel logit reductions.

| op | params | operands |
|---|---|---|
| `embed_lookup` | `M`(range) `n_embd` `n_vocab` `dtype` `vocab_offset`/opt `wscale`:f64/opt `mult`:f64/opt | `tokens`, `wte`w → `x` |
| `embed_lookup_planes` | `M`(range) `n_embd` `n_vocab` `group` `dtype` `vocab_offset`/opt `mult`:f64/opt | `tokens`, `codes`w, `scale`w, `table`w? → `x` |
| `embed_lookup_q` | `M`(range) `n_embd` `n_vocab` `dtype` `vocab_offset`/opt `wscale`:f64/opt | `tokens`, `wte`w, `scale`w? → `x`, `ahead`? |
| `logits_gemm` | `M`(range) `n_vocab` `n_embd` `dtype` | `x`, `lm_head`w → `logits` |
| `logits_gemm_vocab` | `M`(range) `n_vocab` `n_embd` `dtype` `vocab_offset` `rows0` `rows1`/opt `rows2`/opt `rows3`/opt | `x`, `w0`w, `s0`w, `ids0`w, `w1`w?, `s1`w?, `ids1`w?, `w2`w?, `s2`w?, `ids2`w?, `w3`w?, `s3`w?, `ids3`w?, `vrow`w → `logits` |
| `logits_gemm_ggml` | `M`(range) `n_vocab` `n_embd` `type` `dtype` `fma`/opt | `x`, `lm_head`w → `logits` |
| `embed_lookup_ggml` | `M`(range) `n_embd` `n_vocab` `type` `dtype` `vocab_offset`/opt `mult`:f64/opt | `tokens`, `wte`w → `x` |
| `ngram_ids` | `M`(range) `heads` `ngram` `eos` | `tok`, `state`:inout, `cu`, `mult`w, `vocab_sizes`w, `offsets`w, `cache_idx`?, `has_init`?, `num_accepted`? → `ids`, `ahead_ids`? |
| `ngram_hint` | `M`(range) `heads` `ngram` `eos` `hist` | `tok`, `pos`, `cu`, `mult`w, `vocab_sizes`w, `offsets`w, `cache_idx`?, `tail`:inout → `ids` |
| `ple_gate` | `M`(range) `n` `hc` `eps`:f64 `dtype` `wadd`:f64/opt `gate_eps`:f64/opt | `k`, `q`, `v`, `w_key`w, `w_query`w, `w_conv`w → `gv`, `gvn` |
| `ple_conv` | `M`(range) `n` `width` `dilation` `dtype` | `x`, `w`w, `conv_state`:inout, `cu`, `resid`?, `cache_idx`?, `has_init`?, `num_accepted`? → `y` |
| `ple_conv_bias` | `M`(range) `n` `width` `dilation` `dtype` | `x`, `w`w, `conv_state`:inout, `cu`, `resid`?, `cache_idx`?, `has_init`?, `num_accepted`?, `b`w → `y` |
| `causal_conv1d` | `M`(range) `n` `width` `dtype` | `x`, `w`w, `conv_state`:inout, `cu`, `cache_idx`?, `has_init`?, `num_accepted`? → `y` |
| `sconv_res` | `M`(range) `n` `width` `heads` `dtype` | `x`, `w`w, `conv_state`:inout, `cu`, `dyn`?, `cache_idx`?, `has_init`?, `num_accepted`? → `y` |
| `l2_clip` | `M` `n` `group` `threshold`:f64 `dtype` `floor`:f64/opt `alpha`:f64/opt | `x`, `w`w?, `positions`? → `y` |
| `gather_rows` | `M`(range) `n` `dtype` | `x`, `idx` → `y` |
| `scatter_rows` | `M`(range) `n` `dtype` | `v`, `idx`, `x`:inout |
| `disk` | the container's mapping | libavx's host kernel |
| `ram`, libr4d loaded | a pinned copy every card maps at its host address | libr4d's device kernel, over the link |
| `ram`, no device kernel | a locked copy (`core/format/table_copy.h`) | libavx's host kernel |
| `vram` | the card, every rank holding all of it | libr4d's device kernel |

## Sampling

Temperature/top-k/top-p/min-p filtering, GBNF grammar masking, penalties and multinomial/argmax draws.

| op | params | operands |
|---|---|---|
| `sample_penalties` | `M`(range) `n_vocab` `vocab_off`/opt | `logits`:inout, `params`, `history` |
| `sample_temp` | `M`(range) `n_vocab` | `logits`:inout, `params` |
| `sample_topk` | `M`(range) `n_vocab` `vocab_off`/opt | `logits`, `params` → `cand_idx`, `cand_val`, `pairs`? |
| `sample_topp` | `M`(range) `n_cand` | `cand_idx`:inout, `cand_val`:inout, `params` |
| `sample_minp` | `M`(range) `n_cand` | `cand_idx`:inout, `cand_val`:inout, `params` |
| `sample_mask` | `M`(range) `n_vocab` | `logits`:inout, `params`, `bitmask` |
| `sample_logit_bias` | `M`(range) `n_vocab` | `logits`:inout, `cols`, `boosts` |
| `sample_pick` | `M`(range) `n_cand` | `cand_idx`, `cand_val`, `params` → `token` |
| `sample_argmax` | `M`(range) `n_vocab` | `logits`, `params` → `token` |
| `sample_merge_topk` | `M`(range) `n_cand` | `gathered`, `params` → `cand_idx`, `cand_val` |
| `sample_logprobs` | `M`(range) `n_vocab` `k` `vocab_off`/opt | `logits`, `params`? → `stats` |
| `mtp_couple_propose` | `M`(range) `n_vocab` `round` `max_rounds` `q_temp`:f64/opt | `idx`:inout, `val`, `seq_ids`, `draw` → `state`:inout, `tokens`?, `prev`? |
| `mtp_couple_verify` | `M`(range) `n_cand` `n_vocab` | `cand_idx`, `cand_val`, `params`, `state` → `token`:inout |
| `mtp_trav_verify` | `M`(range) `n_cand` `n_vocab` | `cand_idx`, `cand_val`, `params`, `state` → `token`:inout, `topo` |
| `dflash_couple_propose` | `M`(range) `steps` `top_k` `rank` `n_vocab` `anchor_stride` `max_rounds` `q_temp`:f64/opt | `cand`, `unary`, `hp`?, `anchor`, `pred`w, `succ`w, `seq_ids`, `draw`, `tokens`:inout → `state`:inout |
| `sample_dry` | `M` `n_vocab` `vocab_off`/opt | `logits`:inout, `params`, `history`, `breakers`? |
| `sample_ngram_ban` | `M` `n_vocab` `vocab_off`/opt | `logits`:inout, `params`, `history`, `ngram`, `whitelist`? |
| `sample_typical` | `M` `n_cand` | `cand_idx`:inout, `cand_val`:inout, `params` |
| `sample_xtc` | `M` `n_cand` | `cand_idx`:inout, `cand_val`:inout, `params` |
| `sample_chain` | `M` `n_vocab` `temp`:f64/opt `p`:f64/opt `min_p`:f64/opt `k`/opt | `logits`, `query`?, `u` → `draw` |

## Sparse attention (QSA)

Block-key indexing, top-k block selection and sparse attention passes (see `docs/QSA.md`).

| op | params | operands |
|---|---|---|
| `qsa_block_key` | `M`(range) `n` `ratio` `rotary_dim` `pos0`/opt `block_size`/opt `eps`:f64 `theta`:f64 `scale`:f64/opt `wadd`:f64/opt `dtype` `mode`/opt `sections`/opt `yarn_factor`:f64/opt `yarn_low`:f64/opt `yarn_high`:f64/opt `yarn_magnitude`:f64/opt | `k`, `w`w, `page`?, `pos`? → `out` |
| `dsa_pool` | `M`(range) `n` `ratio` `dtype` `block_size`/opt | `kg`, `ape`w → `q`, `scale`; `page`?, `cache`:inout? |
| `dsa_query` | `M`(range) `n` `dtype` | `x` → `q`, `scale` |
| `dsa_score` | `M`(range) `n` `heads` `blocks` `seqs` `dtype` `row_part`/opt | `q`, `q_scale`, `gate`, `k`, `k_scale`?, `bt`, `cu`, `nc` → `score`, `cu_part`? |
| `mla_attn` | `M`(range) `latent_dim` `heads` `blocks` `block_size` `scale`:f64 `dtype` `kv_dtype`/opt | `q`, `kv`, `bt`, `length` → `out` |
| `mla_attn_paged` | `M`(range) `heads` `latent_dim` `rope_dim` `block_size` `scale`:f64 `dtype` | `q`, `q_rope`?, `kv`, `block_table`, `seqused`, `cu_seqlens`, `gate`? → `out` |
| `dsa_index_store` | `M`(range) `n` `block_size` `eps`:f64/opt | `k`, `k_scale`?, `slot_mapping`, `cache`:inout, `norm_w`w?, `norm_b`w?, `gate_in`? → `gate_out`? |
| `dsa_token_score` | `M`(range) `n` `heads` `window` `block_size` `seqs` `dtype` `row_part`/opt | `q`, `q_scale`, `gate`, `cache`, `bt`, `positions`, `cu` → `score`, `cu_part`? |
| `dsa_token_select` | `M`(range) `topk` `window` `block_size` `seqs` | `scores`?, `kv_bt`, `positions`, `cu_seqlens` → `slots`, `length` |
| `mla_attn_sparse` | `M`(range) `heads` `latent_dim` `rope_dim` `block_size` `scale`:f64 `dtype` `kv_dtype`/opt | `q`, `q_rope`?, `kv`, `slots`, `length`, `sinks`w? → `out` |
| `dsa_quant` | `M`(range) `n` `dtype` `floor`:f64/opt | `x` → `q`, `scale` (dsa_query without the Hadamard: one power-of-two E4M3 scale a row, ceil_pow2(max(amax, floor) / 448) from the f32 bits, a zero row a zero scale) |
| `mqa_attn_sparse` | `M`(range) `heads` `head_dim` `block_size` `scale`:f64 `dtype` `kv_dtype`/opt | `q`, `kv`, `slots`, `length` → `out`, `o_q`?, `o_scale`? (one K/V head, K then V in a row as kv_store writes it at n_head_kv 1, or kv_store_fp8ds's row at kv_dtype fp8_ds; no positions; p rounded to dtype before PV; optional o_q/o_scale write width-128 rotated int8 codes and per-128 or per-256 f32 scales of out) |
| `mla_project` | `M`(range) `heads` `head_dim` `latent_dim` `mode` `dtype` `w_stride`/opt `w_offset`/opt | `a`, `b`w → `y` |
| `mla_expand_paged` | `M`(range) `heads` `latent_dim` `rope_dim` `block_size` `n_seq` `slots` `offset`/opt `dtype` | `kv`, `block_table`, `seqused`, `kv_b`w, `out`, `offset`, `extent` |
| `mla_gate_slice` | `M`(range) `heads` `in_dim` `dtype` | `x`, `gate`? → `out` |
| `mla_q_pack` | `M`(range) `heads` `dtype` | `q_nope`, `q_rope` → `out` |
| `mla_expand_rows` | `M`(range) `heads` `latent_dim` `rope_dim` `block_size` `n_seq` `slots` `dtype` | `x`, `kv_b`w, `cu` → `out`, `pages`? |
| `attn_partial` | `M`(range) `heads` `head_dim` `block_size` `n_seq` `causal` `scale`:f64/opt `dtype` | `q`, `kv`, `block_table`, `seqused`, `cu_seqlens` → `out` |
| `attn_partial_merge` | `M`(range) `heads` `head_dim` `dtype` | `run`:inout, `block` |
| `attn_combine` | `M`(range) `heads` `head_dim` `dtype` | `run` → `out` |
| `qsa_score` | `M`(range) `n` `heads` `blocks` `seqs` `dtype` | `q`, `bk`, `bt`, `cu`, `nc` → `score` |
| `qsa_select` | `M`(range) `blocks` `topk` `ratio` `seqs` `signed`/opt `own`/opt | `score`, `bt`, `nc`, `pos`, `cu` → `sel`, `nsel`, `seqused` |
| `kv_resolve` | `M`(range) `blocks` `slots` `sel_pitch` `block_bytes` | `sel`:inout, `nsel`, `res`:inout, `slot_block`:inout, `slot_state`:inout, `ctl`:inout, `host`, `kv_cache`:inout |
| `qsa_tail_store` | `M`(range) `n` `ratio` `ring` `seqs` `dtype` | `k`, `pos`, `cu`, `state`:inout, `sidx` |
| `qsa_work` | `M`(range) `n` `ratio` `ring` `seqs` `work` `dtype` | `k`, `pos`, `cu`, `state`, `sidx`, `bt`, `rope`? → `stage`, `page`, `bpos`, `nc` |
| `qsa_work_bkey_tail` | `M`(range) `n` `ratio` `ring` `seqs` `work` `rotary_dim` `eps`:f64 `theta`:f64 `scale`:f64/opt `wadd`:f64/opt `dtype` `mode`/opt `sections`/opt `yarn_factor`:f64/opt `yarn_low`:f64/opt `yarn_high`:f64/opt `yarn_magnitude`:f64/opt | `k`, `pos`, `cu`, `state`:inout, `sidx`, `bt`, `w`w, `rope`? → `page`, `bpos`, `nc`, `cache`:inout |
| `vha_postmix` | `M`(range) `heads` `head_dim` `rank` `dtype` | `x`, `u`w, `v`w → `out` |
| `vha_postmix_partial` | `M`(range) `heads` `head_dim` `rank` `dtype` | `x`, `u`w → `part` |
| `vha_postmix_finish` | `M`(range) `heads` `head_dim` `rank` `dtype` | `x`, `v`w, `part` → `out` |
| `hca_compress` | `M`(range) `n` `ratio` `rotary_dim` `rotary_offset`/opt `block_size`/opt `eps`:f64 `theta`:f64 `scale`:f64/opt `dtype` `yarn_factor`:f64/opt `yarn_low`:f64/opt `yarn_high`:f64/opt `yarn_magnitude`:f64/opt | `kg`, `ape`w, `w`w, `page`?, `pos` → `out` |
| `hca_attn` | `M`(range) `heads` `latent_dim` `ratio` `window` `block_size` `scale`:f64 `dtype` `anchor`/opt `row_tail`/opt | `q`, `comp_kv`?, `comp_bt`?, `raw_kv`, `raw_bt`, `raw_used`?, `positions`, `cu_seqlens`, `sinks`w → `out` |

## Draft heads

MTP, DFlash2, DSpark, LiliCorr and maximal-coupling (`plugin/spechub`) speculative draft/verify ops.

| op | params | operands |
|---|---|---|
| `dflash_markov_greedy` | `M` `steps` `rank` `n_vocab` `anchor_stride`/opt `dtype` | BF16 `logits`, `anchor`, `pred`w, `succ`w → `tile_scores`, `tile_tokens`, `tokens` |
| `dflash_markov_greedy_f32` | `M` `steps` `rank` `n_vocab` `anchor_stride`/opt `dtype` | F32 `logits`, `anchor`, `pred`w, `succ`w → `tile_scores`, `tile_tokens`, `tokens` |
| `dspark_walk_topk` | `M`(range) `step` `steps` `top_k` `rank` `n_vocab` `N` `vocab_off`/opt `anchor_stride`/opt `dtype` `form`/opt `succ_sharded`/opt | `logits`, `anchor`, `prev`?, `pred`w, `succ`w, `mm_r`w?, `mm_t`w? → `idx`, `val`, `pairs`? |
| `dflash_select` | `M` `steps` `top_k` `rank` `n_vocab` `anchor_stride`/opt `dtype` | `cand`, `unary`, `hp`?, `anchor`, `pred`w, `succ`w → `tokens` |
| `dflash_tree` | `M` `steps` `top_k` `rank` `n_vocab` `anchor_stride`/opt `nodes` `temp`:f64/opt `dtype` | `cand`, `unary`, `hp`?, `anchor`, `pred`w, `succ`w → `tokens`, `parents` |
| `dflash_conv` | `T` `hidden_size` `taps` `group_size` `NG` `block_size` `dtype` | `x`, `delta`, `base`w → `out` |
| `dflash_conv_had_quant_i8g` | `T`(range) `hidden_size` `taps` `group_size` `NG` `block_size` `group` `dtype` | `x`, `delta`, `base`w → `q`, `scale` |
| `dflash_conv_add_rmsnorm` | `T`(range) `hidden_size` `taps` `group_size` `NG` `block_size` `eps`:f64 `dtype` `wadd`:f64/opt `mult`:f64/opt | `src`, `delta`, `base`w, `x`:inout, `w`w → `y` |
| `add_rmsnorm` | `M`(range) `n` `eps`:f64 `dtype` `wadd`:f64/opt `mult`:f64/opt | `x`:inout, `a`, `w`w → `y` |
| `lili_cand` | `M`(range) `k` `world` `steps` `n` `dtype` `eps`:f64/opt `row_k`/opt | `stats`, `pas`, `ln_w`w, `ln_b`w, `up_w`w, `up_b`w, `slot`w, `rank`w → `cand`, `feat`, `base` |
| `lili_attn` | `M`(range) `steps` `k` `n_head` `head_dim` `dtype` `scale`:f64/opt | `qkv`, `rel`w, `same`w → `out` |
| `lili_factor` | `M`(range) `L` `n` `dtype` | `h`, `a` → `y` |
| `lili_walk` | `M`(range) `steps` `k` `n` `dtype` `eps`:f64/opt `scale`:f64/opt | `edges`, `aout`, `cand` → `tokens`, `scores`? |
| `attn_res_mix` | `M`(range) `n` `n_state` `n_query` `dtype` `eps`:f64 | `states`?, `cur`, `addend`?, `query`w, `w`w? → `y` |
| `loop_ctl` | `M`(range) `n` `rank` `eps`:f64 `dtype` | `x`, `msg`, `w_down`w, `w_gain`w, `w_forget`w → `y` |
| `loop_ctl_blend` | `M`(range) `n` `dtype` | `x`, `msg`, `gp`, `fp` → `y` |
| `plane_copy` | `M`(range) `n` `dtype` | `src`, `ref` → `dst` |
| `sconv_res_add` | `M`(range) `n` `width` `heads` `dtype` | `x`, `w`w, `conv_state`:inout, `cu`, `dyn`?, `cache_idx`?, `has_init`?, `num_accepted`? → `y`, `add_resid` |
| `kv_clip_norm_store` | `M`(range) `head_dim` `n_head_kv` `block_size` `threshold`:f64 `eps`:f64 `kv_dtype` | `k`, `v`, `slot_mapping`, `kv_cache`:inout |
| `qr_l2_clip` | `M`(range) `nq` `gq` `thrq`:f64 `nr` `gr` `thrr`:f64 `dtype` `floor`:f64/opt `alpha`:f64/opt | `xq`, `wq`w, `xr`, `wr`w → `yq`, `yr`, `positions`? |
| `attn_res_mix3` | `M`(range) `n` `n_state` `eps`:f64 `dtype` | `states`?, `cur`, `q0`w, `q1`w, `q2`w → `y0`, `y1`, `y2`, `w0`w?, `w1`w?, `w2`w? |
| `attn_res_mix4` | `M`(range) `n` `n_state` `eps`:f64 `dtype` | `states`?, `cur`, `q0`w, `q1`w, `q2`w, `q3`w → `y0`, `y1`, `y2`, `y3` |
| `mtp_enter` | `M`(range) `n` `hc` `eps`:f64 `dtype` `wadd`:f64/opt `ngroup`/opt `fc`/opt | `h`, `e`, `w_h`w, `w_e`w, `fc_h`w, `fc_e`w → `x` |

## Brilliance's op notes

Radiance 2.4.1 trimmed this document to its tables. Brilliance's rows are in the tables above; the
notes Brilliance had added beside upstream's prose follow, each with the paragraph it extended and
under the section it belonged to (upstream's text through 2.4.0 is kept at the
[v2.4.0 tag](https://codeberg.org/StillDeadcode/radiance/src/tag/v2.4.0/docs/OPS.md)).

### Elementwise and norms

libr4d's `swiglu_clamped_bf16` serves bf16 in and out at any width, pitched rows, `M` up to
2^31 - 1 (a routed pass of a spanned step is 131072 rows on Hy4-flash).

**`grid_embed_sf`** is Hy4-flash's position embedding: the table resampled with
`F.interpolate(mode="bilinear", align_corners=False)` at an explicit `scale_factor` of
`(size + offset) / side` an axis (the reference's `0.1`), no antialias. Torch then samples output
`i` at `src = (i + 0.5) / scale - 0.5` with `1 / scale` formed in f64 and rounded to f32, not at
`side / size`, so the offset shifts every sample; an axis whose size equals `side` keeps scale 1
(torch's identity there). `src` clamps at 0, the upper tap into the table, the row is blended first;
f32, rounded once to `x`'s dtype before the add. `coord` as `grid_embed`'s.

**`grid_embed_cpe`** is RADIO's cropped position embedding: the table resampled with
`F.interpolate(mode="bilinear", align_corners=False)` and no antialias onto a square whose side is
the grid's larger one, of which the grid keeps the top-left `h x w`. Per axis two taps at
`(i + 0.5) * side / d - 0.5`, clamped at 0 and into the table, blended along the row first as torch's
kernel does; f32, rounded once before the add. A row whose row coordinate is negative is one of
`n_prefix` learned rows a segment carries ahead of its patches (RADIO's class and register tokens),
the column naming which: it gets `prefix[k]` instead.

### Quantisation and rotation

- **`quant_act_i8`**: one f32 scale per row, `max(amax, 1e-8) / 127`, and codes `x * (1 / scale)`
  rounded to nearest even, stored in the step order the int8 WMMA reads an A fragment in: the
  middle two dwords of every 16-byte step exchanged (column `c` at byte `c` with bits 2 and 3
  swapped), so `n` is a multiple of 16. `group` sizes `asum`, each row's code sums per `group`
  columns, group-major `[n/group][ceil(M/16)*16]`, which an asymmetric weight grid needs to remove
  its zero point. Rows past `M` are not written.
- **The `had_*` int8 forms** (`had_quant_act_i8`, `rmsnorm_had_quant_i8`, `gated_had_quant_i8`):
  `group` is the Walsh–Hadamard rotation width (libr4d's `had`), and the int8 scale is per row,
  carrying the `1/sqrt(group)` normalisation. The rotation is what makes one scale per row viable,
  so its width and the scale granularity cannot be the same number. The codes are stored in the
  step order `quant_act_i8` uses (column `c` at byte `i8_step_pos(c)`, bits 2 and 3 of `c`
  swapped), which is the order every card kernel of these ops writes; `n` is a multiple of 16.
  The `_i8g` forms are row-major and are not affected.
- **`quant_act_fp8_token`** takes one maximum absolute value across all `n` columns
  of each BF16 row. It divides that maximum by 448 to obtain the F32 scale, using 1
  for a zero row. It rounds the scaled values to E4M3 (nearest even, clamped to
  the finite range) and repeats the row scale in each of the `n/128` scale slots.
  The codes are row-major. `group` must be 128 and must divide `n`.
- **The rotated E4M3 form** (`had_quant_act_fp8`, and `hc_read`'s `rq`, `rscale`): `group` is both. It
  serves a four-bit MoE expert whose scale grid is already one bf16 per (row, 128 of K); a rotation
  of the same 128 lines the two up, so the scale is per group, `[M, n/group]` as for
  `quant_act_fp8`. It applies no normalisation: `<Hw, Ha> = group * <w, a>`, and the whole factor is
  folded into the stored weight scale at convert, where dividing a bf16 by a power of two is exact.
  Splitting it as the int8 forms do would round `amax/7/sqrt(group)` into bf16, a ~0.2% error per
  group. `n` must be a multiple of `group`.
- **`quant_act_i8g`, `had_quant_act_i8g`, `dequant`**: `quant_act_fp8`'s grouping at int8 codes:
  one f32 scale per `group` contiguous elements of a row, so `scale` is `[M, ceil(n/group)]`
  (`group <= 0` or `group >= n` is one per row). The scale is `amax / 127` (1 for a zero group) and
  each code the value over it rounded to nearest even and clamped to ±127, row-major. They feed the
  int8 trunk GEMM (`gemm_nt_q` at `dtype=i8a8`), which folds a scale per K block. The `had_` form
  rotates first and, like the rotated E4M3 form, folds nothing: its consumer is a weight at
  `dtype=i8a8h`, whose scale carries the whole 1/`group`. It is not interchangeable with the
  per-row `had_*` int8 forms, which fold 1/sqrt(`group`) into the activation's scale. `dequant`
  inverts `quant_act_i8g`: the scale stream's extent gives the group count and `group` each group's
  width.

### Quantisation and rotation > Int8 and gated fp8 fusions (device-only)

`gemm_nt_q_dual` is two GEMMs of one activation's codes over two weights of one encoding and one
`K`, in one launch: `b` → `y` (`N` columns) and `b2` → `y2` (`N2`), both reading the one `a` and
`a_scale`. The two launches' blocks are concatenated in one grid, each part decoding and folding
exactly as it does alone, so both outputs are byte-identical to the pair of calls it replaces --
which is what makes it a gain rather than a numerical path. One encoding is the pair's condition in
full: a pair of two forms is not its subject, nor is a pair of two runs of a computed trellis, whose
fold length differs -- the encoding carries the planes' runs and row-blocks, so the two differ there
too. The two widths are the pair's own, which is why `N2` is a parameter of its own: each part's
blocks are the blocks its own launch gives it, so each `N` is a multiple of that block -- 16
columns, and 32 from 4096 columns up, where the block is two tiles. libr4d's row is `gemm_iqr_dual`:
both weights IQR, one row (the GEMV, where the two launches are launch and ramp cost), a block of
eight waves per part -- two of its 16-row tiles where that part's own launch takes four waves a
tile, one where it takes eight. K-02: Hy4-flash's
`q_nope` and `q_rope` read the one q residual's codes at 6144 and 2048 columns on a sparse layer
(3.84 and 1.32 MiB of codes) or 12288 and 4096 on a sliding one (7.61 and 2.58 MiB), and a layer's
two launches become one. A sparse layer is 32 heads unsharded and 16 a rank at TP2, a sliding one
64 and 32, at 192 + 64 columns a head; the narrower pair is also what a sliding layer has at TP2
and the wider one what it has at TP1.

`gated_had_quant_i8g` and `rmsnorm_had_quant_i8g` are `gated_quant_fp8` and `rmsnorm_quant_fp8`
with `had_quant_act_i8g`'s quantiser on their pass: the `group`-wide rotation of the bf16-rounded
value, then int8 codes per (row, `group`), byte-identical to the producer followed by
`had_quant_act_i8g`. They feed a weight at `i8a8h` without the activation quantiser of its own:
one launch for a norm read by three projections (q, k and v), and none between the gated product and
the down projection. `out_bf16` receives the unrotated value, for a bf16 consumer. `n` is a
multiple of `group`. A rotated code read as a plain one, or the reverse, gives a model that runs
and is wrong, so these are separate ops.

`chained` 1 on `had_quant_act_i8g`, `had_quant_act_fp8` and `rmsnorm_had_quant_i8g` asks for the
chained form of the 128-group kernel (libr4d's `*_chained` rows, the same bytes): an architecture
whose GEMMs around these quantisers all chain sets it (Hy4-flash); without it the rows stay plain,
since one chained quantiser between two plain GEMMs measured slower (Flash-Next). The host
libraries ignore it.

`gate_had_quant_i8g` is `gate_quant_fp8`'s product (the gate in its own operand: a gated
attention's gate is a column slice of the `[q|gate]` projection) with `had_quant_act_i8g`'s
quantiser on its pass, for a gated attention's rotated out projection (`i8a8h`); `out_bf16` is the
unrotated product. `n` is a multiple of 128; `group` is 128, or 256 for an IQ8R out projection (one
scale per 256 columns of a (token, head) row).

### GEMM

`gemm_nt_f32` is `y[M, N] = a[M, K] @ b[N, K]^T` with a bf16 activation, an f32 weight, f32
accumulation and an f32 `y`; `dtype` (`bf16`) names the activation. The weight operand is f32, or
the checkpoint's stored bf16 widened exactly to f32 in the kernel, so `y` is byte for byte what the
f32 copy of the same values gives. Brilliance's `weight_bf16=1` and upstream's `w_dtype` (`f32`, the
default, or `bf16`) both state the stored bf16 weight; a library takes the dtype from the tensor and
refuses a `w_dtype` that disagrees. It exists for the projections whose weights and results must not
narrow to bf16: GLM's router logits and its indexer's signed head gates, Hy4-flash's packed router
projection, and ERNIE-5.5's router and head gates (stored bf16).

### Attention

- `mrope` gives contiguous runs of them to components 0, 1, ... (Qwen2-VL);
- `imrope` interleaves: component 1 takes frequency `i` where `i % 3 == 1` and `i < 3 * s1`,
  component 2 where `i % 3 == 2` and `i < 3 * s2`, component 0 the rest (Qwen3-VL);
- `axial` gives contiguous runs and restarts the frequency ladder in each, `theta^(-2j / (2 s_c))`
  for the run's `j`-th frequency (a vision tower's 2-D rotary over row and column);
- `imrope_gptj` is `imrope`'s component rule over GPT-J's adjacent pairs: pair `j` (channels
  `2j, 2j + 1`) turns by frequency `j` at the component `imrope` gives frequency `j` (Hy4-flash's
  M-RoPE, sections `12 10 10` over 32 pairs; pairs 30 and 31 read t). With `[M]` positions it is
  `gptj` exactly.

### Mixture of experts

libr4d's `moe_gather_bf16` takes f32 weights in its column-per-thread kernel, with the self-scan
up to 512 slots (and `top_k` up to 64) and the two prepass launches above. The wave-per-token
form past 512 slots reads bf16 weights only, so f32 weights stay on the column-per-thread kernel
at every size. At `top_k = 16`, whose rows every launch in the trunk has, that kernel takes its
sixteen-slot form: eight columns a lane and one sixteen-byte load a slot, the slots of a column
summed in the same ascending order, so the bytes are the column-per-thread kernel's; it needs
every row sixteen-byte aligned. A block that declares its sort's inverse table (K-18) also hands
the gather `moe_gather_inv`, which reads the table instead of scanning the sort or building it.

### Mixture of experts > Quantised experts and the row gate

**`moe_gather_inv_i8g`** is `moe_gather_inv` at `top_k = 16` with no shared arm, writing the sum's
rotated int8 codes (`q8`, `[M, n]` i8) and their f32 scales (`q8_scale`, `[M, n / group]`) in the
same launch, so a linear reading the sum declares no quantiser of its own -- one launch fewer a
layer (K-19). The gather's 256-column wave is exactly the 128-wide FWHT and the group's amax that
`quant_act_i8g` runs (`group` 128, or 256 for an IQ8R trunk), so `q8` and `q8_scale` are
byte-identical to running `quant_act_i8g` over `y` afterwards; `y` is byte-identical to
`moe_gather_inv`'s (`tests/r4d_emu/test_moefuse.cpp` drives its entry point over both of its wave
forms and each pinned form, codes and scales against a host reference over six shapes;
`--perfmoefuse` checks the same against the gather + `had_quant_act_i8g` pair on the card). `n` is
a multiple of 256 and `group` is 128 or 256; operands are writes after the reads because the shared
vocabulary's lists are fixed, hence an op of its own.

At `dtype=mxfp4a8` (the host libraries; libr4d has no row), `w` and `w_odd` are OCP e2m1 codes and `w_scale` and `w_odd_scale` hold one
E8M0 exponent per (row, 32 of K), typed `e8m0` or raw `u8`; either way a byte is an exponent, not
an integer multiplier. `a` and `a_scale` are `quant_act_fp8`'s pair, and `group` is that
activation's scale group, independent of the weight's 32-wide grid.

### Vocabulary edges

`logits_gemm` is separate from `gemm_nt` because `lm_head` is its own access class
(`RAD_ACCESS_VOCAB`) and because the sampler fuses against it: under the distributed top-k a rank
never materialises a full logits row (`spec.md` §9, §13). `M` is one row per sampled position,
`gather_rows` having run first — except when every row of the step is an output row (a plain
decode/verify step), where the gather would copy the hidden rows onto themselves and the head reads
`final_hidden` directly. A quantised head (codes and a scale plane: E4M3 or int8) reaches a
host kernel joined (Weights of several planes, above).

### Vocabulary edges > `embed_lookup_q`, the n-gram gather

**A scale a row.** When `scale` has `n_vocab` entries (and `n_vocab > 1`) it is per row:
`x[m] = round(decode_e4m3(wte[id]) * scale[id - vocab_offset])`, the product in f32 and rounded
once to `x`'s dtype. Hy4-flash's Engram table is stored so (E4M3 codes, one bf16 scale a row). One
entry keeps the table-wide meaning above; any other count is `RAD_E_SHAPE`. This is not bit-equal to
the reference port's bf16 division (`engram_fp8_embedding`), which rounds the row and the scale
separately: a container with no Engram recipe, read through the plain bf16 gather, is the exact
reference.

### Sampling

`mtp_couple_propose` runs on a draft round's
final reranked top-8 and samples the proposal `x ~ Q`, where `Q` is the FP64 softmax of those
scores divided by `q_temp` (default 1; DFly2's `RADIANCE_HY4_DFLY_QTEMP`: like DFlash2's it moves acceptance only, the state records the Q that was drawn from); it writes `x` into column 0 of `idx` and one state row per round. A row
whose `seq_ids` does not name the card its draw was staged for, or whose shortlist is malformed,
leaves column 0 alone with `status = -1`. `mtp_couple_verify` runs after `sample_pick`, over the same
final candidate plane, and applies the maximal coupling: the draft is accepted when it equals the
token the target itself drew at that position, and otherwise the token is a draw from the FP64
residual `(P - Q)+`. Both use 53-bit uniforms at `params.pos`; a row whose state is not bound to
that seed and position keeps the ordinary token. `P` is FP64-normalised where `sample_pick` is
FP32/24-bit, so a coupled row realizes the ideal filtered target law and is **not** seed-identical
to the ordinary pick. A state whose `blk` is at least 1 is the first row of a block, which the same
op decides together with the rows after it (`draft-verify: block`, Block Verification, arXiv
2403.10444, abi/rad_mtp_block.h): the workgroup of its round-1 row writes the tokens of rows 0 ..
tau and the block's other rows return.

### Sparse attention (QSA) > `qsa_select`

- **`nc` is separate from the table's width** because the two differ by the partial page, which the
  op treats specially. `bt[n]`, when not `-1`, is the partial page: the tokens after the last complete
  block, which the reference attends unconditionally and which the query itself lives in. It is
  appended after the selection and never a candidate for it, so `sel` is `topk + 1` wide; sized at
  `topk` it would drop the newest tokens on three queries in four.
- **The bound is the query's**: `n = min(nc[seq(m)], (pos[m] + 1) / ratio)`, because block `b` is
  entirely in this query's past exactly when `b*ratio + ratio - 1 <= pos`. At decode the two
  bounds agree. `cu` is the join, as in `qsa_score`.
- **The partial page exists exactly when `(pos + 1) % ratio != 0`.** This is a causality rule. A
  decode query on a block boundary has `n == nc`, and `bt[nc]` is the page after the sequence's
  last, which the KV manager leaves `-1`, so testing the page would work at decode. Mid-chunk it
  would not: the same query finds later tokens of its own chunk already stored in `bt[n]`, a page
  entirely in its future, which `seqused` would then cover. The model would attend to its own
  future, which shows up only as an implausibly good prefill.
- **The partial page goes last.** Every selected complete page is entirely in the query's past, so
  the only causal masking left is inside the final page, and placing it last lets the attention's
  own `kk <= q` bound do it with no change to the attention kernel. The effective query position
  the caller passes is `(nsel - 1) * ratio + pos % ratio`.
- **Ties break to the lower block index, through a prefix count.** A block score is a sum of relus
  over a shared grid, so equal scores are ordinary, and a top-k placed by whichever atomic landed
  first would not reproduce across runs; the tree checks generated text byte for byte.
- **`signed` chooses the ranking.** Absent or `0`, a block is live when its page id is `>= 0` and
  its score `> -1e30`, and ranks by `max(score, 0)`: QSA's scores are sums of relus, so the clamp
  changes no ranking there. `1` is for indexers whose scores can be negative (GLM's DSA weights
  its heads by signed gates): a block is live when its page id is `>= 0` and its score finite, and
  ranks by the score itself, `-0` tying `+0`. The two rankings pick different sets whenever a live
  score is negative, so an architecture states the one its indexer needs. libr4d's
  `qsa_select_bf16` serves both; the signed ranking keys a score by its float's total order over
  all 32 bits.
- **`own` is Hy4-flash's indexer rule.** Absent or `0`, the block holding the query competes in the
  top-k when it is complete, which is the query on a block boundary, `(pos + 1) % ratio == 0`, and
  nothing is appended: one query in `ratio`. `1`: the block holding the query, `bt[pos / ratio]`, is
  never a candidate (`n = min(nc, pos / ratio, width)`) and is always appended last, complete or
  not, as Hugging Face's indexer does (`group_ids >= query_group_index` masked, the own group
  concatenated). `seqused` then covers the own block whole. The two agree on every other query.
  libr4d's `qsa_select_i32` does not serve `own` yet and refuses it (`RAD_E_UNSUPPORTED`), so a
  graph that needs it falls back to libref rather than ranking a different model.
- **`seqused` is why QSA needs no new attention kernel.** `attn_paged` takes its block table and
  per-sequence length as ordinary operands, so the sparse attention is that op issued with `sel` in
  place of the sequence's table and this number in place of its length. The KV it walks is `nsel`
  pages of `ratio` with the partial page last, so the query sits at `(nsel-1)*ratio + pos%ratio`
  and the length is one past it. Without a tail, `pos%ratio` is `ratio-1` and this collapses to
  `nsel*ratio`, every selected page fully visible. The op emits it because it is one store off a
  number it already has.

## Hy4-flash

Tencent Hy4-flash's trunk (`arch/hyv4flash`) in ops. The reference is Hugging Face transformers at
commit c2ec8505 (`HYV4Flash*`); the numerics below are its, with three deliberate departures that
hold for every op in this section: scores and softmax are f32 (HF rounds each score to bf16 first),
cos and sin are f32 (HF rounds them to bf16), and an op rounds its output once where HF rounds
every intermediate of a bf16 model. In an f32 model (the harness's parity mode) the departures
vanish. Every op below has a libref implementation (`libref/ref_hy4.cpp`); a library without one
refuses the graph rather than resolving a similar op.

| op | params | operands |
|---|---|---|
| `ihc_pre` | `M`(range) `n` `hc` `rows` `eps`:f64 `hc_eps`:f64 `post_mag`:f64/opt `dtype` | `h`, `fn`w, `scale`w, `base`w → `x`, `post`? |
| `ihc_post` | `M`(range) `n` `hc` `dtype` | `y`, `post`, `h`:inout |
| `rmsnorm_ihc_junction` | `M`(range) `n` `hc` `rows` `eps`:f64 `ihc_eps`:f64/opt `hc_eps`:f64/opt `post_mag`:f64/opt `tail`/opt `dtype` `group`/opt | `a`:inout, `b`?, `w_post`w, `post`:inout, `h`:inout, `fn`w?, `scale`w?, `base`w?, `w_next`w?, `xn`?, `y`?, `x`?, `xq`?, `xs`? |
| `mla_project_kv` | `M`(range) `heads` `k_dim` `v_dim` `latent_dim` `mode` `dtype` | `a`, `b`w → `y` |
| `mla_expand_gate` | `M`(range) `heads` `k_dim` `v_dim` `latent_dim` `dtype` | `x`, `w`w, `g` → `y` |
| `mla_expand_gate_had_quant_i8g` | `M`(range) `heads` `k_dim` `v_dim` `latent_dim` `group` `dtype` | `x`, `w`w, `g` → `q`, `scale`, `out_bf16`? |
| `mla_attn_paged_sink` | `M`(range) `heads` `latent_dim` `rope_dim` `block_size` `window` `scale`:f64 `dtype` `stable`/opt `row0`/opt | `q`, `q_rope`, `kv`, `block_table`, `seqused`, `cu_seqlens`, `sinks`w → `out` |
| `mla_attn_sel_sink` | `M`(range) `heads` `latent_dim` `rope_dim` `blocks` `block_size` `scale`:f64 `dtype` `stable`/opt | `q`, `q_rope`, `kv`, `bt`, `length`, `sinks`w → `out` |
| `mla_row_norm_rope_store` | `M`(range) `latent` `rope_dim` `eps`:f64 `theta`:f64 `scale`:f64/opt `mode`/opt `sections`/opt `block_size` `dtype` | `row`:inout, `w`w, `positions`, `slot_mapping`, `kv_cache`:inout |
| `mla_kv_split` | `M`(range) `heads` `k_dim` `v_dim` `rope_dim` `dtype` | `kvb`, `k_rope` → `k`, `v` |
| `attn_kv_sink` | `M`(range) `N` `heads` `head_dim` `window` `scale`:f64 `dtype` | `q`, `k`, `v`, `cu_q`, `cu_k`, `sinks`w → `out` |
| `gate_mul` | `M`(range) `n` `dtype` | `a`, `g` → `y` |
| `idx_pool_gated` | `M`(range) `n` `ratio` `rotary_dim` `eps`:f64 `theta`:f64 `mode` `sections`/opt `block_size`/opt `dtype` | `k`, `wv`w, `wg`w, `ape`w, `gain`w, `pos`, `page`?, `cache`:inout? → `out`? |
| `idx_pool_gated_fp8` | `M`(range) `n` `ratio` `rotary_dim` `eps`:f64 `theta`:f64 `mode` `sections`/opt `block_size`/opt `dtype` | `k`, `wv`w, `wg`w, `ape`w, `gain`w, `pos`, `page`?, `cache`:inout? → `q`?, `scale`? |
| `idx_score` | `M`(range) `n` `heads` `blocks` `seqs` `dtype` | `q`, `gate`, `k`, `bt`, `cu`, `nc` → `score` |
| `engram_ids` | `M`(range) `heads` `ngram` `pad` `map_size` `image`/opt `video`/opt | `tok`, `state`:inout, `cu`, `pos`, `token_map`w, `mult`w, `vocab_sizes`w, `offsets`w, `num_accepted`?, `cache_idx`? → `ids`, `mask`, `ahead_ids`? |
| `engram_norm` | `M`(range) `heads` `n` `eps`:f64 `dtype` | `e`, `gain`w → `y` |
| `engram_gate` | `M`(range) `n` `hc` `eps`:f64 `dtype` | `key`, `val`, `mask`, `w_key`w, `w_query`w, `w_val`w, `w_branch`w, `h`:inout |
| `dfly_sel` | `M`(range) `blocks_in` `blocks` `ratio` `seqs` | `sel`, `nsel`, `src`, `bt`, `pos`, `cu` → `out`, `len`, `count`? |

`embed_lookup_q` with a scale a row (Engram's table) and `qsa_select`'s `own` are described in their
own sections; the rotary mode `imrope_gptj` is `idx_pool_gated`'s (below) and `rope`'s (its
multi-component modes).

### `ihc_pre`, `ihc_post`

Independent hyper-connections: the DeepSeek-V4 form with no mixing matrix and no Sinkhorn, so
neither `mhc_pre` (always mixes) nor `hc_read` fits. `h` is the `[M, hc*n]` stream buffer.

```
f        = f32(h)
r        = rsqrt( sum(f^2) / (hc*n) + eps )          the sum in f64, then f32; ONE scalar a row
c[j]     = ( sum_i fn[j][i] * f[i] ) * r             i ascending, f32
pre[j]   = sigmoid(c[j] * scale[0] + base[j]) + hc_eps                      j < hc
x[i]     = round( sum_{j<hc} pre[j] * f[j*n + i] )                          j ascending
post[j]  = post_mag * sigmoid(c[hc+j] * scale[1] + base[hc+j]) + hc_eps     with `post`
```

- `rows` is `2*hc` with `post` (the layer's connection; `scale` has two entries, `post_mag` is
  required, 2 in the model) or `hc` without (the head's collapse, `hc_head_*`; `scale` has one).
  Any other combination is `RAD_E_SHAPE`.
- **`post` carries `+ hc_eps`**: a saturated-low gate gives `hc_eps`, not 0. The stream is never
  normalised; only the scalar `r` sees its size.
- `fn`, `scale`, `base` and `post` are f32; `h` and `x` take the activation dtype.
- `ihc_post`: `h[j*n + i] = round( post[j] * f32(y[i]) + f32(h[j*n + i]) )`, in place, the product
  rounded to f32 before the add. No stream reads another, so in place is safe.
- The libraries' sums: libref as above; libr4d (`ihc_pre_bf16`, since WP16.2) in 16-byte pieces
  of the flattened row, thread `t` of 512 owning pieces `t, t + 512, ...`, the pieces and their
  eight values ascending, the lanes of a wave by the xor butterfly (16, 8, 4, 2, 1), the 16 waves
  from 0.0f in order, the sum of squares in f32 the same way. It agrees with libref within the
  op's bound (`x` one bf16 ulp, `post` 2e-4 relative) and its bytes depend on the row alone.

### `rmsnorm_ihc_junction`, `ar_rmsnorm_ihc_junction`

The junction between two blocks of an iHC model in one op. In sequence:

```
[a = round(a + b)]                                  `add`, when b is passed; stored into a
y  = rmsnorm(a; w_post, eps)                        the block's sandwich norm
ihc_post(y, post, h)                                h updated in place
[ihc_pre(h; fn, scale, base; rows, ihc_eps, hc_eps, post_mag) -> x, post]     tail 1 (default)
[xn = rmsnorm(x; w_next, eps)]                      the next block's input norm
```

Byte-identical to those ops of the same library in sequence (libr4d's row publishes the chain as
its `replaces` hook; libref and libavx compose their own ops). `rows` 2 hc writes the next write
weights into `post` (which ihc_post read first); `rows` hc is the head's collapse and leaves
`post`. `tail` 0 stops behind ihc_post (fn .. xn absent): an Engram writes h in front of the next
layer. `y` and `x` are the chain's intermediates, stored only when passed (the debug taps).

`ar_rmsnorm_ihc_junction` (device-only, `world_size` 2 or 4, plus the junction's parameters and
operands) is the exact `all_reduce` of `a` (after the add, which each rank applies to its own
partial) followed by the junction over the reduced sum, which lands in `a`; byte-identical to
`[add ->] all_reduce (exact) -> rmsnorm_ihc_junction`. The norms and a calibration read the sum,
so there is no lossy wire; at two ranks the exact wire's push is coded losslessly (about 12.1 bits
a value, the fused writes' form) from 512 KiB on rows of whole 256 values. At four ranks it is a
one-shot, for decode and verify heights; a caller issues the chain above them.

`overlap` 1 asks for the launch that goes beside compute, on the step's second lane; it selects
`ar_rmsnorm_ihc_junction_4rank_lane` at four ranks, which is the same kernel and the same
arithmetic (the kernel takes whole rows a block, so one a row is already as narrow as a wide
launch gets). A collective may only be issued on the second lane when the row it resolves to
says `overlap` 1.

### `mla_project_kv`

`mla_project` with unequal key and value widths. The weight `[heads * (k_dim + v_dim), latent]` is
the checkpoint's `kv_b`: head `h`'s rows start at `h * (k_dim + v_dim)`, its `k_dim` key rows first
and then its `v_dim` value rows. `absorb`: `y[m,h,j] = sum_{c<k_dim} a[m,h,c] * b[h*(kd+vd) + c][j]`,
`[M, heads, k_dim] -> [M, heads, latent]`. `expand`: `y[m,h,c] = sum_{j<latent} a[m,h,j] *
b[h*(kd+vd) + kd + c][j]`, `[M, heads, latent] -> [M, heads, v_dim]`. f32 accumulation, `c` / `j`
ascending, one rounding.

The order is libref's; a kernel may sum in another as long as a token's result depends on its own
row only, never on `M` or the launch's other rows (libr4d's WMMA law, `r4d_mla_kv_bf16.hip`:
absorb in steps of 16 ascending, expand in four ascending quarters added in order; within one bf16
ulp of libref). A tuned axis of such a kernel (libr4d's `mb`) moves no bit.

`mla_expand_gate` is `expand` followed by `gate_mul` over its output, `y[m, h*v_dim + c] =
round(f32(round(expand[m,h,c])) * sigmoid(f32(g[m, h*v_dim + c])))`: the expansion is rounded to
bf16 before the product, as the pair stores and reads it. libref and libavx run the pair itself
(their `mla_project_kv` expand, then their `gate_mul` in place); libr4d's fused row is held to its
own pair byte for byte (rad-kbench's fusion oracle, `r4d_fuse.cpp`). A graph whose libraries lack
the op issues the pair (`arch/hyv4flash`, `rad_op_declared`).

`mla_expand_gate_had_quant_i8g` (G-3c, levers-general L3) is `mla_expand_gate` followed by
`had_quant_act_i8g` over its `[M, heads * v_dim]` product (`group` 128): `q` int8 `[M, heads * v_dim]`,
`scale` f32 `[M, heads * v_dim / 128]`, `out_bf16?` the unrotated product. libref and libavx run the chain
itself; libr4d's row (M up to 64, a workgroup a token tile of 16 x head x 128-column group) is held to the
three rows it replaces byte for byte (the fusion oracle). `swiglu_clamped_had_quant_i8g` (G-3a) is the
same for `swiglu_clamped` then `had_quant_act_i8g` (the routed arm's clamped product and the rotated int8
quantiser of its down projection). `rmsnorm_ihc_junction` / `ar_rmsnorm_ihc_junction` with `group` 128 and
`xq`, `xs` (G-3b) additionally write `had_quant_act_i8g`'s codes of `xn` (tail 1 only), so the linears that
read `xn` issue no quantiser; the chain gains the quantiser as its last step.

`mla_row_norm_rope_store` (device-only) is Hy4-flash's latent cache row `[latent | rotary key]`,
`latent + rope_dim` columns a token, in one launch: `rmsnorm` over the first `latent` columns in place
(`w` of `latent` entries, `eps`), `rope` over the last `rope_dim` (one head, `mode` `gptj`, or
`imrope_gptj` with `sections` and `[3, M]` positions, `theta`, `scale`), then `kv_store` of the row as
one KV head of `(latent + rope_dim) / 2`, its first half the key slot and the rest the value slot, into
`kv_cache` `[blocks, 1, block_size, latent + rope_dim]` at `slot_mapping`. The row is left as the
chain leaves it. Byte-identical to the three ops (the same bodies run in the same order, one workgroup
of 256 threads a token; the norm's sum is the 256-lane partition at every width). It publishes no
`replaces` hook: the chain's operands are column slices of one buffer, which a hook cannot wire.
r4d_selftest runs it against the three rows on column-slice operands. `arch/hyv4flash` issues it in
front of the paged store (not the streamed one, nor with the debug taps on) when the op is declared.

### `mla_attn_paged_sink`, `mla_attn_sel_sink`, `attn_kv_sink`

Attention with Hy4-flash's learned sink: a per-head logit, in the same scale as the scores, that
joins the softmax denominator ONCE and carries no value.

```
s_j = scale * (q . k_j [+ q_rope . rope_j])          f32, scale = 256^-0.5 in both paths
out = sum_j exp(s_j) v_j / ( sum_j exp(s_j) + exp(sink[h]) )
```

`sinks` is an f32 weight `[heads]` (the rank's slice), natural-log domain. A call whose range has no
visible (mapped) key gives zero, with or without a sink. The result is independent of where the
maximum is taken (libref shifts by the maximum of the scores and the sink).

- **`mla_attn_paged_sink`** is `mla_attn_paged` (latent cache rows `[latent | rotated key]`,
  value = the latent) plus `window` and `sinks`; `q_rope` is required, there is no `gate` (Hy4's
  gate acts after the expansion: `gate_mul`). Sequence `s` owns rows `[cu[s], cu[s+1])`; row `i`
  sits at `p = seqused[s] - qlen + i` and sees keys `[max(0, p - window + 1), p]`, **the window
  counting the row's own token** (512 means the own token and the 511 before it; `window 0` is all
  of `0..p`). A page id < 0 or >= the pool contributes nothing. **`row0`** (optional, default 0)
  adds to `p`: the pipelined prefill's piece at rows `[row0, row0 + M)` of a one-sequence step asks
  this way for its queries' absolute positions, which the `seqused - qlen + i` form cannot give
  (that is the last `qlen` rows' formula). `cu_seqlens` stays the step's own and `M` is the piece's,
  so with `row0` 0 and `M` the step's rows nothing changes.
- **`mla_attn_sel_sink`** is `mla_attn`'s form: row `r` reads tokens `[0, length[r])` through its
  own table row `bt[r]` (page `bt[r][t / block_size]`, slot `t % block_size`); `length` is clamped to
  `blocks * block_size`. With a table that lists a sequence's pages in order it equals
  `mla_attn_paged_sink` at `window 0` (a test pins it), so a sequence crossing the dense limit has
  no seam.
- **`stable`** (both ops, optional, 0 or 1, default 0) is a promise about bytes, not about the
  value: with `stable 1` a row's output bytes are a function of its own operands, the cache it
  sees and the op's parameters, not of `M`, the launch's other rows or the number of sequences, so
  a verify row equals the single-row decode at its position at any stream count. libref and
  libavx compute every row on its own already and ignore it; the value both forms approximate is
  libref's. libr4d sums a grid anchored at the row's first visible key (16-token chunks, splits of
  64 tokens with a window and of 128 at window 0 and in the selection form, folded in ascending
  order, the sink once), at every `M` under `stable 1`, sizing its scratch for every row of
  the declared `M` and refusing a launch whose scratch is short (`RAD_E_SCRATCH`); under `stable
  0` it runs that law up to 16 rows (window) / 32 rows (window 0, selection) and one unsplit pass
  past them, which may differ in the last place. `stable 1` splits to its own cap, 48 rows (window,
  window 0 and the selection form), which covers a speculative step's verify heights: up to there a
  workgroup takes a slot instead of walking the row, and its scratch is sized for those partials (25
  MiB at 48 rows of 32 heads and 8 slots). Hy4-flash declares its decode-class rows with `stable 1`
  and its prefill rows with `stable 0`.
- **`attn_kv_sink`** is dense attention over separate keys and values (the non-absorbed prefill).
  `cu_q`, `cu_k` hold absolute offsets into `q` and into `k` / `v`; sequence `s` has `m_s` query
  rows and `n_s >= m_s` key rows (otherwise `RAD_E_SHAPE`), query `i` sits at key index
  `p = n_s - m_s + i` and sees `j <= p` with `p - j < window` (`window 0`: all). The value width may
  differ from the key width; `out` has the value's. libr4d's `attn_kv_sink_h256` serves keys and
  values of 256, bf16, any window and up to 65535 heads (bf16 Q.K, f16 P.V, the sink added to the
  denominator at the store); a sequence with `n_s < m_s` cannot be refused on the device and
  gets zero rows.
- **`mla_kv_split`** reorders the `kv_b` GEMM output `[N, heads*(k_dim+v_dim)]` and the rotated key
  part `[N, rope_dim]` into `k [N, heads, k_dim + rope_dim]` (the rope part the same for every head)
  and `v [N, heads, v_dim]`. A copy, converted to the outputs' dtype.

### `gate_mul`

`y = round(f32(a) * sigmoid(f32(g)))`, one rounding: HF's `attn_output * sigmoid(gate_states)`.
`act_mul` with `act` = `sigmoid` was considered and does not fit: it rounds the sigmoid to `y`'s
dtype before the product (the unfused pair), which is a different bf16 result, so the op exists.

### `idx_pool_gated`, `idx_score`

The compressed indexer (`HYV4FlashCompressedIndexer`): every `ratio` (4) consecutive tokens pool
into one key, and a query scores the keys of the groups that closed before it.

**`idx_pool_gated`** takes the raw token keys of `M` closed groups (`k [M*ratio, n]`, from
`qsa_work`'s stage) and writes each group's rotated key. For group `w`, slot `s`, channel `c`, all
f32 with no FMA, sums over `j` ascending:

```
val_s[c] = sum_j wv[c][j] * x_s[j]          gat_s[c] = sum_j wg[c][j] * x_s[j] + ape[s][c]
p_s[c]   = exp(gat_s[c] - max_s gat) / sum_s exp(gat_s[c] - max_s gat)      s ascending
y[c]     = sum_s val_s[c] * p_s[c]
z[c]     = round_k( gain[c] * (y[c] * rsqrt(mean(y^2) + eps)) )             the mean's sum in f64
```

then the last `rotary_dim` channels of `z`, adjacent pairs, at the group's FIRST token position
`pos[w]`: `ang = pos * theta^(-2i/rotary_dim)` (f32), `z[2i] = round_k(a cos - b sin)`,
`z[2i+1] = round_k(b cos + a sin)`. `round_k` is a rounding to `k`'s dtype (HF rounds to the token
keys' dtype twice, after the norm and after the rotation; an f32 model rounds nothing). `mode` is
`gptj` (`pos [M]`) or `imrope_gptj` (`pos [M, 3]`, a group's three components side by side as
`qsa_work` writes its `bpos` under M-RoPE, `sections "t h w"` summing to `rotary_dim / 2`:
pair `j` turns by the h position when `j % 3 == 1` and `j < 3h`, by the w position when `j % 3 == 2`
and `j < 3w`, else by t; with equal components it is `gptj`). The result goes to
`cache[page[w]]` (`[pages, 1, 4, n/4]`, a page's `n` elements contiguous, a page < 0 or out of
range skipped, two groups naming one page `RAD_E_INVAL`) and/or `out[w]`.

**`idx_score`**: `q [M, heads, n]` is already rotated at the query's position, `gate [M, heads]` is
`index_head`'s output, `k` the indexer cache (`[pages, 1, 4, n/4]`, or flat `[G, n]`), `bt [seqs,
blocks]`, `cu`, `nc [seqs]`.

```
w_h      = f32(gate[m][h]) * (heads^-0.5 * n^-0.5)
d_h      = sum_c f32(q[m][h][c]) * f32(key[c])                       f32, c ascending
score[m][b] = ( sum_{h < heads/2} w_h * max(d_h, 0) ) + ( sum_{h >= heads/2} w_h * max(d_h, 0) )
```

each half summed ascending (the order a WMMA kernel produces them in). A block `b >= nc[seq]`, with
a page < 0 or >= the pool, or past `bt`'s width: `-inf`. The op does no causal work: that is
`qsa_select`'s, with **`own` 1** (above). The group-boundary rule the indexer needs is therefore
`qsa_select(topk = group_topk - 1, ratio, signed = 1, own = 1)`; with it a query on a boundary
(`(p + 1) % 4 == 0`) keeps its complete own group out of the ranking and attends it whole, as HF
does, where the default would let it compete.

**`idx_pool_gated_fp8`** is the FP8 indexer's form (`RADIANCE_HY4_INDEXER=fp8`), vLLM's IndexPool
numerics on GLM's key layout: the key of `idx_pool_gated` with `round_k` the identity (the pooled,
normed, rotated key stays f32), then the quantiser of `dsa_pool` as vLLM's `fwht_quantize` applies
it: the ascending-stride Walsh-Hadamard transform, times `n^-0.5`, and E4M3 codes at
`scale = 2^ceil(log2(max(amax, 1e-4) / 448))`, nearest even. Unlike `dsa_pool` nothing is rounded to
bf16 between the transform and the codes. `n` is a power of two up to 256. `page` and `cache`, both
or neither, store into `dsa_pool`'s packed page (`cache` u8 `[pages, 1, 4, 34]`, `n` 128: the codes,
then the f32 scale at byte 128, the last four bytes untouched; a page < 0 or out of range skipped,
two groups naming one page `RAD_E_INVAL`); `q [M, n]` E4M3 and `scale [M, 1]` f32, both or neither,
receive the same codes and scales. The query side is `dsa_query` over the rotated query a row a
head (which rounds to bf16 after its transform), the score `dsa_score` at `heads` 16 with
`index_head`'s output cast to f32 as the gates (its `(heads n)^-0.5` is `idx_score`'s `w_h`
scale). libr4d serves both (`idx_pool_gated_fp8`, byte-equal to libref; `dsa_score_fp8_h16`).

**`idx_pool_gated_i8`** is the INT8 indexer's key (`RADIANCE_HY4_INDEXER=int8`): `idx_pool_gated_fp8`'s
f32 key and Hadamard, then symmetric int8 codes at the f32 scale `max(amax, 1e-4) / 127`, nearest even,
clamped to +-127. Operands, the packed page (`n` 128: 128 int8 codes, the f32 scale at byte 128) and the
`q [M, n]` i8 / `scale [M, 1]` outputs as `idx_pool_gated_fp8`'s. **`dsa_query_i8`** is `dsa_query`'s
int8 form (the Hadamard kept in f32, absmax / 127 a row). `dsa_score` with `dtype` `int8` reads i8
queries and the packed (or separate) i8 keys; libr4d rows `idx_pool_gated_i8`, `dsa_query_i8`,
`dsa_score_i8_h16` / `dsa_score_i8` (iu8 WMMA, int32 sums), byte-equal / exact against libref.

### `engram_ids`, `engram_norm`, `engram_gate`

Engram (`HYV4FlashEngramLayer`): a hashed n-gram lookup added to the hc streams in front of a layer.
The row gather between `engram_ids` and `engram_norm` is `embed_lookup_q` with a scale a row,
over the flattened `ids`.

**`engram_ids`**. For row `m` and shift `k = 0..ngram-1` (`k = 0` is the row's own token):

```
t_k   = the token k places back in the sequence;  `pad` when pos[m] < k (before the document start)
c_k   = map[t_k]  if 0 <= t_k < map_size  else  map[pad]          ids past the map read as pad
x_k   = c_k * mult[k]                                              int64, wrapping like torch
mix_g = x_0 ^ x_1 ^ .. ^ x_{g-1}                                   g = 2 .. ngram
ids[m][i] = floor_mod(mix_g, vocab_sizes[i]) + offsets[i]          head i of order g
mask[m]   = tok[m] != pad && tok[m] != image && tok[m] != video
```

The `heads` are `ngram - 1` equal blocks, block `b` using the `(b+2)`-gram (the bigram's heads
first). `floor_mod` is Python's. `pad` must index the map (`RAD_E_INVAL` otherwise). The caller
supplies `pos`, the position within the document, so the cold state of a new sequence is never read
(no `has_init`). `state [slots, W]` is `ngram_ids`' window of the committed ids before the step
(`ngram - 1 + n_spec` deep), read at `num_accepted - 1`, rewritten in `ple_conv`'s layouts (a decode
step when `num_accepted` is present, the prefill layout otherwise); `cache_idx` picks the slot of
each sequence (the sequence index when absent). It is optional and sits after `num_accepted`, so
the operands the design note lists keep their positions. One issue serves one Engram layer (the
multipliers, sizes and offsets differ a layer); the history is shared, so only the first issue of a
step may advance it. `ids` is i32 or i64, `mask` i32. `ahead_ids` (i32 `[A, heads]`) is
`ngram_ids`' read-ahead (above): `tok` then holds A more tokens, the last sequence's following prompt
(`cu` ends at the step's last row, that sequence's), hashed at the positions after its last into
`ahead_ids`; ids, mask and the window written back are the step's alone. Hy4-flash passes them to
the gather's `ahead`.

**`engram_norm`**: `y[m][i] = round( gain[i] * x[m][i] * rsqrt(mean_head(x^2) + eps) )`, one rms a
head of `n` (96) channels, the sum in f64. **`eps` is a parameter**: HF's port builds these norms as
`nn.RMSNorm(dim)` with no eps, which resolves to `finfo(dtype).eps`: 0.0078125 in bf16, 1.19e-7 in
f32 (vLLM and llama.cpp use the latter, and so does the Hy4-flash plugin by default). Tests state
which they use.

**`engram_gate`**: `key [M, hc*n]` and `val [M, n]` are the two projections of the normed rows,
`mask [M]` i32, `w_key`, `w_query`, `w_branch` `[hc*n]` (the `hc` per-stream gains joined),
`w_val [n]` (`unified_pre_gamma`); `h [M, hc*n]` is the streams, in place. With `mask[m] != 0`:

```
main[i]  = w_val[i] * val[i] * rsqrt(mean(val^2) + eps)                       no gain in this norm
for stream c:
  kn[i]  = w_key[c][i]   * key_c[i] * rsqrt(mean(key_c^2) + eps)
  qn[i]  = w_query[c][i] * h_c[i]   * rsqrt(mean(h_c^2)   + eps)              h before this add
  d      = ( sum_i kn[i] * qn[i] ) * n^-0.5                                   the sum in f64
  g      = sigmoid( sign(d) * sqrt(max(|d|, 1e-6)) )                          sign(0) = 0
  h_c[i] = round( f32(h_c[i]) + round( g * main[i] + w_branch[c][i] * main[i] ) )
```

Rows with `mask == 0` are untouched. Both roundings are to `h`'s dtype: HF forms the residual in the
model dtype and adds it to the stream. HF runs every step in bf16 tensors (each intermediate
rounded, the 3072-term dot summed in bf16); the op computes in f32 and rounds where stated, which is
why Engram layers get their own row in the parity report.

---

### `dfly_sel`

The page table a DFly2 draft row attends through (`libref/ref_dfly.cpp`; design
kernels/dfly2.md §1.4, §4). A block drafter's query pass runs a sequence's rows at positions
`a .. a+rows-1` past its committed end `a`; draft layer i reads the latent cache of a trunk sparse
layer and the selection that layer made at the trunk row of position `a - 1` (the *source* row,
`RadBatch::anchor_rows`). Over pages of `ratio` tokens (one indexer group a page) the keys of the
row at position `p` are the recalled closed pages and the tokens `[ratio*g0, p]`, `g0 = (a-1)/ratio`,
which is the form `mla_attn_sel_sink` reads (tokens `[0, len)` of a per-row table). No new
attention op is needed. For sequence `s` (rows `[cu[s], cu[s+1])`):

```
a = pos[cu[s]];  g0 = a > 0 ? (a-1)/ratio : 0;  k = src[s];  n = nsel[k]
n > 0:  nrec = n - 1, out[r][c] = sel[k][c]   for c < nrec     (the selecting source; its own page,
                                                               sel[k][n-1] = bt[g0], is read from bt)
n = 0:  nrec = g0,    out[r][c] = bt[s][c]    for c < nrec     (a densely attended source)
e = pos[r]/ratio - g0;  out[r][nrec + j] = bt[s][g0 + j] for j = 0..e;  -1 up to `blocks`
len[r] = nrec*ratio + (pos[r] - g0*ratio) + 1
```

`sel` is `[rows, blocks_in]` (qsa_select's output with `own` 1, snapshotted by trunk row), `nsel` its
counts (0 for a row that attended densely), `bt` the latent group's block table `[S, pitch]`, `pos`
and `cu` the query rows'. A row whose source is `-1` (the card did not position it) or outside
`sel`, or whose table needs more than `blocks` entries (`nrec + e + 1 > blocks`, a recalled count
past `blocks_in`, a page past the block table's pitch), gets `-1` everywhere and `len` 0 (the
attention then reads nothing; the proposal is verified anyway); libref returns `RAD_E_SHAPE` for
such a table in a debug build. Rows no sequence holds are emptied the same way. `count`, when
given, is each row's entry count (`nrec + e + 1`, 0 for an emptied row): `kv_resolve`'s `nsel` when
the latent group streams (the table's entries are block ids until it rewrites them as ring slots). The caller sizes
`blocks >= blocks_in + 1 + (rows - 1)/ratio` (Hy4-flash: `group_topk + 2`, 514 at real size). The
dense branch is exact because a trunk step writes `nsel` 0 only when every sequence ends at or below
`group_topk*ratio` keys, so `g0 <= group_topk - 1` and every closed page is recalled. Integer
only: libavx (`avx_hy4.cpp`) and libr4d (`r4d_dfly.hip`, one workgroup a row and 64 columns) give
libref's bytes (avx_check, r4d_emu_hy4 and r4d_selftest hold them to it on the golden cases and
seeded random geometries, `tests/hy4_dfly_cases.h`).

## Hy4-Flash

Independent hyper-connections, absorbed and dense sink attention, compressed gated indexer, Engram hash/norm/gate, Dragonfly-2 draft page selection, and scale-factor position grid resampling.

| op | params | operands |
|---|---|---|
| `attn_kv_sink` | `M`(range) `N` `heads` `head_dim` `window` `scale`:f64 `dtype` | `q`, `k`, `v`, `cu_q`, `cu_k`, `sinks`w → `out` |
| `dfly_sel` | `M`(range) `blocks_in` `blocks` `ratio` `seqs` | `sel`, `nsel`, `src`, `bt`, `pos`, `cu` → `out`, `len`, `count`? |
| `dsa_query_i8` | `M`(range) `n` `dtype` | `x` → `q`, `scale` |
| `engram_gate` | `M`(range) `n` `hc` `eps`:f64 `dtype` | `key`, `val`, `mask`, `w_key`w, `w_query`w, `w_val`w, `w_branch`w, `h`:inout |
| `engram_gate_ihc_attn` | `M`(range) `n` `hc` `rows` `engram_eps`:f64 `eps`:f64 `ihc_eps`:f64/opt `hc_eps`:f64 `post_mag`:f64/opt `dtype` `group`/opt | `key`, `val`, `mask`, `w_key`w, `w_query`w, `w_val`w, `w_branch`w, `h`:inout, `fn`w, `scale`w, `base`w, `w_next`w → `xn`, `post`?, `x`?, `xq`?, `xs`? |
| `engram_ids` | `M`(range) `heads` `ngram` `pad` `map_size` `image`/opt `video`/opt `advance`/opt | `tok`, `state`:inout, `cu`, `pos`, `token_map`w, `mult`w, `vocab_sizes`w, `offsets`w, `num_accepted`?, `cache_idx`? → `ids`, `mask`, `ahead_ids`? |
| `engram_ids_multi` | `M`(range) `heads` `ngram` `pad` `map_size` `n_layers` `image`/opt `video`/opt `advance`/opt | `tok`, `state`:inout, `cu`, `pos`, `token_map`wt, `mult`wt, `vocab_sizes`wt, `offsets`wt, `num_accepted`?, `cache_idx`? → `ids`, `mask`, `ahead_ids`? |
| `engram_norm` | `M`(range) `heads` `n` `eps`:f64 `dtype` | `e`, `gain`w → `y` |
| `gate_mul` | `M`(range) `n` `dtype` | `a`, `g` → `y` |
| `grid_embed_sf` | `M`(range) `n` `side` `dtype` `offset`:f64/opt | `x`:inout, `table`w, `coord` |
| `idx_pool_gated` | `M`(range) `n` `ratio` `rotary_dim` `eps`:f64 `theta`:f64 `mode` `sections`/opt `block_size`/opt `dtype` | `k`, `wv`w, `wg`w, `ape`w, `gain`w, `pos`, `page`?, `cache`:inout? → `out`? |
| `idx_pool_gated_fp8` | `M`(range) `n` `ratio` `rotary_dim` `eps`:f64 `theta`:f64 `mode` `sections`/opt `block_size`/opt `dtype` | `k`, `wv`w, `wg`w, `ape`w, `gain`w, `pos`, `page`?, `cache`:inout? → `q`?, `scale`? |
| `idx_pool_gated_i8` | `M`(range) `n` `ratio` `rotary_dim` `eps`:f64 `theta`:f64 `mode` `sections`/opt `block_size`/opt `dtype` | `k`, `wv`w, `wg`w, `ape`w, `gain`w, `pos`, `page`?, `cache`:inout? → `q`?, `scale`? |
| `idx_score` | `M`(range) `n` `heads` `blocks` `seqs` `dtype` | `q`, `gate`, `k`, `bt`, `cu`, `nc` → `score` |
| `ihc_post` | `M`(range) `n` `hc` `dtype` | `y`, `post`, `h`:inout |
| `ihc_pre` | `M`(range) `n` `hc` `rows` `eps`:f64 `hc_eps`:f64 `post_mag`:f64/opt `dtype` | `h`, `fn`w, `scale`w, `base`w → `x`, `post`? |
| `mla_attn_paged_sink` | `M`(range) `heads` `latent_dim` `rope_dim` `block_size` `window` `scale`:f64 `dtype` `stable`/opt `rope_theta`:f64/opt `rope_scale`:f64/opt `rope_mode`/opt `rope_sections`/opt `kv_dtype`/opt `kv_rot`/opt | `q`, `q_rope`, `kv`, `block_table`, `seqused`, `cu_seqlens`, `sinks`w → `out`, `rope_pos`? |
| `mla_attn_sel_sink` | `M`(range) `heads` `latent_dim` `rope_dim` `blocks` `block_size` `scale`:f64 `dtype` `stable`/opt `rope_theta`:f64/opt `rope_scale`:f64/opt `rope_mode`/opt `rope_sections`/opt `kv_dtype`/opt `kv_rot`/opt | `q`, `q_rope`, `kv`, `bt`, `length`, `sinks`w → `out`, `rope_pos`? |
| `mla_expand_gate` | `M`(range) `heads` `k_dim` `v_dim` `latent_dim` `dtype` `kv_rot`/opt | `x`, `w`w, `g` → `y` |
| `mla_expand_gate_had_quant_i8g` | `M`(range) `heads` `k_dim` `v_dim` `latent_dim` `group` `dtype` | `x`, `w`w, `g` → `q`, `scale`, `out_bf16`? |
| `mla_kv_split` | `M`(range) `heads` `k_dim` `v_dim` `rope_dim` `dtype` | `kvb`, `k_rope` → `k`, `v` |
| `mla_project_kv` | `M`(range) `heads` `k_dim` `v_dim` `latent_dim` `mode` `dtype` `kv_rot`/opt | `a`, `b`w → `y` |
| `qsa_norm_work_pool_tail` | `M`(range) `n` `ratio` `ring` `seqs` `rotary_dim` `eps`:f64 `theta`:f64 `mode` `sections`/opt `block_size`/opt `dtype` `work`/opt `key_eps`:f64 | `k`, `pos`, `cu`, `state`:inout, `sidx`, `bt`, `wv`w, `wg`w, `ape`w, `gain`w, `rope`? → `page`, `bpos`, `nc`, `cache`:inout?, `key_gain`w |
| `qsa_norm_work_pool_tail_fp8` | `M`(range) `n` `ratio` `ring` `seqs` `rotary_dim` `eps`:f64 `theta`:f64 `mode` `sections`/opt `block_size`/opt `dtype` `work`/opt `key_eps`:f64 | `k`, `pos`, `cu`, `state`:inout, `sidx`, `bt`, `wv`w, `wg`w, `ape`w, `gain`w, `rope`? → `page`, `bpos`, `nc`, `cache`:inout?, `key_gain`w |
| `qsa_norm_work_pool_tail_i8` | `M`(range) `n` `ratio` `ring` `seqs` `rotary_dim` `eps`:f64 `theta`:f64 `mode` `sections`/opt `block_size`/opt `dtype` `work`/opt `key_eps`:f64 | `k`, `pos`, `cu`, `state`:inout, `sidx`, `bt`, `wv`w, `wg`w, `ape`w, `gain`w, `rope`? → `page`, `bpos`, `nc`, `cache`:inout?, `key_gain`w |
| `qsa_work_pool_tail` | `M`(range) `n` `ratio` `ring` `seqs` `rotary_dim` `eps`:f64 `theta`:f64 `mode` `sections`/opt `block_size`/opt `dtype` `work`/opt | `k`, `pos`, `cu`, `state`:inout, `sidx`, `bt`, `wv`w, `wg`w, `ape`w, `gain`w, `rope`? → `page`, `bpos`, `nc`, `cache`:inout? |
| `rmsnorm_ihc_junction` | `M`(range) `n` `hc` `rows` `eps`:f64 `ihc_eps`:f64/opt `hc_eps`:f64/opt `post_mag`:f64/opt `tail`/opt `dtype` `group`/opt | `a`:inout, `b`?, `w_post`w, `post`:inout, `h`:inout, `fn`w?, `scale`w?, `base`w?, `w_next`w? → `xn`?, `y`?, `x`?, `xq`?, `xs`? |
| `ar_rmsnorm_ihc_junction` | `M`(range) `n` `hc` `rows` `eps`:f64 `ihc_eps`:f64/opt `hc_eps`:f64/opt `post_mag`:f64/opt `tail`/opt `world_size` `dtype` `group`/opt `overlap`/opt | `a`:inout, `b`?, `w_post`w, `post`:inout, `h`:inout, `fn`w?, `scale`w?, `base`w?, `w_next`w? → `xn`?, `y`?, `x`?, `xq`?, `xs`? |

## Adding an Op

1. Declare the op schema in `libref` (or the owning kernel plugin) via `RadOpSchema`.
2. Add the matching row to the appropriate table above.
3. Run `tools/ops_doc_check.sh docs/OPS.md build/bin/rad-schemas build/radiance_home/kernels/*.so` (or `ctest -R ops_doc`) to verify zero disagreements.
