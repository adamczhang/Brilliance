# ktqi -- KTQ linears and token embeddings on RDNA4 (gfx12)

Output plugin: `kernels/ktqi.so` (Plugin ABI 48, interface version 8, `common/ktqimport/include/ktqi_abi.h`).

One codebook: **mad**.

The radiance kernel plugin for KTQ weights: a trellis-coded weight at any rate in 1/8 steps (K = m/16, from 0.125
to 8 bits a weight), decoded on the GPU in the GEMM itself. Device code targets gfx12 (`gfx1201`, `gfx1200`, or
`gfx12-generic`; the loader prefers an exact-chip object first). Host code and host unit tests build and run without a GPU.

## What it serves

Rows of the op `ktqi_dense` (radiance picks the path by the launch's real rows and the act mode):

| row | act | what it does |
|-----|-----|--------------|
| `ktqi_gemm_nt` | f16 / bf16 | the f16 WMMA kernel. Below 512 rows it is the whole linear; from 512 rows a two-pass prefill (T2: the decoded plane once per launch). |
| `ktqi_gemm_nt_a8` | `a8t`, `a8g128`, `a8g256`, `a8g512`, `a8g1024` | the A8 path from 129 real rows: rows rotated and quantised to int8 once (actq), the trellis decoded once per column chunk into an int8 plane (wdec8), then radiance's i8a8 GEMM. Below 129 rows it falls back to the f16 row. mad at `a8g128` with 1 to 8 rows takes the byte-sum GEMV (`ktqi_mad.hip.h`). |
| `ktqi_actq` | (producer side) | the A8 quantiser for up to six consumers of one x (AQ, interface version 8): optional pre stage (rmsnorm, silu_mul, gelu_mul, mul, sigmoid_mul), residual add, packed rows. |
| `ktqi_rerank` | (head) | logit rerank against a ktqi head for the drafter's candidates (up to 256 a row). |
| `embed_ktqi_gather` / `ref_embed_ktqi` | (token table) | the token embedding gathered from a ktqi trellis table: device row and host row (the reference). |
| `embed_tq_gather` / `ref_embed_tq` | (token table) | the token embedding from a table-quantised fwht128 table: device and host rows. |

INT8 VERIFY (the declaration's `int8_verify` parameter, chosen per model by the architecture plugin: `common/ktq_arch/ktq_kernel_opts.h`; tuning notes and measurements: [docs/PERFORMANCE.md](../../docs/PERFORMANCE.md)): with it on a mad `a8g128` launch of 17 to 128 rows
(the speculative verify at 3..16 sequences, short prompts) runs on the A8 path's int8 rows (`nt_pass_i8`: iu8 WMMA, the A8
path's int sums, folded exactly a 128-feature block; the producers' AQ planes from 17 rows) instead of the f16 row -- int8
activations, so another output. Off, nothing changes (`test_ks` checks both).

Codebook: **mad** (IQR's computed code on the int8 grid, byte-sum form; the linears, the A8 path and the token table). Any other
codebook name is refused by name (`RAD_E_DTYPE` at the op's parse, `RAD_E_FORMAT` at the encoding
read), so a container that names one fails at load.

Per-weight activation modes come from the container's `ktq.act.<weight>` key (`common/ktqimport/include/ktq_act.h`): `f16`, `a8t`,
`a8g<N>` (N a multiple of 128). A value the parser does not know is refused, never read as f16.

Not in this plugin: the int4-activation (A4) path and the V1 / V2 f16 kernels.

ABI 48 kernel chaining: `ktqi` exports `rad_kernel_chain` (returning 2 for all 9 device rows) with `r4dchain` decode/verify kernel forms for `M <= 64`, wave-uniform buffer descriptors (`ktqi_uniform_ptr`), and `TH_LOAD_NT` non-temporal loads for streaming MoE weights. Prefill paths (`M > 64`, T2, A8) remain unchained.

## Load guard (`rad_plugin_open`)

`ktqi.so` exports `rad_plugin_open()` (`rows.c`) to check `/sys/class/kfd/kfd/topology/nodes/*/properties` at load time:
- If no KFD GPU node exists (CPU-only host tools and build checks) or at least one `gfx12` GPU node (`gfx_target_version` in `120000..129999`) is present, `ktqi.so` loads normally (`RAD_OK`).
- If KFD lists GPU nodes and none is `gfx12`, `rad_plugin_open()` refuses load with `RAD_E_UNSUPPORTED`.

## MoE: routed experts (`moe_ktq_gate_up`, `moe_ktq_up`, `moe_ktq_down`)

The gate/up, ungated up, and down projections of a routed mixture of experts whose weights are `ktqi` records -- the same record,
`suh` / `suh.1` / `svh` planes and rates as a trunk weight, so `ktqquant` / `ktqimport` import an expert the same way they
import a trunk linear (`gate_up` stacked: gate rows then up rows with `suh.1`; `up` and `down` plain). The contract is
`common/ktqimport/include/ktqi_moe_abi.h` (interface version 6): routing by `sorted_tok` / `expert_offset`, parity-class
weight tables, `h_rot`, and `dtype` carrying the format's rate (`ktqi_rate_parse`; stock values are refused), with
`codebook` `mad`, `a_rot = 0`, and `bi` / `xring = 0`, so stock and `ktqi` libraries load cleanly into one registry.

| row | domain | what it does |
|-----|--------|--------------|
| `ktqi_moe_gate_up` | device | units pass, then workgroups per `(unit, 128 output columns)`: gathers token rows, rotates by `suh` / `suh.1`, decodes both halves in registers, computes gated MLP (`silu` default or `gelu_tanh` via `glu`, optional `limit`), and rotates by down's `suh` when `h_rot = 1` |
| `ktqi_moe_up` | device | ungated routed projection (`relu2`, used by `nemotronh_ktq`): single weight plane without `suh.1`, optional `h_rot = 1` |
| `ktqi_moe_down` | device | down projection over sorted `h` rows (read as given when `h_rot = 1`), writing bf16 `y` |
| `ref_moe_ktqi_gate_up`, `ref_moe_ktqi_up`, `ref_moe_ktqi_down` | host | host references (`moe_ref.c`): step-for-step contract check against the oracle decode |

- **Dispatch modes (`KTQI_MOE_MODE` and `moe_auto_pick`).** `auto` (default), `f16` (f16 WMMA), `dot` (`sudot4` byte-sum `dot_run` for narrow decode/verify), and `i8` (INT8 WMMA `wmma_i32_16x16x16_iu8` for wider batches; legacy `EXL3I_MOE_MODE` fallback through `r0.8.x`). `moe_auto_pick()` selects by per-expert row density independent of rate `m`: when `T <= KTQI_MOE_DOT_ROWS * n_expert`, it uses `AUTO` (`dot_run` for `nrows <= 2` plus `i8` WMMA for longer runs in one decode launch); above that density, it uses `I8` from `T >= 128` (`W_moe < 1024`) or `T >= 512` (`W_moe >= 1024`), and `F16` below. Keeping the choice independent of `m` keeps `gate_up`/`up` and `down` matched on mixed-rate layers.
- **Forms (`KTQI_MOE_FORM`) and sparse decode threshold.** `decode` (up to `16` rows per workgroup tile for dense MoEs, or up to `64` rows for sparse MoEs with `n_expert >= 128`, rotating in-workgroup) and `prefill` (multi-tile with a prep rotation dispatch; legacy `EXL3I_MOE_FORM` fallback through `r0.8.x`). `TH_LOAD_NT` non-temporal loads keep streaming expert weights out of L2.
- **Decode K-split (`KTQI_MOE_KSN`).** Optional benchmark/tuning override (`0`, `1`, `2`, or `4`; default auto heuristic) controlling the K-split slice count on `gate_up`/`up` `dot_run` decode launches when `grid.x * max_units < 64` and `K / 128 >= 2 * ksn`.
- **Experimental fused `a8g128` epilogue (`KTQI_MOE_H_A8`).** Default `0` (off). When set to `1` under `KTQI_MOE_MODE_I8` with `h_rot = 1`, `ktqi_moe_gate_up` and `ktqi_moe_up` write quantized `a8g128` (`aq` + `sa`) in-place into `h` so `ktqi_moe_down` reads `h` directly and skips `moe_prep`. This is an off-contract, process-coupled mode between `gate_up`/`up` and `down` in the same process; do not use it with host reference `ref_moe_ktqi_*` or other `f16` consumers of `h` (see `common/ktqimport/include/ktqi_moe_abi.h`).
- **Units.** `ktqi_moe_units_kernel` turns `expert_offset` into `(expert, row range)` units once per launch and zeroes rows owned by no expert; empty experts cost nothing and long runs split across multiple units.
- **Numerics.** Against the host reference, device outputs stay within rounding (`test_moe` bounds `h` at `max |ref| / 256` and `y` at one bf16 ulp `max |ref| / 128`).
- **Tensor parallelism: width-sharded TP and whole-expert EP.** `common/ktq_arch/ktqi_moe_bank.h` supports both modes across TP1, TP2, and TP4:
  - **Width-sharded TP (default when `moe_intermediate_size % (128 * world) == 0`):** every rank shards every expert along the intermediate dimension (`N / world`) using `RAD_SHARD_ROW_PARTS` (for `gate_up`) and `RAD_SHARD_COL` (for `down`), balancing load across all cards without expert skew.
  - **Whole-expert EP (fallback, or forced via `RADIANCE_EXPERTS_WHOLE=1`):** rank `r` owns experts `[r E / W, (r + 1) E / W)` whole (`E / W` even for the two parity tables), with a single all-reduce summing rank outputs.
- **Architecture wiring.** `common/ktq_arch/rad_block_moe_q_ktq.h` (`MoeQKTQ`, format 15, `Config::expert_ktqi`) and `common/ktq_arch/ktqi_moe_bank.h` drive all six routed KTQ MoE plugins (`qwen35_ktq`, `qwen4_ktq`, `gemma4_ktq`, `bailing_ktq`, `nemotronh_ktq`, and `hyv4flash`), including `SideOps` (`shared_side`) overlap with parallel dense/shared arms.
- **Not in this plugin:** `a_rot = 1`, fused `moe_ktq_gate_up_down`, persistent counter launches, and nonzero `bi` / `xring` (refused cleanly at parse/launch).

### The codebook hook

Everything above sits on ONE decode on each side; nothing else in the MoE files names a codebook:

- **Host:** `ktqi_decode_what_rows()` (`common/ktqimport/common/ktqi_decode.h`), which `moe_ref.c` calls once an expert.
  Its codebook is `ktqi_codebook_value(state, cb)`.
- **Device:** the rate policy `R` of `ktqi_rate.hip.h`, a template parameter of every kernel in `ktqi_moe.hip.h` (used
  in exactly one line, `plan.decode(w)` in `moe_pass`). The mad-only shortcuts of the dense decode form (DQ: grid indices
  into the WMMA, the byte-sum GEMV) are deliberately not used by the MoE kernels.

A new codebook `X` implements:

1. `ktqi_decode.h` / `.c`: an `KTQI_CB_X` id, its name in `ktqi_codebook_name` / `_from_name`, and
   `ktqi_codebook_value(state, KTQI_CB_X)` -> the fp16 bits of a 16-bit state's value (the oracle; the encoding's
   transform then reads `X/h128/k<rate>`).
2. `ktqi_rate.hip.h`: rate policies with `R::NW`, `R::words(m)`, `R(lane, m)` (the lane plan: `woff[2][NW]`) and
   `v8h decode(const unsigned (&w)[2][NW])` returning the lane's WMMA A fragment of fp16 values -- for the existing
   `RateInt` / `RateFrac` that is one more arm of `ktqi_fin16<CB>` / `ktqi_hash4<CB>` (the state extraction, the lane
   plans and the fractional rates are codebook-free).
3. Split translation units `ktqi_moe_X_{int,frac}.hip` (as `ktqi_moe_mad_{int,frac}.hip`) exporting `ktqi_launch_moe_X`, one more
   case in `moe.c`'s `op_launch`, and `X` in the rows' `RAD_CIN("codebook", ...)` (`rows.c`).

`tests/ktqi_gpu_test.hip` section A checks a policy's decode against the oracle bit for bit at every rate; `test_moe`
then needs no change (its cases name the codebook once, in `moe_fixture.h`).

## Files

- `rows.c`: the rows, their constraints (codebook, act, K and N in 128s), and the shape hook.
- `nt.c`: the host side of `ktqi_gemm_nt` and `_a8`: operands, dispatch, the scratch arenas, the record's layout hooks.
- `ktqi_nt.hip.h`, `ktqi_nt_mad_int.hip`, `ktqi_nt_mad_frac.hip`: the f16 kernel (mad). `ktqi_rate.hip.h`: the decode
  policies (integer and fractional rates, the lane plans in `ktqi_plan*.h`).
- `ktqi_a8*.hip`, `ktqi_8a8.hip.h`, `ktqi_a8.h`, `ktqi_a8_dev.h`: the A8 path. `ktqi_mad.hip.h`: the mad GEMV.
- `ktqi_rerank.hip`, `rerank.c`, `rerank_ref.c`: the rerank row and its host reference.
- `embed_ktqi.*`, `embed_tq.*`: the two token-embedding gathers.
- `moe.c`, `moe_ref.c`, `ktqi_moe.hip.h`, `ktqi_moe_mad_int.hip`, `ktqi_moe_mad_frac.hip`, `ktqi_moe_dev.h`, `ktqi_moe.h`: the routed-expert rows
  (host side and layout hooks, host reference, kernels; the imported parts are named in the root NOTICE).
- The oracle (every decoder is checked against it) is `common/ktqimport/common/ktqi_decode.c`; the record's encoding is
  `common/ktqimport/include/ktqi_encoding.h` (transform `<codebook>/h128/k<rate>`, `/r16` for the head's row order).

## Build

```
cmake -S . -B build-ktqi -G Ninja -DCMAKE_PREFIX_PATH=<radiance install, plugin ABI 48> -DKTQ_BUILD_QUANT=OFF -DKTQ_BUILD_QWEN35=OFF -DKTQ_BUILD_QWEN4=OFF -DKTQ_BUILD_GEMMA4=OFF -DKTQ_BUILD_BAILING=OFF -DKTQ_BUILD_NEMOTRONH=OFF -DKTQ_BUILD_HY4=OFF -DKTQ_BUILD_RICURSIVE=OFF
cmake --build build-ktqi -j
```

With HIP and `RAD_GPU_TARGETS` including gfx1201, gfx1200 or gfx12-generic the library and the device tests build; without it the library is
left out and the host tests still build. `KTQI_BUILD_ID` sets the build id the plugin reports.

## Test

- Host (no device): `ctest --test-dir build-ktqi -L host --output-on-failure` -- `ktqi_plan_test`, `ktqi_plan_tab_test`,
  `ktqi_slot_test`, `ktqi_twopass_host_test` (the A8 arithmetic, the arena, dispatch and refusals with the launchers
  stubbed), `ktqi_rerank_host_test`, `embed_ktqi_test` (the embedding host rows against the oracle, bit for bit, mad),
  `ktqi_moe_host_test` (the routed-expert reference against the oracle's whole-weight decode in double; table forms,
  classes, the `h_rot` pair, the zero rule; the limit; the refusals), and `ktqi_moe_schema_test`.
- Device (a gfx12 card): `ctest --test-dir build-ktqi -L gpu --output-on-failure` -- `ktqi_gpu_test`, `ktqi_twopass`
  (and `ktqi_twopass_nofuse`, the A8 path's two passes), `ktqi_ks`, `ktqi_r16`, `ktqi_aq`, `ktqi_rerank`,
  `embed_ktqi_gpu_test`, `ktqi_moe` (the routed-expert rows against the host reference on synthetic experts:
  K 2 .. 6, 2.5, 4.125, 0.5, 7.625; 1 .. 64 experts; top_k 1 / 2 / 8; 1 .. 700 tokens; empty experts, protected rows,
  dropped slots; the bit-exact invariants; the refusals).
- Timing: `bench_twopass <path/to/ktqi.so> --rate 4 --codebook mad --modes f16,a8,a8x,phases` (a driver, not a test).
- Timing of the routed rows beside the dense row: `test_moe <path/to/ktqi.so> --bench` (a driver, not a test).

`cmake --install build-ktqi` installs the kernel plugin as `${RAD_PLUGIN_INSTALL_HOME}/kernels/ktqi.so`.

The path a launch takes follows from its shape and act mode alone. The device tests and the bench compare each fast
form with the form it replaces through test pins (`ktqi_pin.h`, `ktqi_test_pin`, reached by `dlsym`): the A8
threshold and chunk, the decode form's K split, the mad GEMV, the one-row DOT form, the two-pass prefill form, the
residual rmsnorm's split and the fused A8 GEMM. A served engine never sets them.
