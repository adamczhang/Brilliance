# Radiance-Looper

## Windows integration

Brilliance builds revision `51df99a0` as a separate plugin for the
[Windows SDK ABI 2](../../win/PLUGINS.md) and Radiance ABI 53. The three opt-in profiles live
in `win/profiles/`. Build both DLLs with the matching Brilliance SDK.
The local `loopk` build reports its configured gfx12 targets or `host` for the
reference-only build. Keep `LOOPK_BUILD_TARGET` in the CMake and plugin metadata.

- Upstream: adamczhang/Radiance-Looper, https://github.com/adamczhang/Radiance-Looper (Apache-2.0, a
  fork of radiance). Modes: alesha-pro's recurrent two-pass adapter on Qwen3.8-Flash-Next
  (`looper-mode: flash-next`, MIT adapter) and 0xBakeer's HC-Cascade v4.0 on Qwen4-35B-A3B
  (`looper-mode: hc-cascade`).
- Base: commit 51df99a0 (v2.9.0-looper.1, Radiance v2.9.0, plugin ABI 51). Ported for Brilliance 0.4.6.
- Update steps: win/PLUGINS.md section 7 (and 2.3).
- User docs: docs/LOOP.md, docs/HC-CASCADE.md. Licence notice: NOTICE, "Radiance Looper".

## What Brilliance builds

This folder builds a second plugin home, `<build>\radiance_home_looper` (`share\radiance-looper` in a
package). `win\serve.ps1` puts it first on the radiance-home path for a profile with any `looper-*`
option; a server without it loads exactly the stock plugins.

- `kernels\loopk.dll`: `loopk/` here.
- `architectures\qwen4exp_fp8.dll`: the stock `arch/qwen4exp_fp8` source built with
  `RAD_QWEN4EXP_LOOP=1 RAD_LOOP_HOOKS=1`; its file name shadows the stock plugin.

## File map (upstream path -> path here)

    plugin/loopk/                      -> plugin/looper/loopk/
    arch/qwen4exp_fp8/loop/*           -> plugin/looper/arch/qwen4exp_fp8/loop/  (including tests/)
    arch/common/rad_loop_hook.h        -> arch/common/rad_loop_hook.h  (the fork's path)
    hook sites in arch/common/rad_block_moe_q.h, rad_block_attn_gated_q.h, rad_block_gdn_q.h and
      arch/qwen4exp_fp8/qwen4exp_fp8.cpp -> the same files

Only `looper_types.inc.h` and `looper_glue.inc.h` remain in the stock `arch/qwen4exp_fp8/loop/`.
The architecture includes them unconditionally, but both are empty unless `RAD_QWEN4EXP_LOOP` is set.
The enabled architecture and its graph and module tests get `plugin/looper/arch/qwen4exp_fp8` as a
private include root. Neither the stock plugin nor the two stock graph builds get that root. The
shared blocks still need `rad_loop_hook.h` for the stock expansions of their inline hook sites.

Brilliance's own: `CMakeLists.txt` (this folder), this file, the two stock seams, the private
`looper_impl.inc.h`, and the tests `loop_fingerprint.py` (the Windows port of
upstream's `loop_fingerprint.sh`), `loop_stock_source.py` and `loop_stock_home.py`.
Also Brilliance's: `arch/qwen4exp_fp8/loop/tests/ref/`, the numpy reference that writes
`loop_module_test`'s goldens (upstream ships neither the goldens nor their generator; `ref/README.md`
has the provenance).
Not taken: upstream's `tests/arch_test_stream_stubs.cpp` and `loop_fingerprint.sh`.

## Changes from upstream, one line each

Taken unchanged at the port: `loopk/` (all six files), `loop_adapter.cpp`, `loop_adapter.h`,
`loop_qwen4exp.h`, and the tests `loop_module_test.cpp`, `loopk_v4_test.cpp` and
`make_random_adapter.py`. Changed:

- loopk/loopk.hip: `#include "../../../libr4d/r4d_chain.h"` (upstream `../../`), for the extra
  folder level here. Path only.
- loopk/cascade_kernels.hip: refuse a step of more than 65535 rows (grid.y) with RAD_E_SHAPE, as
  tests/gpu_kernel_audit.py requires.
- Both projects use ABI number 51 with different layouts. The fork's `RadBatch::reasoning_h` field became two additive host
  functions, `abi/rad_reasoning_rows.h` (`rad_declare_reasoning_rows`, `rad_batch_reasoning_rows`),
  served by core/build/rad_builder.cpp, core/sched/batch.cpp and core/rad_core.h. cascade.h and
  cascade.inc.h read the mask through them. Reason: the stock plugins and the ABI layout table stay
  unchanged.
- rad_loop_hook.h: `RAD_LOOP(...)` and `RAD_LOOP_ELSE((looper), (stock))` macros, empty outside the
  looper build, so every hook sits on a line the stock code already has; the larger blocks moved to
  looper_types.inc.h and looper_glue.inc.h, included on lines that were blank. Reason: the stock
  plugins keep their bytes and line numbers (tests loop_stock_source, loop_graph_fingerprint,
  loop_stock_home).
- The looper build refuses a Qwen4 model that sets no looper-mode and no looper environment, refuses
  RADIANCE_PIPE_STAGE, and turns the TP2 host pipe off while the loop is on (looper_impl.inc.h).
- tests/loop_module_test.cpp and tests/loopk_v4_test.cpp use the targets' private `core` include
  root for `plugin/plugin_dlopen.h` instead of climbing out of the architecture tree. On Windows
  only, both tests use unbuffered stdout: the UCRT rejects a zero-sized line buffer at startup.
- loop_qwen4exp.inc.h: the missing-kernel message names `kernels\loopk.dll` of the looper home.
- The `RADIANCE_DRAFTER=mtp` benchmark switch is left out.
- tests/loop_tests.cmake: the fixture `loop_module_golden` writes the goldens into the build tree
  from tests/ref/ when LOOP_TEST_ADAPTER is set and LOOP_TEST_GOLDEN is not, so loop_module_test
  runs instead of skipping.
- tests/loop_tests.cmake: Brilliance's test registration (the three stock tests above, the Windows
  fingerprint script); tests/loop_graph_test.cpp: the refusal above and the `looper-mode: off`
  declare on the kit's own meta.
