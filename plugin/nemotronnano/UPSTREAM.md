# nemotronnano (freqmodn's Cascade 3 plugin)

The `nemotronnano` architecture serves freqmodn's
[Cascade-3-30B-A3B-rad-iq4r-v4](https://huggingface.co/freqmodn/Cascade-3-30B-A3B-rad-iq4r-v4/tree/c855816b5f35db4e4b1f42df4000122fa40307c3),
a 4-bit conversion of NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B. The container names this architecture, so
no other plugin can open it.

## Source

- `0001-Adjustments-to-run-nvidia-Nemotron-Labs-Cascade-3-30.patch` in that repository at revision
  `c855816b5f35db4e4b1f42df4000122fa40307c3`, 47,840 bytes, SHA-256
  `334bcbdb734b6a81316f5d896c5b0a83948743fa1dc24b57eb122211449f00b6`.
- The patch is commit `d3a8e748e3e258ff0ec554a8f8effe485990a8f1` on Radiance v2.11.0 (`127f1647`), by
  freqmodn. The model card gives its subject as "Adjustments to run
  nvidia/Nemotron-Labs-Cascade-3-30B-A3B made by DS 1214".
- Licence, from the model card: "Feel free to use this under Apache 2 license if anyone wants to base
  official radiance support on this."

## Files

| Upstream | Here |
|---|---|
| `arch/nemotronnano/CMakeLists.txt` | `arch/nemotronnano/CMakeLists.txt`, unchanged |
| `arch/nemotronnano/nemotronnano.cpp` | `arch/nemotronnano/nemotronnano.cpp`, one line changed |
| `arch/common/rad_block_moe_q.h` (`MoeQ::Src::pad_ff`) | not taken: `MoeQ::Config::pad_ff`, from kr4ckhe4d's change, does the same padding, and the changed line sets that field |
| `core/format/checkpoint.cpp` (raw `nemotron_h` checkpoints go to `nemotronnano`) | not taken: a raw Cascade 3 checkpoint goes to `nemotronh`, which serves it |

So `nemotronnano` opens `.rad` files that name it, and `rad-convert` makes new Cascade 3 files for
`nemotronh`.

## Limits

One card. At two ranks the plugin refuses the model: 1,920 columns are fifteen 128-column blocks. Its
author did not run its four-rank split, and neither has Brilliance. The model has no drafter.

## Updating

Compare a new patch with the two files here and keep the `pad_ff` line. If upstream Radiance takes a
`nemotronnano` of its own, drop this folder and its line in `win/cmake/BrillianceProjects.cmake`.
`tests/nemotronnano_test.cpp` declares and steps the container's layout.
