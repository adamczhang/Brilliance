# RadianceDeepSeek41 prefill plugin

[Source at de1790ac530c9e6735daabfd5ace8457986321c1](https://github.com/Pearcenator/RadianceDeepSeek41/tree/de1790ac530c9e6735daabfd5ace8457986321c1)
by Pearcenator, based on Radiance 2.10.1, Apache-2.0. This selective port
updates the Windows overlay from `6092f33890bda9444189b36181fa9a0fa3abd60b`.

## Adopted changes and Windows differences

The Windows DLL compiles the shared `libr4d/r4d_ds41_elem.hip` with private
`BRL_PEARCE_PREFILL` hooks. The plugin's `libr4d/CMakeLists.txt` and
`libr4d/r4d_rows.cpp` keep the same three opt-in rows.

- **Mixing.** Upstream removed the LDS kernel and its launch gate after
  reporting faster ordinary splits on gfx1201 at 4096 and 8192 rows.
  The Windows `pearce_mhc_mix_bf16` row stays eligible from 64 rows.
  Its `libr4d/mix_lds.inc` hook always declines before launch, so the shared
  code runs the stock split and finish with sufficient scratch, or the
  stock fused kernel otherwise. The upstream timings are not Windows results.
- **Rotary.** The diff leaves the vector kernel and launch gate unchanged.
  `libr4d/rope_vec.inc` retains the Windows one-row-per-workgroup layout
  and 128-row threshold for FP8 and FP4. The shared launch unit still
  handles non-vector cases, argument checks and launch errors. Windows
  keeps 64-bit offsets and FP contraction off.

Use the explicit kernel hierarchy in either experimental Pearcenator profile.
The registry skips this DLL during automatic Windows discovery. The PPC identity
check accepts the extended DSpark layout in one order, including the automatic
libgeneric import after libr4d. All ranks must agree on the recording, template,
settings and loaded images. Profile selection replaces the fork's per-launch
environment lookup.

## Omitted changes

- The overlay registers no `gemm_nt_f32` row. The revised BF16 and new F32
  weight paths in `libgeneric/gen_glm.hip` and their device cases stay out.
  Earlier Windows synthetic tests at 64, 128 and 512 rows found the previous
  BF16 projection slower on gfx1201. Those results do not cover the revision.
- Embedding, post-collapse normalization, sparse indexing, other GEMMs,
  model formats, engine settings and presets are outside the two mapped
  operations. The base architecture already includes the 1214 Wave 4 changes.
- Windows keeps checked host exchange. The overlay imports no P2P, AQL
  chaining or unchecked exchange changes.

## Updating

Compare the mix dispatch and vector rotary kernel and gate at the next revision.
Check the registry threshold test in `tests/plugin_test.cpp` and the PPC identity tests.
With an RDNA4 build, run `pearce_device_test` with the paths to `libr4d.dll`
and `pearce_r4d.dll`, in that order. The optional `--timing`
mode uses device events on synthetic buffers. Run it separately from other jobs.
