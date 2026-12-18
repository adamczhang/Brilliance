# RadianceDeepSeek41 prefill plugin

[Source at 6092f33890bda9444189b36181fa9a0fa3abd60b](https://github.com/Pearcenator/RadianceDeepSeek41/tree/6092f33890bda9444189b36181fa9a0fa3abd60b)
by Pearcenator, based on Radiance 2.10.1, Apache-2.0. The reference is the
prefill small kernels section in `DEEPSEEK41_RDNA4.md`.

| Source | Windows port |
|---|---|
| `libr4d/r4d_ds41_elem.hip` | `libr4d/mix_lds.inc` and `libr4d/rope_vec.inc` |
| Host selection and Windows SDK | `libr4d/r4d_rows.cpp` and `libr4d/CMakeLists.txt` |

The Windows DLL compiles the existing DS41 launch unit with private
`BRL_PEARCE_PREFILL` hooks. This keeps argument checks, non-vector cases,
scratch sizing and arithmetic in sync with the stock libraries. Only this
target includes the two additional kernels. The port widens Linux long
offsets to 64 bits on Windows and keeps FP contraction off. Each launch
returns the first submitted kernel's error without retrying it on another path.

Use the explicit kernel hierarchy in either experimental Pearcenator profile.
The registry skips this DLL during automatic Windows discovery. The PPC identity
check accepts the extended DSpark layout in one order, including the automatic
libgeneric import after libr4d. All ranks must agree on the recording, template,
settings and loaded images. Switching profiles replaces the fork's per-launch
environment lookup. Mixing starts at 64 rows and rotary at 128. The Windows rotary kernel
assigns one row per workgroup to keep more workgroups active at those heights.
The fork’s BF16-weight projection was slower on gfx1201 in synthetic tests at
64, 128 and 512 rows, so the engine keeps the existing libgeneric projection.

This is a selective port. The base architecture already has the 1214 Wave 4
changes. Linux AQL chaining, peer exchange changes, experimental model formats
and the fork's server defaults are outside this plugin.

## Updating

Compare the two kernel bodies and launch gates at the next upstream revision.
Check the registry threshold test in `tests/plugin_test.cpp` and the PPC identity tests.
With an RDNA4 build, run `pearce_device_test` with the paths to `libr4d.dll`
and `pearce_r4d.dll`, in that order. The optional `--timing`
mode uses device events on synthetic buffers. Run it separately from other jobs.
