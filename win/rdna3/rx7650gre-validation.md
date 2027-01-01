# RX 7650 GRE (gfx1102) validation: MiniCPM5-2B IQ8R on a 2026.12.31 source build

One Radeon RX 7650 GRE (8 GB, `gfx1102`) on Windows 11. A checkout of `v2026.12.31`
(commit `4ff1e0e5f31d`) was built with the documented RDNA 3 source commands
(`win\setup.ps1 -GpuTarget gfx1102`, `win\build.ps1 -Flavor hip -GpuTargets gfx1102`).
The build loaded and served MiniCPM5-2B IQ8R with the 6,656 MiB GPU budget from
[PR #73](https://github.com/adamczhang/Brilliance/pull/73), and matched the same
requests on the 2026.12.27 `gfx1102` build. Experimental single-card result, not a
qualification.

## Test machine

| | |
|---|---|
| GPU | AMD Radeon RX 7650 GRE, `gfx1102`, 8 GB (7.98 GiB reported by the engine, 7.94 GiB DXGI), PCI bus 11 (`0000:0b:00.0`) |
| Driver | 32.0.32029.2010 (Adrenalin 26.11.2) |
| CPU | AMD Ryzen 5 5600, 6 cores / 12 threads |
| Memory | 31.93 GiB RAM |
| OS | Windows 11 Pro 26H2, kernel 10.0.26300 |
| Power plan | 平衡 (balanced), left unchanged; driver and memory settings untouched |

## Build: v2026.12.31

```powershell
git checkout v2026.12.31
.\win\setup.ps1 -GpuTarget gfx1102
.\win\build.ps1 -Flavor hip -GpuTargets gfx1102
```

- `setup.ps1` installed the pinned ROCm 10.2.0 TheRock wheels, including
  `rocm_sdk_device_gfx1102-10.2.0` (SHA-256 `a48583e4…2f08`); clang 24.0.0git, CMake
  4.4.5, Ninja 1.13.2, FFmpeg 8.1.3.
- `build.ps1`: exit 0, 27m36s; the last logged step is the updater build check
  (`RESULT updater-build pass`). The `-Test` gate was not run. Build identity:
  `Brilliance 2026.12.31 commit 4ff1e0e5f31d-dirty dirty, upstream v2.14.0 9de96b5faed138c869a36611e8f269d229454c4c`.
- The `-dirty` is local environment adaptation only, no source change: this machine
  has MSVC 14.44.35207 (VS 2022 Build Tools 17.14) and not the tested 14.51, so
  `$MsvcToolset` in `win\setup.ps1` was set to `14.44` for this build. In the
  sandboxed shell `reg.exe` was unavailable, so the Windows SDK paths and `rc.exe`
  were passed to the build shell explicitly.
- `rad-info.exe --plugins`: `1 visible device(s) [0:gfx1102]`; `libr3d` 521 kernels /
  146 schemas, `libgeneric` 361 / 297 and `spechub` 8 / 4 report `built for gfx1102`;
  `libavx` and `libref` are host. No `libr4d` in the build home.

## Model, profile and launch

- Model: `minicpm5-2b-iq8r.rad`, 3,267,162,112 bytes (3.04 GiB), SHA-256
  `6048448b1ffbb29df9ed44d5277cc00fc71db686959cc67f678c203e4d1d80ac`
  (StillDeadcode/minicpm5-2b-iq8r, openbmb/MiniCPM5-2B; RAD2, architecture `llama`).
- Profile: [minicpm5-2b-1card-gfx1102-8g.yaml](minicpm5-2b-1card-gfx1102-8g.yaml), a copy
  of `win/profiles/minicpm5-2b-1card.yaml` with `memory.gpu-memory-mib: 6656`; every other
  setting is unchanged (32K context, 8 sequences, bf16 KV, thinking off by default).
- Launch: `.\win\serve.cmd .\win\rdna3\minicpm5-2b-1card-gfx1102-8g.yaml -Model <path>\minicpm5-2b-iq8r.rad -Bus 11 -Listen local -Port 8000`
  (`-Check` exits 0).
- Startup: ready in 7.5 s on the second start (9.1 s on the first start of the new
  binaries); loaded on card 0 in 7.6 s (9.2 s first), holding 4.54 GiB: VRAM weights
  2.55 GiB, host pool 510 MiB (token embedding), KV cache 1.81 GiB (40,400 tokens).
  Runtime: HIP 7.17.26434, backend device.

## Measurements

Method: greedy (`temperature: 0`), the profile above, one card. One warm-up request is
sent and discarded, then four requests are run in two rounds on a fresh server for each
build. Seconds are the request total; tok/s and `ttft` are the engine's own `done` line
(completion tokens per second, and first-token time).

**2026.12.31, gfx1102 source build**

| Request | prompt → gen tokens | Round 1 | Round 2 |
|---|---|---|---|
| `What is the capital of France? Answer in one short sentence.` (max 32) | 26 → 8 | 0.03 s, ttft 0.01 s, 444.0 tok/s | 0.04 s, ttft 0.03 s, 444.1 tok/s |
| `用一句话解释什么是量子纠缠。` (max 64) | 20 → 24 | 0.28 s, ttft 0.03 s, 91.4 tok/s | 0.27 s, ttft 0.03 s, 94.2 tok/s |
| `9.11 和 9.9 哪个大？只回答数字和理由。` with `chat_template_kwargs.enable_thinking: true` (max 128) | 29 → 128 (all reasoning) | 0.55 s, ttft 0.03 s, 244.5 tok/s | 0.54 s, ttft 0.03 s, 247.7 tok/s |
| `请用大约300字介绍太阳系的主要成员和特点。` (max 512) | 26 → 205 | 2.44 s, ttft 0.01 s, 84.0 tok/s | 2.44 s, ttft 0.01 s, 84.0 tok/s |

**Comparison with 2026.12.27, same machine, profile, model, prompts and sequence**

| Request | 2026.12.27 Round 1 | Round 2 | 2026.12.31 Round 1 | Round 2 |
|---|---|---|---|---|
| 26 → 8 | 0.03 s, 443.1 tok/s | 0.04 s, 457.4 tok/s | 0.03 s, 444.0 tok/s | 0.04 s, 444.1 tok/s |
| 20 → 24 | 0.28 s, 91.4 tok/s | 0.27 s, 93.6 tok/s | 0.28 s, 91.4 tok/s | 0.27 s, 94.2 tok/s |
| 29 → 128 thinking | 0.54 s, 245.8 tok/s | 0.54 s, 248.2 tok/s | 0.55 s, 244.5 tok/s | 0.54 s, 247.7 tok/s |
| 26 → 205 | 2.44 s, 84.0 tok/s | 2.44 s, 84.0 tok/s | 2.44 s, 84.0 tok/s | 2.44 s, 84.0 tok/s |

- No measurable difference between the two builds: every cell is within 2% and the
  long-output rate is 84.0 tok/s in both. Both held 4.54 GiB; ready in 9.3 s on
  2026.12.27 and 7.5–9.1 s on 2026.12.31.
- Short requests are dominated by prefill and drafting; 84 tok/s is the steady decode
  rate on the 26 → 205 request. The replies read the same on both builds for these
  prompts (greedy; not compared token for token).
- For reference, the packaged 2026.12.31 Full client on the CPU (`-Cpu`, no GPU kernels)
  gave 6.4 tok/s on the same requests: 1.69 s / 3.50 s / 20.58 s for the first three.

## Not tested

- Other models, and Qwen4-35B-A3B on this card: the Qwen4-35B presets budget 14–15 GiB
  of GPU memory and target 16 GB+ cards, and the local Qwen4 files are GGUF, which
  2026.12.31 no longer serves (GGUF Coder was removed).
- The default `minicpm5-2b-1card` preset was not run on this card; both builds used the
  6,656 MiB budget above. `gfx11-generic`, RX 7600 / 7600 XT, multi-card and packaged
  operation remain untested.
- Long context, concurrent requests, soak and the `-Test` gate were not run.
