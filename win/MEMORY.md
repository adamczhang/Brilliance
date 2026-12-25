# Memory on Windows

How Brilliance uses a card's memory, pinned (page-locked) host memory, ordinary RAM and the drive on
Windows, what limits each one, and how to size a machine for the shipped profiles. The figures were
measured on the test machine: four Radeon AI PRO R9700s, about 125.5 GiB of RAM, Adrenalin 26.11.2,
Windows 11.

## 1. In short

The checkpoint reader allows up to 256 MiB per ONNX initializer and 512 MiB across
all ONNX sidecars in a checkpoint, measured after decoding. It skips a file over
either limit and logs a warning. A plugin that needs those tensors cannot use it.
These limits do not apply to the main safetensors weights.

Media requests share two allowances per process. The decoder reserves up to 4 GiB in
total, based on estimated working sizes. Prepared chat media, filter images and
transcription samples share another 8 GiB. These are accounting limits, not a cap on
total process memory. When busy, a decode can wait up to 60 seconds before HTTP 429.
Reduce the input if one decode exceeds its entire allowance.

One input video can use up to 216,000 frames, 274,877,906,944 decoded pixels,
3,456,000 packets across the counting and decoding passes, and 2 GiB of sampled RGB
frames. The first limit reached applies. Trim or downsample a clip that exceeds one.

| Limit | On the test machine | Where it comes from |
|---|---|---|
| Windows' shared-memory budget | 99.67 GiB a card, a process | Windows (WDDM), from installed RAM |
| What one process may pin | 97.67 / 47.83 / 22.92 GiB with 1 / 2 / 4 cards visible | the budget / visible cards, less 2 GiB |
| What one process a card may pin | 97.67 GiB a rank; the job at most its pin limit | one card's budget less 2 GiB; `ppc-pin-limit-gib` only lowers it |
| RAM left available | at least 6 GiB | the engine's own floor |

- **A process is charged once for every visible card, for every GiB it pins.** That is why a
  four-card process gets only 22.92 GiB: four times that is already the 99.67 GiB budget.
- **Separate processes each get their own budget.** Four one-card processes pinned 24 GiB each
  (96 GiB in all); only free RAM stopped them. One process a card (section 4) serves a model that way.
- **Start independent servers one at a time.** During a GPU model load Brilliance reserves
  startup across Windows sessions. If another server is loading, retry after it finishes.
  The new plan then sees the first server's RAM use. Both can serve together if they fit.
  Leave room for later cache growth. Older binaries and other applications do not participate.
- **Crossing the limit is not refused by Windows.** The pin succeeds and the next GPU operation
  fails (`hipError 719: unspecified launch failure`) or hangs. Brilliance refuses a pin past the
  limit, with a 2 GiB margin, for that reason. After a 719, stop using the cards, save your work and
  reboot.
- **`BRILLIANCE_PIN_LIMIT_GIB` can only lower the limit.** A larger value is clamped with a warning.
- **A limit of 0 means nothing can be pinned.** With many cards visible on a machine with little RAM, the
  budget over the cards can leave nothing above the margin. The server then says so at start and refuses
  a pinned pool, by name, before it loads the weights: use `host-pool-mib: 0` or hide the cards it
  doesn't use.
- **The 6 GiB is Windows' "Available" RAM** after everything is loaded (Windows, your apps, the
  server). Pinned memory never counts as available. The engine refuses a plan whose projected peak
  would leave less, before it pins anything (`--host-headroom-mib` can only raise the floor).
- **The startup report has the real numbers** for your machine: "this process may pin ...", each
  card's VRAM budget, and a line a rank giving where its experts are (VRAM, pinned pool, RAM store,
  drive).

## 2. Where a model's weights can live

The planner puts each weight in the fastest tier that has room, in this order:

1. **The card's VRAM** (31.86 GiB on an R9700, less the driver's share, the KV cache and working
   buffers). Read at full speed.
2. **The pinned host pool** (`host-pool-mib`). Page-locked RAM the card reads in place over PCIe.
   Limited by the pin limit above.
3. **The RAM store** (`expert-ram-mib`, ordinary pageable RAM). Each use is copied through small
   pinned windows before the card reads it. On ERNIE-5.5 at four cards this staging took about
   65-70 ms of a 107 ms decode step.
4. **The drive**: read from the model file on demand. The slowest; the startup report warns about
   it.

Windows can attribute the same GPU allocation to several processes. The log lists the
individual charges for diagnosis. When Windows supplies a valid dedicated-memory total for
the same adapter and sample, Brilliance bounds the charge for other processes by that total
less the engine's own use, with 64 MiB for sampling differences. Missing or inconsistent
readings retain the conservative per-process check. Driver and display reserves still apply.

When other programs leave too little VRAM on a single card, eligible Qwen4 and Inkling models
can use the file tier for experts that overflow the pinned pool. Brilliance tries to keep all
of that overflow in ordinary RAM if at least 6 GiB will stay free. If memory runs short before
the store is filled, Brilliance uses the drive instead. Experts evicted from the pinned pool
can still cause disk reads. An explicit `expert-ram-mib` takes precedence, including zero to
skip the store.

What sets the speed of a big mixture-of-experts model is how many of the experts each step uses sit
in tiers 1 and 2. Two levers matter most:

- **More pinned room** (sections 3 and 4).
- **Which experts sit where.** A hot-first expert profile (`expert-profile:`) puts the most-used
  experts on the cards. On ERNIE-5.5 at four cards it doubled decode (9.46 to 18.60 tok/s) with
  bit-identical output and the same memory.

### How the pinned pool is read

- **Decode and short prompts** read the pooled experts in place: a step touches a few experts.
- **Long prompts** touch nearly every expert at each step. The prefill stager (`prefill-stage: on`,
  in the shipped `deepseek41-2card`, `ernie55-4card` and `ernie55-4card-ppc`) copies each layer's
  pooled experts to the card ahead of the layer instead. Output is bit-identical either way.
- **Windows reads coherent pinned memory in place more slowly than Linux.** Since 0.4.0
  `host-pool-noncoherent` (on by default) allocates the expert pools of a static profile
  (`deterministic: true`) as non-coherent memory, which the card reads faster. That applies when
  the profile's plan puts nothing on the drive or in the RAM store, because then nothing writes those
  pools after the load. Every buffer the card writes stays coherent, and so do dynamic profiles
  (Flash-Next), whose pools are rewritten while serving. The startup log's `host pool:` line says
  how each rank's pool was allocated. `host-pool-noncoherent: off` keeps the whole pool coherent.
  The remaining gap is a known issue in `SUPPORT.md`.

## 3. The budget Windows gives pinned memory

- **The budget.** Each card has a "shared GPU memory" budget that Windows sets from installed RAM;
  Task Manager shows it per GPU. Brilliance reads it per card and, if no adapter answers, uses
  WDDM's rule: `min(0.8 x RAM, max(RAM - 16 GiB, RAM / 2))`. That is 99.67 GiB a card on the test
  machine, and was 153 GiB on a 192 GB machine.
- **What Windows states is a little under that rule.** On two machines the budget the cards reported
  was about 0.75 GiB below it: 99.67 against 100.42 GiB on the test machine, and 15.20 against 15.95 GiB
  on a PC with 31.9 GiB of usable RAM (issue #23). A load also keeps 1 GiB of the process's limit for
  its staging windows. So on a 32 GB PC (31.1-31.9 GiB usable) one process with one card can plan
  about 11.8-12.2 GiB of pinned pools, prefix cache and checkpoints; the `-16g` profiles stay at least
  0.75 GiB under the low end.
- **Every visible card is charged the whole pin**, whichever card was current when it was made, so a
  process with N cards visible reaches the budget at budget / N.
- **A process should see only the cards it serves.** Brilliance hides the integrated GPU and the
  cards you did not choose from HIP (`serve.ps1 -Bus` sets `HIP_VISIBLE_DEVICES`); showing the
  integrated GPU once cut a two-card process from 50 GiB to 32.
- **Measured** (pinning in steps, with a GPU copy after each):

  | Configuration | Pinned cleanly | Then |
  |---|---|---|
  | 1 process, 4 cards | to 22.92 GiB (the limit) | the edge predicted at 24.9 GiB |
  | 1 process, 2 cards | to 49.75 GiB, past the 47.83 limit | the pin to 50.00 succeeded and the next copy failed with 719 |
  | 1 process, 1 card | to 97.67 GiB | the limit |
  | 2 processes, 1 card each | 48 + 48 GiB | stopped by free RAM |
  | 4 processes, 1 card each | 4 x 24 GiB | stopped by free RAM |

- **The HIP runtime does not change it:** two runtime versions (10.0.3684.0 and 10.0.3686.0)
  behaved the same.
- **Older drivers:** the PRO driver and Adrenalin 26.5.1-26.9.1 moved an idle card's VRAM into
  system RAM about 10 s after its last work (ROCm/TheRock#7221). Adrenalin 26.9.2 and later fixed
  that, which is why Brilliance asks for a current Adrenalin. It is unrelated to the pin limit.

### Reading a host memory refusal

The planner, process-per-card advisor, Fleet and the live pin check use one Windows budget.
Zero means no room. A missing reading is not proof of room. A live pin without a shared-memory
budget logs a warning and still checks Available and any applicable limits. The plan counts the
pinned staging a step needs (and a media model's host copies) before the pools and checkpoints,
once for the largest card in the process rather than once per card.

- `proc-cap` or `pin-override`: lower `host-pool-mib` or hide unused cards. An override can only
  reduce the process cap. `job-limit` means the ranks together exceed their pin allowance.
- `host-floor` or `physical-now`: free RAM or shrink the load. The former protects the planning
  floor (at least 6 GiB; Fleet keeps 8 GiB); the latter checks physical RAM again at pin time.
- `commit`: check system commit headroom. `job-object`: check the memory limit of the program
  that started the server. An unavailable private-commit reading is not an out-of-memory result.
- `unknown-ram` or `unknown-budget`: Windows did not supply enough information to confirm a fit.
  Check memory reporting. For `no-devices`, check the selected buses and which GPUs are visible.
- A refusal also lists the other programs holding VRAM on each serving card. They are context,
  not the reason: the check counts host memory. Closing them, or setting them to Power saving in
  Windows' graphics settings, gives the cards back VRAM, so fewer experts need host memory.

### Windows commit and the page file

Check **Task Manager → Performance → Memory → Committed** before loading a
large model. The second figure minus the first is the remaining system commit.
The page file raises the limit even if Windows has written nothing to it.
Error 1455 means Windows could not commit memory. A failed pinned staging
allocation can also mean that too little physical RAM was available.

With one process per card, compare the log's `planned Windows commit` across
all ranks with the available commit. Ordinary HIP device pools can count
alongside pinned RAM. For example, a four-card Flash load used 123.40 GiB
pinned and 29.95 GiB per card. The observed increase was about 243 GB.
Do not add the device pools again if the plan already includes them.
Leave room for transient allocations and other programs. A plan cannot
reserve that room.

Close other applications or reduce context and concurrency. If commit
is the constraint, check that the page file can grow and its drive has
free space. Increasing it cannot raise a pin limit or replace RAM.

## 4. One process a card

One process per card (PPC) can raise the Windows pin budget. Both process layouts
can stream experts. The model's pools control placement. `server.process-per-card: auto`
chooses a layout using the pin budget and leaves pool sizes unchanged.

For `placement: expert_tiered`, set `host-pool-mib` under the model to the total
pinned pool across all ranks. Choose how to handle routed experts outside VRAM and that pool.

| Overflow policy | Model settings | What to check |
|---|---|---|
| Require pinned memory | `weights-disk-tier: false`, `expert-ram-mib: 0` | A shortfall stops the load. |
| Stage from ordinary RAM | `weights-disk-tier: true`, positive `expert-ram-mib` | Size the store for the overflow. Any remainder can still come from the drive. |
| Read from the model file | `weights-disk-tier: true`, `expert-ram-mib: 0` | The drive serves overflow directly. |

Run `serve.ps1 <profile> -Advise` after any change. It compares plans that fit,
preferring fewer file-backed expert bytes, then fewer total unpinned expert bytes.
It loads no weights and measures no speed. After startup, check the actual bytes in
each rank's `routed experts` line. A configured limit can exceed actual use.
`expert-pin-top` protects hot experts in VRAM. `deterministic: true` fixes expert
placement. Lookup tables and vision towers have separate budgets.

The four-card DeepSeek 1214 V2 and pruned NemoChonk Flash profiles use PPC
with dynamic placement and 32 GiB and 52 GiB pinned pools respectively.
Neither streams routed experts from ordinary RAM or disk. DeepSeek's lookup table
still reads from disk. The two-card DeepSeek 1214 profile also uses PPC, with a
40 GiB pinned pool, up to 24 GiB of ordinary RAM and file fallback.


Because the budget is per process, one process for each card gives each card the whole budget.
Brilliance serves a model that way when one process may not pin what the model asks for. `SUPPORT.md`'s
"One process a card" section has how it chooses, what it refuses and how it stops.

- **Choosing it:** `server.process-per-card: auto` is the default. `true` or `false` in a profile decides it,
  and `serve.ps1 <profile> -Ppc`, `BRILLIANCE_PPC=1` or `BRILLIANCE_PPC=0` decides it for one start.
- **Each rank's limit** is its one card's budget less 2 GiB (97.67 GiB on the test machine).
- **The job's limit:** `server.ppc-pin-limit-gib` or `BRILLIANCE_PPC_PIN_LIMIT_GIB`, the lower
  wins. It only lowers the default: the ranks' limits added up, and Available less the floor and
  the processes' own allowances. It is checked before any pool is pinned, and again at every pin.
- **One verdict for every rank:** the job is refused when a rank passes its own limit, the job
  passes its limit, or the job's combined peak (every rank's pools and other pins, the RAM store,
  loading, and 8 GiB for the leader and 2 GiB a follower) passes Available less 6 GiB. What the
  processes have taken of those allowances by then is not counted again, for the first model a
  server loads; a later one can be refused a little sooner. A refusal
  names the largest equal `host-pool-mib` that fits.
- **Which to use:** `serve.ps1 <profile> -Advise` plans both ways on your cards, loads no weight,
  and recommends one process, one a card, or one a card after named changes.
  `serve.ps1 <profile> -Check` prints the machine's limits without starting anything.

### Measured (the test machine, all four cards at -20% board power, -50 mV, VRAM at 2518 MHz)

ERNIE-5.5-Flash-Preview at four cards, 16K x 1; decode over 8 greedy prompts, raw prefill at 2K
and 8K; each layout measured twice after one boot:

| Layout | Profile | Decode tok/s | Prefill 2K / 8K tok/s |
|---|---|---|---|
| one process, stager off | `ernie55-4card` (18 GiB pool, 48 GiB RAM store, drive tier) | 18.57-18.66 | 463-465 / 467-469 |
| one process, stager on | `ernie55-4card` | 18.45-18.53 | 753 / 761 |
| one a card, every expert pinned, stager off | (`ernie55-4card-ppc` before the stager) | 27.52 | 347 / 353 |
| one a card, every expert pinned, stager on | `ernie55-4card-ppc` | 26.81 | 1,048-1,054 / 1,021-1,032 |

- Greedy text and log-probabilities were bit-equal between one process and one a card.
- The one-a-card job pins 65.54 GiB; its peak is 79.54 GiB; the lowest Available seen while it
  served was 36.2 GiB.

Historical DeepSeek 1017 measurements on two cards with ROCm 10.2. The former
64 GiB pinned layout below predates the 1214 profiles in section 4.

| Layout | Profile | Decode tok/s | Prefill 2K / 3.5K tok/s |
|---|---|---|---|
| one process (20 GiB pool a card, about 9 GiB a card in RAM) | `deepseek41-2card-oneproc` | 23.8 | 148 / 143 |
| one a card, every off-card expert pinned, stager off | - | 29.4 | 141 / 139 |
| the same, stager on | `deepseek41-2card` | 27.3 | 1,512 / 1,327 |
| one a card, stager off, every pin non-coherent (diagnostic) | - | 35.7 | 413 / 406 |

The last row used `BRILLIANCE_PINNED_COHERENT=0`, which makes every pin non-coherent, the buffers
the cards write included. It is a diagnostic, not a setting to serve with; `host-pool-noncoherent`
(section 2) is the safe form of it. Linux on the same machine measured 38.7 tok/s decode and
420 tok/s prefill at 2K for the stager-off layout.

## 5. Sizing: RAM and cards

What one process may pin (the budget / cards, less 2 GiB), with the budget from WDDM's rule. Across
several one-card processes the total is set by RAM instead: about RAM, less about 14 GiB for Windows,
less the 6 GiB floor. Your startup report has the real numbers.

| RAM | Budget a card | One process at 1 / 2 / 4 cards | One process a card, in all |
|---|---|---|---|
| 32 GB | about 15 GiB | 13 / 5.5 / 1.7 GiB | about 12 GiB |
| 64 GB | about 48 GiB | 46 / 22 / 10 GiB | about 44 GiB |
| 96 GB | about 77 GiB | 75 / 36 / 17 GiB | about 76 GiB |
| 128 GB | about 100 GiB | 98 / 48 / 23 GiB | about 106 GiB |
| 256 GB | about 205 GiB | 203 / 100 / 49 GiB | about 236 GiB |

- **32 GB:** serve models that fit on the cards (one-card profiles, small mixture-of-experts models
  in VRAM). Host pools and RAM stores barely fit; avoid the big Flash models.
- **64 GB:** two-card models that fit in VRAM run well; a modest pinned pool (up to about 20 GiB at
  two cards) is possible. The big Flash models will read much from the drive.
- **96 GB:** four-card models get about 17 GiB pinned in one process; use hot-first expert profiles
  so the pinned room holds the busiest experts.
- **128 GB (the test machine):** every shipped profile runs. The four-card big models are limited by
  the 22.9 GiB one-process limit, not by RAM; one process a card raises it to about 106 GiB in
  all (`ernie55-4card-ppc` pins about 65.5 GiB).
- **256 GB:** one process at two cards can pin about 100 GiB; one process a card lets the big Flash
  models keep nearly every expert pinned.
- **Cards:** with one card the whole budget is one process's and the card's VRAM is the limit; with
  two, half the budget a process (prefer the pair on the widest PCIe links); with four, a quarter,
  where hot-first profiles and one process a card are what make the big models fast.
- **Close games and other GPU applications** before loading a big model: they hold VRAM, and a game
  on one card once stalled a server's card listing.

## 6. Settings

`REFERENCE.md` has each one with its default: `host-pool-mib`, `expert-ram-mib`,
`host-headroom-mib`, `host-pool-noncoherent`, `prefill-stage`, `expert-profile`,
`process-per-card`, `ppc-pin-limit-gib`, `BRILLIANCE_PIN_LIMIT_GIB` and
`BRILLIANCE_PPC_PIN_LIMIT_GIB`.
