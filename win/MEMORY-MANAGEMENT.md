# Memory management on Windows

How Brilliance uses GPU memory, pinned (page-locked) host memory, ordinary RAM and the drive on
Windows, what limits each one, what was measured, and how to size a machine. Written 2026-11-30 from
measurements on the test machine and the first Brilliance's records. Read the quick reference
first; the rest explains it.

This is the working copy, with the evidence paths and the agents' rules. The package ships a
trimmed public version, `win/SUPPORT.md` (`docs/SUPPORT.md` in the package); a change to a limit, a figure
or a setting here goes there too.

## 1. Quick reference (agents start here)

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

| Limit | Value on the test machine (4 x R9700, about 125.5 GiB RAM, Adrenalin 26.11.2) | Where it comes from |
|---|---|---|
| Windows shared-memory budget | 99.67 GiB per card, per process | Windows (WDDM), from installed RAM |
| Pin cap, one process | 97.67 / 47.83 / 22.92 GiB at 1 / 2 / 4 visible cards | budget / visible cards - 2 GiB |
| Host-RAM floor | 6 GiB Available | Brilliance's rule since 2026-11-30 |
| Pin cap, process per card | 97.67 GiB a rank; the job at most its pin limit (default: the caps added up, and Available - floor - allowances) | one card's budget - 2 GiB; `ppc-pin-limit-gib` / `BRILLIANCE_PPC_PIN_LIMIT_GIB` only lower it (section 4) |

- **One process is charged once per visible card for every GiB it pins.** That is the whole reason a
  four-card process gets only 22.92 GiB: 4 x 24.9 GiB already uses a 99.67 GiB budget.
- **Separate processes each get their own budget.** Four one-card processes pinned 24 GiB each (96 GiB
  in all) and two pinned 48 each; only free RAM stopped them. PPC-1 (section 4) serves a model that
  way, and `process-per-card: auto`, the default, picks it when one process may not pin what the model asks
  for; `serve.ps1 <profile> -Advise` shows both plans.
- **Crossing the cap is not refused.** The pin succeeds and the next GPU operation fails
  (`hipError 719: unspecified launch failure`) or hangs. Brilliance's 2 GiB margin is what keeps it
  below that point. After a 719, touch nothing GPU-side and reboot.
- **`BRILLIANCE_PIN_LIMIT_GIB` only lowers the cap.** A larger value is clamped with a warning.
- **One Windows host budget** (`win/os/host_budget.h` and `.cpp`) serves planning, process per
  card, Fleet and live HIP pins. `win/os/host_budget_win32.cpp` reads the machine; the decisions
  use snapshots, the policy in `core/device/host_policy.h` and the cap in `core/device/pin_cap.h`.
  `Known(0)` means no room. `Unknown` means the reading failed, not `Unbounded` (no such limit).
  The C pin-limit query still returns -1 when it has no numeric limit. Never try to raise a cap.
- **Independent GPU starts share one Windows startup reservation.** The first process creates
  `Global\Brilliance.HostLoad.v1` before planning and holds it through allocation. Another
  process gets a retry message instead of planning against the same Available RAM. Fleet loads
  in one process share the handle and use Fleet's own accounting. PPC ranks agree on the
  leader's claim and each holds a reference until its own load ends. Windows closes references
  on process exit. Host runs, graph inspection and plan-only estimates make no claim. This
  protects startup only. Allow for later growth and programs that do not use this reservation.
- **The floor is Windows' Available RAM** after Windows, apps and the server. Pins are not available.
  Engine admission, automatic n-gram placement and warming keep at least 6 GiB free;
  `--host-headroom-mib` can only raise the floor.
- **Fleet keeps a separate 8 GiB floor** for loads and parking. Its soft budget is `memory.host-mib`
  or 75% of host RAM, capped by the process pin limit. A forced load may bypass the soft budget,
  not the pin limit or the floor. Each wait checks Available again, accounts for outstanding
  reservations and counts the load's staging space once.

## 2. Where a model's weights can live

Brilliance's planner places each weight in the fastest tier that has room, in this order:

1. **VRAM** on the card (31.86 GiB per R9700, less the driver's share, the KV cache and working
   buffers). Read at full speed.
2. **The pinned host pool** (`host-pool-mib`, `--host-pool-mib`). Page-locked RAM the card reads over
   PCIe in place. Limited by the pin cap.
3. **The RAM store** (ordinary pageable RAM). Each use is copied through small pinned windows before
   the card can read it: the host drains a stream, copies the routed experts, then the kernel runs.
   On ERNIE at four cards this staging was about 65-70 ms of a 107 ms decode step.
4. **The drive**: read from the model file on demand. Slowest; the startup report warns about it.

What decides speed for a big mixture-of-experts model is how many of the experts it uses each step
sit in tiers 1-2. Two levers matter most:

- **More pinned room** (this document's subject).
- **Which experts sit where.** A hot-first expert profile (`expert-profile:`) puts the most-used
  experts on the cards. On ERNIE at four cards it doubled decode (9.46 to 18.60 tok/s) with
  bit-identical output, at the same memory.

### Learning a starting placement

Expert history is an **opt-in preview**. The default, `expert-history: off`,
leaves saved counts untouched and keeps live promotion available. With
`expert-history: on`, eligible dynamic MoE loads can use a local record
of which experts the model selected during previous decode steps. This
helps most when sessions start with similar work and only some experts fit on the
cards. A change of workload can make the previous ranking less useful. Use
`expert-history: off` when comparing runs that must start from the same placement.

The ranking applies to the planner after the plugin declares the experts on each
rank. It leaves the router, expert split, card budgets and pinned memory limits
alone. Live promotion still reacts to the current session. Prefill can influence
live promotion even though only decode counts feed the next session.

## 3. Pinned memory on Windows

With `vision-tower-placement: ram`, the tower stays in pinned system memory.
For image matrix multiplies with at least 256 rows, the GPU can copy a whole
weight matrix into existing scratch space for reuse across row tiles. This
requires a compatible alignment, enough free space and a kernel that needs no
scratch of its own. Otherwise the GPU reads the pinned weights directly. The
temporary copy changes neither the pin budget nor expert residency.

On one Windows GPU, Qwen4 can use `vision-tower-placement: disk` to pin its tower only
during image encoding. Keep enough room for that temporary pin if you use images.
`adaptive-vram-mib` separately makes part of a tiered expert slab reclaimable when
other desktop applications need VRAM. Neither option raises a memory limit. See
[Sharing a Windows desktop with Qwen4](../docs/GUIDE-BRILLIANCE.md#sharing-a-windows-desktop-with-qwen4).

### 3.1 The budget

Each GPU has a "shared GPU memory" budget that Windows sets from installed RAM (Task Manager shows it
per GPU). Brilliance reads it per card (`DXGI QueryVideoMemoryInfo`, non-local segment) and, if no
adapter answers, uses WDDM's rule: `min(0.8 x RAM, max(RAM - 16 GiB, RAM / 2))`. On the test machine that is
99.67 GiB per card. On a 192 GB machine it was 153 GiB.

The figure DXGI states sits about 0.75 GiB under that rule: 99.67 against 100.42 GiB on the test
machine (125.52 GiB usable), and 15.20 against 15.95 GiB on issue #23's PC (31.9 GiB usable, an
RX 9070 XT). HIP uses the smallest budget returned for the visible cards matched by adapter LUID.
Divide by the number **visible**, not just those selected, subtract the 2 GiB margin and apply any
lower override. `hb::planning_cap` keeps another 1 GiB for the load's staging windows, leaving about
11.8-12.2 GiB at one card on a 32 GB PC (31.1-31.9 GiB usable). Everything a profile pins counts
against it: the host pool plus the token embedding placed in it, the encoder towers under
`vision-tower-placement: ram` (pinned once a process for every rank and model whose towers hold the
same bytes, outside the pool; in process per card, once a rank), the prefix cache's host tier, the
checkpoint slots and the host activation arenas. A `-16g` profile stays at least 0.75 GiB under the
low end (measured in December 2026).

With one process per card the ranks compare their combined host pools, expert stores,
one copy of a shared RAM table, the larger of
loader staging or pending pins per rank, and the device pools charged by `hipMalloc`
against a single reading of available Windows system commit. HIP virtual memory
pools do not incur that device charge. This snapshot cannot reserve commit or
predict another process's allocations. Under a Windows job-object limit, the start
must also fit alongside the process's private commit, including the charge for planned `hipMalloc`
pools. An unavailable private-commit reading refuses that check; no active limit needs no reading.

The [Windows commit example](SUPPORT.md#windows-commit-and-the-page-file) comes from
a four-card Flash IQ3R-S start with one 512K slot. The reported increase of
about 243 GB agrees with 123.40 GiB pinned plus four times 29.95 GiB. Use
the plan's own total when available. A zero page file usage counter says
nothing about the remaining commit limit. Keep the main log and every rank's
first error before retrying.

At pin time the cap is cached but Available is read again. The live check keeps 1 GiB of physical
RAM in reserve, distinct from the load floor and staging space. Unreadable Available refuses the
pin. Only the live path may proceed without either DXGI or a WDDM estimate: it logs a warning
and still enforces any lower override, physical check and PPC ledger. See [the refusal codes](SUPPORT.md#3-the-budget-windows-gives-pinned-memory).

### 3.2 How a pin is charged (measured 2026-11-30)

A pinned-memory probe on the test machine pinned memory in steps with a GPU copy after every step:

| Configuration | Pinned cleanly | What happened next |
|---|---|---|
| 1 process, 4 cards | to 22.92 GiB (the cap) | edge predicted at 24.9 GiB |
| 1 process, 2 cards | to 49.75 GiB (past the 47.83 cap) | the pin to 50.00 succeeded, the next copy failed with 719 |
| 1 process, 1 card | to 97.67 GiB | the cap |
| 2 processes, 1 card each | 48 + 48 GiB | stopped by free RAM |
| 4 processes, 1 card each | 4 x 24 GiB | stopped by free RAM |

- The budget stays 99.67 GiB per card whatever the process sees; every visible card is charged the
  whole pin, so a process with N cards reaches the budget at budget / N.
- A pin made with only one card current (no portable flag) is still charged to every visible card.
- Hiding cards matters: a process should see only the cards it serves. Brilliance hides the
  integrated GPU and unselected cards from HIP (`HIP_VISIBLE_DEVICES`); showing the iGPU once cut a
  two-card process from 50 GiB to 32.
- The HIP runtime does not change this: Brilliance's bundled runtime (10.0.3684.0) and ROCm 10.2's
  (10.0.3686.0) behaved the same.

### 3.3 History, so nobody re-derives it

- **The PRO driver (and Adrenalin 26.5.1-26.9.1)** moved an idle card's VRAM into system RAM about
  10 s after its last work (ROCm/TheRock#7221). Adrenalin 26.9.2 and later fixed that; it is why
  Brilliance asks for Adrenalin, and it is unrelated to the pin limit.
- **The per-process rule** was found on Adrenalin 26.10.1 on a second four-R9700 machine (Roberto
  Franchetti, first Brilliance 0.1.7): one process read 120 GiB on one card, 72 on two and 36 on four
  of a 153 GiB budget. It was confirmed on the test machine on Adrenalin 26.11.2 (above).
- **2026-11-19, test F3:** a two-card process asked to pin about 63 GiB under a raised
  `BRILLIANCE_PIN_LIMIT_GIB`; rank 0 pinned about 31 GiB and rank 1's pin, past the budget, never
  returned. That is why the cap is enforced and never raised.
- **A patched HIP runtime** (ROCm PR #14578) crashed the test machine on 2026-11-07; runtime patches are not a
  route.

## 4. Process per card (PPC)

For the user-facing explanation, see [how experts move](SUPPORT.md#how-experts-move-during-a-session)
and [PPC and overflow policies](SUPPORT.md#4-one-process-a-card).
Keep the following decisions independent when diagnosing a profile.

- `server.process-per-card` controls process count. Auto checks pin capacity.
  `-Advise` compares two plans with the configured pools. Neither operation
  benchmarks pinning versus streaming or resizes the pools.
- With `expert_tiered`, `host-pool-mib` and `expert-ram-mib` are totals
  divided among ranks. A positive ordinary RAM store requires
  `weights-disk-tier: true`. Explicit `false` and a zero store require all
  routed weights to fit in VRAM or the pinned pool.
- `expert-profile` takes priority over learned history. `expert-pin-top` protects hot
  residents with slots. Both process layouts allow live promotion by default.
  `deterministic: true` fixes residency and prevents loans. `prefill-stage: on`
  can still stage temporary copies.
- Compare startup `routed experts` with final `demand reads` on every rank.
  A dynamic plan can evict cold pool entries back to the file tier even
  when a rank initially reports `drive 0 B`. Compare the same workload and
  cache conditions. Record time to first token, decode and total request time.
  Neither the number of promotions nor a plan alone predicts the winner.

Keep single-process GLM 5.3 fixed to avoid file evictions. The base PPC
and PPC MTP profiles also stay fixed for latency and total time respectively.
The separate PPC decode profile remains dynamic. For the profile matrix and
comparisons, see [shipped examples](SUPPORT.md#examples-from-shipped-profiles).

Because the budget is per process, giving each card its own process gives each card the whole
budget. The first Brilliance shipped this as process-per-card serving (`--process-per-card`, chosen
by itself when a command line needed more pinned memory than one process allows, and the default at
four cards). Measured there: DeepSeek-V4.1 kept every routed expert pinned (about 64.5 GiB) and
decoded about 4% faster than one process at the same pool.

Brilliance 2 deferred it at first and then ported a scoped version, **PPC-1** (2026-11-30). It exists only to
give Windows more pinned memory, so what serves in one process is meant to serve under it with the same
features; section 4.3 lists what does not yet. Since 2026-12-23 the server chooses it itself (section 4.2). The
user-facing description is `win/SUPPORT.md`, "One process a card".

### 4.1 How it works

- **A supervisor and one rank process a card.** `radiance --config FILE` with PPC on is the
  supervisor: it never loads HIP. It names the usable cards through a probe child, maps them through
  `HIP_VISIBLE_DEVICES` (what `serve.ps1 -Bus` sets), and starts one child a card (`--ppc-rank r`),
  each seeing only its own card (`BRILLIANCE_VMM=0` unless set). Rank 0 serves HTTP and writes the
  server log; rank r writes `<log without .log>.rank<r>.log` (`BRILLIANCE_PPC_LOG`).
- **One control section a job** (`Local\Brilliance-<job>-ctl`, `core/ppc/ctl.h`): the header (the
  abort and stop words, each rank's pid, state and exit code), the job's pin ledger, a status block a
  rank, RPC slots, the startup agreements, and one framed ring a follower (4 MiB,
  `BRILLIANCE_PPC_RING_MIB`) that carries the leader's step records.
- **Every startup reduction is an agreement** (configuration and environment hash, the declared
  program, arena levels, the plan's facts, PINS, KV size and checkpoint slots, the KV carve, the
  checkpoint stage), so every rank plans the same model the same way or the job stops naming the rank.
- **The step.** Rank 0 schedules and builds each batch, records it (its span, block tables, sampler
  windows, saves and restores) into each follower's ring; a follower replays the build on its own
  card and runs the same pass. The collectives meet in named shared sections each rank registers for
  its own card (`BRILLIANCE_MAILBOX_SECTIONS=1` in a rank), with the same memory types as one
  process (non-coherent slots, coherent flags), checked on the card at start.

### 4.2 Turning it on and sizing it

- **The choice** (`server.process-per-card: auto`, the default; `core/ppc/choose.h` has the rule, `auto.h` its
  figures). The room is one process's pin cap less 1 GiB for the loader's staging: 46.83 GiB at two visible
  cards on the test machine, 21.92 at four.
  - Pool and prefix tier (`host-pool-mib`, `handoff-pool-mib`, `prefix-cache-mib`) over the room: one process a
    card. The most the settings can come to (automatic snapshots at an eighth of the RAM a model, and 1 GiB for
    the rest) within the room: one process. A given count of snapshots gets the same eighth, and an encoder or
    embedding in RAM gets 4 GiB; both are estimates, and the start checks them.
  - Anything else is planned: a sum past the room, or an n-gram table in RAM. A child (`--ppc-plan`) plans the
    model in one process on the cards, loads no weight and writes its figures. The snapshots count as many as
    there would be with room for them. The child holds HIP, so it is waited for and never ended.
  - **The check** (`OneCheck`, `auto.h`): a one-process start that `auto` chose has its exact pins before any pool
    is made, and holds them to the room. Past it nothing is pinned, the figures are kept, and the same process
    goes on as the supervisor. An n-gram table that `ngram-placement: auto` put in RAM does not count: it is
    there because there was room.
  - **After such a switch** the supervisor keeps the GPU runtime it had loaded, and some of each card with it,
    until it exits. It logs the MiB a card and hands them to the ranks (`BRILLIANCE_PPC_STAYED`). Each rank's plan
    counts them once, whether or not the card's free reading shows them. The next start goes by the kept figures
    and holds none. When none could be kept or would be used, the same log line says that instead.
  - The kept figures' file is named before the GPU runtime starts, whose setup adds `GPU_` variables to the
    process: the name counts them, and one made later is never found again.
  - It takes one process a card only when that may pin more in all: the job's limit is the lower of the ranks'
    caps, `ppc-pin-limit-gib` and what Available RAM leaves.
  - Several models: each alone, and together those that load before the listener opens. They are never planned;
    what stays open is one process. So is a file section 4.3 refuses.
  - The first process decides before HIP and hands on `BRILLIANCE_PPC`; `BRILLIANCE_PPC_SHAPE` carries the reason
    to `/server_info`. On the CPU backend only `BRILLIANCE_PIN_LIMIT_GIB` bounds a pin, so without it that is one
    process.
  - **Cost:** one plan at a first start, where the settings do not settle it.
  - **Kept figures:** an admitted plan's, and those of a start that switched, in
    `%LOCALAPPDATA%\Brilliance\plans`. The name is a hash of the file, engine, its commit, model, drafter, server
    variables (`BRILLIANCE_PIN_LIMIT_GIB` too), installed RAM, and each card's bus, id and memory. They are
    figures, not the verdict: caps and Available RAM are read at each start. A kept plan that chose one process a
    card, whose job then finds no memory before it serves, is deleted and made afresh once. One that cannot be
    read is passed over with one log line. `BRILLIANCE_PPC_PLANS=0` neither reads nor writes any.
  - **Not counted:** the host mirrors of a streamed KV group (`kv-resident`). One process that lacks room for
    them refuses, as before.
- **To decide it yourself:** `process-per-card: true` or `false`, or `BRILLIANCE_PPC=1` (`serve.ps1 -Ppc`,
  `serve-bg.ps1 -Ppc`) or `=0` for one start, over the file.
- **Per process:** each rank's pin cap is its one card's budget less 2 GiB (97.67 GiB on the test
  machine). The advisor uses the visible count for its single-process comparison. During PPC
  agreement each rank posts its actual cap, and all ranks use rank 0's Available reading.
- **The job pin limit:** `server.ppc-pin-limit-gib` and `BRILLIANCE_PPC_PIN_LIMIT_GIB`, **the lower
  wins**. It only lowers the default (the ranks' caps added up, and Available less the floor and the
  processes' allowances); a larger value is clamped with a warning. Enforced twice: at the PINS
  agreement, before any pool is pinned (`Ctl::agree_pins`), and at run time in `hipnative.cpp`'s pin
  path (a CAS on the job ledger; a pin past it is refused like one past the process cap). Nothing is
  hard-coded for the test machine: its 100 GiB is in `ernie55-4card-ppc.yaml`.
- **The host admission, one verdict on every rank:** a rank past its own cap; the job past its limit;
  or the job's combined peak (every rank's pools, other pins, RAM store, loader transients and its
  allowance, 8 GiB for the leader and 2 GiB a follower) past Available less one floor (6 GiB;
  `BRILLIANCE_PPC_RAM_FLOOR_GIB` only raises it). Available is read before the ranks start and again
  at the agreement, and the peak must keep the floor by both: what the processes have taken of their
  allowances by then is not subtracted a second time (`core/device/before_start.h`; one process does the
  same with its 8 GiB). Memory another program takes between the readings is not told apart, up to the
  allowance; a first reading over 30 s old is not used. Known limit: only a server's first model has the
  first reading. A model loaded later is checked by the second one alone, so what the processes already
  hold of their allowances counts twice for it. The engine passes zero mailbox bytes to
  `Ctl::agree_pins`. The job totals therefore omit libr4d mailbox pins, including sections
  registered in each rank. The 2 GiB process margin provides headroom, but no live counter
  checks those pins against it. A refusal names the largest
  equal `host-pool-mib` that fits. Each rank's own engine start keeps the same 6 GiB (`kHostRamFloor`).
- **The advisor:**
  - `radiance --machine-report [--json]` (and `serve.ps1 <profile> -Check`, `setup.ps1`): DXGI and
    `GlobalMemoryStatusEx` only, no HIP. RAM, each card's budget, the one-process caps at 1-4 cards,
    the job's room, and the rule "one process if the profile pins up to the k-card cap, else one a card".
  - `serve.ps1 <profile> -Advise [-AdviseDir DIR]`: two `--plan-only` starts on the chosen cards
    (`BRILLIANCE_MODEL_PLAN_ONLY=1`, `BRILLIANCE_PLAN_FIGURES`), one process and one a card, each
    declaring on the cards and loading no weight; then `radiance --ppc-advise DIR --config FILE`
    prints both plans (each rank's experts by tier, the pools against the caps, the job's pins, peak
    and floor) and recommends one process, one a card, or one a card after changes (the
    `host-pool-mib` that pins every off-card expert, `expert-ram-mib: 0`, `weights-disk-tier: false`,
    and the refused settings). A plan-only job ends "plan-only: every rank planned and stopped before
    loading", exit 0, when admitted (ppc7; it used to end "a follower failed" with every code 0).

### 4.3 Process-per-card limits

- **At the supervisor, by name, before any rank starts** (`config_refusals`): `p2p: on`. A job is 2 to 8
  cards; one card is served in one process.
- **In each rank, by name:** LoRA adapters on a generator; activation arenas whose levels differ between
  ranks; `BRILLIANCE_MAILBOX_SECTIONS` set off.
- **Not refused: what the leader prepares for every card, or reads from every card.** Media, control
  vectors, LoRA adapters, decision scores, KL, calibration and diagnosis serve as in one process. What
  each costs in memory:
  - *The rows section* (`core/ppc/rows.h`): one section of the job for the bytes that go to the other
    cards and the scores that come back. A larger payload goes in pieces, so it sets no limit of its own.
    The job's host plan counts it.
  - *The vision tower:* each process pins its own copy of what it keeps in host memory. With Flash-Next
    with Looper that is about 2.5 GiB for each card after the first. Each process's pins count it.
  - *An n-gram table in RAM:* one section holds it once for the job. Windows still charges each process
    that pins it, so it counts once in the job's RAM and once against each process's pin cap. It also
    counts once a process against the job's pin limit, which comes from Available RAM: each card after the
    first takes the table's size off what the job may still pin, though RAM holds one copy. Tables under
    64 KiB are copied into each process. One process counts its copy once in its host check.
  - *Scored rows:* each process pins its own card's columns of a step's rows. In KL mode the plan counts
    the whole vocabulary's rows in each process, which is more than any of them pins.
  - *LoRA:* each process packs its own card's share of an adapter.
- **Not refused: the kind of program.** Embedding, reranking, readout, image, audio, video, shape and filter
  models serve as in one process. Each process of a generator pins a host slab of the driver's staging size,
  where one process pins a single one; the job's pin plan counts it. The pass's bytes go through the rows
  section.
- **Not refused: ranks whose programs differ.** The ranks compare only the operations that meet other ranks.
- **Not refused: drafting.** Every drafter a model declares is carried, by what it declares and never by
  the model's name. The step record brings each follower the drafts (in the batch), the coupled draws
  (DRAWS, once a step, before the first draft pass) and a tree's accepted paths (COMPACT); the sampler
  packet brings the bound states each `--draft-verify` reads. Drafting's own memory is each card's, as
  in one process.
- **Not refused: settings keyed by card number.** The file numbers the cards as one process counts them;
  a rank sees one card, as card 0. The supervisor gives each rank its card's number, and the rank keeps
  only that card's `card-headroom-mib` (the memory section's and the model's) and `cards` entry. The
  common split still follows the card with least room after its own reserve, so it is one process's
  split; with a named card, each rank logs `rank R holds card N and keeps M MiB of it free`.
- **The Sandbox** has no entry for a process-per-card profile: it is one process that sees every card, and
  such a profile's pools are larger than that one process may pin.
- **Several models in one file** serve when every model says exactly which cards it takes (`cards` as long as
  its `tp`, or a `tp` of every card) and all of them share one card. Otherwise `model-placement` refuses the
  file, or the reload, by name. Each load counts its own allowance (8 GiB for the leader, 2 GiB a follower); the
  pins of all models count in the job's one ledger. An unload ends the model's session and returns its memory;
  the processes stay for the next load.

**Expert promotion and memory loans.** With dynamic placement each rank can
move eligible experts based on routing history. The leader decides how much idle cache
to lend (`Engine::loan_tick`); the offer rides the step records, each follower posts what its slab still
holds, and the leader's cache mark never goes below what any slab may hold (`core/ppc/loan.h`). So a
loan shrinks a tick or so later than in one process. The activation arena lends on every rank or, when a
level will not bind on one, on none (a warning names the rank). `--expert-stats` writes one file: each
follower leaves `<file>.rank<r>.part`, and the leader merges and deletes them.

**Seeing a loan taken back.** Each rank decides from its own state which experts leave a lent slot and where
they go, so the ranks differ. `/stats` lists every rank under `experts.per_rank`: `loan_changes`,
`loan_recalls_kv`, `loan_recalls_arena`, `recalled_slots`, `lent_bytes`, `lent_capacity`, `lent_copies_given`
(host copies given to another expert), `lent_moved` (experts without one, moved by a recall), `lent_stranded`,
`promotions`, `demotions`, `starved_slab` and `starved_pool`. The other `experts` figures are rank 0's.
Under PPC the leader asks each rank when `/stats` is read and waits up to 100 ms. A rank that is busy for
longer shows its last figures with `fresh: false`, so read again before you compare two counts. A rank that
has never answered has no row there; in `link.ranks`, whose order is the rank, it keeps its place with
`answered: false` and no figures. In one process every row is fresh. The sums under `link` and `passes` use
the same rows, so they too can be a little old.
`BRILLIANCE_LOAN_LOG=1` makes every rank log each recall that emptied slots, in one process too: the loan
before and after, how many experts fell back to their host copy, where each of the others went, the free
slots, and how many weights are still read from memory just given back (always 0 in a sound run).
`BRILLIANCE_LOAN_LOG=2` also reads the emptied slots back and compares them with the host copies and with
the moved experts. That adds about a slot's read for each one, so use it for diagnosis and not to measure.
`BRILLIANCE_LOAN_LOG=3` also fills every slot a take-back gives back with 0xff bytes (NaN) before the cache
or the arena gets it, whether or not an expert was still in it. A loan that shrinks on its own, with no
request waiting for the memory, is not filled. Output stays the same unless something reads memory it has not written, and then it goes wrong at
the next take-back instead of now and then.

**Lending does not need HIP virtual memory**, in one process or under PPC: a loan reuses addresses the
cache already owns. Virtual memory changes only the planned split of the card. It is on by default only
where a process sees exactly one card, and a rank gets `BRILLIANCE_VMM=0`, so at the 2-8 cards PPC serves it
is off in both shapes. The start log then says:
- `HIP virtual memory is off (BRILLIANCE_VMM=0); pools are sized whole` in a rank, and `HIP virtual memory
  is off with N devices visible` in one process;
- a warning that `this device has no virtual memory management`, with the split it leads to: the experts are
  given the card first and the cache one full-length sequence. Its words "nothing to grow into" are about
  the cache's mapped size, not the loan;
- `mover: N slots can be lent out of the KV cache`, which is the line that shows the loan is there.
The mover reserves space for swaps before filling borrowed slots with more experts.
For independent pools it tracks recent promotion requests separately for each
expert size class. A busy class can keep extra slots free without making every
other class reserve the same number. The shared arena tracks total demand because
different classes can use the same space.

For a separate pool, the default floor is 32 slots (`place-turnover-floor`),
capped by the pool's turnover capacity. The target covers roughly three steps of
recent requests. A promotion that runs out of slots can temporarily raise the
reserve across pools. It shrinks over subsequent steps, so an idle server may
wait until the next request to fill borrowed space again. The shared arena limits
its turnover reserve to half the memory currently on loan. Both process layouts
use the same rules.

`placement is static (--deterministic)` means nothing moves or lends, whatever virtual memory does.

**When a request needs lent blocks at once**, the leader asks every card and waits, holding the
scheduler's lock, as one process does while it drains its own cards. New requests, cancels and `/metrics`
wait with it. The wait cannot be a deadlock: the leader asks only when its own share of every published
pass is issued, and a follower answers only with no record unread (`core/engine_ppc.cpp`;
`tests/ppc_loan_test.cpp` walks the orders).
- It normally ends when the slowest card has finished the pass in flight. Rank 0's log states the longest
  such wait at the stop.
- It lasts long only if a follower's process is alive, has set no fault, and does not return to its
  ring: its card's queue never drains, or its thread is stopped (a debugger, a suspended process, a
  driver call that does not return). A follower that dies or posts a fault ends it at once.
- The limit is 60 seconds for all the cards together (`kTakeBackWaitMs`, `core/ppc/loan.h`). Then the log
  names the rank ("did not answer request", "did not give back the cache's lent blocks") and the job ends.
  It starts once rank 0's own card has finished, which has no limit, as in one process. The waits for room
  in a ring, for a host-tier transfer and for rows keep their 10 minutes (`kPpcRingWaitMs`).

**What each rank's process holds of the KV cache** (host-tested; no card run yet):

- **The prefix cache's host tier.** Rank 0 decides what to store, restore and evict; each rank copies
  its own share. A group every rank holds whole is pinned once a process instead of once in all, so the
  tier can pin more than `prefix-cache-mib`: the start line gives the job's figure. If one rank cannot
  set the tier up it is off on every rank, and the log names the rank and the reason.
- **A saved prefix cache** (`prefix-cache-save`). Rank 0 writes the file; every other rank writes its own
  share beside it as `<file>.rank<n>`, in the same order. All of them load, or every rank starts cold and
  the log names the rank that could not. A file saved in one process is not read by a job, nor the
  reverse; the shares of a job that is not started again stay on the disk until they are deleted.
- **KV streaming.** Each rank has its own ring and host mirror. Each mirror is checked against its
  process's pin limit, and all of them together against the host's RAM, before any rank pins.
- **Cards with different shares** (a rank count the attention heads do not divide). Every process splits
  memory from all the ranks' figures. As in one process, a rank with a cheaper cache gets a smaller KV
  pool, and the host pool follows each rank's overflow, so one rank can pin more than an even share.

**The loan and the host tier together.** A restore's blocks may have been lent, so the record that carries it
brings the loan's mark and offer first. The leader waits for a copy, a restore or a drain on the other cards by
the same rule as for lent blocks: only when its own share of every published pass is issued
(`Engine::ppc_may_wait`). A log line with `internal fault, not a setting` would mean that rule was broken; the
transfer is then not made.

### 4.4 Stops and faults

- **Ctrl-Break** (`stop-server.ps1` on the supervisor's pid, which reaches every process of the
  console), Ctrl-C, a service stop or a console close: the supervisor and the followers shield
  Ctrl-C/Ctrl-Break; the leader drains as one process does (`drain-timeout`, 30 s, then ends what is
  open), sends STOP to every follower after its step loop has ended, and leaves. A service stop is the
  job's stop event and ends "stopped".
- **A fault:** a rank's step error (or a W1/C1 fault record from libr4d's poll, or a damaged ring
  frame) posts the rank's status and sets the job's abort word (first abort wins); the leader checks
  between steps, so a follower-only fault never leaves the leader serving. Every wait (rings,
  agreements, libr4d's gates through `r4d_ar_open_gates`) ends on the abort. The job ends within
  seconds (about 3 s on the test machine under load), "a follower failed" or "the leader failed", naming the faulting rank
  ("rank 2 failed at step 200: cancelled (a test)"). `BRILLIANCE_PPC_TEST_FAIL=<rank>:<step>`
  injects one cooperatively, and `<rank>:follow` makes that rank give up between its start and its first step.
- **The supervisor's graces:** 40 s after the leader leaves or a stop (`BRILLIANCE_PPC_STOP_GRACE_MS`);
  a stop not obeyed within it becomes the abort. 40 s after an abort
  (`BRILLIANCE_PPC_ABORT_GRACE_MS`): above libr4d's 30 s bounded W1 wait, below a rank's own 45 s.
- **The last resort** (a deliberate choice: the supervisor may end its own rank processes): a rank still
  running after its grace has its stacks saved first (`brl-stacks`, `<log base>.rank<r>.stacks.txt`;
  all lingering ranks before any is ended), then its job object is terminated (exit 3), its ledger
  row cleared and the post-checks printed (the cards' power settings, `device_test` on that card,
  reboot before measuring). It is on for every model and no launcher changes it.
  `BRILLIANCE_PPC_LAST_RESORT=off` reports and leaves it; the card tests
  run with it off.
- **A rank's own bound:** a rank whose job aborted or whose supervisor died, still here after 45 s
  (`BRILLIANCE_PPC_EXIT_GRACE_MS`), saves its own stacks and ends itself (exit 3) unless it is
  already leaving.
- **Exit codes:** 0 clean, stopped or plan-only; 1 a rank failed; 3 a rank was ended or left running.

### 4.5 Measured (the test machine, 2026-11-30)

All four R9700s at -20% / -50 mV / 2518 MHz; ERNIE-5.5-Flash-Preview TP4 at 16K x 1; decode on 8
greedy prompts with a prefix reset each, raw prefill at 2K and 8K; one boot, each arm twice.

| Shape | Profile / layout | Decode tok/s | Prefill 2K / 8K | Board W while busy, mean |
|---|---|---|---|---|
| one process | `ernie55-4card` before `prefill-stage: on` (18 GiB pool, 48 GiB RAM store, file tier) | 18.57-18.66 | 463-465 / 467-469 | 149-162 |
| one process, stager on | `ernie55-4card` (`prefill-stage: on`, a 679 MiB ring a card; 2026-12-01, a later boot) | 18.45-18.53 (18.31-18.63 off) | 753 / 761 (464 / 468 off) | 158-179 |
| PPC, one process's layout | a test profile, not shipped (slower than `ernie55-4card-ppc` at both) | 19.35 (+4%) | 482-484 / 487-488 (+4%) | 156-168 |
| PPC, every expert pinned, stager off | `ernie55-4card-ppc` before `prefill-stage: on` (16 GiB a rank, no RAM store, no file tier) | 27.52 (+48%) | 347 / 353 (-25%) | 170-183 |
| PPC, every expert pinned, stager on | `ernie55-4card-ppc` (`prefill-stage: on`, a 643 MiB ring a card) | 26.81 (+44%) | 1,048-1,054 / 1,021-1,032 (+125% / +119%) | 187-201 |

- **Identity:** greedy text and logprobs bit-equal one process vs PPC (the golden prompts, 16/16, and a
  long prompt saved and restored from the prefix cache, 2/2: 5,046 tokens on Qwen3.8-27B IQ8R at two
  cards, 4,685 on ERNIE at four), in both ERNIE layouts.
- **Main against the branch** (one process, alternating): 18.65 / 18.62 / 18.57 / 18.65 tok/s, no
  regression from the PPC code with PPC off.
- **Soak** (`ernie55-4card-ppc`, 10 minutes of mixed chat, 2K-8K raw prefills and 512-token
  streams in three parts): every request 200, none near the hang bound; stops mid-prefill 7.7 s,
  mid-decode 33.4 s (the 30 s drain, inside the 40 s grace), idle 3.1 s; every end clean
  `[0 0 0 0]`, nothing terminated, no TDR; lowest Available 36.2 GiB.
- **Advisor on the PPC profile:** one process refused (64 GiB of pools against the 22.92 GiB cap);
  PPC admitted, each rank 20.28 GiB of experts on the card (18.72 in one process) and 13.19 GiB in its
  16 GiB pool, nothing in RAM, on the drive or mapped; the job pins 65.54 GiB, peak 79.54 GiB.
- **The stager rows** (a later session the same night, each arm twice,
  alternated with one process at 18.65 / 464 / 469 and the stager off at 27.5 / 346 / 352): greedy
  text and logprobs bit-equal with the stager on and off (golden 16/16, the 4,685-token prompt 2/2).
  The ring moves about 101 experts a rank from the card to the pool (13.82 GiB of 16); the pins and
  the host peak are unchanged.
- **Why `ernie55-4card-ppc` prefilled slower before the stager:** every pooled expert is read in place over PCIe by the
  routed GEMMs. At decode a step touches a few experts, so in-place reads win; a 2,048-token step
  touches nearly all of them, and bus 32's riser (rank 3, about 7 GB/s) holds every collective. One
  process's layout has the file tier, whose stager copies a layer's off-card experts to VRAM ahead of
  a pass of 3,277 tokens or more (reading RAM-held layers whole from 410 rows, every 2,048-row
  step, measured 13% slower on 2026-12-01). With `deterministic: true` the plan is static, so
  no stage ring is sized and the PrefillStager is not armed (`core/place/planner.cpp`,
  `core/engine_bringup.cpp`).
  **Fixed:** `prefill-stage: on` arms the stager for the pinned pool on a static plan (a 643 MiB ring a
  card taken from the experts' VRAM): prefill 2.2 times one process's, decode 2.5% below the stager
  off (`core/place/stager.h`).
- **One process opts in too** (`ernie55-4card`, `prefill-stage: on`, 2026-12-01): prefill 753 / 761 tok/s at 2K / 8K
  against 464 / 468 off, decode level: 18.45-18.53 against 18.31-18.63 off (three pairs on one boot), golden
  16/16 bit-equal. Its 679 MiB ring a card takes about 113 experts a rank off the card. With the
  stager armed, the planner charges the file tier's staging slots at the routed experts' width
  (when the dense weights stay on the card) instead of ERNIE's 292 MiB dense layer unit, so the
  pool holds 697 experts a rank instead of 518 and the displaced experts stay off the drive. On
  main's charge they overflowed the full RAM store: 197-287 MiB a rank read from the drive, decode
  3-6% lower. Without the stager the routed-width charge is not taken: the extra pooled experts
  are read in place at prefill, measured -6% (2026-12-01), so every other plan charges the
  dense width (`core/place/planner.cpp`).
- **DeepSeek-V4.1 at two cards** (2026-12-01, ROCm 10.2, two cards on the test machine, a fresh boot,
  each arm two passes): one process (`deepseek41-2card-oneproc`: a 20 GiB pool a
  card, about 9 GiB a card in the RAM store) decode 23.8, prefill 148 / 143 tok/s at 2K / 3.5K;
  PPC with every off-card expert pinned (32 GiB a rank, no RAM store), stager off: 29.4 / 141 / 139;
  the same with `prefill-stage: on` and 2,048-token passes (historical 1017 profile before 1214):
  27.3 / 1,512 / 1,327. The job pinned 64 GiB, peak 74 GiB; lowest Available 40.3 GiB. Greedy output
  matches one process exactly with 512-token passes; with 2,048-token passes a 1,547-token golden
  prompt diverged at its 42nd generated token (a near-tie; the summation order differs).
- **Coherent pools are what Windows reads slowly in place** (the same session): with
  `BRILLIANCE_PINNED_COHERENT=0` the PPC stager-off arm reached 35.7 / 413 / 406 (Linux: 38.7 / 420),
  golden 8/8 identical. That variable is process-wide (`win/device/hipnative.cpp`): it also makes
  the pinned buffers the cards write non-coherent, so it is not used. The pools-only fix is
  `host-pool-noncoherent` (0.4.0, on by default): a static plan's expert pools non-coherent when nothing
  writes them after the load; it waits for its golden check and soak on the cards.

### 4.6 Not workable

- Helper processes that hold the expert pools for one serving process (mapping their memory into
  the server charges every card it sees again).

## 5. The host-RAM floor

For a Windows GPU load, compare the startup log's **Windows Available RAM** with the
required reserve. The log also reports this process's pinned memory. Windows Available
includes reclaimable standby pages, so a monitor showing only unused pages can read lower.
The startup reading cannot tell you the minimum during a later prompt.

Brilliance checks the host pools and outstanding allocations before pinning the pools.
After loading the weights it checks again, counting the prefix tier, batch staging,
each rank's page-aligned host arena and any handoff and KL buffers still to come.
The pools already appear in the live memory readings. A RAM checkpoint store needs
one full snapshot per slot. A disk store needs only its pinned staging ring in RAM.
In process-per-card mode the ranks share one physical RAM budget.

Automatic checkpoint sizing can reduce the slot count to zero to preserve the reserve.
An explicit count that cannot fit stops the load. Try `--checkpoint-slots auto` or reduce
`--host-pool-mib` or `--prefix-cache-mib`. The host pool is the total across ranks.
For example, 14,336 MiB on two equal ranks gives each rank 7,168 MiB. Before serving,
the engine checks the actual Windows Available reading again. An unreadable reading or
one below the required reserve stops startup.

- **Meaning:** Windows' Available RAM (`\Memory\Available Bytes`, unused plus instantly droppable
  cache) that must remain after everything is loaded. The RAM guards in tests stop a server with
  Ctrl-Break below it.
- **History:** 24 GiB from 2026-11-19 (after a hard lock when a four-card run and a build shared the
  machine), 10 GiB on 2026-11-30, then 6 GiB the same day after a measurement. The engine's own
  floor (`kHostRamFloor`, in `core/place/host_admit.h`) followed to 6 GiB; it refuses a plan whose
  projected peak would leave less, before any pool is pinned.
- **The measurement:** with 32 GiB pinned on one card, Windows' Available was lowered in steps to
  3.10 GiB. No sustained paging (worst 5 hard faults/s), a small allocate-and-touch went from 5.4 to
  about 10 ms, file I/O, a GPU round trip and window messages stayed at baseline, and 75.6 GiB of
  pressure was released in 2.4 s. Each level was held about 8 s on an idle desktop, so the floor is
  set above it, at 6 GiB.
- **What is left for locking:** about RAM - (Windows and background, about 14 GiB idle on the test machine) -
  floor - the server's own pageable memory (KV copies in RAM, checkpoints, the RAM store, file cache).
- **Converting:** `rad-convert` maps the checkpoint's files and releases a weight's mapped pages from its
  working set once the weight is written. A single weight stays mapped in full until then. Not measured on
  a long conversion.

## 6. Sizing guide: RAM and cards

Pin caps for one process (budget / cards - 2 GiB), the budget from WDDM's rule, and a rough total
that can be pinned across processes (RAM - about 14 GiB for Windows - the 6 GiB floor). Real numbers
depend on what else runs; check the server's startup report ("this process may pin ...").

| RAM | Budget per card | One process can pin at 1 / 2 / 4 cards |
|---|---|---|
| 32 GB | about 16 GiB | 14 / 6 / 2 GiB |
| 64 GB | about 48 GiB | 46 / 22 / 10 GiB |
| 96 GB | about 77 GiB | 75 / 36 / 17 GiB |
| 128 GB | about 100 GiB | 98 / 48 / 23 GiB |
| 256 GB | about 205 GiB | 203 / 100 / 49 GiB |

Across several one-card processes (PPC), the total is set by RAM, not the budget: about 12, 44, 76,
106 and 236 GiB for 32, 64, 96, 128 and 256 GB.

**Tips:**

- **32 GB:** serve models that fit on the cards (one-card profiles, small MoE in VRAM). Host pools and
  RAM stores barely fit; avoid the big Flash models.
- **64 GB:** two-card models that fit in VRAM run well; a modest pinned pool (up to about 20 GiB at two
  cards) is possible. Big Flash models will read much from the drive.
- **96 GB:** four-card models get about 17 GiB pinned in one process; use hot-first expert profiles
  so the pinned room holds the busiest experts.
- **128 GB (the test machine):** every shipped profile runs. The four-card big models are limited by
  the 22.9 GiB one-process cap, not by RAM; process per card unlocks about 95 GiB
  (`ernie55-4card-ppc` pins about 65.5 GiB).
- **256 GB:** one process at two cards can pin about 100 GiB; with PPC the big Flash models can keep
  nearly every expert pinned.
- **One card:** the whole budget is available to one process; the card's VRAM is the limit.
- **Two cards:** half the budget per process; prefer the PCIe x8 pair for speed.
- **Four cards:** a quarter of the budget per process; hot-first profiles and PPC are what make the
  big models fast. With PPC, pinning every off-card expert helps decode most and costs prefill
  until pinned experts are staged (section 4.5); one process's layout under PPC gains a little at both.
- Close games and other GPU applications before loading a big model: they hold VRAM, and on
  2026-11-29 a game on one card stalled a server's card listing.

Windows can attribute the same GPU allocation to several processes. The log lists the
individual charges for diagnosis. When Windows supplies a valid dedicated-memory total for
the same adapter and sample, Brilliance bounds the charge for other processes by that total
less the engine's own use, with 64 MiB for sampling differences. Missing or inconsistent
readings retain the conservative per-process check. Driver and display reserves still apply.

**When other programs use the serving card.** Desktop prefers the matching `-16g` layout for a
shared model file on a 16 GB card. If a single discrete card cannot fit a tiered expert profile
beside other programs, the engine first tries fewer concurrent requests, then a shorter context
for one request. It keeps at least 16,384 tokens (or the requested length if smaller), enough for
the Desktop agent's roughly 9K starting prompt and room for a turn. It never edits the profile.

If that still cannot fit, Qwen4-35B and Inkling 2 Mini can read eligible experts directly from the
original `.rad` file. No second model file is written. With that fallback the engine tries the
longest context again for one request. It budgets ordinary RAM for the full initial overflow,
rounded up to MiB. The same checks as `--expert-ram-mib` run before pinning the pools and again
before filling the store. If either check refuses the automatic store, the file tier serves those
experts on demand. An explicit `expert-ram-mib` wins, including zero to skip the store. Evictions
from the pinned pool can still cause reads even if the initial drive tier was empty.
**Disk reads can make responses much slower.** To disallow the fallback entirely, put
`weights-disk-tier: false` in the model's profile settings. The startup log and Desktop
report any adjustment. On `/v1/models` the loaded model's `max_model_len` is the actual context;
`capabilities.max_num_seqs` and `capabilities.vram_fit_notice` describe an adjusted load.

## 7. Rules for agents

- Never set `BRILLIANCE_PIN_LIMIT_GIB` above the computed cap and never write code that pins past it.
- Never exhaust memory on purpose without the machine owner's explicit approval; memory-pressure and
  pin tests run alone on the machine, stepwise, after open work on it is saved.
- Keep at least 6 GiB Available; big loads (Flash-Next, DeepSeek, Hy4, ERNIE, GLM) one at a time.
- After `hipError 719` / "unspecified launch failure" or a TDR: touch nothing GPU-side and ask the
  machine's owner to save work and reboot; afterwards check the cards' tuning, the event log and
  `device_test` on the affected cards.
- Read the server's startup report for the real numbers: "this process may pin", the per-card VRAM
  budget, and the tiers line (VRAM / pinned pool / RAM store / drive) for each rank.

## 8. Sources

- The probes, plans and run reports behind the measured figures above stay on the test machine;
  they are not part of the source.
- Code: `win/os/host_budget.cpp` (decisions), `win/device/hipnative.cpp` (live pins), `core/config.cpp`
  (`--host-headroom-mib`, `--host-pool-mib`); PPC-1 in `core/ppc/` (`job.h` the opt-in, limits and
  admission; `ctl.h` the control section; `supervise.h` the supervisor and machine report; `life.h`
  stops, faults and the last resort; `advise.h` the advisor) and `core/engine_ppc.cpp`.
- `win/SUPPORT.md`, known issue 3 (the pin limit).
- The first Brilliance's CHANGELOG (0.1.6-0.2.1) for the PPC and driver history.
