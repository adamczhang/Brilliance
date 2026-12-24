# Brilliance's additions to upstream's guide

Radiance 2.4.1 trimmed upstream's guide (`docs/GUIDE.md`), fleet document (`docs/MULTIMODEL.md`) and
tools reference (`docs/TOOLS.md`) to short overviews. Brilliance had extended those documents in
place; this file keeps those additions, each with the paragraph of upstream's text it extended, so
nothing Brilliance documents was lost with the trim. Every setting, with its default, valid values
and the source line that reads it, is in [REFERENCE.md](../REFERENCE.md), which replaces the key
tables Brilliance had extended in the guide's section 4.11.

A section number (§4.3, "section 4.7") names a section of upstream's guide as it was through
Radiance 2.4.0, which the [v2.4.0 tag](https://codeberg.org/StillDeadcode/radiance/src/tag/v2.4.0/docs/GUIDE.md)
keeps; the headings below give the section each addition belonged to.

## The guide (`docs/GUIDE.md` through 2.4.0)

### Converting Tencent Hy4-flash (guide §3.2)

```sh
# Tencent Hy4-flash from the bf16 release: the Engram hash constants computed first (the release
# ships the tables and the token map, not the hash), the routed experts four-bit, the Engram tables
# E4M3 rows. arch/hyv4flash serves it (docs/ARCHITECTURES.md, hyv4flash; the quantised forms and
# their recipes are in docs/HY4FLASH-QUANT.md)
python3 data/hy4flash_engram_tables.py /srv/models/tencent/Hy4-flash engram-tables.safetensors
rad-convert /srv/models/tencent/Hy4-flash --add engram-tables.safetensors \
    --recipe data/recipes/hy4-flash-w4nl64-rtn.recipe -o hy4-flash-w4nl64.rad
```

### Moving one model: `load?hold=1` (guide §4.0)

The fleet's state is at `GET /admin/fleet`, with each model's `state` (MULTIMODEL.md §8.1): a model
that is not serving and waits for room is `waiting`, and its `waiting_for` names what for,
`accelerator` (memory on its cards) or `host memory` (memory to pin). The dashboard shows it as
"Waiting for room". `POST /admin/models/NAME/{load,park,unload,pin,unpin}` moves one model.
`load?hold=1` (Brilliance; the dashboard Sandbox's Start) also holds the model, once loaded, as a
pin would, until an `unload` or `park` of it: a request for another model that needs its room is
refused with 503, naming the hold, instead of moving it; `/admin/fleet` and `/v1/models` show
`held: true` meanwhile, and a failed load or any unload ends the hold. `POST /admin/reload` or
SIGHUP re-reads the file: changed models reload,
removed ones leave, added ones register, and a `server:` or `cards:` change needs a restart.
Changing `memory.card-headroom-mib` also needs a restart because the loaded pools keep their split.
Without an API key these take the operator key (`server.operator-key-env`), including
`/admin/fleet` on loopback. Every model on one card runs its own queues
beside the others (MULTIMODEL.md §9 has the measurement against taking turns).

### The default listen address (guide §4.1)

It claims the card less `memory.gpu-headroom-mib` (default 96 MiB), splits it between weights and KV
cache, loads, and serves on `http://127.0.0.1:8000`. The startup log states every budget before
anything is allocated.

### Sharing a Windows desktop with Qwen4

For a single Qwen4 MoE model on one discrete GPU, copy the one-card profile and set
these options under the model name. Keep the existing card and host limits.

```yaml
    placement: expert_tiered
    adaptive-vram-mib: 512
    vision-tower-placement: disk
    thinking-temperature: 0.9
```

- **Movable experts.** `--adaptive-vram-mib` accepts 0 through 4096 MiB and defaults to
  0 (off). The loader sets this much of the card budget aside before allocating the
  fixed pools. After load, movable experts can use that space while Windows has room.
  The engine checks the DXGI process budget and dedicated memory use about every
  250 ms between steps. When memory gets tight it switches experts to their host
  copies before returning whole pages. It waits five seconds after a recall and
  restores up to 128 MiB per check, leaving a 32 MiB margin. Unavailable readings
  trigger recall. This needs HIP virtual memory and experts with host copies.
  The setting can reduce initial KV capacity or push more experts off the card.
  Spikes larger than the available loan, or during a long step, can still cause
  admission or allocation failures. Normal safety checks still apply.
- **Occasional images.** `--vision-tower-placement disk` reads the BF16 vision
  weights from a local fixed-drive Qwen4 `.rad` for each encoder pass and releases
  the temporary pins after the GPU finishes. Text requests keep no vision weights
  pinned. This saves about 852 MiB between passes on the 35B IQ4R-V4 DFlash2 model.
  Leave that much host pin capacity available for images. Reading and pinning the
  tower adds latency. A failed read or insufficient room before dispatch rejects the
  affected requests. Use `ram` for frequent images.
- **Reasoning.** Set `--thinking-temperature` or send
  `{"thinking_temperature": 0.9, "temperature": 0.6}` in a chat request. The first
  value applies inside recognized reasoning spans. Answers and tool calls use the
  ordinary temperature. Request values override profile defaults. With neither
  override, both phases use the ordinary temperature. Use 0 for greedy selection
  or a number from 0.000001 through 2. This does not enable reasoning by itself.
  On tools-enabled requests a recognized tool opener can end reasoning sampling
  even if the model was quoting the opener.

### The n-gram table's placement (`ngram-placement: auto`) (guide §4.3)

*An n-gram table* (Qwen3.8-Flash-Next's is 47.7 GiB) is read a few rows a token. `disk` reads rows
from the container through a row cache with direct reads on the host; about half of a step's rows
are first-seen, so steps wait on the drive. `ram` copies the table into host memory at load (12 to
40 s of reading, run beside the container pass, depending on the page cache) and the card's gather
kernel reads the pinned copy, so a step has no host work. `vram` puts all of it on every card.
`ram` needs the table's size free after the pinned host pools and the prefix cache's host tier, with
`memory.host-headroom-mib` to spare (default 4 GiB), under every memory cgroup the process sits in,
and refuses the start otherwise.
`auto` takes the first of `vram`, `ram` and `disk` that holds the table; for `ram` it keeps the
larger of 6 GiB (Brilliance; 24 GiB upstream) and `memory.host-headroom-mib` free, not the headroom alone, and measures again
just before the copy is pinned, reading the table from the container if other processes have taken
the memory since. On Windows `auto` reads a table larger than a quarter of RAM from the file even
where a copy would fit: the gather prefetches its rows, so a cold prefill runs at the warm speed,
and the copy would lock that RAM for the process's life. Without a device kernel
for the gather (no libr4d) the table is read on the host: `vram` is refused, and `ram` is a copy in
locked huge pages, which also needs a memlock limit that large (`--ulimit memlock=-1` in Docker,
`LimitMEMLOCK=infinity` under systemd).

### The n-gram table on Windows (`ngram-warm`) (guide §4.3)

*On Windows* (Brilliance) `disk` has no row cache and no direct reads: the host gather reads the rows
through the container's memory mapping, so a row the OS file cache does not hold is a page fault the
drive serves while the card waits. On two R9700s with Qwen3.8-Flash-Next's 47.68 GiB table, a cold
gather took 689 µs against 16 µs warm: about 9% of one-stream decode and 22% of eight-stream decode,
and a cold 32K prompt took 22.4 s against 5.7 s. `ngram-warm: true` reads the table's bytes once at
load, front to back in large buffered reads, so the file cache holds them before the first request.
It runs after the weights are read and before serving starts (both reads share the drive, so
overlapping them would save little), and adds about the table's size over the drive's read rate to
the load: 7 s or more for Flash-Next on a PCIe 4.0 drive. Startup logs the bytes read and the time
(`placement: --ngram-warm: n-gram table read into the OS file cache, ...`). Nothing is locked or
pinned, so no pin limit or memory guard is touched: the cache stays reclaimable, and memory pressure
can give rows back to the drive, which then serves them as before. The warm is skipped, with the
reason in the log and the `ngram-warm` decision, unless the table resolved to `disk` and is read from
the container (not `vram`, `ram` or `disk=DIR`), and unless the host has the table's size plus 6 GiB
available (or plus `memory.host-headroom-mib`, if larger). A read that fails is a warning: the server
starts, and rows not read come from the drive when first used. On Linux the row cache's direct reads
bypass the file cache, so the warm is always skipped there. Off by default; both Flash-Next profiles
turn it on.

**`weights-disk-tier`** serves a model larger than the card and the host pool together, with every
step paced by the drive. A routed expert that fits neither lives only in the container. Before each
routed layer's first expert op, on every pass, the engine reads the layer's on-disk experts that its
rows route to into one of two VRAM buffers: the layer's router has run by then, and its counts are
copied back first (one wait on the card per routed layer), so an expert no row routes stays on the
drive. A step whose rows route nearly every expert, 64 rows an expert on average (3277 tokens for
Qwen3.8-Flash-Next's 512 experts at top-10), reads its layers whole instead, each one while the card
computes the one before, with no wait on the card. The buffers come out of the weight budget (the
plan's `file buffers` line), and the reads go through four 32 MiB pinned windows out of
`host-pool-mib`, as long runs that skip resident experts. Without `deterministic` the host pool
is also a cache of the drive: an expert read from it is kept in a free pool slot, and a full pool
gives its coldest expert back to the drive for a warmer one. It is meant for running a checkpoint
as shipped, to calibrate or compare against. The bf16 Qwen3.8-Flash-Next (335 GiB) runs on two
cards at about 28 s a 32K-token step, so use large prefill steps:

### One card busier than the others (`memory.card-headroom-mib`) (guide §4.3)

**One card busier than the others.** `memory.card-headroom-mib: {CARD: MiB}` gives one card its own
reserve in place of `memory.gpu-headroom-mib` (or the headroom `memory.gpu-memory-mib` implies): the
card that drives a display, or one that other GPU applications use. CARD is the card's number as the
server counts its cards (the startup report lists each with its PCI address). Under tensor
parallelism every rank pages the same tokens, so one split serves every card: the card with least
room after its own reserve sets the KV pool, as it always has. Under `placement: expert_tiered` the
other cards then put what they have beyond it into resident experts, and the startup log says so
(`card N uses M MiB of room above its own headroom for resident experts`); under other placements
that room stays unclaimed. So a busy card's extra reserve no longer costs the idle cards their
experts, as raising `memory.gpu-headroom-mib` would. On a start of several cards, the settle warning
and the refusal that names another process give that card's own entry, `{CARD: MiB}`; a plan whose
fixed costs the binding card cannot cover is refused naming that card and its reserve.

What the engine allocates after reading the card is charged before the split, not to the headroom:
the step staging, the KV tiers' copy staging and the hardware queues. The driver backs each queue
with VRAM beyond its ring (33 MiB on an R9700), so startup measures one and the receipt's `hardware
queues` line shows the count and price. It also includes the queue scratch the runtime keeps once a
kernel with a private segment has run (5 MiB a compute unit, 160 MiB on an R9700).

### An interval a quantum under the batch (guide §4.5)

**An interval a quantum under the batch: one step an interval.** A chunk that shares its step with
decoding sequences has to leave them their rows, so it is the batch less those rows -- a quantum
short of the interval boundary when the interval is the batch itself (2032 of 2048 beside one
decoder). The next step then takes the last rows up to the boundary, and on a hybrid model that
short step carries the checkpoint and arms its own run of decode-only interleave steps: every
interval runs two steps, and the arrival's time to first token pays for the interleave run, not for
the short step's 40-65 ms. `checkpoint-interval: 1984` under `max-num-batched-tokens: 2048` puts the
boundary a quantum lower, so the chunk is the whole interval and a quantum of the batch (64 rows;
eight sequences at five drafts take 48) stays free for decode: `RADIANCE_LOG_STEPS=1` shows one step
an interval where it showed two (2033 · 17 · 2033 · 17 · 1601 -> 1985 · 1985 · 1729 at a 5.7K
arrival beside one decoder). On the `iks-A` lane (TP2, u3, 210 W, `scripts/backlog/nospec.yaml`
and the same file with the line removed, three runs a side) arrival TTFT fell from 2.63 to 2.20 s
at one decoder (-16 %) and from 2.75 to 2.41 s at four (-12 %), with the decoders' typical gap
unchanged (13.3 / 18.3 ms), the worst stall unchanged (573 / 594 to 563 / 583 ms) and a lone
prefill unchanged (pf2 0.653 -> 0.667 s, pf20 7.169 -> 7.141 s). Set the interval
to the batch less a quantum, not to some smaller number: what removes the remainder step is that the
chunk still fills the batch. The chunks are a quantum shorter than 2048 rows, so a prompt's chunks
are tiled differently than at 2048 and a served answer can differ the way it does between any two
chunk sizes (a prompt that is one chunk either way comes out bit-identical, greedy with logprobs,
and a 5.7K prompt's logprobs move as far as they do under `max-num-batched-tokens: 1984`); no dtype,
kernel or accumulation width changes.

**Decoders beside a chunk: `prefill-interleave: N`.** A step that carries a chunk takes the
chunk's time, and every sequence decoding beside it waits that long for its next token. With
`prefill-interleave: 2`, after a step that carried a chunk while other sequences were decoding,
the next two steps carry decode rows only and admit nothing, then the next chunk is scheduled. The prompt's time to first token grows by those steps and the
decoders keep their cadence. A lone prefill is not held, nor is the step after a prompt's last
chunk. `0` schedules as before. `/stats` counts the decode-only steps the hold inserted as
`steps_held`, `/metrics` as `radiance:engine_steps_held_total`.

### Planning the next step ahead (guide §4.5)

The step that carries a chunk, and the step that admits a waiting request, are planned before the
step they follow has read back: the engine builds the next step from what the host can already know
(the chunk's extent from the budget and the shares, the admission from the queue) while the card
runs the last one, so their planning is off the waiters' time to first token. An ahead step carries
one continuing chunk or the one a spent hold left over, and one admission; where two prompts want a
chunk in the same step -- they share the step's budget -- the step is built after the commit as
before. Everything a step must have written on the card before its pass is issued with it: the
slots a fresh admission took are zeroed, and a prefix hit's recurrent half is copied into them, when
the step is issued, not at the loop's own point in the next iteration, which comes after that pass.
On the `local` lane (TP2, 2x R9700, one server a run,
`scripts/backlog/run.sh <tag> scripts/backlog/nospec.yaml c1,c8,stall1,stall4`) arrival TTFT was
2.353, 2.560 and 2.389 -> 2.136, 2.150, 2.111 and 2.066 s beside one decoder and 2.477, 2.608 and
2.447 -> 2.345, 2.412, 2.365 and 2.342 s beside four; the mixed steps were ahead
(`engine_steps_ahead_total` 411 -> 414, 415 of 420 and 411 -> 413, 414 of 421, the same 4 and 5
mixed steps) and the hold shortened with the cheaper chunk step (`engine_steps_held_total` 53, 59 ->
36, 39 beside one decoder, 42, 44 -> 35, 39 beside four). `c1` and `c8` were unchanged (71.2 vs
71.4 tok/s, 302.6 vs 302.9) and greedy text was identical, so the gain is the overlap alone. With
the clear and the restore moved to issue time, one more run of the same lane was inside all four
ranges (`c1` 71.6 tok/s, `c8` 305.5, arrival TTFT 2.076 s beside one decoder and 2.367 s beside
four), so the two duties cost nothing where they are now done.

Served default: `prefill-interleave: auto:0.25` (below), so decode-only steps between chunks take about
a quarter of a chunk step's time; `deterministic: true`, KL mode and generators keep 0, and an explicit `N`
or `auto[:SHARE]` is kept as given. `auto:1`, the default before Radiance 2.12, measured on Qwen3.8-Flash-Next (fp8, TP2, MTP 3, 8 sessions
decoding beside 64K prompts): 12.3 -> 40.9 decode tokens/s a session, aggregate prefill 3.7K ->
1.8K tokens/s, time to first token 17 -> 36 s. `prefill-interleave: 0` restores the old schedule.

### Adaptive mixed-step latency and the stager floor (guide §4.5)

**Adaptive mixed-step latency** (`mixed-step-target-ms: N`, default off). A mixed step contains
both prefill rows and at least one decoding sequence. When this flag is set, completed mixed steps
teach a model-agnostic controller an aggregate prefill-row cap. The cap is shared fairly among the
prefills in that step, decode rows are reserved first, and a lone prefill remains unchanged. This
is a soft service-time target, not a request deadline: timing starts when the engine issues the
step and ends after its forward and speculative-drafter work. Queueing, HTTP transport and the
client are outside it, and the legal chunk quantum or the stager floor, fixed decode cost, media
passes or host jitter can make the target unattainable.

The controller starts at one quarter of the model's shared-step capacity, corrects an over-target
representative chunk immediately, and grows cautiously after three clearly under-target samples.
A true prompt tail does not change the learned cap; a checkpoint or fixed busy-chunk boundary does,
because the prompt continues and a lower cap can shorten its next step. A mixed chunk never goes
under the smallest step the prefill stager overlaps (one quantum when the model arms no stager),
since below it every routed layer reads its pooled experts synchronously; a target shorter than one
such step therefore bottoms out at the stager floor and its misses remain visible. Startup
refuses configurations whose token budget or explicit busy cap cannot carry one legal prefill
quantum beside a decode row. When the batch budget cannot carry one quantum for every simultaneous
prefill, equal sharing applies to the requests that fit and the scheduler's priority/arrival order
continues the rest on later steps; startup prints that capacity. Raise the batch budget if every
admitted prefill must progress in every mixed step.

### Slicing a chunk between layers (`chunk-slices`) (guide §4.5)

**Slicing a chunk between layers** (`chunk-slices: MODE`, default off). A mixed step that carries
one prefill chunk can be planned as m sub-steps over layer ranges instead of one pass over the whole
trunk, with the decoding rows between them, so a long chunk no longer holds the other streams still
for its whole duration. `auto` picks m from the measured chunk and decode step times against
`chunk-slice-target-ms` (default 150 ms) and `chunk-slice-cost-pct` (default 10, the share of a
chunk step's time the decodes may wait between two slices); `N` (1-8) sets m itself, capped at the
trunk's layers and at a chunk of at least 128 rows. A sliced pass runs whole and serial, with the
same KV bytes and the same `final_hidden` row as the unsliced one; a checkpoint is taken only at
the group's last sub-step. Only a model whose plugin reports it can run its trunk over a layer
range (`RadArchProbe::slice_layers_ok`) is sliced, so the flag is a no-op until a plugin reports
that; the scheduler logs which of the two applied. `radiance:engine_steps_sliced_total` counts
sliced chunks and `radiance:engine_substeps_total` the sub-steps they issued.

### Draft depth over a block drafter's coupled walk (guide §4.6)

Over a block drafter's coupled walk (a block drafter with `draft-coupling: on`, no tree) the block is
one pass and costs the same whatever the verify carries, so the depth is the **prefix** of the block
the next verify carries. Every law of the block is known before that verify is issued, so there is
no lag: draft j is verified while draft j - 1 is and either j <= `draft-depth-min` or the product of
the walk's largest probabilities up to j (`top`) or of its drawn tokens' probabilities before j
(`path`) is at least `draft-depth-stop`; `draft-depth-lag` does not apply. Exact for the same reason
(the rule reads Q_1 .. Q_j and the path x_1 .. x_{j-1}, never x_j's own mass, never Q_{j+1}, never the
target; `tests/mtp_rrs_test.cpp` drives the real coupled walk with the two controls that fail). The
host waits for the walk's state copy before it issues the next verify (`draft depth adaptive
(block)` at startup). A greedy row has no law and verifies the whole block. `draft-depth-load: on`
picks the prefixes of a step's rows by the same cost model, one block pass counting as one round.

**Several sequences in one step: `draft-depth-load: on`.** The stop rule prices a draft as one stream pays
for it: its verify row and the head round that makes it. With several sequences drafting in one step the
prices part. A round is one pass for every row, a verify row is each row's own, the row that takes the
verify past a kernel tile (more than 16, 32, 48 or 64 query rows) pays for the tile, and a millisecond is
worth more tokens. From `draft-depth-load-from` drafting sequences on (default 5) the load-aware rule
decides the chain instead: round j runs for the rows of largest p that maximise

### The load-aware draft depth (`draft-depth-load`) (guide §4.6)

with p the chance that the row's draft j is accepted, read off the chain's confidence so far, and the rate
the tokens a millisecond the engine makes at that many sequences: a draft is made when it yields more than
the same time does on average. `draft-depth-load-min` rounds (default 2) always run. When the next verify is
issued the host has read one more law of every chain than the rule had, and `draft-depth-load-late: on` (the
default) chooses each row's verified drafts again from those -- draft j by the laws up to its own, never
the one after it -- so a chain that turned unsure after its round was issued costs the round but no verify
row, and the rows are cut back to a tile where the tile costs more than the drafts past it yield. A step
with fewer sequences is decided by the stop rule exactly as without the key, so a single stream is served
bit for bit as the stop rule serves it. `draft-depth-load-from: 1` lets the rule decide a single stream
too: a draft is verified when its acceptance (read off the online table) exceeds the tokens a millisecond
times the row's price, with no threshold to tune. Below five drafting sequences every
`draft-depth-explore`-th step (default 20) verifies the whole chain whatever the tables say, so the
confidence bins the stop rule never reached (drafts 3 to 5 at low confidence) are learnt and not stuck at
the built-in prior; the choice to explore counts steps and reads no draw, so the output law is
unchanged.

### SuffixDecoding (`draft-suffix`) (guide §4.6)

It works with the normal fixed MTP chain, with `draft-depth: adaptive` (the adaptive chain stays within
the head's `num-speculative-tokens` rounds; the suffix window only widens the verify) and with
`draft-verify: traversal` (a suffix row carries no coupled state, so it is a leaf of the walk). It is
refused with `draft-verify: block` (the block verify decides a head chain as a whole), with
`draft-window: adaptive`, and on a block drafter that proposes a tree. Beside a block drafter's chain
(DFlash2, Hy4-flash's DFly2) the verify window stays the block: a `draft-suffix-max` past
`num-speculative-tokens` is cut to it (with a warning) where the plugin says its depth is fixed and
refused otherwise; the drafter's context pass mirrors every row a suffix step verified (DFly2 keeps no
draft cache at all), so a suffix step leaves no hole.

Exactness: the choice reads the committed text and nothing else, never a draw. A suffix step carries no
coupled row (`Request::draft_suffix`): the sampler binds none of the head's staged states to its rows (a
proposal that equals the head's unused draw `x` would otherwise select the coupling by the value of that
draw). Each row is the target's plain draw from `(seed, position)` and the walk follows the proposal iff
the draw equals it, so the sampled law is the target's. Greedy text is not guaranteed to equal the
head-only run's: a suffix step verifies different tokens from the ones the head would have drafted, and on
some models the verify kernels round differently depending on which tokens share the step (SUPPORT known
issues 5 and 8), so where two tokens are nearly tied the text can part. On Qwen3.8-Flash-Next with two
cards (2026-11-22), 2 of 8 short greedy probes parted, at gaps of 0.007-0.21 nat between the two leading
tokens; prompts on which no suffix step ran were bit-identical. Both texts are the model's answer. `BRILLIANCE_EXACT_VERIFY=1` does not remove this: with it, head-only drafting matched decoding without drafts
on 6 of 6 short probes (Qwen3.8-Flash-Next, two cards, 0.3.0, 2026-11-22), but with `draft-suffix: on` 2 of 6
still parted, at gaps of 0.02-0.14 nat; a suffix step's rounding difference is in layers the switch does not cover.
`tests/mtp_rrs_test.cpp` checks the law (chi-square over the first three tokens, alone and mixed with
adaptive-depth steps, under the row-wise and the traversal verify, with a negative control that exposes
the variant in which the coupled rows see the suffix chain), `tests/sched_test.cpp` the selection, the
issue-ahead rule and the head's catch-up, `tests/arch_test.cpp` the issue pattern of a nine-row verify.
The window is bounded by the model's kernels: Flash-Next's fused conv + recurrent update serves at most 8
query rows (a register window), so `draft-suffix-max` is at most 7 there; a larger window makes the first
step fail with `unsupported`. `/metrics` has `radiance:suffix_steps_total`, `suffix_rows_total`,
`suffix_accepted_total` and `suffix_held_ahead_total`.

### Qwen4-35B-A3B: decode and prefill at a near-tie (`docs/QSA.md`)

Qwen4-35B-A3B's attention is upstream's sparse QSA. Below its exactness bound (2,051 visible tokens
on the shipped containers) the selection keeps every key, so the dense and the sparse kernel attend
over the same keys. They still add them in a different order:

- a one-row step (plain decode, a serial draft head's round) runs the sparse row kernel;
- a multi-row step (a prefill chunk, a draft verify, a mixed step) runs the dense kernel.

Each is deterministic, but a hidden state can differ in its last bit between the two. Where the two
leading tokens are nearly tied, greedy decoding after a prefill can then pick the other one. Upstream
documents this as the design of this model family ("Below the bound", `docs/QSA.md`); past the bound
the same holds for a prefill chunk's tiles against the decode kernel. Both texts are the model's
answer. It is not a Windows difference.

What was measured on Windows (2026-12-05, one card, the checked prompts):

- prefill's first choice matched decode's at about 96-97% of positions on Qwen4-35B-A3B, against
  100% on Qwen3.8-27B, which has no QSA;
- greedy text with upstream's eager check (`RADIANCE_DEBUG_QSA_EAGER`, every layer selecting for
  itself) and without it was byte-identical, which is upstream's own invariant;
- each profile repeats its own greedy text exactly, except under `draft-window: adaptive`, whose
  draft depth follows the measured step cost and so changes which steps are verifies. For a
  repeatable greedy check use `qwen4-35b-1card-df2-fixed`, or a copy of a profile with
  `draft-window: fixed`.

So a drafter on against off, or a prompt sent cold against a prefix-cache hit, can part at a
near-tie on this model. Compare outputs of the same profile and the same cache state.
SUPPORT.md lists it among the known issues as explained, not open.

### Reasoning effort words (guide §4.9)

At startup the template is probed with `low`, `medium`, `high`, `xhigh`, `max` and `no_think`, and the ones it
takes are logged and published on `/server_info` as `capabilities.reasoning_efforts` (with the
server's own `none` and `minimal`; `null` when the template takes any word). `none` and `minimal` set
`enable_thinking` false, which is how most templates turn thinking off. A template that does not read
`enable_thinking` and has the two words on its own ladder (found by rendering it at startup, and said
in the log) gets the word as its `reasoning_effort` instead. A template with neither, no `enable_thinking`
and neither word on its ladder (Muse Glimmer 1.5's KTQ and U5 templates), always reasons, and the
startup log says so ("this model always reasons ..."). Every way of asking such a model for no thinking
(`none`, `minimal`, `enable_thinking: false`, Responses `reasoning.effort: none`, Messages
`thinking.type: disabled`) gets the template's lowest level and a thinking budget of 0, unless the
request names a budget of its own. A request with tools gets the lowest level only: closing the
reasoning at once writes the template's closer, which opens the user's channel, and the reply is then
text instead of a tool call (three of three on h650). A request outside the set
gets a 400 with `param: "reasoning_effort"`, `code: "unsupported_value"` and the set in
`error.supported`.

A template that takes `no_think` (Hy4-flash's takes `no_think` and `high` and nothing else, and has no
`enable_thinking`) gets every way of turning thinking off as `reasoning_effort: no_think`: `none`,
`minimal`, `no_think` itself, `enable_thinking: false` (top level or in `chat_template_kwargs`),
`thinking.type: disabled`, `reasoning.enabled: false`. Thinking off wins over a level named beside it,
including the deployment's `reasoning-effort`. `low`, `medium`, `xhigh` and `max` get the 400 above
naming `high` and `no_think`; `reasoning-effort-map: {low: no_think, max: high}` translates them instead.

**`reasoning-effort-map: FROM=TO,...`** rewrites a request's effort before the template sees it, for
clients that send OpenAI's levels. Qwen3.8 has no `high`, so:

### Endpoints (guide §5.1)

| | |
|---|---|
| `POST /v1/chat/completions` | chat, with tools, reasoning and streaming |
| `POST /v1/completions` | raw text completion |
| `POST /v1/embeddings` | needs a model with an embedding head, else 501 |
| `POST /rerank`, `POST /v1/rerank` | query/document relevance, vLLM's and Jina's fields, for a reranking model (§5.6) |
| `POST /v1/images/generations`, `POST /v1/images/edits` | OpenAI's images API; needs an image model (Qwen-Image 2.1), else 501 (§5.6) |
| `POST /v1/systemone` | Decisions over a state: named yes/no, choice and score questions answered as probabilities, nothing generated; LiquidAI's d1, Cloudflare's clef and clef-flash with their joint head on the card, or Convai Innovations' Laya; needs a container converted as one, else 501 (§5.13). `POST /v1/decisions` is the same endpoint under LiteLLM's name |
| `POST /v1/audio/transcriptions` | OpenAI's speech to text, for a model whose plugin transcribes (Qwen3-ASR), else 501 (§5.14) |
| `GET /v1/realtime` (WebSocket) | OpenAI's realtime transcription session: audio streamed in, the words back as they are spoken (§5.14) |
| `POST /v1/audio/speech` | OpenAI's speech API, whole or streamed: speech from a speech model (Breeze-TTS-2, `instructions` describing the voice; drama-3, speakers and direction in the input); songs from a music model (MiniMax-Music3), `input` the lyrics and `instructions` the song; else 501 (§5.15) |
| `GET /v1/audio/speech/stream` (WebSocket) | vLLM-Omni's realtime speech session: text streamed in, each sentence's audio streamed out as soon as the sentence is complete; needs an audio generation model (§5.15) |
| `POST /v1/videos`, `GET /v1/videos[/:id[/content]]`, `DELETE /v1/videos/:id` | OpenAI's video jobs: a video with its soundtrack from a prompt, made in the background and downloaded as MP4; needs a video model (MiniMax-H3), else 501 (§5.16) |
| `POST /generate`, `POST /send`, `GET /status/:uid` | Hunyuan3D-2's API server's routes: a 3-D mesh (GLB, OBJ, PLY or STL) from a picture, at once or in the background; needs a shape model (Hunyuan3D-2), else 501 (§5.17) |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic's Messages API, for Claude Code and the Anthropic SDKs (§5.9, §5.11) |
| `POST /v1/responses`, `POST /v1/responses/input_tokens` | OpenAI's Responses API, for Codex and the OpenAI SDKs' `responses` client (§5.9) |
| `POST /completion`, `/completions`, `POST /infill` | llama-server's native completion and fill-in-the-middle, for llama.vim, llama.vscode and clients of llama-server's own API (§5.9) |
| `GET /v1/models`, `/v1/models/:id` | what is loaded, with `max_model_len` (the context it serves) and `root` (the `model` path) as vLLM reports them, and `capabilities` (the same object `/server_info` reports); `:id` returns the entry itself, as OpenAI's retrieve does |
| `GET /health`, `/v1/health`, `/ping`, `POST /ping` | liveness (with a key, a caller without it gets `{"status": ...}` alone, §6.6; with a `models:` file a `/ping` naming no model answers as `/health` does (with one model, that model's own answer while it is loaded), and Brilliance's `/ping?model=NAME` (or a POST body naming one) as `/health?model=NAME` does: 200 and the model's answer when it is loaded, 503 and its state when it is not, 404 for a name not served; a probe never loads a model, retries a failed load or counts as a use); 503 with `"status": "stuck"` once the device has advanced nothing for a minute. A device stuck for `scheduler.stuck-exit` (60s; `0` never) ends the process (exit status 70, the queues it is stuck on in the log), so a restart policy brings the server back. The exit is armed once the first model has finished loading: a stall during that first load is logged with the queue state and reported by `/health`, and does not end the process |
| `GET /load` | current load |
| `GET /version` | server version |
| `GET /props` | llama-server's props: `n_ctx`, `total_slots`, `modalities`, `model_path`, the chat template and its capabilities, `bos_token`/`eos_token`, and the request defaults under llama-server's names. Keyless, `model_path` and the template source answer the local operator only (§6.6); the capability flags stay open — clients build requests from them |
| `POST /apply-template` | the prompt a chat request renders to, as llama-server returns it |
| `POST /v1/chat/completions/input_tokens` | how many tokens that prompt is |
| `GET /server_info` | the whole configuration of the running engine |
| `GET /diagnostics` | the startup report as JSON: every option and its source, the hardware read again now, the findings (§7.1). Without `server.api-key` it answers only a client on the same machine (§6.6) |
| `GET /metrics` | Prometheus |
| `POST /tokenize`, `POST /detokenize` | vLLM's shape (`prompt` or `messages` in, `prompt` out) and llama-server's (`content` in and out, `with_pieces`) |
| `GET /get_tokenizer_info` | the tokeniser's configuration |
| `POST /reset_prefix_cache` | drop every cached prefix |
| `DELETE /sessions/<label>`, `DELETE /sessions?id=<id>` | forget one stored conversation (§4.8) |
| `GET /` or `/dashboard` | the web dashboard |
| `GET /stats`, `/graph`, `/sessions` | the JSON the dashboard is drawn from |
| `GET /history` | the last hour the process sampled, one sample a second: what the dashboard draws (§6.1) |
| `GET /v1/loras`, `POST /v1/load_lora_adapter`, `POST /v1/unload_lora_adapter`, `POST /v1/loras/validate` | runtime LoRA adapters: list, add, remove, and check a generator's combination (§4.9.1, §4.9.2) |
| `GET\|POST /admin/control-vector` | the deployment's control-vector default (§4.10) |
| `GET\|POST /admin/control-vectors`, `POST\|DELETE /admin/control-vectors/NAME` | with `control-vector-slots`: list, upload, re-tune and delete vectors (§4.10) |
| `GET /admin/fleet`, `POST /admin/models/NAME/{load,park,unload,pin,unpin}`, `POST /admin/reload` | the fleet's state, one model moved, the file read again (§4.0, [MULTIMODEL.md](MULTIMODEL.md)) |

### Response timings (guide §5.10)

```json
"timings": {
  "cache_n": 1024, "prompt_n": 71, "prompt_ms": 284.0,
  "prompt_per_token_ms": 4.0, "prompt_per_second": 250.0,
  "predicted_n": 64, "predicted_ms": 711.0, "preempted_ms": 0.0,
  "predicted_per_token_ms": 11.29, "predicted_per_second": 88.6,
  "draft_n": 78, "draft_n_accepted": 37, "draft_steps": 26,
  "ttft_ms": 297.5, "total_ms": 1008.5
}
```

| field | meaning |
|---|---|
| `prompt_n` | prompt tokens this request computed; tokens the prefix cache supplied are not in it |
| `cache_n` | prompt tokens the prefix cache supplied. `prompt_n + cache_n` is the prompt |
| `prompt_ms` | from the first step the scheduler gave the request to its first token: the prefill. The wait for admission is not in it |
| `prompt_per_second`, `prompt_per_token_ms` | `prompt_n` over `prompt_ms`: the speed of the prefill that ran, not the prompt length over the time to first token |
| `predicted_n` | tokens generated, the same as `usage.completion_tokens` |
| `predicted_ms` | from the first generated token to the last |
| `preempted_ms` | of `predicted_ms`, the time the request spent preempted out of the running batch until re-admitted; `0` if never preempted mid-decode. Not a llama.cpp field |
| `predicted_per_second`, `predicted_per_token_ms` | the `predicted_n − 1` tokens after the first, over `predicted_ms` (the first token is the prefill's product). The same figure as `/metrics`' time per output token; with speculative decoding it counts every token a step accepts |
| `draft_n`, `draft_n_accepted` | speculative tokens proposed for this request and how many were accepted. Present when any were proposed, as in llama.cpp |
| `draft_steps` | the verify steps that carried those drafts; `draft_n / draft_steps` is the request's mean draft depth. Present with `draft_n`. The request's own, since it has left the `/stats` table by the time a client reads it |
| `ttft_ms` | the server's time to first token: from having the whole request body to the first generated token, covering parsing, chat template rendering, tokenising, the wait for admission and the prefill. The time the body took to arrive is not in it, so a client on a slow link can separate the server's share from the network's. Not a llama.cpp field |
| `total_ms` | from the same moment to the last generated token: `ttft_ms + predicted_ms`. Not a llama.cpp field |

### OpenAI and vLLM request fields (guide §5.2)

From upstream pull request #865 (rkcth). The chat and completion endpoints take these fields beside
the ones the guide lists. A request that sends none of them is served as before.

| Field | What it does |
|---|---|
| `min_tokens` | the reply runs at least this many tokens: until then the model's end tokens and the request's `stop_token_ids` are masked out (never to an empty row: where a finished grammar admits only an end token, the end stays). Stop strings still apply. At most `max_tokens` |
| `stop_token_ids` | token ids that end the reply like the model's own end token (`finish_reason: "stop"`), once `min_tokens` is met; at most 256 |
| `structured_outputs` | vLLM's form, one of `json` (a schema), `json_object: true`, `regex`, `choice` (a list of strings) or `grammar` (GBNF) |
| `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar` | vLLM's older spellings of the same |
| `response_format` | on `/v1/completions` too, as on chat |

Only one constraint may be named in a request: `grammar`, `json_schema`, `response_format`, a
`guided_*` field or `structured_outputs`; two give a 400 naming both. A regular expression is
lowered to a grammar (strict Unicode, and an escape the lowering cannot read is refused rather than
guessed); a choice list holds at most 4,096 strings and 1 MiB. On a chat model with a reasoning
block or a message frame, the constraint applies to the answer, after the reasoning; on a plain
format it is the whole reply.

**Fields the server does not know** are ignored, as before, and now named in the response header
`X-Radiance-Ignored-Fields` (also readable by a page whose origin `server.cors-origin` lists).
`server.strict-api: true` (`--strict-api`) refuses them with a 400 naming the field instead.

### Reasoning bounds per effort (guide §4.9)

From upstream pull request #922 (ominiverdi). `reasoning-effort-budgets` gives each effective effort
(after `reasoning-effort-map`) a minimum and a maximum of reasoning tokens:

```yaml
models:
  qwen:
    reasoning-effort-budgets:
      low: {min-tokens: 64, max-tokens: 1024}
      high: {min-tokens: 512, max-tokens: 8192}
```

Before the minimum the sampler masks the reasoning block's close; at the maximum it closes the block,
as `thinking-token-budget` does. A request overrides either bound with
`"reasoning": {"min_tokens": 128, "max_tokens": 2048}`; `thinking_token_budget` and its spellings
still set the maximum. Bounds and the reasoning-token usage breakdown now work with delimiters
such as `</think>` split across up to eight tokens each. The opener only matters when the reply
must write it. The bounds count the body, not the markers; usage includes markers the reply wrote.
An explicit bound without a countable block still returns 400. `/server_info` lists the ranges under
`reasoning_effort_budgets`.

### Grammars that wait for the reasoning to end (`defer-think-grammar`)

From upstream pull request #941 (rkcth). With `defer-think-grammar: on`, a constraint (a JSON schema,
`tool_choice: "required"` or a named tool) stays dormant while the model reasons: no grammar mask is
built for any token inside `<think>...</think>`, only the end tokens are masked, and the grammar
takes over at the token after `</think>`. Upstream's tests check that every mask and every sampled
token match the eager grammar's. It applies only where the generation prompt leaves the reply inside
an open reasoning block whose close is known; anything else keeps the eager grammar, and a caller's
own grammar (`grammar`, `guided_*`, `structured_outputs`) is never deferred. Brilliance also keeps the
eager grammar for a required or named tool call on a format whose reasoning can end at the call's
opener (Qwen's XML calls, Hermes, DeepSeek, Gemma 4). There Brilliance's eager grammar stops the
reasoning at the opener, and the deferred form, written for upstream's grammar, does not mirror that.
In practice the switch speeds up JSON-schema replies (`response_format`) on reasoning models.

**Off by default in Brilliance** (upstream: on). It was checked on `qwen4-35b-1card-df2` (12-07):
- **Without drafting** (`num-speculative-tokens: 0`), every greedy reply with it on matched the reply with it
  off, token for token. Turn it on freely on such a profile.
- **With drafting,** the grammar no longer holds the reasoning back, so the drafter also runs there. Greedy
  replies can then differ where two tokens are nearly tied, as drafted replies already can (SUPPORT.md, known
  issues 5 and 8). The checked tool calls came out the same. Turn it on only with that caveat stated.

### Hermes tool calls

Chat Completions and Messages accept templates that write a call as
`<tool_call>{"name":"read","arguments":{"path":"/a"}}</tool_call>`. The grammar selects a
declared tool and requires a JSON object for its arguments. In a streamed reply the server waits
for the complete envelope before reporting the call, so a partial or malformed object does not
start a tool. Without tools these tags are ordinary text.

We checked streamed and non-streamed Chat Completions with Qwen3-VL-4B-Thinking (bf16, text
only) on one Radeon AI PRO R9700. With the model's own template, both requests returned a structured
call. Sending back the tool result produced a final text answer. This check did not cover Messages.
Reasoning tags that span multiple tokens have only been checked in host tests.

**Reading usage.** If the model goes straight from reasoning to a Hermes call and never writes
`</think>`, `usage.completion_tokens_details.reasoning_tokens` stops before `<tool_call>`.
The call still counts toward `completion_tokens`. If the model quotes a call inside a thought and
then closes the thought, the example and the closing tag count as reasoning.

With automatic tool choice, a reasoning maximum lets a pending Hermes call finish and the model
end its turn. If the model resumes prose, the maximum applies again. The overall output limit
still applies throughout.

### Claude Code with many tools: `tool_reference`, `defer_loading` and `grammar-mask-limit`

Three changes for Claude Code and other clients with large MCP tool sets (GitHub issue #26):

- **Tool search results are served.** Claude Code's ToolSearch answers with a `tool_result` that
  holds `tool_reference` blocks (`{"type": "tool_reference", "tool_name": "..."}`), Anthropic's custom
  tool search shape. Each reference reaches the model as a line naming the tool ("Tool "X" is loaded
  and can now be called."). A reference to a tool the request doesn't carry says so instead of
  being refused (Anthropic's API refuses it): the block stays in the session's history, and a refusal
  would fail every later turn. Other unknown blocks inside a tool result are still refused by name.
- **`defer_loading` is honoured** on `/v1/messages`, as in Anthropic's tool search. A tool marked
  `"defer_loading": true` is not in the prompt's tool list or the tool-call grammar until a
  `tool_reference` in the conversation names it; from then on it is in both, so the model can call it
  on the turn after the search. Tools without the flag (or with `false`) are offered as before, and a
  client that never sends it sees no change.
  - Loaded tools follow the others, in the order they were first referenced, so a newly loaded tool
    only lengthens the end of the tool list. The prompt cache still reuses everything before that
    point, but the conversation after it is read again once, on the turn after each search that loads
    something new. (Anthropic expands a reference where it stands in the conversation instead; here
    the tool list is where the chat template and the grammar read tools from.)
  - Every tool deferred is refused with a 400, as Anthropic refuses it: at least one tool, normally the
    search tool, must stay loaded.
  - A forced `tool_choice` (`{"type": "tool", "name": ...}`) naming a deferred tool loads it.
  - On a model whose reply format has a tool-call grammar (Qwen, for example), a deferred tool cannot be
    called before a reference names it: the grammar holds only loaded tools. MiniCPM5's format has no
    tool-call grammar, so there the tool is only kept out of the prompt: if the model calls it anyway (it
    can know the name from the conversation), the call comes back like a call to any tool the request
    doesn't offer (seen on MiniCPM5-2B, 12-13).
  - OpenAI's APIs are unaffected. Chat Completions has no such field. The Responses API's
    `defer_loading` works together with its `tool_search` tool, which this server refuses, so a
    Responses function tool is always offered.
  - Measured host-only (12-13) on Qwen4-35B's vocabulary, a Claude Code-shaped request of 301 tools:
    ToolSearch, 20 plain tools, and 280 MCP-style tools with `oneOf` schemas:

    | The 280 MCP tools | Tools offered | Masks | Prompt |
    |---|---|---|---|
    | not deferred | 301 | over 64 MiB: refused | |
    | deferred, none referenced yet | 21 | 2.2 MiB | 2,800 tokens |
    | deferred, 5 referenced | 26 | 4.6 MiB | 4,881 tokens |
    | deferred, 50 referenced | 71 | 14.8 MiB | 21,375 tokens |
- **The tool grammar's mask limit is a setting.** A tool-calling request's grammar has its token masks
  precomputed, and upstream caps them at 64 MiB. Measured on Qwen4-35B's vocabulary (12-13, host
  only) with MCP-style tools that use `oneOf` schemas, each tool adds about 0.26 MiB:

  | Tools | Masks | Compile | Compile's peak host memory |
  |---|---|---|---|
  | 15 | 6.6 MiB | 0.4 s | +50 MiB |
  | 100 | 28 MiB | 1.2 s | +140 MiB |
  | 200 | 54 MiB | 2.0 s | +240 MiB |
  | 300 | 79 MiB | 3.4 s | +340 MiB |
  | 300, one with a 180 KB schema | 140 MiB | 5.5 s | +550 MiB |
  | 300, two with 180 KB schemas | 201 MiB | 4.9 s | +720 MiB |

  Past the limit the request gets a 400 naming `grammar-mask-limit`. Raise it in the profile, up to
  256 (`grammar-mask-limit: 160` covers every row above but the last). The ceiling is 256 because the
  compile's own work bound refuses at about 265 MiB whatever this setting says, and the JSON Schema
  converter's rule budget stops larger tool sets before that (800 such tools are refused there). Each
  distinct tool set compiles once and is then cached; above the default the cache may hold twice the
  limit, so a large grammar isn't evicted by the next small one. The limit is process-wide: in a fleet
  the largest value a model sets applies. Each such tool also costs about 370 prompt tokens (300 tools
  are about 111K tokens), so keeping Claude Code's tool search on, with its MCP tools deferred, stays
  the lighter choice: the default limit then holds.

### Restoring from the host tier without stalling (`tier-restore`)

From upstream pull request #863 (rkcth). With `prefix-cache-mib`, a finished conversation's KV moves to
host memory and comes back when the conversation returns.
- **`tier-restore: sync` (default):** the step that reads the returning conversation waits for its copy,
  and the requests already decoding wait with it.
- **`tier-restore: async`:** the returning request waits alone. Requests already in VRAM go on decoding,
  and it is admitted on the first step after every card's copy has landed. Another request with the same
  prefix waits behind it rather than prefilling past it, and a request cancelled mid-copy is cleaned up.
  It is not used on a handoff prefill end (`handoff-pool-mib`, `handoff-p2p-mib`), whose export thread
  shares the copy streams.

Outputs are the same either way. Only the order in which waiting requests reach the card changes.
It has not been measured on Windows yet.

### The dashboard: drafts by request (guide §6.1)

For a Desktop-managed server, use **Local Models → Open live monitor** to open the Fleet page
on loopback. **Loopback monitor access** explains how to authenticate. The Fleet model page
includes **Engine Sandbox** for quick requests. The Desktop app's **Sandbox** manages Goose chats
and their history. [Desktop guide](../win/DASHBOARD.md#load-a-model)

**Drafts by request**: each row of the request table (`requests` on `/stats`) carries
`draft`, the drafts standing for its next step, and `draft_steps`, `draft_tokens` and
`draft_accepted`, the verify steps that carried drafts for it, the drafts they carried and the drafts
they accepted, since it arrived (kept across a preemption). Their growth between two reads, over the
steps, is the request's drafts and accepted drafts a step: under `--draft-depth adaptive`, its mean
depth over that time. `draft` alone is one step's. `draft_ceiling` on `/stats` is the deepest chain
the latest step with a drafting row allowed: the head's depth after `--draft-depth-max`, 0 before the
first such step and under a block drafter (DFly2), which never begins a serial chain. A finished
request is gone from the table; its totals are `draft_n`, `draft_n_accepted` and `draft_steps` in the
response's `timings` (§5).

**Steps not issued ahead** (`steps_ahead`, `steps_ahead_refused` on `/stats`): the engine builds the
next step while this one runs, and `steps_ahead` counts the steps built that way. Each time it does
not, `steps_ahead_refused` adds one under the reason of the scheduler's first refusal: `waiting` (the
queue head cannot be admitted yet: a prefill room gate, no card or slot, an encode owed), `held`
(`--prefill-interleave` or `--mixed-step-target` left the step to the commit, or the step's own
shares held a chunk back), `mid_prompt` (a second prompt chunk wants the step, or the next step
would carry a prefill row with no decode row beside it), `grammar` (a grammar that cannot rewind
decides at the commit), `suffix_hot` (`--draft-suffix`: the history ended in a recurring pattern),
`ends_every` (the step in flight likely ends every request it carries, or brings a scored row to its
last token) and `kv` (the context limit, the KV pool, or a snapshot the store dropped). `steps_ahead`
plus the seven is every step the engine offered to issue ahead, so a gap between `steps` and
`steps_ahead` is explained here.

### The JSON behind it: expert residency (guide §6.2)

**Expert residency on `/stats`** (`experts`, present where experts move between tiers): `routed` is
the experts the router picked, `routed_res` how many of them were resident in VRAM when picked, so
`routed_res / routed` is the hit rate of the traffic (residency alone describes the plan, not the
traffic); the rest were read in place across the link. `layer_routed` and `layer_missed` give the same
counts per routed layer (rank 0). `promotions` and `demotions` count the moves; `distinct_promoted` the
units ever promoted. `readmits` counts promotions of a unit that was demoted at *any* earlier time
(cumulative over the server's life), so it grows slowly even without thrash. `readmit_16`,
`readmit_128` and `readmit_1024` count the re-promotions proper: a unit promoted again within 16, 128
or 1024 heat steps of its own demotion (nested: every `readmit_16` is also in the other two).
`heat_steps` is that step count, the unit of the windows. A high `readmit_128 / promotions` means the
heat guards ping-pong units. `early_published`, `paced_units`, `paced_marks` and `paced_late` describe
expert streaming (a promotion published before the next pass; promotion copies spread over a pass's
routed layers, `RADIANCE_XS_PACE`: -1 spread, N per layer, 0 off; default spread without a drafter,
off with one; `RADIANCE_XS_EARLY_PUBLISH=0` restores the old order). The heat engine's parameters can be
set for A/B runs with `RADIANCE_HEAT_DECAY`, `_HYSTERESIS`, `_MIN_GAIN`, `_CREDIT_CAP` and `_MOVES`;
the startup log says what is in force. `RADIANCE_ROUTE_TRACE=<file>` records rank 0's routing for
`rad-heat-replay`, whose `--layer-min N` replays the trace with every layer held at N resident units
(the thin layers raised at the start from the layers above N, so the slab does not grow, clamped to
what the slab can hold; a swap whose demotion would take a layer under N is abandoned) and prints
what the floor costs the hit rate. The exit report's `mover:` line counts promotions, demotions and
prefetches, and a `stager:` line follows it whenever the prefill stager ran: the routed layers, the
units it staged and their bytes, the copies, and the units no buffer had room for (read in place).

`/server_info` reports what a running process serves: the model, the cards, the KV cache, the draft
depth and the wire, as the startup log does.

### Security: the API key (guide §6.6)

With a key, every request must carry `Authorization: Bearer KEY` (or Anthropic's `X-Api-Key: KEY`)
or it is answered 401, `/tokenize` and `/server_info` included. Exempt are `/health`, `/v1/health` and
`/ping`, because load balancers cannot send a bearer token, and the dashboard page (`/`,
`/dashboard`), which holds no data: on a 401 it asks for the key, keeps it in the browser's storage
and sends it on every data fetch. Brilliance also exempts its terms-of-use pages (`/terms`,
`/terms/licenses` and each licence under it): the people a server's terms bind must be able to read
them before they have a key. Brilliance: a caller without the key (or with a wrong one) reads only
the liveness there -- `{"status": ...}` with the code a key holder gets (200, or 503 while a required
model loads or the device is stuck) -- and none of the detail: no model names or states, no `in_flight`
or `queue_cap`, no `stuck_s`, and no failed model's load reason. `/health?model=NAME` and
`/ping?model=NAME` answer it the same way: that model's status and code, nothing else. The key holder
reads the whole answer. Neither probe loads a model: a model that is cold, parked or failed is
reported as it is (503 and its state), so a caller without the key cannot make the server load one or
move another off the cards. Upstream forwards `/ping` as a request for work, which wakes the model it
names. The exemption follows those paths' methods -- reads, plus the
`POST /ping` of the health-check convention -- so it cannot follow a method no route answers.
An empty `server.api-key` value is a startup error: it would guard nothing.

### Security: the fleet's routes and open answers (guide §6.6)

The fleet's own routes follow the same rule: `GET /admin/fleet`, the fleet's `GET /history` (without
`model`), `POST /admin/models/NAME/{load,park,unload,pin,unpin}` (the dashboard Sandbox's Start and
Stop) and `POST /admin/reload`. So do the paths of this machine in otherwise open answers: `root` in
`/v1/models`, `model_path` and the template source in `/props`, and `engine.container` in
`/server_info`, which a stranger gets as the file name alone. A stranger's request to a guarded route
for a model that is not open answers 409 and does not load the model just to refuse it.

**Operator access with keyless inference.** Set `server.operator-key-env: NAME` to read the
operator key from an environment variable. Send it as `Authorization: Bearer KEY` or
`X-Api-Key: KEY`. Inference and ordinary telemetry remain open. Guarded reads and changes
require credentials even on loopback. Without either key, admin requests receive HTTP 403
and public responses omit private paths. The explicit trusted-LAN dashboard setting can
open read-only status routes. It never permits changes. An operator key alongside an API
key is a startup error because the API key already opens every route.

**Pages on another origin.** A browser lets any website send requests to this machine. A keyless server
answers its own pages, and refuses a request whose `Origin` is another site's with a 403 before reading
its body, a plain form or `text/plain` POST included. To let a web application use the server from the
browser, list its origin exactly as the browser sends it:

```yaml
server:
  cors-origin: [http://127.0.0.1:3000, https://app.example]
```

Those origins get CORS headers naming them, never `*`. A listed origin may infer and read the open
telemetry; it is not the operator. A WebSocket from its pages also needs an API key. With an API key the key decides, and only listed origins get the
headers a browser needs to show a page the answer. A WebSocket from an unlisted origin is refused with a
key or without. Programs that are no browser send no `Origin` and need no setting. `null`, which a
sandboxed frame or a `file://` page sends, cannot be listed.

**One key, every role.** The API key is a single shared secret, not an identity. Whoever holds it is the
operator, from any address and with any `Host`: it opens inference and every route the paragraphs above
keep for the machine itself, the fleet's admin and the file paths included. There is no lower-privileged
inference key. Give it only to clients you would let unload your models and read the host report; a
client that should only infer needs a proxy in front that passes the inference paths alone.

**Serving beyond loopback.** The engine defaults to `http://127.0.0.1:8000`. Set `server.host` to
`0.0.0.0` for every IPv4 interface or to a specific network address. On Windows, `serve.ps1 -Listen`
overrides the profile's address. `radiance --config FILE --check` and `serve.ps1 <profile> -Check`
show the resolved host and its source without serving.

**What a keyless listener gives everyone who reaches it.** A keyless listener beyond loopback logs a
startup warning about inference, model loads, operational telemetry and dashboard access. Anyone who
can open the port gets:

- inference on every configured model, under the fleet's ordinary rules: a request for a cold or parked
  model loads it, moving others off their cards unless they are held or pinned;
- the operational telemetry: `/metrics`, `/stats`, `/sessions`, `/server_info`, `/props`, `/load`,
  `/version`, `/graph`, each model's `/history?model=` and `/v1/models` -- request counts and rates, live
  request ids, cache, KV and session sizes, memory and card figures, request defaults, model names and
  states (also in `/health`). A failed model's load reason (it can name paths, fetch errors, cards and
  other models) answers the machine itself only, under the rule above: `/v1/models`' `error`,
  `/health?model=` and the refusal of a request for that model tell a stranger only that it failed;
- the dashboard's view built from those: each model's pages and the Sandbox chat, with Start and Stop off.

The firewall is then the access control: open the port to the networks whose every host may do all of
that, and to no public network.

**Behind a proxy.** Use TLS and forward the original Host and Origin. Set
`server.cors-origin` for allowed cross-origin browser clients. A loopback hop grants no
operator privileges, even when the proxy removes forwarding headers. Configure
`server.trusted-proxy` only for log attribution.

Behind a reverse proxy every socket arrives as the proxy, and every log line names it instead of
the caller. `server.trusted-proxy: 127.0.0.0/8` (a list for several; a numeric network with a prefix, like
`::1/128`) vouches for those networks: a request whose socket belongs to a vouched network is
attributed to the client it names, reading `X-Forwarded-For` from the right and skipping vouched
hops. The first address no vouched network covers is the caller, a chain of only vouched hops
ends at its leftmost, and anything else falls back to the socket. Attribution is not authority:
the guards above read the socket and never the named address, so a proxy on loopback hands the
loopback-only routes to none of its clients; it only puts their addresses in the log where the
proxy's would stand. An `X-Forwarded-For` from an unvouched socket is never read: the header
says nothing until the machine sending it has been named. (This is why the server parses the
header itself rather than arming the HTTP library's own trusted-proxy support: that support
rewrites the very address the handlers read as the socket peer, so one over-broad vouched
network would move the guard, not just the log line.)

### The startup report (guide §7.1)

- **CONFIGURATION**: the options not at their default, with the value in force and its source
  (the YAML path that set it, such as `models.m.max-num-seqs`, an environment variable, or `auto`),
  then a count of the options at their default; `server.log: debug` lists every option
  `radiance --help` lists, and `/diagnostics` always carries every one. An
  `auto` line carries the reason
  under it: the drafter's depth, where the embedding and n-gram table went, the VRAM split, the
  placement strategy, each sampler default and the file it came from. `server.api-key` shows only `set` or
  `not set`.
- **ENVIRONMENT** names the `RADIANCE_*` variables that are set (§8), never their values.
- **DERIVED** shows what startup worked out that no single option states: the VRAM split with the
  budget report under it, the weights by tier, the KV cache, and the kernel libraries selection used,
  with the attention rows by name.
- **HARDWARE** reads the machine from `/proc` and `/sys` (the same files inside the image): CPU, RAM,
  swap, kernel, container, cgroup (the tightest limit up to the root) and memlock limits, transparent
  huge pages, the IOMMU mode from the cards' groups, `ttm.pages_limit` and `cwsr_enable`. Each display
  device gets its gfx target, VRAM and BAR; its PCIe link at every hop up to the root port (a card
  with an on-board switch reports full speed whatever the slot does); its PCIe power levels; its power
  cap against default and maximum; any voltage offset; and its runtime power management.
  Brilliance adds what each serving card's host link carries, measured: before anything is placed
  on the cards, startup times a 32 MiB copy each way between pinned host memory and each card, one
  card at a time, and logs `link: rank 1 (bus 9) host->card 25.3 GB/s, card->host 24.8 GB/s`. On
  Windows every card reports the slot's width and generation ("Gen5 x16") whatever it was trained
  to, so this is the figure that shows a slow link. With two or more cards, a card carrying under
  half the fastest card's figure (its slower direction) is a warning in FINDINGS: prefill and every
  step that crosses the cards run at that card's pace, and the usual causes are a riser, a slot
  wired through the chipset, or a link trained narrower or at a lower generation. It takes about 20
  to 40 ms a card; `link-probe: off` (or `BRILLIANCE_MODEL_LINK_PROBE=off`) measures and prints
  nothing. Under process-per-card each rank times its own card in turn and rank 0's log carries the
  comparison. Nothing is kept or sent anywhere.
- **FINDINGS** lists warnings, then notes. Each says what was seen, what it costs, and the fix. Every
  warning is also printed as a `W` line of its own. The warning count on its first line also counts
  the `W` lines startup logged before the report, and says how many those are:
  `FINDINGS -- 4 warnings (4 logged above as W lines, 0 listed below), 2 notes`.

Before the report the bring-up logs one `startup: <phase> in <x.x> s (at <y.y> s)` line per phase:
`declare` (with `arena levels` in it), `plan` (with `host pool pin` in it), `weights` (the one pass
over the container, which the Engram table copies run beside), `kv`, `contexts`, `settle` and
`ready`, where `in` is the phase's own duration and `at` the seconds since the engine started; each
n-gram table's line gives that table's own fill duration (`filled beside the container pass`) and
the container-pass line its own, both taking only the `(at <y.y> s)` suffix. The tables start
reading as the pass meets them and are joined after it, so the phase is the longer of the pass and
the tables rather than their sum.

### Messages and what they mean (guide §7.2)

| Message | Meaning | Action |
|---|---|---|
| `N declared op(s) resolve only to a reference implementation (libref)` and the engine exits | No kernel library covers those ops on this card (§2) | Install a library that covers them, or accept the cost with `server.debug-accept-reference-kernels`. The named ops are what a new library must implement |
| `incompatible configuration: ...` and `radiance does not start on a configuration it does not support` | A machine setting known to break radiance (§1.1) | Make the change the line names (`Fix:`) |
| `DID NOT FIT` in the placement plan, naming a weight class, or `KV group '...': ... did not fit the KV pool` | The split left one side too little. A routed expert cannot be served from the file tier, so it has nowhere else to go | If weights did not fit: add or raise `host-pool-mib`, or lower `max-model-len` or `max-num-seqs`. If a KV group did not fit: `kv-cache-dtype: i8`, or a larger `host-pool-mib` (RAM permitting), which takes experts off the card. The plan report names which, by class, with the shortfall |
| `this kernel's amdgpu interface is 3.N ... a map here would never return` | The HIP 7.16 (ROCm 10.1) runtime waits for the kernel to finish every virtual-memory map on a page-table timeline, which amdgpu signals only from interface 3.64 (Linux 6.16) on; an older kernel never signals it, so the card runs without virtual memory management: the KV cache holds its whole carve and lends nothing to the experts (§4.3) | A 6.16 or later kernel, or an amdgpu-dkms driver of interface 3.64 or later |
| `chat is 501` in the `serving on` line | The container carries no chat template | Re-convert with `--tokenizer`, and check that a `chat_template.jinja` sits beside `tokenizer_config.json` in the checkpoint. Meanwhile use `/v1/completions` |
| `does not read '<weight>' encoded <encoding>` at startup | No loaded kernel takes that weight's encoding for the op that reads it | Convert with a recipe that writes an encoding a loaded kernel reads, or load the library that reads it |
| Prefix hit rate 0% and every turn re-prefills | The KV pool cannot hold the live sessions, so the cache evicts what the next turn wanted | The cache already has everything the experts can spare: a larger `host-pool-mib` (RAM permitting), `kv-cache-dtype: i8` (§4.4), or fewer or shorter sessions (§4.3) |
| The server dies with no log line, on a request it had been serving fine | A kernel's first launch could not load its code object for lack of VRAM; HIP faults inside the launch instead of returning an error | Set `memory.gpu-headroom-mib` to the value the startup warning names (§4.3). `coredumpctl info` names the kernel; `AMD_LOG_LEVEL=1` prints `HSA_STATUS_ERROR_OUT_OF_RESOURCES` just above the fault |
| KV in VRAM stays high with one session and nothing moves | The host tier is off: it is sized, and without a size nothing is copied | Pass `prefix-cache-mib: N` |
| `out of memory` / `the carve reserved N of address space and the card would not back it` | Something else is holding VRAM | Check with `rocm-smi` and stop the other process. The budget is stated before allocation, so the log says what it asked for |
| `pool allocation refused` with `backing allocation of … refused` on the second card, after the first card's pools succeeded | The VRAM budget is measured before any rank allocates, so a card that refuses its weights pool lost that memory to another process in between (the next line says how much is free now). A refused `host_pool` is pinned memory: every rank pins its own `host-pool-mib` (twice at `tp: 2`), and the amdgpu driver caps what all processes together pin at RAM less 1/64 and 1.5 GiB. It is locked user memory, which `ttm.pages_limit` does not count | Stop the other process (`rocm-smi --showpids`). For the host pool, keep `tp` × `host-pool-mib` under both the cap and the available RAM the refusal names. `amdgpu.no_system_mem_limit=1` lifts the driver's cap, but not the RAM |
| Windows: `pool allocation refused` and then `card N has … free now, room for the … refused, so the card is not what refused it` | WDDM charges a process's VRAM to its commit, as it does pinned memory, so a pool can be refused with room on the card. A Windows job object that limits the process's committed memory is the usual cause (a wrapper, sandbox or service manager that starts radiance with one); the line names the limit, and startup logs it beside the pin limit. Without a job limit, commit itself (RAM plus page file) ran short | Raise or remove the job's memory limit: it must cover every rank's VRAM and the pinned memory together, about 85 GiB for `flashnext-2card`. A start whose pools pass the limit is refused before any is allocated, naming the figure. Otherwise enlarge the page file |
| Windows: `the driver has … left to give on it` and `Raise memory.gpu-headroom-mib by at least N MiB` | VRAM went from the card after the budget read it: another process, or a card that also drives a display. The plan gives every card the same KV split, sized from the card with the least room after its reserve | With several cards, raise only that card's reserve by the figure named: `memory.card-headroom-mib: {CARD: MiB}` (CARD as the error names it); under `expert_tiered` the other cards keep their room for resident experts (§4.3, "One card busier than the others"). With one card, raise `memory.gpu-headroom-mib` by the figure, rather than setting `gpu-memory-mib`. Or move the desktop to another GPU. A `plan-only: true` start shows the split without loading |
| `host_pool: backing allocation of … refused: rad_dev_alloc(…): locking piece K of N`, and `failed to pin userptr` in `journalctl -k` | The IOMMU would not DMA-map one piece of the pinned host pool. Pinned host memory is locked in pieces of at most 1 GiB because an Intel VT-d host in scalable mode can refuse a single pin above about 2.5 GiB; a failing piece means this machine refuses smaller pins still, or a total its IOMMU will not map | Keep IOMMU translation on: `iommu=pt` lets every pin through, but on such a host it can also remove peer access between the cards, moving every all-reduce onto the slower host-memory path. Report the kernel version, the IOMMU mode and the refusal line |
| `device: a synchronisation has seen no queue advance for 5 s; the queues:` with the packet each queue is on, then `device: no queue has advanced`, then `HW Exception … GPU Hang` and a reset in `journalctl -k` (`MES failed to respond to msg=REMOVE_QUEUE`, `MODE1 reset`) | The card stopped running the queue; the kernel named is where it stopped, not necessarily why. The driver resets the whole card, VRAM included, and the engine is aborted. The usual cause is compute wave save/restore being off: the driver evicts a process's queues whenever host memory the card maps moves under memory pressure, and with `cwsr_enable=0` it cannot preempt a running queue, so the eviction waits on a queue that never drains. Clock instability (a voltage offset) is the other cause seen on R9700s. A wait that is only long (a deep prefill, a video's denoising pass) reports nothing while any queue advances | `cat /sys/module/amdgpu/parameters/cwsr_enable` must print `1` (the startup report warns when it is `0`); set `amdgpu.cwsr_enable=1`, rebuild the initramfs and reboot. Remove any `OD_VDDGFX_OFFSET` (`pp_od_clk_voltage`). A reset restores the power cap, fan curve and voltage offset to firmware defaults; re-apply them before every start. Keep the devcoredump under `/sys/class/drm/card*/device/devcoredump/data`, which a reboot loses. `docker inspect` shows exit code 0 for a container Docker already restarted, whatever ended the old process |
| `--draft-model is not implemented` | The file sets `draft-model`; the engine loads its drafter from the container | `rad-convert --draft-model DIR` at conversion time |
| `context_length_exceeded` on a request | The prompt alone does not fit the context. `max_tokens` is clamped rather than refused, so this fires only when there is no room left to generate | Shorten the prompt by the number of tokens the message names, or raise `max-model-len` if the model allows it |
| `models.m.foo is not a key (did you mean ...?)` and the engine exits | An unknown key is an error, so a typo in a budget key cannot silently change the plan | Check `radiance --help` |
| `radiance takes its settings from a YAML file` followed by a YAML document, and the engine exits | The server was started with command-line flags; it reads only a YAML file (§4.0) | Save the printed YAML as a file and start with `radiance --config FILE` |
| Empty `content` and `finish_reason: "length"` on short chat turns | The reasoning spent all of `max_tokens` inside `<think>`; `usage.completion_tokens_details.reasoning_tokens` equals `completion_tokens`. Qwen3.8's default `reasoning_effort` is `xhigh` | `reasoning-effort: medium`, or `"reasoning_effort": "none"` per request; or cap the reasoning with `thinking_token_budget` / `thinking-token-budget` below `max_tokens` |
| `401` with `invalid api key` | The server was started with `server.api-key` | Send `Authorization: Bearer KEY` (§6.6) |

## The fleet (`docs/MULTIMODEL.md` through 2.4.0)

### Fleet-wide routes: `/health` and `/ping` (MULTIMODEL §5.4)

- `/v1/models` lists every entry and alias with `state` (`resident`, `loading`, `closing`, `parked`,
  `cold`, `failed`), `kind`, `tp`, `cards`, and its adapters as `base:adapter` children. A virtual
  id (§8.5) is listed too: its entry keeps the asked id and adds `virtual: true`, `routes_to` and
  the routed member's `state` in place of the engine fields a real model reports (a `GET` of a
  virtual id whose member is resident reads that member's own entry, engine fields and all, with
  the markers added). `/admin/fleet` adds `waiting` for a model that waits for room (§8.1); a
  virtual id appears there reported through its routed member.
- `/health` is the process (200 once the front listens); `/health?model=NAME` is that model, and
  for a virtual id it answers through the routed member with the asked id under `via`.
  Brilliance: so is `/ping` naming no model (GET or POST) in a process of several models, where it
  used to answer 400. With one model it is that model's own answer while the model is open, and the
  process `/health` answer while it is cold or parked, so a model waiting for its first request is not
  reported down and is not loaded by the probe. `/ping` naming a model
  (query, form field or body) is `/health?model=` for it: the state the fleet is in, never a load
  (upstream forwards it as a request, which wakes a cold model). Neither probe retries a failed load
  or counts as a use of the model, so probing keeps no model from going idle. A failed model's reason
  (`error`) answers the operator only (GUIDE §6.6), and with `server.api-key` a caller without the
  key reads `{"status": ...}` alone.
- `/metrics` carries a `model` label on every per-model series, plus fleet series: per-card
  committed fixed/flex bytes, parked bytes, loads, parks, evictions and their durations.
- `/stats`, `/sessions` and the dashboard take `?model=`; the dashboard grows a fleet page.
- `/admin/models/NAME/{load,park,unload,pin,unpin}`, `/admin/reload`. The commands address
  members: a virtual id is refused with its member list (§8.5).

### Hot reload: warm keys (MULTIMODEL §10)

- unchanged (same normalised key set): untouched;
- changed only in request defaults and limits: applied in place to its `ModelFront`;
- Brilliance: changed only in warm keys (`fleet::warm_key`: the `draft-depth` rule and its `-load`
  keys, `draft-suffix` and its tuning, `max-num-seqs` at or below the loaded value) on a resident
  model: retuned in place at the engine's next idle point, weights resident (`Engine::retune`). The log
  says `retuned warm`. A value past what the load sized falls through to the next case.
  `POST /admin/reload?warm=only` refuses (409, nothing changed) a file that would unload any model.
  The answer's `models` says per model what was `retuned`, `reloaded`, `added` or `removed`;
- changed otherwise: drained, unloaded, and re-registered as cold (loaded on the next request, or at
  once if pinned);
- removed: drained and unloaded; its name answers 404;
- added: registered cold.

## Tools (`docs/TOOLS.md` through 2.4.0)

### `rad-convert --skeleton`

```
      --skeleton       write the structure of the container (header, tables, vocab, template) with every
                       weight's planes left as holes: a sparse file of the real size that declares but holds
                       no weights, and reads none of the checkpoint's data (declare checks at real geometry)
```
