# DeepSeek V4.1 Flash on Windows: the placement contract

`arch/deepseek41` is upstream Radiance's port (baKon's, in radiance 2.3.0: the text graph, the
vision tower, the IQ1_S / IQ2_XXS containers, llama.cpp's blocks for the linears and experts, the
DSpark drafter). Brilliance's own adaptation of the earlier PR #266 tree, which this file used to
describe, was replaced by it in the merge of upstream's main at 855c1b07. What stays Brilliance's is how the model is placed on Windows cards and host memory.

For current 1214 profiles, see [Windows placement and measurements](../../win/SUPPORT.md#deepseek-v41-flash-1214-iqr-v4-u2fast).
The 1214 program is upstream 2.13.0's. At two and four cards, a file whose layers are all trellis experts with an even count at every
rate also takes Brilliance's fused steps and its expert order, which deals each rate's experts to the cards in pairs by heat. Any other
1214 file runs upstream's program.
The 1017 layouts below are historical and predate the 1214 DSpark recommendation.

## Historical 1017 container

bakon3's `DeepSeek-V4.1-Flash-1017-uncensored-rad/deepseek-v4.1-flash-1017-uncensored.rad`: a
269,650,269,832-byte RAD2 file, architecture `deepseek41`, IQ1_S and IQ2_XXS routed experts, Q6_K /
Q5_K / Q8_0 / BF16 attention and shared experts, an IQ4_NL Engram table. 40 trunk layers, 384
routed experts a layer at top 6, one shared expert, four mHC streams. The profiles serve text with
the drafter off (`num-speculative-tokens: 0`), a bf16 KV cache and exact collectives.

## Placement on Windows

- **TP4** (`deepseek41-4card`, buses 3, 9, 6, 32): every routed expert on the cards (96 a rank),
  no expert file reads after startup.
- **TP2** (`deepseek41-2card`, buses 3, 9): two cards cannot hold the experts. Each rank keeps what
  fits on its card, then in its share of a pinned host pool (`host-pool-mib`), then in a bounded
  store of ordinary host RAM (`expert-ram-mib`, repacked from the file's planes once at load, not
  pinned), and reads the rest from the file (`weights-disk-tier`). The RAM store and the file tier's
  relayout-on-read are Brilliance's (`--weights-file-relayout`, `Mover::read_relaid`,
  `place/host_admit.h`); upstream's `PlannerInput::file_relayout` switch takes the same path.
- The routed block's `expert_counts` buffer is persistent (Brilliance, on upstream's port): the file
  stager reads a layer's counts at its trigger, and a transient buffer made it read every routed
  layer whole.
- The Engram table stays in the container's file mapping (`ngram-placement: disk`); each step reads
  the rows it needs.

## Guards

The process pin limit is computed from the live DXGI budget and the number of visible cards; it is
never raised (`BRILLIANCE_PIN_LIMIT_GIB` stays unset). With `host-pool-mib` or `expert-ram-mib` set,
the host admission refuses a plan before any pool is pinned when the pools would pass the pin limit
or the projected peak would leave less than 6 GiB of physical memory available (24 GiB before
2026-11-30), and checks again before the RAM store is filled. `plan-only: true` plans every rank,
runs the admission, prints both and stops before allocating a pool or reading a weight.

## Capacity sketch (the short profile: one sequence, 4,096 context, 512 prefill rows)

The profiles take 32,768 tokens since v2026.12.13. The KV cache costs 3.12 KiB a token a card (bf16), so
that adds about 90-150 MiB a card; the plan's own report gives the live figures.

| Input | TP4 | TP2 |
|---|---:|---:|
| Compact routed experts per rank | 26.829 GiB | 53.657 GiB |
| Configured pinned pool, model total | 16 GiB | 40 GiB |
| Ordinary packed host expert store | 0 | up to 24 GiB |
| Illustrative additional physical peak, including 8 GiB miscellaneous | 28 GiB | 76 GiB |

The measured compact expert payload is 115,228,016,640 bytes across all ranks. Live per-rank
capacity, deferred allocations and peak host memory decide whether a real run starts; the plan's
own report is the authority.
