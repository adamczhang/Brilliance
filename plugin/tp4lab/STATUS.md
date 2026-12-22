# tp4lab status

**Works at one setting (2026-12-20).** The NemoChonk Flash 422B IQ3R-S container answered five of five checks
correctly on four R9700s. The profile stays experimental.

## What is proven

One load on 2026-12-20, with the router fix described below and the settings of
`win/profiles/experimental/nemochonk-flash-iq3r-4card.yaml`: four cards in one process, one session, 16,384
tokens, BF16 KV, drafting off, 12 GiB pinned pool, 16 GiB of ordinary RAM for experts, drive tier on. The run
reserved 3 GiB instead of 1.5 GiB on one card, which is its only difference from that profile.

| Check | Answer |
|---|---|
| Capital of France, greedy | "Paris" |
| 17 times 6, greedy, streamed | "102" |
| A colour of the rainbow, sampled | "Red" |
| Weather tool, Oslo, 3 days | The right call, then a correct summary of its result |
| One fact in a 580-token prompt, greedy | "In the blue teapot." |

Ready in 26.3 s. Peak VRAM 29.59 GiB on three cards and 28.10 GiB on the card with the larger reserve. Lowest
available RAM 66.65 GiB. No memory guard tripped, there was no GPU fault, and the server stopped with exit status 0.

Also passed, without the model:

- On the IQ8R header at four ranks its graph equals `plugin/nemochonk`'s, line for line.
- On the IQ3R-S header there are no unresolved device rows, and it differs from that graph only in the experts and
  their activations, the two 128-column linears and the int8 head.
- One card, synthetic weights: 8 of 8 cases at the container's shapes. 512-row trellis runs
  equal a CPU decode byte for byte.

## What is not tested

Longer prompts and contexts, more than one session, drafting, vision, other reserves or pool sizes, answer quality
beyond the five checks, and speed. No reference run of the fork on Linux was compared.

## Why the earlier loads answered wrongly

Four served loads earlier on 2026-12-20 gave wrong answers: three of IQ3R-S and one of IQ8R. The stock plugin
failed on its own IQ8R file too, in a separate load, so the fault was not only in this plugin.

The cause was `libr4d`'s `router_sigmoid_topk`. Flash ranks its experts on logit plus bias
(`bias_space=logit`), and that kernel, which took the op over in the Radiance 2.11.0 merge, ignored the setting
and ranked on sigmoid plus bias. It picked the wrong experts. This is fixed in 2026.12.22: the kernel in
2026.12.20 fails all 16 logit cases and the fixed one passes them, and stock Flash answered correctly again in
a later run the same day.

The first port also had a fault of its own, found and fixed on the way: see
[UPSTREAM.md](UPSTREAM.md#why-it-is-not-the-forks-graph).
