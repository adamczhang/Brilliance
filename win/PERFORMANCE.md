# Performance

Choose a [profile that fits your cards](SUPPORT.md#recommended-quant-one-per-model-family)
before comparing speeds. Setup uses an earlier test with 5,000 uncached input
tokens and one request. The Brilliance 3 speed card uses short conversations
and also measures several clients at once.

| What you want to know | Where to look |
|---|---|
| How fast will one chat run? | Read **One** on the [speed card](#speed-card-measurements). Check [prompt lengths](#one--and-two-card-prompt-lengths) for the delay before the first token on longer inputs. |
| How many clients can I serve? | Compare **Total** at the same **N**. Check [shared cache capacity](SUPPORT.md#context-slots-and-the-kv-cache) for long sessions. |
| Did a profile get slower? | Check the [repeat comparisons](#where-throughput-fell) and the [earlier test conditions](#earlier-speed-cards). |
| Which setting should I try first? | [Tune for your workload](#tune-for-your-workload) and [compare memory layouts](#how-to-compare-pinning-streaming-and-promotion). |
| Why do some GPUs wait? | Compare [rank arrivals](#comparing-windows-rank-arrivals), [mailbox rewrites](#comparing-mailbox-rewrites) and [GPU progress](#windows-gpu-progress-history). |

## Benchmark results

### Speed card measurements

Use **One** to estimate decode speed for one short conversation. **Total** is
the fastest observed median within the profile's request limit and the test
ceiling. **N** is the number of simultaneous requests at that point. Compare
the total with the previous build at **the same N**. All rates are generated
tokens per second, excluding prompt processing. The best observed N may be
below the configured maximum.

The matched comparison used the December 27 portable build (Radiance 2.13.0)
and Brilliance 3 Server (Radiance 2.14.0) with the same local model files,
profile settings and GPU order. Each start had a 32-token warm-up. One-stream
rates combine three greedy story requests. Each request generated 256 tokens
including reasoning. Concurrent timing runs from the first token of the first
stream to the last token of the last stream. Tests doubled concurrency until
the ceiling, a refusal or a gain below 10%.

The machine ran Windows 11 with driver 32.0.32029.2010, a Ryzen 9 9950X3D,
126 GiB usable RAM and 32 GB Radeon AI PRO R9700 cards. Tests used one, two or four cards in the same order for both builds.
Each GPU ran at a −400 MHz core offset (3,200 MHz ceiling), −20% board power
(240 W), −75 mV and 2700 MHz VRAM. The 16 GB preset used a 14 GiB budget on
an R9700. It does not establish performance on an RX card.

**Shipped configurations**

| Profile | GPUs | One | Previous one | N | Total | Previous total |
|---|---:|---:|---:|---:|---:|---:|
| `ernie55-4card-iq3rs-ppc-dspark` | 4 | 97.23 | 97.35 | 1 | 97.23 | 97.35 |
| `deepseek41-4card-pearcenator-v2` | 4 | 43.88 | 43.50 | 1 | 43.88 | 43.50 |
| `hy41-ktq-2card` | 2 | 71.48 | 74.55 | 8 | 297.33 | 285.31 |
| `hy41-iqr-4card` | 4 | 99.33 | 100.15 | 8 | 369.10 | 371.71 |
| `flashnext-4card` | 4 | 207.13 | 209.17 | 8 | 688.30 | 678.18 |
| `flashnext-2card` | 2 | 187.49 | 185.35 | 8 | 651.48 | 647.58 |
| `qwen4-35b-1card-df2` | 1 | 213.51 | 209.75 | 4 | 540.76 | 547.73 |
| `qwen4-35b-iq8r-df2-2card` | 2 | 237.31 | 230.02 | 8 | 859.67 | 861.84 |
| `qwen4-35b-1card-16g` | 1 | 185.79 | 185.73 | 2 | 311.35 | 328.80 |
| `qwen27-preview` | 1 | 72.47 | 67.22 | 4 | 225.44 | 219.93 |
| `qwen27-iq8r-2card` | 2 | 93.87 | 86.57 | 4 | 279.08 | 267.03 |
| `inkling2-mini-iqr-v4-1card` | 1 | 158.51 | 158.51 | 4 | 366.38 | 350.25 |
| `nemotron-bolt-e4b-i8g-1card` | 1 | 167.11 | 166.56 | 8 | 991.87 | 976.08 |
| `nemotron-bolt-74b-2card` | 2 | 140.46 | 139.99 | 4 | 338.67 | 350.74 |
| `nemotron-cascade-3-30b-iq6r-1card` | 1 | 141.56 | 139.02 | 4 | 336.47 | 335.23 |
| `ornith-1.5-9b-1card` | 1 | 97.36 | 97.42 | 8 | 603.11 | 633.73 |
| `ornith-1.5-35b-1card` | 1 | 159.36 | 159.26 | 8 | 632.88 | 606.12 |
| `ornith-1.5-122b-4card` | 4 | 107.39 | 107.89 | 8 | 423.05 | 428.74 |
| `nemochonk-nano-iq2r-xl-df2-1card` | 1 | 127.03 | 126.90 | 1 | 127.03 | 126.90 |
| `nemochonk-nano-ktq-next-m382-2card` | 2 | 194.52 | 202.11 | 8 | 853.73 | 846.09 |
| `muse-glimmer-30b-2card` | 2 | 110.03 | 116.69 | 4 | 261.96 | 233.27 |
| `muse-glimmer-1.5-30b-ktq-1card-m595` | 1 | 78.90 | 74.86 | 8 | 228.46 | 187.57 |
| `muse-glimmer-1.5-30b-ktq-2card-m595` | 2 | 117.57 | 106.34 | 8 | 313.80 | 277.00 |
| `qwen36-35b-2card` | 2 | 207.74 | 206.57 | 4 | 526.96 | 560.46 |
| `gpt-oss-120b-iq4r-v4-4card` | 4 | 137.07 | 136.85 | 4 | 408.12 | 411.54 |

Qwen4 IQ4R DFlash2 on one card uses guarded n-gram warm-up. Both builds
used native kernels and the same warm-up for these comparisons. Warm-up adds disk reads before the
server listens. It skips the read if available RAM cannot cover the table
and 6 GiB of reserve. Without a warm cache, the first request can be slower. DeepSeek 1214 V2 used the
current native prefill settings on both builds.

**Reduced-memory alternatives**

The following numbers apply only to local copies. The stock configurations
exceeded the host budget during this test. Keep the regular profiles if they
fit. The alternatives can cause more disk reads.

| Profile | GPUs | One | Previous one | N | Total | Previous total |
|---|---:|---:|---:|---:|---:|---:|
| `ernie55-2card-iqr` | 2 | 30.68 | 30.59 | 2 | 57.59 | 57.41 |
| `nemochonk-flash-pruned-4card` | 4 | 53.28 | 53.29 | 1 | 53.28 | 53.29 |

- ERNIE IQR used `expert-ram-mib: 28672` instead of 36864. The two U21
  variants passed planning with this change but were not timed.
- Pruned NemoChonk Flash used `host-pool-mib: 38912`, `weights-disk-tier: true`
  and `expert-split: experts`. This also changes the expert distribution.
  The GPTQ alternative passed planning only. Keep the matching expert JSON
  file alongside a copied profile.

**Missing comparisons.** Hy4 M300 (`hy4-2card-m300`) and DeepSeek YOCO RCO
U2fast (`deepseek41-2card`) lacked the required local inputs. The latter also
needed its matching template. No earlier figure is substituted.

#### Where throughput fell

Every initial decline was checked again in reverse order. The rows below had
lower rates on every new start than on either earlier start. The last column
flags tests that temporarily raised the number of allowed requests. They do
not affect the best totals above.

| Profile | Requests | Earlier | Brilliance 3 | Change | Within profile limit |
|---|---:|---:|---:|---:|---|
| `hy41-ktq-2card` | 1 | 74.55 | 71.48 | -4.11% | Yes |
| `flashnext-4card` | 1 | 209.17 | 207.13 | -0.98% | Yes |
| `flashnext-4card` | 16 | 874.75 | 868.89 | -0.67% | No |
| `qwen4-35b-1card-df2` | 16 | 1154.09 | 1109.34 | -3.88% | No |
| `qwen4-35b-1card-16g` | 2 | 328.8 | 311.35 | -5.31% | Yes |
| `inkling2-mini-iqr-v4-1card` | 8 | 560.35 | 541.02 | -3.45% | No |
| `nemotron-bolt-74b-2card` | 4 | 350.74 | 338.67 | -3.44% | Yes |
| `ornith-1.5-9b-1card` | 8 | 633.73 | 603.11 | -4.83% | Yes |
| `nemochonk-nano-ktq-next-m382-2card` | 1 | 202.11 | 194.52 | -3.76% | Yes |
| `nemochonk-nano-ktq-next-m382-2card` | 2 | 327.27 | 315.05 | -3.73% | Yes |
| `muse-glimmer-30b-2card` | 1 | 116.69 | 110.03 | -5.71% | Yes |
| `qwen36-35b-2card` | 4 | 560.46 | 526.96 | -5.98% | Yes |
| `gpt-oss-120b-iq4r-v4-4card` | 4 | 411.54 | 408.12 | -0.83% | Yes |

Some differences followed the number of draft tokens accepted. In other cases
the last stream took longer, even when median stream speed rose. Two starts
cannot establish a cause or statistical significance. Draft changes that
improved one request count sometimes reduced speed at another, so these
measurements do not justify changing those defaults. The short prompts
do not measure long-context capacity, answer quality or media support.

#### Earlier speed cards

The following historical results used different power limits, clocks or
profiles. Keep comparisons within the same test series.

The December 20 single-request measurements cover 28 one- and two-card profiles on
Radiance 2.11.0. Three greedy story prompts generate 256 tokens each, including reasoning.
The rate combines the decode tokens and elapsed decode time across all three prompts.
The R9700s ran at 240 W (-20% board power), -20 mV and 2518 MHz VRAM.

Four-card figures and concurrent totals come from the December 18 speed card on
Radiance 2.10.1, except for Muse Glimmer 1.5 KTQ and Cascade 3 totals measured on
Radiance 2.11.0 on December 19 and 20 respectively. Totals show the best measured
throughput within the shipped limits, up to eight streams, at the same tuning.
Four-card tests reserve extra VRAM on the fourth card.
The Qwen4 16 GB row uses a capped R9700. Speed on physical 16 GB cards is unverified.
The Mistral result uses a local fused Q4_K_M conversion with the published EAGLE head.
The ChatY2K test file has the published weights with different conversion metadata.

The local Mistral file is `mistral-medium-3.5-q4km.rad`. Its fused layout differs from the
published Q4_K_M file. Treat its speed as a reference for the local conversion. The EAGLE
file matches the published SHA-256.

On Radiance 2.13, two-card Flash-Next reached 193.6 tok/s for one request with
adaptive drafting and 182.7 with the depth-two cap. At eight requests the difference
fell within run-to-run variation. The default now uses adaptive drafting without the
cap. The `-depth3` name remains available with the same settings. Draft length can
change greedy output.

The following repeat measurements are separate from the full Radiance 2.10.1 pass.
Hy4 M300 batch 2048 reached 88.8, 114.6 and 125.4 tok/s with two streams across
three starts. Hy4 M410 reached 217.4, 168.3 and 206.7 tok/s with four streams.
Draft acceptance and request timing varied. These results depend on workload and cache state.

These earlier runs used extra request slots. The December 18 speed card and Setup exclude these totals.

| Profile | Settings changed for this test | Streams | Total tok/s |
|---|---|---:|---:|
| `mistral-medium-35-4card` | max-num-seqs 4 | 4 | 42.1 |
| `ernie55-4card-iq3rs-ppc-dspark` | max-num-seqs 4 | 2 | 104.5 |
| `ernie55-4card-iq3rs-ppc-dspark` | max-num-seqs 4 | 4 | 149.9 |
| `glm53-flash-4card-ppc-decode-mtp` | max-num-seqs 4, max-model-len 16384 | 2 | 55.0 |
| `glm53-flash-4card-ppc-decode-mtp` | max-num-seqs 4, max-model-len 16384 | 4 | 68.3 |
| `deepseek41-2card` | max-num-seqs 4 | 2 | 6.5 |
| `deepseek41-2card` | max-num-seqs 4 | 4 | 8.3 |
| `hy4-2card-m300` | max-num-seqs 4 | 4 | 158.0 |
| `flashnext-4card` | max-num-seqs 16 | 16 | 863.5 |
| `flashnext-2card` | max-num-seqs 16 | 16 | 794.4 |
| `qwen4-35b-1card-df2` | max-num-seqs 32 | 8 | 730.3 |
| `qwen4-35b-1card-df2` | max-num-seqs 32 | 16 | 1,072.2 |
| `qwen4-35b-1card-df2` | max-num-seqs 32 | 32 | 1,399.6 |
| `qwen27-preview` | max-num-seqs 8 | 8 | 306.9 |
| `inkling2-mini-iqr-v4-1card` | max-num-seqs 8 | 8 | 520.4 |

### One- and two-card prompt lengths

Each row gives the short-request decode rate, then time to first token (TTFT) and
decode speed for a 1,000-token and a 10,000-token prompt. The longer requests use
different field journals, include the chat template in the count and generate 128
greedy tokens. No input tokens came from the prefix cache. The prompt content changes
with length, so draft acceptance can also change. Compare the same column across builds.

| Profile | Short tok/s | 1K TTFT (ms) | 1K tok/s | 10K TTFT (ms) | 10K tok/s |
|---|---:|---:|---:|---:|---:|
| `inkling2-mini-iqr-v4-1card` | 147.8 | 160.3 | 144.0 | 1620.4 | 147.0 |
| `muse-glimmer-1.5-30b-ktq-1card` | 86.9 | 622.5 | 314.2 | 6226.2 | 170.9 |
| `nemotron-bolt-e4b-i8g-1card` | 159.7 | 73.8 | 161.0 | 832.9 | 145.5 |
| `nemotron-cascade-3-30b-iq6r-1card` | 135.0 | 112.3 | 134.5 | 1013.9 | 132.1 |
| `ornith-1.5-35b-1card` | 165.2 | 85.8 | 173.6 | 739.0 | 155.4 |
| `ornith-1.5-9b-1card` | 95.4 | 90.8 | 114.5 | 1000.7 | 124.3 |
| `qwen27-preview` | 66.8 | 350.0 | 105.0 | 3617.6 | 104.9 |
| `qwen4-35b-1card-16g` | 182.1 | 342.4 | 220.0 | 1496.7 | 180.1 |
| `qwen4-35b-1card-df2` | 192.1 | 134.2 | 247.5 | 921.6 | 214.2 |
| `qwen4-35b-1card-mtp` | 203.7 | 137.2 | 219.3 | 945.6 | 239.7 |
| `relic-y2k-20b-iq8r-v4-1card` | 29.6 | 296.4 | 29.5 | 3390.3 | 29.0 |
| `deepseek41-2card` | 5.2 | 6351.9 | 5.3 | 53635.7 | 5.2 |
| `ernie55-2card-iqr` | 14.5 | 2500.5 | 15.7 | 11746.1 | 17.9 |
| `ernie55-u21-2card` | 10.9 | 2414.5 | 10.8 | 14003.4 | 10.5 |
| `flashnext-2card` | 168.8 | 294.6 | 176.2 | 1780.8 | 154.5 |
| `flashnext-2card-512k` | 177.5 | 304.1 | 156.5 | 1770.8 | 216.0 |
| `hy4-2card-m300` | 74.5 | 333.2 | 114.7 | 2978.7 | 109.9 |
| `hy4-2card-m300-batch2048` | 82.2 | 388.7 | 113.3 | 3165.3 | 110.3 |
| `ling-sante-exl3-m300-2card` | 186.7 | 197.0 | 181.2 | 1747.6 | 130.0 |
| `ling-sante-w4a8-2card` | 117.2 | 238.1 | 107.0 | 1942.2 | 87.5 |
| `muse-glimmer-1.5-30b-ktq-2card` | 86.8 | 491.9 | 414.0 | 4454.4 | 152.5 |
| `muse-glimmer-30b-2card` | 112.1 | 276.8 | 165.7 | 2985.8 | 126.5 |
| `nemochonk-nano-2card` | 140.8 | 157.0 | 126.3 | 1619.7 | 141.2 |
| `nemotron-bolt-74b-2card` | 137.3 | 206.8 | 147.2 | 1992.2 | 147.0 |
| `qwen27-iq8r-2card` | 85.4 | 264.7 | 135.5 | 2340.1 | 133.0 |
| `qwen36-35b-2card` | 209.8 | 107.1 | 246.8 | 736.7 | 250.7 |
| `qwen4-35b-2card-df2` | 261.3 | 110.3 | 350.5 | 775.9 | 326.9 |
| `qwen4-35b-iq8r-df2-2card` | 233.8 | 125.7 | 276.1 | 821.8 | 277.0 |

Hy4 M300 batch2048 measured 67.2 tok/s on the first short set and 82.2 and 82.2
on two repeats. The table uses the median. DeepSeek completed all requests and
both processes exited cleanly. The monitoring script flagged a stop during cleanup.
A separate check confirmed unchanged tuning and no GPU fault or memory limit breach.

## Tune for your workload

First record the profile, model revision, GPU order and live limits from
`/v1/models`. Keep a copy of the original profile. Compare one change at a
time with the same prompt, output length, cache state and number of clients.
Measure how long the slowest client waits as well as total throughput.

| Symptom | What to compare |
|---|---|
| A long wait before the first token | Separate startup, prompt processing (prefill) and generation (decode). Compare a first request with a repeat. Check [Qwen4 table warm-up](SUPPORT.md#qwen4-startup-and-the-first-reply) or [Flash-Next transfers](#optional-two-card-transfers) if applicable. |
| Slow generation when the model exceeds VRAM | Check [where each rank reads experts](SUPPORT.md#how-to-read-the-evidence). If file reads block requests, compare a larger pinned pool or ordinary RAM store within the [Windows limits](SUPPORT.md#windows-memory-budget). |
| Different speed or answers with drafting | A drafter proposes tokens for the model to verify. Compare the shipped profile with `-Draft off`. Check draft acceptance and the actual answers. Even greedy text can change. See [ERNIE results](#ernie-drafting-results). |
| Uneven load on four cards | For [DeepSeek V2 concurrent text](SUPPORT.md#v2-on-four-cards), start with equal counts on comparable or unknown links. Use the uneven split only for the documented link order. Check [VRAM reserves](#four-card-measurements-with-extra-vram-reserved) if one card drives a display. |

### How to compare pinning, streaming and promotion

Use [`-ProfileInfo`](SERVER.md#find-a-profile-offline) to record the
configured **Expert offloading** and **Dynamic expert caching** settings
before overrides. The measurement tables keep the original profile names.
A streaming companion can change the GPU budget or expert split too.
Compare those settings before attributing a speed difference to caching.

[Check the profile and compare both plans](SUPPORT.md#check-a-profile-before-loading)
with the same GPU selection. One process per card (PPC) can permit a larger
pinned pool. The advisor estimates fit and placement. Time requests separately
to see whether a new layout helps.

| Change | Keep the same | What the comparison tells you |
|---|---|---|
| One process or PPC | Pool sizes, context and placement policy | Whether the process layout itself affects speed when both plans fit. |
| Pinned pool or streaming from ordinary RAM | Process layout and promotion policy | How much time copies through pinned buffers cost. Check for file fallback on every rank. |
| Ordinary RAM store or direct disk overflow | Pinned pool, process layout and promotion policy | Whether keeping overflow in RAM reduces blocking reads. Windows can serve file reads from cache. |
| Fixed (`deterministic: true`) or dynamic (`false`) | Pools, process layout, prompts, drafting and concurrency | Whether adapting to live routing pays for the moves. Fixed placement also disables borrowing. The flag can affect scheduling and numerical results. |

Compare per-rank promotion and demotion counters across requests. A
dynamic profile can finish with zero moves. Check demand reads after a
clean stop, even if the startup report showed no experts on disk.
Check time to first token, decode speed and total request time. Reuse
the same test prompts with matching cache conditions. Separate the first
request from later ones, especially with disk-backed lookup tables.
Greedy text can vary. See [how experts move](SUPPORT.md#how-experts-move-during-a-session)
and [how to read the evidence](SUPPORT.md#how-to-read-the-evidence).

### What the four-card comparisons showed

DeepSeek 1214 V2 and pruned NemoChonk Flash IQ3R-S changed by less than
0.3% in median decode when only the process layout changed. PPC made a
larger pinned pool possible. Keeping off-card experts pinned roughly doubled
decode with placement fixed. Enabling promotion then raised median decode to
62.71 tok/s for DeepSeek and 63.07 tok/s for Flash in that comparison.

Further tuning changed more than placement. DeepSeek reached 73.09 tok/s.
Splitting each Flash expert across four cards reached 83.60 tok/s, then
larger batches and suffix drafting brought Flash to 84.66 tok/s. These
medians use uncached 5,000-token inputs and differ from the single-request
figures in the [Setup recommendations](SUPPORT.md#recommended-quant-one-per-model-family).

For a counterexample, see [GLM 5.3](SUPPORT.md#glm-53-flash-iqr-v4).
Its single-process profile keeps placement fixed because moving experts
can push cold weights back to the file tier. A later request that needs
those weights can stall even if the startup log showed little file use.

### Four-card measurements with extra VRAM reserved

Source variants on the test machine reserve about 1 GiB of VRAM on the fourth card, or on every card
when using one process per card. The fourth card peaked at 29.69–29.98 GiB with extra headroom, compared
with 30.70–30.98 GiB for the measured defaults. The variants move experts to host memory, shrink the
KV cache, or both, depending on the model. Qwen3.8-Flash-Next produced identical greedy text with the
extra reserve and peaked at 29.91 GiB compared with 30.92 GiB. GLM-5.3-Flash with one process per card
also produced identical greedy text and peaked at 29.94 GiB compared with 30.94 GiB. The one-process
GLM profile peaked at 29.96 GiB compared with 30.96 GiB and repeated greedy answers with the reserve.
Hy4-flash m410 peaked at 29.96 GiB with the reserve.

### ERNIE drafting results

The bundled DSpark drafter works on specific layouts. Start with
`ernie55-4card-iq3rs-ppc-dspark`. These earlier comparisons used different placement and
verification settings from today's profiles.

| Four-card layout | DSpark default | Earlier decode with / without DSpark, tok/s |
|---|---|---:|
| IQ3R-S, `ernie55-4card-iq3rs-ppc-dspark` | On | 81.0 / 62.9 |
| IQ3R-S, `ernie55-4card-iq3rs-dspark` | On | 76.6 / 63.3 |
| MXFP4, `ernie55-4card-ppc` with extra VRAM reserved | On since 0.4.2 | 48.9 / 41.4 |
| MXFP4, `ernie55-4card`, single-process variant removed in 0.4.1 | Off. The drafter's experts used about 6.7 GiB per card. | 24.4 / 28.9 |

On 2026-12-13, IQ3R-S with one process per card diverged from `-Draft off` at token 10
of a greedy prose answer, a 0.22 nat near-tie even with `BRILLIANCE_EXACT_VERIFY=1`.
See [issue 5](TROUBLESHOOTING.md#evidence-notes-for-numbered-issues).

On 2026-12-06, Brilliance 0.4.1 still used the layout that preceded the
RadianceErnie55 width split in 0.4.6.
With `shard-trunk` and `shard-attn` pinned and a fixed window, all 10 IQ3R-S golden
prompts matched with and without drafting in one process. At the same drafting setting,
both process layouts also matched on all 10. With MXFP4 under those settings, greedy
text and log-probabilities matched across layouts on all 10. The single-process MXFP4
comparison also reproduced the same output with both sharding settings pinned.

### Optional two-card transfers

For Qwen3.8-Flash-Next IQR-V4 on two cards, **safe `flashnext-2card`** is the recommended
**Supported** profile, with the exact wire and copy engines (SDMA) off by default.
The lossy wire (`tp-wire: wht6`, with SDMA on) was shipped as `flashnext-2card-fast` until 0.4.1, which
removed that profile. It ran model listing, chat, streaming, four concurrent requests and a clean stop.
On the test machine's R9700s on PCI buses 3 and 9, wht6 gave about 10% faster prefill for
32K–128K prompts. The compressed wire is lossy and can change greedy text. Its measured effect
on next-token probabilities was comparable to changing the prefill chunk size or KV cache
precision, and all 124 greedy test answers matched. With the exact wire, SDMA preserved greedy
output in sequential drafter tests. Prefill was unchanged with SDMA, and its decode gain was
inconclusive.

Enable pipelined prefill for long prompts with `& ".\Brilliance Server.cmd" flashnext-2card -Bus 3,9 -Env BRILLIANCE_TP2_PIPELINE=1`. A long prompt prefilled alone in a step
wider than one expert pass (the profiles' 6,144-token steps) sends each layer's two-card exchange in
pieces on a second stream while the next piece is computed. The attention and recurrent layers
still run the whole step at once. Other steps keep the usual schedule for several requests in one
step, short steps, draft and verify passes, pictures and audio, active control vectors, a
checkpoint inside the step, and `prefill-span-pass: step`. It is off by default.
On the exact wire it gives the same greedy tokens as without it, at the same batch shape and
drafting settings, with the copy engines on or off. Its exchange has the same protection as the
others ([known issue 1](TROUBLESHOOTING.md#known-issues)). A lost write is re-sent, and one past the limit stops the server with
status 70. This was checked on the exact wire and, for lost writes and a stuck block, with
wht6 (`tp-wire: wht6`).

## Earlier measurements

These records explain the limits and trade-offs. The profile settings
have changed since these measurements. Keep them separate from current
speed-card results.

### Windows pin limits

On Windows 11 with four Radeon AI PRO R9700s, 125.5 GiB usable RAM and
Adrenalin 26.11.2, Windows reported 99.67 GiB per card. The original
measurement checked a GPU copy after each pin.

| Configuration | Pinned successfully with a working copy | Observation |
|---|---:|---|
| One process, four visible cards | 22.92 GiB | Predicted boundary at 24.9 GiB |
| One process, two visible cards | 49.75 GiB | Above the 47.83 GiB safety cap. A pin to 50 GiB succeeded and the next copy failed with 719. |
| One process, one visible card | 97.67 GiB | Reached the safety cap |
| Two one-card processes | 48 GiB each | Limited by free RAM |
| Four one-card processes | 24 GiB each | Limited by free RAM |

Roberto Franchetti's earlier tests on a 192 GB PC with a 153 GiB budget
also showed the per-process effect. The 99.67 GiB machine behaved the
same with HIP runtimes 10.0.3684.0 and 10.0.3686.0. A separate idle-VRAM
issue on older PRO and Adrenalin 26.5.1–26.9.1 drivers moved data to
system RAM after about ten seconds. Adrenalin 26.9.2 fixed that behavior
([TheRock #7221](https://github.com/ROCm/TheRock/issues/7221)).

### Prefill staging and decode

These R9700 measurements used −20% board power, −50 mV and 2518 MHz VRAM.

#### Historical ERNIE measurements

One client timed ERNIE-5.5-Flash-Preview on four cards after a fresh boot with
0.3.4. Treat these figures as indications from that client.

The comparison used one 16K slot, eight greedy
decode prompts and raw 2K and 8K prefills. Each layout ran twice after one
boot. The original `ernie55-4card` used an 18 GiB pool, 48 GiB ordinary
store and the file tier. The original `ernie55-4card-ppc` pinned every
off-card expert.

| Layout | Staging | Decode tok/s | Prefill 2K / 8K tok/s |
|---|---|---:|---:|
| One process | Off | 18.57–18.66 | 463–465 / 467–469 |
| One process | On | 18.45–18.53 | 753 / 761 |
| PPC | Off | 27.52 | 347 / 353 |
| PPC | On | 26.81 | 1,048–1,054 / 1,021–1,032 |

Greedy text and log probabilities matched bit for bit across layouts.
The PPC job pinned 65.54 GiB, peaked at 79.54 GiB and left at least
36.2 GiB Available during serving.

During decode the GPU read a few selected experts directly. Prompt steps
over 1,024 tokens touched nearly every expert. With `prefill-stage: on` the
engine copied each layer's pinned experts to the card ahead of use, with
bit-identical output. Without staging, PPC prefill was about a quarter
slower than with one process.

#### Historical DeepSeek 1017 measurements

One client timed two passes per layout on ROCm 10.2, buses 3 and 9, after a fresh boot.

| Layout | Decode tok/s | Prefill 2K / 3.5K tok/s |
|---|---:|---:|
| `deepseek41-2card-oneproc`, 20 GiB pinned and about 9 GiB ordinary RAM per card | 23.8 | 148 / 143 |
| PPC, all off-card experts pinned, staging off | 29.4 | 141 / 139 |
| Earlier `deepseek41-2card`, same pins, staging on, 2,048-token passes | 27.3 | 1,512 / 1,327 |
| PPC diagnostic, staging off, every pin non-coherent | 35.7 | 413 / 406 |

The diagnostic used `BRILLIANCE_PINNED_COHERENT=0`, which also affects
GPU-written buffers. **Do not serve with that override.** Use the
[read-only pool setting](SUPPORT.md#how-the-pinned-pool-is-read) where applicable.
A separate Linux run on the same machine with staging off measured
38.7 tok/s decode and 420 tok/s prefill at 2K.

Those 1017 runs used a 64 GiB pinned pool under PPC. The current two-card
1214 layouts both specify 40 GiB pinned and up to 24 GiB of ordinary RAM,
with file fallback. The historical prefill gain does not predict current
decode speed. See [the 1214 layouts](SUPPORT.md#original-u2fast-on-two-or-four-cards).

## Comparing Windows rank arrivals

Set `BRILLIANCE_RANK_TIMING=1` before launching a multi-card model. At shutdown each
rank logs its last 64 model passes per phase (prefill, decode and mixed) at info level.
The `rank-arrival` timestamps use the same Windows performance clock across processes.
They measure when host threads enter the model pass. GPU execution and completion
can occur later. The recorder adds no GPU synchronization and writes no prompt text.

From a source checkout, run `python win/tools/rank_timing.py leader.log leader.log.rank1.log`
with the logs from **one** launch. Include every follower for process-per-card or use
the single server log for threaded TP. The tool shows median and maximum arrival spread
in microseconds, skips incomplete passes and rejects mixed runs or inconsistent rows.
A timing gap can help investigate uneven scheduling. It does not prove a lost transfer.

### Comparing mailbox rewrites

Set `BRILLIANCE_AR_DIAGNOSTICS=1` on the same launch to collect per-operation
counts for TP2 and TP4 host exchanges that use the resend protocol. Look for
`ar-exchange` on standard error when the last user of a mailbox releases it.
Each row covers one rank, group and operation since creation or counter reset.
For a phase comparison, use separate short and long workloads and keep the
rank logs. The mailbox totals span all phases, whereas the host timings above
are split by phase.

- `peer_blocks` counts each block once per peer per exchange hop. Divide total
  rewrites by that count and multiply by one million for `rewrites_per_million`.
  Combine rows using the raw counts, since the denominators can differ.
- `flag_wait` and `ack_wait` count rewrite attempts while waiting for a flag
  or acknowledgement. During a flag wait only the outgoing flag is checked.
  During an ACK wait, the four `ack_*` categories report which outgoing values
  matched at the peer immediately before the rewrite.
- A mismatch is a snapshot. It cannot establish which earlier store arrived.
  Count actual data resends and collective faults separately. Retry limits
  and deadlines are unchanged.

Enabling the counters adds pinned storage and reads of peer memory, which can
affect timing. With diagnostics off, block zero still checks one control word
per exchange and a rewrite checks the same switch. Leave diagnostics off when
measuring throughput.

## Windows GPU progress history

Set `BRILLIANCE_GPU_PACKETS=1` before starting the server to sample Windows
queue and DMA completions about once per second during stall monitoring. Each
process reads its own adapter nodes through D3DKMT, up to 32 per adapter.
Look for `gpu-packets` in each rank log. A stall or the first fatal HIP or
copy-list submission error prints cached deltas for the last interval and
the window of up to 12 samples, with PCI bus, node and sample age.

Missing samples and counter resets start a new window. A zero delta can mean
one long kernel. Activity on a different node or rank cannot establish progress
on a blocked stream. Keep the stream beacon, first HIP error and checkpoint
segment and request details with the logs. This sample rate cannot time a
40 ms failure. These readings never change health status or trigger a restart.

[Back to the top](#performance) · [All guides](https://github.com/adamczhang/Brilliance#documentation) · Offline, open `README.txt`.
