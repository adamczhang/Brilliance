# Try HC-Cascade v4 with Qwen4-35B-A3B

Choose `qwen4-35b-1card-df2-hc-cascade` to try 0xBakeer's adapter on one
RDNA4 card. It gives the model a second pass through selected experts while
it reasons. That extra work can slow generation. If your application skips
reasoning, use `qwen4-35b-1card-df2`.

This **Preview** profile uses the Radiance provider with the [Looper
plugin](LOOP.md#how-it-is-shipped). It supports four concurrent requests,
a 200,000-token context, int8 KV and adaptive DFlash2 drafting with
`draft-hybrid: "off"`. HC-Cascade requires TP1 and a fixed schedule.
`looper-passes` has no effect.

## Starting it

In Full, open **Models**, search for `hc-cascade` and review the model and
adapter downloads. In either edition, open PowerShell in the package folder
and replace `3` with your GPU's PCI bus number.

```powershell
& ".\Brilliance Server.cmd" qwen4-35b-1card-df2-hc-cascade -Bus 3 -Fetch
```

With local files you can replace `-Fetch` with `-Advise` to estimate memory
before starting. Use the single-process plan. The startup log should say
`HC-Cascade v4 active for Qwen4 reasoning rows (TP1)`.

### Use local files or change precision

| Component | What to select |
|---|---|
| [davetha's Qwen4 IQ4R-V4 with RadixArk DFlash2](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2/tree/7cec5d629cdc6d933266bef30302212e95e1ba53) | `qwen4-35b-a3b-iq4r-v4-df2.rad` |
| [0xBakeer's HC-Cascade v4.0 and reference implementation](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B/tree/445767e42f985083fe0c93cc6f18ea0165af96de) | `hc_cascade_v40_qwen4_35b_fp32.safetensors` (default) or `hc_cascade_v40_qwen4_35b_bf16.safetensors`, each with its matching `.json` |

Both files use FP32 arithmetic. To use the BF16 weights, copy the preset,
set `model` to your local container and replace the adapter block in the
model entry. Change the fetch filename too if you keep automatic downloads.

```yaml
    plugin-options:
      qwen4exp_fp8:
        looper-mode: hc-cascade
        looper-adapter: C:/models/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B/hc_cascade_v40_qwen4_35b_bf16.safetensors
        # brilliance-fetch-adapter: 0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B 445767e42f985083fe0c93cc6f18ea0165af96de hc_cascade_v40_qwen4_35b_bf16.safetensors
```

For a controlled comparison, change only `looper-mode` to `off` and restart
with the same prompts, sampling settings and concurrency. To use your own
kernel list with the engine directly, include `loopk` and follow the
[plugin search order](LOOP.md#how-it-is-shipped).

## When the adapter runs

Send a chat completion with thinking enabled. The engine marks the rows in
a recognized reasoning span. HC-Cascade refines routing in layers 12–39 and
adds a second routed-only expert hop in layers 12–27, writing to
hyper-connection streams 2 and 3. Layer numbers start at zero. Attention
and Gated DeltaNet still run once per token, so their KV and recurrent
state allocations stay the same.

Prompt processing, vision encoding and the answer after the closing marker
use the base graph. So do raw completions with no recognized reasoning span.
During speculative verification, each proposed token follows the phase of
its own path. While that phase can change, the host commits each step before
issuing the next target pass. See [how the engine shares the reasoning
mask](LOOP.md#how-the-port-fits-the-engine).

## Checking a running server

With the preset running on its default local port, save this as `hc_check.py`.
Run `.\runtime\python\python.exe .\hc_check.py` from the active package
folder (`current` after an update), or use your own Python 3. The check sends
16 requests together. Four can run at a time with this preset.

```python
from concurrent.futures import ThreadPoolExecutor
import json
import re
from threading import Barrier
from urllib.request import Request, urlopen

problems = [(17, 23), (19, 27), (23, 29), (28, 35), (31, 24), (37, 26),
            (41, 23), (43, 32), (47, 28), (53, 36), (57, 31), (61, 39),
            (67, 42), (71, 28), (73, 37), (79, 43)]
start = Barrier(len(problems))

def check(problem):
    a, b = problem
    prompt = f"Compute {a} times {b} mentally. In the final answer, output only the decimal number."
    payload = dict(model="qwen4-35b-a3b", temperature=0, seed=17,
                   enable_thinking=True, max_tokens=512,
                   messages=[dict(role="user", content=prompt)])
    request = Request("http://127.0.0.1:8000/v1/chat/completions",
                      data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    start.wait(timeout=15)
    with urlopen(request, timeout=600) as response:
        result = json.load(response)
    choice = result["choices"][0]
    message = choice["message"]
    numbers = re.findall(r"(?<!\w)[+-]?\d+(?!\w)", message.get("content") or "")
    if not numbers or int(numbers[-1]) != a * b or choice["finish_reason"] != "stop":
        raise RuntimeError(f"Unexpected answer for {a} times {b} ({choice['finish_reason']})")
    if not message.get("reasoning_content"):
        raise RuntimeError(f"No reasoning returned for {a} times {b}")
    timing = result.get("timings", {})
    accepted, drafted = timing.get("draft_n_accepted", 0), timing.get("draft_n", 0)
    if not 0 < accepted <= drafted:
        raise RuntimeError(f"Check draft counts for {a} times {b} ({accepted}/{drafted})")
    return accepted, drafted

with ThreadPoolExecutor(max_workers=len(problems)) as pool:
    results = list(pool.map(check, problems))
accepted, drafted = map(sum, zip(*results))
print(f"{len(results)} correct responses. DFlash2 accepted {accepted} of {drafted} drafts.")
```

If a reply ends with `length`, raise the output allowance. For missing
reasoning check the chat template and thinking setting. Draft counts
describe DFlash2 acceptance. Confirm HC-Cascade activation separately in
the startup log. A wrong product or a request with zero accepted drafts
can fail this check even with the adapter loaded.

## What the Looper's authors measured

The Brilliance 3 profile review checked the plan. Separate Windows chat
checks covered both adapter precisions. The following results come from
[Radiance Looper on Linux](https://github.com/adamczhang/Radiance-Looper/blob/51df99a0/docs/HC-CASCADE.md).

On one Radeon AI PRO R9700, the davetha container and FP32 adapter served
16 arithmetic requests concurrently with a **16-slot** profile. All answers
were correct. Every request accepted DFlash2 drafts, for 939 of 1,163
accepted overall (80.7%).

### BigCodeBench on four R9700s

Radiance 2.8 used four independent one-card replicas, 32 slots each,
GPU-RAID0 and one shared 19.07 GiB pinned n-gram table per run. The same
davetha IQ4R-V4 DFlash2 file and FP32 adapter were compared on 500 matched
BigCodeBench Instruct tasks with a 4,096-token output cap.

| Adapter | Pass@1 | Output tokens | Reasoning tokens/task | Total tok/s | Time | Hit cap (blank) |
|---|---:|---:|---:|---:|---:|---:|
| Off | 42.6% (213/500) | 921,344 | 1,106 | 4,390 | 209.9 s | 54 (35) |
| On | 46.8% (234/500) | 774,377 | 876 | 3,005 | 257.7 s | 21 (14) |

HC-Cascade solved 21 more tasks and used 16% fewer output tokens, including
reasoning. Aggregate throughput fell 31.5%. Timing excludes loading and
grading. See the [GPU-RAID0 setup and task selection](https://github.com/adamczhang/GPU-RAID0/blob/main/docs/bigcodebench.md).

## Credits

0xBakeer published HC-Cascade v4.0 and its reference implementation.
The adapter and [Radiance Looper port](LOOP.md#credits) use Apache-2.0.

Back to Models · Open `docs\SUPPORT.md` offline or [read Models online](https://github.com/adamczhang/Brilliance/blob/main/win/SUPPORT.md).
