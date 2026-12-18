# HC-Cascade v4 for Qwen4-35B-A3B

HC-Cascade v4 is 0xBakeer's phase-gated MoE adapter. It refines the router in layers 12-39 and runs
a second routed-only expert hop in layers 12-27. Layers are numbered from zero. The second hop writes
to hyper-connection streams 2 and 3. Each token runs the original attention and Gated DeltaNet
layers once, so their KV and recurrent-state allocations are the same as for the base model.
[Upstream model card and reference implementation](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B/tree/445767e4)

Brilliance runs it through the Looper's plugin home ([LOOP.md](LOOP.md)), on one card (TP1).

| Component | Input |
|---|---|
| Base model | [davetha Qwen4-35B-A3B IQ4R-V4 with DFlash2](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2/tree/7cec5d629cdc6d933266bef30302212e95e1ba53), `qwen4-35b-a3b-iq4r-v4-df2.rad` |
| Adapter | [0xBakeer HC-Cascade v4.0](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B/tree/445767e4), `hc_cascade_v40_qwen4_35b_fp32.safetensors` or `hc_cascade_v40_qwen4_35b_bf16.safetensors`, with the same-stem `.json` beside it |

Either adapter file works. The adapter's arithmetic is FP32 in both cases.

## Starting it

The profile `qwen4-35b-1card-df2-hc-cascade` is `qwen4-35b-1card-df2` with these lines added to the
model entry (and `draft-hybrid: "off"`, as in the Looper's own checked profile). Point `model:` and
`looper-adapter:` at your files.

```yaml
    plugin-options:
      qwen4exp_fp8:
        looper-mode: hc-cascade
        looper-adapter: D:/models/hf/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B/hc_cascade_v40_qwen4_35b_fp32.safetensors
```

```powershell
.\serve.ps1 qwen4-35b-1card-df2-hc-cascade -Bus 3 -Advise   # the plan only; loads nothing
.\serve.ps1 qwen4-35b-1card-df2-hc-cascade -Bus 3
```

`serve.ps1` puts the Looper's plugin home first for this profile ([LOOP.md](LOOP.md), "Starting a
profile"). Set `looper-mode: off` in the same model entry for a matched stock run of the same build.

## When the adapter runs

The adapter runs during a chat completion's recognized reasoning span. Prompt prefill, vision
encoding, and tokens after the closing marker follow the base graph. A speculative verification
uses the phase of each proposed token's own path. While the phase can still change, the host
commits the preceding step before issuing the next target forward pass. Raw completions without a
recognized reasoning span follow the base graph.

The engine passes the reasoning-row mask to the plugin through `abi/rad_reasoning_rows.h`, a
Brilliance extension to Radiance ABI 51 ([LOOP.md](LOOP.md), "How the port fits the engine"). If you list kernel
libraries yourself (`kernels:`), include `loopk`.

HC-Cascade uses a fixed execution schedule; `looper-passes` applies to Flash-Next only.

## What the Looper's authors measured

These numbers are from Radiance Looper's `docs/HC-CASCADE.md` (commit `51df99a0`), measured on
Linux. Brilliance has not repeated them.

With the davetha model, a 16-request profile and the FP32 adapter on one Radeon AI PRO R9700, all
16 arithmetic requests generated together and returned the correct products, and every request
reported accepted DFlash2 tokens. DFlash2 accepted 939 of 1,163 drafts (80.7%) in that batch.

### BigCodeBench on four R9700s

The Radiance 2.8 benchmark tested the Davetha IQ4R-V4 DFlash2 model and 0xBakeer FP32 adapter across four TP1
replicas, 32 slots each, with GPU-RAID0 and one shared 19.07 GiB pinned n-gram table per run.
The local subset used 500 matched BigCodeBench Instruct tasks and a 4,096-token output cap.

| Looping | Pass@1 | Output tokens | Reasoning tokens/task | Tokens/sec | Wall time | Hit cap (blank) |
|:---|---:|---:|---:|---:|---:|---:|
| Off | 42.6% (213/500) | 921,344 | 1,106 | 4,390 | 209.9 s | 54 (35) |
| On | 46.8% (234/500) | 774,377 | 876 | 3,005 | 257.7 s | 21 (14) |

The elapsed request run starts after loading and is timed separately from grading. Output tokens
include reasoning. Looping solved 21 more tasks, used 16% fewer output tokens, and reduced
aggregate throughput by 31.5%. [GPU-RAID0 benchmark setup and task selection](https://github.com/adamczhang/GPU-RAID0/blob/main/docs/bigcodebench.md)

## Checking a running server

With the server running, save this as `hc_check.py` and run `python hc_check.py`. It sends 16
arithmetic prompts with thinking on, checks each final answer, and reads DFlash2 acceptance from the
response timing fields. The profile serves four requests at once, so the rest wait their turn.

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
        raise RuntimeError(f"Unexpected answer for {a} times {b}: {message}")
    timing = result["timings"]
    accepted, drafted = timing.get("draft_n_accepted", 0), timing.get("draft_n", 0)
    if not message.get("reasoning_content") or not 0 < accepted <= drafted:
        raise RuntimeError(f"Missing reasoning or accepted drafts for {a} times {b}")
    return accepted, drafted

with ThreadPoolExecutor(max_workers=len(problems)) as pool:
    results = list(pool.map(check, problems))
accepted, drafted = map(sum, zip(*results))
print(f"{len(results)} correct responses. DFlash2 accepted {accepted} of {drafted} drafts.")
```

## Credits

0xBakeer made HC-Cascade v4.0 and its reference implementation. The port comes from Radiance Looper
(adamczhang/Radiance-Looper). See [LOOP.md](LOOP.md) for the full credits.
