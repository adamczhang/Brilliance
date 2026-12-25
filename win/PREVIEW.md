# Brilliance 2026.12.25 for Windows

Brilliance is a Windows build of [Radiance](https://codeberg.org/StillDeadcode/radiance), an LLM
server for **AMD Radeon AI PRO R9700** cards. This package includes Radiance 2.13.0
and the ROCm 10.2.0 runtime.
For the profiles in your installation, use the guides inside its ZIP.

**Upgrading from 2026.12.24.** Extract the whole ZIP into a fresh folder so the
engine and plugins match. Use these recommended profiles in Desktop or Setup.

| Model | One card | Two cards | Four cards |
| --- | --- | --- | --- |
| Hy4.1 Flash | — | Dyluhn KTQ M350 `hy41-ktq-2card` | Pearcenator IQR-V4 V2 `hy41-iqr-4card` |
| NemoChonk Nano | Daniel IQ2R-XL DFlash2 `nemochonk-nano-iq2r-xl-df2-1card` | KTQ V1-Next M382 `nemochonk-nano-ktq-next-m382-2card` | — |

Hy4.1 IQR-V4 V2 reuses the V1 filename. [Verify the file hash](SUPPORT.md#hy41-flash-iqr-v4)
before reusing a download. Nano M382 needs the HEPH library included here.
A separate four-card M382 profile is also available.

Desktop now runs scheduled recipes, Memory and Tutorial without the Goose CLI.

**Upgrading from 2026.12.22.** Rebuild custom plugins, check how browser clients
authenticate and allow for extra RAM if the server starts one process per card.
See the [upgrade guide](SUPPORT.md#radiance-v2130-on-windows).

**Choosing inputs.** Try [Hy4 EXL3 or Ornith 1.5](SUPPORT.md#choosing-a-model-for-media)
for short videos and Bolt E4B for audio. The recommended Hy4 profiles put the
vision encoder in system RAM. For still images, Nano and DeepSeek 1214 also work.
See [recommended models](SUPPORT.md#recommended-quant-one-per-model-family)
for measured speeds and test conditions.

For [NemoSand Nano](SUPPORT.md#nemosand-nano-h385-q8_0),
join the 25 model parts before opening the file. Start with `nemosand-nano-2card` for MTP3.
For longer conversations, choose `nemosand-nano-2card-long` with prefix caching.
Use `nemosand-nano-4card` for four cards.
Read the [model and component terms](#model-licences).

Try Nemotron Cascade 3 IQ6R on one
32 GB card or the rebuilt 55.15 GiB NemoChonk Nano IQ8R file on two. Both support
text and tools. [Nano also accepts pictures](../docs/NEMOCHONK.md#pictures-on-nano) with the encoder in system RAM or VRAM. For longer prompts, compare [time to first token and generation speed](SUPPORT.md#one--and-two-card-prompt-lengths).
Review [access and upgrade notes](SUPPORT.md#access-and-upgrade-notes) before
switching an existing server. RX 9060 support is in preview. RX 7900 changes
require an experimental source build.

**RX 9070 XT** — Avoid loading Qwen4 with `qwen4-35b-1card-16g` while the
[Windows startup crash](https://github.com/adamczhang/Brilliance/issues/39) remains unresolved.

**Desktop and server**

- **Brilliance Runtime** handles all Windows launches. One ZIP includes both gfx1201
  and gfx1200. Desktop and the launcher automatically use a CPU-only supervisor for
  supported process-per-card profiles. It verifies the launch files and GPU assignments
  before the ranks start. A failed verification stops the launch.

- **Two ways in.** Desktop lets you select a local model file, review its memory estimate,
  apply changes to a running model and start a Sandbox chat. Update alerts are opt-in. `Brilliance Server.cmd` starts the API server
  for your clients.
  [Desktop guide](DASHBOARD.md) · [Server command sheet](SERVER.md)
- **Profiles.** Inkling 2 Mini and Qwen4-35B-A3B IQ4R-V4 with DFlash2 are one-card recommendations.
  Ornith 1.5, Nemotron 3.5 Bolt and Ling 3.0 Flash Sante have preview
  profiles. For Flash-Next's four-card PP2×TP2 profile, use **Copy command** in
  Local Models and run it in PowerShell. Desktop does not start the pipeline itself.
  [Recommended quants and profiles](SUPPORT.md#recommended-quant-one-per-model-family)
- **Launcher.** `-Setup` saves your settings, and `-Update` verifies and installs a new version
  alongside the current one, with rollback.
- **Plugins.** Use the bundled DLLs together. Rebuild older plugins with the matching Windows SDK
  (Brilliance SDK ABI 2, Radiance ABI 53). RadianceQwen4 is optional.
  Looper and HC-Cascade have separate RDNA4 presets. OpenCast requires a custom GPU profile and a matching bundle. [Plugins](SUPPORT.md#plugins)
- **Support reports.** Prepare a local bundle for review with `tools\support-report.ps1 -Prepare`.
  [Support report guide](SUPPORT-UPLOADS.md)

Each model and card count has its own status word (Qualified, Supported, Preview, Runs). The
[At a glance](SUPPORT.md#at-a-glance) table in `SUPPORT.md` lists them all, with memory needs,
known limits and speed.

## How you use it

- **Open the desktop app** on Windows 11 x64. Extract the entire ZIP into a writable
  folder and double-click `Brilliance Desktop.exe`. On the Welcome screen, choose **Get started**.
  In Sandbox, choose **Go to Local Models**. [Desktop guide](DASHBOARD.md)
- **Brilliance is an API server.** Run `"Brilliance Server.cmd" <profile>` in Command Prompt, or
  `& ".\Brilliance Server.cmd" <profile>` in PowerShell. Double-click it to see recommended profiles.
  Use `serve.ps1` directly in PowerShell for scripting and advanced use. The
  OpenAI-style base URL is `http://<host>:<port>/v1`; the Anthropic-style one is
  `http://<host>:<port>` ([Connecting a client](#connecting-a-client)).
- **For chat in a browser, use Open WebUI. For coding, use OpenCode.** Both connect as any client does.
- **The dashboard** at `http://<host>:<port>/` shows each model's speed, requests and sessions.
  - Each model's **Engine Sandbox** tab is a quick server check with a plain chat box.
    Start and Stop load and unload the model from a browser on the server's machine only.
  - Start unloads other models and holds this one until Stop. Meanwhile an API request for a model
    that does not fit beside it gets HTTP 503. After Stop, wait for the `Retry-After` time before
    retrying.
  - From another machine, a server without an API key shows each model's pages and the Sandbox chat
    for loaded models. The fleet overview is local only.

## Before you start: your hardware

| Your hardware | What this package does |
|---|---|
| AMD Radeon AI PRO R9700 (gfx1201, 32 GB) | The card it is built for and tested on. |
| AMD Radeon RX 9070 family (gfx1201, 16 GB) | **Preview:** shares the gfx1201 target with the R9700; not run by the maintainers on a 9070; community reports wanted. An RX 9070 XT passed the validation kit with the released 2026.12.20 package and `minicpm5-2b-1card` ([#51](https://github.com/adamczhang/Brilliance/issues/51)). Start with that profile. Avoid `qwen4-35b-1card-16g` on an RX 9070 XT because the startup crash in [#39](https://github.com/adamczhang/Brilliance/issues/39) has no verified fix. The README's "16 GB cards" table lists what fits. `docs\VALIDATE-RDNA4.md` is a ten-minute check you can report as an issue. |
| AMD Radeon RX 9060 family (gfx1200) | **Preview, in this package** (it carries gfx1200 code beside gfx1201). Community-tested on an RX 9060 XT: the released 0.4.5 package passed the validation kit ([#20](https://github.com/adamczhang/Brilliance/issues/20)), and so did 2026.12.18-r2 with `qwen4-35b-1card-16g` included ([#47](https://github.com/adamczhang/Brilliance/issues/47)). Not run by the maintainers. These cards have 16 GB or less: start with `minicpm5-2b-1card`, then on a 16 GB card `qwen4-35b-1card-16g`; the README's "16 GB cards" table lists what fits. `docs\VALIDATE-RDNA4.md` is a ten-minute check you can report as an issue. |
| Other AMD GPUs (RDNA3, Strix Halo), NVIDIA, Intel | **Not supported**: the package carries GPU code for gfx1201 and gfx1200 only. Upstream Radiance serves some of these AMD cards on Linux. |
| No usable GPU | `-Cpu` serves on the CPU, much slower. MiniCPM5-2B IQ8R is a **Preview** there, with drafting off. |

You also need Windows 11 and AMD Adrenalin 26.11.2 (driver 32.0.32029.2010), the version it was
tested on. Later drivers are not checked. Nothing else to install: the HIP runtime, FFmpeg and the
VC++ runtime are in `bin\`. Only the experimental PP2×TP2 serving proxy needs Python 3.

## Two ways in

| Start with | Profile | Size | Good for |
|---|---|---|---|
| MiniCPM5-2B IQ8R | `minicpm5-2b-1card` | 3.04 GiB | A fast first run: text only, loads in seconds ([A small first run](#a-small-first-run)) |
| Qwen3.8-27B IQ4R-L-V4 | `qwen27-preview` | 17.42 GiB | The full example: text, tools, pictures and video ([Quick start](#quick-start)) |

Both run on one card and start the same way. Steps 1, 4 and 5 of the quick start apply to both.

In **Local Models**, browse **All** by family and variant. Review the download size, destination
and estimated time before starting. Keep `!` and `%` out of package, profile and log paths for
background starts. The first start after unpacking can take two to three minutes while Windows
Security checks the new files, and **Starting the model** says so; later starts take seconds. When
you stop the server, wait for **Stopping** to clear before starting it again.

Desktop uses the engine's [Windows memory budget](SUPPORT.md#windows-memory-budget) for fit hints
and checks the replacement's estimated RAM before **Switch** stops the running model. If other
programs occupy VRAM, an eligible one-card load may reduce parallel requests, then context, then
read experts from disk. Check the ready message for the limits actually loaded.

New Sandbox chats start in **Chat**. Choose **Agent** for tools and extensions. Switch while idle
to change the next turn without losing history. If a turn won't fit, start a new chat or use
**Open Local Models** to change **Context tokens** under **Advanced** and reload.

## A small first run

MiniCPM5-2B IQ8R answers text only. It loads in about 4 s and uses about 9 GiB of the card. Its
profile has thinking off, so the answer arrives in `content` at once.

1. Open PowerShell in the unzipped folder and allow the package's scripts, as in step 1 of the
   quick start.
2. **Fetch it and start it** on the card's PCI bus (step 4 of the quick start shows how to find it):

   ```powershell
   & ".\Brilliance Server.cmd" minicpm5-2b-1card -Fetch -Bus 3
   ```

   `-Fetch` downloads `minicpm5-2b-iq8r.rad` (3.04 GiB, SHA-256
   `6048448b1ffbb29df9ed44d5277cc00fc71db686959cc67f678c203e4d1d80ac`) from the Hugging Face
   repository `StillDeadcode/minicpm5-2b-iq8r` and serves it ([Fetching with serve.ps1](#fetching-with-serveps1)).
   Without a card, use `-Cpu` in place of `-Bus 3`. The server is ready when it prints
   `server: listening on http://127.0.0.1:8000`. The first start after unpacking a new release can
   sit for two to three minutes with nothing new in the window while Windows Security checks the
   package's plugins. After 20 s the launcher prints a line saying so (see
   [Known limits](#known-limits)); let it finish. Later starts take seconds.
3. **To use a copy you already have**, replace `-Fetch` with `-Model <its path>`.
4. **Ask it something**, from a second PowerShell window:

   ```powershell
   $body = '{"model":"minicpm5-2b","messages":[{"role":"user","content":"What is the capital of France? One sentence."}],"max_tokens":64,"temperature":0}'
   Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/chat/completions -ContentType application/json -Body $body |
     ForEach-Object { $_.choices[0].message.content }
   ```

   Or in **cmd**, with the `curl.exe` that Windows ships. PowerShell strips the `\"` quotes, which
   gives HTTP 400.

   ```
   curl.exe http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"minicpm5-2b\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France? One sentence.\"}],\"max_tokens\":64,\"temperature\":0}"
   ```

   The reply should name Paris.
5. **Stop it** with Ctrl-C in its window.

To let it reason first, send `"chat_template_kwargs": {"enable_thinking": true}`. For pictures and
video, use `qwen27-preview`.

## Quick start

These steps serve Qwen3.8-27B IQ4R-L-V4 on one R9700 with the profile `qwen27-preview`. Its model
name in the API is `qwen3.8-27b`.

1. **Open PowerShell in the unzipped folder.** In File Explorer, type `powershell` in the address
   bar and press Enter. Then allow the package's scripts for this window only:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force   # this window only
   ```

   Repeat this in each new window. If your organisation's policy overrides it, the scripts cannot
   run until an administrator allows them.

2. **Download the model**: `qwen3.8-27b-iq4r-l-v4.rad` (17.42 GiB, SHA-256
   `d57d1428218e20a4cd578c3e286f30a2e566e589c832bf5004f49e164cb48ae4`) from the Hugging Face
   repository `StillDeadcode/qwen3.8-27b-iqr-v4`. Every profile expects its model under
   `D:\models\hf\<owner>\<repo>\`. Put it there and the profile needs no edit. The package's
   fetcher downloads the one file, resumes a partial download and checks the SHA-256:

   ```powershell
   .\libexec\brilliance\hfget.ps1 StillDeadcode/qwen3.8-27b-iqr-v4 D:\models\hf\StillDeadcode\qwen3.8-27b-iqr-v4 e5f1b3ef70741d705a64a28b852acf3fcefcead7 qwen3.8-27b-iq4r-l-v4.rad
   Get-FileHash D:\models\hf\StillDeadcode\qwen3.8-27b-iqr-v4\qwen3.8-27b-iq4r-l-v4.rad
   ```

   Or skip steps 2 and 3 with `-Fetch` ([Fetching with serve.ps1](#fetching-with-serveps1)).

3. **Saved it somewhere else? Point the profile at it.** Open `profiles\qwen27-preview.yaml` in a
   text editor. Change the `model:` line to the file's full path, with forward slashes, in double
   quotes if it has spaces:

   ```yaml
       model: "C:/Users/me/My Models/qwen3.8-27b-iq4r-l-v4.rad"
   ```

   Check the path with `Test-Path`: the check in step 5 reads only the YAML.

4. **Find the card's PCI bus number.** In Device Manager, open "Display adapters", double-click the
   Radeon AI PRO R9700 and read "Location": `PCI bus 3, device 0, function 0` is bus 3. Or list
   every display adapter:

   ```powershell
   Get-PnpDevice -Class Display -PresentOnly | ForEach-Object { '{0}: {1}' -f $_.FriendlyName, (Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName DEVPKEY_Device_LocationInfo).Data }
   ```

   Put your number where the commands below say `3`. `-Bus` also takes the hexadecimal form the
   server's log writes (`0000:20:00.0` or `0x20` is bus 32). See [Choosing cards](#choosing-cards)
   for machines with several cards.

5. **Check the profile, then start the server:**

   ```powershell
   .\serve.ps1 qwen27-preview -Check     # prints "model qwen3.8-27b = <path>, tp 1" and exits 0
   & ".\Brilliance Server.cmd" qwen27-preview -Bus 3  # serves on the card at PCI bus 3, in this window
   ```

   Log lines start with `I ` (information), `W ` (warning) or `E ` (error). The server is ready when
   it prints `server: listening on http://127.0.0.1:8000`. Leave the window open and use a second
   one for requests.

   **Or run it in the background**, with no window:

   ```powershell
   $server = .\serve.ps1 qwen27-preview -Bus 3 -Background                  # the server's process ID
   Select-String -Path .\radiance-qwen27-preview.log -Pattern 'listening on'   # prints the line once ready
   ```

   The log is `radiance-<profile>.log` in the current folder. Read its last lines with
   `Get-Content -Tail 20` to see why a start failed. `-Log` names another file (`-Log srv.log`, or a
   full path).

6. **Send a first request** ([First requests](#first-requests) has more):

   ```powershell
   Invoke-RestMethod http://127.0.0.1:8000/health                 # status ok, the model resident
   (Invoke-RestMethod http://127.0.0.1:8000/v1/models).data.id    # qwen3.8-27b
   ```

7. **Open the dashboard** at `http://127.0.0.1:8000/`. The terms of use are at `/terms`.

8. **Stop it** with **Ctrl-C** in its window. The server stops taking requests, lets running ones
   finish (30 s by default, `drain-timeout:` under `scheduler:`), releases the card and exits. Stop
   a background server, or one in another window, with:

   ```powershell
   .\tools\stop-server.ps1 -ProcessId $server            # "stop: <id> exited in 1.6 s"
   Get-Content .\radiance-qwen27-preview.log -Tail 1     # "radiance exit status 0"
   ```

   - **Never end a working server from Task Manager.** A GPU process killed mid-work has taken the
     driver down. If a server will not stop, read it with `bin\brl-stacks.exe` (`tools\STACKS.md`).
   - A four-card Flash-Next stop during a long prompt takes up to the drain time plus one step. A
     request still open at the end gets HTTP 429 and can be sent again.

**Without the launcher:** `bin\radiance.exe --config profiles\qwen27-preview.yaml`. On a machine
with several GPUs, set `$env:HIP_VISIBLE_DEVICES` to the card's HIP index first. It ignores
`# brilliance-env:` lines. `--check` reads the profile and exits.

### Fetching with serve.ps1

`-Fetch` downloads the file a profile names in its `# brilliance-fetch: <owner/repo> <revision>
<file>` line, then serves it. The profile is not edited. A line with no file fetches the whole
repository and serves the folder ([Reranking](#reranking-nemotron-35-rerank-8b) uses this).
Built-in model downloads name a fixed commit. The sources for `gemma4-31b-1card` and
`gemma4-12b-1card` are archived. Desktop hides **Download** and `-Fetch` refuses these sources.
Select your local `.rad` file or pass its path with `-Model` instead.

```powershell
.\serve.ps1 qwen27-preview -Fetch -Bus 3 -WhatIf   # the plan only: nothing is fetched or started
.\serve.ps1 qwen27-preview -Fetch -Bus 3
```

- It first prints the repository, revision, resolved commit, destination and each file's size.
- The destination is `<dir>\<owner>\<repo>`. `<dir>` is `-ModelDir`, else `BRILLIANCE_HF_CACHE`,
  else `%LOCALAPPDATA%\radiance\hf`.
- A complete copy is reused. A cut download is retried up to six times and resumes on the next run.
  Each file is checked against its SHA-256 before it is kept.
- With no network, a copy from an earlier complete fetch is served, and the output says so.
- `-Model <path>` serves a file you fetched yourself. In a profile with several models,
  `-ModelName` says which one.

### Choosing cards

- Give `-Bus` whenever the machine has more than one discrete card: `-Bus 6` for one card,
  `-Bus 3,9` for two.
- Without `-Bus` or `-Device`, the server sees the cards `$env:HIP_VISIBLE_DEVICES` names, or else
  every discrete card. The profile takes the first ones.
- An integrated GPU is hidden. A model never runs on it beside a discrete card.
- Keep unused cards hidden: each extra visible card lowers the pinned-memory limit and turns HIP
  virtual memory off ([Known limits](#known-limits)).
- Every start, and `-WhatIf`, lists the cards as card 0, 1, ..., with PCI bus and HIP index. A
  profile's `cards:` and `memory.card-headroom-mib` count cards in that order.

## First requests

From a second PowerShell window, with the server listening. For a profile other than Qwen3.8-27B,
use the model name `/v1/models` lists.

```powershell
$body = @{
  model = 'qwen3.8-27b'
  messages = @(@{ role = 'user'; content = 'Say hello in five words.' })
  enable_thinking = $false
  max_tokens = 64
} | ConvertTo-Json -Depth 10
(Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

- **Qwen3.8 thinks before it answers** unless told not to, and the thinking counts against
  `max_tokens`. With a small limit the answer can come back empty with `finish_reason` `length`.
  Send `enable_thinking = $false`, or allow more tokens.
- **Streaming:** use `curl.exe`, not `curl`, which in Windows PowerShell cannot stream. Each `data:`
  line is one chunk; the stream ends with `data: [DONE]`.

  ```powershell
  $body = @{ model = 'qwen3.8-27b'; messages = @(@{ role = 'user'; content = 'Count from one to ten.' }); stream = $true; enable_thinking = $false; max_tokens = 100 } | ConvertTo-Json -Depth 10
  $body | curl.exe -sN http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" --data-binary "@-"
  ```

- **A tool call, round trip:** the model asks for a tool, you run it, and you send the result back
  with the call's `id`. Here the "tool" is a fixed answer:

  ```powershell
  $tools = @(@{ type = 'function'; function = @{
    name = 'get_time'; description = 'The current time in a city'
    parameters = @{ type = 'object'; properties = @{ city = @{ type = 'string' } }; required = @('city') } } })
  $req = @{ model = 'qwen3.8-27b'; tools = $tools; enable_thinking = $false; max_tokens = 300
            messages = @(@{ role = 'user'; content = 'What time is it in Paris? Use get_time.' }) }
  $r = Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType 'application/json' -Body ($req | ConvertTo-Json -Depth 10)
  $call = $r.choices[0].message.tool_calls[0]
  $call.function.name; $call.function.arguments                              # get_time {"city":"Paris"}
  $req.messages += $r.choices[0].message                                     # the assistant's tool call
  $req.messages += @{ role = 'tool'; tool_call_id = $call.id; content = '14:05' }   # the tool's result
  (Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType 'application/json' -Body ($req | ConvertTo-Json -Depth 10)).choices[0].message.content
  ```

  Streamed, the call arrives in pieces: `delta.tool_calls` chunks carry the `id` and name first,
  then the arguments. The last chunk has `finish_reason` `tool_calls`.
- **Pictures and video clips** go in Chat Completions as `image_url` and `video_url` content parts
  (checked on Qwen3.8-27B). The Responses and Messages APIs use their own content formats.

## Reranking (Nemotron 3.5 Rerank 8B)

`nemotron-rerank-1card` serves NVIDIA's `nvidia/Nemotron-3.5-Rerank-8B-BF16` on one card, straight
from the safetensors folder NVIDIA ships (16.78 GB, not gated). Do not convert it. It uses about
19 GiB of the card plus 1 GiB of pinned host memory, and loads in seconds.

```powershell
.\serve.ps1 nemotron-rerank-1card -Fetch -Bus 3 -WhatIf   # the plan only
.\serve.ps1 nemotron-rerank-1card -Fetch -Bus 3
```

`-Fetch` downloads the whole folder. To serve a copy you have, give the folder, not a file:
`.\serve.ps1 nemotron-rerank-1card -Model D:\models\hf\nvidia\Nemotron-3.5-Rerank-8B-BF16 -Bus 3`.

The model's API name is `nemotron-rerank`. `/rerank` and `/v1/rerank` are the same route.

| Field | Meaning |
|---|---|
| `query` | The search text (required) |
| `documents` | A list of texts, or of pictures as `@{ content = @( <one image_url part> ) }` |
| `top_n` | Return only the best N; `0` or none returns all |
| `return_documents` | `$false` leaves each document's text out of the reply |

```powershell
$body = @{
  model = 'nemotron-rerank'
  query = 'Where can I borrow books?'
  documents = @(
    'The stadium holds forty thousand people for a football match.',
    'A public library lends books, films and music to anyone with a card.',
    'Bread dough rises faster in a warm kitchen.'
  )
  top_n = 2
} | ConvertTo-Json -Depth 10
(Invoke-RestMethod http://127.0.0.1:8000/v1/rerank -Method Post -ContentType 'application/json' -Body $body).results |
  Select-Object index, relevance_score, @{n='text';e={$_.document.text}}   # the library (index 1) first
```

A picture as a document, in the same list as text documents:

```powershell
$png = [Convert]::ToBase64String([IO.File]::ReadAllBytes('C:\path\to\picture.png'))
$doc = @{ content = @(@{ type = 'image_url'; image_url = @{ url = "data:image/png;base64,$png" } }) }
$body = @{ model = 'nemotron-rerank'; query = 'a plain red square'; documents = @($doc, 'A recipe for bread.') } | ConvertTo-Json -Depth 10
(Invoke-RestMethod http://127.0.0.1:8000/v1/rerank -Method Post -ContentType 'application/json' -Body $body).results
```

- **The reply:** `results`, best first. Each has `index` (the document's place in your list),
  `relevance_score` and, unless turned off, `document`. A `usage` block counts tokens.
- **Scores are raw logits**, not probabilities: they can be negative, and higher is better. Compare
  them within one request. Batching and document order do not change them.
- **Limit: 32,768 tokens per query-document pair.** A longer pair gets HTTP 400
  (`context_length_exceeded`); it is not truncated. An empty `documents`, a missing `query` or a
  number as a document is also a 400.
- **It only reranks.** Chat, embeddings and other endpoints answer 501.

## Connecting a client

| Setting | Value |
|---|---|
| OpenAI-style base URL (OpenAI SDKs, Open WebUI, OpenCode, most agents) | `http://127.0.0.1:8000/v1` |
| Anthropic-style base URL (the Anthropic SDK; clients that add `/v1/messages` themselves) | `http://127.0.0.1:8000` |
| Model | The name `/v1/models` lists, such as `qwen3.8-27b` |
| API key | None, unless the server has one. A client that insists can be given any text, such as `none` |

The routes are `/v1/chat/completions`, `/v1/responses` and `/v1/messages`. Streaming and tools were
checked through all three on Qwen3.8-27B. A Messages client given the OpenAI-style base URL calls
`/v1/v1/messages` and gets 404.

For Messages tool search, send definitions in `tools` and set `defer_loading: true` on tools to
hold back until a `tool_reference` in a result selects them or `tool_choice` forces them by name.
Keep at least one tool active. [Messages and tool search](SUPPORT.md#messages-and-tool-search)

**OpenCode** was checked with this `opencode.json` in the project folder, against `qwen27-preview`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "brilliance/qwen3.8-27b",
  "provider": {
    "brilliance": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Brilliance",
      "options": { "baseURL": "http://127.0.0.1:8000/v1", "apiKey": "none" },
      "models": {
        "qwen3.8-27b": { "name": "Qwen3.8-27B IQ4R-L-V4", "tool_call": true, "reasoning": true,
                         "limit": { "context": 32768, "output": 4096 } }
      }
    }
  }
}
```

**Open WebUI** connects as an OpenAI API connection with the OpenAI-style base URL. Other clients
are not checked. One that lets you set the base URL and model name may work.

## Getting help

Report bugs and ask questions in the issue tracker at github.com/adamczhang/Brilliance. Check the
[known issues](SUPPORT.md#known-issues) first. Include:

- the release (`0.4.6`, or the commit in `MANIFEST.json`) and the Adrenalin driver version;
- the cards and the `-Bus` you gave;
- the profile and anything you changed in it;
- the exact command, with any key removed;
- the server's log from its start to the failure;
- for a server that stopped making progress, what `bin\brl-stacks.exe` prints (`tools\STACKS.md`).

Problems that upstream Radiance's Linux build has too belong at codeberg.org/StillDeadcode/radiance.

## Serving on the network, as a service, and reloading

### On the network

The server listens on `http://127.0.0.1:8000` unless told otherwise. To serve the network with a key:

```powershell
$env:MY_KEY = Read-Host 'API key'
.\serve.ps1 qwen27-preview -Listen 0.0.0.0 -ApiKey env:MY_KEY
```

Clients send the key as `Authorization: Bearer <key>` or `X-Api-Key: <key>`. `-ApiKey off` serves
with no key. Without `-ApiKey`, the profile's own setting stands (`host:` and the key under
`server:`). `.\serve.ps1 <profile> -Check` prints the host it resolved and why.

| Who | With a key | Without a key |
|---|---|---|
| Anyone who can reach the port | Health probes, the dashboard page, the terms pages | Also: inference on every model in the profile (a request loads a model), telemetry (`/metrics`, `/stats`, `/sessions`, `/server_info`, `/props`, `/history`), model pages and Sandbox chat |
| A key holder, from any address | Everything, including the admin routes | Not applicable |
| A browser or client on the server's own machine | Everything | Also: the admin routes that only read (`/diagnostics`, `/admin/fleet`), and model file paths, while no operator key is set |
| An operator key holder (`operator-key-env:`), from any address | Not applicable | Everything, including the admin routes that change the server |

- **One key for every role.** The key also opens the admin routes: loading, unloading and holding
  models, `/admin/reload`, `/diagnostics`, the fleet view, cache resets and model file paths. There
  is no inference-only key.
- **With keyless inference, set an operator key for administration.** Diagnostics, fleet status,
  model paths, loading, unloading, reloading, cache resets, LoRA and
  control vectors are refused, on the server's own machine too, until `server:` names the variable
  that holds the key: `operator-key-env: MY_OPERATOR_KEY`. Requests send it like an API key, and the
  dashboard asks for it once.
- **Web pages on another site are refused without a key.** To use the server from a web application
  in the browser, list its origin under `server:`: `cors-origin: [http://127.0.0.1:3000]`.
- **Without a key, the firewall decides who gets in.** Allow the port from the private network
  only; adding that rule is the administrator's job. A keyless server beyond loopback logs a
  warning at startup.
- `/health` and `/ping` answer keyless callers with `{"status": ...}` only, and never load a model.
  `?model=NAME` reports that model's state.
- **Behind a reverse proxy on the same machine,** set a key, or make the proxy pass the client's
  `Host` header unchanged (nginx: `proxy_set_header Host $host;`). Otherwise remote clients can look
  local and read the admin routes that only read. Put TLS at the proxy: the key itself is not encrypted.

### As a Windows service (preview)

`SERVICE.md` has the full steps. In short:

- The service runs as LocalSystem. From an elevated shell, unpack into a folder only administrators
  can change, such as `C:\Program Files\Brilliance`, and use full model paths. `-Install` refuses a
  program another account could change.
- Review `.\serve.ps1 <profile> -Install -WhatIf` first; it needs no elevation. Install with
  `.\serve.ps1 <profile> -Install` in an elevated PowerShell. Then check the log, `/health` and a
  test request.
- The service runs a copy of the profile at `%ProgramData%\Brilliance\<Name>\<Name>.yaml`. Edit
  that copy and reload to change a model.
- Not yet verified on a real install: the service manager install, key-file permissions, graceful
  stop, boot and shutdown, reinstall and restart-on-failure. A GPU stall can leave the process
  running without a restart.

### Terms of use, when you serve other people

Some model licences, such as LTX-2.5's and SDXL's, require whoever serves the model to pass its use
restrictions on as enforceable terms. The server shows a terms page at `/terms`, open without the
key. By default it is `TERMS-OF-USE.md`, a template carrying those restrictions. Before others use
your server:

1. Copy `TERMS-OF-USE.md`, name yourself as the operator, remove models you do not serve and add
   your own terms.
2. Set `terms-file:` under `server:` in your profile to your copy. A `.html` or `.htm` file is
   served as HTML (no scripts); anything else as plain UTF-8 text.
3. Restart the server. A file that is missing, empty, not UTF-8 or over 1 MiB stops the start.

The template is not legal advice. The terms are yours, as the operator.

### Reloading the profile

`tools\reload-server.ps1 -ProcessId <pid>`, or `POST /admin/reload`, rereads the YAML without a
restart. For `serve.ps1` that is the profile itself; for a service, its copy under
`%ProgramData%\Brilliance` (reload from an elevated shell). The script prints which file it is. The id is
the one the start printed, with one process per card as well.

- Changed models reload, removed ones unload and new ones are added.
- A change to `server:` or `cards:` is refused until a restart.
- `-Listen`, `-Port` and `-ApiKey` stay applied.

## The profiles

Speeds, memory needs and known limits for each model are in
[SUPPORT.md, "At a glance"](SUPPORT.md#at-a-glance). What is refused, and what to use instead, is in
[Not supported and refused](SUPPORT.md#not-supported-and-refused). **Recommended** marks the
profile to use for each model family and card count.

"Context x requests" gives the profile limits before any adjustment at load. All requests share one
KV cache, which can hold fewer tokens than the two multiplied (see the notes below).

| Profile | Model | Cards | Status | Context x requests | Drafting |
|---|---|---|---|---|---|
| `minicpm5-2b-1card` | MiniCPM5-2B IQ8R (text) | 1 | Qualified at 4 requests; 8 not soaked | 32K x 8 | DSpark |
| `qwen27-preview` | Qwen3.8-27B IQ4R-L-V4 | 1 | Qualified at 4 requests; 5 not soaked, **recommended** | 32K x 5 | DFlash2 |
| `qwen27-iq8r-1card` | Qwen3.8-27B IQ8R-V4 | 1 | Soak-clean | 16K x 4 | DFlash2 |
| `qwen27-iq8r-2card` | Qwen3.8-27B IQ8R-V4 | 2 | Soak-clean, **recommended** | 32K x 4 | DFlash2 |
| `flashnext-4card` | Qwen3.8-Flash-Next IQR-V4 | 4 | Supported, **recommended** | 256K x 8 | MTP |
| `flashnext-2card` | Qwen3.8-Flash-Next IQR-V4 | 2 | Supported, **recommended** | 256K x 8 | MTP |
| `flashnext-2card-512k` | the same, 512K context | 2 | Runs | 512K x 2 | MTP |
| `flashnext-1card` | Qwen3.8-Flash-Next IQR-V4 | 1 | Preview; needs about 80 GiB free RAM | 200K x 4 | MTP |
| `gemma4-31b-1card` | Gemma 4 31B a4 | 1 | Qualified | 32K x 2 | MTP |
| `gemma4-12b-1card` | Gemma 4 12B i8g | 1 | Qualified | 32K x 4 | MTP |
| `relic-y2k-20b-iq8r-v4-1card` | Relic-Y2K-20B-Chat IQ8R-V4 (text) | 1 | Preview, **recommended** | 32K x 1 | off |
| `inkling2-mini-iqr-v4-1card` | Inkling 2 Mini IQ4R-V4 (text, tools, pictures) | 1 | Preview, **recommended** | 128K x 4 | DFlash2 |
| `qwen36-35b-2card` | Qwen3.6-35B-A3B IQ8R | 2 | Qualified, **recommended** | 32K x 4 | MTP |
| `qwen4-35b-1card-df2` | Qwen4-35B-A3B IQ4R-V4 + DFlash2 (text, tools, pictures, video) | 1 | Preview, **recommended** | 200K x 4 | DFlash2, adaptive |
| `qwen4-35b-1card-16g` | Qwen4-35B-A3B IQ4R-V4 for a 16 GB card (text, tools, pictures, video) | 1 | Preview, **recommended** | 64K x 2 | DFlash2, adaptive |
| `qwen4-35b-2card-df2` | Qwen4-35B-A3B IQ4R-V4 + DFlash2 (text, tools, pictures, video) | 2 | Preview | 200K x 8 | DFlash2, adaptive |
| `ornith-1.5-9b-1card` | Ornith 1.5 9B (text, tools, pictures, video) | 1 | Preview, **recommended** | 128K x 8 | MTP 3 |
| `ornith-1.5-35b-1card` | Ornith 1.5 35B (text, tools, pictures, video) | 1 | Preview, **recommended** | 96K x 8 | MTP 2 |
| `ornith-1.5-122b-4card` | Ornith 1.5 122B (text, tools, pictures, video) | 4 | Preview, **recommended** | 224K x 8 | DFlash2 |
| `qwen4-35b-1card-df2-fixed` | the same | 1 | Preview; greedy text repeats exactly | 200K x 4 | DFlash2, fixed |
| `qwen4-35b-1card-mtp` | Qwen4-35B-A3B IQ4R-V4 (text, tools, pictures, video) | 1 | Preview | 200K x 4 | MTP |
| `qwen4-35b-iq8r-2card` | Qwen4-35B-A3B IQ8R (text, tools) | 2 | Preview | 200K x 8 | MTP |
| `qwen4-35b-iq8r-df2-2card` | Qwen4-35B-A3B IQ8R + DFlash2 (text, tools, pictures, video) | 2 | Preview, **recommended** | 200K x 8 | DFlash2 |
| `qwen4-35b-iq4r-2card` | Qwen4-35B-A3B IQ4R-v4, rkcth's (text, tools) | 2 | Preview | 200K x 12 | MTP |
| `muse-glimmer-30b-2card` | Muse Glimmer 30B IQ8R (text, pictures, video in) | 2 | Preview, **recommended** | 32K x 4 | DFlash |
| `muse-glimmer-1.5-30b-ktq-1card` | Muse Glimmer 1.5 30B KTQ-v1 m500, keptn's (text, tools, pictures, video in) | 1 | Preview | 1M x 8 | DFlash2 |
| `muse-glimmer-1.5-30b-ktq-2card` | Muse Glimmer 1.5 30B KTQ-v1 h650, keptn's (text, tools, pictures, video in) | 2 | Preview | 1M x 8 | DFlash2 |
| `muse-glimmer-1.5-30b-ktq-2card-h700` | Muse Glimmer 1.5 30B KTQ-v1 h700, keptn's (text, tools, pictures, video in) | 2 | Preview | 1M x 8 | DFlash2 |
| `muse-glimmer-1.5-30b-ktq-2card-m555` | Muse Glimmer 1.5 30B KTQ-v1 M555 (text, tools, pictures, video in) | 2 | Preview | 1M per request, eight shared slots | DFlash2 |
| `muse-glimmer-1.5-30b-ktq-1card-m595` | Muse Glimmer 1.5 30B KTQuant v2.2 M595 (text, tools, pictures, video in) | 1 | Preview, **recommended** | 1M per request, eight shared slots | DFlash2 |
| `muse-glimmer-1.5-30b-ktq-2card-m595` | Muse Glimmer 1.5 30B KTQuant v2.2 M595 (text, tools, pictures, video in) | 2 | Preview, **recommended** | 1M per request, eight shared slots | DFlash2 |
| `muse-glimmer-1.5-30b-2card` | Muse Glimmer 1.5 30B IQ8R (text, tools, pictures, video in) | 2 | Preview | 256K x 8 | DFlash2 |
| `muse-glimmer-1.5-30b-u5-1card` | Muse Glimmer 1.5 30B U5 (text, tools, pictures in) | 1 | Preview | 256K x 16 | DFlash2, adaptive |
| `hy41-ktq-2card` | Hy4.1 Flash KTQ M350 (text, tools, pictures, video) | 2 | Preview, **recommended** | 64K, 8 slots sharing about 1.3 contexts | DFly2.1 |
| `hy41-4card` | Hy4.1 Flash INT4 by dad-vibes (text, tools, pictures, video) | 4 | Preview | 32K, 8 slots | DFly2.1 |
| `hy41-iqr-4card` | Hy4.1 Flash IQR-V4 4.66 bpw V2 by Pearcenator (text, tools, pictures, video) | 4 | Preview, **recommended** | 64K per request, up to 16 sharing KV | DFly2.1 |
| `hy41-ktq-4card` | Hy4.1 Flash KTQ M350 (text, tools, pictures, video) | 4 | Preview | 64K x 8 planned | DFly2.1 |
| `hy4-4card-m410` | Hy4-flash EXL3-V3 m410 (text, tools, pictures, video) | 4 | Preview, **recommended** | 64K x 8 | DFly2 |
| `hy4-2card-m300` | Hy4-flash EXL3-V3 m300 (text, tools, pictures, video) | 2 | Preview | 32K x 2 | DFly2 |
| `hy4-2card-m300-batch2048` | Hy4-flash EXL3-V3 m300, smaller prefill batches (text, tools, pictures, video) | 2 | Preview, **recommended** | 32K x 2 | DFly2 |
| `nemochonk-nano-iq2r-xl-df2-1card` | Nano IQ2R-XL with pictures | 1 | Preview, **recommended** | 32K x 1 | DFlash2 |
| `nemochonk-nano-iq2r-xl-df2-2card` | Nano IQ2R-XL with pictures | 2 | Preview | 32K x 1 | DFlash2 |
| `nemochonk-flash-pruned-iq3r-gptq-4card` | Pruned Flash GPTQ with pictures | 4 | Preview | 32K x 1 | MTP 3 and suffix |
| `nemochonk-nano-ktq-next-m382-2card` | Nano M382 with pictures | 2 | Preview, **recommended** | 32K x 8 | HEPH, adaptive MTP, WHT6 |
| `nemochonk-nano-ktq-next-m382-4card` | Nano M382 with pictures | 4 | Preview | 32K x 8 | HEPH, MTP |
| `nemochonk-nano-ktq-2card-mtp` | Nano H385 with pictures | 2 | Preview | 32K x 1 | adaptive MTP |
| `nemochonk-flash-pruned-4card` | Pruned Flash IQ3R-S with pictures | 4 | Preview, **recommended** | 32K x 1 | MTP 3 and suffix |
| `deepseek41-4card-pearcenator-v2` | DeepSeek 1214 V2 with pictures | 4 | Preview, **recommended** | 32K x 1 | DSpark proposes 5, verifies 3 for greedy requests or 1 to 5 with sampling, and reuses matching text |
| `nemochonk-nano-2card` | NemoChonk Nano IQ8R (text, tools, pictures) | 2 | Preview | 32K x 1 | MTP 2 |
| `nemosand-nano-2card` | NemoSand Nano H385 Q8_0 (text) | 2 | Preview | 4K x 8 | MTP 3 |
| `nemosand-nano-2card-long` | the same, prefix cache on | 2 | Preview | 128K x 2 | MTP 3 |
| `nemosand-nano-4card` | the same, on four cards | 4 | Preview | 4K x 8 | MTP 3 |
| `hy4-4card-dfly-u4` | Hy4-flash IQR-V4 u4 (text, tools, pictures, video) | 4 | Preview | 64K x 8 | DFly2 |
| `hy4-2card` | Hy4-flash IQR-V4 u3 (text, tools) | 2 | Preview | 8K x 1 | off |
| `deepseek41-4card-wave4` | DeepSeek-V4.1-Flash-1214 IQR-V4 u2fast (text, pictures), 52 GiB pool with recorded expert activity | 4 | Preview | 32K x 1 | DSpark 5 |
| `deepseek41-4card-heat36` | DeepSeek-V4.1-Flash-1214 IQR-V4 u2fast (text, pictures), 42 GiB pool with recorded expert activity | 4 | Alternative | 32K x 1 | off |
| `deepseek41-4card-pool36` | DeepSeek-V4.1-Flash-1214 IQR-V4 u2fast (text, pictures), 42 GiB pool without a recording | 4 | Alternative | 32K x 1 | off |
| `deepseek41-2card` | IQR-V4 u2fast (text, pictures), one process per card | 2 | **Recommended** | 32K x 1 | off |
| `deepseek41-2card-oneproc` | the same, one process | 2 | Unverified on 1214 | 32K x 1 | off |
| `ernie55-4card-iq3rs-ppc-dspark` | ERNIE-5.5-Flash-Preview IQ3R-S (text, tools), one process a card | 4 | Preview, **recommended** | 32K x 1 | DSpark |
| `ernie55-4card-iq3rs-dspark` | the same, one process | 4 | Preview | 16K x 1 | DSpark |
| `ernie55-4card-ppc` | ERNIE-5.5-Flash-Preview MXFP4 experts, IQ8R trunk (text, tools), one process per card | 4 | Preview | 16K x 1 | DSpark 7 adaptive |
| `ernie55-4card` | ERNIE-5.5-Flash-Preview IQ8R trunk (text, tools), one process | 4 | Preview | 16K x 1 | off |
| `ernie55-2card-iqr` | ERNIE-5.5-Flash-Preview, eniga's IQR-V4 (text, tools) | 2 | Preview, **recommended**; start with about 95 GiB free RAM | 128K x 4 | DSpark |
| `glm53-flash-4card-ppc-decode-mtp` | GLM-5.3-Flash IQR-V4 + native MTP (text, tools, pictures), one process a card | 4 | Preview, **recommended** | 64K x 1 | MTP 2 |
| `glm53-flash-4card-ppc-decode` | GLM-5.3-Flash IQR-V4 (text, tools, pictures), one process a card | 4 | Preview, smaller download | 64K x 1 | off |
| `glm53-flash-4card-ppc` | the same, staged prefill | 4 | Preview | 64K x 1 | off |
| `glm53-flash-4card` | GLM-5.3-Flash IQR-V4 (text, tools, pictures), one process | 4 | Preview | 64K x 1 | off |
| `gpt-oss-120b-iq4r-v4-4card` | GPT-OSS 120B IQ4R-V4 (text, reasoning, Harmony tools) | 4 | Preview, **recommended** | 32K x 4 | off |
| `mistral-medium-35-4card` | Mistral Medium 3.5 128B Q4_K_M + EAGLE drafter file (text, tools) | 4 | Preview (not in the recommended list) | 32K x 2 | EAGLE |
| `mistral-medium-35-4card-eagle` | the same, with EAGLE named explicitly | 4 | Preview | 32K x 2 | EAGLE |
| `mistral-medium-35-4card-q4ks-eagle` | Mistral Medium 3.5 128B Q4_K_S, EAGLE in the same file | 4 | Preview | 32K x 2 | EAGLE |
| `mistral-medium-35-4card-vision` | Mistral Medium 3.5 128B Q4_K_M with Pixtral and EAGLE | 4 | Preview | 32K x 1 | EAGLE |
| `ministral3-3b-1card` | Ministral 3 3B bf16, converted yourself (text, tools, pictures) | 1 | Runs | 32K x 4 | off |
| `qwen-image-1card` | Qwen-Image 2.1 IQ8R (pictures) | 1 | Qualified for generation | to 2048x2048 | off |
| `ideogram-46-dev-iq8r-v4-1card` | Ideogram 4.6 Dev IQ8R-V4 ([fetch, local setup and licence](SUPPORT.md#ideogram-46-dev-iq8r-v4)) | 1 | Qualified for generation and one-reference editing | 1 image, up to 1,048,576 pixels | off |
| `flux3-klein-1card` | FLUX.3 [klein] IQ8R (pictures, edits) | 1 | Preview | to 2048x2048 | off |
| `krea2-turbo-1card` | Krea 2 Turbo IQ8R (pictures) | 1 | Preview | to 2048x2048 | off |
| `sdxl-1card` | SDXL base 1.0 bf16 (pictures) | 1 | Qualified for generation | - | off |
| `ltx-2.5-1card` | LTX-2.5 distilled IQ8R (video with sound) | 1 | Qualified with `h264_mf` | 6.7 s x 1 | off |
| `embeddinggemma2-1card` | EmbeddingGemma 2 bf16 (`/v1/embeddings`) | 1 | Qualified | 8,192 tokens x 64 | off |
| `qwen3-asr-1card` | Qwen3-ASR 1.7B bf16 (`/v1/audio/transcriptions`, `/v1/realtime`) | 1 | Qualified | 16 at once | off |
| `nemotron-rerank-1card` | Nemotron 3.5 Rerank 8B BF16 (`/rerank`) | 1 | Qualified | 32,768 tokens a pair | off |
| `nemotron-bolt-e4b-i8g-1card` | Nemotron 3.5 Bolt E4B I8G (text, tools, pictures, video, audio) | 1 | Preview, **recommended** | 65,536 tokens × 8 | Adaptive DFlash, depth 7 |
| `nemotron-bolt-e4b-a4-1card` | Nemotron 3.5 Bolt E4B A4 (text, tools, pictures, video, audio) | 1 | Preview | 65,536 tokens × 4 | Fixed DFlash, depth 7 |
| `nemotron-bolt-74b-2card` | Nemotron 3.5 Bolt 74B-A9B W4A8 (text, tools, pictures, video) | 2 | Preview, **recommended** | 40,960 tokens × 4 | Adaptive LiLiCorr, depth 7 |
| `nemotron-cascade-3-30b-iq6r-1card` | Nemotron Cascade 3 30B IQ6R, kr4ckhe4d's (text, tools) | 1 | Preview, **recommended** | 256K x 4 | off |
| `nemotron-cascade-3-30b-iq4r-1card` | Nemotron Cascade 3 30B IQ4R-V4, freqmodn's (text, tools) | 1 | Preview | 256K x 4 | off |
| `ling-sante-w4a8-2card` | Ling 3.0 Flash Sante W4A8 | 2 | Preview | 65,536 tokens × 1 | Fixed native MTP, depth 2 |
| `ling-sante-w4a8-4card` | Ling 3.0 Flash Sante W4A8 | 4 | Preview, **recommended** | 65,536 tokens × 8 | Fixed native MTP, depth 2 |
| `ling-sante-exl3-m300-2card` | Ling 3.0 Flash Sante EXL3-V3 m300 | 2 | Preview, **recommended** | 98,304 tokens × 4 | Fixed native MTP, depth 2 |
| `ling-sante-exl3-m300-4card` | Ling 3.0 Flash Sante EXL3-V3 m300 | 4 | Preview | 65,536 tokens × 8 | Fixed native MTP, depth 3 |
| `sandbox` | One entry for each one-process profile | as `-Bus` names | Preview | as each profile | as each profile |

### Notes on the profiles

- **One process per card (PPC)** can increase the pin budget. Both layouts can
  stream experts. The server chooses a layout automatically unless the profile
  specifies one. Run `-Advise` to compare memory plans and check the actual tiers
  after loading. See [pinning and streaming](MEMORY.md#4-one-process-a-card).
- **How much fits in the KV cache** on the test machine: five full 32K requests for `qwen27-preview`
  and eight for `minicpm5-2b-1card`, 55.6K tokens for `qwen27-iq8r-1card`, 262K for `flashnext-2card`
  and 919K for `flashnext-4card`. Your startup log prints your figure (`kv cache ... tokens`).
- **Model files.** Each profile's comment names the file and its SHA-256. Edit its `model:` line to
  where the file is, or use `-Fetch` for available downloads. If you already have Gostar77's
  Qwen4 IQ6R container, see the [local profile notes](SUPPORT.md#qwen4-35b-a3b-iq6r-with-mtp-gostar77s).
- **Thinking models.** Qwen3.6 and Qwen3.8 think before answering by default, and the thinking
  counts against a client's token limit.
- **Qwen-Image** edits (`/v1/images/edits`) sometimes come out with colour noise. Retry with another
  seed ([known issue 13](SUPPORT.md#known-issues)). Its licence allows research and evaluation only.
- **Flash-Next on two cards:** `flashnext-2card` is the safe choice. The server re-sends the
  occasional lost write ([known issue 1](SUPPORT.md#known-issues)). Two opt-in speed-ups:
  - `-Env BRILLIANCE_TP2_PIPELINE=1` overlaps a long prompt's card-to-card exchanges with its
    computation. Greedy tokens are unchanged.
  - `tp-wire: wht6` in a copy of the profile compresses the exchanges: about 10% faster prefill for
    32K-128K prompts, but greedy text can change.
- **Flash-Next with several requests:** answers can vary slightly when requests share a step
  ([known issue 8](SUPPORT.md#known-issues)). To compare, repeat one request from the same cache state.
- **DeepSeek-V4.1-Flash-1214** (`deepseek41-*`) replaces the deprecated 1017 model.
  - Use `deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad` (251.94 GiB) and
    `deepseek41-1214-minja.jinja` from `Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD`.
    If you have a saved 1017 profile, select the new profile and update both paths together.
  - For the original file, use `deepseek41-4card-wave4` with at least 90 GiB available RAM for five-token DSpark.
    For prose, use `deepseek41-4card-heat36` with at least 80 GiB available RAM and drafting off.
  - For the recommended four-card [V2 profile](SUPPORT.md#deepseek-v41-flash-1214-iqr-v4-u2fast),
    use the separate V2 file and its matching template. Allow 78 GiB available RAM.
  - Both recommended layouts run one process per card and serve one request at a time
    with text and optional still pictures in a 32,768-token context. The two-card profile keeps drafting off. Its
    `deepseek41-2card-oneproc` alternative runs both cards in a single process.
  - Keep the model on a fast local SSD. Both layouts read n-grams from it. The two-card layout can also read overflow experts.
    Four-card V2 requires all routed experts to fit VRAM and the 32 GiB pinned pool.
    Leave at least 6 GiB of host RAM free after the load.
- **ERNIE-5.5:** the IQ3R-S profiles are lossier than the IQ8R/MXFP4 ones but over twice as fast;
  every checkable answer was correct on both. One request at a time.
- **GLM-5.3:** thinking cannot be turned off; `reasoning_effort: low` is the nearest. All four profiles accept pictures. The profiles with one process per card use host RAM for vision.
- **Mistral Medium 3.5:** the vision profile uses EAGLE by default. `-Fetch` gets the drafter and the
  4.99 GiB Pixtral picture tower from their separate repositories. `-Draft off` disables drafting
  and keeps pictures available in the vision profile.
- **Sandbox:** a request or Sandbox Start can load any of its models, and models stay loaded
  together when they fit. With `.\serve.ps1 sandbox -Bus 3,9` the launcher drops entries that need
  more than two cards. Switching to LTX on one card once gave a VRAM-admission 503; LTX worked when
  loaded first.
- **Environment variables:** a profile's `# brilliance-env: NAME=VALUE` lines and
  `-Env NAME=VALUE[,...]` set variables starting `GPU_`, `HIP_`, `AMD_`, `BRILLIANCE_` or
  `RADIANCE_`, for the server only. `HIP_VISIBLE_DEVICES` is refused (use `-Bus`), as is any name
  containing `KEY`, `TOKEN`, `SECRET` or `PASSWORD`. `-WhatIf` prints what a start would set and run.
- **`kv-cache-dtype: i8`** shrinks the KV cache by about 44%: 5.3 GiB instead of 9.4 GiB at 32K x 4
  on Qwen3.8-27B.
- **Removed profiles:** [Profiles removed in 0.4.1](SUPPORT.md#profiles-removed-in-041) gives the
  replacement for each. Older files and profiles are refused by name, with their replacement
  ([Deprecated and unsupported models](SUPPORT.md#deprecated-and-unsupported-models)).

## Measured on Qwen3.8-27B

One R9700 at -20% board power, -50 mV and the stock VRAM clock (2518 MHz):

- Decode: about 30 tokens/s plain and about 86 with DFlash2, for one request.
- 100 short requests at 32K x 4 with DFlash2, 4 at a time: all completed, median latency 0.87 s.
- The API checks (`win\tools\qualify_api.py` in the source) pass: Chat Completions, Responses and
  Messages, streamed and whole; tool calls and their results; clients that disconnect mid-request;
  malformed requests; concurrent conversations that never cross; a long tool loop; and a picture
  and an H.264 clip, both described correctly.

## Known limits

The [known-issue table](SUPPORT.md#known-issues) lists every limit with its status and next check.

| Limit | What it means for you |
|---|---|
| **Cards** | GPU code for gfx1201 and gfx1200 only. Tested on the R9700. The RX 9070 and RX 9060 families are a preview the maintainers have not run; on a 16 GB card use the `-16g` profiles (the README's "16 GB cards" table). |
| **No peer-to-peer between cards** | Multi-card traffic goes through pinned host memory. Leave `p2p:` at `auto`; `p2p: on`, which some upstream recipes set, refuses to start. |
| **Pinned-memory limit** | A process can pin about the shared-memory budget divided by the cards it sees, less 2 GiB. A pin larger than the RAM available at that moment, less 1 GiB, is refused. `MEMORY.md` has the figures. |
| **HIP virtual memory** | On with one card visible: the KV cache grows as needed, and a model can be parked to make room. Off with more than one visible device: the KV cache takes its whole size at start, and switching models reloads from the file. The startup log says which. `BRILLIANCE_VMM=0` turns it off. |
| **Other programs on a serving card** | A browser or app set to use an R9700 takes some of its memory. Startup names them and stops if a card would be short. Set them to Power saving in Windows Settings > System > Display > Graphics, or give that card a larger reserve with `memory.card-headroom-mib`. |
| **Flash-Next on two cards** | A write to host memory is lost now and then; the server re-sends it, at about 4% of decode speed. A block it cannot recover stops the server with exit status 70. |
| **Long-run stability** | Unproven on the current Flash-Next two- and four-card profiles. Don't stop a four-card server mid-prompt while a large build runs beside it: that case is untested. |
| **Flash-Next on one card** | Needs about 80 GiB of free RAM and does not speed up with more requests at once. |
| **Drafting and greedy text** | At temperature 0, drafting (EAGLE, MTP, DFlash2, DFly2, DSpark) can word an answer differently from `-Draft off` on some models; the answer stays correct. With an adaptive draft window the wording can also change from run to run. Mistral, Ornith, Nemotron and Ling W4A8 give the same text either way. `-Env BRILLIANCE_EXACT_VERIFY=1` makes `hy4-4card-m410`, `hy4-4card-dfly-u4` and Flash-Next match, at some decode speed; ERNIE, Qwen4, Qwen3.8-27B, Inkling, Ling EXL3 and `hy4-2card-m300` still differ with it. For repeatable text use `-Draft off`, or `qwen4-35b-1card-df2-fixed` ([known issue 5](SUPPORT.md#evidence-notes-for-numbered-issues)). |
| **First start after unpacking** | With Windows Security's cloud-delivered protection on (the default), the first server start of a new release can sit for two to three minutes on a busy machine with nothing new in its window or log. Defender sends each new plugin DLL for a cloud check (event 2050 in Windows Defender's Operational log) and holds the load until the answer comes. It happens once per unpacked copy: later starts reach the model load in about a second. After 20 s with nothing new, a start in a console prints `serve: Windows Security is checking the new files. This happens once after unpacking and can take a few minutes.`, and Desktop shows the same line under **Starting the model**. Wait; don't stop the server. |
| **Video generation** | Qualified with Windows' encoder: set `BRILLIANCE_H264_ENCODER=h264_mf`. The default tries AMD's `h264_amf` first, which is not qualified and can pick the integrated GPU. |
| **Speech synthesis and music** | Not supported: `/v1/audio/speech` answers 501. |
| **Dashboard card readings** | Load and power come from the AMD driver (ADL). Without it they show as not available. |
| **Startup link report** | PCIe speeds beyond each card's own link print "?": Windows does not report them. |

**A model named by repository id** (`model: owner/name`) is downloaded whole when it loads, into
`download-dir:` under `server:`, else `BRILLIANCE_HF_CACHE`, else `XDG_CACHE_HOME\radiance\hf`, else
`%LOCALAPPDATA%\radiance\hf`. The repository must hold one top-level `.rad`, or one checkpoint
folder. One with several containers, such as `StillDeadcode/qwen3.8-27b-iqr-v4`, is refused before
any download: fetch the one file instead with `-Fetch`. Each load checks the repository for
changes; set `model-revision:` to a tag or commit to pin the weights you reviewed.

**Converting models.** `rad-convert` runs on the CPU only, and refuses `--gpus`. Its recipes are in
`share\radiance\recipes`. `bin\rad-export.cmd` turns a finetune into a container with the stock
model's recipe. It needs Python 3, plus torch and safetensors to fold in a LoRA adapter. Run
`.\bin\rad-export.cmd --list-recipes` to list the recipes, and export with the finetune's folder and
`-o OUTPUT.rad`.

**Serving without a card.** `.\serve.ps1 minicpm5-2b-1card -Cpu` uses the CPU kernels and no GPU,
with drafting off. `-Cpu` takes no `-Bus`. Without `-Cpu`, a start that would leave the server no
card is refused, so a failed card never turns into a CPU server unasked. MiniCPM5-2B is a Preview on
the CPU; EmbeddingGemma 2 is Qualified there. A CPU-only package (`-win64-cpu`) can be built from source.

## What is in this package

| Path from the package folder | What it holds |
|---|---|
| `README.txt` | Desktop and API launch instructions and folder requirements |
| `docs/DASHBOARD.md` | Desktop and browser dashboard guide |
| `docs/SUPPORT-UPLOADS.md` | Prepare a support report |
| `docs/PREVIEW.md` | This quick start |
| `docs/SUPPORT.md` | Every model's status, memory and speed; known issues; what is refused |
| `docs/MEMORY.md` | Pinned memory, RAM and cards: the limits and how much RAM each profile needs |
| `docs/REFERENCE.md` | Every setting: YAML keys, script parameters, tool flags, environment variables |
| `docs/SERVICE.md` | Running the server as a Windows service (preview) |
| `docs/TERMS-OF-USE.md` | The terms-of-use template served at `/terms` |
| `MANIFEST.json` | The source commit, toolchain, HIP runtime, build driver and every file's SHA-256 |
| `share\doc\radiance` | `LICENSE`, `NOTICE`, and `third_party` with the licences of what the package carries |

`share\doc\radiance\third_party\THIRD-PARTY.md` lists each DLL in `bin\`, the libraries built into
it, their licences and where their source is. FFmpeg is LGPL, linked dynamically. The distribution
basis for AMD's Windows HIP runtime DLL is still open ([known issues](SUPPORT.md#known-issues)).

### Model licences

**NemoSand Nano** uses Mistral 5 Ecosystem, DeepSeek MIT and RNA4219 MITNC-1.0
terms. Review `/terms/licenses/nemosand` before serving. The component notice and
Section 2 exclusion ship in `share/doc/radiance/third_party/NemoSand.LICENSE`.
Keep that notice with copies and derivatives.

The models are not in the package. Each model's own licence governs; this is not legal advice. The
server shows each licence's full text at `/terms/licenses`, and the same files are in
`share\doc\radiance\model-licenses`. "Pass on" means `TERMS-OF-USE.md` carries use restrictions you
must pass to the people you serve.

**No use restrictions to pass on:**

| Model (repository) | Licence |
|---|---|
| Qwen3.8-27B (`StillDeadcode/qwen3.8-27b-iqr-v4`) | Apache 2.0 |
| MiniCPM5-2B IQ8R (`StillDeadcode/minicpm5-2b-iq8r`) | Apache 2.0 |
| Qwen3-ASR 1.7B (`Qwen/Qwen3-ASR-1.7B-hf`) | Apache 2.0 |
| Gemma 4 31B a4 and 12B i8g (`keptn/gemma4-31b-a4`, `keptn/gemma4-12b-i8g`) | Apache 2.0, as Google's Gemma 4 |
| Qwen3.6-35B-A3B IQ8R (`StillDeadcode/qwen3.6-35b-a3b-iq8r`) | Apache 2.0 |
| Ministral 3 3B Instruct (`mistralai/Ministral-3-3B-Instruct-2512-BF16`) | Apache 2.0 |
| ERNIE-5.5-Flash-Preview (`gostar77/ernie-5.5-flash-iq8r-dspark-radiance`) | Apache 2.0, as Baidu's release |
| Qwen4-35B-A3B (`davetha/...`, `StillDeadcode/qwen4-35b-a3b-iq8r-rtn`, `rkcth/...`) | Apache 2.0, as stated by each container's maker. RadixArk's DFlash2 drafter, merged into two of them, states no licence |
| Qwen4-35B-A3B IQ6R + MTP (historical `gostar77/qwen4-35b-a3b-iq6r-radiance` download) | Apache 2.0 applies to existing copies |
| Nemotron 3.5 Rerank 8B (`nvidia/Nemotron-3.5-Rerank-8B-BF16`) | OpenMDW 1.1: a copy you pass on keeps the licence and notices |
| Nemotron 3.5 Bolt E4B I8G and A4, and 74B-A9B W4A8 | OpenMDW 1.1. E4B's Gemma 4 base is Apache 2.0. Keep the applicable licences and notices when passing on a copy |
| Nemotron Cascade 3 30B (`kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R`, `freqmodn/Cascade-3-30B-A3B-rad-iq4r-v4`) | OpenMDW 1.1: a copy you pass on keeps the licence and notices. kr4ckhe4d's file was calibrated on chats from HuggingFaceH4/no_robots (CC-BY-NC-4.0), as [its model card](https://huggingface.co/kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R) says |
| GLM-5.3-Flash IQR-V4 (`animusnull/glm-5.3-flash-iqr-v4` and `AustinM731/glm-5.3-flash-iqr-v4-mtp`) | MIT, Copyright (c) 2026 Z.AI Co., Ltd: a copy keeps the notice and licence |
| GPT-OSS 120B IQ4R-V4 (`AustinM731/gpt-oss-120b-iq4r-v4`) | Apache 2.0 |
| Relic-Y2K-20B-Chat (`dad-vibes/ChatY2K-IQ8R-V4-Radiance`) | Apache 2.0 |
| Ornith 1.5 (`keptn/ornith-1.5-9b-iq8r`, `keptn/ornith-1.5-35b-a3b-w4a8`, `keptn/ornith-1.5-122b-w4a8-dflash2`) | MIT, Copyright (c) 2026 deepreinforce.ai. The 122B DFlash2 drafter is Apache 2.0 |
| Ling 3.0 Flash Sante (`keptn/ling-3.0-flash-sante-w4a8`, `keptn/ling-3.0-flash-sante-exl3`) | MIT, Copyright (c) inclusionAI |
| DeepSeek-V4.1-Flash-1214 (`Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD`) | MIT, Copyright (c) 2023 DeepSeek: a copy keeps the notice and licence |

None of these repositories is gated; of the ones below, only those marked **Gated** are. Community containers are conversions, not releases of the
original makers. bakon3's DeepSeek container is under the same MIT licence but edits 18
attention-output projections to remove the model's refusal direction ("abliterated"), so it
refuses less than DeepSeek's model.

**Use restrictions or commercial conditions:**

| Model (repository) | Licence | What applies |
|---|---|---|
| Ideogram 4.6 Dev (`dad-vibes/Ideogram-4.6-dev-IQ8R-V4-Radiance`) | Ideogram Non-Commercial Model Agreement | Non-commercial use and limited commercial rights for qualifying businesses under US$1 million in annual revenue. Commercial Model Services and charging for copies of the weights require a separate written agreement. Pass on the [terms, Acceptable Use Policy and container notice](TERMS-OF-USE.md#ideogram-46-dev-pictures). |
| Qwen3.8-Flash-Next (`StillDeadcode/qwen3.8-next-flash-iqr-v4`) | Qwen Community License 1.0 | A business selling model inference or fine-tuning to others, or an AI work-assistant business, needs a licence from Qwen before commercial use (model-business@notice.qwencloud.com). Internal use needs none. A product over 100 million monthly users or US$20 million monthly revenue must show the model's name. Nothing to pass on. |
| Hy4.1 Flash (`Pearcenator/Hy4.1-flash-IQR-V4-4.66bpw-RAD`, `dad-vibes/Hy4.1-Flash-INT4-W4A8-FP8-rad-DFLY2`, `Dyluhn/Hy4.1-flash-KTQ-3.5bpw-radiance`) and Hy4-flash (`keptn/hy4-flash-exl3`, `keptn/hy4-flash-iqr`) | Tencent Hy License 1.0 | A business giving others general model access needs a licence from Tencent once its revenue exceeds US$50 million in 12 months, or above 100 million monthly users (hy_partners@tencent.com). Internal use is excepted. A copy keeps the licence and `NOTICE` attributions. Nothing to pass on. |
| Mistral Medium 3.5 (`dad-vibes/Mistral-Medium-3.5-128B-*-rad`: Q4_K_M, Q4_K_S-EAGLE, EAGLE, vision) | Mistral AI Modified MIT | No rights for a company, or the user's employer, whose monthly revenue exceeded US$20 million the month before: it needs a commercial licence (sales@mistral.ai). A copy keeps the notices. **Pass on.** |
| NemoChonk Nano and Flash (`danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance`, `Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-GPTQ-RAD`, `1337Hero/nemochonk-nano-native-radiance`, `keptn/nemochonk-nano-95B-a7b-preview-ktq`, `EuLocal-Ai/NemoChonk-Flash-422B-A24B-IQ8R-Radiance`, `Pearcenator/NemoChonk-Flash-422B-IQ3R-RAD`, `gostar77/NemoChonk-Flash-422B-IQ3R-Pruned-RAD`) | Mistral 5 Ecosystem Open-Weight License | A Model as a Service business, or a group with over US$1 billion revenue in 12 months, needs a commercial licence from Mistral before use (https://mistral.ai/contact/). Section 3 excepts temporary internal tests. A copy keeps the notices. |
| Inkling 2 Mini (`StillDeadcode/inkling-2-mini-iq4r-v4`) | Apache 2.0 | Thinking Machines' Model Acceptable Use Policy applies (https://thinkingmachines.ai/model-acceptable-use-policy/). |
| EmbeddingGemma 2 (`google/embeddinggemma-2`) | Apache 2.0 | The Gemma Prohibited Use Policy. **Pass on.** |
| Muse Glimmer 30B (`StillDeadcode/muse-glimmer-30b-iq8r-dflash`) | Apache 2.0 | Meta's Muse Glimmer Usage Policy: you must not use it, or let others use it, for the uses it lists. **Pass on.** |
| Muse Glimmer 1.5 30B (`Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance`) | Apache 2.0 | Meta's Muse Glimmer Usage Policy: you must not use it, or let others use it, for the uses it lists. **Pass on.** |
| Muse Glimmer 1.5 30B KTQ-v1 (`keptn/muse-glimmer-1.5-30b-ktq`) | Apache 2.0 | Meta's Muse Glimmer Usage Policy: you must not use it, or let others use it, for the uses it lists. **Pass on.** |
| Muse Glimmer 1.5 30B U5 (`Tangenius/Muse-Glimmer-1.5-30B-U5-DFlash2-Radiance`) | Apache 2.0 | Meta's Muse Glimmer Usage Policy: you must not use it, or let others use it, for the uses it lists. **Pass on.** |
| SDXL 1.0 | CreativeML Open RAIL++-M | Hosting allowed. The use restrictions of paragraph 5 and Attachment A must be passed on as enforceable terms. **Pass on.** Its CLIP tokenizer is OpenAI's, MIT. |
| LTX-2.5 distilled (`StillDeadcode/radiance-ltx-2.5-distilled-iq8r`) | LTX-2.x Community License (Lightricks) | **Gated.** Free under US$10M yearly revenue; above it, only non-commercial use without a paid licence (licensing@ltx.io). Use restrictions apply to the model and its videos. **Pass on.** Videos must say plainly they are machine-made; keep the AI-generated marking Brilliance writes into every MP4. |
| FLUX.3 [klein] (`StillDeadcode/radiance-flux-3-klein-iq8r`) | FLUX Kommunity License (Black Forest Labs) | **Gated.** Non-commercial, except a Qualifying User under US$5M yearly revenue may use the pictures commercially, with content filtering or review and AI disclosure where the law requires. **Pass on.** |
| Krea 2 Turbo (`StillDeadcode/krea-2-turbo-radiance-iq8r`) | Krea 2 Community License | **Gated.** Commercial use only under US$1M yearly revenue; above it, an enterprise licence (opensource@krea.ai). Content filtering required. A copy's name starts with "Krea". **Pass on.** |
| Qwen-Image 2.1 (`StillDeadcode/radiance-qwen-image-2.1-iq8r`) | Qwen RESEARCH LICENSE AGREEMENT | Research and evaluation only; commercial use needs a licence (model-business@notice.qwencloud.com). A derived model must say "Built with Qwen" or "Improved using Qwen". **Pass on** the non-commercial limit. |

More on the gated and restricted ones:

- **Gated repositories:** each user accepts the licence on its Hugging Face page with their own
  account and downloads with their own token (`HF_TOKEN`). Brilliance accepts nothing on your behalf.
- **LTX-2.5:** the operator is responsible for AI-disclosure laws such as the EU AI Act and the
  California AI Transparency Act. Do not remove disclosure, metadata, watermark or provenance
  features (section 6). Brilliance adds no visible watermark.
- **Qwen-Image:** a copy passed on carries the licence and the notice "Qwen is licensed under the
  Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co.,
  Ltd. All Rights Reserved." Export-control laws apply, and "Qwen" may not be the main name of a
  derived product.
- **FLUX.3 and Krea 2:** a copy passed on carries the licence and its notice. Their text encoders
  (Qwen3-VL-4B) are Apache 2.0.
- **Modified copies:** the LTX, FLUX, Krea, Qwen-Image, Hy4 and Mistral containers are re-encoded
  copies, not official releases of their makers, and not endorsed by them.

### H.264

`THIRD-PARTY.md`, "H.264", has the full text.

- The package ships no H.264 encoder (no OpenH264, no x264). Its FFmpeg keeps only two thin
  wrappers over encoders their makers license: `h264_amf` (AMD's hardware encoder, with the AMD
  driver) and `h264_mf` (Windows' Media Foundation encoder, missing from Windows "N" editions
  without the Media Feature Pack). Their vendors' licences cover H.264 output through them.
- H.264 input is decoded by FFmpeg's built-in decoder. H.264 decoding is patent-encumbered, and no
  H.264 patent licence is supplied.
- This is not legal advice.
