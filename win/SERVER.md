# Brilliance Server

**RX 7000 users:** GPU acceleration in Full and Server requires RDNA 4.
For [experimental RDNA 3 builds](https://github.com/adamczhang/Brilliance/blob/v2026.12.31/README.md#rdna-3-on-windows) use the source launcher
`.\win\serve.cmd`. The packaged commands below assume Full or Server.

Run a model from PowerShell in either **Full** or **Server**. Open the folder
containing `Brilliance Server.cmd` in File Explorer, type `powershell` in the
address bar and press Enter. Keep using this installation root after an update.
You can leave PowerShell's execution policy unchanged.

- [Find a profile offline](#find-a-profile-offline), [start it](#start-a-profile) and [send a first request](#check-a-request).
- [Connect a client](#connect-a-client) or try [streaming, tools and media](#first-requests) and [reranking](#reranking-nemotron-35-rerank-8b).
- [Choose cards and defaults](#choose-cards-and-save-defaults), [fetch files](#fetching-with-the-launcher) or [serve several models](#sandbox-and-fleet).
- [Run in the background](#run-in-the-background), [reload](#reload-a-model) or [stop](#stop).
- [Serve a private network](#serve-a-private-network) or [run a Windows service](#windows-service-preview).
- [Troubleshoot a problem](TROUBLESHOOTING.md) or [update and recover an installation](TROUBLESHOOTING.md#updates-and-recovery).

## Find a profile offline

Use `-ListProfiles` to browse the installation, then `-ProfileInfo` to
inspect one profile. Both work offline without downloading weights, loading
a model or starting a server. In Command Prompt, use these forms.

```cmd
"Brilliance Server.cmd" -ListProfiles [search text]
"Brilliance Server.cmd" -ProfileInfo <name-or-path>
```

Omit the brackets. Quote a path containing spaces or group search terms
in one string, such as `-ListProfiles "qwen4 16g"`. Each term must match.
In PowerShell, for example, compare the two Qwen4 profiles with a 15 GiB
GPU budget.

```powershell
& ".\Brilliance Server.cmd" -ListProfiles qwen4
& ".\Brilliance Server.cmd" -ProfileInfo qwen4-35b-1card-16g-brad
& ".\Brilliance Server.cmd" -ProfileInfo qwen4-35b-iq4r-v4-1x16g-df2-cap15g-stream-dynamic
```

The source launcher `.\win\serve.ps1` accepts the same switches. Use
each lookup on its own. For a built-in profile, `-ProfileInfo` shows
the [descriptive name and earlier alias](SUPPORT.md#how-to-read-a-profile-name)
and the settings before overrides. Either name works for launch. For a
custom profile, pass its path (for example, `-ProfileInfo ".\user\profiles\My model.yaml"`)
and open the reported YAML file to review its settings.
[Check the plan](SUPPORT.md#check-a-profile-before-loading) with your
local files and cards before relying on a memory estimate.

## Start a profile

Start with `minicpm5-2b-1card` for text and tool calls. Check the
[hardware and memory requirements](SUPPORT.md#at-a-glance) and
[model licence](TERMS-OF-USE.md#the-models-and-their-licences) first.
Stop any server using the same card or port. With several GPUs, add
[`-Bus` and the PCI bus number](#choosing-cards) to both commands.
For the slower CPU preview, add `-Cpu` to both and omit card switches.
CPU mode disables speculative decoding. GPU launches never switch to CPU automatically.

**Preview the download.** Check for `minicpm5-2b-iq8r.rad` (3.04 GiB) from
`StillDeadcode/minicpm5-2b-iq8r` on Hugging Face. Confirm the destination,
free space and card. For a fresh install, expect `http://127.0.0.1:8000` and keyless
inference. Check the [key policy](#serve-a-private-network) if you see a
different listener. The preview can fetch metadata. It skips the model
transfer and server start.

```powershell
& ".\Brilliance Server.cmd" minicpm5-2b-1card -Fetch -WhatIf
```

**Download, verify and serve.**

```powershell
& ".\Brilliance Server.cmd" minicpm5-2b-1card -Fetch
```

A first start may ask you to press Enter to continue with defaults. Allow a
few minutes for Windows Security to check new files. Wait for `server: listening`
and leave this window open. [Send a request](#check-a-request) in a second
window. To [stop](#stop), press Ctrl-C once in the server window and wait for exit.

**Already have the file?** Use its full path. Omit both `-Model` and `-Fetch`
if the profile already points to your copy. A fetch leaves the profile unchanged.
To reuse a download, repeat `-Fetch` or specify its path with `-Model`.

Desktop normally downloads to `user\models\` in its own folder. Server uses
[a different cache by default](#what-the-launcher-saves). To reuse a Desktop
download, choose **Model file → Copy path** and use the copied path in place
of the example below.

```powershell
$model = 'C:\Models\minicpm5-2b-iq8r.rad'
& ".\Brilliance Server.cmd" minicpm5-2b-1card -Model $model -Check
if ($LASTEXITCODE -eq 0) {
    & ".\Brilliance Server.cmd" minicpm5-2b-1card -Model $model
}
```

## Check a request

Use the address and port the server printed. If you configured an API key, replace
`$headers = @{}` with `$headers = @{ Authorization = "Bearer $env:MY_KEY" }` in a
shell that already has the key.

```powershell
$base = 'http://127.0.0.1:8000'
$headers = @{}
Invoke-RestMethod "$base/health" -Headers $headers
(Invoke-RestMethod "$base/v1/models" -Headers $headers).data.id
$body = @{
    model = 'minicpm5-2b'
    messages = @(@{ role = 'user'
                    content = 'What is the capital of France?' })
    max_tokens = 32
    temperature = 0
} | ConvertTo-Json -Depth 4
$chat = @{
    Uri = "$base/v1/chat/completions"
    Method = 'Post'
    ContentType = 'application/json'
    Headers = $headers
    Body = $body
}
(Invoke-RestMethod @chat).choices[0].message.content
```

Look for `ok`, the model ID `minicpm5-2b` and a reply naming Paris. A health probe
can succeed without credentials and never loads a model. The chat checks inference.
If the port stays closed, check the startup log. If chat returns 401, check the key
in the **client's** shell. For another profile, use the returned ID and a request
that model supports.

MiniCPM starts with thinking off. To enable it for one request, add
`chat_template_kwargs = @{ enable_thinking = $true }` to the body before
converting it to JSON and increase `max_tokens`.

## Connect a client

Use the address the server printed. The launcher takes a profile name such
as `minicpm5-2b-1card`. The client sends a model ID such as `minicpm5-2b`.
For a Desktop-managed model, enable the local API before loading and use
the address and key configured there. See “Connect a local API client”
in `docs\DASHBOARD.md` in Full.

| Client setting | Value on this PC |
|---|---|
| OpenAI-compatible Chat Completions or Responses | `http://127.0.0.1:8000/v1` |
| Anthropic-compatible clients that append `/v1/messages` | `http://127.0.0.1:8000` |
| [Fleet web dashboard](#sandbox-and-fleet) | `http://127.0.0.1:8000/` |
| Model | The exact ID from `/v1/models` |
| API key | Leave blank for keyless inference. Use `none` if the client requires text. On a keyed server, use the client's secret settings. |

**Open WebUI.** Add an OpenAI API connection, enter the OpenAI base URL, refresh
the model list and select the ID. The URL must be reachable from the process
running Open WebUI. In a container or on a second computer, `127.0.0.1`
refers to that environment. Review [network access](#serve-a-private-network) first.

**OpenCode.** For a local, keyless `qwen27-preview` server, put the following
in `opencode.json` in your project folder. If you switch profiles, update
both model references and the limits.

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
        "qwen3.8-27b": {
          "name": "Qwen3.8-27B IQ4R-L-V4",
          "tool_call": true,
          "reasoning": true,
          "limit": { "context": 32768, "output": 4096 }
        }
      }
    }
  }
}
```

**SDKs.** The full routes are `/v1/chat/completions`, `/v1/responses` and
`/v1/messages`. If a Messages client gets 404, check for `/v1/v1/messages`.
For [Messages tool search](SUPPORT.md#messages-and-tool-search), include
definitions in `tools` and set `defer_loading: true` on tools to hold back.
Keep one tool active. A `tool_reference` in a result or a named `tool_choice`
can select a deferred tool. For HTTP 429, wait for the indicated `Retry-After`
delay before trying again.

### Other tasks

Choose a [model that supports the task](SUPPORT.md#at-a-glance), then use the
matching route. Check the model's licence and input limits before serving.

| Task | Example profile | Route |
|---|---|---|
| Rank text and pictures | `nemotron-rerank-1card` | [`/v1/rerank`](#reranking-nemotron-35-rerank-8b) |
| Create embeddings | `embeddinggemma2-1card` | `/v1/embeddings` |
| Transcribe speech | `qwen3-asr-1card` | `/v1/audio/transcriptions` for uploads or `/v1/realtime` for streaming |
| Generate images | `sdxl-1card`, `qwen-image-1card`, `flux3-klein-1card`, `krea2-turbo-1card`, `ideogram-46-dev-iq8r-v4-1card` | `/v1/images/generations` |
| Generate video with sound | `ltx-2.5-1card` | `/v1/videos`. Use `-Env BRILLIANCE_H264_ENCODER=h264_mf` for the tested encoder. |

## Choose cards and save defaults

```powershell
& ".\Brilliance Server.cmd" -Help
& ".\Brilliance Server.cmd" -Setup -Show
```

`-Help` lists recommended profiles. Double-clicking `Brilliance Server.cmd`
shows the same help and pauses. `-Show` alone or `-Setup -Show` prints saved
settings and their sources. Use `& ".\Brilliance Server.cmd" -Setup` to save
the model folder, card order, default profile, listener, port and key policy
in `user\settings.json`. To save options without a dialogue, supply them
with `-Setup -NoPrompt`.

To save a particular profile as the default, pass its name with `-Profile`.
Review the saved settings with the second command.

```powershell
& ".\Brilliance Server.cmd" -Setup -Profile minicpm5-2b-1card
& ".\Brilliance Server.cmd" -Setup -Show
```

A profile is a YAML file with models and launch settings. An explicit path
selects that file. A matching YAML file in `user\profiles\` takes precedence
over the bundled profile under either name. To start the saved default, supply a switch such as
`-Listen local`. With `-Model` alone, the built-in local profile accepts a
`.rad` file or a checkpoint folder containing `config.json` and `.safetensors`
weights. It uses one device, one sequence, 8,192 tokens and no speculation.

| Task | Option |
|---|---|
| Change the listener for one start | `-Listen local -Port 8001`. Explicit listener, port and key choices each override saved settings, which override YAML. |
| Preview a launch | `-WhatIf` shows the resolved plan. It can check devices and validate configuration. |
| Validate a local configuration | `-Check` reports the listener and exits. It cannot prove the weights fit. **`-Fetch -Check` can download files.** |
| Compare multi-card layouts | `-Advise` with a local model plans both layouts without loading weights. `-Ppc` requests one process per card for an actual start. |

Use only one of `-WhatIf`, `-Check` and `-Advise` at a time. For unattended
starts, see [automation](AGENT-INSTRUCTIONS.md). For the complete switch and
YAML tables, see `docs\REFERENCE.md`.

### Choosing cards

In Device Manager, expand **Display adapters**, open the card and read
**Location**. For `PCI bus 3, device 0, function 0`, use `-Bus 3`.
You can also list the locations in PowerShell.

```powershell
Get-PnpDevice -Class Display -PresentOnly | ForEach-Object {
    $location = Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName DEVPKEY_Device_LocationInfo
    '{0}  {1}' -f $_.FriendlyName, $location.Data
}
```

Replace the sample bus numbers throughout this guide with yours. Use
`-Bus 3,9` for two cards. Both `0x20` and `0000:20:00.0` mean decimal bus 32.
`-Device` takes HIP indices. Omit both switches with `-Cpu`.

With neither switch, the launcher uses `HIP_VISIBLE_DEVICES`, then saved
card settings, then the discrete cards it detects. Check the order printed
by `-WhatIf`. Card numbers in the profile start at zero in that order.
Expose only the cards you need. Extra visible devices reduce the Windows
pinning budget and can disable elastic cache allocation.

Some profiles start a supervisor and one process per card automatically.
Both layouts can stream experts. Check each rank's log for experts in pinned
memory, ordinary RAM or on disk. See [Models and memory](SUPPORT.md) for sizing.

## Fetching with the launcher

For the [API examples](#first-requests), stop MiniCPM and choose one of
these ways to get Qwen3.8-27B. Use the exact file revision and companions
for your profile. For a gated download, accept the licence on Hugging Face
with your own account and supply your own `HF_TOKEN` securely.

**Download and serve.** Review the plan, then repeat without `-WhatIf`.
This profile selects one 17.42 GiB file from a repository with several
containers. Omit `-ModelDir` to use your default cache.

```powershell
& ".\Brilliance Server.cmd" qwen27-preview -Bus 3 -Fetch -ModelDir C:\Models -WhatIf
& ".\Brilliance Server.cmd" qwen27-preview -Bus 3 -Fetch -ModelDir C:\Models
```

**Serve an existing file.** Use its full path. For a multi-model profile,
`-ModelName` selects the entry to override. To fetch only the declared
companions for a local model, combine `-Model` and `-Fetch`.

```powershell
$file = 'C:\Models\StillDeadcode\qwen3.8-27b-iqr-v4\qwen3.8-27b-iq4r-l-v4.rad'
Test-Path -LiteralPath $file
Get-FileHash -LiteralPath $file -Algorithm SHA256
& ".\Brilliance Server.cmd" qwen27-preview -Model $file -Bus 3
```

**Download now and serve later.** Use the [management variables](#management-commands)
and `hfget` with the repository, destination, revision and filename. This
example puts the file at the path above.

```powershell
& $python -I -B $manage hfget StillDeadcode/qwen3.8-27b-iqr-v4 C:\Models\StillDeadcode\qwen3.8-27b-iqr-v4 e5f1b3ef70741d705a64a28b852acf3fcefcead7 qwen3.8-27b-iq4r-l-v4.rad
```

| File | Expected SHA-256 |
|---|---|
| `minicpm5-2b-iq8r.rad` | `6048448b1ffbb29df9ed44d5277cc00fc71db686959cc67f678c203e4d1d80ac` |
| `qwen3.8-27b-iq4r-l-v4.rad` | `d57d1428218e20a4cd578c3e286f30a2e566e589c832bf5004f49e164cb48ae4` |

### What the launcher saves

- `-Fetch` reads the profile's `# brilliance-fetch:` line. It selects a fixed
  revision and, when specified, a file. Without a filename it fetches the
  repository as a folder. Other lines can name a draft model, chat template,
  adapter or vision encoder. The YAML stays unchanged. Repeat the same command
  to reuse the download. A plain launch reads the profile's `model:` path.
  For supported split downloads, allow space for the parts and joined file.
  Use `-KeepParts` with `-Fetch` to retain the parts after verification.
- The cache normally contains `<owner>\<repository>`. The launcher checks
  `-ModelDir`, `BRILLIANCE_HF_CACHE` and the saved model directory in that
  order. The default is `%XDG_CACHE_HOME%\radiance\hf` when set, otherwise
  `%LOCALAPPDATA%\radiance\hf`. Check the printed path for renamed repositories.
- The fetcher checks SHA-256 where the Hub publishes it. Repeat an interrupted
  fetch to resume. A failed lookup can reuse a previous complete download
  when the cache is unchanged. An incomplete transfer stops the launch.
  For an offline start, give `-Model` and have the companion files ready.
- A drafter proposes tokens for the main model to check. For a separate drafter
  such as Mistral Medium 3.5's EAGLE, use `-Fetch` for the declared file,
  `-Draft PATH` for a local copy or `-Draft off` to disable drafting. Use
  `-Sidecar PATH` for a separate vision encoder.
- In a custom YAML, `model: owner/repository` asks the engine to fetch the
  repository on load. It accepts one top-level container or one checkpoint
  folder. Use `model-revision:` to pin a revision and `download-dir:` under
  `server:` to select a cache. For multiple containers, select one file as
  in the Qwen example.

### Portable model references

`brl://hf/org/repo/model.rad` names a local file. Opening the reference alone never
downloads it. Use forward slashes and at least two path components. Both readers
reject empty components, trailing dots or spaces, Windows device names such as
`CON.rad`, control characters and the characters `< > " | ? * # : \`. The shared
examples in `tests/portable_model_refs.tsv` cover both readers.

| Launch method | How the model is chosen |
| --- | --- |
| Windows launcher or Desktop | An explicit model wins. The manager chooses a store from the supplied model directory, `BRILLIANCE_HF_CACHE`, saved settings or the default, in that order. It can also find files in user and installation model folders and uses revision metadata and known repository aliases. |
| Direct Windows `--config` | After per-model overrides, the native reader expands each reference under one store. It tries `BRILLIANCE_HF_CACHE`, then `%XDG_CACHE_HOME%/radiance/hf`, then `%LOCALAPPDATA%/radiance/hf`. It does not read Desktop settings. |
| Windows service | Installation records the resolved configuration and environment. A restart uses those saved values. Changing an interactive setting alone leaves the installed service unchanged. |

Use `-WhatIf` to preview the model IDs, paths and overrides. The startup log records
the same choices. If no local copy exists, the expected path can still appear in the
plan. A path in the plan does not prove that the file exists or the model has loaded.

## Sandbox and Fleet

The `sandbox` profile serves a fleet of single-process profiles. With
`& ".\Brilliance Server.cmd" sandbox -Bus 3,9` the launcher omits entries
that need more than two cards. Check local model paths first. The two-card
DeepSeek entry is `deepseek41-2card-oneproc`. For the full list in your
installation, run `Get-ChildItem .\profiles\*.yaml -Name` in the active folder.

A request can load a model. Models stay together when they fit. To chat,
open Fleet at the [server address](#connect-a-client) in a browser and choose
the model's **Engine Sandbox**. **Start** unloads other models and holds the
selected one until **Stop**. Both actions require an API or operator key even
on this PC. A request that would evict a held model gets HTTP 503. Release the hold
and observe `Retry-After`. If switching to LTX fails on one card, try loading
it first in a fresh Sandbox.

## First requests

These chat examples use [`qwen27-preview`](#fetching-with-the-launcher) on
one R9700 with keyless loopback access. Start it first. In a second
PowerShell window, define this helper once. It encodes the request as UTF-8
and preserves nested message, tool and media objects.

```powershell
$base = 'http://127.0.0.1:8000'
function Invoke-BrillianceRequest {
    param([string]$Route, [hashtable]$Payload)
    $json = $Payload | ConvertTo-Json -Depth 20 -Compress
    $bytes = [Text.Encoding]::UTF8.GetBytes($json)
    Invoke-RestMethod "$base/$Route" -Method Post -ContentType 'application/json' -Body $bytes
}

$chat = @{
    model = 'qwen3.8-27b'
    messages = @(@{ role = 'user'; content = 'Say hello in five words.' })
    chat_template_kwargs = @{ enable_thinking = $false }
    max_tokens = 128
}
(Invoke-BrillianceRequest 'v1/chat/completions' $chat).choices[0].message.content
```

Qwen3.8 can spend the entire token budget on reasoning. If `content` is
empty and `finish_reason` is `length`, disable thinking as above or raise
`max_tokens`. The prompt, tool definitions, conversation and reply all
need room in the context.

### Stream an answer

Run this in the same window. Use `curl.exe` explicitly in Windows PowerShell.
Each `data:` line carries a chunk. The stream ends with `data: [DONE]`.

```powershell
$stream = $chat.Clone()
$stream.stream = $true
$stream | ConvertTo-Json -Depth 10 -Compress |
    curl.exe -sN "$base/v1/chat/completions" -H "Content-Type: application/json" --data-binary "@-"
```

### Return a tool result

The model requests a tool. Your client decides whether to run it. This
example checks the name and arguments against a single allowed lookup and
returns a fixed result. It executes no model-generated commands.

```powershell
$req = $chat.Clone()
$req.max_tokens = 300
$req.tools = @(@{
    type = 'function'
    function = @{
        name = 'lookup_stock'
        description = 'Look up the number of units in stock for one product code.'
        parameters = @{
            type = 'object'
            properties = @{ code = @{ type = 'string' } }
            required = @('code')
        }
    }
})
$req.messages = @(@{ role = 'user'; content = 'Use lookup_stock for product A17. How many remain?' })
$response = Invoke-BrillianceRequest 'v1/chat/completions' $req
$assistant = $response.choices[0].message
if ($assistant.tool_calls.Count -ne 1) { throw 'Expected one tool call.' }
$call = $assistant.tool_calls[0]
$arguments = $call.function.arguments | ConvertFrom-Json
if ($call.function.name -cne 'lookup_stock' -or $arguments.code -cne 'A17') {
    throw 'Unexpected lookup.'
}
$req.messages += $assistant
$req.messages += @{ role = 'tool'; tool_call_id = $call.id; content = '{"units":12}' }
(Invoke-BrillianceRequest 'v1/chat/completions' $req).choices[0].message.content
```

Keep the assistant message and match each result to its `tool_call_id`.
For streamed calls, collect `delta.tool_calls` by index, join the argument
fragments and parse the JSON after `finish_reason` becomes `tool_calls`.

### Describe a picture or a video

Use a small local PNG. Replace the example path with a file you have.
Send file bytes inline so the server can read them.

```powershell
$png = [Convert]::ToBase64String([IO.File]::ReadAllBytes('C:\Media\picture.png'))
$part = @{ type = 'image_url'; image_url = @{ url = "data:image/png;base64,$png" } }
$media = $chat.Clone()
$media.messages = @(@{
    role = 'user'
    content = @(@{ type = 'text'; text = 'Describe the scene.' }, $part)
})
(Invoke-BrillianceRequest 'v1/chat/completions' $media).choices[0].message.content
```

For a short MP4, replace the two content parts in the same message.

```powershell
$mp4 = [Convert]::ToBase64String([IO.File]::ReadAllBytes('C:\Media\clip.mp4'))
$video = @{ type = 'video_url'; video_url = @{ url = "data:video/mp4;base64,$mp4" } }
$media.messages[0].content = @(@{ type = 'text'; text = 'What changes in the clip?' }, $video)
(Invoke-BrillianceRequest 'v1/chat/completions' $media).choices[0].message.content
```

These content parts belong to Chat Completions. Responses and Messages
use their own formats. Check [media support](SUPPORT.md#choosing-a-model-for-media)
for the input types each model can read. Keep the matching encoder and the
profile's patch budget. With `vision-tower-placement: ram`, encoder weights
occupy pinned host memory and the GPU still processes the image.

### Measured on Qwen3.8-27B

The [three chat routes](#connect-a-client) were checked for streamed and complete replies,
tool results, disconnects, malformed requests, concurrent conversations,
an extended tool loop, a picture and an H.264 clip. For throughput, prompt
length and test conditions, see the
[speed card measurements](PERFORMANCE.md).

## Reranking (Nemotron 3.5 Rerank 8B)

Stop the chat server and launch `nemotron-rerank-1card`. It ranks documents
against a query. It uses NVIDIA's entire 16.78 GB BF16 checkpoint folder,
about 19 GiB of VRAM and 1 GiB of pinned RAM. No conversion is needed.

```powershell
& ".\Brilliance Server.cmd" nemotron-rerank-1card -Bus 3 -Fetch -WhatIf
& ".\Brilliance Server.cmd" nemotron-rerank-1card -Bus 3 -Fetch
```

For an existing copy, replace `-Fetch` with
`-Model "C:\Models\nvidia\Nemotron-3.5-Rerank-8B-BF16"`. Point to the
folder containing the configuration, tokenizer and safetensors.

In a second window, run this request on keyless loopback. Both `/rerank` and
`/v1/rerank` accept it.

```powershell
$uri = 'http://127.0.0.1:8000/v1/rerank'
$rank = @{
    model = 'nemotron-rerank'
    query = 'Where can I borrow books?'
    documents = @(
        'The stadium holds forty thousand people.',
        'A public library lends books, films and music.',
        'Bread dough rises faster in a warm kitchen.'
    )
    top_n = 2
}
$body = $rank | ConvertTo-Json -Depth 10
$result = Invoke-RestMethod $uri -Method Post -ContentType 'application/json' -Body $body
$result.results | Select-Object index, relevance_score, @{Name='text'; Expression={$_.document.text}}
```

Expect the library first, with index `1` in the original zero-based list.
The server sorts raw scores from highest to lowest. Negative scores are
valid. Compare scores within one request. `usage` counts the tokens.

To include an image alongside text, use one `image_url` part per picture.
This request suppresses document content in the reply.

```powershell
$png = [Convert]::ToBase64String([IO.File]::ReadAllBytes('C:\Media\red-square.png'))
$picture = @{ content = @(@{ type = 'image_url'; image_url = @{ url = "data:image/png;base64,$png" } }) }
$rank.query = 'a plain red square'
$rank.documents = @($picture, 'A recipe for bread.')
$rank.top_n = 0
$rank.return_documents = $false
$body = $rank | ConvertTo-Json -Depth 10
(Invoke-RestMethod $uri -Method Post -ContentType 'application/json' -Body $body).results
```

Omit `top_n` or use zero to return all results. Each query and document
together must fit 32,768 tokens. A longer pair returns HTTP 400 with
`context_length_exceeded`. A missing query, empty list or numeric document
also returns 400. Chat and embedding requests to this model return 501.

## Run in the background

Stop any foreground copy using the same cards or port. Set `$model` to the existing
file. Keep this PowerShell window for the management commands.

```powershell
$model = 'C:\Models\minicpm5-2b-iq8r.rad'
$log = Join-Path $PWD 'server.log'
$server = & ".\Brilliance Server.cmd" minicpm5-2b-1card -Model $model -Listen local -Background -Log $log -NoPrompt
if ($LASTEXITCODE -ne 0 -or "$server" -notmatch '^[1-9]\d*$') { throw 'Check the launch report' }
Get-Content -LiteralPath $log -Tail 30 -Wait
```

Ctrl-C ends the log view. [Check a request](#check-a-request) once the listener
appears. A successful launch writes only the server or supervisor process ID to
standard output and the launch report to standard error. The model can still fail
to load. Keep the streams separate when capturing the ID.

Use a fresh log path for each run you want to keep. The launcher replaces the log
at startup. The default is `radiance-<profile>.log` in the saved log directory or
the working folder. Background starts reject `!` and `%` in executable, YAML and
log paths.

## Management commands

For direct commands use the active package's bundled Python. Run this once in
the installation root, including after an update. Relative arguments still refer
to your working directory.

```powershell
$active = if (Test-Path -LiteralPath .\current) { '.\current' } else { '.' }
$python = Join-Path $active 'runtime\python\python.exe'
$manage = Join-Path $active 'engine\manage.py'
```

Run `& $python -I -B $manage` followed by a command and its options.
The PowerShell entry points forward existing scripts to the manager.

| Command | Task | Compatible entry |
|---|---|---|
| `serve` | Start a profile, run setup, fetch files or install a service | `serve.ps1` |
| `stop` | Send Ctrl-Break and wait for exit | `tools\stop-server.ps1` |
| `reload` | Ask a running server to reread its YAML | `tools\reload-server.ps1` |
| `support` | [Prepare a local report](TROUBLESHOOTING.md#diagnostics-and-support-reports) | `tools\support-report.ps1` |
| `hfget` | Fetch one file or a repository without serving | `libexec\brilliance\hfget.ps1` |
| `background` | Start a binary in a hidden console with `-Bin`, `-Config` and `-Log` | `tools\serve-bg.ps1` |
| `pipeline` | Start or stop a two-stage pipeline | `tools\serve-pipe.ps1` |
| `update` | [Update the installation](TROUBLESHOOTING.md#updates-and-recovery). With no options this installs an update. | `serve.ps1 -Update` |

Use `-Background` on a profile for ordinary starts. The pipeline proxy defaults to
bundled Python and accepts `-Python <path>`. From Command Prompt the package launcher
is `"Brilliance Server.cmd" <profile> [switches]` or `"Brilliance Server.cmd" -<operation>`.
In a source checkout, `win\serve.cmd` accepts the same launch arguments.

### Run a four-card pipeline

`flashnext-pp2tp2` and `qwen4-35b-pp2tp2` need a local model, two distinct
pairs of PCI buses and three consecutive free ports. For Flash-Next, put the
faster pair last. With the [management variables](#management-commands), start
the proxy on loopback port 8000 and the two stages on ports 8001 and 8002.

```powershell
& $python -I -B $manage pipeline -Profile flashnext-pp2tp2 -First 6,32 -Last 3,9 -Model C:\Models\qwen3.8-next-flash-iqr-v4.rad
```

When finished, stop the proxy and both stages from the same working directory.

```powershell
& $python -I -B $manage pipeline -Stop
```

## Reload a model

Edit the YAML shown in the startup report. Check for a generated copy if the
launcher dropped models that needed more cards. A [service](#reload-or-stop)
has its own copy and requires an elevated shell. For a background server,
use the saved process ID and the [management variables](#management-commands).

```powershell
& $python -I -B $manage reload -ProcessId $server
```

The command reports the active path when it can read the process command line.
Exit 0 confirms delivery of the event. Check the server log for the result.
You can also send an authenticated `POST /admin/reload`. New entries become
available, removed models unload and changed models reload. Listener, port,
key and model overrides still apply. Restart to change `server:`, `cards:`
or launch arguments.

## Stop

For a foreground server, press Ctrl-C once. For a background server, use its
original ID and the [management variables](#management-commands).

```powershell
& $python -I -B $manage stop -ProcessId $server
```

Send one signal and let active requests drain. The default drain limit is
30 seconds. A long prompt can take another step to finish. Check the console
or the final `radiance exit status` in the log. The stop command waits 120 seconds by default
(`-WaitS` changes this). Exit 3 means the server or a rank was still running.
Preserve the log and [capture the thread stacks](TROUBLESHOOTING.md#stalls-and-crashes). Never force-kill
a GPU process. Use [service controls](#reload-or-stop) for a service.

## Serve a private network

Keep `-Listen local` for clients on this PC. For a LAN, have the administrator
restrict inbound TCP to the intended subnet and port on the Windows Private
profile. Bind to the server's LAN address when possible. Both `-Listen lan`
and `-Listen 0.0.0.0` listen on every IPv4 interface. Plain HTTP exposes keys
and traffic. Use TLS at a reverse proxy and keep the backend private.
Forwarded headers grant no privileges.

Have the launching shell obtain `MY_KEY` securely, or use `-ApiKey file:PATH`
with a protected, single-line UTF-8 file. Keep the key itself out of commands,
profiles, screenshots and logs. Replace the sample LAN address and model path
below. Review the listener and key policy, then remove `-WhatIf` to start.

```powershell
& ".\Brilliance Server.cmd" minicpm5-2b-1card -Model C:\Models\minicpm5-2b-iq8r.rad -Listen 192.168.1.20 -Port 8000 -ApiKey env:MY_KEY -WhatIf
```

Clients use the server's LAN address and send `Authorization: Bearer <key>`
or `X-Api-Key: <key>`. **An API key grants administration**, including model
changes, reloads, diagnostics, cache resets and access to file paths. Share it
only with trusted operators. There is no inference-only key.

| Configuration | Access |
|---|---|
| API key set | Anonymous clients can open the dashboard shell, terms and licence pages, and use public health probes. Inference requires the key. |
| Keyless inference, including `-ApiKey off` | Anyone who can reach the port can send requests, load models through inference, see model pages and telemetry, and chat with loaded models. |
| Keyless inference with `operator-key-env: MY_OPERATOR_KEY` under `server:` | The named variable must contain a key. Its holder can administer the server. Inference stays open. An API key and operator key cannot be configured together. |

Without credentials, protected reads such as fleet history, diagnostics and
model paths are restricted by default, even on loopback. The trusted-LAN
dashboard option exposes those reads to anyone who can reach a keyless
server. Administrative changes always require a key.

On a server with an API key, unauthenticated probes to `/health`, `/v1/health`
and `/ping` return status only. A keyless server can include model states.
Use `/health?model=NAME` to check a model without loading it.

For a browser app on a different origin, list its exact scheme, host and
port under `server:`, for example `cors-origin: [http://127.0.0.1:3000]`.
A keyless server rejects unlisted cross-origin requests. Cross-origin
WebSockets also need an API key.

### Terms of use

Some licences, including LTX-2.5 and SDXL, require enforceable restrictions
for your users. The server shows `/terms` and `/terms/licenses` without a key.
Before granting access, review the [model licences](TERMS-OF-USE.md#the-models-and-their-licences).

1. Copy [the terms template](TERMS-OF-USE.md), identify yourself as the
   operator, retain the restrictions for the models you serve and add your terms.
2. Set `terms-file:` under `server:` to your copy. The server displays
   `.html` and `.htm` as HTML with scripts blocked, and other files as text.
3. Restart and read `/terms`. Startup fails if the file is missing,
   empty, larger than 1 MiB or contains invalid UTF-8.

## Windows service (preview)

Run a profile without a signed-in user in either edition. First verify the
profile with the [console launcher](#start-a-profile). Use the console for
workloads that need proven startup and shutdown.

[Install](#installing-a-service) | [Configure](#find-the-active-configuration) |
[Reload or stop](#reload-or-stop) | [Diagnose](#diagnose-a-stall-or-failure) |
[Remove](#remove-a-service) | [Move to a new release](#moving-a-service-to-a-new-release)

**The elevated steps still need verification on a release.** Host tests cover
install and uninstall previews, configuration and key handling, recovery settings,
log rotation, simulated controls and exit codes. A console run of `radiance --service`
without a model covers health, API authentication, the service stop path and
Ctrl-Break. Registration with the Windows Service Control Manager (SCM), installed
key permissions, graceful stop and detachment under SCM, boot, shutdown, reinstall
and automatic recovery still need [qualification](#qualification-in-an-elevated-powershell).

**A GPU stall does not restart the service.** Monitor the log and `/health` even
when Windows reports `RUNNING`. See [troubleshooting](#diagnose-a-stall-or-failure)
and [known issues](TROUBLESHOOTING.md#known-issues).

### Installing a service

#### Prepare the package and model

1. As administrator, extract the complete verified ZIP to a new folder on a fixed
   local drive, such as `C:\Program Files\Brilliance`. Keep editions separate.
   Use a package and profiles you trust. This service runs as **LocalSystem**.
2. Have a local copy of MiniCPM5-2B ready. Use full paths that SYSTEM can read.
   Protect the model, companions and any custom log directory against changes by
   ordinary users. The installer leaves these permissions to you.
3. Open PowerShell in the folder containing `Brilliance Server.cmd`. Set `$model`
   to your actual file and replace bus 3 with the PCI bus from Device Manager.
   Check that port 8000 and the card are available.

```powershell
$svc = 'Brilliance-minicpm5-2b-1card'
$dir = "$env:ProgramData\Brilliance\$svc"
$model = 'C:\Models\minicpm5-2b-iq8r.rad'
$install = @('minicpm5-2b-1card', '-Model', $model, '-Bus', '3',
             '-Listen', 'local', '-Port', '8000', '-Install')
& ".\Brilliance Server.cmd" @install -WhatIf
```

The preview needs no elevation. It validates the listener and lists the steps
without registering the service. Save the removal command printed at the end,
including `-Name` if you chose a custom name. Check the effective model path,
HIP index, address, port, key source, YAML, executable, log and recovery actions.
Resolve every permission warning before installing. A real install refuses unsafe code.

#### Choose the options before you install

Add options to `$install` and repeat the preview. For example, for a manual trial
with recovery disabled, run `$install += @('-Manual', '-NoRestart')`.

| Choice | What Windows will use |
|---|---|
| Default name or `-Name NAME` | `Brilliance-<profile>` by default. Set `$svc` and `$dir` to match a custom name. |
| Default startup or `-Manual` | A separate LocalSystem process with delayed automatic start, normally about two minutes after boot. Manual start requires an explicit request. |
| Default recovery or `-NoRestart` | One restart two minutes after the first failure. Further failures get no action until 24 hours pass without a failure. `-NoRestart` disables recovery. |
| `-StopTimeoutS S` | The service reports an overdue stop after 180 seconds by default. Valid range is 1 to 86400. SCM's preshutdown allowance is the larger of 180 seconds and this setting. |
| `-Log FILE` | A custom log path. The default is `$dir\$svc.log`. Avoid `%` in service paths because SCM expands `%NAME%`. |
| `-Bus` or `-Device` | Select by PCI bus or HIP index. Use one method. For a host-only profile, use `-Cpu` without either. |
| `-Model PATH` or `-Fetch` | Override the profile path with a local model or fetch the declared files at install time. Use `-ModelName` to select an entry in a multi-model profile. |
| `-Exe PATH` | Override the executable. Normally the launcher finds `bin\radiance.exe`. |

#### Protect the key and listener

The example binds to loopback. With fresh settings the starter profile allows
keyless inference. Before widening the listener, follow the
[private network instructions and key policy](#serve-a-private-network).

- To use the installing shell's key, set `MY_KEY` securely and add
  `$install += @('-ApiKey', 'env:MY_KEY')`. For a protected one-line UTF-8 file,
  use `-ApiKey file:PATH`. Supply a key smaller than 4 KiB without trailing spaces.
- The installer copies the value to `%ProgramData%\Brilliance\keys\<Name>.key`.
  Only SYSTEM and Administrators should have access. At each start
  `--env-from-file VAR=FILE` sets the variable before the YAML is read.
  A file source uses `BRILLIANCE_SETTINGS_API_KEY`. The command line, registry and
  service log carry references only. Changing the original source leaves the
  installed key unchanged.
- A literal `api-key:` in the profile is refused even with an override. Local users
  can read the copied YAML. Never put credentials in YAML comments or `-Env`.
- If you rely on `api-key-env: NAME` in YAML alone, `NAME` must be available to
  the installing shell for `--check` and to LocalSystem at startup. The service
  inherits the system environment. `-ApiKey env:NAME` stores the shell's value
  in the protected file. Check for a saved key setting with
  `& ".\Brilliance Server.cmd" -Setup -Show`.

#### Register and start

In an **elevated PowerShell** at the same package root, recreate the variables
and selected options if you changed windows. Preview with those exact values,
then register. Registration leaves the service stopped.

```powershell
& ".\Brilliance Server.cmd" @install
if ($LASTEXITCODE -ne 0) { throw 'Review the install output before continuing' }
sc.exe qc $svc
sc.exe qfailure $svc
Start-Service -Name $svc
Get-Service -Name $svc
Get-Content -LiteralPath "$dir\$svc.log" -Tail 30 -Wait
```

For `-Log`, watch your chosen path. Ctrl-C ends the log view. Wait for
`server: listening` and [send a test request](#check-a-request).
Check the key permissions [as described below](#qualification-in-an-elevated-powershell)
before relying on a keyed installation.

#### If the installer refuses a path or name

Anyone able to replace code here could run it as SYSTEM. The installer checks the
program before registration and again just before `sc.exe create`. It checks
the executable folder, package root, `bin`, `libexec`, `share`, `engine`, `runtime`
(including private Python), plugin directories and referenced expert recordings.

- Owners must be SYSTEM, Administrators or TrustedInstaller. Ordinary accounts,
  including your own user account, must have no write access to program files.
  The installer checks ancestors up to the drive for replacement and permission
  changes. It inspects junctions and their targets and refuses links nested inside
  code trees, network or removable drives, unreadable permissions and development
  builds pointing to unaudited source code. It leaves program permissions unchanged.
- The data and key directories must be real directories owned by SYSTEM or
  Administrators. The installer applies and checks their access lists. It refuses
  a link or directory in place of the YAML or key file.
- An existing service name blocks installation, including a preview. The launcher
  warns about unsafe code or configuration directories on the existing registration.
  You can still [remove it](#remove-a-service). Choose up to 200 letters, digits,
  dots, underscores or hyphens. Avoid trailing dots, `keys` and Windows device names.

### Expected service behavior

#### Find the active configuration

SCM starts the same engine and fleet used by the console launcher.

```text
radiance.exe --service NAME --config FILE [--log FILE]
             [--env-from-file VAR=FILE]... [--stop-timeout SECONDS]
```

The service changes its working directory from System32 to the configuration
folder. It reads `%ProgramData%\Brilliance\<Name>\<Name>.yaml`. The installer
copies the selected profile, removes a UTF-8 BOM and makes `expert-profile:`
paths absolute. Changes to the original profile stay outside this copy.

The service's registry `Environment` value is readable by local users. It records
the effective launch overrides. Inspect it locally when a YAML edit appears to
have no effect.

| Setting | How it reaches the service |
|---|---|
| Cards | `HIP_VISIBLE_DEVICES` records the resolved mask from the explicit selection, inherited mask, saved cards or automatic discrete-card selection. Reinstall after changing cards or HIP numbering. |
| Cache and profile environment | The launcher takes `BRILLIANCE_HF_CACHE` from the shell when set. `# brilliance-env:` entries apply next, then `-Env NAME=VALUE[,...]`. Launcher settings and calculated overrides apply last. |
| Listener | `-Listen`, `-Port` and `-ApiKey` set `BRILLIANCE_SERVER_HOST`, `BRILLIANCE_SERVER_PORT` and `BRILLIANCE_SERVER_API_KEY` (`off` or `env:NAME`). These overrides apply at startup and reload. |
| Model and companions | `-Model` and `-Fetch` can set `BRILLIANCE_MODEL_PATH`. Companion overrides can also persist. Reinstall to change these launch choices. |

Profile environment entries and `-Env` accept `GPU_*`, `HIP_*`, `AMD_*`,
`BRILLIANCE_*` and `RADIANCE_*` names. Dedicated card, listener and model
variables are reserved. Names containing `KEY`, `TOKEN`, `SECRET` or `PASSWORD`
are refused. Reinstall to change the service environment.

#### Reload or stop

For a model change within the YAML, edit the installed copy. Check that no
environment override fixes the old value. From an elevated shell, use the
[management variables](#management-commands) and the running service PID.

```powershell
$servicePid = (Get-CimInstance Win32_Service -Filter "Name='$svc'").ProcessId
& $python -I -B $manage reload -ProcessId $servicePid
```

Check the log for the result. The [reload rules](#reload-a-model) also
apply to services. To stop, run
`Stop-Service -Name $svc` or `sc.exe stop $svc` once and watch the log.

| State | What to expect |
|---|---|
| `START_PENDING` | The service rotates the previous log to `.log.1` if possible, redirects stdout and stderr and loads key files. Rotation failure is silent. Look for `service:` after the timestamp. |
| `RUNNING` | The engine is starting. Loading can take seconds to minutes. Check health and a real response for readiness. |
| `STOP_PENDING` | `STOP`, `PRESHUTDOWN` and `SHUTDOWN` request the same SIGTERM drain as console Ctrl-Break. SCM receives a checkpoint every two seconds with a ten-second wait hint until the stop timeout. |
| `STOPPED` | Check `sc.exe query $svc` and the log for the result. A requested stop reports success even if the engine returned an error. |

The engine remembers an early stop until it registers its handler. A load already
in progress can delay the stop. The fleet stops admitting work, allows open requests
up to `scheduler.drain-timeout` (30 seconds by default), ends unfinished requests,
finishes outstanding steps and releases the cards. The service timeout only reports
a delay. Checkpoints stop advancing and the service waits for the engine to return.
**Never force-kill a GPU process.** Doing so can take down the display driver.

#### Diagnose a stall or failure

For an overdue drain, preserve the log and obtain the current PID with
`sc.exe queryex $svc`. Use that PID to [capture the thread stacks](TROUBLESHOOTING.md#stalls-and-crashes)
from an elevated PowerShell window.

On Windows a blocked host wait without GPU progress produces a stall warning
after five seconds. At 60 seconds `/health` can return HTTP 503 with
`"status": "stuck"`. A stall without a blocked wait can go undetected.
Windows ignores `scheduler.stuck-exit`. A stalled process may remain `RUNNING`
and needs operator attention. SCM recovery applies to a crash or an unrequested
nonzero exit.

| `WIN32_EXIT_CODE` / `SERVICE_EXIT_CODE` | Interpretation |
|---|---|
| `0` / `0` | Normal return. For a requested stop, check the log for any engine error. |
| `1066` / `1` | Engine failure, for example no card or no model started |
| `1066` / `2` | Command line or YAML refused |
| `1066` / `3` | Cannot open the log |
| `1066` / `4` | Cannot read or set a key file value, including an empty, oversized or multiline file |

A fatal device error in the serving step loop (`RAD_E_DEVICE`, including an
unrecoverable two-card host-mailbox fault) can log `radiance: fatal:` and call
`_exit(70)` without reporting a stop. Ordinary out-of-memory stops, unloads and
swaps follow other paths. SCM should count the abrupt exit as a failure.
The reported SCM codes for that case remain unverified.

### Remove a service

Use the registered name. Back up the installed YAML and retain a secure source
for the key before removal. Preview, then run the second command elevated.

```powershell
& ".\Brilliance Server.cmd" minicpm5-2b-1card -Name $svc -Uninstall -WhatIf
& ".\Brilliance Server.cmd" minicpm5-2b-1card -Name $svc -Uninstall
```

Removal drains a running service, waits up to `-WaitS` (300 seconds by default),
checks that it stopped and deletes the registration and its protected key file.
The YAML and logs stay. If the wait expires, the service remains registered.
Inspect the log and rerun removal after it stops. If registration is already gone,
the launcher reports any leftover key for administrator review.

### Moving a service to a new release

A service runs the executable it was registered with. For
[updates and recovery](TROUBLESHOOTING.md#updates-and-recovery) on an installation
with a registered service, preserve the settings and key as described below.
Extract a verified Full (`-win64-full.zip`) or Server (`-win64-server.zip`)
archive into a new protected folder beside the old one. Skip the portable bootstrap.
This migration procedure still needs verification under SCM.

1. In elevated PowerShell, set `$svc` to the actual name and `$dir` as above.
   Record the old settings locally. Save a separate copy of the YAML before reinstalling.

   ```powershell
   sc.exe qc $svc
   sc.exe qfailure $svc
   (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Services\$svc").Environment
   [IO.File]::Copy("$dir\$svc.yaml", "$dir\$svc.old.yaml")
   ```

2. Reapply edits to a trusted profile for the new installation. Check model and
   companion paths, and use the new package's expert recordings. Recreate the
   arguments from the settings below.

   | Old setting | New install option |
   |---|---|
   | `DEMAND_START` or no failure action | `-Manual` or `-NoRestart`, respectively |
   | `--log` or `--stop-timeout` | `-Log` or `-StopTimeoutS` |
   | `HIP_VISIBLE_DEVICES` | Map the old cards back to PCI buses for `-Bus` |
   | Host, port and key overrides | `-Listen`, `-Port`, `-ApiKey` |
   | `BRILLIANCE_MODEL_PATH` | `-Model` with the existing absolute path |
   | Cache and other custom variables | Set `BRILLIANCE_HF_CACHE` in the shell and reapply allowed `-Env` entries |

3. For `--env-from-file NAME=...`, supply `-ApiKey env:NAME` again. If the
   installed file is your only copy, load its value into the installing shell
   **before uninstalling**. Substitute the real variable name for `NAME`.
   Keep the shell open until the new service works.

   ```powershell
   $env:NAME = [IO.File]::ReadAllText("$env:ProgramData\Brilliance\keys\$svc.key")
   ```

4. At a quiet moment [uninstall the old service](#remove-a-service). Version
   0.3.0-alpha.4 truncated profile names at the first dot, for example
   `Brilliance-ltx-2` for `ltx-2.5-1card`. Pass that exact name with `-Name`.
5. In the new package root [preview, register and start](#installing-a-service)
   with the recorded options. Confirm `sc.exe qc $svc` points to the new
   `bin\radiance.exe`. Have the administrator update any program-specific
   firewall rule. Check a chat and the release with the headers from the
   [request example](#check-a-request).

   ```powershell
   (Invoke-RestMethod "$base/version" -Headers $headers).brilliance.version
   ```

6. Close the shell holding the key. Retain the backup and old installation
   until you have verified the new service and its paths.

### Qualification, in an elevated PowerShell

Record the GPU settings, available host RAM and each card's free VRAM before
starting. Record elapsed times, exit codes and final log lines for each step.

1. **Inspect registration.** Follow [installation](#installing-a-service) with
   default startup and recovery. Expect `--check` to accept the model, then
   `[SC] CreateService SUCCESS`. Verify LocalSystem, delayed automatic start,
   the correct executable and YAML, a 120000 ms restart followed by no action,
   the non-crash failure flag and a default preshutdown timeout of 180000 ms.

   ```powershell
   sc.exe qc $svc
   sc.exe qfailure $svc
   sc.exe qfailureflag $svc
   Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Services\$svc" |
       Select-Object PreshutdownTimeout, Environment
   icacls "$env:ProgramData\Brilliance"
   icacls $dir
   ```

   Expect SYSTEM and Administrators full control and Users read/execute.
   For a keyed install, use `icacls` on both the `keys` folder and
   `"$env:ProgramData\Brilliance\keys\$svc.key"`. Only SYSTEM and Administrators
   should have access. Verify the YAML contains no secret and the registry stores
   only a key reference.
2. **Check readiness.** Watch the log through the listening line, then run the
   [MiniCPM5-2B request](#check-a-request). With a key, expect chat
   without it to return 401 and health to answer either way. If repeating the
   historical `qwen27-preview` check, use `qwen3.8-27b` and
   `"enable_thinking":false`. Otherwise 32 tokens may all go to reasoning,
   leaving empty content with `finish_reason` set to `length`.
3. **Stop during a response.** On the keyless loopback example, start this stream
   in another PowerShell window. Using a file preserves the JSON quotes on
   Windows PowerShell 5.1. On a keyed server use a client with the key already
   configured.

   ```powershell
   $file = New-TemporaryFile
   $request = '{"model":"minicpm5-2b","messages":[{"role":"user","content":"Tell a long story about a lighthouse."}],"max_tokens":2000,"stream":true}'
   [IO.File]::WriteAllText($file.FullName, $request)
   curl.exe -N http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" --data-binary "@$($file.FullName)"
   Remove-Item -LiteralPath $file.FullName
   ```

   While tokens arrive, use the elevated window.

   ```powershell
   $start = Get-Date
   Stop-Service -Name $svc
   ((Get-Date) - $start).TotalSeconds
   sc.exe query $svc
   $filter = @{ LogName = 'System'
                Id = 4101
                StartTime = $start }
   Get-WinEvent -FilterHashtable $filter -ErrorAction SilentlyContinue
   ```

   Expect the stream to finish or reach the drain limit, `STOPPED`, zero exit
   codes and no display-driver reset event. Look for `service: STOP: draining`,
   `stopping: draining in-flight requests` and `service: stopped` in the log.
4. **Repeat three start, request and stop cycles.** Confirm each response,
   compare available memory after each stop with the baseline and check the
   current log and `.log.1`. A successful response alone cannot rule out a leak.
5. **Optional boot check.** With delayed automatic start and an approved Windows
   restart, leave the service running through shutdown. Check the previous log
   for `service: PRESHUTDOWN: draining` and `service: stopped`. Verify service
   availability after delayed startup and repeat the request.
6. **Recovery remains unverified.** The old no-card drill with `-Device -1`
   hits the launcher's no-card guard when HIP enumeration succeeds. It cannot
   verify recovery. A suitable drill would need to pass preflight and fail at
   service startup, then show one restart and no further retry on the next failure.
7. **Uninstall while running.** [Remove the service](#remove-a-service).
   Confirm `Get-Service -Name $svc -ErrorAction SilentlyContinue` returns nothing
   and `Get-ChildItem -LiteralPath $dir` still lists the YAML and logs.

### In the package

Both editions include `Brilliance Server.cmd` and `bin\brl-stacks.exe`.
The source-only host tests (`win\tests\`, `service_win_test`) exercise the
service command line in a console. Outside SCM it prints
`not started by the Service Control Manager` and the log path. The log records
`(console) status` lines. Ctrl-C or Ctrl-Break stops the engine. The event
`Local\brilliance-service-stop-<pid>` takes the service's own STOP path.

## Update

See [Updates and recovery](TROUBLESHOOTING.md#updates-and-recovery) for both editions.
For a registered service, [preserve its settings and key](#moving-a-service-to-a-new-release) first.

## What the editions include

Full is the default download. Choose Server for a headless installation.
Both include the same API, profiles, downloads, inference providers, Fleet web
dashboard, Windows service, support reports and stack capture. Full adds Desktop
with local µPi chat and BetterBench, plus model inspection, conversion, stack
symbol resolution and hardware validation. A separate Desktop can select
Server in Settings. Server's private Python omits GUI tools, package installation
and virtual environment creation.

Both editions read architecture declarations from a local index and load DLLs
on demand, including when a running server changes architectures. The loader
inspects changed or custom DLLs directly. A missing or unreadable index triggers
full discovery. Kernel selection and provider precedence stay the same.

[Back to the top](#brilliance-server) · [All guides](https://github.com/adamczhang/Brilliance#documentation) · Offline, open `README.txt`.
