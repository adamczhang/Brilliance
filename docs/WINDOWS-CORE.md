# Windows Core

Brilliance has four parts: the Windows Desktop App, Plugins, Windows Core and Radiance Core
([README: How it's built](../README.md#how-its-built)). This page defines Windows Core for contributors:
what it owns, where the code lives, how it meets the other three parts, and which of its files one
inference request passes through.

**Windows Core is everything Brilliance owns outright to run Radiance well on Windows.** Radiance Core
decides *what* the engine computes. Windows Core decides *how it runs on this machine*: the operating
system, the GPUs, memory, processes, plugins, client behaviour, and how a model is started and shipped.

## Components

| Component | Owns | Where |
| --- | --- | --- |
| Platform layer | Files, processes, services, job objects, console stop and reload events, GPU and system queries, POSIX compatibility shims, link probes and the stop journal | `win/os/`, `win/compat/`, `win/diag/`, `core/diag/linkprobe.*`, `core/engine_linkprobe.cpp`, `core/util/stoplog.*` |
| Device backend | Brilliance Runtime (`brt-hip`): streams, events, copies and fills, the ranged-copy kernel, elastic and pinned memory, Windows GPU-memory accounting (DXGI and D3DKMT), the stall watch, the collective trace, and the typed binding of the collective library's optional exports | `win/brt/device_binding.cpp`, `win/brt/hip_device.cpp`, `win/device/` (`hip_copy.hip`, `transport.{h,cpp}`, `stall_watch.h`, `coll_trace.*`, `list_cards.*`); seams in `core/device/hip.cpp` and `core/device/dispatch.cpp` |
| Collective transport | The multi-card all-reduce's host-mailbox and resend family, its bounded give-up and sequencing, the section mailboxes that join separate processes, and the setup and binding of the collective (see "libr4d's line" below) | `libr4d/r4d_ar_wide_*`, `libr4d/r4d_ar4_weights.h`, `libr4d/r4d_mbsec.h`, seams in `libr4d/r4d_ar_seq.h` and `libr4d/r4d_ar_entry.hip` |
| Memory budget | Host RAM and pinned-memory policy: limits, reservations, the host-RAM floor, Fleet's host room, PPC job admission, refusal reasons, VRAM other programs hold, the machine report | values in `core/device/host_budget.h`, `host_policy.h`, `pin_cap.h`; policy in `win/os/host_budget.{h,cpp}`; probes in `win/os/host_probe.h`, `host_budget_win32.cpp`; the pin account in `win/device/pin_ledger.h`, `pin_snapshot.h`; callers' inputs in `core/place/host_admit.h`, `core/mem/vram_others.*`, `core/mem/vram_fit.h` |
| Process per card | Rank layout, the job's control section and rings, step and sampler records, supervision, recovery, `-Advise` | `core/ppc/`, `core/engine_ppc.cpp` |
| Client adapters | Brilliance's client behaviour in the API server: Anthropic and OpenAI translation, tool search and `tool_reference`, grammar and request limits, shutdown and drain | named seams in `core/server/`: `client-oai` (`oai.*`), `client-messages` (`oai_anthropic.cpp`), `client-stop` (`front.*`, `http.*`, `server.*`, `sink.*`), plus `terms.cpp` |
| Plugin gate | Brilliance SDK ABI 1 beside Radiance ABI 50, host-export and DLL checks, the expected-package catalog, and the reviewed private overlays that stage a plugin's private kernel copies | `abi/brl_plugin_sdk.h`, `core/plugin/plugin_abi_check.h`, `abi_layout_compat.h`, `plugin_dlopen.h`, `win/cmake/RadWindowsPlugin.cmake`, `win/cmake/package.tsv`, `win/cmake/BrillianceOverlay.cmake`, `win/cmake/private_overlay.py` |
| Activation | The one activation contract: which profile turns on which plugin and home, in what order, from the package catalog; the environment, downloads and updates | `win/libexec/activation.ps1` (used by `win/serve.ps1`, `win/package.ps1` and `win/tools/package_audit.py`; the Desktop starts models through `serve.ps1`), `win/serve.ps1`, `win/libexec/`, `win/app/Brilliance Server.cmd` |
| Product | Profiles, build wiring, setup, packaging, licences | `win/profiles/`, `win/cmake/`, `win/build.ps1`, `win/setup.ps1`, `win/package.ps1`, `win/licenses/` |
| Checks | The upstream inventory, ABI, staging, installed-SDK and Windows tests | `win/tests/`, `win/tools/`, `win/upstream/upstream-*.tsv` |

The device backend and the collective transport are Windows Core's only parts on the per-token path, with
two thin hooks in Radiance Core's issue loop ("Critical path" below). On one card, per-token time is
mostly kernel-library code, which is Radiance Core.

A plugin's own overlay manifest (`plugin/<project>/overlay.tsv`) belongs to that plugin. Windows Core owns
only the tooling that checks a manifest against the inventory's reviewed pairs and stages it at build time.

## libr4d's line

`libr4d/` is Radiance Core's RDNA 4 kernel library, with one Windows-owned family inside it:

- **Windows Core:** the `r4d_ar_wide_*` host-mailbox and resend family (`r4d_ar_wide_host.hip`,
  `r4d_ar_wide_host.h`, `r4d_ar_wide_x.h`, `r4d_ar_wide_coded.h`, `r4d_ar_wide_rs.hip`,
  `r4d_ar_wide_ts.hip`, `r4d_ar_wide_tw.hip`, `r4d_ar_wide_lean.hip`), the four-rank shard weights
  (`r4d_ar4_weights.h`), the section mailboxes (`r4d_mbsec.h`), the bounded give-up, fault injection and
  acknowledged exchange in `r4d_ar_seq.h`, and the setup and binding in `r4d_ar_entry.hip`.
- **Radiance Core (tracked upstream):** the 2-rank and N-rank push kernels, the codecs, and the fused
  epilogues (`ln_had_quant_i8`, `ihc_junction`, `mhc_pcn`), with every other kernel in the library.

**The cards exchange through host memory.** The Windows backend has no AQL queues, so no chained launches
(it is named `brt-hip`, and chaining is turned on only for a backend named `aql`) and no direct dispatch
(`AMD_DIRECT_DISPATCH` is deliberately left unset). Peer access is probed, not assumed: `n_peer_access`
counts any refusal of `hipDeviceEnablePeerAccess` as no peer, and Windows gives these cards none, so the
engine selects the collective rows that require `device.p2p == 0`. Their scratch and flags live in pinned
host memory that each card reaches over its own link, and no card addresses another's VRAM. Four ranks
on the host path run the wide family. One process per card always runs with peer access off, and its
mailboxes live in named sections that every rank process maps.

Each process, including each PPC rank, binds transport once in `win/device/transport.cpp` after the
registry validates the selected plugin set. The loader still enforces the required plugin ABI. All
transport exports are optional: the first traffic provider wins, every kernel's mailbox default runs
in load order, and device diagnostics and abort gates use the selected `libr4d.dll` and `libref.dll`
handles, never a process-wide filename search. A private kernel cannot replace the device fault poll.

Step polling and traffic accounting run while the engine owns the set and load typed function pointers
without a lock. A `transport::View` protects setup and diagnostic calls that can race the final close.
The last registry retires the hooks before unloading any DLL. An abort watcher stops retrying if the
binding generation changes. `transport_binding_test` exercises these boundaries with host DLLs.

## Contracts with the other parts

- **Radiance Core.** Radiance owns tensor and pool requirements and decides when to ask for memory.
  Windows Core owns the operating-system limits, reservations and refusals. Host admission runs one way:
  the values and arithmetic (`core/device/host_budget.h`, `win/os/host_budget.{h,cpp}`) depend on
  nothing above them, the Windows probes (`win/os/host_probe.h`) depend only on those, and bring-up,
  Fleet and the PPC job translate their own figures into budget inputs at their boundary.
  `win/tests/host_budget_isolation.cmake` holds that include boundary. Windows code changes Radiance
  files only at recorded seams, each with a reason, an owner and a regression test, which the upstream
  inventory (`win/upstream/upstream-rules.tsv` and `upstream-paths.tsv`, checked by
  `win/tools/upstream_inventory.py`) names file by file. Examples: `brt-hip` completes the device table
  in `core/device/hip.cpp` and is chosen in `select_backend` in `core/device/dispatch.cpp`.
- **Plugins.** Windows Core loads, checks and activates plugins, and the plugin gate decides compatibility.
  It contains no plugin code, and plugins don't patch Windows Core. A private overlay replaces internal
  kernels only through its declared manifest.
- **Windows Desktop App.** Windows Core provides versioned facts (the machine report, launch results) and
  the one launch path. The Desktop reads them and never feeds an estimate back as authority.

## Rules

- **Dependencies run one way.** Probes don't depend on placement, the engine, the launcher or the UI, and
  policy doesn't depend on the Desktop.
- **One implementation per concern:** one memory budget, one activation contract (`activation.ps1`), one
  collective setup and binding. No parallel copies, and no fallback that keeps an older policy alive.
- **The hot path stays lean.** Symbols are bound once at setup; nothing new is allocated, locked or looked
  up per token.
- **A Windows optimization changes one component behind its tested contract.** A speed claim needs its own
  measurement.

## Critical path

This is the order in which one inference request passes through Windows Core, traced from the code. Each
step names the file and the function to open. **[WC]** marks a Windows Core step. Lines marked *RC* are
Radiance Core, shown only to connect the steps. In a mixed file, the Windows-owned seam is named. The path
is for a chat request (`/v1/chat/completions` or `/v1/messages`) to a model that is already configured.

### Once: launch and load

1. **[WC]** `win/serve.ps1`: `Find-BrlProfile` finds the profile, and `Get-HipDevices` asks a separate
   `radiance --list-cards` process which cards HIP shows.
2. **[WC]** `win/libexec/activation.ps1`: `Select-BrlActivation` reads the profile's `kernels:` and Looper
   lines against `win/cmake/package.tsv`, and `Resolve-BrlActivation` orders the plugin homes into
   `RADIANCE_HOME`. `serve.ps1` then runs `radiance.exe --config <profile>`, directly or hidden through
   `win/tools/serve-bg.ps1`.
3. **[WC]** `core/main.cpp`, the Windows `main` (Windows-owned seam): `rad::os::process_init` in
   `win/os/os_win32.cpp` sets priority and timers, or `service_main` in `win/os/service_win32.cpp` runs
   the same entry as a service.
   - *RC:* `radiance_main` reads the profile with `rad::fleet::load` (`core/fleet/config.cpp`).
   - **PPC only [WC]:** `core/ppc/supervise.cpp`, `supervise`. The supervisor loads no HIP. It probes the
     cards in a child process (`run_probe`), sets the job's pin limit (`resolve_pin_limit`,
     `core/ppc/job.cpp`), creates the control section and rings (`Ctl::create`, `core/ppc/ctl.cpp`), and
     starts one suspended rank process per card in a job object. Each rank process enters step 3 again
     with `--ppc-rank` and joins the job (`ppc::link_start`). Rank 0 continues with step 4 and serves
     HTTP. Ranks above 0 skip the fleet, run `Engine::start` (steps 6 to 9), and then `Engine::follow`.
4. *RC:* `rad::fleet::run` in `core/fleet/fleet.cpp` reads the terms page (`load_terms_page`, Windows-owned,
   `core/server/terms.cpp`) and constructs the `Fleet`.
5. **[WC] Host budget.** In the `Fleet` constructor's `_WIN32` seam, `set_host_budget(fleet_host_snapshot())`
   calls `device_pin_snapshot` (`core/device/dispatch.cpp`), then `brt_pin_snapshot` and
   `pin_limit_locked` (`win/brt/hip_device.cpp`), then `hb::probe` (`win/os/host_budget_win32.cpp`, DXGI
   and RAM readings), then `hb::budget` and `hb::fleet_budget` (`win/os/host_budget.cpp`).
   - *RC:* `Fleet::run` lists the usable cards, registers `os::on_terminate` and `os::on_reload` in its
     `_WIN32` seam, and starts the preload through `Fleet::load_op`. That waits for host room
     (`Fleet::host_room`, a call to `hb::fleet_room` on Windows) and starts a new `Engine` with
     `Engine::start` (`core/engine_bringup.cpp`).
6. **[WC] Device bring-up.** The first device call runs `select_backend` (`core/device/dispatch.cpp`, the
   `_WIN32` branch), which takes `brt_bind_hip` (`win/brt/hip_device.cpp`).
   `runtime_defaults` sets the HIP environment before the first HIP call.
   - **PPC only [WC]:** `Engine::ppc_link_start` (`core/engine_ppc.cpp`) attaches to the job and sets
     `BRILLIANCE_MAILBOX_SECTIONS=1`, so the collectives' mailboxes live in named sections.
7. **[WC] Plugin selection and transport binding.** `Engine::load_plugins` calls `rad_tools_load_plugins`
   (`core/build/startup.cpp`). For each DLL, `Registry::stage_` (`core/plugin/loader.cpp`, the SDK seam)
   refuses missing host exports (`missing_host_imports`) and checks the Radiance and Brilliance ABIs
   (`check_open_plugin`, `core/plugin/plugin_abi_check.h`). After `Registry::check_complete`, `_WIN32`
   code calls `transport::bind` (`win/device/transport.cpp`). `Engine::load_plugins` then hands the bound
   traffic hook to the context.
8. **[WC] Peer probe and link probe.** `Engine::start` asks `dev_peer_access` for every pair of the ranks'
   cards. On Windows that is `n_peer_access` (`win/brt/hip_device.cpp`), and no peer access results
   (see "libr4d's line"). PPC sets it off. `link_probe_run` (`core/engine_linkprobe.cpp`) measures each
   card's host link.
   - **PPC only [WC]:** `Engine::ppc_agree_program` checks that every rank declared the same program.
9. **[WC] Admission and pinned memory.** `Engine::plan` (*RC*) calls the Windows-owned
   `expert_tier_admission`, which sums the host need with `host_admit` (`core/place/host_admit.h`) against
   `hb::planning_cap`. Under PPC it also calls `Engine::ppc_admit`, so every rank reaches the same
   `hb::admit_job` verdict. Weights, KV and contexts follow (*RC:* `load_weights`, `configure_kv`,
   `Ctx::init`). Every pinned allocation goes through `rad_dev_alloc` (`core/device/dispatch.cpp`) to
   `n_alloc_as` (`win/brt/hip_device.cpp`), whose `pin_reserve` charges `pin_ledger.h` before it calls
   `hipHostMalloc`.
10. *RC:* `Engine::serve` (`core/engine.cpp`) starts one rank thread per local card (`rank_loop`), the step
    loop (`step_loop`), and `Engine::run_server` (`core/engine_server.cpp`), which builds the `Server` and
    attaches it to the fleet's front (`Front::attach`). The listener runs in `Front::run`, a call to
    `HttpTransport::serve` (`core/server/http.cpp`).

### Per request

11. **[WC] Accept and route** (`client-stop` seam). `HttpTransport::serve` (`core/server/http.cpp`) accepts
    the connection. `Front::forward` (`core/server/front.cpp`) leases the model and calls
    `Router::dispatch` on its server.
12. **[WC] Client translation.** `Server::handle_chat` (`core/server/server.cpp`) calls
    `parse_chat_request` (`core/server/oai.cpp`, `client-oai`), which applies the request bounds, the
    grammar admission and the reasoning-delimiter limits. `Server::handle_messages` first calls
    `anthropic_to_chat` (`core/server/oai_anthropic.cpp`, `client-messages`) for tools, tool search and
    `tool_reference`.
    - *RC:* the chat template renders and tokenizes the prompt (`core/text/chatfmt.cpp` through the
      template bridge, `core/text/tokenizer*.cpp`).
13. **[WC] Admission and submit** (`client-stop`). `Server::serve` calls `Server::admit` (request limits),
    then `streaming_completion`, then `submit_all`.
    - *RC:* `SchedulerBridge::submit_all` (`core/server/bridges.h`) calls `Scheduler::add`
      (`core/sched/scheduler.cpp`).

### Per step (prefill chunks and each decode step)

14. *RC:* `Engine::step_loop` asks `Scheduler::step` for the next batch. Its `BatchBuilder::build`
    (`core/sched/batch.cpp`) uploads the step's tables with `rad_memcpy_ranges_async`.
15. **[WC]** On Windows that copy is `n_memcpy_ranges_async` (`win/brt/hip_device.cpp`), which launches
    `brl_hip_copy_ranges` (`win/device/hip_copy.hip`) as a kernel on the rank's stream.
    - **PPC only [WC]:** the leader encodes the step's decisions into each follower's ring
      (`Engine::seam_write`, `Ctl::ring_reserve`, `core/ppc/wire.cpp`) and calls `ppc_leader_check` each
      pass. Each follower's `Engine::follow` takes the record (`Ctl::ring_next`, `decode_cmd`) and runs
      the step on its own card.
16. *RC:* the step loop releases the rank threads (`RankBarrier`). Each `rank_loop` calls `Ctx::run_step`
    (`core/runtime/ctx.cpp`). `brt-hip` has no recorded passes, so every op is issued live through
    `Ctx::issue_body` (`core/runtime/issue.cpp`). A plugin's kernel launches straight onto the rank's HIP
    stream.
17. **[WC] Issue hooks** (the `_WIN32` block in `Ctx::issue_body`). After a collective op,
    `rad_dev_submit` (`core/device/dispatch.cpp`) calls `brt_submit`, so the work reaches the card
    now. After every launch, `rad_dev_note_launch` calls `brt_note_launch`, which updates the stall
    watch's beacon.
18. **[WC] Collectives** (TP and PPC only). The all-reduce or all-gather rows bound to `libr4d.dll` run
    through `r4d_ar_entry.hip`. On the host-mailbox instance set up by `r4d_rad_ar_host_init`, two ranks
    run the push kernels and four ranks run the wide family (`r4d_arw_*` in `r4d_ar_wide_host.hip`).
    Every rank's handshake uses `r4d_ar_seq.h`. In one process the ranks are threads, and the mailbox is
    `hipHostMalloc` memory. Under PPC they are processes, and the mailbox is a named section
    (`r4d_mbsec.h`).
19. *RC:* the sampler runs on the same stream behind the model (`Sampler::run`, `core/sample/sampler.cpp`).
20. **[WC] Wait and fault check.** `Engine::collect_step` (*RC*, `core/engine.cpp`) waits on the step's
    event with `rad_event_sync`, which on Windows is `n_event_sync`. It then calls
    `coll_fault_check`, which reads `n_coll_fault_poll`, then `transport::poll`, then `r4d_ar_fault_poll`
    in `libr4d.dll`.
21. *RC:* `Scheduler::commit` appends each accepted token and pushes it to the request's sink
    (`sink_push_deferred`, which calls `Sink::push`).
22. **[WC] Stream the reply** (`client-stop` and `client-oai`/`client-messages`). The HTTP thread's
    `Server::pump` reads the sink (`Sink::read`, `core/server/sink.cpp`). `ChatDeltaStream`
    (`core/server/oai.cpp`) or `AnthropicStream` (`core/server/oai_anthropic.cpp`) frames each delta.
    httplib's chunked provider, set in `HttpTransport::serve` (`core/server/http.cpp`), writes it.
    - *RC:* the reply parser splits reasoning and tool calls (`core/text/chatparse.cpp`).

### Stop and cancel

23. **[WC]** A closed connection or a stop string makes `Server::pump` or `Server::cancel_all` call
    `Sink::request_cancel` and the scheduler's `cancel` (*RC*, `Scheduler::cancel`).
24. **[WC]** Ctrl-C, Ctrl-Break or a service stop reaches `os::on_terminate` (`win/os/os_win32.cpp`). The
    fleet's loop ends, `Fleet::stop_all` (*RC*) calls `Front::begin_stop` (`client-stop`), and each engine
    drains. Under PPC the leader stops the followers (`Engine::ppc_stop_followers`), and the supervisor's
    `watch_job` sees the job end.

### Where the three layouts differ

| Layout | Processes and cards | What changes on the path |
| --- | --- | --- |
| One card | One process, one rank thread | No collectives. Steps 15 to 17 and 20 run on one stream. Step 18 does not run, and step 20's fault check finds nothing. |
| Several cards in one process (TP) | One process, one rank thread per card | Step 16 releases every rank thread. Step 18 runs on each rank's stream, with the mailbox in `hipHostMalloc` memory. |
| One process per card (PPC) | A supervisor plus one rank process per card | The supervisor runs in step 3, and the link and admission run in steps 6 and 9 on every rank. Step 15 adds the leader's step records and the followers' `Engine::follow`. Step 18's mailbox is a named section. HTTP, scheduling and sampling decisions run on rank 0 only. |

### Hot path and setup

- **Per token (every step):** steps 14 to 22. Their Windows Core parts are the ranged copy (15), the issue
  hooks (17), the collectives (18), the event wait and fault poll (20), and, under PPC, the step records
  (15). Steps 21 and 22 run per token on the HTTP side.
- **Per request:** steps 11 to 13, and 23 when a request is cancelled.
- **Setup only:** steps 1 to 10 and 24.

### What the code does not settle

- Whether a pair of cards gets peer access is the driver's answer at run time. The code probes for it
  (`n_peer_access`). The statement that Windows gives these cards none comes from the
  [README](../README.md) and the run logs, not from a fixed setting, except under PPC, which sets it off.
- Which collective kernel runs depends on the rows selected for the model, the shape and the rank count,
  so step 18 names the entry points rather than one kernel per model.
- Inside steps 12, 16 and 21, the engine's own calls (template rendering, graph issue, scheduling) are
  Radiance Core and are not traced further here.

## Not Windows Core

Model architectures, the kernel libraries (apart from the collective family above), the fleet, scheduling,
sampling, text and chat parsing, formats, the API server apart from the client adapters, and the Sandbox
web client belong to Radiance Core, on upstream paths. Changes carried into them from upstream ports
(Fleet's retry, waiter order and orphan cancel, or the Hermes tool envelopes and longer thinking closers)
stay Radiance Core. Plugin code belongs to its project in `plugin/<project>/`, and the desktop window
belongs to the Windows Desktop App.

### Components by part

| Component | Part | Where |
| --- | --- | --- |
| Desktop window, local engine selection, local files, verified models, loading and switching | Windows Desktop App | `win/app/` |
| Desktop companion (local µPi chat and BetterBench in Full) and its default settings | Windows Desktop App | `win/dashboard/` |
| KTQ quantization plugins | Plugins (DLL) | `plugin/ktq/` |
| Radiance Looper and HC-Cascade (Preview) | Plugins | `plugin/looper/` |
| OpenCast steering (opt-in) | Plugins (DLL) | `plugin/opencast/` |
| ERNIE 5.5 kernels | Plugins (private overlay) | `plugin/ernie55/` |
| RadianceQwen4 kernels (selectable with `-Plugin qwen4`) | Plugins (private overlay) | `plugin/qwen4/` |
| PP2×TP2 two-stage pipeline (experimental) | Plugins (static extension) | `plugin/pp2xtp2/` |
| GPU-RAID0 replica router (record only; the project lives outside this tree) | Plugins (external) | `plugin/gpu-raid0/` |
| NemoChonk, NemoSand, Nemotron Nano and Relic-Y2K | Plugins | `plugin/nemochonk/`, `plugin/nemosand/`, `plugin/nemotronnano/`, `plugin/relicy2k/` |
| Pearcenator kernels and alternative model loaders | Plugins | `plugin/pearcenator/`, `plugin/tp4lab/`, `plugin/radiance-mesh/` |
| GLM and SpecHub plugins | Plugins (from upstream Radiance) | `plugin/glm/`, `plugin/spechub/` |
| Windows platform layer (files, processes, services, GPU and system queries) | Windows Core | `win/os/`, `win/compat/`, `win/diag/` |
| HIP device backend (streams, events, copies and fills, pinned memory, GPU-memory accounting, stall watch, transport binding) | Windows Core | `win/brt/` and `win/device/` |
| Multi-card collective transport (host mailbox, resend, setup and binding) | Windows Core | `libr4d/r4d_ar_wide_*`, `libr4d/r4d_ar_seq.h`, `libr4d/r4d_ar_entry.hip`, `libr4d/r4d_mbsec.h` |
| Host and pinned-memory budget (limits, reservations, refusals) | Windows Core | `win/os/host_budget*`, `win/os/host_probe.h`, `core/device/host_budget.h`, `core/place/host_admit.h`, `win/device/pin_ledger.h` |
| One process per card (ranks, jobs, recovery, `-Advise`) | Windows Core | `core/ppc/`, `core/engine_ppc.cpp` |
| Client adapters (Anthropic and OpenAI translation, tool search, limits, shutdown) | Windows Core | seams in `core/server/` |
| Plugin SDK check (Brilliance SDK ABI 2 beside Radiance ABI 54) | Windows Core | `abi/brl_plugin_sdk.h`, `core/plugin/plugin_abi_check.h`, `win/cmake/RadWindowsPlugin.cmake` |
| Launcher, downloads and updates | Windows Core | `win/serve.cmd`, `win/engine/`, `win/app/Brilliance Server.cmd`, `win/updater/`, `win/libexec/` |
| Profiles | Windows Core | `win/profiles/` |
| Build, setup and packaging | Windows Core | `win/cmake/`, `win/build.ps1`, `win/setup.ps1`, `win/package.ps1` |
| Windows tests and checks | Windows Core | `win/tests/`, `win/tools/` |
| Engine runtime (scheduler, memory, placement, sampling, text, formats, API server) | Radiance Core | `core/` |
| Model architectures | Radiance Core | `arch/` |
| GPU and CPU kernel libraries (RDNA 4 in `libr4d`, apart from the collective transport) | Radiance Core | `kernelcommon/`, `lib*/` |
| Operator and data contracts | Radiance Core | `abi/` |
| Sandbox web client | Radiance Core | `dashboard/` |

## Build prerequisites

### RX 7800 XT source build

[jazzatar](https://github.com/adamczhang/Brilliance/pull/69) contributed the
`gfx1101` setup changes and reported testing on an RX 7800 XT. This is an
experimental single-card build. The integrated changes still need verification
on that hardware. The Windows ZIP and RDNA4 model patches do not apply.

Follow the [build prerequisites](#what-you-need-to-build-from-source) in a clean
checkout, separate from RDNA4. From the repository root in PowerShell, run

```powershell
.\win\setup.ps1 -GpuTarget gfx1101
.\win\build.ps1 -Flavor hip -GpuTargets gfx1101
```

Setup remembers the target. The RX 7900 XT profile and memory settings below
were developed for a 20 GB card. Check memory separately for the 16 GB RX 7800 XT.

### RX 7900 source build

Use a separate checkout for a single Radeon RX 7900 (`gfx1100`). The [build prerequisites](#what-you-need-to-build-from-source)
apply. From the repository root in PowerShell, run

```powershell
.\win\setup.ps1 -GpuTarget gfx1100
.\win\build.ps1 -Flavor hip -GpuTargets gfx1100
```

Setup remembers the target. A fresh setup without a target uses the two RDNA4 chips.
Keep the HIP build folders separate when changing GPU families. Old kernel DLLs can
otherwise remain in the discovery path. This build uses `libr3d` and `libgeneric`.
The RDNA4 model patches and the prebuilt Windows package require RDNA4.

For the Swift IQ8R example below, place the matching
container in your model folder or pass its path with `-Model`. The optional CPU tail
uses AVX-512 VNNI or AVX-VNNI. These settings reproduce the contributor's thread selection
on a 32-thread host. Leave `RADIANCE_CPU_TAIL_CPU0` unset.

```powershell
$env:RADIANCE_CPU_TAIL = '1'
$env:RADIANCE_CPU_TAIL_THREADS = '24'
.\win\serve.cmd .\win\rdna3\swift-iq8r-512k-c4096.yaml
```

[a935027590](https://github.com/adamczhang/Brilliance/pull/32) reported Qwen4 DFlash2
text generation on a 20 GB RX 7900 XT using an earlier build. Their
[RDNA3 follow-up](https://github.com/adamczhang/Brilliance/pull/40) adds attention
kernels and shares reads of overlapping QSA pages across query rows during prefill.
The contributor compared individual operators on an RX 7900 XT, then built the published
2026.12.18-r2 source for `gfx1100` without patches: all four RDNA3 device tests passed and a short
Qwen4-35B-A3B IQ3R-V4 + DFlash2 generation worked on one card
([report](https://github.com/adamczhang/Brilliance/pull/40#issuecomment-7860402983)).
Multi-card operation remains unverified.

A guard for [#44](https://github.com/adamczhang/Brilliance/issues/44)'s first-token collapse with
Qwen4 IQ3R-S keeps every value slot any query in a sparse QSA row can see, and zeros the unused ones
before the matrix multiply. Host and device tests pass, and the change builds for `gfx1100`.
The reporter [confirmed the fix on an RX 7900 XT](https://github.com/adamczhang/Brilliance/issues/44#issuecomment-7874807350).
The R9700 build does not include `libr3d`.

### RX 7600 and RX 7600 XT source build

Use a separate checkout for RDNA3, as for `gfx1100` and `gfx1101`. Setup installs the pinned
ROCm 10.2.0 `rocm-sdk-device-gfx1102` device wheel, detected from the `RX 7600`, `RX 7600 XT` and `RX 7650 GRE`
names. From the repository root in PowerShell, run

```powershell
.\win\setup.ps1 -GpuTarget gfx1102
.\win\build.ps1 -Flavor hip -GpuTargets gfx1102
```

Setup keeps device wheels concrete. To compile the RDNA3 baseline code object on that same
RDNA3 toolchain instead of the exact `gfx1102` build, use
`win\build.ps1 -Flavor hip -GpuTargets gfx11-generic`. Keep RDNA3 and RDNA4 in separate
checkouts and build trees. This is experimental single-card source support. The Windows ZIP and
RDNA4 model patches do not apply. Native Windows inference on the RX 7600 and 7600 XT remains
unverified.

### What you need to build from source

- **Git.**
- **Visual Studio Build Tools with the C++ workload:** an MSVC toolset and the Windows SDK 10.0.26100.0.
  MSVC 14.51 is the tested toolset; without it `setup.ps1` takes the newest 14.x after it and warns.
- **Everything else is pinned and fetched by [`win\setup.ps1`](../win/setup.ps1)** into `.toolchain\`, each
  archive checked against the SHA-256 in the script, and recorded in `.toolchain\toolchain.json`:

| `.toolchain\` | Version |
|---|---|
| `rocm-venv` | ROCm 10.2.0 (TheRock wheels: ROCm's clang, the SDK, and the `gfx1201` and `gfx1200` device libraries; an RDNA3 source build selects one concrete `gfx1100`, `gfx1101` or `gfx1102` wheel with `-GpuTarget`) |
| `cmake` | CMake 4.4.5 |
| `ninja` | Ninja 1.13.2 |
| `ffmpeg` | FFmpeg 8.1.3, Brilliance's LGPL shared build ([win/ffmpeg](../win/ffmpeg/)), pinned by the zip's SHA-256 |
| `python` | CPython 3.13.18 for the ROCm wheels and checkout launcher |
| `downloads` | the archives themselves, kept so a reinstall needs no network |

## Building from source

**RX 7000 desktop GPU?** Follow the [RDNA 3 instructions](../README.md#rdna-3-on-windows)
instead of the default RDNA 4 commands below. Use `gfx1102` for the RX 7650 GRE.

From PowerShell, with the build prerequisites [above](#what-you-need-to-build-from-source):

```powershell
git clone https://github.com/adamczhang/Brilliance.git
cd Brilliance
powershell -NoProfile -ExecutionPolicy Bypass -File win\setup.ps1                     # check the machine; fetch the pinned toolchain
powershell -NoProfile -ExecutionPolicy Bypass -File win\build.ps1 -Flavor hip -Test   # the GPU build and its tests
powershell -NoProfile -ExecutionPolicy Bypass -File win\package.ps1                   # build-win\hip -> dist\Brilliance-<version>-<sha>-win64-full.zip
```

- `setup.ps1 -CheckOnly` reports and changes nothing.
- `build.ps1 -Flavor host` (the default) builds everything that needs no card; `-Flavor hip` the GPU build;
  `-Test` runs the test gate.
- A new GPU build tree compiles a kernel file's two chips side by side, which shortens a full build. A tree
  you already have keeps its old flags until `build.ps1 -Flavor hip -Reconfigure`, which recompiles every
  kernel file once.
- `win\package.ps1` packages a current build as Full by default. Choose `-Edition Server`
  explicitly for Server or `-Edition Both` for the two editions from the same build.
  Source builds and Git updates skip the bootstrap. `-BuildDir build-win\host` makes the CPU package.

[Back to Brilliance](../README.md)
