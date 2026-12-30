# RadianceOpenCast on Windows

[Code000-211/RadianceOpenCast](https://github.com/Code000-211/RadianceOpenCast),
tag `v7.0.0`, commit `2c28fb31137d5d88e3ea9e16256496a0de687dcd`. The Windows build
uses Brilliance SDK epoch 2 and Radiance ABI 54. Rebuild against that SDK.
The Apache-2.0 licence is in `win/licenses/RadianceOpenCast.LICENSE` and the
attribution is in `NOTICE`. Upstream has no separate notice.

## File map

Upstream paths are relative to `plugin/opencast/`.

| Path | Windows integration |
|---|---|
| `CMakeLists.txt` | Use `rad_add_plugin` in-tree or with the installed SDK. Build a separate home, the configured HIP targets and a host CTest. Install the CLI with the in-tree build. |
| `src/exports.cpp` | Advertise the 7.0.0 kernel plugin with the dual-depth probe. `RAD_PLUGIN_ABI_LAYOUT_EXPORT` supplies the Windows SDK record. |
| `src/ocast_format.h`, `src/ocast_loader.cpp` | Bundle format, checksums, policy and profile lookup. Resolve the early probe by gate or layer and pack its projection table. Require integral, bounded probe indices. Unknown explicit profiles return no match. |
| `src/opencast_plugin.h`, `src/opencast_kernels.h`, `src/opencast_host.cpp` | Upstream runtime declarations, kernel declarations and host reference math including per-slot early projection and consumption. |
| `src/opencast_hip.hip` | Use 64-bit `long long` and `int64_t` for sizes and offsets, including the early probe and router. Check all six row counts and the PID sequence grid against 65,535 before launch. Bound the stream dimension to eight. The think-exit bias kernel uses one block. |
| `src/opencast_plugin.cpp` | Reject unreadable bundles, unknown explicit profiles, inconsistent policy or tensor shapes, incompatible graph dimensions and failed GPU uploads. Check early gate, layer, projection sizes and device buffer initialization. Omit the gateway options, startup and shutdown. |
| `src/ocast_telemetry.h`, `src/ocast_ttc_gateway.h`, `src/ocast_ttc_gateway.cpp` | Keep shared telemetry and portable helpers. Exclude the POSIX networking implementation on Windows. The gateway relays inference, the model list and health probes only (`ttc_gateway_route_allowed`), marks what it relays with `Via` and `X-Forwarded-For`, passes `Origin` on and refuses a request head with a stray CR, LF or NUL. |
| `python/ocast_cli.py`, `tests/test_ocast_cli.py` | Upstream CLI and standard-library tests for bundle and shim operations. |
| `tests/ocast_plugin_test.cpp` | Check DLL exports, profile and bundle refusals, six operations and the two available plugin options. Exercise the dual-depth probe, stale-slot reset and malformed policies. Keep portable TTC helper tests, the relayed-route list included, and exclude the socket fixture. |

The embedded TTC listener and `ocast-ttc-proxy` depend on POSIX socket headers,
file descriptors and `poll`. Neither is built or installed on Windows. No
gateway request processing or automatic per-request profile selection runs here.
Upstream Linux setup instructions and ignore rules are omitted.

## Release scope

The delta from `v6.5.0` (`4e0b5bf0`) adds the optional dual-depth router for
`.ocast` bundles. A prefill token gate projects the final row for each slot at
the early layer. The later router consumes that projection once. Bundles without
an early probe retain the existing context sampling path.

**Protocol v4 is excluded.** There is no `.ocrv` reader, tap DLL, live control
file, gateway or request queue in this Windows port. At the released tag,
[`src/opencast_tap_v4.hip`](https://github.com/Code000-211/RadianceOpenCast/blob/2c28fb31137d5d88e3ea9e16256496a0de687dcd/src/opencast_tap_v4.hip#L1944-L1949)
accepts an unchecked hidden width. The kernel uses it as the loop bound for
a 128-element shared array (lines 813 and 889). The tag's
[`src/ocrv_protocol.h`](https://github.com/Code000-211/RadianceOpenCast/blob/2c28fb31137d5d88e3ea9e16256496a0de687dcd/src/ocrv_protocol.h#L64)
calls the seventh field a route count, while the tap treats it as OOD rank.
The producer wraps the queue head modulo 16 (line 269), while the consumer
tests `head > tail` (tap line 682). These issues are independent of Windows.
No later commits are included.

The new `src/ocast_v7_gateway.{h,cpp}`, `tools/ocast_ttc_proxy.cpp` changes,
gateway tests and tap build rules are omitted with those components. Upstream
repository instructions and Linux instructions are outside the file map.

## Contract and checks

[Windows setup](../../win/PLUGINS.md#27-radianceopencast-code000) describes the
opt-in profile. `win/cmake/BrillianceProjects.cmake` adds this project and
`win/cmake/package.tsv` lists its DLL and CLI for installation and package audit.
`win/serve.ps1` and `win/libexec/activation.ps1` select `radiance_home_opencast`
in a build or `share/radiance-opencast` in a package. The Sandbox skips these
profiles. No shipped model preset selects OpenCast. No trained bundle ships.

The GGUF and JSON shim tell the model graph which operations to schedule.
The DLL uses the full `.ocast` policy and tensors. The six host rows and their
HIP counterparts cover `hc_cast_route`, `hc_cast_add`, `hc_token_gate_eval`,
`hc_token_gate_add`, `hc_cast_tgate_add` and `hc_token_gate_pid`. Layer binding
uses the explicit layer index or the upstream stride table and band cursor.
The model and shim determine which rows run. Inspect the resolved device rows
in `/graph` after a request to verify selection.

`ocast_plugin_test` covers host math, the loader and the DLL. The separate
`shipped_plugins_test` checks registry isolation. `tests/oot_plugins.sh` compares
tree and SDK schemas. Package checks cover the home, CLI and both GPU targets.
No shared engine, architecture or `libr4d` changes are required.
