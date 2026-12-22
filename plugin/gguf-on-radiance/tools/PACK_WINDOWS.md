# Windows host conversion for Flash-Next Coder

This is the Windows entry point for the v0.1.4 pack.sh flow, for Brilliance on Windows. Use 64-bit Windows Python 3.11+ (standard library only). The Python
helpers beside pack_windows.py are adapted from zzpanic/gguf-on-radiance
5c1c150f6d1cac50ea624f7ad30ebc045aac07ab. Keep the upstream license and notices
with the integration. Run from the plugin directory.

## Prerequisites

* Use trusted local Windows binaries from the matching build. The bin directory
  must contain rad-convert.exe, rad-info.exe and their runtime dependencies.
* Under the stock plugin root put ggufimport.dll in quantizers and
  qwen4exp_gguf.dll in architectures. The packer also takes kernels\libref.dll,
  kernels\libavx.dll when present and quantizers\libquant.dll for donor mode.
  Use host-capable builds. Use the Windows build of the importer.
* The packaged helper loads the conversion-only q4g_stub.dll beside it.
  In a source build, specify --host-kernel with the absolute path to
  build-win\hip\plugin\gguf-on-radiance\ref_home\conversion-kernels\q4g_stub.dll.
  Keep this DLL outside all serving plugin homes. Every launch is refused.
* Keep the projector at the input root. Put the shards there or in the Hub's
  matching quant subdirectory. Supply one pair with a common prefix ending in
  FORMAT-00001-of-00002.gguf and FORMAT-00002-of-00002.gguf. Use IQ1_M for
  Coder, or IQ3_S, IQ3_XXS, IQ2_XS or Q2_0 for the unpruned Flash-Next builds.
  Q2_0 also needs the original raw BF16 ple_key-bf16.bin at the input root,
  alongside the projector. Use mmproj-Qwen3.8-Flash-Next-BF16.gguf for all formats. Provide a compatible Flash-Next
  MTP donor or explicitly opt out of MTP. Check model licenses before use.
* Use absolute ASCII paths on fixed local drives, an existing output directory
  and a new .rad filename. Avoid commas in shard paths and semicolons in all
  paths. Use a short writable NTFS path with sparse file support. Use trusted,
  stable directories outside sync roots. The IQ1_M pack with the
  IQR-V4 head takes 57.21 GiB. Allow additional space for the skeleton,
  work files and failed attempts. This helper imposes no memory limit.
  Mapped files during a real conversion left just 0.3 GiB of host RAM
  available before the converter's working set was trimmed.

## PowerShell

The paths below are examples. The first invocation writes and checks the
skeleton and plan only. Remove --plan-only to produce the file.

~~~powershell
$tools = @('--bin', 'D:\Brl\bin', '--home', 'D:\Brl\share\radiance')
$rows = @('--host-kernel', 'D:\PackOnly\q4g_stub.dll')
python -I -B .\tools\pack_windows.py 'D:\Input Files' D:\Packs\coder.rad @tools @rows --donor D:\Donors\iqr-v4.rad --plan-only
python -I -B .\tools\pack_windows.py 'D:\Input Files' D:\Packs\coder-no-mtp.rad @tools @rows --no-mtp
~~~

Omit @rows when the host libraries already cover the required operations.
Donor mode adds one to the donor's plain BF16 norm gains. A donor whose
header says `source quant gguf` (a pack made by this tool or by upstream's
pack.sh) already stores corrected gains and is copied as it is. Pass
--mtp-as-is for any other donor that does. With --no-mtp disable MTP
drafting when serving.

## Files and safeguards

Each run creates a fresh qpack-<random> directory beside the requested output.
It retains a private copy of the selected DLLs, skel, plan.log, sources.jsonl,
and, as applicable, donor.list, changed.txt, convert.log, pack.list,
check_pack.log and pack.sha256. Keep these local. They can contain paths, metadata and weights.
Review and remove old work directories manually when no longer needed.

The helper launches only the two named executables with a fresh environment,
BRILLIANCE_DEVICE=host and HIP_VISIBLE_DEVICES=-1. Both converter passes use
--cpu and an explicit host kernel list. The Windows converter itself calls
dev_host_only(). The private plugin directory avoids the loader's initial
scan of unrelated device DLLs. There are no downloads, shell commands or
remote input modes. The checks reject UNC paths, mapped drives, reparse points
and offline files. Use trusted inputs and DLLs. These checks do not sandbox
native code or enforce an OS network policy.

The skeleton holds real floats, vision data, tokenizer and template. The
recipe expands $QPACK_SRC from the child environment after tokenization.
Every I8 placeholder must map to ggufimport in the --sources plan. With a donor,
--changed excludes the trunk and plain head tensors from reuse. The helper
checks the resulting head directory and reuse count, then runs upstream's
check_pack.py, which refuses a pack with a weight that is all zeros (a weight
copied from a sparse donor's hole loads and then writes gibberish). It hashes
the staged file and publishes by Windows rename without replacement. After any failure
inspect the work directory. A staged packed.rad is unpublished, even if
pack.sha256 exists. Use the hash against the final file in the output directory.

## Synthetic checks for an authorized Windows test host

The Python checks use a tiny generated two-shard fixture and projector,
a fake donor and a mock converter. They exercise sparse stubs, metadata,
planning, donor reuse guards and refusal paths. The native check is skipped
unless explicitly requested. Use a local TEMP directory.

~~~powershell
python -I -B .\tests\pack_windows_test.py
~~~

For the native check, use an x64 developer shell with the matching Brilliance
ABI headers. Example from the plugin directory with a fresh scratch directory
and the repository root two levels up. Place any required runtime DLLs beside
the checker or importer.

~~~powershell
$work = 'D:\Scratch\qpack-check'
New-Item -ItemType Directory -Path $work -ErrorAction Stop
cl.exe /std:c++20 /EHsc /MD /I..\..\abi .\tests\pack_blocks.cpp "/Fo$work\pack_blocks.obj" "/Fe$work\pack_blocks.exe"
if ($LASTEXITCODE) { throw 'Checker build failed' }
python -I -B .\tests\pack_windows_test.py --native "$work\pack_blocks.exe" D:\Brl\share\radiance\quantizers\ggufimport.dll
~~~

The checker loads the importer and verifies its ABI version and layout. It
calls the quantizer on one row at a time with no input floats, reconstructs
the original two blocks per row independently and compares every byte.
It covers Q2_0 gate/up experts across shards, regrouped Q8_0 value heads
and unchanged Q6_K ssm_out rows, plus missing, wrong-shape and float inputs.
It does not exercise a real model, full conversion, server or GPU.
