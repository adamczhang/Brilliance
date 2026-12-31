# Brilliance: the Windows contract tests, beside the tree's own tests/. Added by
# brl_windows_finalize (win/cmake/RadWindows.cmake) when tests are built, once radiance exists.
# They use the tree's harness (tests/rad_test.h) and run under ctest with the unit label.

add_test(NAME package_inventory_test COMMAND ${CMAKE_COMMAND} -DBRL_BUILD=${CMAKE_BINARY_DIR}
         -P "${CMAKE_CURRENT_SOURCE_DIR}/package_inventory_test.cmake")
set_tests_properties(package_inventory_test PROPERTIES LABELS unit)

# radiance as a Windows service, without the Service Control Manager (win/SERVICE.md): the command
# line, the control handler and stop pump, and radiance.exe --service run from a console, on the
# host backend with no card and no model.
add_executable(service_win_test service_win_test.cpp)
target_include_directories(service_win_test PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(service_win_test PRIVATE ws2_32)
target_compile_features(service_win_test PRIVATE cxx_std_20)
target_compile_definitions(service_win_test PRIVATE RAD_SERVICE_TEST_RADIANCE="$<TARGET_FILE:radiance>")
add_dependencies(service_win_test radiance)
# Out of bin/, which is the package's: brl_windows_finalize copies the runtime DLLs here.
set_target_properties(service_win_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/tmp")
add_test(NAME service_win_test COMMAND service_win_test)
# HIP_VISIBLE_DEVICES=-1 keeps the radiance it starts off every card. The servers listen on loopback
# ports 18361-18363.
set_tests_properties(service_win_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 300
  ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;ROCR_VISIBLE_DEVICES=99;RAD_TEST_STRICT=1;RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp;OMP_WAIT_POLICY=passive")

# win\serve.ps1 -Install / -Uninstall without elevation: what -WhatIf prints, exactly, and what the
# service options refuse. Nothing is installed; the SCM is asked only about a service that is not
# there.
add_test(NAME serve_service_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/serve_service_test.ps1" -Exe "$<TARGET_FILE:radiance>")
set_tests_properties(serve_service_test PROPERTIES LABELS unit TIMEOUT 120
  ENVIRONMENT "BRILLIANCE_SERVE_TEST_DEVICES=0:33:1,1:6:0,2:3:0,3:9:0,4:32:0")

# win\serve.ps1 as a launcher: radiance runs on the profile itself (a reload rereads it); -Listen,
# -Port and -ApiKey as radiance's own reader applies them over any profile layout; the cards by PCI
# bus, the integrated GPU hidden by default; -Background -Log with a bare name. The HIP runtime is
# never asked (BRILLIANCE_SERVE_TEST_DEVICES is the device table); radiance runs as --check, and once
# with HIP_VISIBLE_DEVICES=-1 on a model that is not there (loopback port 18375). It starts a
# powershell.exe for every case, which a loaded machine slows most: TIMEOUT 600 (2026-12-14, from 300).
add_test(NAME serve_launcher_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/serve_launcher_test.ps1" -Exe "$<TARGET_FILE:radiance>")
set_tests_properties(serve_launcher_test PROPERTIES LABELS unit TIMEOUT 600
  ENVIRONMENT "BRILLIANCE_SERVE_TEST_DEVICES=0:33:1,1:6:0,2:3:0,3:9:0,4:32:0;HIP_VISIBLE_DEVICES=-1")

# win\tools\serve-bg.ps1 refuses a bin, profile or log path holding '!' or '%' (cmd /v:on would expand
# it) before anything starts, in the words the Desktop maps; a plain folder passes the check. A CPU
# stand-in, never started; no card.
add_test(NAME serve_bg_path_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/serve_bg_path_test.ps1")
set_tests_properties(serve_bg_path_test PROPERTIES LABELS unit TIMEOUT 120
  ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")

# Discussion #21: clearing a variable for radiance (HIP_VISIBLE_DEVICES above all) removes it under
# Windows PowerShell 5.1 and PowerShell 7 alike (settings.ps1, Set-BrlProcessEnv), and the launch
# scripts set this process's environment through it. No card, no radiance.
add_test(NAME process_env_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/process_env_test.ps1")
set_tests_properties(process_env_test PROPERTIES LABELS unit TIMEOUT 60)
find_program(RAD_PWSH_ENV NAMES pwsh HINTS "$ENV{ProgramFiles}/PowerShell/7")
if(RAD_PWSH_ENV)
  add_test(NAME process_env_pwsh_test
           COMMAND "${RAD_PWSH_ENV}" -NoProfile -NonInteractive -ExecutionPolicy Bypass
                   -File "${CMAKE_CURRENT_SOURCE_DIR}/process_env_test.ps1")
  set_tests_properties(process_env_pwsh_test PROPERTIES LABELS unit TIMEOUT 60)
endif()

# win\serve.ps1's card probe with its time limit: a stand-in probe (BRILLIANCE_SERVE_TEST_HIP_PROBE)
# that answers, and one that stalls past BRILLIANCE_SERVE_HIP_TIMEOUT_S, which stops the launch with
# the probe left running; a radiance.cmd stub in radiance's place. The HIP runtime is never loaded.
add_test(NAME serve_hip_probe_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/serve_hip_probe_test.ps1")
set_tests_properties(serve_hip_probe_test PROPERTIES LABELS unit TIMEOUT 120)

# BRT W1: win\serve.ps1, -Setup and the card list (libexec\settings.ps1) take the private runtime
# selector (BRL_BRT_PRIVATE_IMPL, win\brt\brt.h) as radiance does, before any radiance process: unset
# and reference unchanged and handed on as they are; a value radiance refuses stops every command that
# starts one, first, with the reason, the value unprinted; a value changed later in the launcher, a
# profile line or -Env naming it, and a probe radiance refused stop it too. Each case is a PowerShell of
# its own with a radiance.cmd stub as radiance and the probe: no radiance, HIP runtime, card or server.
add_test(NAME serve_selector_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/serve_selector_test.ps1")
set_tests_properties(serve_selector_test PROPERTIES LABELS unit TIMEOUT 600
  ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")

# Issue #22: serve.ps1's card probe and tools\stop-server.ps1, each in a hidden PowerShell with its
# output to files (as the validation kit runs them), start a stand-in radiance that carries the
# internet zone mark (a package unpacked from a downloaded ZIP) without waiting on a hidden security
# warning. .cmd stand-ins; no card, and the HIP runtime is never loaded. Skips (77) without NTFS streams.
# Each script gets 120 s before it counts as stalled (the script says why): TIMEOUT 300.
add_test(NAME zone_mark_launch_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/zone_mark_launch_test.ps1")
set_tests_properties(zone_mark_launch_test PROPERTIES LABELS unit TIMEOUT 300 SKIP_RETURN_CODE 77)

# Every test of the build has a hub address nothing answers and a model cache under the build tree
# (brl_keep_tests_local, win/cmake/BrillianceTests.cmake); this one fails when one has not.
add_test(NAME tests_stay_local_test
         COMMAND ${CMAKE_COMMAND} "-DBUILD=${CMAKE_BINARY_DIR}" "-DCTEST=${CMAKE_CTEST_COMMAND}"
                 -P "${CMAKE_CURRENT_SOURCE_DIR}/tests_stay_local_test.cmake")
set_tests_properties(tests_stay_local_test PROPERTIES LABELS unit TIMEOUT 60)

# radiance's own subcommands for what the scripts compiled into PowerShell before (issue #7):
# --list-cards with no card shown (count 0), its --out/--for-pid file; --send-ctrl-break's command
# line, and a real Ctrl-Break through tools\stop-server.ps1 to a stand-in in a hidden console of its
# own (python.exe; those cases skipped without it). No card, nothing ended by force.
add_test(NAME radiance_subcommands_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/radiance_subcommands_test.ps1" -Exe "$<TARGET_FILE:radiance>")
set_tests_properties(radiance_subcommands_test PROPERTIES LABELS unit TIMEOUT 180)

# Exercise the exported DLL functions, without pulling the tools' fallback
# library into the test or using another installation from PATH.
get_target_property(_leaves brl_engine BRL_RANK_LEAVES)
foreach(_leaf IN LISTS _leaves)
  string(REGEX REPLACE "^brl_" "" _name "${_leaf}")
  set(_test "module_${_name}_test")
  add_executable(${_test} "${_test}.cpp")
  set_target_properties(${_test} PROPERTIES LINK_LIBRARIES "" INTERFACE_LINK_LIBRARIES ""
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" BRL_NATIVE_HEADERS ON)
  target_compile_features(${_test} PRIVATE cxx_std_20)
  target_include_directories(${_test} PRIVATE "${CMAKE_SOURCE_DIR}/core")
  target_link_libraries(${_test} PRIVATE ${_leaf} "${BRL_CLANG_RT_BUILTINS}")
  add_test(NAME ${_test} COMMAND ${_test})
  set_tests_properties(${_test} PROPERTIES LABELS unit TIMEOUT 30
    ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:${_leaf}>")
endforeach()

# Entry ordering and parser exits. No profile, model, server or usable device.
add_test(NAME entry_dispatch_test
         COMMAND ${CMAKE_COMMAND} "-DEXE=$<TARGET_FILE:radiance>"
                 "-DMODULES=${CMAKE_SOURCE_DIR}/win/cmake/rank-modules.txt"
                 -P "${CMAKE_CURRENT_SOURCE_DIR}/entry_dispatch_test.cmake")
set_tests_properties(entry_dispatch_test PROPERTIES LABELS unit TIMEOUT 90
  ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;ROCR_VISIBLE_DEVICES=99;BRILLIANCE_DEVICE=host")

# radiance --list-cards and the runtime host's private selector (BRT W1, core/entry/windows_host.cpp): the real
# radiance.exe, one process a case. The reference (unset or `reference`) answers byte for byte on
# stdout and in --out's file; a value it does not take and `candidate` are refused with exit 2
# before the command line and before any HIP call, nothing printed or written; malformed command
# lines get the usage; --send-ctrl-break and --service-config are untouched by a refused selector.
# HIP hidden; in a HIP build the cases that would ask the HIP runtime are skipped, so no card or
# HIP runtime is ever asked.
add_test(NAME list_cards_selector_cli_test
         COMMAND ${CMAKE_COMMAND}
                 "-DEXE=$<TARGET_FILE:radiance>"
                 "-DWORK=${CMAKE_BINARY_DIR}/tmp/list_cards_selector_cli_test"
                 "-DHIP=$<BOOL:${RAD_HIP_FOUND}>"
                 -P "${CMAKE_CURRENT_SOURCE_DIR}/list_cards_selector_cli_test.cmake")
set_tests_properties(list_cards_selector_cli_test PROPERTIES LABELS unit TIMEOUT 120
  ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;ROCR_VISIBLE_DEVICES=99")

# serve.ps1's answers for removed profiles and deprecated containers (by file name, repository, a
# synthetic .rad header, a block-FP8 config.json, a -Fetch line), and every shipped profile left
# alone. -WhatIf -Cpu throughout: radiance runs only as --check, no card is asked.
add_test(NAME deprecated_models_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/deprecated_models_test.ps1" -Exe "$<TARGET_FILE:radiance>")
set_tests_properties(deprecated_models_test PROPERTIES LABELS unit TIMEOUT 300
  ENVIRONMENT "HIP_VISIBLE_DEVICES=-1")

# Replay recorded engine rank rows without running radiance or the HIP runtime.
add_test(NAME rank_report_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/rank_report_test.ps1")
set_tests_properties(rank_report_test PROPERTIES LABELS unit TIMEOUT 30)
# The published DeepSeek TP2 dry-plan command should explain the YAML form. The one-process profile:
# its last check (tp 2 refused with one host device) is a one-process start; deepseek41-2card is
# process-per-card, whose supervisor starts a rank a card instead.
add_test(NAME plan_only_cli_test
         COMMAND ${CMAKE_COMMAND}
                 "-DEXE=$<TARGET_FILE:radiance>"
                 "-DPROFILE=${CMAKE_SOURCE_DIR}/win/profiles/deepseek41-2card-oneproc.yaml"
                 -P "${CMAKE_CURRENT_SOURCE_DIR}/plan_only_cli_test.cmake")
set_tests_properties(plan_only_cli_test PROPERTIES LABELS unit TIMEOUT 30
  ENVIRONMENT "BRILLIANCE_DEVICE=host;HIP_VISIBLE_DEVICES=-1;RADIANCE_HOST_DEVICES=1")

# radiance --ppc-advise's command line (core/entry/arguments.cpp), on the refusals it makes before the advisor
# reads the machine: no --config (with and without --json), a profile of two models in either
# order, and no folder after the flag. Host backend, HIP hidden, no model, no card.
add_test(NAME ppc_advise_cli_test
         COMMAND ${CMAKE_COMMAND}
                 "-DEXE=$<TARGET_FILE:radiance>"
                 "-DWORK=${CMAKE_BINARY_DIR}/tmp/ppc_advise_cli_test"
                 -P "${CMAKE_CURRENT_SOURCE_DIR}/ppc_advise_cli_test.cmake")
set_tests_properties(ppc_advise_cli_test PROPERTIES LABELS unit TIMEOUT 30
  ENVIRONMENT "BRILLIANCE_DEVICE=host;HIP_VISIBLE_DEVICES=-1;RADIANCE_HOST_DEVICES=1")

# rad-convert --gpus on Windows (tools/rad_convert.cpp, host-only conversion): refused
# with exit 2 and its reason wherever it stands on the command line, with or without a list, and
# beside --cpu; nothing is written. HIP hidden, and no model: the input does not exist. A command
# line with no -o is the control: exit 2 without the --gpus reason.
if(TARGET rad-convert)
  add_test(NAME rad_convert_gpus_cli_test
           COMMAND ${CMAKE_COMMAND}
                   "-DEXE=$<TARGET_FILE:rad-convert>"
                   "-DWORK=${CMAKE_BINARY_DIR}/tmp/rad_convert_gpus_cli_test"
                   -P "${CMAKE_CURRENT_SOURCE_DIR}/rad_convert_gpus_cli_test.cmake")
  set_tests_properties(rad_convert_gpus_cli_test PROPERTIES LABELS unit TIMEOUT 30
    ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;ROCR_VISIBLE_DEVICES=99;RADIANCE_HOME=${CMAKE_BINARY_DIR}/tmp/rad_convert_gpus_cli_test/home")
endif()

# serve.ps1 on a profile of several models (profiles\sandbox.yaml): the entries needing more cards
# than radiance will see are dropped and named, and radiance reads a copy without them. The HIP
# runtime is never asked; radiance runs as --check only.
add_test(NAME serve_sandbox_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/serve_sandbox_test.ps1" -Exe "$<TARGET_FILE:radiance>")
set_tests_properties(serve_sandbox_test PROPERTIES LABELS unit TIMEOUT 300
  ENVIRONMENT "BRILLIANCE_SERVE_TEST_DEVICES=0:33:1,1:6:0,2:3:0,3:9:0,4:32:0;HIP_VISIBLE_DEVICES=-1")

# win\libexec\hfget.ps1 and serve.ps1 -Fetch against a stand-in hub on loopback (hub_stub.py,
# Python's standard library; skipped, 77, without python.exe): the plan before a transfer, a fresh
# destination, a warm cache, a cut transfer resumed by the next run and, try by try, within a run, a
# repo of several containers, and the verified file served with no edit to the profile. Fixture
# bytes only; radiance runs as --check. About 2 minutes alone (118 s, 2026-12), much of it
# hfget's 5 s between tries on the cut transfers and a powershell.exe start for every fetch, which a
# loaded machine stretches: TIMEOUT 900 (2026-12-14, from 300).
add_test(NAME fetch_launch_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/fetch_launch_test.ps1" -Exe "$<TARGET_FILE:radiance>")
set_tests_properties(fetch_launch_test PROPERTIES LABELS unit TIMEOUT 900 SKIP_RETURN_CODE 77)
# A renamed Hugging Face repository is one model under both names (win\libexec\repo-aliases.json): hfget.ps1
# and serve.ps1 against the same stand-in hub with a map of a fake rename -- a copy under the old name only, the
# current name only, both, neither; either name asked; an old copy checked before use and left alone when it does
# not match; no hub; -Fetch -WhatIf and -Check; a profile's model: path found under the other name. Fixture bytes
# only; radiance runs as --check.
add_test(NAME repo_alias_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/repo_alias_test.ps1" -Exe "$<TARGET_FILE:radiance>")
set_tests_properties(repo_alias_test PROPERTIES LABELS unit TIMEOUT 600 SKIP_RETURN_CODE 77)

# win\tools\build-identity.ps1 on fixture headers: the "build identity:" line win\build.ps1 prints
# after a build, by which the release's G1.build gate binds a build log to its candidate. No build.
add_test(NAME build_identity_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/build_identity_test.ps1")
set_tests_properties(build_identity_test PROPERTIES LABELS unit TIMEOUT 60
  ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")

if(TARGET libr3d)
  add_test(NAME rdna3_swift_profile_test
           COMMAND $<TARGET_FILE:radiance> --config "${CMAKE_SOURCE_DIR}/win/rdna3/swift-iq8r-512k-c4096.yaml" --check)
  set_tests_properties(rdna3_swift_profile_test PROPERTIES LABELS unit TIMEOUT 60
    ENVIRONMENT "HIP_VISIBLE_DEVICES=-1")
endif()

add_test(NAME setup_gpu_targets_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/setup_gpu_targets_test.ps1")
set_tests_properties(setup_gpu_targets_test PROPERTIES LABELS unit TIMEOUT 60
  ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")

# Synthetic CRT and SDK trees, under a fresh GUID for each run.
add_test(NAME package_inputs_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/package_inputs_test.ps1"
                 -Scratch "${CMAKE_BINARY_DIR}/tmp/package_inputs_test")
set_tests_properties(package_inputs_test PROPERTIES LABELS unit TIMEOUT 60)

# win\tools\msvc-toolset.ps1, which win\setup.ps1 uses to choose the MSVC toolset, against fake
# VC\Tools\MSVC layouts: the tested 14.51 wins, a newer 14.x stands in only without it (with
# setup's warning), an older one never does; versions compare as versions. No Visual Studio.
add_test(NAME msvc_toolset_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/msvc_toolset_test.ps1"
                 -Lib "${CMAKE_SOURCE_DIR}/win/tools/msvc-toolset.ps1")
set_tests_properties(msvc_toolset_test PROPERTIES LABELS unit TIMEOUT 60
  ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")

# profiles\sandbox.yaml is generated from the other profiles (win\tools\sandbox_profile.py): it
# fails while a profile changed and the sandbox was not regenerated.
if(EXISTS "${CMAKE_SOURCE_DIR}/.toolchain/python/python.exe")
  set(BRL_TEST_PYTHON "${CMAKE_SOURCE_DIR}/.toolchain/python/python.exe")
else()
  find_program(BRL_TEST_PYTHON NAMES python python3)
endif()
if(BRL_TEST_PYTHON)
  add_test(NAME support_report_test
           COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                   -File "${CMAKE_CURRENT_SOURCE_DIR}/support_report_test.ps1" -Python "${BRL_TEST_PYTHON}")
  set_tests_properties(support_report_test PROPERTIES LABELS unit TIMEOUT 180
    ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
  find_program(RAD_PWSH NAMES pwsh HINTS "$ENV{ProgramFiles}/PowerShell/7")
  if(RAD_PWSH)
    add_test(NAME support_report_pwsh_test
             COMMAND "${RAD_PWSH}" -NoProfile -NonInteractive -ExecutionPolicy Bypass
                     -File "${CMAKE_CURRENT_SOURCE_DIR}/support_report_test.ps1" -Python "${BRL_TEST_PYTHON}")
    set_tests_properties(support_report_pwsh_test PROPERTIES LABELS unit TIMEOUT 180
      ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
  endif()
endif()

set(RAD_PYTHON3 "${BRL_TEST_PYTHON}")
if(RAD_PYTHON3)
  add_test(NAME upstream_inventory_test
           COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/upstream_inventory_test.py)
  set_tests_properties(upstream_inventory_test PROPERTIES LABELS unit TIMEOUT 60 SKIP_RETURN_CODE 77)
  # Kept CMake files, scripts and the configure-time overlay review read nothing the public source
  # snapshot leaves out (make-snapshot.py's EXCLUDE), and the shipped ledger names none of it.
  # Private tree only: it skips in the public snapshot, which carries no exclusion list.
  add_test(NAME public_tree_test
           COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/public_tree_test.py)
  set_tests_properties(public_tree_test PROPERTIES LABELS unit TIMEOUT 120 SKIP_RETURN_CODE 77)
  add_test(NAME sandbox_profile_test
           COMMAND ${RAD_PYTHON3} -I ${CMAKE_SOURCE_DIR}/win/tools/sandbox_profile.py check)
  set_tests_properties(sandbox_profile_test PROPERTIES LABELS unit TIMEOUT 60)
  foreach(check IN ITEMS affected_test build_cli_test)
    add_test(NAME ${check}
             COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/${check}.py)
    set_tests_properties(${check} PROPERTIES LABELS unit TIMEOUT 60)
  endforeach()
  add_test(NAME docs_check_known_issues_test
           COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/docs_check_known_issues_test.py ${CMAKE_SOURCE_DIR})
  set_tests_properties(docs_check_known_issues_test PROPERTIES LABELS unit TIMEOUT 60)
  # REFERENCE.md lists every setting the code reads (win/tools/docs_check.py's settings rule): a
  # fixture of a missing, a stale, a misplaced and a moved setting, then the repository itself.
  add_test(NAME docs_check_reference_test
           COMMAND ${RAD_PYTHON3} -I ${CMAKE_CURRENT_SOURCE_DIR}/docs_check_reference_test.py ${CMAKE_SOURCE_DIR})
  set_tests_properties(docs_check_reference_test PROPERTIES LABELS unit TIMEOUT 120)
  # The stop journal's checker (win\tools\stop_log_check.py, core/util/stoplog.h) on synthetic
  # journals: bounded, over a bound, a split rank exit, a stream not drained, cut off mid-teardown;
  # and the retire (a timed-out drain) as expected, on saved journals in win/tools/fixtures/stoplog.
  add_test(NAME stop_log_check_test
           COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_SOURCE_DIR}/win/tools/stop_log_check_test.py)
  set_tests_properties(stop_log_check_test PROPERTIES LABELS unit TIMEOUT 60
                       ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
  # Date versions after 0.4.6 (win\tools\brl_version.py, set-version.py): the ordering (2026.12.13 above
  # 0.4.6 and every 0.3.0-alpha.N), the ship-date rules and same-date refusal, update.ps1's
  # Compare-UpdVersion giving the same order for every pair, and set-version.py on a copy of its files.
  add_test(NAME brl_version_test
           COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_SOURCE_DIR}/win/tools/brl_version_test.py)
  set_tests_properties(brl_version_test PROPERTIES LABELS unit TIMEOUT 120
                       ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")

  # win\tools\ab_bench.py's greedy probe and compare against a fake OpenAI server whose answer to a
  # long prompt changes when it is served from the prefix cache: the probe empties the cache and
  # runs twice, and compare pairs pass with pass (verify_cold, like with like). Loopback only.
  # The A/B bench harness is not in the public source, so the test is registered only beside it.
  if(EXISTS ${CMAKE_SOURCE_DIR}/win/tools/ab_bench.py)
    add_test(NAME ab_bench_test
             COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_SOURCE_DIR}/win/tools/ab_bench_test.py)
    set_tests_properties(ab_bench_test PROPERTIES LABELS unit TIMEOUT 60
                         ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
  endif()

  # win\tools\speedcard.py, the speed card's helper: SSE parsing, the steady-window total, the stop rule
  # (a gain under 10%, a refusal), the plan, the derived profile and the report, and its ladder against
  # a fake streaming server. Loopback only. Kept out of the public source like the A/B bench, so the
  # test is registered only beside it. About 13 s alone and 16 s with the CPU twice oversubscribed (its
  # ladder streams last about a second each, so that late thread starts do not move a level's
  # total): TIMEOUT 120.
  if(EXISTS ${CMAKE_SOURCE_DIR}/win/tools/speedcard.py)
    add_test(NAME speedcard_test
             COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_SOURCE_DIR}/win/tools/speedcard_test.py)
    set_tests_properties(speedcard_test PROPERTIES LABELS unit TIMEOUT 120
                         ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
  endif()

  # win\tools\gate_runner.py, the release gate runner, on fixture candidates (a small ZIP with a
  # MANIFEST, logs, check plug-ins, criteria files): the pass, fail, skip and carryover verdicts, the
  # record tied to the ZIP's SHA-256 and the snapshot commit, the build lease. No GPU, no server.
  add_test(NAME gate_runner_test
           COMMAND ${RAD_PYTHON3} -I ${CMAKE_SOURCE_DIR}/win/tests/gate_runner_test.py
                   --tmp ${CMAKE_BINARY_DIR}/tmp)
  set_tests_properties(gate_runner_test PROPERTIES LABELS unit TIMEOUT 120
    ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
  # win\tools\api_check.py's embeddings_compare against a fake embeddings server whose vectors move
  # with the prompt name: each --dump records --query-prompt and --doc-prompt, a --compare with the
  # same names passes, one with other names is refused before any request, an older dump without
  # them warns. Loopback only, no radiance.
  add_test(NAME api_check_test
           COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/api_check_test.py)
  set_tests_properties(api_check_test PROPERTIES LABELS unit TIMEOUT 120
    ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
  add_test(NAME licence_checks_test
           COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/licence_checks_test.py)
  set_tests_properties(licence_checks_test PROPERTIES LABELS unit TIMEOUT 60
    ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
  # What serve.ps1 -Setup suggests (win\tools\recommended_quants.py --setup, the package's
  # libexec\brilliance\recommended.json): README's tables give a size and a speed to every recommended
  # profile and a suggestion for each card count; and the Scoop manifest generator
  # (win\tools\scoop_manifest.py) on a fixture assets folder.
  add_test(NAME install_tools_test
           COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/install_tools_test.py ${CMAKE_SOURCE_DIR})
  set_tests_properties(install_tools_test PROPERTIES LABELS unit TIMEOUT 60
    ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
  # win\tools\pipe_proxy.py, the 2xTP2 pipeline prototype's front (0.4.2), against two fake stages:
  # every POST reaches both, the client gets stage 1's answer (streamed or whole), health needs both.
  # Loopback only, no radiance.
  add_test(NAME pipe_proxy_test
           COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/pipe_proxy_test.py)
  set_tests_properties(pipe_proxy_test PROPERTIES LABELS unit TIMEOUT 60)
  # Local model management, proof-backed registry, µPi sessions and package boundaries.
  foreach(test upi_chat_test extra_chat_test verified_models_test
               dashboard_package_files_test dashboard_profile_fit_test dashboard_qol_test
               dashboard_profile_settings_test dashboard_benchmarks_test dashboard_model_plugins_test
               dashboard_repo_alias_test dashboard_swa_kv_bf16_test dashboard_ktq_packs_test
               components_test model_catalog_test plugin_families_test profile_cli_test profile_index_test
               update_verify_test update_feed_test serve_processes_test serve_decisions_test
               model_files_test support_test engine_settings_test)
    add_test(NAME ${test} COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/${test}.py)
    set_tests_properties(${test} PROPERTIES LABELS unit TIMEOUT 120
      ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
  endforeach()
  add_test(NAME dashboard_host_memory_test COMMAND ${RAD_PYTHON3} -B dashboard_host_memory_test.py)
  set_tests_properties(dashboard_host_memory_test PROPERTIES LABELS unit TIMEOUT 120
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
  # BRT W2: the Desktop's reader of the versioned machine report (core/ppc/supervise.h): legacy and 1.x
  # reports give the same byte counts, an unsupported major or malformed schema falls back to estimates and
  # the engine's live admission, a malformed optional fact reads as unknown, and the schema copy matches.
  add_test(NAME dashboard_machine_report_test COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/dashboard_machine_report_test.py)
  set_tests_properties(dashboard_machine_report_test PROPERTIES LABELS unit TIMEOUT 120
    ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
  # Desktop density over the checkout's own profiles: a title and family label for every profile, and in
  # the page (browser arm with BRILLIANCE_COMPOSER_TEST_CHROME) family groups, the pipeline command, short
  # buttons, the scan line, glossary marks and navigation to Chat.
  add_test(NAME dashboard_density_test COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/dashboard_density_test.py)
  set_tests_properties(dashboard_density_test PROPERTIES LABELS unit TIMEOUT 120
    ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
  # The Desktop's catalog, launch options, download review (a missing model, or only its Looper adapter,
  # drafter, weight sidecar or chat template), its starts of serve.ps1 and its environment, against temporary
  # packages. Named desktop_dashboard_test: the engine's own server test is dashboard_test (tests\).
  add_test(NAME desktop_dashboard_test COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/dashboard_test.py)
  set_tests_properties(desktop_dashboard_test PROPERTIES LABELS unit TIMEOUT 180
    ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
  # Stand-alone KTQ package port regression: vendored PPC mailbox headers must stay byte-identical to
  # libr4d's, and on HIP gfx12 both KTQ kernels must export rad_ppc_open_gates (static PE check).
  set(_ktq_bundle_args "${CMAKE_SOURCE_DIR}")
  if(RAD_HIP_FOUND AND TARGET libr4d_nemochonk AND TARGET libr4d_museglimmer)
    list(APPEND _ktq_bundle_args --dll "$<TARGET_FILE:libr4d_nemochonk>"
                                 --dll "$<TARGET_FILE:libr4d_museglimmer>")
  endif()
  add_test(NAME ktq_bundle_test COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/ktq_bundle_test.py ${_ktq_bundle_args})
  set_tests_properties(ktq_bundle_test PROPERTIES LABELS unit TIMEOUT 120)
endif()

# serve.ps1 -Update and the launch notice (win\libexec\update.ps1) against fake releases served from
# files (BRILLIANCE_UPDATE_API): a fresh package, its first update into versions\ + current, refusals
# that change nothing, a running server by any path, pruning, -Rollback, an interrupted switch, the
# channel, a Scoop-style layout, and the notice's daily cache, opt-outs and offline silence. No card,
# no network; junctions only unlinked.
add_test(NAME update_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/update_test.ps1" -Part Upgrade)
add_test(NAME update_repair_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/update_test.ps1" -Part Repair)
# Repeated PowerShell launches can exhaust the timeout under parallel suite load.
set_tests_properties(update_test update_repair_test PROPERTIES LABELS unit TIMEOUT 300
  RUN_SERIAL TRUE
  ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
# The independent whole-app Updater.exe and the Desktop's local-install engine selector (stdlib tests).
set(_updater_dir "${CMAKE_BINARY_DIR}/updater-test")
set(_updater_src "${CMAKE_SOURCE_DIR}/win/updater")
add_custom_command(OUTPUT "${_updater_dir}/Updater.exe"
  COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
          -File "${_updater_src}/build.ps1" -OutDir "${_updater_dir}"
          -Toolchain "${CMAKE_SOURCE_DIR}/.toolchain/toolchain.json"
  DEPENDS "${_updater_src}/build.ps1" "${_updater_src}/updater.cpp" "${_updater_src}/updater.manifest"
          "${CMAKE_SOURCE_DIR}/win/launcher-build.ps1"
          "${CMAKE_SOURCE_DIR}/.toolchain/toolchain.json"
  VERBATIM)
add_custom_target(updater_test_binary ALL DEPENDS "${_updater_dir}/Updater.exe")
add_test(NAME updater_test COMMAND ${RAD_PYTHON3} -I -B "${_updater_src}/tests/updater_test.py"
         --exe "${_updater_dir}/Updater.exe")
set_tests_properties(updater_test PROPERTIES LABELS unit TIMEOUT 120
  ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
# Distinguish these from the upstream shell test and PowerShell compatibility suites.
add_test(NAME hfget_management_test COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/hfget_test.py)
add_test(NAME service_management_test COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/serve_service_test.py)
add_test(NAME update_management_test COMMAND ${RAD_PYTHON3} -I -B "${_updater_src}/tests/update_test.py")
set_tests_properties(hfget_management_test service_management_test update_management_test PROPERTIES LABELS unit TIMEOUT 120
  ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
add_test(NAME desktop_engine_test COMMAND ${RAD_PYTHON3} -I -B ${CMAKE_SOURCE_DIR}/win/app/tests/desktop_engine_test.py)
set_tests_properties(desktop_engine_test PROPERTIES LABELS unit TIMEOUT 120
  ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
# user\settings.json and serve.ps1 -Setup (win\libexec\settings.ps1): -NoPrompt, a console's answers,
# -Show, switch > environment > settings.json > default at a start and in -Install -WhatIf, a key file
# never printed, unknown keys, a newer schema, the first-run line in a console only. A radiance.cmd
# stub; no card.
add_test(NAME settings_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/settings_test.ps1")
set_tests_properties(settings_test PROPERTIES LABELS unit TIMEOUT 300
  ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
# The first start of an unpacked copy (win\libexec\settings.ps1): which start is one, the marker only
# after ready, the Windows Security note once after 20 s of silence and never on a later start or in a
# redirected output, the Desktop app's decision file, and the watch in its runspace against this
# console when there is one. No build, no card, no server.
add_test(NAME first_start_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/first_start_test.ps1")
set_tests_properties(first_start_test PROPERTIES LABELS unit TIMEOUT 120
  ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
# Issue #22: tools\validate-rdna4.ps1 and serve.ps1 -Setup read a card's PCI bus in any Windows
# language (DEVPKEY_Device_BusNumber, else the location text: "PCI-Bus 3, ..." in German), and the
# validation report's server-log excerpts keep the "E " lines a long startup report pushes out of
# the tail. No card, no server.
add_test(NAME rdna4_validate_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/rdna4_validate_test.ps1")
set_tests_properties(rdna4_validate_test PROPERTIES LABELS unit TIMEOUT 120)

# bin\rad-export.cmd in an unpacked package runs the rad-convert beside it with bin\ off PATH, and
# tests bundled Python, checkout and LoRA selection with a stub converter. Skip (77) without fixture Python.
add_test(NAME rad_export_cmd_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/rad_export_cmd_test.ps1")
set_tests_properties(rad_export_cmd_test PROPERTIES LABELS unit TIMEOUT 120 SKIP_RETURN_CODE 77)

# win\tools\gate-lib.ps1, the gate windows' runner, with fixture gates under Windows PowerShell 5.1:
# a failed gate stops the window and is named, exit codes read right (a hidden process's from its
# object, a native command's from $LASTEXITCODE even when it writes to stderr). No GPU, no server.
add_test(NAME gate_lib_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/gate_lib_test.ps1"
                 -Lib "${CMAKE_SOURCE_DIR}/win/tools/gate-lib.ps1")
set_tests_properties(gate_lib_test PROPERTIES LABELS unit TIMEOUT 120)

# win\tools\test-log.ps1 -Regex, the scheduler's host-target-test runner, and its evidence reader
# (win\tools\ctest-evidence.ps1) under Windows PowerShell 5.1, against fixture ctest logs (labelled,
# skipped, not run, failed with long output, no test, missing, stale) and a stub ctest.cmd: the named
# outcome and "100% tests passed" reach the output ahead of label timing, ctest's exit code is the
# script's, and the suite form still prints the last 3 lines. No build tree, no real ctest.
add_test(NAME test_log_test
         COMMAND powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/test_log_test.ps1"
                 -Tools "${CMAKE_SOURCE_DIR}/win/tools")
set_tests_properties(test_log_test PROPERTIES LABELS unit TIMEOUT 120
  ENVIRONMENT "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")

# The process's pinned-memory limit (win/device/pin_ledger.h): BRILLIANCE_PIN_LIMIT_GIB lowers it
# and is clamped to the shared-memory budget's figure, never raises it. Pure arithmetic on a budget
# the test hands in; no card, no HIP.
add_executable(pin_limit_test pin_limit_test.cpp)
target_include_directories(pin_limit_test PRIVATE "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/win/device"
                           "${CMAKE_SOURCE_DIR}/core" "${CMAKE_SOURCE_DIR}/win")
target_compile_features(pin_limit_test PRIVATE cxx_std_20)
set_target_properties(pin_limit_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME pin_limit_test COMMAND pin_limit_test)
set_tests_properties(pin_limit_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 60
  ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;RAD_TEST_STRICT=1;RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")

function(brl_budget_test name source)
  add_executable(${name} "${source}")
  target_include_directories(${name} PRIVATE "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/core")
  target_compile_features(${name} PRIVATE cxx_std_20)
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES LABELS unit TIMEOUT 60
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}/tests/fixtures/host_budget"
    ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;RAD_TEST_STRICT=1;RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
endfunction()

brl_budget_test(host_budget_legacy_test host_budget_legacy_test.cpp)
target_compile_definitions(host_budget_legacy_test PRIVATE BRL_HOST_BUDGET_TEST)
target_link_libraries(host_budget_legacy_test PRIVATE rad_json)

brl_budget_test(host_budget_test host_budget_test.cpp)
if(BRL_TEST_PYTHON)
  add_test(NAME host_budget_messages_test COMMAND "${BRL_TEST_PYTHON}" -B
    "${CMAKE_CURRENT_SOURCE_DIR}/host_budget_messages_test.py" $<TARGET_FILE:host_budget_test>)
  set_tests_properties(host_budget_messages_test PROPERTIES LABELS unit TIMEOUT 60)
endif()

brl_budget_test(host_budget_oracle_test host_budget_oracle_test.cpp)
target_compile_definitions(host_budget_oracle_test PRIVATE BRL_HOST_BUDGET_TEST)
if(CMAKE_GENERATOR STREQUAL "Ninja")
  add_test(NAME host_budget_isolation_test COMMAND ${CMAKE_COMMAND}
    "-DNINJA=${CMAKE_MAKE_PROGRAM}" "-DBUILD=${CMAKE_BINARY_DIR}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/host_budget_isolation.cmake")
  set_tests_properties(host_budget_isolation_test PROPERTIES LABELS unit TIMEOUT 60)
endif()

# Two Windows resources given back (runtime review 2026-12-19, finding 12): brl_usleep's per-thread
# waitable timer is closed when its thread exits (the process's handle count over many short-lived
# sleeping threads), and os::amd_lane_widths loads the driver's ADL library from System32, frees
# what it allocated and unloads it. No card, no HIP; ADL is a read-only driver query.
add_executable(thread_timer_test thread_timer_test.cpp)
target_include_directories(thread_timer_test PRIVATE "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/win")
target_compile_features(thread_timer_test PRIVATE cxx_std_20)
set_target_properties(thread_timer_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME thread_timer_test COMMAND thread_timer_test)
set_tests_properties(thread_timer_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 60
  ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;RAD_TEST_STRICT=1;RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")

# A console event during a stop (runtime review 2026-12-18, finding 7a): a child of this program
# registers os::on_terminate, starts its stop (the parent's Ctrl-Break, or os::request_terminate as a
# service stop asks) and "drains" while the parent sends more Ctrl-Breaks to its process group. It
# must survive them and leave with its own exit status. No card, no HIP, no model.
add_executable(console_stop_test console_stop_test.cpp)
target_include_directories(console_stop_test PRIVATE "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/win")
target_compile_features(console_stop_test PRIVATE cxx_std_20)
set_target_properties(console_stop_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME console_stop_test COMMAND console_stop_test)
set_tests_properties(console_stop_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 180
  ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;RAD_TEST_STRICT=1;RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")

# A child inherits its standard handles and nothing else (win/os/child_handles.h, runtime review
# finding 10a; the process-per-card supervisor starts its ranks through it). The test starts itself
# as a child that looks through its own handle table for a file the parent holds inheritable: found
# when started the old way, absent with the list, with given, non-inheritable, own and console
# standard handles. No card, no HIP, no model.
add_executable(child_handles_test child_handles_test.cpp)
target_include_directories(child_handles_test PRIVATE "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/win")
target_compile_features(child_handles_test PRIVATE cxx_std_20)
set_target_properties(child_handles_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME child_handles_test COMMAND child_handles_test)
set_tests_properties(child_handles_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 120
  ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;RAD_TEST_STRICT=1;RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")

# The POSIX layer's posix_spawn, posix_spawnp and waitpid (win/compat/src/compat_spawn.cpp, runtime
# review finding 10b): a dup2 of a closed descriptor is EBADF and not the end of the process, a
# child gets its standard handles and no stray one, two waits on one child share it safely, and
# posix_spawnp starts `file`. The test starts itself as the child. No card, no HIP, no model.
add_executable(compat_spawn_test compat_spawn_test.cpp)
target_include_directories(compat_spawn_test PRIVATE "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/win")
target_compile_features(compat_spawn_test PRIVATE cxx_std_20)
set_target_properties(compat_spawn_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME compat_spawn_test COMMAND compat_spawn_test)
set_tests_properties(compat_spawn_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 120
  ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;RAD_TEST_STRICT=1;RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")

# The POSIX layer's mprotect over a range that is part committed and part reserved
# (win/compat/src/compat_mman.cpp, runtime review finding 12b): each region is committed or
# re-protected as it stands, PROT_NONE over reserved space is not an error, a range that runs off its
# mapping is ENOMEM with nothing changed, and munmap still takes the split mapping whole.
add_executable(compat_mman_test compat_mman_test.cpp)
target_include_directories(compat_mman_test PRIVATE "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/win")
target_compile_features(compat_mman_test PRIVATE cxx_std_20)
set_target_properties(compat_mman_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME compat_mman_test COMMAND compat_mman_test)
set_tests_properties(compat_mman_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 60
  ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;RAD_TEST_STRICT=1;RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")

# A Windows job object's memory limit (win/os/job_limit.h, GitHub issue #1): the verdict and the
# messages on handed-in figures, then os::job_memory_limit() on a real job this test process joins
# (limits of 1 TiB). No card, no HIP.
add_executable(job_limit_test job_limit_test.cpp)
target_include_directories(job_limit_test PRIVATE "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/win")
target_compile_features(job_limit_test PRIVATE cxx_std_20)
set_target_properties(job_limit_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME job_limit_test COMMAND job_limit_test)
set_tests_properties(job_limit_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 60
  ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;RAD_TEST_STRICT=1;RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")

# The runtime host (win/brt/brt.h, BRT W1), with no GPU: its lifecycle against a fake platform, then
# the real process entry, one case per process because the selector and the device gate are
# process-wide. The device is reached only through dev_host_only, so HIP is never asked. Each entry
# sets the private selector itself (empty means unset).
add_executable(brt_host_test brt_host_test.cpp)
target_include_directories(brt_host_test PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(brt_host_test PRIVATE rad_core)
target_compile_features(brt_host_test PRIVATE cxx_std_20)
set_target_properties(brt_host_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
set(_brt_env "HIP_VISIBLE_DEVICES=-1;RAD_TEST_STRICT=1;RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
foreach(_brt_case
    "fake|fake_|"
    "process_order|process_bootstrap_precedes_first_device_access|"
    "process_late|process_device_first_refuses_late_bootstrap|"
    "process_duplicate|process_second_host_in_one_process_is_refused|"
    "process_candidate|process_bootstrap_refuses_selector|candidate"
    "process_unknown|process_bootstrap_refuses_selector|bogus"
    "process_gate|process_gate_refuses_candidate_without_bootstrap|candidate")
  string(REPLACE "|" ";" _brt_case "${_brt_case}")
  list(GET _brt_case 0 _brt_name)
  list(GET _brt_case 1 _brt_filter)
  list(LENGTH _brt_case _brt_len)
  set(_brt_sel "")
  if(_brt_len GREATER 2)
    list(GET _brt_case 2 _brt_sel)
  endif()
  add_test(NAME brt_host_${_brt_name}_test COMMAND brt_host_test ${_brt_filter})
  set_tests_properties(brt_host_${_brt_name}_test PROPERTIES
    LABELS unit
    SKIP_RETURN_CODE 77
    TIMEOUT 60
    ENVIRONMENT "${_brt_env};BRL_BRT_PRIVATE_IMPL=${_brt_sel}")
endforeach()
# The gate ends the process itself (exit 2): the entry passes on the gate's reason and fails on the
# line the case prints if the process survived the device access.
set_tests_properties(brt_host_process_gate_test PROPERTIES
  PASS_REGULAR_EXPRESSION "E brt: BRL_BRT_PRIVATE_IMPL is retired"
  FAIL_REGULAR_EXPRESSION "BRT GATE DID NOT STOP")

# The runtime host's session ledger (win/brt/ledger.h, BRT W2), with no GPU and no machine reading:
# every capacity is built by hand, and the host runs on a fake platform, so all cases share one
# process.
add_executable(brt_ledger_test brt_ledger_test.cpp)
target_include_directories(brt_ledger_test PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(brt_ledger_test PRIVATE rad_core)
target_compile_features(brt_ledger_test PRIVATE cxx_std_20)
set_target_properties(brt_ledger_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME brt_ledger_test COMMAND brt_ledger_test)
set_tests_properties(brt_ledger_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 60
  ENVIRONMENT "${_brt_env};BRL_BRT_PRIVATE_IMPL=")

# The runtime host's dry plan (win/brt/plan.h, BRT W2) against today's host admission
# (place/host_admit.h) on the same hand-built snapshots: dense and MoE spill, insufficient capacity,
# a stale plan rechecked, and a dry run that reserves nothing. No GPU and no machine reading.
set(_brt_rank_tests brt_tower_pin_test.cpp rank_cpu_test.cpp io_event_test.cpp brt_rank_probe_test.cpp brt_rank_transport_test.cpp brt_rank_session_test.cpp brt_rank_tiers_test.cpp brt_rank_tower_test.cpp brt_rank_backing_test.cpp brt_rank_mover_file_test.cpp brt_rank_ngram_test.cpp brt_rank_page_test.cpp brt_ppc_launch_test.cpp brt_ppc_identity_test.cpp brt_ppc_rank_test.cpp brt_ppc_mailbox_evidence_test.cpp)
list(APPEND _brt_rank_tests brt_ppc_order_test.cpp brt_ppc_inputs_test.cpp brt_ppc_agreement_test.cpp
            brt_ppc_consume_test.cpp brt_copy_list_test.cpp brt_vm_pending_test.cpp)
# The private qualification job supplies the fixture root explicitly. Public
# builds have no dependency on machine-specific profiles. Require the complete
# set when selected, even if an earlier build staged copies of these files.
set(BRL_PPC_TEST_PROFILES "" CACHE PATH "Optional root of PPC profile test inputs")
if(NOT "${BRL_PPC_TEST_PROFILES}" STREQUAL "")
  list(APPEND _brt_rank_tests brt_ppc_profiles_test.cpp)
  configure_file("w5/deepseek41-1214-2card.yaml" "ppc-fixtures/deepseek41-1214-2card.yaml" COPYONLY)
  foreach(_fixture IN ITEMS red/ernie55-4card-iq3rs-ppc-dspark-b32.yaml
                            red/glm53-flash-4card-ppc-decode-mtp-b32.yaml
                            ernie55-expert-profile.json glm53-expert-profile.json)
    get_filename_component(_name "${_fixture}" NAME)
    configure_file("${BRL_PPC_TEST_PROFILES}/${_fixture}" "ppc-fixtures/${_name}" COPYONLY)
  endforeach()
endif()
set_source_files_properties(${_brt_rank_tests} PROPERTIES COMPILE_DEFINITIONS RAD_TEST_NO_MAIN)
add_executable(brt_plan_test brt_plan_test.cpp ${_brt_rank_tests})
target_include_directories(brt_plan_test PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(brt_plan_test PRIVATE rad_core bcrypt psapi)
target_compile_features(brt_plan_test PRIVATE cxx_std_20)
set_target_properties(brt_plan_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
# __FILE__ is remapped for reproducible builds. Stage the actual device constants
# in the CTest working directory and regenerate when the source changes.
configure_file("${CMAKE_SOURCE_DIR}/libr4d/r4d_ar_seq.h" r4d_ar_seq.h COPYONLY)
add_test(NAME brt_plan_test COMMAND brt_plan_test)
set_tests_properties(brt_plan_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 60
  ENVIRONMENT "${_brt_env};BRL_BRT_PRIVATE_IMPL=")

# The machine portion of a live capture (win/brt/live_machine.h, BRT W2): kept pin inputs, fresh
# memory, commit and job-object readings, the ticket, unknown against zero and unbounded, against a
# fake operating system, then one read-only reading of this process. Built from the two sources and
# brl_os only, not rad_core: no dispatch, no device gate and no HIP.
add_executable(brt_live_machine_test brt_live_machine_test.cpp
               "${CMAKE_SOURCE_DIR}/win/brt/live_machine.cpp"
               "${CMAKE_SOURCE_DIR}/win/brt/live_machine_win32.cpp")
target_include_directories(brt_live_machine_test PRIVATE "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/win")
target_compile_features(brt_live_machine_test PRIVATE cxx_std_20)
set_target_properties(brt_live_machine_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME brt_live_machine_test COMMAND brt_live_machine_test)
set_tests_properties(brt_live_machine_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 60
  ENVIRONMENT "${_brt_env};BRL_BRT_PRIVATE_IMPL=")

# Exercise bus matching and device restoration with a fake probe only.
add_executable(brt_live_cards_test brt_live_cards_test.cpp)
target_include_directories(brt_live_cards_test PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(brt_live_cards_test PRIVATE rad_core)
target_compile_features(brt_live_cards_test PRIVATE cxx_std_20)
set_target_properties(brt_live_cards_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME brt_live_cards_test COMMAND brt_live_cards_test)
set_tests_properties(brt_live_cards_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 60
  ENVIRONMENT "${_brt_env};BRL_BRT_PRIVATE_IMPL=")

# Exercise all four live readers together with fake inputs. No device is selected.
add_executable(brt_live_source_test brt_live_source_test.cpp)
target_include_directories(brt_live_source_test PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(brt_live_source_test PRIVATE rad_core)
target_compile_features(brt_live_source_test PRIVATE cxx_std_20)
set_target_properties(brt_live_source_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME brt_live_source_test COMMAND brt_live_source_test)
set_tests_properties(brt_live_source_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 60
  ENVIRONMENT "${_brt_env};BRL_BRT_PRIVATE_IMPL=")

# Check job and process pin readings. Isolate the first device call in its own process.
add_executable(brt_live_job_room_test brt_live_job_room_test.cpp)
target_include_directories(brt_live_job_room_test PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(brt_live_job_room_test PRIVATE rad_core)
target_compile_features(brt_live_job_room_test PRIVATE cxx_std_20)
set_target_properties(brt_live_job_room_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME brt_live_job_room_test COMMAND brt_live_job_room_test)
set_tests_properties(brt_live_job_room_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 60
  ENVIRONMENT "${_brt_env};BRL_BRT_PRIVATE_IMPL=")

add_executable(brt_live_pins_test brt_live_pins_test.cpp)
target_include_directories(brt_live_pins_test PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(brt_live_pins_test PRIVATE rad_core)
target_compile_features(brt_live_pins_test PRIVATE cxx_std_20)
set_target_properties(brt_live_pins_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME brt_live_pins_test COMMAND brt_live_pins_test -process_)
add_test(NAME brt_live_pins_process_test COMMAND brt_live_pins_test process_)
set_tests_properties(brt_live_pins_test brt_live_pins_process_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 60
  ENVIRONMENT "${_brt_env};BRL_BRT_PRIVATE_IMPL=")

# Private class F observer. Explicit build only, outside bin/ and CTest.
if(WIN32 AND RAD_HIP_FOUND)
  if(BRL_BRT_THREADED)
    # One private entry, outside bin/ and the install, ALL and CTest sets.
    add_executable(brt_threaded EXCLUDE_FROM_ALL "${CMAKE_SOURCE_DIR}/win/brt/threaded_main.cpp")
    target_compile_definitions(brt_threaded PRIVATE BRL_BRT_THREADED=1)
    # Pin a reviewed, separately built launch authority. Do not learn
    # the digest from a runtime path or rebuild against a changed file.
    if(BRL_BRT_W5_BROKER_SHA256)
      string(LENGTH "${BRL_BRT_W5_BROKER_SHA256}" _w5_length)
      if(NOT _w5_length EQUAL 64 OR NOT BRL_BRT_W5_BROKER_SHA256 MATCHES "^[0-9a-f]+$")
        message(FATAL_ERROR "Expected a lowercase SHA-256 digest for the private W5 broker")
      endif()
      foreach(_target IN ITEMS brt_threaded rad_core brl_brt brt_plan_test)
        target_compile_definitions(${_target} PRIVATE BRL_BRT_W5_BROKER_SHA256="${BRL_BRT_W5_BROKER_SHA256}")
      endforeach()
    endif()
    target_link_libraries(brt_threaded PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>" bcrypt psapi)
    set_target_properties(brt_threaded PROPERTIES ENABLE_EXPORTS ON
                          RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  endif()
  add_executable(brt_card_observe EXCLUDE_FROM_ALL brt_card_observe.cpp)
  target_link_libraries(brt_card_observe PRIVATE rad_core)
  target_compile_features(brt_card_observe PRIVATE cxx_std_20)
  set_target_properties(brt_card_observe PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

  # Private one-model attempt. Like radiance, host the plugins' declare ABI.
  add_executable(brt_card_attempt EXCLUDE_FROM_ALL brt_card_attempt.cpp)
  target_link_libraries(brt_card_attempt PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>")
  target_compile_features(brt_card_attempt PRIVATE cxx_std_20)
  set_target_properties(brt_card_attempt PROPERTIES ENABLE_EXPORTS ON
                        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

  # Real console parser, private W3 TP1 serve path. No install or CTest entry.
  include("${CMAKE_SOURCE_DIR}/core/entry/sources.cmake")
  add_executable(brt_card_cli EXCLUDE_FROM_ALL ${RAD_ENTRY_SOURCES} brt_card_attempt.cpp)
  target_compile_definitions(brt_card_cli PRIVATE BRL_BRT_CARD_CLI=1)
  target_link_libraries(brt_card_cli PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>")
  target_compile_features(brt_card_cli PRIVATE cxx_std_20)
  set_target_properties(brt_card_cli PROPERTIES ENABLE_EXPORTS ON
                        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
endif()

if(TARGET brt_ppc_host)
  add_executable(brt_ppc_fixture EXCLUDE_FROM_ALL "brt_ppc_fixture.cpp")
  target_compile_features(brt_ppc_fixture PRIVATE cxx_std_20)
  get_target_property(_host_dir brt_ppc_host RUNTIME_OUTPUT_DIRECTORY)
  set_target_properties(brt_ppc_fixture PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${_host_dir}")
  add_custom_target(brt_ppc_host_regression
    COMMAND python -B "${CMAKE_CURRENT_SOURCE_DIR}/brt_ppc_host_test.py"
            "$<TARGET_FILE:brt_ppc_host>" "$<TARGET_FILE:brt_ppc_fixture>"
    DEPENDS brt_ppc_host brt_ppc_fixture
    VERBATIM)
endif()

# How every Windows executable meets the runtime host's private selector (BRT W1): the table
# win/brt/entry-classes.tsv against the build's executables, which the inventory reads -- their
# import tables, and whether they carry the gate -- and never starts, in the host and the HIP build
# alike. They are listed once every target exists, by a call deferred to the end of the top-level
# directory. An executable that imports the HIP runtime or carries the gate without a row fails it.
function(brl_brt_entry_manifest)
  _brl_collect_targets("${CMAKE_SOURCE_DIR}" _all)
  set(_lines "")
  foreach(_t IN LISTS _all)
    get_target_property(_type ${_t} TYPE)
    if(_type STREQUAL "EXECUTABLE")
      string(APPEND _lines "${_t}\t$<TARGET_FILE:${_t}>\n")
    endif()
  endforeach()
  file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/brt-entry-executables.tsv" CONTENT "${_lines}")
endfunction()
cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL brl_brt_entry_manifest)
add_test(NAME brt_entry_inventory_test
         COMMAND ${CMAKE_COMMAND}
                 "-DTABLE=${CMAKE_SOURCE_DIR}/win/brt/entry-classes.tsv"
                 "-DSRC=${CMAKE_SOURCE_DIR}"
                 "-DMANIFEST=${CMAKE_BINARY_DIR}/brt-entry-executables.tsv"
                 "-DHIP=$<BOOL:${RAD_HIP_FOUND}>"
                 -P "${CMAKE_CURRENT_SOURCE_DIR}/brt_entry_inventory_test.cmake")
set_tests_properties(brt_entry_inventory_test PROPERTIES LABELS unit TIMEOUT 600)

# The same classes on the real executables of a host build (brt_entry_cli_test.cmake): radiance's
# entries and rad-convert refuse a selection at entry, rad-info --plugins, rad-kbench and rad-sidecar
# with a recipe at the gate, and the host-only helpers answer the same whatever it says. HIP hidden,
# no card; not registered in a HIP build, where the reference's runs would start the HIP runtime.
if(NOT RAD_HIP_FOUND)
  set(_brt_cli_args "")
  foreach(_pair "RADIANCE=radiance" "RAD_CONVERT=rad-convert" "RAD_INFO=rad-info"
                "RAD_KBENCH=rad-kbench" "RAD_SIDECAR=rad-sidecar" "RAD_YAML=rad-yaml"
                "RAD_TOKCHECK=rad-tokcheck" "RAD_SCHEMAS=rad-schemas"
                "RAD_WARM_BENCH=rad-warm-bench" "RAD_GBNF_CHECK=rad-gbnf-check")
    string(REPLACE "=" ";" _pair "${_pair}")
    list(GET _pair 0 _var)
    list(GET _pair 1 _tool)
    if(TARGET ${_tool})
      list(APPEND _brt_cli_args "-D${_var}=$<TARGET_FILE:${_tool}>")
    endif()
  endforeach()
  set(_brt_cli_work "${CMAKE_BINARY_DIR}/tmp/brt_entry_cli_test")
  add_test(NAME brt_entry_cli_test
           COMMAND ${CMAKE_COMMAND} ${_brt_cli_args}
                   "-DPLUGINS=${RAD_PLUGIN_OUT}"
                   "-DWORK=${_brt_cli_work}"
                   "-DHIP=$<BOOL:${RAD_HIP_FOUND}>"
                   -P "${CMAKE_CURRENT_SOURCE_DIR}/brt_entry_cli_test.cmake")
  set_tests_properties(brt_entry_cli_test PROPERTIES LABELS unit TIMEOUT 600
    ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;ROCR_VISIBLE_DEVICES=99;RAD_TEST_STRICT=1;OMP_WAIT_POLICY=passive;RADIANCE_HOME=${_brt_cli_work}/home")
endif()

add_executable(transport_binding_test transport_binding_test.cpp)
target_include_directories(transport_binding_test PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(transport_binding_test PRIVATE rad_core)
target_compile_features(transport_binding_test PRIVATE cxx_std_20)
set_target_properties(transport_binding_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
function(brl_transport_fixture name id output)
  set(target "transport_fixture_${name}")
  add_library(${target} MODULE transport_fixture.cpp)
  target_link_libraries(${target} PRIVATE rad_abi)
  target_compile_definitions(${target} PRIVATE FIXTURE_NAME="${name}" FIXTURE_ID=${id})
  set_target_properties(${target} PROPERTIES PREFIX "" OUTPUT_NAME "${output}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/transport/${name}")
  target_compile_definitions(transport_binding_test PRIVATE ${name}_DLL="$<TARGET_FILE:${target}>")
  add_dependencies(transport_binding_test ${target})
endfunction()
brl_transport_fixture(BROKEN 0 libr4d)
brl_transport_fixture(FULL 1 libr4d)
brl_transport_fixture(PARTIAL 2 libr4d)
brl_transport_fixture(PRIVATE 3 libr4d_private)
brl_transport_fixture(REFERENCE 4 libref)
add_test(NAME transport_binding_test COMMAND transport_binding_test)
set_tests_properties(transport_binding_test PROPERTIES LABELS unit TIMEOUT 60
  ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;RAD_TEST_STRICT=1;RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")

# Exercise partial encoder copies and exception unwinding with simulated streams.
add_executable(encoder_drain_test encoder_drain_test.cpp)
target_compile_features(encoder_drain_test PRIVATE cxx_std_20)
set_target_properties(encoder_drain_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME encoder_drain_test COMMAND encoder_drain_test)
set_tests_properties(encoder_drain_test PROPERTIES LABELS unit TIMEOUT 30)

# Checked mailbox diagnostic layout and rate arithmetic, without a device.
add_executable(ar_diagnostics_test ar_diagnostics_test.cpp)
target_compile_features(ar_diagnostics_test PRIVATE cxx_std_20)
set_target_properties(ar_diagnostics_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME ar_diagnostics_test COMMAND ar_diagnostics_test)
set_tests_properties(ar_diagnostics_test PROPERTIES LABELS unit TIMEOUT 30)

# Host pass arrival windows and cross-rank log matching.
add_executable(rank_timing_test rank_timing_test.cpp)
target_compile_features(rank_timing_test PRIVATE cxx_std_20)
set_target_properties(rank_timing_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME rank_timing_test COMMAND rank_timing_test)
set_tests_properties(rank_timing_test PROPERTIES LABELS unit TIMEOUT 30)
if(BRL_TEST_PYTHON)
  add_test(NAME rank_timing_log_test COMMAND "${BRL_TEST_PYTHON}" -B
    "${CMAKE_CURRENT_SOURCE_DIR}/rank_timing_test.py")
  set_tests_properties(rank_timing_log_test PROPERTIES LABELS unit TIMEOUT 30)
endif()

# Cross-process Windows admission. Self-spawned helpers use a private test name.
add_executable(load_reservation_test load_reservation_test.cpp)
target_compile_features(load_reservation_test PRIVATE cxx_std_20)
set_target_properties(load_reservation_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME load_reservation_test COMMAND load_reservation_test)
set_tests_properties(load_reservation_test PROPERTIES LABELS unit TIMEOUT 30)

# The native HIP backend's stall watch (win/device/stall_watch.h): a long step whose progress
# beacons move is never a stall, a real one is still reported once, 5 s after they stop. Driven with
# the test's own clock; no card, no HIP.
add_executable(stall_watch_test stall_watch_test.cpp)
target_include_directories(stall_watch_test PRIVATE "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/win/device")
target_compile_features(stall_watch_test PRIVATE cxx_std_20)
set_target_properties(stall_watch_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME stall_watch_test COMMAND stall_watch_test)
set_tests_properties(stall_watch_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 60
  ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;RAD_TEST_STRICT=1;RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")

# The same watch on a card, through the native HIP backend: a batch that keeps the card busy about
# 8 s behind one wait is not a stall, a stream held still by a host function (the card idle) is.
# About 20 s on one card; label gpu, one at a time, as the device tests on a card are.
if(RAD_HIP_FOUND)
  add_executable(stall_watch_card_test stall_watch_card_test.cpp)
  target_include_directories(stall_watch_card_test PRIVATE "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/core")
  target_link_libraries(stall_watch_card_test PRIVATE rad_core)
  target_compile_features(stall_watch_card_test PRIVATE cxx_std_20)
  set_target_properties(stall_watch_card_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME stall_watch_card_test COMMAND stall_watch_card_test)
  set_tests_properties(stall_watch_card_test PROPERTIES
    LABELS gpu
    RUN_SERIAL TRUE
    SKIP_RETURN_CODE 77
    TIMEOUT 120
    ENVIRONMENT "RAD_TEST_STRICT=1;RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
endif()

# Copies to and from a registered view (rad_dev_map_file, rad_dev_map_shared) through the copy
# kernels, on a card (runtime review 2026-12-19, finding 1): the kernels are given the card's
# address of the view, never its host address. OPT-IN: it skips unless BRL_VIEW_COPY_CARD_TEST=1
# and BRILLIANCE_COPY_KERNELS=on are set, and is run by hand as a class F job on one card, on a
# build that has the fix. A few seconds; label gpu.
if(RAD_HIP_FOUND)
  add_executable(view_copy_card_test view_copy_card_test.cpp)
  target_include_directories(view_copy_card_test PRIVATE "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/core")
  target_link_libraries(view_copy_card_test PRIVATE rad_core)
  target_compile_features(view_copy_card_test PRIVATE cxx_std_20)
  set_target_properties(view_copy_card_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME view_copy_card_test COMMAND view_copy_card_test)
  set_tests_properties(view_copy_card_test PROPERTIES
    LABELS gpu
    RUN_SERIAL TRUE
    SKIP_RETURN_CODE 77
    TIMEOUT 120
    ENVIRONMENT "RAD_TEST_STRICT=1;RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
endif()

# Bounded isolated four-rank HIP prototype for DS41TRACE pair sharing (runbook row pair-probe):
# one or two global ranks per worker process, HIP_VISIBLE_DEVICES set by the external harness.
# Built on demand only (EXCLUDE_FROM_ALL), no test or install entry.
if(RAD_HIP_FOUND)
  add_executable(pair_probe EXCLUDE_FROM_ALL
                 pair_probe.cpp pair_probe_kernel.hip)
  set_source_files_properties(pair_probe_kernel.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(pair_probe PRIVATE "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/core" "${RAD_HIP_INCLUDE}")
  target_link_libraries(pair_probe PRIVATE rad_core)
  target_compile_features(pair_probe PRIVATE cxx_std_20)
  set_target_properties(pair_probe PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
endif()

# How r4d_selftest finds libref beside the plugin under test when the plugin's path is written with
# '\' (win/compat/include/brl_path.h): the build tree's libref.dll, loaded through the POSIX layer's
# dlopen. No card, no HIP.
add_executable(selftest_ref_path_test selftest_ref_path_test.cpp)
target_include_directories(selftest_ref_path_test PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(selftest_ref_path_test PRIVATE radiance::abi)
target_compile_features(selftest_ref_path_test PRIVATE cxx_std_20)
target_compile_definitions(selftest_ref_path_test PRIVATE BRL_TEST_KERNELS="${RAD_PLUGIN_OUT}/kernels")
add_dependencies(selftest_ref_path_test libref)
set_target_properties(selftest_ref_path_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME selftest_ref_path_test COMMAND selftest_ref_path_test)
set_tests_properties(selftest_ref_path_test PROPERTIES
  LABELS unit
  SKIP_RETURN_CODE 77
  TIMEOUT 60
  ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;RAD_TEST_STRICT=1;RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
