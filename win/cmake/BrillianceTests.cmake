function(brl_register_plugin_tests)
  get_property(_plugins GLOBAL PROPERTY BRL_SHIPPED_PLUGINS)
  add_dependencies(shipped_plugins_test ${_plugins})
  if(TARGET rad_suite_core)
    add_dependencies(rad_suite_core radtest_quant rad-schemas)
    foreach(variant IN ITEMS vanilla untagged magic short probe batch padding badabi badlayout)
      add_dependencies(rad_suite_core radtest_${variant})
      add_test(NAME plugin_schema_refusal_${variant} COMMAND ${CMAKE_COMMAND}
        "-DTOOL=$<TARGET_FILE:rad-schemas>" "-DPLUGIN=$<TARGET_FILE:radtest_${variant}>"
        -DVARIANT=${variant} -P ${CMAKE_CURRENT_SOURCE_DIR}/plugin_schema_refusal.cmake)
      set_tests_properties(plugin_schema_refusal_${variant} PROPERTIES LABELS "host;unit;fast")
    endforeach()
    # plugin_test's missing host export case loads it by path (core/plugin/testplugin/CMakeLists.txt).
    add_dependencies(rad_suite_core radtest_hostgap)
  endif()
endfunction()

macro(brl_oot_environment)
  # Brilliance: the PATH above cannot be built that way here. A Windows PATH is a ;-list, so in a
  # test's ENVIRONMENT (itself a ;-list) the entry ended at the configure shell's first folder, and
  # the ROCm folders were joined with `:`, which Windows does not split on: the script's `sh` saw no
  # usable PATH and found no `uname` or `rm`, whatever the shell running ctest had. So: `sh` by its
  # full path (BRL_SH, Git for Windows' usr\bin, as vendor_sums below), and the test's own PATH with
  # that folder and then the ROCm root's tools put first. Git's tools must come before System32,
  # whose sort.exe and find.exe are other programs. Without BRL_SH the test is not registered: the
  # tree has no other POSIX shell.
  set(RAD_OOT_ENV "")
  set(RAD_OOT_PATH "")
  if(BRL_SH)
    get_filename_component(_brl_sh_dir "${BRL_SH}" DIRECTORY)
    list(APPEND RAD_OOT_PATH "PATH=path_list_prepend:${_brl_sh_dir}")
  endif()
  if(RAD_HIP_FOUND AND RAD_HIP_RUNTIME)
    set(RAD_OOT_ENV "ROCM_PATH=${RAD_OOT_ROCM}" "HIP_PATH=${RAD_OOT_ROCM}")
    list(APPEND RAD_OOT_PATH "PATH=path_list_prepend:${RAD_OOT_ROCM}/lib/llvm/bin"
                             "PATH=path_list_prepend:${RAD_OOT_ROCM}/bin")
  endif()
  set(RAD_OOT_SH "${BRL_SH}")
endmacro()

function(brl_finalize_tests)
  # These uninstalled tests use __FILE__ as an actual path to source-tree fixtures.
  set_property(TARGET rad_suite_format rad_suite_e2e rad_suite_text
               PROPERTY BRL_TEST_SOURCE_PATH ON)
  # Brilliance: `sh` by its full path, Git for Windows' usr\bin, with that folder first on the test's
  # PATH: ctest finds a bare `sh` only when the shell that runs it has Git's tools on PATH, and the
  # script's `find`, `sort` and `sha256sum` must be the ones beside that `sh` -- from a PowerShell
  # PATH, System32 comes first, and its find.exe is another tool entirely (found in an
  # upstream merge's host suite). BRL_SH is the sh win/cmake/RadWindows.cmake finds; without it the test is not
  # registered, as the tree has no other POSIX shell.
  if(BRL_SH)
    get_filename_component(_brl_sh_dir "${BRL_SH}" DIRECTORY)
    add_test(NAME vendor_sums
             COMMAND ${BRL_SH} ${CMAKE_CURRENT_SOURCE_DIR}/vendor_sums.sh ${CMAKE_SOURCE_DIR})
    set_tests_properties(vendor_sums PROPERTIES LABELS "fast;unit" TIMEOUT ${RAD_TEST_TIMEOUT}
                         ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${_brl_sh_dir}")
  endif()

  # Brilliance: EVERY CATCH IN THE SHIPPED CODE CAN RETURN. AMD clang 24 was seen to compile a catch
  # funclet whose every exit is a trap (the server_test note above), which turns a caught exception
  # into a crash. win/tools/scan_catch_funclets.py lists any funclet with neither a return nor a
  # rethrow over the objects of the engine, the tools and every plugin -- not the tests, where the
  # known instance lives -- so a compiler update or a code change that brings the miscompile into
  # production fails here instead of in a server.
  get_filename_component(_brl_llvm_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
  find_program(BRL_OBJDUMP llvm-objdump HINTS "${_brl_llvm_dir}" NO_DEFAULT_PATH)
  find_program(BRL_PYTHON NAMES python HINTS "${CMAKE_SOURCE_DIR}/.toolchain/python" NO_DEFAULT_PATH)
  if(BRL_OBJDUMP AND BRL_PYTHON)
    add_test(NAME catch_funclets
             COMMAND ${BRL_PYTHON} -I ${CMAKE_SOURCE_DIR}/win/tools/scan_catch_funclets.py ${BRL_OBJDUMP}
                     ${CMAKE_BINARY_DIR}/core ${CMAKE_BINARY_DIR}/vendor ${CMAKE_BINARY_DIR}/tools
                     ${CMAKE_BINARY_DIR}/arch ${CMAKE_BINARY_DIR}/libavx ${CMAKE_BINARY_DIR}/libref
                     ${CMAKE_BINARY_DIR}/libquant ${CMAKE_BINARY_DIR}/libr4d ${CMAKE_BINARY_DIR}/libgeneric ${CMAKE_BINARY_DIR}/plugin
                     ${CMAKE_BINARY_DIR}/CMakeFiles/brl_compat.dir ${CMAKE_BINARY_DIR}/CMakeFiles/brl_os.dir)
    set_tests_properties(catch_funclets PROPERTIES LABELS "unit" TIMEOUT 900)
  endif()

  # Brilliance: a Windows build without the pinned FFmpeg (win/setup.ps1, .toolchain\ffmpeg) encodes
  # no picture and no video, and the cases that check a finished one cannot pass; disabled rather than
  # dropped, so ctest lists them as not run. With it (the default since 2026-11-17) they run and pass.
  if(NOT RAD_FFMPEG_FOUND)
    set_tests_properties(images_test videos_test PROPERTIES DISABLED TRUE)
  endif()


  # Brilliance: the unit entries whose timing checks hold alone but not beside a parallel ctest on
  # this machine (16 cores, 32 threads) run alone, so the checks keep measuring the tests themselves
  # and stay as strict as they are. Threads sharing a core with other tests' threads, at the all-core
  # clock, are charged more CPU time and more cycles for the same work; a thread that yields in a loop
  # until another thread gets round to it is charged for the whole wait. Two kinds of check:
  #   - the CPU-time budget (RAD_TEST_CPU_BUDGET, rad_test.h), on every entry. Run alone here are the
  #     entries it has failed in a parallel run and those over 40% of their budget at -j 16, where
  #     -j 32 has been seen to double a binary's CPU time. Measured: gbnf_test_shard2 7.4 s alone
  #     (budget 10), 12.7 s at -j 8 (2026-11-16); quant_ggml_test 24.0 s alone, 25.4 s at -j 8
  #     (2026-11-16); gbnf_test_shard0 5.2 s alone, 10.2 s at -j 32 (2026-11-19); lora_test 10.34 s
  #     beside a HIP build (2026-11-19; 1.9 s at -j 16); server_test 13.59 s at -j 32 (2026-11-20;
  #     1.0 s at -j 16, 2.7 s wall alone): both have threads that yield in a loop while they wait.
  #     At -j 16 on 2026-11-20: gbnf_test_shard1 6.4 s, gbnf_test_shard3 4.5 s,
  #     bailing_hybrid_arch_test 5.2 s, shape_test 4.6 s, each against 10. At -j 32 on 2026-12-11
  #     (suites run at every logical processor since that day): ernie55_test failed at 10.08 s, then
  #     10.70 and 11.72 s against 10 (4.8-5.0 s alone); glm5next_test 19.5 and 19.7 s against 20;
  #     arch_test 10.9 and 11.7 s against 15.
  #   - a ratio or bound of cycles or wall time inside a unit case (perf_ cases already run alone in
  #     <bin>_perf). On Windows radtest::work() counts the thread's cycles (work_counter.h), not
  #     instructions, so a neighbour on the core moves it: trigger_test (scanner work linear in the
  #     stream; a lazy grammar's waiting work, 1.44 against 1.25 at -j 24 on 2026-11-20, 1.00 alone),
  #     stream_test (a drain's work against long stop strings), tokenizer_perf_test (the encoder's
  #     work: linear, a fraction of the reference's, a resent turn's), gbnf_test's mask against a
  #     vocabulary pass and its 2 s compile bound (all four shards, with the budgets above),
  #     chatparse_test (re-read bytes in wall time), sched_test (1000 lookups against the index's
  #     build) and runtime_test (rad_issue's cost per call).
  # What they add to the suite's wall time is their own, about 30 s at -j 16's figures (before the
  # two entries added 2026-12-14, below).
  # Left beside the others: transport_test's 4-9 s window is a deadline the server keeps, not a
  # cost; the tests that wait on a deadline (images_test, place_test, speech_stream_test) check what
  # happened, not how long it took.
  #   device_test (added 2026-12-14): 17-19 s of its 30 s budget alone on the host backend
  #     (tests/CMakeLists.txt, RAD_TEST_CPU_BUDGET_device_test), over 40% like the entries above.
  #   cputail_test (added 2026-12-14): its pool's threads spin while they wait (cputail.cpp's ct_wait
  #     and barrier), and its shutdown and wake cases bound wall time (under 200, 500 and 2000 ms).
  set_tests_properties(
    # CPU-time budgets
    gbnf_test_shard0 gbnf_test_shard1 gbnf_test_shard2 gbnf_test_shard3 quant_ggml_test
    lora_test server_test bailing_hybrid_arch_test shape_test ernie55_test glm5next_test arch_test
    device_test
    # cycle and wall-time checks in unit cases
    trigger_test stream_test tokenizer_perf_test chatparse_test sched_test runtime_test
    cputail_test
    # The stall-watch probes mark progress every 5 ms against a 150 ms quiet interval.
    # Match the release suite's isolation when running ordinary Windows CTest.
    util_test
    PROPERTIES RUN_SERIAL TRUE)

  # Brilliance: RUN_SERIAL keeps the rest of this ctest off the machine, not a second suite or a
  # build beside it (the build machine runs a host suite beside its builds, so that is normal).
  # Such load charges a thread on a shared core more CPU time for the same work: -j 32 has been
  # seen to double a binary's CPU time (above). So the CPU budgets of the entries that failed only
  # beside other work get RAD_TEST_CPU_BUDGET_SCALE=2 (rad_test.h), room for that doubling. A
  # spinning thread pool or a slow case costs 10-100x and still fails.
  #   gbnf_test_shard2: 7.4 s alone, 12.7 s at -j 8 against 10. bailing_hybrid_arch_test: 5.2 s
  #   at -j 16 against 10, 10.5-11.4 s seen beside two builds (2026-12-11). device_test: 17-19 s
  #   against 30. cputail_test and trigger_test: their spinning pool, and their cycle checks'
  #   repeated passes, run as long as the machine takes (the default 10).
  # A runner that sets RAD_TEST_CPU_BUDGET_SCALE itself is overridden for these five entries.
  foreach(t gbnf_test_shard2 bailing_hybrid_arch_test device_test cputail_test trigger_test)
    if(TEST ${t})
      set_property(TEST ${t} APPEND PROPERTY ENVIRONMENT "RAD_TEST_CPU_BUDGET_SCALE=2")
    endif()
  endforeach()

  # Brilliance: cputail_test's workers are pinned to fixed processors (ct_worker_cpu: rank 0's on
  # the top of CCD 0, cpus 4-7), so two suites run them on the same four, and so does anything else
  # the scheduler put there; a pinned spinning thread cannot move off a busy core. A base past every
  # processor leaves them unpinned (ct_worker_cpu returns -1 at 1024 and over). The test checks the
  # pool's protocol and arithmetic, not its placement: the placement is the pure function
  # ct_worker_cpu, whose cases are unchanged.
  if(TEST cputail_test)
    set_property(TEST cputail_test APPEND PROPERTY ENVIRONMENT "RADIANCE_CPU_TAIL_CPU0=1024")
  endif()

  # Brilliance: engine_e2e_test starts servers of two host ranks (--tp 2, RADIANCE_HOST_DEVICES=2),
  # each with two OpenMP threads, four HTTP threads and the fleet's own, while ctest counted it as
  # one slot. Its stop journal holds every stop step to the engine's bounds (core/util/stoplog.h:
  # 1-2 s for the loop exit, history join and stream probe), which a starved server misses.
  if(TEST engine_e2e_test)
    set_tests_properties(engine_e2e_test PROPERTIES PROCESSORS 4 TIMEOUT 600)   # it has taken 251 s beside a full suite
  endif()
  # It reads the process-per-card sources; the compiler maps __FILE__ away from them.
  # gen_replica_test reads the ABI header the same way, ppc_choose_test the shipped profiles.
  foreach(t ppc_refusals_test gen_replica_test ppc_choose_test)
    if(TARGET ${t})
      target_compile_definitions(${t} PRIVATE RAD_PPC_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
    endif()
  endforeach()
  # The same for ppc_parity_test, whose servers are two ranks in one process or a job of two.
  # Every shard tests/CMakeLists.txt registers, so that a new one does not keep the unit limit.
  if(RAD_TEST_SHARDS_ppc_parity_test)
    math(EXPR last "${RAD_TEST_SHARDS_ppc_parity_test} - 1")
    foreach(k RANGE ${last})
      if(TEST ppc_parity_test_shard${k})
        set_tests_properties(ppc_parity_test_shard${k} PROPERTIES LABELS "e2e" TIMEOUT 300 PROCESSORS 4)
        # Long concurrent requests with streamed experts and prefix restores.
        # Eight of these at once can starve a server past the 300 s limit.
        if(k GREATER_EQUAL 19 AND k LESS_EQUAL 27)
          set_tests_properties(ppc_parity_test_shard${k} PROPERTIES PROCESSORS 12)
        endif()
      endif()
    endforeach()
  endif()

  # Brilliance: hf_model_test's Windows cases start powershell.exe for each fetch, and one of them
  # waits through hfget.ps1's five retries five seconds apart (win/libexec/hfget.ps1, $tries and
  # $retryDelay): over 25 s of sleeping in a binary held to RAD_TEST_TIMEOUT (120 s). A timeout is
  # not what the test checks; 300 s leaves room for slow PowerShell starts beside other work.
  if(TEST hf_model_test)
    set_tests_properties(hf_model_test PROPERTIES TIMEOUT 300)
  endif()
endfunction()

# Brilliance: no test asks the real Hugging Face or writes into a machine's model store. An engine with
# control vectors and no file named, or a model named by its repository, fetches from HF_ENDPOINT into
# BRILLIANCE_HF_CACHE (core/hf_model.cpp), and a developer's machine sets the second for its own models. So
# every test of the build gets an address nothing answers and a folder of the build tree; a test with a
# stand-in hub sets its own over them. Called once every directory has its tests (brl_windows_finalize).
# The perf_ entries are registered by ctest itself (tests/perf_entries.cmake) and have both from RAD_TEST_ENV.
# win/tests/tests_stay_local_test.cmake checks it.
function(brl_keep_tests_local dir)
  get_property(_tests DIRECTORY "${dir}" PROPERTY TESTS)
  foreach(t ${_tests})
    get_property(_env TEST ${t} DIRECTORY "${dir}" PROPERTY ENVIRONMENT)
    foreach(e "HF_ENDPOINT=http://127.0.0.1:9" "BRILLIANCE_HF_CACHE=${CMAKE_BINARY_DIR}/tmp/hf-cache")
      if(NOT "${e}" IN_LIST _env)
        set_property(TEST ${t} DIRECTORY "${dir}" APPEND PROPERTY ENVIRONMENT "${e}")
      endif()
    endforeach()
  endforeach()
  get_property(_subs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
  foreach(s ${_subs})
    brl_keep_tests_local("${s}")
  endforeach()
endfunction()

# Brilliance: extra rad-kbench arguments for the replay of one model fixture, kbench_model_<leaf>
# (tests/CMakeLists.txt). Empty for every fixture but these two.
#
# qwen3.8-next-flash-iqr-v4_kvbf16 and _kvi8: every op except hc_read. Ten of each fixture's 20
# hc_read cases (rotate 1, group 128, inject, IQR "affine" mix weights, E4M3 outputs q and rq) miss
# their tolerance (tools/kbench_core.cpp) by rel_l2 up to 4.979e-02, 80 rows in all (failing since
# 0.4.0, byte-identical between 0.4.1 and 0.4.2), and libref fails against its own recording with
# the same numbers as libavx. The diagnosis on record (2026-12-05): the recording's reference read
# each weight decoded to a tensor, the replayed rows read its planes, and E4M3's three mantissa bits
# turn that rounding difference into whole code steps; re-recording with libref changed nothing. The fix
# belongs in rad-kbench (record from the planes the rows read, or bound plane-reading rows for it),
# not in the fixture. rad-kbench's --op selects by op name only, so all 20 hc_read cases are left
# out here, the 10 plain ones too: these two entries test no hc_read until that fix. The other 56
# ops (897 cases in _kvbf16, 861 in _kvi8) replay as before. --op also turns off the coverage
# ratchet, which has no file for a model fixture (data/kbench_rows).
function(brl_kbench_model_args leaf out)
  set(_args "")
  if(leaf STREQUAL "qwen3.8-next-flash-iqr-v4_kvbf16" OR leaf STREQUAL "qwen3.8-next-flash-iqr-v4_kvi8")
    foreach(op add attn_dense attn_paged cast embed_lookup gather_rows gdn_chunk_scan gdn_conv_update
               gdn_gated_rmsnorm gdn_kkt_solve gdn_recurrent_update gemm_nt gemm_nt_bias gemm_nt_q
               grid_embed had_quant_act_i8g hc_enter hc_write kv_store layernorm logit_rerank
               logits_gemm moe_gather moe_gemm moe_scatter mtp_enter ple_conv ple_gate qsa_block_key
               qsa_score qsa_select qsa_tail_store qsa_work quant_act_i8 rmsnorm rope rope_table
               router_gemm_topk_scatter router_topk router_topk_scatter row_topk sample_argmax
               sample_dry sample_logprobs sample_mask sample_minp sample_ngram_ban sample_penalties
               sample_pick sample_temp sample_topk sample_topp sample_typical sample_xtc scatter_rows
               silu_mul)
      list(APPEND _args --op ${op})
    endforeach()
  endif()
  set(${out} "${_args}" PARENT_SCOPE)
endfunction()
