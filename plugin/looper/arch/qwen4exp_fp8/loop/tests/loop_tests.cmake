# Radiance Looper's tests (docs/LOOP.md), registered from tests/CMakeLists.txt by one marked include, so
# they sit in the tests directory and take its tiers (fast / gpu) like every other entry.
#
# Brilliance builds the looper as a standalone plugin home (plugin/looper): the stock qwen4exp_fp8
# compiles without RAD_QWEN4EXP_LOOP / RAD_LOOP_HOOKS, the looper build with them. So:
#
#   loop_graph_test          the looper build's declared graph and looped steps on the stock
#                            recording fakes (tests/arch_fakes.h): lint clean, adapter op counts,
#                            virtual KV layers, unfused router only where the loop needs it, the
#                            guards (G1-G10), the HC-Cascade mode checks. CPU only; the cases that
#                            need an adapter skip without one.
#   loop_graph_fingerprint   the pre-port plugin (LOOP_TEST_STOCK_REF, read from git), the stock
#                            plugin as this tree builds it, and the looper build with no adapter (and
#                            with one at one pass, when LOOP_TEST_ADAPTER names it) declare and issue
#                            the same graph, hash for hash, at TP1 / TP2 / TP4, for the Flash Next and
#                            Qwen4-35B geometries (loop_fingerprint.py). CPU only. Without that
#                            commit the public source snapshot registers it as a skip that says
#                            so, and a private checkout as a failure that names the commit.
#   loop_stock_source        the looper's hooks add nothing to the stock compile: the stock plugin's
#                            preprocessed translation unit equals, token for token and on the same
#                            line numbers, the one this tree gives with every RAD_LOOP(...) site and
#                            hook include stripped textually, and the looper's include files are
#                            empty (loop_stock_source.py). CPU only. Brilliance, 2026-12-12: it no
#                            longer compares with LOOP_TEST_STOCK_REF, a one-time port proof that
#                            any later shared-header change broke.
#   loop_stock_home          when LOOP_TEST_STOCK_HOME names the radiance_home of a pre-port build, this
#                            build's radiance_home holds the same files with the same bytes
#                            (loop_stock_home.py; .pdb aside). CPU only; run it after a full build.
#   loop_module_test,        the looper's kernels on a card against the reference's goldens and the
#   loopk_v4_test            host rows (label gpu); skip without a card, an adapter or goldens.
#
# The adapter (alesha-pro/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors) and the goldens are not
# in the tree (Brilliance writes the goldens from tests/ref/ when only the adapter is named); name them at configure (-DLOOP_TEST_ADAPTER=... -DLOOP_TEST_GOLDEN=...) or in the
# environment of the same names. HC_CASCADE_TEST_ADAPTER names the HC-Cascade adapter likewise.
set(LOOP_TEST_ADAPTER "" CACHE FILEPATH
    "Radiance Looper tests: ckpt_final.safetensors of the looped adapter (empty: those cases skip)")
set(LOOP_TEST_MB_ADAPTERS "" CACHE STRING
    "Radiance Looper tests: multi-block adapters (make_random_adapter.py --blocks), ';'-separated (empty: that case skips)")
set(LOOP_TEST_STOCK_HOME "" CACHE PATH
    "Radiance Looper tests: radiance_home of a pre-port build, for loop_stock_home (empty: not registered)")
set(LOOP_TEST_GOLDEN "" CACHE PATH
    "Radiance Looper tests: the reference's golden directory (empty: written into the build tree from tests/ref/ when LOOP_TEST_ADAPTER is set, else loop_module_test skips)")
set(HC_CASCADE_TEST_ADAPTER "" CACHE FILEPATH
    "Radiance Looper tests: the HC-Cascade v4 safetensors (empty: that case skips)")
# The stock plugin the looper must leave unchanged. Move it only together with a reviewed change to qwen4exp_fp8 or
# arch/common that is meant to change the graph. Moved 2026-12-19 from 24e0aae529be (stock 2.10) to the Radiance
# 2.11.0 merge's last qwen4exp_fp8 / arch/common commit: 2.11's flat MTP norm (rad_block_mtp_hc.h, ngroup 1) and
# the mtp-draft-head-q2 option change the declared graph's hash; every step trace and op count stays the same.
# Moved 2026-12-21 to the Radiance 2.12.0 merge (ce6f414b2460): 2.12's rad_block_mtp_hc.h and arch/common changes
# move the declared graph's hash at TP1, TP2 and TP4; again every step trace and op count stays the same.
# Radiance 2.14 (8890e264c1c3) changes the shared attention, GDN and MoE declarations.
# Stock prefill and mixed traces change along with graph hashes. Compare every Looper
# variant against the frozen build with the obsolete logits edge removed (ffa1adfb56ce).
# Keep all issue and lint checks.
set(LOOP_TEST_STOCK_REF "ffa1adfb56ce" CACHE STRING
    "Radiance Looper tests: the commit whose qwen4exp_fp8 the stock fingerprint and source checks compare with")
# A build tree configured before a move keeps the old value in its cache; move it there too.
if(LOOP_TEST_STOCK_REF STREQUAL "8890e264c1c3" OR LOOP_TEST_STOCK_REF STREQUAL "ce6f414b2460" OR LOOP_TEST_STOCK_REF STREQUAL "24e0aae529be" OR LOOP_TEST_STOCK_REF STREQUAL "44b0b14a2d27")
  set(LOOP_TEST_STOCK_REF "ffa1adfb56ce" CACHE STRING
      "Radiance Looper tests: the commit whose qwen4exp_fp8 the stock fingerprint and source checks compare with" FORCE)
endif()

get_filename_component(_loop_dir ${CMAKE_CURRENT_LIST_DIR} DIRECTORY)
get_filename_component(_loop_q4 ${_loop_dir} DIRECTORY)
find_package(Python3 QUIET COMPONENTS Interpreter)
# Brilliance: with no LOOP_TEST_GOLDEN, the goldens are written at test time from the phase 1
# reference (tests/ref/, README.md there) into the build tree by the fixture loop_module_golden,
# which checks them against tests/ref/golden.sha256. It is registered when LOOP_TEST_ADAPTER is set;
# with no numpy (or the adapter gone) it writes nothing and passes, and loop_module_test skips, as
# before. (A fixture that skipped would make loop_module_test "Not Run", a CTest failure.)
set(_loop_golden "${LOOP_TEST_GOLDEN}")
if(NOT _loop_golden AND LOOP_TEST_ADAPTER AND Python3_Interpreter_FOUND)
  set(_loop_golden ${CMAKE_BINARY_DIR}/tmp/loop_golden)
  set(_loop_golden_fixture ON)
endif()
set(_loop_env "LOOP_TEST_ADAPTER=${LOOP_TEST_ADAPTER}" "LOOP_TEST_GOLDEN=${_loop_golden}"
              "LOOP_TEST_MB_ADAPTERS=${LOOP_TEST_MB_ADAPTERS}"
              "HC_CASCADE_TEST_ADAPTER=${HC_CASCADE_TEST_ADAPTER}")

# ---- the graph tests: the plugin's source compiled into the test over the fakes, no core.
function(loop_graph_exe name)
  add_executable(${name} ${_loop_dir}/tests/loop_graph_test.cpp ${CMAKE_SOURCE_DIR}/core/util/rad_util.cpp)
  target_link_libraries(${name} PRIVATE radiance::abi ${CMAKE_DL_LIBS})
  if(NOT WIN32)
    target_link_libraries(${name} PRIVATE pthread)
  endif()
  target_compile_options(${name} PRIVATE -O1 -Wno-unused-function -Wno-unused-variable)
  target_compile_definitions(${name} PRIVATE LOOP_TEST_ADAPTER_DEFAULT="${LOOP_TEST_ADAPTER}"
                                             LOOP_TEST_MB_ADAPTERS_DEFAULT="${LOOP_TEST_MB_ADAPTERS}")
  target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/core
    ${CMAKE_SOURCE_DIR}/plugin/exl3import/include)
  set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
endfunction()

# The looper build: this tree's source with the looper compiled in.
loop_graph_exe(loop_graph_test)
target_sources(loop_graph_test PRIVATE ${_loop_dir}/loop_adapter.cpp
                                       ${CMAKE_SOURCE_DIR}/arch/qwen4exp_fp8/pipe_link_impl.cpp)
target_compile_definitions(loop_graph_test PRIVATE RAD_QWEN4EXP_LOOP=1 RAD_LOOP_HOOKS=1)
target_include_directories(loop_graph_test PRIVATE ${CMAKE_SOURCE_DIR}/arch ${CMAKE_SOURCE_DIR}/arch/common ${_loop_q4})
set(RAD_TEST_CPU_BUDGET_loop_graph_test 40)   # 48 layers x T 2, 3 x TP1, 2, 4 x five step kinds
rad_unit_test(loop_graph_test loop_graph_test)
set_property(TEST loop_graph_test APPEND PROPERTY ENVIRONMENT ${_loop_env})

# The stock plugin as this tree builds it (no looper defines), for the fingerprints only.
loop_graph_exe(loop_graph_test_stocknow)
target_sources(loop_graph_test_stocknow PRIVATE ${CMAKE_SOURCE_DIR}/arch/qwen4exp_fp8/pipe_link_impl.cpp)
target_compile_definitions(loop_graph_test_stocknow PRIVATE LOOP_GRAPH_STOCK=1
  LOOP_GRAPH_STOCK_SRC="${CMAKE_SOURCE_DIR}/arch/qwen4exp_fp8/qwen4exp_fp8.cpp")
target_include_directories(loop_graph_test_stocknow PRIVATE ${CMAKE_SOURCE_DIR}/arch ${CMAKE_SOURCE_DIR}/arch/common)

# The stock plugin and blocks at LOOP_TEST_STOCK_REF, read from git into the build tree once a ref.
# Without that commit the fingerprint test is registered as a skip that gives the reason in the
# public source snapshot, and as a failure in a private checkout.
set(_loop_stock ${CMAKE_BINARY_DIR}/loop_stock/${LOOP_TEST_STOCK_REF})
if(NOT EXISTS ${_loop_stock}/ok)
  file(REMOVE_RECURSE ${_loop_stock})
  file(MAKE_DIRECTORY ${_loop_stock})
  execute_process(COMMAND git -C ${CMAKE_SOURCE_DIR} archive -o ${_loop_stock}/stock.tar
                          ${LOOP_TEST_STOCK_REF} arch/common arch/qwen4exp_fp8
                  RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
  if(_rc EQUAL 0)
    execute_process(COMMAND ${CMAKE_COMMAND} -E tar xf stock.tar WORKING_DIRECTORY ${_loop_stock}
                    RESULT_VARIABLE _rc)
  endif()
  if(_rc EQUAL 0)
    file(MAKE_DIRECTORY ${_loop_stock}/rad_include)
    # Brilliance: a directory link where Windows allows one, a copy where it does not.
    if(WIN32 AND COMMAND brl_link_dir)
      brl_link_dir(${_loop_stock}/arch/common ${_loop_stock}/rad_include/arch)
    else()
      file(CREATE_LINK ${_loop_stock}/arch/common ${_loop_stock}/rad_include/arch SYMBOLIC)
    endif()
    file(WRITE ${_loop_stock}/ok "")
  endif()
endif()
if(EXISTS ${_loop_stock}/ok AND Python3_Interpreter_FOUND)
  loop_graph_exe(loop_graph_test_stock)
  target_sources(loop_graph_test_stock PRIVATE ${_loop_stock}/arch/qwen4exp_fp8/pipe_link_impl.cpp)
  target_compile_definitions(loop_graph_test_stock PRIVATE LOOP_GRAPH_STOCK=1
    LOOP_GRAPH_STOCK_SRC="${_loop_stock}/arch/qwen4exp_fp8/qwen4exp_fp8.cpp")
  # Its own include root first, so <arch/...> and the blocks are the stock arch/common, not this tree's.
  target_include_directories(loop_graph_test_stock BEFORE PRIVATE ${_loop_stock}/rad_include
                             ${_loop_stock}/arch ${_loop_stock}/arch/common)
  add_test(NAME loop_graph_fingerprint
           COMMAND ${Python3_EXECUTABLE} ${_loop_dir}/tests/loop_fingerprint.py
                   $<TARGET_FILE:loop_graph_test_stock> $<TARGET_FILE:loop_graph_test_stocknow>
                   $<TARGET_FILE:loop_graph_test> ${CMAKE_BINARY_DIR}/tmp/loop_fingerprint)
  set_tests_properties(loop_graph_fingerprint PROPERTIES LABELS unit TIMEOUT ${RAD_TEST_TIMEOUT}
                       ENVIRONMENT "${RAD_TEST_ENV};${_loop_env}")

  if(LOOP_TEST_STOCK_HOME)
    add_test(NAME loop_stock_home
             COMMAND ${Python3_EXECUTABLE} ${_loop_dir}/tests/loop_stock_home.py
                     ${LOOP_TEST_STOCK_HOME} ${CMAKE_BINARY_DIR}/radiance_home)
    set_tests_properties(loop_stock_home PROPERTIES LABELS unit TIMEOUT ${RAD_TEST_TIMEOUT})
  endif()
elseif(Python3_Interpreter_FOUND AND IS_DIRECTORY ${CMAKE_SOURCE_DIR}/win/investigations/)
  # Brilliance: a private checkout (win/investigations/, which the public snapshot leaves out: the
  # test upstream_inventory_test tells the two apart the same way) always has that commit, so its
  # absence (a shallow clone, git not on PATH) is a failure that names it and how to get it.
  message(STATUS "loop: git archive cannot read commit ${LOOP_TEST_STOCK_REF} in this private "
                 "checkout -- loop_graph_fingerprint is registered to fail with the reason")
  add_test(NAME loop_graph_fingerprint
           COMMAND ${Python3_EXECUTABLE} ${_loop_dir}/tests/loop_fingerprint.py --fail
                   "this private checkout has no commit ${LOOP_TEST_STOCK_REF} (LOOP_TEST_STOCK_REF) for git archive to read: the pre-port qwen4exp_fp8 the fingerprints compare with, which a private checkout must have. Fetch the full history (git fetch --unshallow, or git fetch <bundle> main from the bundle this clone came from), check that git cat-file -e ${LOOP_TEST_STOCK_REF}^{commit} succeeds with git on PATH, and configure again")
  set_tests_properties(loop_graph_fingerprint PROPERTIES LABELS unit TIMEOUT ${RAD_TEST_TIMEOUT})
elseif(Python3_Interpreter_FOUND)
  # Brilliance: the public source snapshot, whose history starts at its own first commit, cannot
  # build the stock-ref plugin. The test is still registered, and reports why it did not run, so the
  # test list shows it skipped instead of leaving it out.
  message(STATUS "loop: no commit ${LOOP_TEST_STOCK_REF} in this clone -- "
                 "loop_graph_fingerprint is registered as skipped")
  add_test(NAME loop_graph_fingerprint
           COMMAND ${Python3_EXECUTABLE} ${_loop_dir}/tests/loop_fingerprint.py --skip
                   "this clone has no commit ${LOOP_TEST_STOCK_REF} (LOOP_TEST_STOCK_REF), the pre-port qwen4exp_fp8 the fingerprints compare with -- the public source snapshot lacks it")
  set_tests_properties(loop_graph_fingerprint PROPERTIES LABELS unit TIMEOUT ${RAD_TEST_TIMEOUT}
                       SKIP_RETURN_CODE 77)
else()
  message(STATUS "loop: no Python -- loop_graph_fingerprint is not registered")
endif()

# ---- the per-module card tests: loopk's rows and libr4d's lora_shrink / lora_expand, launched
# through their rows as tests/glm_device_test does, over the plugin's own folds. loopk lives in the
# looper home (plugin/looper); libr4d in the stock home.
if(RAD_HIP_FOUND AND TARGET libr4d AND TARGET loopk)
  set(_loopk_lib "${CMAKE_BINARY_DIR}/radiance_home_looper/kernels/loopk.so")   # .dll on Windows (win/compat dlopen)
  add_executable(loop_module_test ${_loop_dir}/tests/loop_module_test.cpp ${_loop_dir}/loop_adapter.cpp)
  target_link_libraries(loop_module_test PRIVATE stdc++ "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>"
                        ${CMAKE_DL_LIBS})
  set_target_properties(loop_module_test PROPERTIES ENABLE_EXPORTS ON
                        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  target_include_directories(loop_module_test PRIVATE ${_loop_q4}
                             ${CMAKE_SOURCE_DIR}/core ${CMAKE_SOURCE_DIR}/abi ${CMAKE_BINARY_DIR}/rad_include)
  target_compile_definitions(loop_module_test PRIVATE RAD_QWEN4EXP_LOOP=1 RAD_LOOP_HOOKS=1
    LOOPK_LIB="${_loopk_lib}"
    R4D_LIB="${RAD_PLUGIN_OUT}/kernels/libr4d.so"
    LOOP_TEST_ADAPTER_DEFAULT="${LOOP_TEST_ADAPTER}"
    LOOP_TEST_GOLDEN_DEFAULT="${_loop_golden}")
  add_dependencies(loop_module_test loopk libr4d)
  add_test(NAME loop_module_test COMMAND loop_module_test)
  set_tests_properties(loop_module_test PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
                       TIMEOUT 300 ENVIRONMENT "${RAD_TEST_CARD_ENV};${_loop_env}")
  if(_loop_golden_fixture)
    add_test(NAME loop_module_golden
             COMMAND ${Python3_EXECUTABLE} -E ${_loop_dir}/tests/ref/loop_golden.py
                     --adapter "${LOOP_TEST_ADAPTER}" --out ${_loop_golden})
    set_tests_properties(loop_module_golden PROPERTIES LABELS gpu TIMEOUT 120 FIXTURES_SETUP loop_golden)
    set_tests_properties(loop_module_test PROPERTIES FIXTURES_REQUIRED loop_golden)
  endif()

  # v4's pieces (loop_rms_mix, loop_entry_pre rms_match, loop_expand's overwrite): device == host rows.
  add_executable(loopk_v4_test ${_loop_dir}/tests/loopk_v4_test.cpp)
  target_link_libraries(loopk_v4_test PRIVATE stdc++ "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>" ${CMAKE_DL_LIBS})
  set_target_properties(loopk_v4_test PROPERTIES ENABLE_EXPORTS ON
                        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  target_include_directories(loopk_v4_test PRIVATE ${CMAKE_SOURCE_DIR}/core ${CMAKE_SOURCE_DIR}/abi
                             ${CMAKE_BINARY_DIR}/rad_include)
  target_compile_definitions(loopk_v4_test PRIVATE LOOPK_LIB="${_loopk_lib}")
  add_dependencies(loopk_v4_test loopk)
  add_test(NAME loopk_v4_test COMMAND loopk_v4_test)
  set_tests_properties(loopk_v4_test PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
                       TIMEOUT 300 ENVIRONMENT "${RAD_TEST_CARD_ENV}")
endif()

# The stock plugin's preprocessed text against the same tree's with the hooks stripped: the same
# compiler, flags and include path as the stock plugin target, the stripped copy's arch/ ahead.
if(TARGET qwen4exp_fp8 AND CMAKE_EXPORT_COMPILE_COMMANDS AND Python3_Interpreter_FOUND)
  add_test(NAME loop_stock_source
           COMMAND ${Python3_EXECUTABLE} ${_loop_dir}/tests/loop_stock_source.py
                   ${CMAKE_BINARY_DIR}/compile_commands.json
                   ${CMAKE_SOURCE_DIR} ${CMAKE_BINARY_DIR}/tmp/loop_stock_source)
  set_tests_properties(loop_stock_source PROPERTIES LABELS unit TIMEOUT ${RAD_TEST_TIMEOUT}
                       ENVIRONMENT "${RAD_TEST_ENV}")
endif()
