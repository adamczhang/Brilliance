# Test plugins built from one source: a hierarchy for plugin_test to load, a schema conflict to
# refuse, and a stale ABI and a foreign layout under the right version to reject. They go under
# $RADIANCE_HOME/testkernels, not kernels/, because the engine scans kernels/ at startup and must
# never select a row that implements nothing (spec.md §17). The ones that must be refused live in testkernels/bad, so loading testkernels/ is
# clean and the refusals are requested by path.
rad_add_plugin(radtest_base testkernels SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/testplugin.cc)
target_compile_definitions(radtest_base PRIVATE RADTEST_BASE=1)

rad_add_plugin(radtest_over testkernels SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/testplugin.cc)
target_compile_definitions(radtest_over PRIVATE RADTEST_OVER=1)

rad_add_plugin(radtest_conflict testkernels/bad SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/testplugin.cc)
target_compile_definitions(radtest_conflict PRIVATE RADTEST_CONFLICT=1)

rad_add_plugin(radtest_badabi testkernels/bad SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/testplugin.cc)
target_compile_definitions(radtest_badabi PRIVATE RADTEST_BADABI=1)

rad_add_plugin(radtest_badlayout testkernels/bad SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/testplugin.cc)
target_compile_definitions(radtest_badlayout PRIVATE RADTEST_BADLAYOUT=1)

if(WIN32)
  foreach(variant IN ITEMS vanilla untagged magic short probe batch padding)
    rad_add_plugin(radtest_${variant} testkernels/sdk SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/sdk_fixture.cc)
    target_compile_definitions(radtest_${variant} PRIVATE RADTEST_${variant}=1)
  endforeach()

  # Brilliance: a valid SDK plugin that calls a host function no executable exports, for
  # plugin_test's missing_host_imports case (core/plugin/loader.cpp). Its own directory, so the
  # sdk/ scans are unchanged. The import library names that one function in brilliance_host.dll,
  # made the way win/cmake/RadWindows.cmake makes the real host import library; the plugin's own
  # brilliance::host_imports delay-loads the module as every plugin's does.
  set(_brl_hostgap_def "${CMAKE_CURRENT_BINARY_DIR}/radtest_hostgap_imports.def")
  set(_brl_hostgap_lib "${CMAKE_CURRENT_BINARY_DIR}/radtest_hostgap_imports.lib")
  file(CONFIGURE OUTPUT "${_brl_hostgap_def}"
       CONTENT "LIBRARY brilliance_host.dll\nEXPORTS\n  brl_radtest_absent_host_export\n" @ONLY)
  execute_process(
    COMMAND "${BRL_LIB_TOOL}" /nologo /machine:x64 "/def:${_brl_hostgap_def}" "/out:${_brl_hostgap_lib}.tmp"
    RESULT_VARIABLE _brl_rc OUTPUT_VARIABLE _brl_out ERROR_VARIABLE _brl_err)
  if(NOT _brl_rc EQUAL 0)
    message(FATAL_ERROR "brilliance: making ${_brl_hostgap_lib} failed:\n${_brl_out}${_brl_err}")
  endif()
  # Match the host import library's timestamp policy on an unchanged configure.
  file(COPY_FILE "${_brl_hostgap_lib}.tmp" "${_brl_hostgap_lib}" ONLY_IF_DIFFERENT)
  file(REMOVE "${_brl_hostgap_lib}.tmp")
  rad_add_plugin(radtest_hostgap testkernels/hostgap SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/sdk_fixture.cc)
  target_compile_definitions(radtest_hostgap PRIVATE RADTEST_hostgap=1)
  target_link_libraries(radtest_hostgap PRIVATE "${_brl_hostgap_lib}")
endif()

# Two architecture plugins claiming one architecture id: the first is identified, the second
# refused.
rad_add_plugin(radtest_arch testarch SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/testplugin.cc)
target_compile_definitions(radtest_arch PRIVATE RADTEST_ARCH=1)

rad_add_plugin(radtest_arch2 testarch SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/testplugin.cc)
target_compile_definitions(radtest_arch2 PRIVATE RADTEST_ARCH2=1)

# Two plugins for a load with no hierarchy; one declares itself a reference implementation.
# Do not rename: load_dir reads in sorted order, so the reference (`..._a`) is staged first, and
# the test checks that the loader still ranks it below every other kernel plugin. The reverse
# naming would pass on alphabetical order alone.
rad_add_plugin(radtest_ord_a testkernels/order SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/testplugin.cc)
target_compile_definitions(radtest_ord_a PRIVATE RADTEST_BASE=1 RADTEST_REFERENCE=1
                                                 RADTEST_BASE_NAME=\"radtest_reference\")

rad_add_plugin(radtest_ord_b testkernels/order SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/testplugin.cc)
target_compile_definitions(radtest_ord_b PRIVATE RADTEST_BASE=1)

# Rows for rules the base plugin does not reach (a non-interval ranged constraint, a cross-axis
# tune test, a layout hook, a capacity parameter), in their own directory so loading testkernels/
# is unchanged.
rad_add_plugin(radtest_extra testkernels/extra SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/testplugin.cc)
target_compile_definitions(radtest_extra PRIVATE RADTEST_EXTRA=1)

# Two tunable axes the loader must refuse, loaded by path, and a library that declines the machine.
rad_add_plugin(radtest_badtune_default testkernels/bad
               SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/testplugin.cc)
target_compile_definitions(radtest_badtune_default PRIVATE RADTEST_BADTUNE=1)
rad_add_plugin(radtest_badtune_twice testkernels/bad SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/testplugin.cc)
target_compile_definitions(radtest_badtune_twice PRIVATE RADTEST_BADTUNE=2)
rad_add_plugin(radtest_decline testkernels/decline SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/testplugin.cc)
target_compile_definitions(radtest_decline PRIVATE RADTEST_DECLINE=1)

# One architecture family at three quantisations, for the (id, quantisation) selection key.
foreach(q plain fp8 w4)
  set(_rad_q "${q}")
  if(q STREQUAL "plain")
    set(_rad_q "")
  endif()
  rad_add_plugin(radtest_archq_${q} testarchq SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/testplugin.cc)
  target_compile_definitions(radtest_archq_${q} PRIVATE RADTEST_ARCHQ=1
                             RADTEST_ARCHQ_NAME="radtest_archq_${q}"
                             RADTEST_ARCHQ_QUANT="${_rad_q}")
endforeach()
# A fourth member, quantised but declining imported checkpoints (rad_arch_serves_imports).
rad_add_plugin(radtest_archq_w8 testarchq SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/testplugin.cc)
target_compile_definitions(radtest_archq_w8 PRIVATE RADTEST_ARCHQ=1
                           RADTEST_ARCHQ_NAME="radtest_archq_w8" RADTEST_ARCHQ_QUANT="w8"
                           RADTEST_ARCHQ_NO_IMPORTS=1)

# KV tier transfer test plugin. Unlike the others it computes (byte-row gather and scatter in the
# device domain, on host backend memory), so only tests/mem_test.cpp loads it, by path. It calls
# the device API for stream order, which the test executable exports.
rad_add_plugin(radtest_rows testrows SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/tierrows.cc)

# A quantiser with its own scheme, read only by its decode hook. tests/quant_test.cpp loads it by
# path to check that its weights decode through the core's decoder.
rad_add_plugin(radtest_quant testquant SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/testquant.cc)

# Deliberately defective kernel libraries, one per defect, for tests/kbench_mutant_test.cpp: a
# replay must fail each of them (or, for kbm_ok, pass it). One source, as above; KBM_MUTANT picks
# the defect. Under testkernels/kbmut, loaded only by name.
set(RAD_KBM_MUTANTS ok scale nan half overrun refuse shape argmax inwrite enc
    CACHE INTERNAL "the kbmutant.cc builds, read by tests/CMakeLists.txt")
set(i 0)
foreach(m ${RAD_KBM_MUTANTS})
  rad_add_plugin(kbm_${m} testkernels/kbmut SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/kbmutant.cc)
  target_compile_definitions(kbm_${m} PRIVATE KBM_MUTANT=${i} KBM_NAME=\"kbm_${m}\")
  math(EXPR i "${i} + 1")
endforeach()

# An architecture that declares a norm, a projection and an add from a synthetic container, so
# tests/kbench_mutant_test.cpp can record a fixture on the host with libref alone.
rad_add_plugin(radtest_kbarch testarch/kbench SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/kbarch.cc)

# Plugins that declare options (rad_abi.h, "plugin options"), for tests/plugin_options_test.cpp. Their
# own directories keep testkernels/ and testarch/ as plugin_test counts them. optplugin.cc is one
# source: OPT_KERNEL declares an option of every type and records what its init is handed,
# OPT_NOOPEN is the same library refusing to open (a scan reads it, a load refuses it), OPT_ARCH
# records the RadModelMeta::options its probe is handed, and OPT_BAD=n are the declarations the
# loader refuses, loaded by path.
rad_add_plugin(radtest_opts testkernels/opts SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/optplugin.cc)
target_compile_definitions(radtest_opts PRIVATE OPT_KERNEL=1)
rad_add_plugin(radtest_opts_noopen testkernels/opts-noopen SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/optplugin.cc)
target_compile_definitions(radtest_opts_noopen PRIVATE OPT_NOOPEN=1)
rad_add_plugin(radtest_opts_arch testarch/opts SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/optplugin.cc)
target_compile_definitions(radtest_opts_arch PRIVATE OPT_ARCH=1)
foreach(n 1 2 3 4)
  rad_add_plugin(radtest_badopt_${n} testkernels/bad-opts SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/optplugin.cc)
  target_compile_definitions(radtest_badopt_${n} PRIVATE OPT_BAD=${n})
endforeach()
