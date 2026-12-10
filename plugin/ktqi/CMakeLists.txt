# ktq -- KTQ / EXL3-V3 trellis kernels (`ktqi`), vendored from keptn42's radiance-ktq.
#
# Brilliance: keptn's out-of-tree monorepo (https://codeberg.org/keptn42/radiance-ktq, Apache-2.0,
# with exllamav3's MIT decode; LICENSE, NOTICE and LICENSES/ beside this file) at the tag recorded in
# UPSTREAM. Only what serves KTQ / EXL3-V3 routed experts under Brilliance's own architectures is
# taken: the kernel plugin (ktqi/, keptn's files and build rules unchanged), the shared wire format
# and C99 reference decoder (ktqimport/), and the routed-expert bank arch/common/rad_block_moe_q.h
# declares through (ktq_arch/ktqi_moe_bank.h). Since 0.4.2 also his Qwen4 architecture plugin
# (qwen4_ktq/) and Bailing architecture plugin (bailing_ktq/), using ktq_arch/ and ktq_tests/.
# Brilliance's own hyv4flash serves the Hy4-flash EXL3 containers.
#
# This file stands in for keptn's root CMakeLists.txt: it defines the two shared layers ktqi/'s rules
# link (ktq_import_headers, ktq_import_c) and the variables they read, then adds ktqi/ as he builds it.
# Load it beside libr4d: `kernels: libr4d,ktqi,libavx,...` (its ops are its own names; nothing of
# libr4d's is shadowed).

# Built in the tree, or on its own against an installed radiance (tests/oot_plugins.sh builds every
# bundled plugin that way): the directory is named for the plugin it makes.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.24)
  project(ktqi LANGUAGES C CXX)
  # Radiance 2.8 still uses plugin ABI 49.
  find_package(radiance 49 CONFIG REQUIRED)
  if(RAD_HIP_FOUND)
    enable_language(HIP)
  endif()
  rad_plugin_defaults()
  set(KTQ_BUILD_TESTS OFF)
else()
  set(KTQ_BUILD_TESTS ${RAD_BUILD_TESTS})
endif()
set(KTQ_OOT_ROOT ${CMAKE_CURRENT_SOURCE_DIR})
# keptn's rules register their tests with add_test; the root enables testing only after this
# directory, so enable it here for them.
if(KTQ_BUILD_TESTS)
  enable_testing()
endif()
set(KTQ_OOT_HIP OFF)
if(RAD_HIP_FOUND)
  rad_plugin_gpu_targets(KTQ_OOT_GFX12_TARGETS "^gfx12")
  if(KTQ_OOT_GFX12_TARGETS)
    set(KTQ_OOT_HIP ON)
  endif()
endif()
if(NOT KTQ_OOT_HIP)
  message(STATUS "ktq: no gfx12 device build here -- only ktqi's host tests are built")
endif()

# 1. The KTQ wire format, schemas and C99 reference decoder. -ffp-contract=off everywhere (plugin and
#    tests) so FMA contraction never moves the Hadamard decode off the reference.
add_library(ktq_import_headers INTERFACE)
target_include_directories(ktq_import_headers INTERFACE
  ${KTQ_OOT_ROOT}/ktqimport/include
  ${KTQ_OOT_ROOT}/ktqimport/common)
target_link_libraries(ktq_import_headers INTERFACE radiance::abi)

add_library(ktq_import_c OBJECT
  ${KTQ_OOT_ROOT}/ktqimport/common/ktq_decode.c
  ${KTQ_OOT_ROOT}/ktqimport/common/ktqi_decode.c)
set_target_properties(ktq_import_c PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  C_STANDARD 99
  C_STANDARD_REQUIRED ON)
target_compile_options(ktq_import_c PRIVATE -ffp-contract=off)
target_link_libraries(ktq_import_c PUBLIC ktq_import_headers)

# 2. The kernel plugin and its host and device tests, by keptn's own rules.
add_subdirectory(ktqi)

# 3. keptn's Qwen4 KTQ architecture plugin (hy4ktq-042, K1): `qwen4_ktq` (claims qwen4exp, qwen4moe and
#    qwen4, each at quant `ktq` and `exl3`), on keptn's shared architecture helpers (ktq_arch/, the layer his root
#    CMakeLists.txt calls ktq_arch_common) and his host test headers (ktq_tests/, his common/tests).
#    Load it with `kernels: libr4d,libavx,ktqi,spechub`; libr4d_qwen4moe (his chained delta kernels)
#    is not built here yet.
add_library(ktq_arch_common INTERFACE)
target_include_directories(ktq_arch_common INTERFACE ${KTQ_OOT_ROOT}/ktq_arch)
target_link_libraries(ktq_arch_common INTERFACE ktq_import_headers)
add_library(ktq_test_headers INTERFACE)
target_include_directories(ktq_test_headers INTERFACE ${KTQ_OOT_ROOT}/ktq_tests)
target_link_libraries(ktq_test_headers INTERFACE radiance::abi)
# keptn's cmake/KtqOotHelpers.cmake: a claim test loads the plugin through its exported stubs, which
# needs a host that exports an executable's symbols to a dlopen'd module; not on Windows.
function(ktq_add_claim_test target source)
  if(WIN32)
    return()
  endif()
  cmake_parse_arguments(C "" "" "PLUGIN_TARGETS" ${ARGN})
  add_executable(${target} ${source} ${KTQ_OOT_ROOT}/ktq_tests/oot_claim_stubs.cpp)
  set_target_properties(${target} PROPERTIES ENABLE_EXPORTS ON)
  target_include_directories(${target} PRIVATE ${KTQ_OOT_ROOT}/ktq_tests)
  target_link_libraries(${target} PRIVATE radiance::abi ${CMAKE_DL_LIBS})
  set(_files "")
  foreach(_pt IN LISTS C_PLUGIN_TARGETS)
    list(APPEND _files $<TARGET_FILE:${_pt}>)
  endforeach()
  add_test(NAME ${target} COMMAND ${target} ${_files})
  set_tests_properties(${target} PROPERTIES LABELS "host;unit;fast")
endfunction()
add_subdirectory(qwen4_ktq)
add_subdirectory(bailing_ktq)
