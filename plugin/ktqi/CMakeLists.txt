# ktq -- KTQ / EXL3-V3 trellis kernels (`ktqi`), vendored from keptn42's radiance-ktq.
#
# Brilliance: keptn's out-of-tree monorepo (https://codeberg.org/keptn42/radiance-ktq, Apache-2.0,
# with exllamav3's MIT decode; LICENSE, NOTICE and LICENSES/ beside this file) at the tag recorded in
# UPSTREAM. Only what serves KTQ / EXL3-V3 routed experts under Brilliance's own architectures is
# taken: the kernel plugin (ktqi/, keptn's files and build rules unchanged), the shared wire format
# and C99 reference decoder (ktqimport/), and the routed-expert bank arch/common/rad_block_moe_q.h
# declares through (ktq_arch/ktqi_moe_bank.h). keptn's architecture plugins and his libr4d fork are
# not: Brilliance's own hyv4flash serves the Hy4-flash EXL3 containers.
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
  find_package(radiance 48 REQUIRED)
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
