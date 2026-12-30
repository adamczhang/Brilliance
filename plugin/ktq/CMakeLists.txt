# ktq -- KTQ / EXL3-V3 trellis kernels (`ktqi`), vendored from keptn42's radiance-ktq.
#
# Brilliance: keptn's out-of-tree monorepo (https://codeberg.org/keptn42/radiance-ktq, Apache-2.0,
# with exllamav3's MIT decode; LICENSE, NOTICE and LICENSES/ beside this file) at the tag recorded in
# UPSTREAM.md, in his own layout: plugins/<name>/ and common/ map one to one to his tree. Only what
# serves KTQ / EXL3-V3 routed experts under Brilliance's own architectures is taken: the kernel plugin
# (plugins/ktqi/, keptn's files and build rules, with the build id kept to rows.c), the shared wire
# format and C99 reference decoder (common/ktqimport/), and the routed-expert bank
# arch/common/rad_block_moe_q.h declares through (common/ktq_arch/ktqi_moe_bank.h). Since 0.4.2 also his Qwen4 architecture plugin
# (plugins/qwen4_ktq/) and Bailing architecture plugin (plugins/bailing_ktq/), using common/ktq_arch/
# and common/tests/. Brilliance's own hyv4flash serves the Hy4-flash EXL3 containers.
#
# This file stands in for keptn's root CMakeLists.txt: it defines the two shared layers ktqi's rules
# link (ktq_import_headers, ktq_import_c) and the variables they read, then adds plugins/ktqi/ as he
# builds it.
# Load it beside libr4d: `kernels: libr4d,ktqi,libavx,...` (its ops are its own names; nothing of
# libr4d's is shadowed).

# Built in the tree, or on its own against an installed radiance (tests/oot_plugins.sh builds every
# bundled plugin that way): the directory is named for the project, the standalone project for ktqi.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.24)
  project(ktqi LANGUAGES C CXX)
  find_package(radiance 54 CONFIG REQUIRED)
  if(RAD_HIP_FOUND)
    enable_language(HIP)
  endif()
  rad_plugin_defaults()
  set(KTQ_BUILD_TESTS OFF)
else()
  set(KTQ_BUILD_TESTS ${RAD_BUILD_TESTS})
endif()
if(BRL_IN_TREE)
  set(CMAKE_INSTALL_DEFAULT_COMPONENT_NAME brl-ktq)
  set(RAD_PLUGIN_INSTALL_HOME "${CMAKE_INSTALL_DATADIR}/radiance-ktq")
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
include("${CMAKE_CURRENT_LIST_DIR}/sdk.cmake")
brl_ktq_headers()

add_library(ktq_import_c OBJECT
  ${KTQ_OOT_ROOT}/common/ktqimport/common/ktq_hpack.c
  ${KTQ_OOT_ROOT}/common/ktqimport/common/ktq_decode.c
  ${KTQ_OOT_ROOT}/common/ktqimport/common/ktqi_decode.c)
set_target_properties(ktq_import_c PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  C_STANDARD 99
  C_STANDARD_REQUIRED ON)
target_compile_options(ktq_import_c PRIVATE -ffp-contract=off)
target_link_libraries(ktq_import_c PUBLIC ktq_import_headers)

# 2. keptn's shared architecture helpers (common/ktq_arch/, the layer his root CMakeLists.txt calls
#    ktq_arch_common) and his host test headers (common/tests/). Defined before plugins/ktqi, whose
#    ktqi_moe_cohort_arch_test links both when they exist (as his root CMakeLists.txt orders them).
#    keptn's PP2xTP2 shm relay left his main at ktq-2.11.0-r0.7.0 (archived to his exp/pp2xtp2
#    branch), so the KTQ_ENABLE_PP2XTP2 switch and its relay test are gone here too.
add_library(ktq_test_headers INTERFACE)
target_include_directories(ktq_test_headers INTERFACE ${KTQ_OOT_ROOT}/common/tests)
target_link_libraries(ktq_test_headers INTERFACE radiance::abi)

# 3. The kernel plugin and its host and device tests, by keptn's own rules.
add_subdirectory(plugins/ktqi)
# Brilliance: a reproducible ktqi.dll. keptn's rules put the build id (`git describe` of this tree, so
# Brilliance's commit) into rad_plugin_info's description. lld-link's tail-merged string table places
# literals by their content, so a new id moved the strings beside it and the pointers to them (762
# bytes of .rdata between two ids of one length), and every link wrote a new time stamp. Without tail
# merging the strings keep their places, and /Brepro writes a hash of the image for the stamps: two
# builds of the same source are then the same bytes, and two commits differ only in the id's own
# bytes and that hash. The code and the ops are untouched.
if(WIN32 AND TARGET ktqi)
  target_link_options(ktqi PRIVATE "LINKER:/opt:nolldtailmerge" "LINKER:/Brepro")
endif()

# 4. keptn's Qwen4 KTQ architecture plugin (hy4ktq-042, K1): `qwen4_ktq` (claims qwen4exp, qwen4moe and
#    qwen4, each at quant `ktq` and `exl3`), and his Bailing one (`bailing_ktq`, Ling). Load them with
#    `kernels: libr4d,libavx,ktqi,spechub`; libr4d_qwen4moe and libr4d_qwen4_prefill (his delta
#    kernels) are not built here.
# Claim tests load plugins through the executable's exported stubs. On Windows only
# metadata-only probes are wired here. ENABLE_EXPORTS would request the full host ABI.
function(ktq_add_claim_test target source)
  cmake_parse_arguments(C "META_ONLY" "" "PLUGIN_TARGETS" ${ARGN})
  if(WIN32 AND NOT C_META_ONLY)
    return()
  endif()
  add_executable(${target} ${source} ${KTQ_OOT_ROOT}/common/tests/oot_claim_stubs.cpp)
  if(WIN32)
    target_link_options(${target} PRIVATE
      "LINKER:/EXPORT:rad_meta_geti" "LINKER:/EXPORT:rad_meta_getf" "LINKER:/EXPORT:rad_meta_gets")
  else()
    set_target_properties(${target} PROPERTIES ENABLE_EXPORTS ON)
  endif()
  target_include_directories(${target} PRIVATE ${KTQ_OOT_ROOT}/common/tests)
  target_link_libraries(${target} PRIVATE radiance::abi ${CMAKE_DL_LIBS})
  set(_files "")
  foreach(_pt IN LISTS C_PLUGIN_TARGETS)
    list(APPEND _files $<TARGET_FILE:${_pt}>)
    add_dependencies(${target} ${_pt})
  endforeach()
  add_test(NAME ${target} COMMAND ${target} ${_files})
  set_tests_properties(${target} PROPERTIES LABELS "host;unit;fast")
endfunction()

add_subdirectory(plugins/qwen4_ktq)
add_subdirectory(plugins/gemma4_ktq)
add_subdirectory(plugins/nemotron35_embed_ktq)
add_subdirectory(plugins/bailing_ktq)
add_subdirectory(plugins/nemochonk_ktq)
add_subdirectory(plugins/libr4d_nemochonk)
add_subdirectory(plugins/libr4d_heph)
# 4b. keptn's Bailing / Ling delta kernels (`libr4d_bailing`: chained group-limited sigmoid router +
#    scatter, `router_sigmoid_group_topk_scatter`), used by bailing_ktq through common/ktq_arch.
add_subdirectory(plugins/libr4d_bailing)
# Packed Hy4.1 uses a separate architecture claim beside the stock Hy4 plugin.
add_subdirectory(plugins/hyv4flash_ktq)
add_subdirectory(plugins/libr4d_hy4flash)
# 5. keptn's Muse Glimmer 1.0 / 1.5 dense KTQ architecture plugin (`museglimmer_ktq`, claims
#    museglimmer at quant `ktq`) and its gfx12 delta kernels (`libr4d_museglimmer`: QK-norm/RoPE/KV,
#    the sigmoid gate, sandwich norms and the TP2 all-reduce sandwich with its host-mailbox twins, which
#    Windows' p2p-off TP2 uses). Its ops are its own names, so automatic discovery may load it.
add_subdirectory(plugins/museglimmer_ktq)
add_subdirectory(plugins/libr4d_museglimmer)
# 6. Brilliance: the process-per-card sections of the all-reduces above are as large as their kernels index.
if(KTQ_BUILD_TESTS)
  add_executable(ktq_section_sizes_test ${KTQ_OOT_ROOT}/common/tests/ktq_section_sizes_test.cpp)
  add_test(NAME ktq_section_sizes_test COMMAND ktq_section_sizes_test ${KTQ_OOT_ROOT}/plugins)
  set_tests_properties(ktq_section_sizes_test PROPERTIES LABELS "host;unit;fast")
endif()
