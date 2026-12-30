# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# libr4d_hy4flash -- RDNA 4 (gfx12xx) OOT delta kernel library for Hy4-flash.
#
# Stock Radiance v2.14.0 libr4d.so, libgeneric.so, and libavx.so serve baseline Hy4-flash ops.
# Brilliance Windows trim: 5 HIP units serving 5 op schemas (dsa_query_i8, hy4_kv_store,
# kv_store_streamed, hy4_qsa_select, cast_row_topk) at R4D_PRIO_ONLY (50). The upstream r0.7.9
# AR/dfly/mla/quant_act_fp8/ihc units and their 5 new headers are not built here; stock libr4d
# provides all reductions and the other ABI 54 rows.
set(R4D_BUILD_HIP OFF)
set(R4D_GPU_TARGETS "")

if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.24)
  project(libr4d_hy4flash LANGUAGES CXX)
  find_package(radiance 54 REQUIRED)
  rad_plugin_defaults()

  option(KTQ_BUILD_TESTS "Build host and device unit tests" ON)
  option(KTQ_BUILD_HIP "Build HIP device kernels when ROCm gfx12 is available" ON)
  if(KTQ_BUILD_TESTS)
    enable_testing()
  endif()

  if(KTQ_BUILD_HIP AND RAD_HIP_FOUND AND NOT (DEFINED RAD_WITH_HIP AND RAD_WITH_HIP STREQUAL "OFF"))
    rad_plugin_gpu_targets(R4D_GPU_TARGETS "^gfx12")
    if(NOT R4D_GPU_TARGETS AND DEFINED CMAKE_HIP_ARCHITECTURES AND CMAKE_HIP_ARCHITECTURES)
      foreach(_arch IN LISTS CMAKE_HIP_ARCHITECTURES)
        if(_arch MATCHES "^gfx12")
          list(APPEND R4D_GPU_TARGETS "${_arch}")
        endif()
      endforeach()
    endif()
    if(R4D_GPU_TARGETS)
      set(CMAKE_HIP_ARCHITECTURES "${R4D_GPU_TARGETS}")
      enable_language(HIP)
      rad_hip_rule_fixes()
      set(R4D_BUILD_HIP ON)
    else()
      message(STATUS
        "libr4d_hy4flash: RDNA 4 (gfx12xx) target not found; building host tests only")
    endif()
  endif()
else()
  set(R4D_BUILD_HIP ${KTQ_OOT_HIP})
  set(R4D_GPU_TARGETS "${KTQ_OOT_GFX12_TARGETS}")
endif()

if(KTQ_BUILD_TESTS)
  add_library(libr4d_hy4flash_schema_probe MODULE
    tests/libr4d_hy4flash_schema_probe.cpp
    r4d_rows.cpp
    r4d_shapes.cpp
  )
  set_target_properties(libr4d_hy4flash_schema_probe PROPERTIES PREFIX "")
  target_include_directories(libr4d_hy4flash_schema_probe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common)
  target_link_libraries(libr4d_hy4flash_schema_probe PRIVATE radiance::abi)

  add_executable(libr4d_hy4flash_host_test
    tests/libr4d_hy4flash_host_test.cpp
    r4d_rows.cpp
    r4d_shapes.cpp
  )
  target_include_directories(libr4d_hy4flash_host_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common)
  if(TARGET ktq_test_headers)
    target_link_libraries(libr4d_hy4flash_host_test PRIVATE ktq_test_headers)
  else()
    target_include_directories(libr4d_hy4flash_host_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
    target_link_libraries(libr4d_hy4flash_host_test PRIVATE radiance::abi)
  endif()
  add_test(NAME libr4d_hy4flash_host_test COMMAND libr4d_hy4flash_host_test)
  set_tests_properties(libr4d_hy4flash_host_test PROPERTIES LABELS "host;unit;fast")
endif()

if(R4D_BUILD_HIP)
  set(R4D_UNITS
    # 16-head / INT8 DSA indexer
    "r4d_dsa|"
    # Hy4 i8 latent KV store, streamed store, MLA row front
    "r4d_model_bf16|"
    # Hy4 QSA sparse page select with own-block append
    "r4d_qsa_select_bf16|"
    # Cast + row_topk + keyed buffer helper
    "r4d_rowtopk_bf16|"
    "r4d_keyed|"
  )

  set(R4D_SRC "")
  foreach(u ${R4D_UNITS})
    string(REPLACE "|" ";" parts "${u}")
    list(GET parts 0 unit)
    list(LENGTH parts n)
    set(extra "")
    if(n GREATER 1)
      list(GET parts 1 extra)
    endif()
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/${unit}.hip")
    if(NOT EXISTS "${src}")
      message(FATAL_ERROR "libr4d_hy4flash unit ${unit}.hip is missing from ${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    if(extra)
      set_source_files_properties("${src}" PROPERTIES COMPILE_OPTIONS "${extra}")
    endif()
    list(APPEND R4D_SRC "${src}")
  endforeach()

  find_package(Threads REQUIRED)

  set(R4D_DECLARATION r4d_rows.cpp r4d_shapes.cpp)

  rad_add_plugin(libr4d_hy4flash kernels
    SOURCES     ${R4D_DECLARATION}
    HIP_SOURCES ${R4D_SRC}
    GPU_TARGETS ${R4D_GPU_TARGETS}
    INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR}
                ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
                ${CMAKE_CURRENT_SOURCE_DIR}/../../common
    LIBS        Threads::Threads)

  set_target_properties(libr4d_hy4flash PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  string(JOIN " " KTQ_BUILD_TARGET ${R4D_GPU_TARGETS})
  target_compile_definitions(libr4d_hy4flash PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:KTQ_BUILD_TARGET=\"${KTQ_BUILD_TARGET}\">")
  if(NOT COMMAND ktq_add_binary_ident AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/../../cmake/KtqOotHelpers.cmake")
    include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/KtqOotHelpers.cmake")
  endif()
  if(COMMAND ktq_add_binary_ident)
    ktq_add_binary_ident(libr4d_hy4flash)
  endif()

  if(KTQ_BUILD_TESTS)
    add_executable(libr4d_hy4flash_claim_test tests/libr4d_hy4flash_claim_test.cpp)
    target_include_directories(libr4d_hy4flash_claim_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common)
    if(TARGET ktq_test_headers)
      target_link_libraries(libr4d_hy4flash_claim_test PRIVATE ktq_test_headers ${CMAKE_DL_LIBS})
    else()
      target_include_directories(libr4d_hy4flash_claim_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
      target_link_libraries(libr4d_hy4flash_claim_test PRIVATE radiance::abi ${CMAKE_DL_LIBS})
    endif()
    add_test(NAME libr4d_hy4flash_claim_test
      COMMAND libr4d_hy4flash_claim_test $<TARGET_FILE:libr4d_hy4flash>)
    set_tests_properties(libr4d_hy4flash_claim_test PROPERTIES LABELS "host;unit;fast")

    add_executable(libr4d_hy4flash_gpu_test tests/libr4d_hy4flash_gpu_test.hip)
    set_source_files_properties(tests/libr4d_hy4flash_gpu_test.hip PROPERTIES LANGUAGE HIP)
    target_include_directories(libr4d_hy4flash_gpu_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common)
    if(TARGET ktq_test_headers)
      target_link_libraries(libr4d_hy4flash_gpu_test PRIVATE ktq_test_headers ${CMAKE_DL_LIBS})
    else()
      target_include_directories(libr4d_hy4flash_gpu_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
      target_link_libraries(libr4d_hy4flash_gpu_test PRIVATE radiance::abi ${CMAKE_DL_LIBS})
    endif()
    set_target_properties(libr4d_hy4flash_gpu_test PROPERTIES
      HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
      HIP_ARCHITECTURES "${R4D_GPU_TARGETS}")
    add_test(NAME libr4d_hy4flash_gpu_test
      COMMAND libr4d_hy4flash_gpu_test $<TARGET_FILE:libr4d_hy4flash>)
    set_tests_properties(libr4d_hy4flash_gpu_test PROPERTIES
      LABELS "gpu" RESOURCE_LOCK card TIMEOUT 0)
  endif()
endif()
