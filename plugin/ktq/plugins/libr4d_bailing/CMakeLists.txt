# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# libr4d_bailing -- RDNA 4 (gfx1201) OOT delta kernel plugin for Bailing / Ling models.
# Modified for Brilliance on Windows: the schema probe module is not built on Windows; the GPU test has no timeout.
#
# Built in radiance-ktq, or standalone against an installed Radiance ABI 54 SDK:
#   cmake -S plugins/libr4d_bailing -B build -DCMAKE_PREFIX_PATH=<radiance prefix>
set(R4D_BUILD_HIP OFF)
set(R4D_GPU_TARGETS "")

if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.24)
  project(libr4d_bailing LANGUAGES CXX)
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
        "libr4d_bailing: RDNA 4 (gfx12xx) target not found; building host tests only")
    endif()
  endif()
else()
  set(R4D_BUILD_HIP ${KTQ_OOT_HIP})
  set(R4D_GPU_TARGETS "${KTQ_OOT_GFX12_TARGETS}")
endif()

find_library(R4D_BAILING_LIBM m)

if(KTQ_BUILD_TESTS)
  add_executable(libr4d_bailing_host_test
    tests/libr4d_bailing_host_test.cpp
    r4d_rows.cpp
    r4d_shapes.cpp
  )
  target_include_directories(libr4d_bailing_host_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common)
  if(TARGET ktq_test_headers)
    target_link_libraries(libr4d_bailing_host_test PRIVATE ktq_test_headers)
  else()
    target_include_directories(libr4d_bailing_host_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
    target_link_libraries(libr4d_bailing_host_test PRIVATE radiance::abi)
  endif()
  if(R4D_BAILING_LIBM)
    target_link_libraries(libr4d_bailing_host_test PRIVATE ${R4D_BAILING_LIBM})
  endif()
  add_test(NAME libr4d_bailing_host_test COMMAND libr4d_bailing_host_test)
  set_tests_properties(libr4d_bailing_host_test PROPERTIES LABELS "host;unit;fast")

  if(NOT WIN32)
    add_library(libr4d_bailing_schema_probe MODULE
      tests/libr4d_bailing_schema_probe.cpp
      r4d_rows.cpp
      r4d_shapes.cpp
    )
    set_target_properties(libr4d_bailing_schema_probe PROPERTIES PREFIX "")
    target_include_directories(libr4d_bailing_schema_probe PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common)
    target_link_libraries(libr4d_bailing_schema_probe PRIVATE radiance::abi)
    if(R4D_BAILING_LIBM)
      target_link_libraries(libr4d_bailing_schema_probe PRIVATE ${R4D_BAILING_LIBM})
    endif()
  endif()
endif()

if(R4D_BUILD_HIP)
  set(R4D_UNITS
    r4d_router_group_scatter
    r4d_router_group_gemm_scatter
  )
  set(R4D_SRC "")
  foreach(unit ${R4D_UNITS})
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/${unit}.hip")
    if(NOT EXISTS "${src}")
      message(FATAL_ERROR "libr4d_bailing unit ${unit}.hip is missing from ${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    list(APPEND R4D_SRC "${src}")
  endforeach()

  rad_add_plugin(libr4d_bailing kernels
    SOURCES     r4d_rows.cpp r4d_shapes.cpp
    HIP_SOURCES ${R4D_SRC}
    GPU_TARGETS ${R4D_GPU_TARGETS}
    INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR}
                ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
                ${CMAKE_CURRENT_SOURCE_DIR}/../../common
  )
  set_target_properties(libr4d_bailing PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  string(JOIN " " KTQ_BUILD_TARGET ${R4D_GPU_TARGETS})
  target_compile_definitions(libr4d_bailing PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:KTQ_BUILD_TARGET=\"${KTQ_BUILD_TARGET}\">")
  if(NOT COMMAND ktq_add_binary_ident AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/../../cmake/KtqOotHelpers.cmake")
    include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/KtqOotHelpers.cmake")
  endif()
  if(COMMAND ktq_add_binary_ident)
    ktq_add_binary_ident(libr4d_bailing)
  endif()
  if(R4D_BAILING_LIBM)
    target_link_libraries(libr4d_bailing PRIVATE ${R4D_BAILING_LIBM})
  endif()

  if(KTQ_BUILD_TESTS)
    add_executable(libr4d_bailing_claim_test tests/libr4d_bailing_claim_test.cpp)
    target_include_directories(libr4d_bailing_claim_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common)
    if(TARGET ktq_test_headers)
      target_link_libraries(libr4d_bailing_claim_test PRIVATE ktq_test_headers ${CMAKE_DL_LIBS})
    else()
      target_include_directories(libr4d_bailing_claim_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
      target_link_libraries(libr4d_bailing_claim_test PRIVATE radiance::abi ${CMAKE_DL_LIBS})
    endif()
    add_test(NAME libr4d_bailing_claim_test
      COMMAND libr4d_bailing_claim_test $<TARGET_FILE:libr4d_bailing>)
    set_tests_properties(libr4d_bailing_claim_test PROPERTIES LABELS "host;unit;fast")

    add_executable(libr4d_bailing_gpu_test tests/libr4d_bailing_gpu_test.hip)
    set_source_files_properties(tests/libr4d_bailing_gpu_test.hip PROPERTIES LANGUAGE HIP)
    target_include_directories(libr4d_bailing_gpu_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common)
    if(TARGET ktq_test_headers)
      target_link_libraries(libr4d_bailing_gpu_test PRIVATE ktq_test_headers ${CMAKE_DL_LIBS})
    else()
      target_include_directories(libr4d_bailing_gpu_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
      target_link_libraries(libr4d_bailing_gpu_test PRIVATE radiance::abi ${CMAKE_DL_LIBS})
    endif()
    set_target_properties(libr4d_bailing_gpu_test PROPERTIES
      HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
      HIP_ARCHITECTURES "${R4D_GPU_TARGETS}")
    add_test(NAME libr4d_bailing_gpu_test
      COMMAND libr4d_bailing_gpu_test $<TARGET_FILE:libr4d_bailing>)
    # Brilliance: no ctest timeout on a GPU test; a timeout ends the process by force, which the project's no-kill rule forbids.
    set_tests_properties(libr4d_bailing_gpu_test PROPERTIES
      LABELS "gpu" RESOURCE_LOCK card TIMEOUT 0)
  endif()
endif()
