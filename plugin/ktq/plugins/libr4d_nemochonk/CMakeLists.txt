# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 C_Tamas
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# Brilliance Windows port of radiance-ktq ktq-2.14.0-r0.7.15. Build independently with
# the installed ABI 54 SDK or as a subdirectory of plugin/ktq.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.24)
  project(libr4d_nemochonk LANGUAGES CXX)
  find_package(radiance 54 CONFIG REQUIRED)
  rad_plugin_defaults()
  option(KTQ_BUILD_TESTS "Build NemoChonk DLL and device correctness tests" OFF)
  if(KTQ_BUILD_TESTS)
    enable_testing()
  endif()
endif()

if(WIN32 AND RAD_HIP_FOUND)
  rad_plugin_gpu_targets(KTQ_NEMO_TARGETS "^gfx120[01](:|$)")
endif()
if(NOT WIN32 OR NOT RAD_HIP_FOUND OR NOT KTQ_NEMO_TARGETS)
  message(STATUS "libr4d_nemochonk skipped (requires Windows HIP and gfx1200 or gfx1201)")
  return()
endif()
if(PROJECT_IS_TOP_LEVEL AND CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  set(CMAKE_HIP_ARCHITECTURES "${KTQ_NEMO_TARGETS}")
  enable_language(HIP)
  rad_hip_rule_fixes()
endif()

string(JOIN " " KTQ_NEMO_BUILD_TARGET ${KTQ_NEMO_TARGETS})
rad_add_plugin(libr4d_nemochonk kernels
  SOURCES r4d_rows.cpp r4d_shapes.cpp
  HIP_SOURCES r4d_gemm_f32_wmma.hip
              r4d_mqa_sparse_pair_h256.hip
              r4d_gdp_post_i8g.hip
              r4d_relu2_quant.hip
              r4d_wres_fused.hip
              r4d_ar_wres_write.hip
              r4d_ar_wres_wht6.hip
              r4d_ar_wres_nrank.hip
              r4d_ar_wres_wht6_nrank.hip
              r4d_dsa_score_prefill.hip
              r4d_router_sigmoid_fused.hip
              r4d_gdp_update_rsplit.hip
              r4d_gdp_chunk_nemo.hip
              r4d_layernorm_bf16.hip
              r4d_draft_ids_remap.hip
              r4d_sdsa_fused.hip
              r4d_moe_mxfp4_decode.hip
              r4d_ple_conv_w4_bf16.hip
              r4d_mtp_fused.hip
              r4d_upstream_tamas.hip
              r4d_gemm_i8a8_nemo.hip
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
  GPU_TARGETS ${KTQ_NEMO_TARGETS})
target_compile_definitions(libr4d_nemochonk PRIVATE KTQ_NEMO_BUILD_TARGET="${KTQ_NEMO_BUILD_TARGET}")
set_target_properties(libr4d_nemochonk PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)

if(KTQ_BUILD_TESTS)
  add_executable(r4d_gdp_scratch_test tests/r4d_gdp_scratch_test.cpp)
  target_include_directories(r4d_gdp_scratch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME r4d_gdp_scratch_test COMMAND r4d_gdp_scratch_test)
  set_tests_properties(r4d_gdp_scratch_test PROPERTIES LABELS "host;unit;fast")

  add_executable(libr4d_nemochonk_claim_test tests/libr4d_nemochonk_claim_test.cpp)
  add_executable(libr4d_nemochonk_gpu_test tests/libr4d_nemochonk_gpu_test.hip)
  set_source_files_properties(tests/libr4d_nemochonk_gpu_test.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(libr4d_nemochonk_gpu_test PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  rad_hipify(libr4d_nemochonk_gpu_test ${KTQ_NEMO_TARGETS})
  foreach(t IN ITEMS libr4d_nemochonk_claim_test libr4d_nemochonk_gpu_test)
    target_include_directories(${t} PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
    target_link_libraries(${t} PRIVATE radiance::abi)
    add_dependencies(${t} libr4d_nemochonk)
    add_test(NAME ${t} COMMAND ${t} $<TARGET_FILE:libr4d_nemochonk>)
  endforeach()
  set_tests_properties(libr4d_nemochonk_claim_test PROPERTIES LABELS "host;unit;fast")
  set_tests_properties(libr4d_nemochonk_gpu_test PROPERTIES LABELS "gpu" RESOURCE_LOCK card TIMEOUT 0)
endif()
