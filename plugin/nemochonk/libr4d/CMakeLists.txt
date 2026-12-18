# Device-only companion to the shared RDNA4 kernels. The common headers come
# from this source tree even when building against an installed SDK.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(nano_r4d LANGUAGES CXX)
  find_package(radiance REQUIRED)
  if(RAD_HIP_FOUND)
    enable_language(HIP)
  endif()
  rad_plugin_defaults()
endif()

if(RAD_HIP_FOUND)
  rad_plugin_gpu_targets(NANO_R4D_TARGETS "^gfx120[01](:|$)")
endif()
if(NOT RAD_HIP_FOUND OR NOT NANO_R4D_TARGETS)
  message(STATUS "nano_r4d skipped (requires HIP and gfx1200 or gfx1201)")
  return()
endif()

string(JOIN " " NANO_R4D_BUILD_TARGET ${NANO_R4D_TARGETS})
rad_add_plugin(nano_r4d kernels
  SOURCES r4d_rows.cpp
  HIP_SOURCES r4d_gdp.hip
              r4d_nemochonk_elem_bf16.hip
              r4d_ernie_dsa.hip
              r4d_attn_mqa_sparse_h256.hip
              r4d_quant_pow2_e4m3.hip
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/../../../libr4d
           ${CMAKE_CURRENT_SOURCE_DIR}/../../../kernelcommon
  GPU_TARGETS ${NANO_R4D_TARGETS})
set_target_properties(nano_r4d PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)

# Give the shared r4d_emit.h recorder its own storage and symbol names in this DLL.
target_compile_definitions(nano_r4d PRIVATE
  NANO_R4D_BUILD_TARGET="${NANO_R4D_BUILD_TARGET}"
  r4d_dispatch_log=nano_r4d_dispatch_log
  r4d_dispatch_cap=nano_r4d_dispatch_cap
  r4d_dispatch_n=nano_r4d_dispatch_n)
