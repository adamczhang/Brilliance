# Device-only companion to the shared RDNA4 kernels. The common headers come
# from this source tree even when building against an installed SDK.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(pearce_r4d LANGUAGES CXX)
  find_package(radiance REQUIRED)
  if(RAD_HIP_FOUND)
    enable_language(HIP)
  endif()
  rad_plugin_defaults()
endif()

if(RAD_HIP_FOUND)
  rad_plugin_gpu_targets(PEARCE_R4D_TARGETS "^gfx120[01](:|$)")
endif()
if(NOT RAD_HIP_FOUND OR NOT PEARCE_R4D_TARGETS)
  message(STATUS "pearce_r4d skipped (requires HIP and gfx1200 or gfx1201)")
  return()
endif()

string(JOIN " " PEARCE_R4D_BUILD_TARGET ${PEARCE_R4D_TARGETS})
rad_add_plugin(pearce_r4d kernels
  SOURCES r4d_rows.cpp
  HIP_SOURCES ../../../libr4d/r4d_ds41_elem.hip
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
           ${CMAKE_CURRENT_SOURCE_DIR}/../../../libr4d
           ${CMAKE_CURRENT_SOURCE_DIR}/../../../kernelcommon
  GPU_TARGETS ${PEARCE_R4D_TARGETS})
set_target_properties(pearce_r4d PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)

# Give the shared r4d_emit.h recorder its own storage and symbol names in this DLL.
target_compile_definitions(pearce_r4d PRIVATE
  BRL_PEARCE_PREFILL=1
  PEARCE_R4D_BUILD_TARGET="${PEARCE_R4D_BUILD_TARGET}"
  r4d_dispatch_log=pearce_r4d_dispatch_log
  r4d_dispatch_cap=pearce_r4d_dispatch_cap
  r4d_dispatch_n=pearce_r4d_dispatch_n)
