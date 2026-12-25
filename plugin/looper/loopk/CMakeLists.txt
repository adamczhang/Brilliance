# loopk -- the looped qwen4exp adapter's own ops (docs/LOOP.md), a kernel plugin beside libr4d.
#
# The original loop ops also have host reference rows. HC-Cascade v4 is a gfx12 path. Where a deployment names its kernel libraries (`kernels:`), add `loopk` to the list.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(loopk LANGUAGES CXX)
  find_package(radiance REQUIRED)
  if(RAD_HIP_FOUND)
    enable_language(HIP)
  endif()
  rad_plugin_defaults()
endif()

set(LOOPK_COMMON
    ${CMAKE_CURRENT_SOURCE_DIR}/loopk.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ref_loopk.cpp)

if(RAD_HIP_FOUND)
  rad_plugin_gpu_targets(LOOPK_GPU_TARGETS "^gfx12")
endif()
if(NOT RAD_HIP_FOUND OR NOT LOOPK_GPU_TARGETS)
  message(STATUS "loopk: no device build for gfx12 here -- only the host reference is built")
  rad_add_plugin(loopk kernels SOURCES ${LOOPK_COMMON})
  target_compile_definitions(loopk PRIVATE LOOPK_BUILD_TARGET="host")
else()
  rad_add_plugin(loopk kernels SOURCES ${LOOPK_COMMON}
                 HIP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/loopk.hip
                             ${CMAKE_CURRENT_SOURCE_DIR}/cascade_kernels.hip
                 GPU_TARGETS ${LOOPK_GPU_TARGETS})
  string(JOIN " " LOOPK_BUILD_TARGET ${LOOPK_GPU_TARGETS})
  target_compile_definitions(loopk PRIVATE LOOPK_WITH_DEVICE=1 LOOPK_BUILD_TARGET="${LOOPK_BUILD_TARGET}")
endif()

# The host reference rounds as the device does: no FMA contraction.
target_compile_options(loopk PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
