# Built in radiance's tree, or standalone against an installed radiance
# (`cmake -S arch/qwen4exp_fp8 -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`); see cmake/RadAddPlugin.cmake.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(qwen4exp_fp8 LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

# Brilliance: pipe_link_impl.cpp is the plugin's copy of the 2xTP2 pipeline prototype's control
# (arch/common/rad_pipe_link.h), compiled apart because it includes <windows.h>.
rad_add_plugin(qwen4exp_fp8 architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/qwen4exp_fp8.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/pipe_link_impl.cpp)
if(RAD_HOST_TUNE_ARCH)
  target_compile_options(qwen4exp_fp8 PRIVATE
    $<$<COMPILE_LANGUAGE:C,CXX>:-march=${RAD_HOST_TUNE_ARCH}>
    $<$<COMPILE_LANGUAGE:C,CXX>:-mtune=${RAD_HOST_TUNE_ARCH}>)
endif()
