if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(solokvk LANGUAGES CXX)
  find_package(radiance REQUIRED)
  if(RAD_HIP_FOUND)
    enable_language(HIP)
  endif()
  rad_plugin_defaults()
endif()

if(RAD_HIP_FOUND)
  rad_plugin_gpu_targets(SOLOKVK_GPU_TARGETS "^gfx1100(:|$)")
endif()
if(NOT RAD_HIP_FOUND OR NOT SOLOKVK_GPU_TARGETS)
  message(STATUS "solokvk: no gfx1 device build")
  rad_add_plugin(solokvk kernels SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/solokvk_encode.cpp
                 ${CMAKE_CURRENT_SOURCE_DIR}/../solokvk_attn.cpp
                 ${CMAKE_CURRENT_SOURCE_DIR}/../solokvk_write.cpp
                 ${CMAKE_CURRENT_SOURCE_DIR}/../solokvk_attn_paged.cpp)
  target_compile_definitions(solokvk PRIVATE SOLOKVK_BUILD_TARGET="host")
else()
  rad_add_plugin(solokvk kernels SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/solokvk_encode.cpp
                 ${CMAKE_CURRENT_SOURCE_DIR}/../solokvk_attn.cpp
                 ${CMAKE_CURRENT_SOURCE_DIR}/../solokvk_write.cpp
                 ${CMAKE_CURRENT_SOURCE_DIR}/../solokvk_attn_paged.cpp
                 ${CMAKE_CURRENT_SOURCE_DIR}/../solokvk_write_paged.cpp
                 ${CMAKE_CURRENT_SOURCE_DIR}/../solokvk_attn_multi.cpp
                 ${CMAKE_CURRENT_SOURCE_DIR}/../solokvk_sel_map.cpp
                 ${CMAKE_CURRENT_SOURCE_DIR}/../solokvk_dbg.cpp
                 ${CMAKE_CURRENT_SOURCE_DIR}/../solokvk_iota.cpp
                 HIP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/solokvk_encode.hip
                             ${CMAKE_CURRENT_SOURCE_DIR}/solokvk_attn.hip
                             ${CMAKE_CURRENT_SOURCE_DIR}/solokvk_write.hip
                             ${CMAKE_CURRENT_SOURCE_DIR}/solokvk_attn_paged.hip
                             ${CMAKE_CURRENT_SOURCE_DIR}/solokvk_attn_multi.hip
                             ${CMAKE_CURRENT_SOURCE_DIR}/solokvk_write_paged.hip
                 GPU_TARGETS ${SOLOKVK_GPU_TARGETS})
  string(JOIN " " SOLOKVK_BUILD_TARGET ${SOLOKVK_GPU_TARGETS})
  target_compile_definitions(solokvk PRIVATE SOLOKVK_WITH_DEVICE=1 SOLOKVK_BUILD_TARGET="${SOLOKVK_BUILD_TARGET}")
endif()
target_include_directories(solokvk PRIVATE ${CMAKE_SOURCE_DIR}/plugin/solokv)
target_compile_options(solokvk PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
