# libr4d_mesh: the libr4d units radiance-mesh's arch/mistrallarge5 needs, as a delta library beside it. The
# common headers and three unchanged HIP units come from this tree's libr4d (../UPSTREAM.md).
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libr4d_mesh LANGUAGES CXX)
  find_package(radiance REQUIRED)
  if(RAD_HIP_FOUND)
    enable_language(HIP)
  endif()
  rad_plugin_defaults()
endif()

if(RAD_HIP_FOUND)
  rad_plugin_gpu_targets(R4D_MESH_TARGETS "^gfx120[01](:|$)")
endif()
if(NOT RAD_HIP_FOUND OR NOT R4D_MESH_TARGETS)
  message(STATUS "libr4d_mesh skipped (requires HIP and gfx1200 or gfx1201)")
  return()
endif()

string(JOIN " " R4D_MESH_BUILD_TARGET ${R4D_MESH_TARGETS})
rad_add_plugin(libr4d_mesh kernels
  SOURCES r4d_rows.cpp
  HIP_SOURCES r4d_gdp.hip
              r4d_nemochonk_elem_bf16.hip
              ${CMAKE_CURRENT_SOURCE_DIR}/../../../libr4d/r4d_attn_mqa_sparse_h256.hip
              ${CMAKE_CURRENT_SOURCE_DIR}/../../../libr4d/r4d_quant_pow2_e4m3.hip
              ${CMAKE_CURRENT_SOURCE_DIR}/../../../libr4d/r4d_keyed.hip
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
           ${CMAKE_CURRENT_SOURCE_DIR}/../../../libr4d
           ${CMAKE_CURRENT_SOURCE_DIR}/../../../kernelcommon
  GPU_TARGETS ${R4D_MESH_TARGETS})
set_target_properties(libr4d_mesh PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)

# r4d_emit.h's recorder: this DLL's own storage and symbol names.
target_compile_definitions(libr4d_mesh PRIVATE
  R4D_BUILD_TARGET="${R4D_MESH_BUILD_TARGET}"
  r4d_dispatch_log=mesh_r4d_dispatch_log
  r4d_dispatch_cap=mesh_r4d_dispatch_cap
  r4d_dispatch_n=mesh_r4d_dispatch_n)
