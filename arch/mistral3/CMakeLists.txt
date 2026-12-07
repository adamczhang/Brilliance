if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(mistral3 LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()
# Mistral Medium 3.5 ships as llama.cpp's K-quant blocks (bartowski's Q4_K_M GGUF;
# arch/common/rad_ggml.h): the plugin names a weight's block type through libquant's one definition
# of each type's encoding, compiled from its sources as libref compiles them. Out of tree, where
# libquant's sources are not beside the plugin, it names no type and serves only bf16 containers.
set(M3_SRC ${CMAKE_CURRENT_SOURCE_DIR}/mistral3.cpp)
set(M3_GGML_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../libquant)
if(EXISTS ${M3_GGML_DIR}/lq_ggml_planes.cpp)
  list(APPEND M3_SRC ${M3_GGML_DIR}/lq_ggml_planes.cpp ${M3_GGML_DIR}/lq_ggml_tables.cpp)
  set(M3_HAVE_GGML ON)
endif()
rad_add_plugin(mistral3 architectures SOURCES ${M3_SRC})
if(M3_HAVE_GGML)
  target_compile_definitions(mistral3 PRIVATE RAD_ARCH_HAVE_GGML=1)
  target_include_directories(mistral3 PRIVATE ${M3_GGML_DIR})
endif()
