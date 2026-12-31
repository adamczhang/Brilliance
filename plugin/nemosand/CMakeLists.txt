# NemoSand M4-Sparse. See LICENSE.NemoSand and UPSTREAM.md.
# Built in the tree, or on its own against an installed radiance (tests/oot_plugins.sh builds every
# bundled plugin that way). The architecture is generated from the KTQ bundle's NemoChonk source, so
# the bundle is read from its place beside this directory either way.
include("${CMAKE_CURRENT_LIST_DIR}/../ktq/sdk.cmake")
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.24)
  project(nemosand LANGUAGES C CXX)
  find_package(radiance 54 CONFIG REQUIRED)
  if(RAD_HIP_FOUND)
    enable_language(HIP)
    rad_hip_rule_fixes()
  endif()
  rad_plugin_defaults()
endif()
brl_ktq_nemosand_source(graph)
get_filename_component(ktq "${graph}" DIRECTORY)
set(generated "${CMAKE_CURRENT_BINARY_DIR}/nemosand.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/overlay.py")
# Generated beside the real file and copied only when the content differs: every configure runs
# this, and a rewritten file with the same content would recompile the plugin on every build.
execute_process(COMMAND python -B "${CMAKE_CURRENT_SOURCE_DIR}/overlay.py"
  "${graph}" "${generated}.new" COMMAND_ERROR_IS_FATAL ANY)
file(COPY_FILE "${generated}.new" "${generated}" ONLY_IF_DIFFERENT)
rad_add_plugin(nemosand architectures SOURCES "${generated}" INCLUDES "${ktq}" LIBS ktq_arch_common)
if(RAD_HIP_FOUND)
  rad_plugin_gpu_targets(sand_targets "^gfx120[01](:|$)")
  if(sand_targets)
    rad_add_plugin(sand_mem kernels SOURCES shim.cpp HIP_SOURCES sand_gpu.hip GPU_TARGETS ${sand_targets})
    string(JOIN " " sand_build ${sand_targets})
    target_compile_definitions(sand_mem PRIVATE SAND_TARGETS="${sand_build}")
    set_target_properties(sand_mem PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
    if(BRL_IN_TREE)   # the engine's own part; an installed radiance already holds it
      target_sources(brl_engine PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/sand.cpp")
      # shim.cpp resolves these on the process executable, like the host ABI.
      set_property(TARGET brl_engine APPEND PROPERTY BRL_FORWARD_EXPORTS
                   brl_sand_open brl_sand_close brl_sand_launch)
    endif()
  endif()
endif()
if(BRL_IN_TREE)
  add_executable(sand_check EXCLUDE_FROM_ALL sand.cpp)
  target_compile_definitions(sand_check PRIVATE SAND_CHECK=1)
  target_link_libraries(sand_check PRIVATE rad_core)
  if(RAD_BUILD_TESTS)
    enable_testing()
    add_executable(nemosand_test tests/nemosand_test.cpp)
    target_include_directories(nemosand_test PRIVATE "${CMAKE_SOURCE_DIR}/tests")
    target_link_libraries(nemosand_test PRIVATE rad_core)
    add_test(NAME nemosand_test COMMAND nemosand_test)
    set_tests_properties(nemosand_test PROPERTIES LABELS unit SKIP_RETURN_CODE 77 TIMEOUT 120
      ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;BRILLIANCE_DEVICE=host;RAD_TEST_STRICT=1;RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp")
  endif()
endif()
