# Host regression checks. No installs or automatic card runs.
if(NOT RAD_BUILD_TESTS)
  return()
endif()

set(q4g_kernel_dir "${CMAKE_CURRENT_SOURCE_DIR}/../plugins/q4g_kernels")
set(q4g_test_bin "${CMAKE_BINARY_DIR}/tests")

function(q4g_add_check target)
  add_executable(${target} ${ARGN})
  set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${q4g_test_bin}")
  target_include_directories(${target} PRIVATE "${q4g_kernel_dir}")
  target_link_libraries(${target} PRIVATE radiance::abi)
  # Match the default non-contracted multiply/add in q4g_rerank_kernel.
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(${target} PRIVATE -ffp-contract=off)
  elseif(MSVC)
    target_compile_options(${target} PRIVATE /fp:strict)
  endif()
endfunction()

q4g_add_check(q4g_rerank_ref_test rerank_ref_test.cpp)
q4g_add_check(q4g_sb2_roundtrip sb2_roundtrip.cpp)
q4g_add_check(q4g_layout_hook_test layout_hook_test.cpp
  "${q4g_kernel_dir}/q4g_layout.cpp"
  "${Q4G_LIBQUANT}/lq_ggml_planes.cpp"
  "${Q4G_LIBQUANT}/lq_ggml_tables.cpp")
target_include_directories(q4g_layout_hook_test PRIVATE "${Q4G_LIBQUANT}")

if(RAD_HIP_FOUND AND RAD_HIP_RUNTIME AND TARGET q4g_kernels AND TARGET q4g_ref)
  q4g_add_check(q4g_device_test q4g_device_test.cpp)
  set_target_properties(q4g_device_test PROPERTIES EXCLUDE_FROM_ALL TRUE)
  target_include_directories(q4g_device_test PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(q4g_device_test PRIVATE ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  # Load by absolute path with no libgeneric fallback. Leave q4g_ref in its
  # parent's test-only home, outside every production plugin search path.
  add_dependencies(q4g_device_test q4g_kernels q4g_ref)
  file(GENERATE OUTPUT "${q4g_test_bin}/q4g-plugins-$<CONFIG>.txt"
       CONTENT "$<TARGET_FILE:q4g_kernels>\n$<TARGET_FILE:q4g_ref>\n")
endif()

add_test(NAME q4g_rerank_ref_test COMMAND q4g_rerank_ref_test)
add_test(NAME q4g_sb2_roundtrip COMMAND q4g_sb2_roundtrip)
add_test(NAME q4g_layout_plain COMMAND q4g_layout_hook_test 0)
add_test(NAME q4g_layout_sb2 COMMAND q4g_layout_hook_test 1)
set_tests_properties(q4g_rerank_ref_test q4g_sb2_roundtrip q4g_layout_plain
                     q4g_layout_sb2 PROPERTIES LABELS "host;unit;fast")

# pack_blocks.cpp is a Windows program (windows.h, wmain, LoadLibraryExW): it checks the Windows
# ggufimport ABI and has nothing to build elsewhere.
if(WIN32)
q4g_add_check(q4g_pack_blocks pack_blocks.cpp)
add_dependencies(q4g_pack_blocks ggufimport)
endif()
if(WIN32 AND EXISTS "${CMAKE_SOURCE_DIR}/.toolchain/python/python.exe")
  add_test(NAME q4g_pack_windows COMMAND "${CMAKE_SOURCE_DIR}/.toolchain/python/python.exe"
           -I -B "${CMAKE_CURRENT_SOURCE_DIR}/pack_windows_test.py"
           --native $<TARGET_FILE:q4g_pack_blocks> $<TARGET_FILE:ggufimport>)
  set_tests_properties(q4g_pack_windows PROPERTIES LABELS "host;unit;fast"
    ENVIRONMENT "TEMP=${CMAKE_CURRENT_BINARY_DIR};TMP=${CMAKE_CURRENT_BINARY_DIR}")
endif()
