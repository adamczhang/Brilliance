# plugins/qwen4_ktq/CMakeLists.txt -- Qwen4-Exp, Qwen4-MoE, and Qwen4 dense KTQ multi-claim plugin (ABI 49).

if(RADIANCE_INCLUDE_DIR)
  set(qwen4_ple_dir "${RADIANCE_INCLUDE_DIR}/arch/qwen4exp_fp8")
else()
  set(qwen4_ple_dir "${CMAKE_SOURCE_DIR}/arch/qwen4exp_fp8")
endif()

rad_add_plugin(qwen4_ktq architectures
  SOURCES qwen4_ktq_plugin.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${qwen4_ple_dir}
  LIBS ktq_arch_common
)

if(KTQ_BUILD_TESTS)
  add_executable(qwen4_ktq_test tests/qwen4_ktq_test.cpp)
  target_include_directories(qwen4_ktq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${qwen4_ple_dir})
  target_link_libraries(qwen4_ktq_test PRIVATE ktq_arch_common ktq_test_headers)
  add_test(NAME qwen4_ktq_test COMMAND qwen4_ktq_test)
  set_tests_properties(qwen4_ktq_test PROPERTIES LABELS "host;unit;fast")

  ktq_add_claim_test(qwen4_ktq_claim_test tests/qwen4_ktq_claim_test.cpp
    PLUGIN_TARGETS qwen4_ktq)
endif()
