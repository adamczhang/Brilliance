# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# plugins/hyv4flash_ktq/CMakeLists.txt -- Tencent Hy4-flash KTQ architecture plugin.

rad_add_plugin(hyv4flash_ktq architectures
  SOURCES hyv4flash.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS ktq_arch_common ${CMAKE_DL_LIBS}
)

if(KTQ_BUILD_TESTS)
  add_executable(hyv4flash_ktq_test tests/hyv4flash_test.cpp)
  target_compile_definitions(hyv4flash_ktq_test PRIVATE KTQ_TEST_HOOKS=1)
  target_include_directories(hyv4flash_ktq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(hyv4flash_ktq_test PRIVATE ktq_arch_common ktq_test_headers ${CMAKE_DL_LIBS})
  add_test(NAME hyv4flash_ktq_test COMMAND hyv4flash_ktq_test)
  set_tests_properties(hyv4flash_ktq_test PROPERTIES LABELS "host;unit;fast")

  ktq_add_claim_test(hyv4flash_ktq_claim_test tests/hyv4flash_claim_test.cpp
    PLUGIN_TARGETS hyv4flash_ktq)
endif()
