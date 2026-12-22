# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# plugins/bailing_ktq/CMakeLists.txt -- Ling-3.0 / LingSante KTQ architecture plugin (ABI 52).

rad_add_plugin(bailing_ktq architectures
  SOURCES bailing_ktq.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS ktq_arch_common
)

if(KTQ_BUILD_TESTS)
  add_executable(bailing_ktq_test tests/bailing_ktq_test.cpp)
  target_include_directories(bailing_ktq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(bailing_ktq_test PRIVATE ktq_arch_common ktq_test_headers)
  add_test(NAME bailing_ktq_test COMMAND bailing_ktq_test)
  set_tests_properties(bailing_ktq_test PROPERTIES LABELS "host;unit;fast")

  ktq_add_claim_test(bailing_ktq_claim_test tests/bailing_ktq_claim_test.cpp
    PLUGIN_TARGETS bailing_ktq)
endif()
