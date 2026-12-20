# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# plugins/nemochonk_ktq/CMakeLists.txt -- NemoChonk (Mistral Large 5) KTQ architecture plugin (ABI 52).

rad_add_plugin(nemochonk_ktq architectures
  SOURCES nemochonk_ktq.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS ktq_arch_common
)

if(KTQ_BUILD_TESTS)
  add_executable(nemochonk_ktq_test
    tests/nemochonk_ktq_test.cpp
  )
  target_include_directories(nemochonk_ktq_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_link_libraries(nemochonk_ktq_test PRIVATE ktq_arch_common ktq_test_headers)
  add_test(NAME nemochonk_ktq_test COMMAND nemochonk_ktq_test)
  set_tests_properties(nemochonk_ktq_test PROPERTIES LABELS "host;unit;fast")

  ktq_add_claim_test(nemochonk_ktq_claim_test tests/nemochonk_ktq_claim_test.cpp
    PLUGIN_TARGETS nemochonk_ktq)
endif()
