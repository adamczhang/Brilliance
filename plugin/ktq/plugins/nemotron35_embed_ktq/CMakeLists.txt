# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# plugins/nemotron35_embed_ktq/CMakeLists.txt -- Nemotron-3.5-Embed/Rerank (mistral3) KTQ architecture plugin (ABI 54).

rad_add_plugin(nemotron35_embed_ktq architectures
  SOURCES nemotron35_embed_ktq.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS ktq_arch_common
)

if(KTQ_BUILD_TESTS)
  add_executable(nemotron35_embed_ktq_test tests/nemotron35_embed_ktq_test.cpp)
  target_include_directories(nemotron35_embed_ktq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(nemotron35_embed_ktq_test PRIVATE ktq_arch_common ktq_test_headers)
  add_test(NAME nemotron35_embed_ktq_test COMMAND nemotron35_embed_ktq_test)
  set_tests_properties(nemotron35_embed_ktq_test PROPERTIES LABELS "host;unit;fast")

  ktq_add_claim_test(nemotron35_embed_ktq_claim_test tests/nemotron35_embed_ktq_claim_test.cpp
    META_ONLY PLUGIN_TARGETS nemotron35_embed_ktq)
endif()
