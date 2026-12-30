# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# plugins/gemma4_ktq/CMakeLists.txt -- Gemma 4 dense and MoE KTQ architecture plugin (ABI 54).

rad_add_plugin(gemma4_ktq architectures
  SOURCES gemma4_ktq.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS ktq_arch_common
)

if(KTQ_BUILD_TESTS)
  add_executable(gemma4_ktq_test tests/gemma4_ktq_test.cpp)
  target_include_directories(gemma4_ktq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(gemma4_ktq_test PRIVATE ktq_arch_common ktq_test_headers)
  add_test(NAME gemma4_ktq_test COMMAND gemma4_ktq_test)
  set_tests_properties(gemma4_ktq_test PROPERTIES LABELS "host;unit;fast")

  ktq_add_claim_test(gemma4_ktq_claim_test tests/gemma4_ktq_claim_test.cpp
    META_ONLY PLUGIN_TARGETS gemma4_ktq)

  # Token-table parity test runs when ktqi host embed objects are built in the monorepo.
  if(TARGET ktq_embed_host)
    add_executable(gemma4_ktq_embed_test
      tests/gemma4_ktq_embed_test.cpp
      $<TARGET_OBJECTS:ktq_import_c>
    )
    target_include_directories(gemma4_ktq_embed_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(gemma4_ktq_embed_test PRIVATE -ffp-contract=off)
    target_link_libraries(gemma4_ktq_embed_test PRIVATE ktq_embed_host ktq_arch_common ${CMAKE_DL_LIBS})
    if(NOT WIN32)
      target_link_libraries(gemma4_ktq_embed_test PRIVATE m)
    endif()
    if(TARGET libref)
      add_dependencies(gemma4_ktq_embed_test libref)
      add_test(NAME gemma4_ktq_embed_test COMMAND gemma4_ktq_embed_test $<TARGET_FILE:libref>)
    else()
      add_test(NAME gemma4_ktq_embed_test COMMAND gemma4_ktq_embed_test)
    endif()
    set_tests_properties(gemma4_ktq_embed_test PROPERTIES
      LABELS "host;unit;fast"
      SKIP_RETURN_CODE 77
      ENVIRONMENT "RADIANCE_HOME=${RADIANCE_HOME}"
    )
  endif()
endif()
