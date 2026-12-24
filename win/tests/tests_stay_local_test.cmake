# No test of this tree asks the real Hugging Face, and none writes into a machine's model store
# (brl_keep_tests_local, win/cmake/BrillianceTests.cmake). This process reads the two variables ctest gave
# it, as every other test's process gets them, then asks ctest for the environment of each test of the build.
#   -DBUILD=<build tree> -DCTEST=<ctest>
set(cache "$ENV{BRILLIANCE_HF_CACHE}")
if(NOT "$ENV{HF_ENDPOINT}" STREQUAL "http://127.0.0.1:9")
  message(FATAL_ERROR "HF_ENDPOINT is '$ENV{HF_ENDPOINT}': a test could ask a real hub")
endif()
string(FIND "${cache}" "${BUILD}/" at)
if(NOT at EQUAL 0)
  message(FATAL_ERROR "BRILLIANCE_HF_CACHE is '${cache}', outside the build tree ${BUILD}")
endif()

execute_process(COMMAND "${CTEST}" --test-dir "${BUILD}" --show-only=json-v1
                OUTPUT_VARIABLE listing ERROR_VARIABLE said RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "ctest did not list the tests (${rc}): ${said}")
endif()
# A test has at most one property ENVIRONMENT, a list with one entry a line.
string(REGEX MATCHALL "\"WORKING_DIRECTORY\"" tests "${listing}")
string(REGEX MATCHALL "\"HF_ENDPOINT=http://127\\.0\\.0\\.1:9\"" hubs "${listing}")
string(REGEX MATCHALL "\"BRILLIANCE_HF_CACHE=[^\"]*\"" caches "${listing}")
list(LENGTH tests n)
list(LENGTH hubs with_hub)
list(LENGTH caches with_cache)
if(n EQUAL 0 OR NOT with_hub EQUAL n OR NOT with_cache EQUAL n)
  # Which ones. A test's name stands before its properties, and WORKING_DIRECTORY is the last of those.
  # Brackets would keep a CMake list from splitting.
  set(without "")
  string(REGEX REPLACE "[][;]" "" text "${listing}")
  string(REGEX REPLACE "\"WORKING_DIRECTORY\"" ";" text "${text}")
  foreach(one ${text})
    if(one MATCHES "\"name\" : \"([^\"]+)\",[^\"]*\"properties\"" AND
       NOT (one MATCHES "\"HF_ENDPOINT=http://127\\.0\\.0\\.1:9\"" AND one MATCHES "\"BRILLIANCE_HF_CACHE="))
      string(REGEX MATCH "\"name\" : \"([^\"]+)\",[^\"]*\"properties\"" _ "${one}")
      string(APPEND without " ${CMAKE_MATCH_1}")
    endif()
  endforeach()
  message(FATAL_ERROR "of ${n} tests, ${with_hub} have the closed hub address and ${with_cache} a cache folder; "
                      "without both:${without}")
endif()
message(STATUS "${n} tests: every one has a closed hub address and a cache under the build tree")
