cmake_minimum_required(VERSION 3.21)
project(brilliance_sdk_check LANGUAGES CXX)
find_package(radiance 52 CONFIG REQUIRED PATHS "${SDK_PREFIX}" NO_DEFAULT_PATH)
file(REAL_PATH "${SDK_PREFIX}" _prefix)
file(REAL_PATH "${radiance_DIR}" _config)
cmake_path(IS_PREFIX _prefix "${_config}" NORMALIZE _matched)
if(NOT _matched OR NOT BRILLIANCE_WINDOWS_SDK OR
   NOT "${BRILLIANCE_PLUGIN_ABI_VERSION}" STREQUAL "2" OR
   NOT "${RADIANCE_ABI_VERSION}" STREQUAL "52")
  message(FATAL_ERROR "Expected Brilliance SDK ABI 2 (Radiance 52) under ${_prefix}; found ${_config}")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/sdk-dir.txt" "${radiance_DIR}")
