# Built in radiance's tree, or standalone against an installed radiance.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(mistrallarge5_mesh LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

# Brilliance: the target is mistrallarge5_mesh, the file upstream's mistrallarge5.dll.
rad_add_plugin(mistrallarge5_mesh architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/mistrallarge5.cpp)
set_target_properties(mistrallarge5_mesh PROPERTIES OUTPUT_NAME mistrallarge5)
target_include_directories(mistrallarge5_mesh PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
