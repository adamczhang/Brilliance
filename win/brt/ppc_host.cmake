# The package builds this supervisor in a separate HIP-free tree.
if(WIN32 AND NOT RAD_HIP_FOUND AND TARGET rad_core)
  add_executable(brt_ppc_host EXCLUDE_FROM_ALL "${CMAKE_CURRENT_LIST_DIR}/ppc_host.cpp")
  target_link_libraries(brt_ppc_host PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>")
  target_compile_features(brt_ppc_host PRIVATE cxx_std_20)
  set_target_properties(brt_ppc_host PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/win/brt/ppc-host")
endif()
