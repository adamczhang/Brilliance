# Engine entry and card qualification compile these with their own definitions.
# The Windows launcher has no dependency on these translation units or rad_core.
set(RAD_ENTRY_SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/../main.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/arguments.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/preflight.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/diagnostics.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/ppc_coordinator.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/rank.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/run.cpp")
if(WIN32)
  list(APPEND RAD_ENTRY_SOURCES "${CMAKE_CURRENT_LIST_DIR}/windows_host.cpp")
endif()
