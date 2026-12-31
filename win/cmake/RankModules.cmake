# Private Windows rank modules. Keep the launcher and the leaf libraries free
# of the directory's inherited brl_os and brl_compat link dependencies.
set(_rank_root "${CMAKE_SOURCE_DIR}/core/modules")
set(_rank_list "${CMAKE_CURRENT_LIST_DIR}/rank-modules.txt")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_rank_list}")
file(STRINGS "${_rank_list}" _names)
set(_leaves "")
set(_api "")
set(_static_sources "")
set(_libs_service advapi32)
set(_libs_diagnostics advapi32 setupapi cfgmgr32 powrprof uuid)
set(_static_libs "")
foreach(_name IN LISTS _names)
  set(_target "brl_${_name}")
  if(NOT _name MATCHES "^[a-z]+$" OR TARGET "${_target}")
    message(FATAL_ERROR "Invalid or duplicate rank module ${_target}")
  endif()
  set(_source "${_rank_root}/${_name}.cpp")
  set(_def "${CMAKE_BINARY_DIR}/${_target}.def")
  configure_file("${_rank_root}/${_name}.def" "${_def}" COPYONLY)
  add_library(${_target} SHARED "${_source}" "${_rank_root}/abi.cpp")
  set_target_properties(${_target} PROPERTIES LINK_LIBRARIES "" INTERFACE_LINK_LIBRARIES "" BRL_NATIVE_HEADERS ON
      RUNTIME_OUTPUT_DIRECTORY "${BRL_BIN_DIR}" ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_features(${_target} PRIVATE cxx_std_20)
  target_compile_definitions(${_target} PRIVATE BRL_MODULE_ABI=${_target}_abi_v1)
  target_link_libraries(${_target} PRIVATE "${BRL_CLANG_RT_BUILTINS}" ${_libs_${_name}})
  set_property(TARGET ${_target} APPEND PROPERTY LINK_DEPENDS "${_def}")
  target_link_options(${_target} PRIVATE "LINKER:/DEF:${_def}" "LINKER:/MAP:${BRL_BIN_DIR}/${_target}.map")
  list(APPEND _leaves "${_target}")
  list(APPEND _static_sources "${_source}")
  list(APPEND _static_libs ${_libs_${_name}})
  string(APPEND _api "BRL_PRIVATE_ABI(${_target}_abi_v1)\n")
endforeach()
file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/rank_modules.h" CONTENT "${_api}" @ONLY NEWLINE_STYLE UNIX)
set_property(TARGET brl_engine PROPERTY BRL_RANK_LEAVES "${_leaves}")
target_link_libraries(brl_engine PRIVATE ${_leaves})
target_include_directories(brl_engine PRIVATE "${CMAKE_BINARY_DIR}")
install(TARGETS ${_leaves} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# One copy of each algorithm. Tools with their own static core do not import
# the rank DLLs. The final consumer selects the static library, never the DLL
# itself. A single archive lets the linker extract just the referenced units.
add_library(brl_rank_static STATIC ${_static_sources})
set_target_properties(brl_rank_static PROPERTIES LINK_LIBRARIES "" INTERFACE_LINK_LIBRARIES "" BRL_NATIVE_HEADERS ON)
target_compile_features(brl_rank_static PRIVATE cxx_std_20)
target_link_libraries(brl_rank_static PUBLIC "${BRL_CLANG_RT_BUILTINS}" ${_static_libs})
target_link_libraries(brl_os INTERFACE "$<$<NOT:$<STREQUAL:$<TARGET_PROPERTY:NAME>,brl_engine>>:brl_rank_static>")

# Generate only from outputs of this build, before compiling the launcher.
set(_hash_script "${CMAKE_CURRENT_LIST_DIR}/RankDigests.cmake")
set(_digests "${CMAKE_BINARY_DIR}/rank_digests.h")
add_custom_command(OUTPUT "${_digests}"
  COMMAND "${CMAKE_COMMAND}" "-DBIN=${BRL_BIN_DIR}" "-DOUT=${_digests}" -P "${_hash_script}"
  DEPENDS brl_engine ${_leaves} "${_rank_list}" "${_hash_script}" VERBATIM)
target_sources(radiance PRIVATE "${_digests}")
target_include_directories(radiance PRIVATE "${CMAKE_BINARY_DIR}")
set_target_properties(radiance PROPERTIES LINK_LIBRARIES "" INTERFACE_LINK_LIBRARIES "" BRL_NATIVE_HEADERS ON)
target_link_libraries(radiance PRIVATE bcrypt "${BRL_CLANG_RT_BUILTINS}")
