# KTQ expert records can be consumed by native architectures such as Hy4.
# Treat the four compiled-in headers as a reviewed SDK surface. A DLL-only
# refresh cannot change the encoding or operand layout compiled into Core.
function(brl_ktq_sdk target)
  set(root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/common")
  set(contract
    ktqimport/include/ktqi_moe_abi.h 9ede17eee081eac0c22e44d2a945aa6dd57c701aa9dd6ebbb1fd33ddedfe6ffe
    ktqimport/include/ktqi_encoding.h d8e38a59ec4f480078eaf08e53b4f0ecd7ca5e82d5c65717ebe2efa7cdb505e5
    ktqimport/common/ktqi_decode.h 041ce4ca43db513d991f7ab9e364f4b2d719120c8db2d5629cc04dc238f137f7
    ktq_arch/ktqi_moe_bank.h 304886f7e02b6ab638e5388292068d5943d77985725171e1b00532021b158425)
  set(headers "")
  while(contract)
    list(POP_FRONT contract relative expected)
    set(header "${root}/${relative}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${header}")
    file(SHA256 "${header}" actual)
    if(NOT actual STREQUAL expected)
      message(FATAL_ERROR "Review KTQ SDK compatibility before updating ${relative} (${actual})")
    endif()
    list(APPEND headers "${header}")
  endwhile()
  target_include_directories(${target} INTERFACE
    "$<BUILD_INTERFACE:${root}/ktqimport/include>"
    "$<BUILD_INTERFACE:${root}/ktq_arch>")
  install(FILES ${headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/radiance/arch)
endfunction()

# Shared by the provider and the separately built NemoSand adapter.
function(brl_ktq_headers)
  if(TARGET ktq_arch_common)
    return()
  endif()
  add_library(ktq_import_headers INTERFACE)
  target_include_directories(ktq_import_headers INTERFACE
    ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/common/ktqimport/include
    ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/common/ktqimport/common
    ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/common/heph)
  target_link_libraries(ktq_import_headers INTERFACE radiance::abi)
  find_package(Threads REQUIRED)
  add_library(ktq_arch_common INTERFACE)
  target_include_directories(ktq_arch_common INTERFACE ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/common/ktq_arch)
  target_link_libraries(ktq_arch_common INTERFACE ktq_import_headers Threads::Threads)
endfunction()

# Expose one reviewed generator input. A provider refresh must also qualify
# the adapter before it can reuse a different graph.
function(brl_ktq_nemosand_source out)
  brl_ktq_headers()
  set(source "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/plugins/nemochonk_ktq/nemochonk_ktq.cpp")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
  file(SHA256 "${source}" digest)
  if(NOT digest STREQUAL "342883770e1d0fcb59a6d297d6e207f0d53a8a98b8f91dcfffc03bfb32a7e980")
    message(FATAL_ERROR "Review NemoSand overlay compatibility with KTQ graph ${digest}")
  endif()
  set(${out} "${source}" PARENT_SCOPE)
endfunction()
