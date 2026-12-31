function(brl_add_projects)
  # ktq: KTQ / EXL3-V3 trellis kernels (ktqi), vendored from keptn42's radiance-ktq; the routed experts
  # of keptn's Hy4-flash EXL3 containers under Brilliance's own hyv4flash (rad_block_moe_q.h, format 15).
  add_subdirectory(plugin/ktq)
  add_subdirectory(plugin/nemosand)
  # A separate home shadows qwen4exp_fp8 only for profiles with Looper options.
  # loopk builds host reference rows everywhere and device code on gfx12.
  add_subdirectory(plugin/looper)
  add_subdirectory(plugin/solokv)
  if(WIN32)
    add_subdirectory(plugin/opencast)
  endif()
  add_subdirectory(plugin/nemochonk)
  # Pearcenator's RadianceTP4-Lab NemoChonk Flash architecture in its own home, for the IQ3R-S
  # container; chosen only by its profile directive (plugin/tp4lab/UPSTREAM.md).
  add_subdirectory(plugin/tp4lab)
  # radiance-mesh's NemoChonk architecture and its kernels in their own home, for the Flash containers whose
  # expert width varies by layer; chosen only by its profile directive (plugin/radiance-mesh/UPSTREAM.md).
  add_subdirectory(plugin/radiance-mesh)
  # freqmodn's Cascade 3 architecture, for the containers that name it (plugin/nemotronnano/UPSTREAM.md).
  add_subdirectory(plugin/nemotronnano/arch/nemotronnano)
  add_subdirectory(plugin/gguf-on-radiance)
  add_subdirectory(plugin/pearcenator/libr4d)
  # libr4d_ernie55: ERNIE-5.5's kernel library from RadianceErnie55, kept apart from libr4d so the fork's
  # updates merge in place (plugin/ernie55/UPSTREAM.md). RDNA4 only; it skips itself on other targets.
  if(RAD_HIP_FOUND)
    add_subdirectory(plugin/ernie55/libr4d_ernie55)
    # libr4d_qwen4: RadianceQwen4's changed libr4d units as a delta library in its own home, for the Qwen4
    # profiles that name it (plugin/qwen4/UPSTREAM.md); libr4d itself is unchanged.
    add_subdirectory(plugin/qwen4/libr4d_qwen4)
  endif()
endfunction()

function(brl_plugin_epoch out)
  set(_brl_sdk_header "${CMAKE_CURRENT_SOURCE_DIR}/abi/brl_plugin_sdk.h")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_brl_sdk_header}")
  file(STRINGS "${_brl_sdk_header}" _brl_epoch REGEX "^#define BRL_PLUGIN_ABI_VERSION [0-9]+u$")
  string(REGEX MATCH "[0-9]+" BRILLIANCE_PLUGIN_ABI_VERSION "${_brl_epoch}")
  if(NOT BRILLIANCE_PLUGIN_ABI_VERSION)
    message(FATAL_ERROR "Cannot determine the Brilliance plugin ABI from ${_brl_sdk_header}")
  endif()
  set(${out} "${BRILLIANCE_PLUGIN_ABI_VERSION}" PARENT_SCOPE)
endfunction()
