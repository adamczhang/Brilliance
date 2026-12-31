set(RAD_PLUGIN_OUT ${CMAKE_BINARY_DIR}/radiance_home_solokv)
set(RAD_PLUGIN_INSTALL_HOME ${CMAKE_INSTALL_DATADIR}/radiance-solokv)
file(MAKE_DIRECTORY ${RAD_PLUGIN_OUT}/kernels ${RAD_PLUGIN_OUT}/architectures)
add_subdirectory(solokvk)

# The SoloKV build of qwen4exp_fp8: same source as the stock plugin, compiled with
# RAD_QWEN4EXP_SOLOKV=1 and bundled with the sidecar loader. The file name shadows the stock
# qwen4exp_fp8.dll when this home is put before the stock home on the plugin search path; a
# process that does not load this home runs exactly the stock graph.
if(EXISTS ${CMAKE_SOURCE_DIR}/arch/qwen4exp_fp8/qwen4exp_fp8.cpp)
  set(_q4 ${CMAKE_SOURCE_DIR}/arch/qwen4exp_fp8)
  rad_add_plugin(qwen4exp_fp8_solokv architectures
                 SOURCES ${_q4}/qwen4exp_fp8.cpp ${_q4}/pipe_link_impl.cpp
                         ${CMAKE_CURRENT_SOURCE_DIR}/solokv_weights.cpp
                         ${CMAKE_CURRENT_SOURCE_DIR}/solokv_sidecar.cpp
                         ${CMAKE_CURRENT_SOURCE_DIR}/solokv_sidecar_dev.cpp)
  set_target_properties(qwen4exp_fp8_solokv PROPERTIES OUTPUT_NAME qwen4exp_fp8)
  target_compile_definitions(qwen4exp_fp8_solokv PRIVATE RAD_QWEN4EXP_SOLOKV=1)
  target_include_directories(qwen4exp_fp8_solokv PRIVATE ${_q4} ${CMAKE_CURRENT_SOURCE_DIR})
endif()

add_custom_target(radiance_home_solokv ALL DEPENDS solokvk qwen4exp_fp8_solokv)
