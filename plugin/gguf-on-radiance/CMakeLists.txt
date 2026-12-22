if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.24)
  project(gguf_on_radiance LANGUAGES CXX)
  find_package(radiance 52 CONFIG REQUIRED)
  rad_plugin_defaults()
  if(RAD_HIP_FOUND)
    enable_language(HIP)
    rad_hip_rule_fixes()
  endif()
endif()

# Flash-Next GGUF v0.1.4. Compile the extended block codec into each DLL
# privately. No new encodings are added to stock libquant.
set(Q4G_LIBQUANT ${CMAKE_CURRENT_SOURCE_DIR}/vendor/libquant)
set(q4g_codec vendor/libquant/lq_ggml_planes.cpp vendor/libquant/lq_ggml_tables.cpp)
rad_add_plugin(ggufimport quantizers
  SOURCES plugins/ggufimport/ggufimport.cpp ${q4g_codec}
  INCLUDES ${Q4G_LIBQUANT} plugins/ggufimport)
rad_add_plugin(qwen4exp_gguf architectures
  SOURCES plugins/qwen4exp_gguf/qwen4exp_gguf.cpp ${q4g_codec}
  INCLUDES ${Q4G_LIBQUANT})
target_compile_definitions(qwen4exp_gguf PRIVATE RAD_ARCH_HAVE_GGML=1)
if(BRL_IN_TREE)
  set(q4g_arch_headers "${CMAKE_SOURCE_DIR}/arch/common")
else()
  set(q4g_arch_headers "${RADIANCE_INCLUDE_DIR}/arch")
endif()
target_include_directories(qwen4exp_gguf BEFORE PRIVATE
  plugins/qwen4exp_gguf "${q4g_arch_headers}")
foreach(t IN ITEMS ggufimport qwen4exp_gguf)
  target_compile_features(${t} PRIVATE cxx_std_20)
  target_compile_options(${t} PRIVATE -ffp-contract=off)
endforeach()

if(RAD_HIP_FOUND)
  rad_plugin_gpu_targets(q4g_targets "^gfx120[01](:|$)")
endif()
if(q4g_targets)
  # Shared op names and priorities must never affect an ordinary model.
  set(RAD_PLUGIN_OUT ${CMAKE_BINARY_DIR}/radiance_home_q4g)
  if(BRL_IN_TREE)
    set(RAD_PLUGIN_INSTALL_HOME "${CMAKE_INSTALL_DATADIR}/radiance-q4g")
  else()
    set(RAD_PLUGIN_INSTALL_HOME "${RAD_PLUGIN_INSTALL_HOME}-q4g")
  endif()
  string(JOIN " " q4g_target_string ${q4g_targets})
  rad_add_plugin(q4g_kernels kernels
    SOURCES plugins/q4g_kernels/q4g_plugin.cpp plugins/q4g_kernels/q4g_layout.cpp ${q4g_codec}
    HIP_SOURCES plugins/q4g_kernels/q4g_kernels.hip plugins/q4g_kernels/q4g_wmma.hip
                plugins/q4g_kernels/q4g_hc.hip
    INCLUDES ${Q4G_LIBQUANT} plugins/q4g_kernels GPU_TARGETS ${q4g_targets})
  target_compile_features(q4g_kernels PRIVATE cxx_std_20)
  set_target_properties(q4g_kernels PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  target_compile_options(q4g_kernels PRIVATE -ffp-contract=off)
  target_compile_definitions(q4g_kernels PRIVATE Q4G_BUILD_TARGET="${q4g_target_string}")
endif()

if(BRL_IN_TREE)
  set(RAD_PLUGIN_INSTALL OFF)
  set(RAD_PLUGIN_OUT ${CMAKE_CURRENT_BINARY_DIR}/ref_home)
  set(q4g_kernel_dir ${CMAKE_CURRENT_SOURCE_DIR}/plugins/q4g_kernels)
  # Host declarations live beside the packing scripts, outside serving homes.
  rad_add_plugin(q4g_stub conversion-kernels
    SOURCES tests/stub_kernels.cpp "${q4g_kernel_dir}/q4g_layout.cpp"
            "${Q4G_LIBQUANT}/lq_ggml_planes.cpp" "${Q4G_LIBQUANT}/lq_ggml_tables.cpp"
    INCLUDES "${Q4G_LIBQUANT}" "${q4g_kernel_dir}")
  target_compile_features(q4g_stub PRIVATE cxx_std_20)
  install(TARGETS q4g_stub LIBRARY DESTINATION tools/gguf-coder)
  install(FILES tools/pack_windows.py tools/drafter.py tools/gguflib.py
                tools/skeleton.py tools/tokenizer.py tools/vision.py tools/check_pack.py
          DESTINATION tools/gguf-coder)
endif()
if(RAD_BUILD_TESTS)
  enable_testing()
  # A non-runtime kind keeps this module out of discovery and shipped-plugins.txt.
  set(RAD_PLUGIN_INSTALL OFF)
  set(RAD_PLUGIN_OUT ${CMAKE_CURRENT_BINARY_DIR}/ref_home)
  rad_add_plugin(q4g_ref test-kernels SOURCES plugins/q4g_ref/q4g_ref.cpp
                 INCLUDES plugins/q4g_kernels)
  target_compile_features(q4g_ref PRIVATE cxx_std_20)
  target_compile_options(q4g_ref PRIVATE -ffp-contract=off)
  add_subdirectory(tests)
endif()
