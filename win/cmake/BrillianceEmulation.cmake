# ================================================================== libr4d's kernels, on the host
#
# Some libr4d ops (the sandwich-norm joins, expert_scale) have no libref oracle by design
# (docs/OPS.md), so rad-kbench never checks them. r4d_emu runs the source of eighteen units
# written against r4d_launch.h on the host: the windowed paged attention, pair_argmax, the joins,
# expert_scale, the QSA block selection, the runtime-LoRA pair, the F32 routing projection's tile
# forms, GLM's mHC read with its chunk split, the F32-scale E4M3 GEMM's forms, GLM's KDA
# recurrence, the MXFP4 expert GEMM's forms, the MLA matrix row's pairings and its sink, the KV
# resolve, the buffer-keyed device blocks, LiLiCorr's candidate correlator, Muse Glimmer's
# vision-tower taps, GLM's MoE decode fusions and its gather's quantising forms (r4d_moe.hip: the
# publish entry points themselves, so the launcher's choice of wave form and its refusals run too)
# GLM's DSA scoring split by query rows, and the rotated int6 cache's store with the MLA row that
# reads it, whose kernels a card-less build otherwise never runs.
# emu/hip/hip_runtime.h supplies the HIP names, each GPU thread is a fiber, and
# __syncthreads and cross-lane ops are barriers (one not reached uniformly is reported as a
# deadlock). Checked against ports of libref's ref_attn_paged and ref_qsa_select, the host
# arithmetic in ref_host.cpp, for the joins the unfused chain bit for bit, for the LoRA pair libref
# itself when the test can load it, for KDA libref itself, and for the DSA split the unsplit
# kernels. The other two, the M2XFP4 decode and tiled GEMMs, are checked against an f64 decode of
# the weight.
#
# Requires clang (ext_vector_type) and x86-64 (SysV fiber switch in inline assembly). With a clang
# C++ compiler the .hip files build here as C++ (`-x c++`; the property is per directory, so
# libr4d's HIP build is unaffected). Otherwise a clang++ builds them through custom commands: the
# HIP compiler (ROCm's clang++) when there is one, else RAD_EMU_CLANG, the clang++ on PATH. A
# sanitised build also takes that route, since the emulator's fiber switches would confuse the
# sanitiser. With no clang at all the tests are not registered.
set(R4D_DIR ${CMAKE_SOURCE_DIR}/libr4d)
set(GEN_DIR ${CMAKE_SOURCE_DIR}/libgeneric)
set(R4D_EMU ${CMAKE_CURRENT_SOURCE_DIR}/r4d_emu)
# MLA's matrix and paged tiles guard the wave-local score barrier with the HIP device
# macro. Enable it only on this emulated unit so the shim synchronises wave 0 before
# softmax reads its scores. The other waves wait at the later workgroup barrier.
set(R4D_EMU_MLA ${R4D_DIR}/r4d_mla.hip)
set_property(SOURCE ${R4D_EMU_MLA} APPEND PROPERTY COMPILE_DEFINITIONS __HIP_DEVICE_COMPILE__=1)
set(R4D_EMU_HIP ${R4D_DIR}/r4d_attn_paged_window.hip ${GEN_DIR}/gen_pair_argmax_f32.hip
                ${GEN_DIR}/gen_norm_join_bf16.hip ${GEN_DIR}/gen_expert_scale_bf16.hip
                ${GEN_DIR}/gen_qsa_select_bf16.hip ${R4D_DIR}/r4d_lora_bf16.hip
                ${GEN_DIR}/gen_glm.hip ${GEN_DIR}/gen_router.hip
                ${GEN_DIR}/gen_mhc.hip ${GEN_DIR}/gen_kda.hip
                ${R4D_EMU_MLA} ${R4D_DIR}/r4d_quant_act_fp8.hip
                ${R4D_DIR}/r4d_mla_sink.hip
                ${GEN_DIR}/gen_kv_resolve.hip ${R4D_DIR}/r4d_dsa.hip
                ${R4D_DIR}/r4d_keyed.hip ${GEN_DIR}/gen_lili.hip
                ${GEN_DIR}/gen_vit_muse.hip ${GEN_DIR}/gen_vision_cold.hip ${GEN_DIR}/gen_ple_conv_bf16.hip
                ${GEN_DIR}/gen_l2_clip_bf16.hip ${R4D_DIR}/r4d_attn_rel.hip ${GEN_DIR}/gen_attn_res.hip ${GEN_DIR}/gen_situ.hip
                ${R4D_DIR}/r4d_inkling.hip ${R4D_DIR}/r4d_ds41_ggml_mr.hip
                ${R4D_DIR}/r4d_ds41_walk.hip ${R4D_DIR}/r4d_attn_paged_h256_gqa1.hip
                # GLM's MLA row, the only attention that reads the rotated int6 cache.
                ${CMAKE_SOURCE_DIR}/plugin/glm/glm_mla.hip)
set(R4D_EMU_TESTS attn pick norm escale qsa lora f32 mhc kda mla moefuse kvres
                  dsa lili vit sconv l2clip rel attnres inkling ds41mr ds41walk kvi6r kvr)
# Brilliance: the Hy4-flash port's moefuse cases call r4d_moe.hip's gather forms (K-19).
list(APPEND R4D_EMU_HIP ${R4D_DIR}/r4d_moe.hip)
list(APPEND R4D_EMU_HIP ${R4D_DIR}/r4d_attn_kv_sink_h256.hip)
list(APPEND R4D_EMU_HIP ${R4D_DIR}/r4d_ihc_bf16.hip ${R4D_DIR}/r4d_engram_bf16.hip
                        ${R4D_DIR}/r4d_mla_kv_bf16.hip ${R4D_DIR}/r4d_dfly.hip)
list(APPEND R4D_EMU_TESTS attn_kv_sink hy4 mla_sink mla_kv)
# Brilliance: row_topk over f32, whose single-row form must read a shortlist's `ids` (upstream #1596).
list(APPEND R4D_EMU_HIP ${GEN_DIR}/gen_rowtopk_bf16.hip)
list(APPEND R4D_EMU_TESTS rowtopk)
# Muse QAD256 vocabulary lookup and logits share the same packed rows.
list(APPEND R4D_EMU_HIP ${R4D_DIR}/r4d_muse_qad.hip)
list(APPEND R4D_EMU_TESTS muse_qad)
# Shared compiler discovery and build helper for r4d_emu and halo_emu.
set(RAD_EMU_NATIVE_CLANG OFF)
set(RAD_EMU_CXX "")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT RAD_ASAN AND NOT RAD_TSAN)
    set(RAD_EMU_NATIVE_CLANG ON)
  elseif(RAD_HIP_FOUND AND CMAKE_HIP_COMPILER_ID MATCHES "Clang")
    set(RAD_EMU_CXX ${CMAKE_HIP_COMPILER})
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(RAD_EMU_CXX ${CMAKE_CXX_COMPILER})
  else()
    find_program(RAD_EMU_CLANG NAMES clang++
                 DOC "clang++ that builds emulator suites when the C++ compiler is not clang")
    set(RAD_EMU_CXX ${RAD_EMU_CLANG})
  endif()
endif()

function(rad_add_emu_suite prefix)
  cmake_parse_arguments(P "" "SUITE_DIR;SHARED_DIR;BACKEND_DIR;BACKEND_DEF;OUT_BUILT"
                        "HIP_SOURCES;EXTRA_HOST;TESTS" ${ARGN})
  set(${P_OUT_BUILT} OFF PARENT_SCOPE)
  if(NOT RAD_EMU_NATIVE_CLANG AND NOT RAD_EMU_CXX)
    return()
  endif()
  if(RAD_EMU_NATIVE_CLANG)
    set_source_files_properties(${P_HIP_SOURCES} PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;c++")
    add_library(${prefix}_kernels OBJECT ${P_HIP_SOURCES} ${P_EXTRA_HOST}
                                         ${P_SHARED_DIR}/ref_host.cpp ${P_SHARED_DIR}/emu/emu.cpp)
    target_include_directories(${prefix}_kernels PUBLIC ${P_SHARED_DIR}/emu ${P_SHARED_DIR} ${P_BACKEND_DIR} ${CMAKE_SOURCE_DIR}/libgeneric)
    target_link_libraries(${prefix}_kernels PUBLIC rad_abi)
    target_compile_options(${prefix}_kernels PRIVATE -ffp-contract=off -Wno-psabi)
    foreach(t ${P_TESTS})
      set(_tsrc ${P_SUITE_DIR}/test_${t}.cpp)
      if(NOT EXISTS ${_tsrc})
        set(_tsrc ${P_SHARED_DIR}/test_${t}.cpp)
      endif()
      add_executable(${prefix}_${t} ${_tsrc})
      target_link_libraries(${prefix}_${t} PRIVATE ${prefix}_kernels ${CMAKE_DL_LIBS})
      target_compile_options(${prefix}_${t} PRIVATE -ffp-contract=off -Wno-psabi)
      if(P_BACKEND_DEF)
        target_compile_definitions(${prefix}_${t} PRIVATE ${P_BACKEND_DEF})
      endif()
      set_target_properties(${prefix}_${t} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
    endforeach()
  else()
    set(dir ${CMAKE_CURRENT_BINARY_DIR}/${prefix})
    file(MAKE_DIRECTORY ${dir})
    set(flags -std=c++20 -O2 -ffp-contract=off -Wno-psabi -I${P_SHARED_DIR}/emu -I${P_SHARED_DIR}
              -I${P_BACKEND_DIR} -I${CMAKE_SOURCE_DIR}/libgeneric -I${CMAKE_SOURCE_DIR}/abi)
    if(P_BACKEND_DEF)
      list(APPEND flags -D${P_BACKEND_DEF})
    endif()
    set(objs "")
    set(srcs ${P_HIP_SOURCES} ${P_EXTRA_HOST} ${P_SHARED_DIR}/ref_host.cpp ${P_SHARED_DIR}/emu/emu.cpp)
    foreach(t ${P_TESTS})
      set(_tsrc ${P_SUITE_DIR}/test_${t}.cpp)
      if(NOT EXISTS ${_tsrc})
        set(_tsrc ${P_SHARED_DIR}/test_${t}.cpp)
      endif()
      list(APPEND srcs ${_tsrc})
    endforeach()
    foreach(src ${srcs})
      get_filename_component(stem ${src} NAME_WE)
      set(lang "")
      if(src MATCHES "\\.hip$")
        set(lang -x c++)
      endif()
      if(src STREQUAL R4D_EMU_MLA)
        list(APPEND lang -D__HIP_DEVICE_COMPILE__=1)
      endif()
      add_custom_command(OUTPUT ${dir}/${stem}.o
        COMMAND ${RAD_EMU_CXX} ${flags} -MD -MF ${dir}/${stem}.o.d ${lang} -c ${src}
                -o ${dir}/${stem}.o
        DEPENDS ${src}
        DEPFILE ${dir}/${stem}.o.d
        COMMENT "Building ${prefix} ${stem}.o with ${RAD_EMU_CXX}"
        VERBATIM)
      if(NOT stem MATCHES "^test_")
        list(APPEND objs ${dir}/${stem}.o)
      endif()
    endforeach()
    set(dl "")
    foreach(l ${CMAKE_DL_LIBS})
      list(APPEND dl -l${l})
    endforeach()
    set(exes "")
    foreach(t ${P_TESTS})
      set(exe ${CMAKE_BINARY_DIR}/tests/${prefix}_${t})
      add_custom_command(OUTPUT ${exe}
        COMMAND ${RAD_EMU_CXX} ${dir}/test_${t}.o ${objs} ${dl} -o ${exe}
        DEPENDS ${dir}/test_${t}.o ${objs}
        COMMENT "Linking ${prefix}_${t}"
        VERBATIM)
      list(APPEND exes ${exe})
    endforeach()
    add_custom_target(${prefix} ALL DEPENDS ${exes})
  endif()
  set(${P_OUT_BUILT} ON PARENT_SCOPE)
endfunction()

rad_add_emu_suite(r4d_emu
  SUITE_DIR   ${R4D_EMU}
  SHARED_DIR  ${R4D_EMU}
  BACKEND_DIR ${R4D_DIR}
  HIP_SOURCES ${R4D_EMU_HIP}
  EXTRA_HOST  ${R4D_EMU}/emu/tune_defaults.cpp   # Brilliance (the Hy4 port's tuned defaults)
  TESTS       ${R4D_EMU_TESTS}
  OUT_BUILT   R4D_EMU_BUILT)
if(R4D_EMU_BUILT)
  foreach(t pick norm escale qsa lora f32 mhc kda mla moefuse kvres dsa lili vit sconv l2clip rel attnres inkling ds41mr ds41walk kvi6r kvr hy4 mla_sink mla_kv rowtopk muse_qad)
    add_test(NAME r4d_emu_${t} COMMAND ${CMAKE_BINARY_DIR}/tests/r4d_emu_${t})
  endforeach()
  # Hy4-flash's non-absorbed prefill (attn_kv_sink_h256): about 4 s.
  add_test(NAME r4d_emu_attn_kv_sink COMMAND ${CMAKE_BINARY_DIR}/tests/r4d_emu_attn_kv_sink)
  set_tests_properties(r4d_emu_attn_kv_sink PROPERTIES LABELS "r4d_emu" TIMEOUT ${RAD_TEST_TIMEOUT})
  # The attention cases take about 11 s, 7 of them in the two long prefills on the WMMA kernel,
  # which three shards put in different entries.
  foreach(k 0 1 2)
    add_test(NAME r4d_emu_attn_shard${k}
             COMMAND ${CMAKE_BINARY_DIR}/tests/r4d_emu_attn --shard ${k}/3)
  endforeach()
  set_tests_properties(r4d_emu_attn_shard0 r4d_emu_attn_shard1 r4d_emu_attn_shard2 r4d_emu_pick
                       r4d_emu_norm r4d_emu_escale r4d_emu_qsa r4d_emu_lora r4d_emu_f32 r4d_emu_mhc
                       r4d_emu_kda r4d_emu_moefuse r4d_emu_kvres r4d_emu_kvi6r
                       r4d_emu_dsa r4d_emu_lili r4d_emu_vit r4d_emu_sconv r4d_emu_l2clip r4d_emu_rel r4d_emu_attnres
                       r4d_emu_inkling r4d_emu_ds41mr r4d_emu_kvr r4d_emu_rowtopk r4d_emu_muse_qad
                       PROPERTIES LABELS "r4d_emu" TIMEOUT ${RAD_TEST_TIMEOUT})
  # The MLA sink attention (every form, the verify rows, the stable suite, the edges at 64 heads):
  # one thread through the emulator and no time check of its own, so ctest's limit is the only one
  # machine load can move. It failed beside a second suite and passed alone (2026-12) under
  # RAD_TEST_TIMEOUT (120 s); 600 s, as r4d_emu_mla.
  set_tests_properties(r4d_emu_mla_sink PROPERTIES LABELS "r4d_emu" TIMEOUT 600)
  # The expand, q pack and expand rows cases run the f64 references at the card geometry:
  # a few minutes on the emulator (the matrix row cases run in well under RAD_TEST_TIMEOUT).
  set_tests_properties(r4d_emu_mla PROPERTIES LABELS "r4d_emu" TIMEOUT 600)
  # The DSpark walk (both kernel forms, 1-4 shards, the key gather's admission): a few minutes on the emulator.
  set_tests_properties(r4d_emu_ds41walk PROPERTIES LABELS "r4d_emu" TIMEOUT 900)
  # The LoRA pair has a libref oracle, and the test holds the emulated kernels to it when it can
  # load one -- expand bit for bit, shrink to its bound. kda_update is held to libref's within
  # rounding, and that test needs it.
  # r4d_emu_mla_kv: the kv_b projections on WMMA against libref, their law and the fused gate.
  set_tests_properties(r4d_emu_mla_kv PROPERTIES LABELS "r4d_emu" TIMEOUT ${RAD_TEST_TIMEOUT})
  set_tests_properties(r4d_emu_lora r4d_emu_kda r4d_emu_hy4 r4d_emu_mla_kv PROPERTIES
                       ENVIRONMENT "RADIANCE_HOME=${CMAKE_BINARY_DIR}/radiance_home")
  # A seeded random sweep, mostly prefill shapes on the WMMA kernel, which the emulator runs at
  # about 2 s a case: `slow`. `r4d_emu_attn sweep 200` is a longer run by hand, a superset of it.
  add_test(NAME r4d_emu_attn_sweep COMMAND ${CMAKE_BINARY_DIR}/tests/r4d_emu_attn sweep 40)
  set_tests_properties(r4d_emu_attn_sweep PROPERTIES LABELS "r4d_emu;slow" TIMEOUT 900)
  # QSA selection at serving sizes, seeded: about 15 s.
  add_test(NAME r4d_emu_qsa_sweep COMMAND ${CMAKE_BINARY_DIR}/tests/r4d_emu_qsa sweep 100)
  set_tests_properties(r4d_emu_qsa_sweep PROPERTIES LABELS "r4d_emu;slow" TIMEOUT 900)
endif()

# ================================================================== ERNIE-5.5's shared quantiser
#
# Use the same shared source that the ERNIE overlay stages from libr4d.
# test_qaf8.cpp holds the 8-byte loads to the element loads byte for byte in every form.
rad_add_emu_suite(ernie55_emu
  SUITE_DIR   ${R4D_EMU}/ernie55
  SHARED_DIR  ${R4D_EMU}
  BACKEND_DIR ${R4D_DIR}
  HIP_SOURCES ${R4D_DIR}/r4d_quant_act_fp8.hip
  TESTS       qaf8
  OUT_BUILT   ERNIE55_EMU_BUILT)
if(ERNIE55_EMU_BUILT)
  add_test(NAME ernie55_emu_qaf8 COMMAND ${CMAKE_BINARY_DIR}/tests/ernie55_emu_qaf8)
  set_tests_properties(ernie55_emu_qaf8 PROPERTIES LABELS "r4d_emu" TIMEOUT ${RAD_TEST_TIMEOUT})
endif()

# ================================================================== libhalo on the emulator
#
# tests/halo_emu runs libhalo units (gfx1151) on the same SIMT emulator through its gfx11 WMMA
# forms: the LDS-tiled prefill GEMMs against the narrow rows whose bytes they promise, and the
# MXFP4 decode's activation plane against its in-kernel decode (test_gemm.cpp says which). The
# units are the plugin's own sources, compiled as C++ the way r4d_emu compiles libr4d's, so a
# card-less build checks them on every run. Same toolchain rules as r4d_emu above.
set(HALO_DIR ${CMAKE_SOURCE_DIR}/libhalo)
set(HALO_EMU ${CMAKE_CURRENT_SOURCE_DIR}/halo_emu)
set(HALO_EMU_HIP ${HALO_DIR}/halo_gemm_fp8a8.hip ${HALO_DIR}/halo_gemm_mxfp4a8_tiled.hip
                 ${HALO_DIR}/halo_gemm_mxfp4a8_nt_m64.hip ${HALO_DIR}/halo_gemm_mxfp4a8_decode.hip
                 ${GEN_DIR}/gen_norm_join_bf16.hip ${GEN_DIR}/gen_expert_scale_bf16.hip
                 ${GEN_DIR}/gen_pair_argmax_f32.hip ${HALO_DIR}/halo_attn_paged_window.hip
                 ${GEN_DIR}/gen_qsa_select_bf16.hip ${HALO_DIR}/halo_lora_bf16.hip
                 ${GEN_DIR}/gen_glm.hip ${GEN_DIR}/gen_router.hip ${GEN_DIR}/gen_mhc.hip
                 ${HALO_DIR}/halo_gemm_fp8_f32scale.hip ${GEN_DIR}/gen_kda.hip
                 ${HALO_DIR}/halo_moe_mxfp4.hip ${HALO_DIR}/halo_mla.hip
                 ${HALO_DIR}/halo_quant_act_fp8.hip ${GEN_DIR}/gen_kv_resolve.hip
                 ${HALO_DIR}/halo_dsa.hip ${GEN_DIR}/gen_model_bf16.hip
                 ${GEN_DIR}/gen_image.hip ${GEN_DIR}/gen_audio.hip ${GEN_DIR}/gen_encoder_bf16.hip
                 ${HALO_DIR}/halo_model_bf16.hip ${HALO_DIR}/halo_hc_bf16.hip
                 ${HALO_DIR}/halo_p2p_copy2d.hip
                 ${HALO_DIR}/halo_attn_paged_gqa8.hip ${HALO_DIR}/halo_attn_paged_h128_gqa1.hip
                 ${HALO_DIR}/halo_attn_paged_h128_gqa2.hip ${HALO_DIR}/halo_attn_paged_h128_gqa2w.hip
                 ${HALO_DIR}/halo_attn_paged_h128_gqa4.hip ${HALO_DIR}/halo_attn_paged_h256_gqa2.hip
                 ${HALO_DIR}/halo_attn_paged_h256_gqa4.hip ${HALO_DIR}/halo_attn_paged_h256_gqa6.hip
                 ${HALO_DIR}/halo_gemm_bf16_nt_tiled.hip ${HALO_DIR}/halo_gemm_bf16_nt_m64.hip)
# gemm: test_gemm.cpp above. norm, escale, pick: r4d_emu's tests of the same three ops, renamed --
# the sandwich-norm joins, expert_scale and pair_argmax have no libref oracle by design (Gemma 4's
# trunk runs the joins every layer), so the unfused chain bit for bit is the only check they get.
# attn: r4d_emu's windowed paged attention test against its port of libref's ref_attn_paged --
# the h128/h256/h512 window rows Gemma 4 runs, prefill and decode, plus a seeded shape sweep.
# The rest are r4d_emu's other tests by the rename transform, over the libhalo ports of the same
# units: QSA selection, the LoRA pair, GLM's F32 routing projection and MoE decode fusions, mHC,
# the F32-scale E4M3 GEMM, KDA, the MXFP4 expert GEMM, MLA, kv_resolve and DSA's split.
# ref: the elementwise and data-movement rows no model fixture reaches and halo_selftest has no
# case for, each held to libref's row on operands drawn from libref's own descriptions.
# paged: every block-size-16 attn_paged decode and prefill row (the decode and prefill bodies through
# the units that own each geometry) against test_attn's reference.
set(HALO_EMU_TESTS gemm norm escale pick attn qsa lora f32 mhc fp8f32 kda moemx mla moefuse kvres
                   dsa ref paged)
rad_add_emu_suite(halo_emu
  SUITE_DIR   ${HALO_EMU}
  SHARED_DIR  ${R4D_EMU}
  BACKEND_DIR ${HALO_DIR}
  BACKEND_DEF RAD_EMU_BACKEND_HALO
  HIP_SOURCES ${HALO_EMU_HIP}
  EXTRA_HOST  ${HALO_EMU}/cfg_host.cpp
  TESTS       ${HALO_EMU_TESTS}
  OUT_BUILT   HALO_EMU_BUILT)
if(HALO_EMU_BUILT)
  foreach(t gemm norm escale pick qsa lora f32 mhc fp8f32 kda mla moefuse kvres dsa ref paged)
    add_test(NAME halo_emu_${t} COMMAND ${CMAKE_BINARY_DIR}/tests/halo_emu_${t})
    set_tests_properties(halo_emu_${t} PROPERTIES LABELS "halo_emu;fast" TIMEOUT ${RAD_TEST_TIMEOUT})
  endforeach()
  # As r4d_emu: the LoRA pair and KDA are held to libref itself when the test can load it.
  set_tests_properties(halo_emu_lora halo_emu_kda halo_emu_ref PROPERTIES
                       ENVIRONMENT "RADIANCE_HOME=${CMAKE_BINARY_DIR}/radiance_home")
  # As r4d_emu_attn: three shards of the fixed cases, and the seeded sweep as `slow`.
  foreach(k 0 1 2)
    add_test(NAME halo_emu_attn_shard${k} COMMAND ${CMAKE_BINARY_DIR}/tests/halo_emu_attn --shard ${k}/3)
    set_tests_properties(halo_emu_attn_shard${k} PROPERTIES LABELS "halo_emu;fast"
                         TIMEOUT ${RAD_TEST_TIMEOUT})
  endforeach()
  # libhalo's one MXFP4 expert kernel takes about 250 s here over the cases (libr4d's
  # shape-specialised forms 30 s), so eight shards hold a case or two each.
  foreach(k 0 1 2 3 4 5 6 7)
    add_test(NAME halo_emu_moemx_shard${k} COMMAND ${CMAKE_BINARY_DIR}/tests/halo_emu_moemx --shard ${k}/8)
    set_tests_properties(halo_emu_moemx_shard${k} PROPERTIES LABELS "halo_emu;slow" TIMEOUT 900)
    # Radiance 2.12.0 rewrote halo_moe_mxfp4.hip: its new decode forms (mx_moe_decode_kernel,
    # mx_moe_decode_w1_lds_kernel) take shapes this test held to the old forms, sum in an order its
    # host restatement does not describe (one-ULP and overflow differences at the extreme E8M0
    # scales), and use lane-divergent cross-lane ops the lockstep emulator refuses (DIVERGENCE).
    # libhalo is gfx115 only and not in a gfx1201/gfx1200 release. Disabled until the restatement
    # and the emulator follow the new forms.
    set_tests_properties(halo_emu_moemx_shard${k} PROPERTIES DISABLED TRUE)
  endforeach()
  add_test(NAME halo_emu_attn_sweep COMMAND ${CMAKE_BINARY_DIR}/tests/halo_emu_attn sweep 40)
  set_tests_properties(halo_emu_attn_sweep PROPERTIES LABELS "halo_emu;slow" TIMEOUT 900)
endif()
