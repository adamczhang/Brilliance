# libref -- every op in the conventional vocabulary, naively and generically (spec §17).
#
# Links radiance::abi and nothing else: abi/ is the whole plugin contract, so the plugin stays
# substitutable. Shared helpers (dtype conversions, parameter readers) come inline from the ABI
# headers.
# Built in radiance's tree, or standalone against an installed radiance
# (`cmake -S libref -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`); see cmake/RadAddPlugin.cmake.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libref LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

file(GLOB REF_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

# gemm_nt_ggml reads llama.cpp's blocks through libquant's one definition of them, compiled from
# its sources as the core compiles them (nothing is linked, so abi/ stays the whole contract). Out
# of tree, where libquant's sources are not beside libref, the row is simply absent.
set(REF_GGML_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../libquant)
if(EXISTS ${REF_GGML_DIR}/lq_ggml_planes.cpp)
  list(APPEND REF_SRC ${REF_GGML_DIR}/lq_ggml_planes.cpp ${REF_GGML_DIR}/lq_ggml_dequant.cpp
                      ${REF_GGML_DIR}/lq_ggml_tables.cpp)
  set(REF_HAVE_GGML ON)
endif()

rad_add_plugin(libref kernels SOURCES ${REF_SRC})

# NemoChonk's reference kernels share libref's fallback registry and floating-point flags.
# A standalone copy of libref may lack the sibling plugin sources.
set(REF_NEMOCHONK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../plugin/nemochonk/libref")
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR AND NOT IS_DIRECTORY "${REF_NEMOCHONK_DIR}")
  target_compile_definitions(libref PRIVATE REF_NO_NEMOCHONK=1)
else()
  # Brilliance: Radiance 2.11 ships its own NemoChonk references in this directory. The Windows
  # build keeps the plugin's copies (plugin/nemochonk/UPSTREAM.md), so the stock three leave the glob.
  get_target_property(_ref_srcs libref SOURCES)
  list(FILTER _ref_srcs EXCLUDE REGEX "/libref/ref_(gdp|sdsa|wres)\\.cpp$")
  set_property(TARGET libref PROPERTY SOURCES ${_ref_srcs})
  target_sources(libref PRIVATE
    "${REF_NEMOCHONK_DIR}/ref_gdp.cpp"
    "${REF_NEMOCHONK_DIR}/ref_sdsa.cpp"
    "${REF_NEMOCHONK_DIR}/ref_wres.cpp")
  target_include_directories(libref PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

if(REF_HAVE_GGML)
  target_compile_definitions(libref PRIVATE REF_HAVE_GGML=1)
  target_include_directories(libref PRIVATE ${REF_GGML_DIR})
endif()

# -ffp-contract=off is a correctness flag: rad-kbench compares kernels against this reference to a
# tolerance, so `a*b + c` must round twice and give the same result under any compiler
# (libref/ref_common.h).
target_compile_options(libref PRIVATE -ffp-contract=off)

# Optional OpenMP over the outer dimension only. One thread owns whole output elements and there is
# no reduction() clause, so results are bit-identical at any thread count.
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  target_link_libraries(libref PRIVATE OpenMP::OpenMP_CXX)
else()
  message(STATUS "libref: no OpenMP -- the reference will run single-threaded")
endif()
