# Brilliance toolchain: ROCm's clang for C, C++ and HIP on Windows, against the MSVC STL/UCRT.
#
# Use from a shell made by win\env.ps1 (which imports the pinned vcvars64 and sets HIP_PATH to the
# project's own ROCm in .toolchain\), or let win\build.ps1 do both:
#   cmake -S . -B build-win\host -G Ninja -DCMAKE_TOOLCHAIN_FILE=win/cmake/windows-rocm.cmake
#
# One compiler for every language is not a preference. On Windows only a unified HIP compiler is
# supported, and the tree's ABI headers use C compound literals in C++ that MSVC's cl.exe rejects.

if(NOT DEFINED ENV{HIP_PATH})
  message(FATAL_ERROR "HIP_PATH is not set: run this configure from a shell made by win\\env.ps1")
endif()
file(TO_CMAKE_PATH "$ENV{HIP_PATH}" BRL_ROCM_ROOT)

set(CMAKE_C_COMPILER   "${BRL_ROCM_ROOT}/lib/llvm/bin/clang.exe")
set(CMAKE_CXX_COMPILER "${BRL_ROCM_ROOT}/lib/llvm/bin/clang++.exe")
set(CMAKE_HIP_COMPILER "${BRL_ROCM_ROOT}/lib/llvm/bin/clang++.exe")
set(CMAKE_HIP_PLATFORM amd)
set(CMAKE_HIP_COMPILER_ROCM_ROOT "${BRL_ROCM_ROOT}")
# hip-config-amd.cmake's own architecture detection looks for a layout TheRock does not have;
# naming the targets keeps it from guessing. The build shell's BRILLIANCE_GPU_TARGETS (win\env.ps1,
# from setup.ps1 -GpuTarget, a list such as "gfx1201;gfx1200") names them; both chips without it.
if(DEFINED ENV{BRILLIANCE_GPU_TARGETS} AND NOT "$ENV{BRILLIANCE_GPU_TARGETS}" STREQUAL "")
  set(GPU_TARGETS "$ENV{BRILLIANCE_GPU_TARGETS}" CACHE STRING "")
else()
  set(GPU_TARGETS "gfx1201;gfx1200" CACHE STRING "")
endif()
# CMake 4.4 selects the HIP architecture before the first device target exists.
set(CMAKE_HIP_ARCHITECTURES "${GPU_TARGETS}" CACHE STRING "Default HIP target architectures")
# clang compiles a file's device code once per chip, one chip after the other, unless it is told
# how many to run at once. With one job per chip a two-chip kernel file takes about half as long
# (185 s to 94 s for ktqi_nt_mad_frac.hip on 2026-12-21) and the device images are the same bytes
# in the same order. The build's -j still bounds the number of files, so the gain is in the long
# files that finish a build on their own. This seeds a new tree only: an existing tree keeps its
# flags until win\build.ps1 -Reconfigure, which recompiles every device file once.
list(LENGTH GPU_TARGETS BRL_HIP_CHIPS)
if(BRL_HIP_CHIPS GREATER 1 AND NOT "${CMAKE_HIP_FLAGS_INIT}" MATCHES "offload-jobs")
  string(APPEND CMAKE_HIP_FLAGS_INIT " --offload-jobs=${BRL_HIP_CHIPS}")
endif()
list(PREPEND CMAKE_PREFIX_PATH "${BRL_ROCM_ROOT}")
